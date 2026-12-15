//! `--verdict`: one table to choose the default posture model ([`gaze_landmarks::PostureModel`]).
//!
//! Per posture model (and, when head-movement frames exist, without and with them in training):
//!
//! * **LORO** per camera group: held-out run, fitted on the group's other runs, raw per-frame
//!   error on its collect frames.
//! * **Posture stress**, the mean of three numbers in screen units:
//!   1. *same-dot*: the same dot seen in different sittings under the same held-out-run model;
//!      the mean |difference of the mean predictions|, weighted by the pose difference (yaw and
//!      pitch per 5 deg, head x and y per 2 cm, distance per 5 %);
//!   2. *counter-rotation*: the shift of a 5 deg yaw plus a 5 deg pitch head turn with the eyes
//!      counter-rotating, from the pooled fit's eye and head terms (and the pitch slopes of
//!      pitch-free appearance; the patches themselves cannot be synthesised), averaged over the
//!      groups; physically 0;
//!   3. *pose-weighted LORO*: the held-out runs' errors weighted by how far their median pose
//!      is from their training runs'.
//! * the same-dot slope `y per 5 deg pitch` (physically 0) and the analytic one;
//! * **cross** between two camera positions (`GAZE_CROSS=A,N`, both directions): a model fitted
//!   on all runs of one, each run of the other scored on its dots after the fifth, raw and with
//!   a 1-dot offset / 3-dot scale touch-up from its first dots;
//! * with frames labelled `posture` in a held-out run: their error and slopes (a measured
//!   counter-rotation test); with `touchup` frames: leave-one-touch-up-dot-out error without and
//!   with the recommended correction.
//!
//! The rule: among the models whose same-camera LORO (mean over the groups with three or more
//! runs, else all groups) is within 0.01 of the best, the lowest posture stress; it replaces the
//! free model only when its stress is at least 10 % lower.
//!
//! `--as-posture NAME,..` turns runs into head-movement data: all their collect frames become
//! head-movement samples of their group's training folds (never held out). Rows then come
//! without and with them; without, those runs are left out entirely.

use std::collections::BTreeMap;

use gaze_landmarks::{HeadModel, Input, LandmarkCalibration, LandmarkCalibrationBuilder, LandmarkCalibrationConfig, PostureModel, TemporalConfig};

use super::posture::{Corr, FrameOut, apply, dot_stats, errors, fit_correction, mean, median2, ols, posture, run_model, study_cfg, touch_scores};
use super::{CalPass, Phase, Run, short};

/// The posture models compared (`GAZE_VERDICT_VARIANTS=0,5` picks a subset).
fn variants() -> Vec<(String, PostureModel)> {
    let m = |head: HeadModel, app: bool| PostureModel { head, appearance_pitch_free: app };
    let all = vec![
        m(HeadModel::Free, false),
        m(HeadModel::NoPitch, false),
        m(HeadModel::PitchPrior { mean: 0.0, sd: 0.3 }, false),
        m(HeadModel::PitchPrior { mean: 1.6, sd: 0.2 }, false),
        m(HeadModel::Geometric, false),
        m(HeadModel::GeometricVertical, false),
        m(HeadModel::Free, true),
        m(HeadModel::NoPitch, true),
        m(HeadModel::GeometricVertical, true),
        m(HeadModel::Geometric, true),
    ];
    let pick: Option<Vec<usize>> = std::env::var("GAZE_VERDICT_VARIANTS").ok().map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect());
    all.into_iter().enumerate().filter(|(i, _)| pick.as_ref().is_none_or(|p| p.contains(i))).map(|(i, v)| (format!("{i}: {}", v.name()), v)).collect()
}

/// Pooled builder: `train` runs' collect frames as dots (with `hm`, also their `posture`
/// frames as head-movement samples), and with `hm` all collect frames of `posture_runs` as
/// head-movement samples.
fn build(runs: &[Run], passes: &[CalPass], train: &[usize], posture_runs: &[usize], hm: bool, cfg: &LandmarkCalibrationConfig) -> Option<LandmarkCalibrationBuilder> {
    let extra: &[usize] = if hm { posture_runs } else { &[] };
    let first = train.iter().chain(extra).find(|&&k| passes[k].builder.is_some())?;
    let mut b = LandmarkCalibrationBuilder::new(*passes[*first].builder.as_ref()?.reference(), cfg.clone());
    let mut started = false;
    for &k in train.iter().chain(extra) {
        let Some(rk) = passes[k].builder.as_ref().map(|b| *b.reference()) else { continue };
        if started {
            b.begin_run(rk);
        }
        started = true;
        let posture_run = posture_runs.contains(&k);
        for (f, o) in runs[k].session.frames.iter().zip(&passes[k].outs) {
            let (Some((_, pos)), Some(obs)) = (f.dot, o.observation.as_ref()) else { continue };
            if obs.reference_id != rk.id {
                continue;
            }
            let _ = match f.phase {
                Phase::Collect if posture_run => b.add_posture_sample(pos, obs),
                Phase::Collect => b.add_sample(pos, obs),
                Phase::Posture if hm => b.add_posture_sample(pos, obs),
                _ => Ok(()),
            };
        }
    }
    Some(b)
}

fn fit(runs: &[Run], passes: &[CalPass], train: &[usize], posture_runs: &[usize], hm: bool, cfg: &LandmarkCalibrationConfig) -> Option<LandmarkCalibration> {
    build(runs, passes, train, posture_runs, hm, cfg)?.fit().ok().map(|(c, _)| c)
}

/// Pose distance in "posture units": 5 deg yaw / pitch, 2 cm head x / y, 5 % distance.
fn pose_dist(d: &[f64; 5]) -> f64 {
    let u = [5.0, 5.0, 2.0, 2.0, 5.0];
    d.iter().zip(u).map(|(v, u)| (v / u).powi(2)).sum::<f64>().sqrt()
}

/// Median posture of a run's collect frames.
fn run_pose(o: &[FrameOut], aspect: f64) -> Option<[f64; 5]> {
    let ps: Vec<[f64; 5]> = o.iter().filter(|f| f.phase == Phase::Collect).filter_map(|f| f.feat.as_ref().map(|x| posture(x, aspect))).collect();
    (ps.len() > 10).then(|| {
        std::array::from_fn(|j| {
            let mut v: Vec<f64> = ps.iter().map(|p| p[j]).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        })
    })
}

/// A 5 deg yaw and a 5 deg pitch head turn with the eyes counter-rotating: the change of the
/// prediction from the eye and head terms (and the appearance pitch slopes), `[yaw, pitch]`.
fn counter_rotation(cal: &LandmarkCalibration) -> [[f64; 2]; 2] {
    let d = 5f64.to_radians();
    let slopes = cal.appearance_pitch_slopes();
    let mut out = [[0.0; 2]; 2];
    for (input, c) in cal.coefficients() {
        let (dy, dp) = match input {
            Input::Yaw => (d, 0.0),
            Input::Pitch => (0.0, d),
            Input::HMean | Input::HRight | Input::HLeft => (-d / 2.5, 0.0),
            Input::VMean | Input::VRight | Input::VLeft => (0.0, -d / 2.5),
            Input::EyeX => (-d, 0.0),
            Input::EyeY => (0.0, -d),
            Input::Appearance(j) => (0.0, slopes.map_or(0.0, |s| -s[usize::from(j)] * d)),
            _ => (0.0, 0.0),
        };
        for a in 0..2 {
            out[0][a] += c[a] * dy;
            out[1][a] += c[a] * dp;
        }
    }
    out
}

/// Slopes of `y` (per axis) on the pose deviations, per unit (5 deg, 5 deg, 2 cm, 2 cm, 5 %):
/// `[x per 5 deg yaw, y per 5 deg pitch]`.
fn pose_slopes(rows: &[([f64; 5], [f64; 2])]) -> Option<[f64; 2]> {
    if rows.len() < 8 {
        return None;
    }
    let x: Vec<Vec<f64>> = rows.iter().map(|r| r.0.to_vec()).collect();
    let bx = ols(&x, &rows.iter().map(|r| r.1[0]).collect::<Vec<_>>())?;
    let by = ols(&x, &rows.iter().map(|r| r.1[1]).collect::<Vec<_>>())?;
    Some([bx[0] * 5.0, by[1] * 5.0])
}

#[derive(Default)]
struct Row {
    name: String,
    loro: BTreeMap<String, f64>,
    same_cam: f64,
    stress: [f64; 4],
    same_dot_slopes: Option<[f64; 2]>,
    analytic_pitch_y: f64,
    cross: Option<[f64; 3]>,
    hm_phase: Option<(f64, Option<[f64; 2]>)>,
    touch: Option<(f64, f64)>,
}

struct Ctx<'a> {
    runs: &'a [Run],
    passes: &'a [CalPass],
    mi: usize,
    groups: &'a [String],
    aspect: Vec<f64>,
    posture_runs: Vec<usize>,
    /// Groups with two or more runs that can be held out.
    multi: Vec<String>,
    cross: Option<(String, String)>,
}

impl Ctx<'_> {
    fn eligible(&self, k: usize) -> bool {
        !self.posture_runs.contains(&k) && self.passes[k].builder.is_some()
    }

    fn members(&self, g: &str) -> Vec<usize> {
        (0..self.runs.len()).filter(|&k| self.groups[k] == g && self.eligible(k)).collect()
    }

    fn posture_of(&self, g: &str) -> Vec<usize> {
        self.posture_runs.iter().copied().filter(|&k| self.groups[k] == g).collect()
    }
}

fn evaluate(c: &Ctx<'_>, name: String, cfg: &LandmarkCalibrationConfig, hm: bool) -> Row {
    let (runs, passes, mi) = (c.runs, c.passes, c.mi);
    let mut row = Row { name, ..Row::default() };
    // Held-out-run models and their outputs.
    let mut held: Vec<(usize, LandmarkCalibration, Vec<FrameOut>)> = Vec::new();
    for g in &c.multi {
        let mem = c.members(g);
        for &k in &mem {
            let train: Vec<usize> = mem.iter().copied().filter(|&j| j != k).collect();
            if let Some(cal) = fit(runs, passes, &train, &c.posture_of(g), hm, cfg) {
                let o = run_model(&runs[k], mi, &cal, TemporalConfig::default());
                held.push((k, cal, o));
            }
        }
    }
    let pose: BTreeMap<usize, [f64; 5]> = (0..runs.len()).filter_map(|k| held.iter().find(|h| h.0 == k).and_then(|h| run_pose(&h.2, c.aspect[k])).map(|p| (k, p))).collect();
    // LORO per group, pose-weighted LORO, same-dot rows, held-out head-movement and touch-up frames.
    let mut per_group: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let (mut wl, mut wsum) = (0.0, 0.0);
    let mut same: Vec<([f64; 5], [f64; 2])> = Vec::new();
    let (mut sd_num, mut sd_den) = (0.0, 0.0);
    let mut hm_err: Vec<f64> = Vec::new();
    let mut hm_rows: Vec<([f64; 5], [f64; 2])> = Vec::new();
    let mut touch: Vec<(f64, f64)> = Vec::new();
    for (k, cal, o) in &held {
        let g = &c.groups[*k];
        let e = errors(o).raw;
        per_group.entry(g.clone()).or_default().push(e);
        let train: Vec<usize> = c.members(g).into_iter().filter(|j| j != k).collect();
        let tp: Vec<[f64; 5]> = train.iter().filter_map(|j| pose.get(j).copied()).collect();
        if let (Some(pk), false) = (pose.get(k), tp.is_empty()) {
            let pm: [f64; 5] = std::array::from_fn(|j| tp.iter().map(|p| p[j]).sum::<f64>() / tp.len() as f64);
            let d = pose_dist(&std::array::from_fn(|j| pk[j] - pm[j]));
            wl += d * e;
            wsum += d;
        }
        // Same dot in the training runs, same model.
        let hs = dot_stats(o, c.aspect[*k]);
        for &j in &train {
            let ts = dot_stats(&run_model(&runs[j], mi, cal, TemporalConfig::default()), c.aspect[j]);
            for (i, h) in &hs {
                let Some(s) = ts.get(i).filter(|s| (s.0[0] - h.0[0]).abs() < 1e-6 && (s.0[1] - h.0[1]).abs() < 1e-6) else { continue };
                let dp: [f64; 5] = std::array::from_fn(|q| h.2[q] - s.2[q]);
                let dy = [h.1[0] - s.1[0], h.1[1] - s.1[1]];
                let w = pose_dist(&dp);
                sd_num += w * dy[0].hypot(dy[1]);
                sd_den += w;
                same.push((dp, dy));
            }
        }
        // Head-movement frames of the held-out run: error and slopes within each fixation.
        let mut by_dot: BTreeMap<usize, Vec<&FrameOut>> = BTreeMap::new();
        for f in o.iter().filter(|f| f.phase == Phase::Posture) {
            if let (Some((i, t)), Some(r), Some(_)) = (f.dot, f.raw, f.feat) {
                hm_err.push((r[0] - t[0]).hypot(r[1] - t[1]));
                by_dot.entry(i).or_default().push(f);
            }
        }
        for fs in by_dot.values().filter(|v| v.len() >= 10) {
            let ps: Vec<[f64; 5]> = fs.iter().map(|f| posture(f.feat.as_ref().expect("checked"), c.aspect[*k])).collect();
            let n = fs.len() as f64;
            let pm: [f64; 5] = std::array::from_fn(|j| ps.iter().map(|p| p[j]).sum::<f64>() / n);
            let rm: [f64; 2] = std::array::from_fn(|a| fs.iter().map(|f| f.raw.expect("checked")[a]).sum::<f64>() / n);
            for (f, p) in fs.iter().zip(&ps) {
                let r = f.raw.expect("checked");
                hm_rows.push((std::array::from_fn(|j| p[j] - pm[j]), [r[0] - rm[0], r[1] - rm[1]]));
            }
        }
        // Touch-up frames: leave one touch-up dot out.
        let tdots: Vec<([f64; 2], Vec<[f64; 2]>)> = {
            let mut m: BTreeMap<usize, ([f64; 2], Vec<[f64; 2]>)> = BTreeMap::new();
            for f in o.iter().filter(|f| f.phase == Phase::Touchup) {
                if let (Some((i, t)), Some(r)) = (f.dot, f.raw) {
                    m.entry(i).or_insert((t, Vec::new())).1.push(r);
                }
            }
            m.into_values().filter(|d| d.1.len() >= 5).collect()
        };
        if tdots.len() >= 2 {
            let (mut before, mut after, mut n) = (0.0, 0.0, 0usize);
            for (j, (t, ps)) in tdots.iter().enumerate() {
                let pairs: Vec<([f64; 2], [f64; 2])> = tdots.iter().enumerate().filter(|(q, _)| *q != j).map(|(_, (tt, pp))| (median2(pp), *tt)).collect();
                let kind = if pairs.len() < 3 { 1 } else { 2 };
                let corr = fit_correction(kind, &pairs);
                for p in ps {
                    let q = apply(&corr, *p);
                    before += (p[0] - t[0]).hypot(p[1] - t[1]);
                    after += (q[0] - t[0]).hypot(q[1] - t[1]);
                    n += 1;
                }
            }
            touch.push((before / n as f64, after / n as f64));
        }
    }
    row.loro = per_group.iter().map(|(g, v)| (g.clone(), mean(v))).collect();
    let big: Vec<&String> = c.multi.iter().filter(|g| c.members(g).len() >= 3).collect();
    let cam: Vec<f64> = if big.is_empty() { row.loro.values().copied().collect() } else { big.iter().filter_map(|g| row.loro.get(*g).copied()).collect() };
    row.same_cam = mean(&cam);
    // Counter-rotation from each group's pooled fit.
    let (mut cr, mut apy) = (Vec::new(), Vec::new());
    for g in &c.multi {
        if let Some(cal) = fit(runs, passes, &c.members(g), &c.posture_of(g), hm, cfg) {
            let s = counter_rotation(&cal);
            cr.push(s[0][0].hypot(s[0][1]) + s[1][0].hypot(s[1][1]));
            apy.push(s[1][1]);
        }
    }
    row.analytic_pitch_y = mean(&apy);
    let s1 = if sd_den > 0.0 { sd_num / sd_den } else { f64::NAN };
    let s3 = if wsum > 0.0 { wl / wsum } else { f64::NAN };
    let s2 = mean(&cr);
    row.stress = [(s1 + s2 + s3) / 3.0, s1, s2, s3];
    row.same_dot_slopes = pose_slopes(&same);
    if !hm_err.is_empty() {
        row.hm_phase = Some((mean(&hm_err), pose_slopes(&hm_rows)));
    }
    if !touch.is_empty() {
        row.touch = Some((mean(&touch.iter().map(|t| t.0).collect::<Vec<_>>()), mean(&touch.iter().map(|t| t.1).collect::<Vec<_>>())));
    }
    // Cross between two camera positions, both directions.
    if let Some((a, b)) = &c.cross {
        let mut acc: [Vec<f64>; 3] = Default::default();
        for (src, dst) in [(a, b), (b, a)] {
            let Some(cal) = fit(runs, passes, &c.members(src), &c.posture_of(src), hm, cfg) else { continue };
            for k in c.members(dst) {
                let Some(s) = touch_scores(&run_model(&runs[k], mi, &cal, TemporalConfig::default())) else { continue };
                for (n, kind, e) in s {
                    match (n, kind) {
                        (0, Corr::None) => acc[0].push(e),
                        (1, Corr::Offset) => acc[1].push(e),
                        (3, Corr::Scale) => acc[2].push(e),
                        _ => {}
                    }
                }
            }
        }
        if !acc[0].is_empty() {
            row.cross = Some([mean(&acc[0]), mean(&acc[1]), mean(&acc[2])]);
        }
    }
    row
}

fn opt(v: Option<f64>) -> String {
    v.filter(|x| x.is_finite()).map_or("-".into(), |x| format!("{x:.3}"))
}

/// Entry point (first mode only).
pub(crate) fn run(runs: &[Run], passes: &[CalPass], mi: usize, groups: &[String], as_posture: &[String]) {
    let posture_runs: Vec<usize> = (0..runs.len()).filter(|&k| as_posture.iter().any(|n| !n.is_empty() && runs[k].session.name.ends_with(n.as_str()))).collect();
    let mut labels: Vec<String> = groups.to_vec();
    labels.dedup();
    let mut ctx = Ctx {
        runs,
        passes,
        mi,
        groups,
        aspect: runs.iter().map(|r| f64::from(r.modes[mi].1.frame_size[1]) / f64::from(r.modes[mi].1.frame_size[0].max(1))).collect(),
        posture_runs,
        multi: Vec::new(),
        cross: None,
    };
    ctx.multi = labels.iter().filter(|g| ctx.members(g).len() >= 2).cloned().collect();
    let pair = std::env::var("GAZE_CROSS").unwrap_or_else(|_| "A,N".into());
    let pair: Vec<String> = pair.split(',').map(str::to_string).collect();
    ctx.cross = match pair.as_slice() {
        [a, b] if labels.contains(a) && labels.contains(b) => Some((a.clone(), b.clone())),
        _ => labels.iter().filter(|g| ctx.members(g).len() >= 2).take(2).cloned().collect::<Vec<_>>().try_into().ok().map(|[a, b]: [String; 2]| (a, b)),
    };
    let has_hm = !ctx.posture_runs.is_empty() || runs.iter().any(|r| r.session.frames.iter().any(|f| f.phase == Phase::Posture));
    println!(
        "\n##### posture-model verdict (groups {:?}; head-movement data: {}; cross pair {:?}) #####",
        ctx.multi,
        if has_hm {
            let names: Vec<String> = ctx.posture_runs.iter().map(|&k| short(&runs[k].session.name).to_string()).collect();
            format!("posture frames in the runs{}", if names.is_empty() { String::new() } else { format!(", runs used as head-movement data: {}", names.join(" ")) })
        } else {
            "none".into()
        },
        ctx.cross
    );
    let base = LandmarkCalibrationConfig::default();
    let mut rows = Vec::new();
    for (name, pm) in variants() {
        for hm in if has_hm { vec![false, true] } else { vec![false] } {
            let cfg = study_cfg(&LandmarkCalibrationConfig { posture_model: pm, ..base.clone() });
            let label = if has_hm { format!("{name}{}", if hm { " + head movement" } else { "" }) } else { name.clone() };
            let t0 = std::time::Instant::now();
            let r = evaluate(&ctx, label, &cfg, hm);
            eprintln!("verdict: {} in {:.1} s", r.name, t0.elapsed().as_secs_f64());
            rows.push((pm, hm, r));
        }
    }
    // Table.
    let gl: Vec<String> = ctx.multi.clone();
    println!(
        "{:<58} | {} | same-cam | stress (same-dot, counter-rot, pose-wtd LORO) | y/5deg pitch same-dot, analytic | x/5deg yaw same-dot | cross raw / 1-dot / 3-dot{}{}",
        "variant",
        gl.iter().map(|g| format!("LORO {g:<4}")).collect::<Vec<_>>().join(" | "),
        if has_hm { " | head-movement phase err, y/5deg pitch, x/5deg yaw" } else { "" },
        if rows.iter().any(|r| r.2.touch.is_some()) { " | touch-up LOO before / after" } else { "" }
    );
    for (_, _, r) in &rows {
        let sl = r.same_dot_slopes;
        println!(
            "{:<58} | {} | {:.3}    | {:.3} ({:.3}, {:.3}, {:.3})            | {:+.3}, {:+.3}                  | {:+.3}               | {}{}{}",
            r.name,
            gl.iter().map(|g| format!("{:<9}", opt(r.loro.get(g).copied()))).collect::<Vec<_>>().join(" | "),
            r.same_cam,
            r.stress[0],
            r.stress[1],
            r.stress[2],
            r.stress[3],
            sl.map_or(f64::NAN, |s| s[1]),
            r.analytic_pitch_y,
            sl.map_or(f64::NAN, |s| s[0]),
            r.cross.map_or("-".into(), |c| format!("{:.3} / {:.3} / {:.3}", c[0], c[1], c[2])),
            if has_hm {
                r.hm_phase.map_or(" | -".into(), |(e, s)| format!(" | {e:.3}, {}, {}", opt(s.map(|s| s[1])), opt(s.map(|s| s[0]))))
            } else {
                String::new()
            },
            r.touch.map_or(String::new(), |(b, a)| format!(" | {b:.3} / {a:.3}"))
        );
    }
    // Decision, separately without and with head-movement data.
    for hm in if has_hm { vec![false, true] } else { vec![false] } {
        let set: Vec<&(PostureModel, bool, Row)> = rows.iter().filter(|r| r.1 == hm).collect();
        let Some(free) = set.iter().find(|r| r.0 == PostureModel::SHARP) else { continue };
        let best_cam = set.iter().map(|r| r.2.same_cam).filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
        let within: Vec<&&(PostureModel, bool, Row)> = set.iter().filter(|r| r.2.same_cam <= best_cam + 0.01).collect();
        let Some(pick) = within.iter().min_by(|a, b| a.2.stress[0].total_cmp(&b.2.stress[0])) else { continue };
        let clear = pick.2.stress[0] <= 0.9 * free.2.stress[0];
        println!(
            "verdict{}: best same-camera LORO {:.3}; within 0.01 of it: {}; lowest posture stress among them: {} ({:.3} vs free {:.3}, same-cam LORO {:.3} vs {:.3}) -> {}",
            if has_hm { if hm { " (with head-movement data)" } else { " (without head-movement data)" } } else { "" },
            best_cam,
            within.iter().map(|r| r.2.name.split(':').next().unwrap_or("").to_string()).collect::<Vec<_>>().join(","),
            pick.2.name,
            pick.2.stress[0],
            free.2.stress[0],
            pick.2.same_cam,
            free.2.same_cam,
            if pick.0 == PostureModel::SHARP {
                "keep the free model".to_string()
            } else if clear {
                format!("make '{}' the default", pick.0.name())
            } else {
                "keep the free model (the stress gain is under 10 %)".to_string()
            }
        );
    }
}
