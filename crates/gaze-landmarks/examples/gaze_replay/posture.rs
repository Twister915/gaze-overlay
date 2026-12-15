//! `--posture`: does a pooled calibration hold when the user's posture changes?
//!
//! * **Anatomy** of a pooled fit: coefficients, which input group carries the prediction's
//!   variance, and the shift a 5 degree head turn with counter-rotating eyes produces (eye and
//!   head terms only; physically zero).
//! * **Within-dot posture sensitivity** on real frames: while the user fixates a dot the target
//!   is fixed, so a prediction that moves with the head pose inside a dot's window is posture
//!   error. Regression of the within-dot prediction deviations on the within-dot pose deviations,
//!   per input group (held-out-run models).
//! * **Run-level bias** of each held-out run against its posture difference from the training
//!   runs (geometry: a model that ignores head translation is off by the translation itself).
//! * **Jitter and lag** of the filtered estimate for a few smoothing strengths.
//! * **Touch-up**: correcting a model fitted on other runs with the first 1, 3 or 5 dots of the
//!   held-out run (offset, offset + scale, affine), within and across camera positions.
//! * **Warped frames** (`--posture-warp`): collect frames translated, scaled and rotated before
//!   detection; predicted shift per unit against the geometric bounds.
//!
//! Variants (configurations) are compared side by side; each section prints per variant.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use gaze_landmarks::{
    DetectorOptions, DevicePreference, EyePatch, FaceLandmarks, Frame, GazeEstimator, Input, LandmarkCalibration, LandmarkCalibrationConfig, LandmarkDetector, LandmarkFeatures,
    LandmarkTrackerConfig, TemporalConfig,
};
use gaze_types::{FaceBox, GrayImage};

use super::{CalPass, Phase, Run, nearest_box, pooled, read_pgm, short};

/// Outer eye-corner distance, cm (an interpupillary distance of about 6.3 cm is 0.7 of it).
const EYE_SPAN_CM: f64 = 9.0;
/// Screen width and height, cm, for the plausible sizes of a 3840x2160 monitor at 150 %.
const SCREENS: [(&str, f64, f64); 2] = [("27in", 59.8, 33.6), ("32in", 70.8, 39.9)];
/// Input groups for attribution; the last is everything else (the posture compensation when
/// it is on).
pub(crate) const NG: usize = 6;
const GROUP_NAMES: [&str; NG] = ["eyes", "lids", "head-rot", "head-pos", "appear", "posture"];

fn input_group(i: Input) -> usize {
    match i {
        Input::Openness | Input::UpperLid | Input::LowerLid | Input::IrisVisible => 1,
        Input::Yaw | Input::Pitch => 2,
        Input::HeadX | Input::HeadY | Input::LogScale => 3,
        Input::Appearance(_) => 4,
        _ => 0,
    }
}

/// One frame under one calibration.
#[derive(Clone)]
pub(crate) struct FrameOut {
    pub t: f64,
    pub phase: Phase,
    pub dot: Option<(usize, [f64; 2])>,
    pub raw: Option<[f64; 2]>,
    pub filt: Option<[f64; 2]>,
    pub feat: Option<LandmarkFeatures>,
    /// Per input group, what it adds to `raw`.
    pub contrib: [[f64; 2]; NG],
}

/// The configurations compared.
pub(crate) fn variants(base: &LandmarkCalibrationConfig) -> Vec<(String, LandmarkCalibrationConfig)> {
    use gaze_landmarks::{FeatureSet as F, PostureCompensation, PostureModel};
    // The study of 2026-12-15 compares feature sets under the free head model (--verdict`n    // compares posture models).
    let base = &LandmarkCalibrationConfig { posture_model: PostureModel::SHARP, ..base.clone() };
    let pc = PostureCompensation::default();
    let b = F::EYES | F::OPENNESS;
    let all: Vec<(String, LandmarkCalibrationConfig)> = vec![
        ("free head (PostureModel::SHARP)".into(), base.clone()),
        ("posture compensation (translation + distance, 30 in)".into(), LandmarkCalibrationConfig { posture: Some(pc), ..base.clone() }),
        ("posture compensation + ray angle".into(), LandmarkCalibrationConfig { posture: Some(PostureCompensation { ray_angle: true, ..pc }), ..base.clone() }),
        ("per-run offsets".into(), LandmarkCalibrationConfig { run_offsets: true, ..base.clone() }),
        ("posture compensation + per-run offsets".into(), LandmarkCalibrationConfig { posture: Some(pc), run_offsets: true, ..base.clone() }),
        ("no head rotation (eyes+openness+appearance)".into(), LandmarkCalibrationConfig { feature_sets: vec![b | F::APPEARANCE, b], ..base.clone() }),
        (
            "geometric+eye-gain+openness+appearance".into(),
            LandmarkCalibrationConfig { feature_sets: vec![F::GEOMETRIC | F::EYE_GAIN | F::OPENNESS | F::APPEARANCE, F::GEOMETRIC | F::EYE_GAIN | F::OPENNESS], ..base.clone() },
        ),
        ("posture compensation, translation only".into(), LandmarkCalibrationConfig { posture: Some(PostureCompensation { distance: false, ..pc }), ..base.clone() }),
    ];
    // GAZE_POSTURE_VARIANTS=0,1,3 picks a subset.
    match std::env::var("GAZE_POSTURE_VARIANTS") {
        Ok(s) => {
            let pick: Vec<usize> = s.split(',').filter_map(|v| v.trim().parse().ok()).collect();
            all.into_iter().enumerate().filter(|(i, _)| pick.contains(i)).map(|(_, v)| v).collect()
        }
        Err(_) => all,
    }
}

/// A study configuration: lenient (never refused), no nested error (speed).
pub(crate) fn study_cfg(base: &LandmarkCalibrationConfig) -> LandmarkCalibrationConfig {
    LandmarkCalibrationConfig { nested: false, max_mean_error: f32::INFINITY, max_relative_error: f32::INFINITY, ..base.clone() }
}

pub(crate) fn fit_on(runs: &[Run], passes: &[CalPass], train: &[usize], cfg: &LandmarkCalibrationConfig) -> Option<LandmarkCalibration> {
    let train: Vec<usize> = train.iter().copied().filter(|&k| passes[k].builder.is_some()).collect();
    if train.is_empty() {
        return None;
    }
    pooled(runs, passes, &train, cfg).fit().ok().map(|(c, _)| c)
}

/// Per group, what the inputs add to `raw`; the last group is the rest (intercept included).
fn contrib_of(cal: &LandmarkCalibration, f: &LandmarkFeatures, p: Option<&EyePatch>, raw: [f64; 2]) -> [[f64; 2]; NG] {
    let mut c = [[0.0; 2]; NG];
    if let Some(v) = cal.input_contributions(f, p) {
        for (i, d) in v {
            let g = input_group(i);
            c[g][0] += d[0];
            c[g][1] += d[1];
        }
    }
    for a in 0..2 {
        c[NG - 1][a] = raw[a] - (0..NG - 1).map(|g| c[g][a]).sum::<f64>();
    }
    c
}

/// Every frame of `run` through the estimator with `cal` loaded.
pub(crate) fn run_model(run: &Run, mi: usize, cal: &LandmarkCalibration, temporal: TemporalConfig) -> Vec<FrameOut> {
    let det = &run.modes[mi].1;
    let mut g = GazeEstimator::new(LandmarkTrackerConfig { temporal, ..LandmarkTrackerConfig::default() });
    g.set_calibration(cal.clone());
    run.session
        .frames
        .iter()
        .enumerate()
        .map(|(k, f)| {
            let o = g.step_with_patch(det.landmarks[k].as_ref(), det.eye[k], det.frame_size, det.faces[k], f.t);
            let raw = o.debug.raw_gaze.map(|r| [f64::from(r[0]), f64::from(r[1])]);
            let (feat, contrib) = match (&o.observation, raw) {
                (Some(ob), Some(r)) => (Some(ob.features), contrib_of(cal, &ob.features, ob.patch.as_ref(), r)),
                _ => (None, [[0.0; 2]; NG]),
            };
            FrameOut {
                t: f.t,
                phase: f.phase,
                dot: f.dot.map(|(i, p)| (i, [f64::from(p[0]), f64::from(p[1])])),
                raw,
                filt: o.gaze.map(|e| [f64::from(e.pos[0]), f64::from(e.pos[1])]),
                feat,
                contrib,
            }
        })
        .collect()
}

/// Posture of one frame: [yaw deg, pitch deg, head x cm, head y cm, ln distance %] with the
/// cm scale of the frame (eye span 9 cm), `aspect` = frame height / width.
pub(crate) fn posture(f: &LandmarkFeatures, aspect: f64) -> [f64; 5] {
    let fw_cm = EYE_SPAN_CM * f64::from(f.yaw).cos() / f64::from(f.log_scale).exp();
    [
        f64::from(f.yaw).to_degrees(),
        f64::from(f.pitch).to_degrees(),
        f64::from(f.head_position[0]) * fw_cm,
        f64::from(f.head_position[1]) * fw_cm * aspect,
        -100.0 * f64::from(f.log_scale),
    ]
}

/// Least squares `y ≈ X b` (no intercept; columns centred by the caller). `None` if singular.
pub(crate) fn ols(x: &[Vec<f64>], y: &[f64]) -> Option<Vec<f64>> {
    let p = x.first()?.len();
    let mut a = vec![vec![0.0; p + 1]; p];
    for (r, &v) in x.iter().zip(y) {
        for i in 0..p {
            for j in 0..p {
                a[i][j] += r[i] * r[j];
            }
            a[i][p] += r[i] * v;
        }
    }
    // Small ridge for stability (inputs are degrees / cm / %, so 1e-6 is negligible).
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += 1e-6;
    }
    for c in 0..p {
        let piv = (c..p).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        a.swap(c, piv);
        if a[c][c].abs() < 1e-12 {
            return None;
        }
        for r in 0..p {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in c..=p {
                    a[r][k] -= f * a[c][k];
                }
            }
        }
    }
    Some((0..p).map(|i| a[i][p] / a[i][i]).collect())
}

pub(crate) fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

/// Runs of the same group with a builder, without `held`.
fn others(passes: &[CalPass], groups: &[String], held: usize) -> Vec<usize> {
    (0..groups.len()).filter(|&k| k != held && groups[k] == groups[held] && passes[k].builder.is_some()).collect()
}

/// Held-out-run models: for each run of a group with two or more runs, the fit on the others.
fn loro_models(runs: &[Run], passes: &[CalPass], groups: &[String], cfg: &LandmarkCalibrationConfig) -> Vec<Option<LandmarkCalibration>> {
    (0..runs.len()).map(|h| fit_on(runs, passes, &others(passes, groups, h), cfg)).collect()
}

pub(crate) struct Ctx<'a> {
    pub runs: &'a [Run],
    pub passes: &'a [CalPass],
    pub mi: usize,
    pub groups: &'a [String],
    pub model: &'a Path,
    pub device: DevicePreference,
    pub warp: bool,
}

/// Entry point.
pub(crate) fn study(ctx: &Ctx<'_>, variants: &[(String, LandmarkCalibrationConfig)]) {
    let (runs, passes, groups, mi) = (ctx.runs, ctx.passes, ctx.groups, ctx.mi);
    let aspect: Vec<f64> = runs.iter().map(|r| f64::from(r.modes[mi].1.frame_size[1]) / f64::from(r.modes[mi].1.frame_size[0].max(1))).collect();
    let mut labels: Vec<String> = groups.to_vec();
    labels.dedup();
    let multi: Vec<String> = labels.iter().filter(|g| groups.iter().filter(|x| x == g).count() >= 2).cloned().collect();
    println!("\n##### posture study (groups with two or more runs: {multi:?}) #####");
    let warped = if ctx.warp { Some(warp_detect(ctx)) } else { None };
    for (vname, vcfg) in variants {
        let cfg = study_cfg(vcfg);
        let t0 = Instant::now();
        let loro = loro_models(runs, passes, groups, &cfg);
        let outs: Vec<Option<Vec<FrameOut>>> = runs.iter().zip(&loro).map(|(r, c)| c.as_ref().map(|c| run_model(r, mi, c, TemporalConfig::default()))).collect();
        println!("\n=== variant: {vname} (held-out-run models in {:.1} s) ===", t0.elapsed().as_secs_f64());

        // --- Leave-one-run-out accuracy per group (raw per-frame and filtered).
        println!("leave-one-run-out per held-out run (collect frames; raw = per-frame model output, filt = what the app draws): mean error / rms x / rms y / bias x,y");
        for g in &multi {
            let mut line = Vec::new();
            let mut all = Vec::new();
            for (k, o) in outs.iter().enumerate() {
                let (Some(o), true) = (o, &groups[k] == g) else { continue };
                let e = errors(o);
                all.push(e);
                line.push(format!("{} raw {:.3} filt {:.3} (x {:.3} y {:.3}; bias {:+.3},{:+.3})", short(&runs[k].session.name), e.raw, e.filt, e.rms[0], e.rms[1], e.bias[0], e.bias[1]));
            }
            println!(
                "  [{g}] mean raw {:.3} filt {:.3} rms x {:.3} y {:.3} | {}",
                mean(&all.iter().map(|e| e.raw).collect::<Vec<_>>()),
                mean(&all.iter().map(|e| e.filt).collect::<Vec<_>>()),
                mean(&all.iter().map(|e| e.rms[0]).collect::<Vec<_>>()),
                mean(&all.iter().map(|e| e.rms[1]).collect::<Vec<_>>()),
                line.join(" | ")
            );
        }

        // --- Anatomy of the full pooled fit per group.
        for g in &multi {
            let members: Vec<usize> = (0..runs.len()).filter(|&k| &groups[k] == g).collect();
            let Some(cal) = fit_on(runs, passes, &members, &cfg) else { continue };
            anatomy(g, &cal, &members.iter().map(|&k| run_model(&runs[k], mi, &cal, TemporalConfig::default())).collect::<Vec<_>>());
        }

        // --- Within-dot posture sensitivity (held-out-run models).
        println!("within-dot posture sensitivity (held-out-run models; target fixed inside a dot's window, so the physical answer is 0): slope of the prediction per 5 deg yaw / 5 deg pitch / 2 cm head x / 2 cm head y / 5 % distance, [x, y] screen units; then the within-dot SD of each pose value and the share of the within-dot prediction variance the pose explains");
        for g in &multi {
            let mut rows = Vec::new();
            for (k, o) in outs.iter().enumerate() {
                if let (Some(o), true) = (o, &groups[k] == g) {
                    within_dot_rows(o, aspect[k], &mut rows);
                }
            }
            within_dot_report(g, &rows);
        }

        // --- Run-level bias against posture difference.
        run_bias(runs, passes, groups, &multi, &outs, &aspect, mi, &cfg);

        // --- Same dot, different posture (between runs).
        same_dot(runs, groups, &multi, &loro, &outs, &aspect, mi);

        // --- The head-turning run as extra training data.
        head_turning(runs, passes, groups, mi, &cfg);

        // --- Jitter and lag (the model does not change the trade-off much: first variant only).
        if std::ptr::eq(vname, &variants[0].0) {
            jitter(runs, groups, &multi, &loro, mi);
        }

        // --- Touch-up.
        touch_up(runs, passes, groups, &labels, &outs, mi, &cfg);

        // --- Warped frames.
        if let Some(w) = &warped {
            warp_report(ctx, w, &cfg, &aspect);
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Errs {
    pub raw: f64,
    pub filt: f64,
    pub rms: [f64; 2],
    pub bias: [f64; 2],
}

/// Collect-frame errors: mean Euclidean raw and filtered, raw rms per axis, mean of the per-dot
/// mean raw residuals.
pub(crate) fn errors(o: &[FrameOut]) -> Errs {
    let (mut raw, mut filt, mut sq, mut nr, mut nf) = (0.0, 0.0, [0.0; 2], 0usize, 0usize);
    let mut per_dot: BTreeMap<usize, ([f64; 2], f64)> = BTreeMap::new();
    for f in o {
        let (Phase::Collect, Some((i, t))) = (f.phase, f.dot) else { continue };
        if let Some(r) = f.raw {
            let d = [r[0] - t[0], r[1] - t[1]];
            raw += d[0].hypot(d[1]);
            sq = [sq[0] + d[0] * d[0], sq[1] + d[1] * d[1]];
            nr += 1;
            let e = per_dot.entry(i).or_default();
            e.0 = [e.0[0] + d[0], e.0[1] + d[1]];
            e.1 += 1.0;
        }
        if let Some(p) = f.filt {
            filt += (p[0] - t[0]).hypot(p[1] - t[1]);
            nf += 1;
        }
    }
    let nd = per_dot.len().max(1) as f64;
    let b = per_dot.values().fold([0.0; 2], |s, (v, n)| [s[0] + v[0] / n, s[1] + v[1] / n]);
    Errs {
        raw: raw / nr.max(1) as f64,
        filt: filt / nf.max(1) as f64,
        rms: [(sq[0] / nr.max(1) as f64).sqrt(), (sq[1] / nr.max(1) as f64).sqrt()],
        bias: [b[0] / nd, b[1] / nd],
    }
}

fn anatomy(g: &str, cal: &LandmarkCalibration, outs: &[Vec<FrameOut>]) {
    let coefs: Vec<String> = cal.coefficients().iter().filter(|(i, _)| !matches!(i, Input::Appearance(_))).map(|(i, c)| format!("{} [{:+.3}, {:+.3}]", i.name(), c[0], c[1])).collect();
    println!("anatomy [{g}] pooled fit on all its runs: {} lambda {:.0e}; coefficients {}", cal.feature_set().name(), cal.lambda(), coefs.join(", "));
    // Share of the prediction variance per group: cov(group, prediction) / var(prediction), over
    // the training collect frames (sums to 1 per axis).
    let mut cs: Vec<([[f64; 2]; NG], [f64; 2])> = Vec::new();
    for o in outs {
        for f in o {
            if let (Phase::Collect, Some(r)) = (f.phase, f.raw) {
                cs.push((f.contrib, r));
            }
        }
    }
    let n = cs.len().max(1) as f64;
    let mut parts = Vec::new();
    for axis in 0..2 {
        let pm = cs.iter().map(|c| c.1[axis]).sum::<f64>() / n;
        let var = cs.iter().map(|c| (c.1[axis] - pm).powi(2)).sum::<f64>() / n;
        let shares: Vec<String> = (0..NG)
            .map(|gi| {
                let gm = cs.iter().map(|c| c.0[gi][axis]).sum::<f64>() / n;
                let cov = cs.iter().map(|c| (c.0[gi][axis] - gm) * (c.1[axis] - pm)).sum::<f64>() / n;
                let sd = (cs.iter().map(|c| (c.0[gi][axis] - gm).powi(2)).sum::<f64>() / n).sqrt();
                format!("{} {:+.2} (sd {:.3})", GROUP_NAMES[gi], cov / var.max(1e-12), sd)
            })
            .collect();
        parts.push(format!("{}: {}", ["x", "y"][axis], shares.join(", ")));
    }
    println!("  variance share of the prediction (cov with the prediction / its variance; sd of the group's contribution): {}", parts.join(" | "));
    // Head turn of 5 degrees with the eyes counter-rotating (eye-in-head angle = 2.5 x iris offset,
    // see features::EYE_GAIN): eye and head-rotation terms only.
    let c = |i: Input| cal.coefficients().iter().find(|(x, _)| *x == i).map_or([0.0; 2], |(_, c)| *c);
    let d = 5f64.to_radians();
    let yaw = [c(Input::Yaw)[0] * d - c(Input::HMean)[0] * d / 2.5, c(Input::Yaw)[1] * d - c(Input::HMean)[1] * d / 2.5];
    let pitch = [c(Input::Pitch)[0] * d - c(Input::VMean)[0] * d / 2.5, c(Input::Pitch)[1] * d - c(Input::VMean)[1] * d / 2.5];
    let head_only = [c(Input::Yaw)[0] * d, c(Input::Pitch)[1] * d];
    let eye_only = [c(Input::HMean)[0] * d / 2.5, c(Input::VMean)[1] * d / 2.5];
    println!(
        "  5 deg head turn, eyes counter-rotating (physically 0; eye + head-rotation terms, appearance not included): yaw -> [{:+.3}, {:+.3}], pitch -> [{:+.3}, {:+.3}]; for scale: 5 deg of eye rotation alone moves x {:.3} / y {:.3}, of head rotation alone x {:.3} / y {:.3}; geometric 5 deg at about 60 cm: x {:.3}..{:.3}, y {:.3}..{:.3}",
        yaw[0],
        yaw[1],
        pitch[0],
        pitch[1],
        eye_only[0],
        eye_only[1],
        head_only[0],
        head_only[1],
        60.0 * d.tan() / SCREENS[1].1,
        60.0 * d.tan() / SCREENS[0].1,
        60.0 * d.tan() / SCREENS[1].2,
        60.0 * d.tan() / SCREENS[0].2
    );
}

/// Rows (pose deviation [5], prediction deviation [2], group deviations [5][2]) from the dots of one run.
type WRow = ([f64; 5], [f64; 2], [[f64; 2]; NG]);

fn within_dot_rows(o: &[FrameOut], aspect: f64, rows: &mut Vec<WRow>) {
    let mut by_dot: BTreeMap<usize, Vec<&FrameOut>> = BTreeMap::new();
    for f in o {
        if let (Phase::Collect, Some((i, _)), Some(_), Some(_)) = (f.phase, f.dot, f.raw, f.feat) {
            by_dot.entry(i).or_default().push(f);
        }
    }
    for fs in by_dot.values() {
        if fs.len() < 5 {
            continue;
        }
        let n = fs.len() as f64;
        let ps: Vec<[f64; 5]> = fs.iter().map(|f| posture(f.feat.as_ref().expect("checked"), aspect)).collect();
        let pm: [f64; 5] = std::array::from_fn(|j| ps.iter().map(|p| p[j]).sum::<f64>() / n);
        let rm: [f64; 2] = std::array::from_fn(|a| fs.iter().map(|f| f.raw.expect("checked")[a]).sum::<f64>() / n);
        let cm: [[f64; 2]; NG] = std::array::from_fn(|g| std::array::from_fn(|a| fs.iter().map(|f| f.contrib[g][a]).sum::<f64>() / n));
        for (f, p) in fs.iter().zip(&ps) {
            let r = f.raw.expect("checked");
            rows.push((
                std::array::from_fn(|j| p[j] - pm[j]),
                [r[0] - rm[0], r[1] - rm[1]],
                std::array::from_fn(|g| [f.contrib[g][0] - cm[g][0], f.contrib[g][1] - cm[g][1]]),
            ));
        }
    }
}

fn within_dot_report(g: &str, rows: &[WRow]) {
    if rows.len() < 20 {
        return;
    }
    let x: Vec<Vec<f64>> = rows.iter().map(|r| r.0.to_vec()).collect();
    let units = [5.0, 5.0, 2.0, 2.0, 5.0];
    let sd: Vec<f64> = (0..5).map(|j| (rows.iter().map(|r| r.0[j] * r.0[j]).sum::<f64>() / rows.len() as f64).sqrt()).collect();
    let mut out = Vec::new();
    for axis in 0..2 {
        let y: Vec<f64> = rows.iter().map(|r| r.1[axis]).collect();
        let Some(b) = ols(&x, &y) else { continue };
        let fitted: Vec<f64> = x.iter().map(|r| r.iter().zip(&b).map(|(a, c)| a * c).sum()).collect();
        let vy = y.iter().map(|v| v * v).sum::<f64>();
        let vf = y.iter().zip(&fitted).map(|(a, f)| (a - f).powi(2)).sum::<f64>();
        let per_group: Vec<String> = (0..NG)
            .map(|gi| {
                let yg: Vec<f64> = rows.iter().map(|r| r.2[gi][axis]).collect();
                let bg = ols(&x, &yg).unwrap_or_else(|| vec![f64::NAN; 5]);
                format!("{} [{}]", GROUP_NAMES[gi], bg.iter().zip(units).map(|(c, u)| format!("{:+.3}", c * u)).collect::<Vec<_>>().join(" "))
            })
            .collect();
        out.push(format!(
            "{}: [{}] R2 {:.2}; by group {}",
            ["x", "y"][axis],
            b.iter().zip(units).map(|(c, u)| format!("{:+.3}", c * u)).collect::<Vec<_>>().join(" "),
            1.0 - vf / vy.max(1e-12),
            per_group.join(", ")
        ));
    }
    println!("  [{g}] {} frames; pose SD within dots: yaw {:.1} deg, pitch {:.1} deg, x {:.2} cm, y {:.2} cm, distance {:.1} %", rows.len(), sd[0], sd[1], sd[2], sd[3], sd[4]);
    for o in out {
        println!("    {o}");
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bias(runs: &[Run], passes: &[CalPass], groups: &[String], multi: &[String], outs: &[Option<Vec<FrameOut>>], aspect: &[f64], mi: usize, cfg: &LandmarkCalibrationConfig) {
    let _ = (passes, mi, cfg);
    // Run medians of the posture over collect frames.
    let med = |o: &[FrameOut], a: f64| -> Option<[f64; 5]> {
        let ps: Vec<[f64; 5]> = o.iter().filter(|f| f.phase == Phase::Collect).filter_map(|f| f.feat.as_ref().map(|x| posture(x, a))).collect();
        (ps.len() > 10).then(|| {
            std::array::from_fn(|j| {
                let mut v: Vec<f64> = ps.iter().map(|p| p[j]).collect();
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            })
        })
    };
    // Posture of every run (from its own run with any model: features do not depend on it).
    let pose: Vec<Option<[f64; 5]>> = outs.iter().zip(aspect).map(|(o, &a)| o.as_ref().and_then(|o| med(o, a))).collect();
    println!("run-level bias of each held-out run against its posture minus the mean posture of its training runs (geometry: an eye-only model is off by +dx/W in x and -dy/H in y for a head translation dx, dy; W 59.8-70.8 cm, H 33.6-39.9 cm):");
    let mut rows = Vec::new();
    for g in multi {
        for k in (0..runs.len()).filter(|&k| &groups[k] == g) {
            let (Some(o), Some(pk)) = (&outs[k], pose[k]) else { continue };
            let tr: Vec<[f64; 5]> = (0..runs.len()).filter(|&j| j != k && &groups[j] == g).filter_map(|j| pose[j]).collect();
            if tr.is_empty() {
                continue;
            }
            let pm: [f64; 5] = std::array::from_fn(|j| tr.iter().map(|p| p[j]).sum::<f64>() / tr.len() as f64);
            let d: [f64; 5] = std::array::from_fn(|j| pk[j] - pm[j]);
            let e = errors(o);
            println!(
                "  [{g}] {}: bias x {:+.3} y {:+.3} (mean error raw {:.3}) | d yaw {:+.1} deg, d pitch {:+.1} deg, dx {:+.1} cm, dy {:+.1} cm, d distance {:+.1} % | eye-only geometry x {:+.3}..{:+.3}, y {:+.3}..{:+.3}",
                short(&runs[k].session.name),
                e.bias[0],
                e.bias[1],
                e.raw,
                d[0],
                d[1],
                d[2],
                d[3],
                d[4],
                d[2] / SCREENS[1].1,
                d[2] / SCREENS[0].1,
                -d[3] / SCREENS[1].2,
                -d[3] / SCREENS[0].2
            );
            rows.push((d, e.bias));
        }
    }
    if rows.len() >= 4 {
        let fit = |cols: &[usize], axis: usize| {
            let x: Vec<Vec<f64>> = rows.iter().map(|r| cols.iter().map(|&c| r.0[c]).collect()).collect();
            let y: Vec<f64> = rows.iter().map(|r| r.1[axis]).collect();
            ols(&x, &y)
        };
        let bx = fit(&[2, 0], 0).unwrap_or_default();
        let by = fit(&[3, 1, 4], 1).unwrap_or_default();
        println!(
            "  across {} held-out runs (no intercept): bias x per cm of dx {:+.4}, per deg of d yaw {:+.4} | bias y per cm of dy {:+.4}, per deg of d pitch {:+.4}, per % distance {:+.4} | eye-only geometry: x +{:.4}..+{:.4}/cm, y -{:.4}..-{:.4}/cm",
            rows.len(),
            bx.first().copied().unwrap_or(f64::NAN),
            bx.get(1).copied().unwrap_or(f64::NAN),
            by.first().copied().unwrap_or(f64::NAN),
            by.get(1).copied().unwrap_or(f64::NAN),
            by.get(2).copied().unwrap_or(f64::NAN),
            1.0 / SCREENS[1].1,
            1.0 / SCREENS[0].1,
            1.0 / SCREENS[1].2,
            1.0 / SCREENS[0].2
        );
    }
}

/// Per dot of one run: (target, mean raw, mean posture, mean group contributions).
pub(crate) type DotStat = ([f64; 2], [f64; 2], [f64; 5], [[f64; 2]; NG]);

pub(crate) fn dot_stats(o: &[FrameOut], aspect: f64) -> BTreeMap<usize, DotStat> {
    let mut acc: BTreeMap<usize, (DotStat, f64)> = BTreeMap::new();
    for f in o {
        let (Phase::Collect, Some((i, t)), Some(r), Some(feat)) = (f.phase, f.dot, f.raw, f.feat.as_ref()) else { continue };
        let p = posture(feat, aspect);
        let e = acc.entry(i).or_insert(((t, [0.0; 2], [0.0; 5], [[0.0; 2]; NG]), 0.0));
        e.1 += 1.0;
        for a in 0..2 {
            e.0.1[a] += r[a];
            for g in 0..NG {
                e.0.3[g][a] += f.contrib[g][a];
            }
        }
        for j in 0..5 {
            e.0.2[j] += p[j];
        }
    }
    acc.into_iter()
        .filter(|(_, (_, n))| *n >= 5.0)
        .map(|(i, (s, n))| (i, (s.0, s.1.map(|v| v / n), s.2.map(|v| v / n), s.3.map(|g| g.map(|v| v / n)))))
        .collect()
}

/// The same dot seen in different postures: for each held-out run and dot, its mean prediction
/// minus the training runs' mean prediction at that dot (same model), against its posture minus
/// theirs. The target is the same, so the physical answer is 0 for every pose change; a slope is
/// posture error (real head motion with the eyes counter-rotating, unlike the warped frames).
#[allow(clippy::too_many_arguments)]
fn same_dot(runs: &[Run], groups: &[String], multi: &[String], loro: &[Option<LandmarkCalibration>], outs: &[Option<Vec<FrameOut>>], aspect: &[f64], mi: usize) {
    let mut rows: Vec<WRow> = Vec::new();
    for (k, cal) in loro.iter().enumerate() {
        let (Some(cal), Some(ok)) = (cal, &outs[k]) else { continue };
        if !multi.contains(&groups[k]) {
            continue;
        }
        let held = dot_stats(ok, aspect[k]);
        let train: Vec<BTreeMap<usize, DotStat>> =
            (0..runs.len()).filter(|&j| j != k && groups[j] == groups[k]).map(|j| dot_stats(&run_model(&runs[j], mi, cal, TemporalConfig::default()), aspect[j])).collect();
        for (i, h) in &held {
            let refs: Vec<&DotStat> = train.iter().filter_map(|t| t.get(i)).filter(|s| (s.0[0] - h.0[0]).abs() < 1e-6 && (s.0[1] - h.0[1]).abs() < 1e-6).collect();
            if refs.is_empty() {
                continue;
            }
            let n = refs.len() as f64;
            let rp: [f64; 5] = std::array::from_fn(|j| refs.iter().map(|s| s.2[j]).sum::<f64>() / n);
            let rr: [f64; 2] = std::array::from_fn(|a| refs.iter().map(|s| s.1[a]).sum::<f64>() / n);
            let rc: [[f64; 2]; NG] = std::array::from_fn(|g| std::array::from_fn(|a| refs.iter().map(|s| s.3[g][a]).sum::<f64>() / n));
            rows.push((
                std::array::from_fn(|j| h.2[j] - rp[j]),
                [h.1[0] - rr[0], h.1[1] - rr[1]],
                std::array::from_fn(|g| [h.3[g][0] - rc[g][0], h.3[g][1] - rc[g][1]]),
            ));
        }
    }
    println!("same dot, different posture (held-out run vs its training runs at the same dot, same model; physical answer 0): slope per 5 deg yaw / 5 deg pitch / 2 cm head x / 2 cm head y / 5 % distance");
    within_dot_report("all groups", &rows);
}

/// Group A has a run in which the user turned the head a lot (043128): does adding it to the
/// training runs help the natural runs (a real, if confounded, stand-in for a head-movement
/// phase)?
fn head_turning(runs: &[Run], passes: &[CalPass], groups: &[String], mi: usize, cfg: &LandmarkCalibrationConfig) {
    let Some(h) = runs.iter().position(|r| r.session.name.ends_with("043128")) else { return };
    let mut line = Vec::new();
    for k in (0..runs.len()).filter(|&k| k != h && groups[k] == groups[h]) {
        let base: Vec<usize> = (0..runs.len()).filter(|&j| j != k && j != h && groups[j] == groups[h]).collect();
        let with: Vec<usize> = base.iter().copied().chain([h]).collect();
        let e = |train: &[usize]| fit_on(runs, passes, train, cfg).map(|c| errors(&run_model(&runs[k], mi, &c, TemporalConfig::default())));
        // The head-turning run as head-movement samples (every training fold, never scored).
        let hm = |weight: f64| {
            let cfg = LandmarkCalibrationConfig { posture_weight: weight, ..cfg.clone() };
            let mut b = crate::pooled(runs, passes, &base, &cfg);
            let rk = *passes[h].builder.as_ref()?.reference();
            b.begin_run(rk);
            for (f, o) in runs[h].session.frames.iter().zip(&passes[h].outs) {
                if f.phase == Phase::Collect
                    && let (Some((_, pos)), Some(obs)) = (f.dot, o.observation.as_ref())
                    && obs.reference_id == rk.id
                {
                    let _ = b.add_posture_sample(pos, obs);
                }
            }
            b.fit().ok().map(|(c, _)| errors(&run_model(&runs[k], mi, &c, TemporalConfig::default())))
        };
        if let (Some(a), Some(b), Some(c1), Some(c3)) = (e(&base), e(&with), hm(1.0), hm(3.0)) {
            line.push(format!(
                "{}: without {:.3} (x {:.3} y {:.3}) | as a run {:.3} (x {:.3} y {:.3}) | as head-movement samples, weight 1 {:.3} (x {:.3} y {:.3}), weight 3 {:.3} (x {:.3} y {:.3})",
                short(&runs[k].session.name),
                a.raw,
                a.rms[0],
                a.rms[1],
                b.raw,
                b.rms[0],
                b.rms[1],
                c1.raw,
                c1.rms[0],
                c1.rms[1],
                c3.raw,
                c3.rms[0],
                c3.rms[1]
            ));
        }
    }
    println!("head-turning run 043128 added to the natural runs' training data (raw error on the held-out natural run): {}", line.join(" || "));
}

fn jitter(runs: &[Run], groups: &[String], multi: &[String], loro: &[Option<LandmarkCalibration>], mi: usize) {
    println!("jitter and lag (held-out-run models, groups {multi:?}): smoothing strength -> filtered collect error, within-dot SD x / y (filtered, raw), median lag of the filtered estimate behind the raw one at the 50 % point of each dot change");
    for s in [0.0f32, 0.3, 0.5, 0.6, 0.7, 0.8] {
        let temporal = TemporalConfig::with_smoothing(s);
        let (mut err, mut sdf, mut sdr, mut lags) = (Vec::new(), [Vec::new(), Vec::new()], [Vec::new(), Vec::new()], Vec::new());
        for (k, c) in loro.iter().enumerate() {
            let Some(c) = c else { continue };
            if !multi.contains(&groups[k]) {
                continue;
            }
            let o = run_model(&runs[k], mi, c, temporal);
            err.push(errors(&o).filt);
            let mut by_dot: BTreeMap<usize, Vec<&FrameOut>> = BTreeMap::new();
            for f in &o {
                if let (Phase::Collect, Some((i, _))) = (f.phase, f.dot) {
                    by_dot.entry(i).or_default().push(f);
                }
            }
            for fs in by_dot.values() {
                for axis in 0..2 {
                    for (src, out) in [(0, &mut sdf[axis]), (1, &mut sdr[axis])] {
                        let v: Vec<f64> = fs.iter().filter_map(|f| if src == 0 { f.filt } else { f.raw }).map(|p| p[axis]).collect();
                        if v.len() > 3 {
                            let m = mean(&v);
                            out.push((v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt());
                        }
                    }
                }
            }
            // Lag: from each dot change (first travel frame) the first time the raw / filtered
            // estimate is past the middle of the segment from the previous to the next dot.
            let mut prev: Option<[f64; 2]> = None;
            let mut i = 0;
            while i < o.len() {
                let f = &o[i];
                if let (Phase::Travel, Some((_, next)), Some(a)) = (f.phase, f.dot, prev) {
                    let ab = [next[0] - a[0], next[1] - a[1]];
                    let l2 = ab[0] * ab[0] + ab[1] * ab[1];
                    if l2 > 0.01 {
                        let past = |p: [f64; 2]| ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2 > 0.5;
                        let mut j = i;
                        let (mut tr, mut tf) = (None, None);
                        while j < o.len() && o[j].dot.map(|d| d.1) == Some(next) {
                            if tr.is_none() && o[j].raw.is_some_and(past) {
                                tr = Some(o[j].t);
                            }
                            if tf.is_none() && o[j].filt.is_some_and(past) {
                                tf = Some(o[j].t);
                            }
                            j += 1;
                        }
                        if let (Some(r), Some(f)) = (tr, tf) {
                            lags.push((f - r) * 1e3);
                        }
                        prev = Some(next);
                        i = j;
                        continue;
                    }
                }
                if let (Phase::Collect, Some((_, t))) = (f.phase, f.dot) {
                    prev = Some(t);
                }
                i += 1;
            }
        }
        let mut l = lags.clone();
        l.sort_by(f64::total_cmp);
        println!(
            "  smoothing {s:.1} (process noise {:.4}): error {:.3}, SD filtered x {:.4} y {:.4}, raw x {:.4} y {:.4}, lag {:.0} ms (p75 {:.0}, {} changes)",
            temporal.process_noise,
            mean(&err),
            mean(&sdf[0]),
            mean(&sdf[1]),
            mean(&sdr[0]),
            mean(&sdr[1]),
            l.get(l.len() / 2).copied().unwrap_or(f64::NAN),
            l.get(l.len() * 3 / 4).copied().unwrap_or(f64::NAN),
            l.len()
        );
    }
}

/// Correction `out = rows · [1, x, y]` from touch-up pairs (prediction, target).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Corr {
    None,
    Offset,
    Scale,
    Affine,
}

/// Fits a correction; scale and affine are shrunk towards the identity (prior SD 0.15 on the
/// gains, 0.03 screen units residual), so that a few dots cannot produce a wild map.
pub(crate) fn fit_correction(kind: u8, pairs: &[([f64; 2], [f64; 2])]) -> [[f64; 3]; 2] {
    let n = pairs.len() as f64;
    let id = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if pairs.is_empty() || kind == 0 {
        return id;
    }
    let pm = [pairs.iter().map(|p| p.0[0]).sum::<f64>() / n, pairs.iter().map(|p| p.0[1]).sum::<f64>() / n];
    let tm = [pairs.iter().map(|p| p.1[0]).sum::<f64>() / n, pairs.iter().map(|p| p.1[1]).sum::<f64>() / n];
    let lam = (0.03f64 / 0.15).powi(2);
    let mut out = id;
    for o in 0..2 {
        let b: [f64; 2] = match kind {
            1 => [if o == 0 { 1.0 } else { 0.0 }, if o == 1 { 1.0 } else { 0.0 }],
            2 => {
                let sxy: f64 = pairs.iter().map(|p| (p.0[o] - pm[o]) * (p.1[o] - tm[o])).sum();
                let sxx: f64 = pairs.iter().map(|p| (p.0[o] - pm[o]).powi(2)).sum();
                let g = (sxy + lam) / (sxx + lam);
                if o == 0 { [g, 0.0] } else { [0.0, g] }
            }
            _ => {
                let mut s = [[lam, 0.0], [0.0, lam]];
                let mut r = [if o == 0 { lam } else { 0.0 }, if o == 1 { lam } else { 0.0 }];
                for p in pairs {
                    let d = [p.0[0] - pm[0], p.0[1] - pm[1]];
                    for i in 0..2 {
                        for j in 0..2 {
                            s[i][j] += d[i] * d[j];
                        }
                        r[i] += d[i] * (p.1[o] - tm[o]);
                    }
                }
                let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
                [(s[1][1] * r[0] - s[0][1] * r[1]) / det, (s[0][0] * r[1] - s[1][0] * r[0]) / det]
            }
        };
        out[o] = [tm[o] - b[0] * pm[0] - b[1] * pm[1], b[0], b[1]];
    }
    out
}

pub(crate) fn apply(c: &[[f64; 3]; 2], p: [f64; 2]) -> [f64; 2] {
    [c[0][0] + c[0][1] * p[0] + c[0][2] * p[1], c[1][0] + c[1][1] * p[0] + c[1][2] * p[1]]
}

/// Per dot in presentation order: (target, raw predictions).
pub(crate) fn dots_in_order(o: &[FrameOut]) -> Vec<([f64; 2], Vec<[f64; 2]>)> {
    let mut order: Vec<usize> = Vec::new();
    let mut by: BTreeMap<usize, ([f64; 2], Vec<[f64; 2]>)> = BTreeMap::new();
    for f in o {
        if let (Phase::Collect, Some((i, t))) = (f.phase, f.dot) {
            if !order.contains(&i) {
                order.push(i);
            }
            let e = by.entry(i).or_insert((t, Vec::new()));
            if let Some(r) = f.raw {
                e.1.push(r);
            }
        }
    }
    order.into_iter().filter_map(|i| by.remove(&i)).filter(|d| !d.1.is_empty()).collect()
}

pub(crate) fn median2(v: &[[f64; 2]]) -> [f64; 2] {
    std::array::from_fn(|a| {
        let mut s: Vec<f64> = v.iter().map(|p| p[a]).collect();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    })
}

/// Touch-up results for one (model, run): error on the dots after the fifth for each (N, kind).
pub(crate) fn touch_scores(o: &[FrameOut]) -> Option<Vec<(usize, Corr, f64)>> {
    let dots = dots_in_order(o);
    if dots.len() < 8 {
        return None;
    }
    let scored = &dots[5..];
    let score = |c: &[[f64; 3]; 2]| {
        let (mut e, mut n) = (0.0, 0usize);
        for (t, ps) in scored {
            for p in ps {
                let q = apply(c, *p);
                e += (q[0] - t[0]).hypot(q[1] - t[1]);
                n += 1;
            }
        }
        e / n.max(1) as f64
    };
    let mut out = vec![(0, Corr::None, score(&fit_correction(0, &[])))];
    for n in [1usize, 3, 5] {
        let pairs: Vec<([f64; 2], [f64; 2])> = dots[..n].iter().map(|(t, ps)| (median2(ps), *t)).collect();
        for (kind, c) in [(1u8, Corr::Offset), (2, Corr::Scale), (3, Corr::Affine)] {
            if n == 1 && kind > 1 {
                continue;
            }
            out.push((n, c, score(&fit_correction(kind, &pairs))));
        }
    }
    Some(out)
}

fn touch_up(runs: &[Run], passes: &[CalPass], groups: &[String], labels: &[String], outs: &[Option<Vec<FrameOut>>], mi: usize, cfg: &LandmarkCalibrationConfig) {
    let first: Vec<String> = outs
        .iter()
        .flatten()
        .next()
        .map(|o| dots_in_order(o).iter().take(5).map(|(t, _)| format!("({:.2},{:.2})", t[0], t[1])).collect())
        .unwrap_or_default();
    println!("touch-up: a model fitted on other runs, corrected with the first N dots of the held-out run (median raw prediction per dot; first dots {}), scored on the dots after the fifth (raw per-frame mean error)", first.join(" "));
    let mut within: BTreeMap<(usize, String), Vec<f64>> = BTreeMap::new();
    for o in outs.iter().flatten() {
        if let Some(s) = touch_scores(o) {
            for (n, c, e) in s {
                within.entry((n, format!("{c:?}"))).or_default().push(e);
            }
        }
    }
    // Across camera positions: the pooled fit of every other group, on every run not in it.
    let mut across: BTreeMap<(usize, String), Vec<f64>> = BTreeMap::new();
    let mut per_src: Vec<String> = Vec::new();
    for src in labels {
        let members: Vec<usize> = (0..runs.len()).filter(|&k| &groups[k] == src).collect();
        let Some(cal) = fit_on(runs, passes, &members, cfg) else { continue };
        let (mut raw0, mut c5) = (Vec::new(), Vec::new());
        for k in (0..runs.len()).filter(|&k| &groups[k] != src) {
            let o = run_model(&runs[k], mi, &cal, TemporalConfig::default());
            if let Some(s) = touch_scores(&o) {
                for (n, c, e) in s {
                    if n == 0 {
                        raw0.push(e);
                    }
                    if n == 5 && c == Corr::Affine {
                        c5.push(e);
                    }
                    across.entry((n, format!("{c:?}"))).or_default().push(e);
                }
            }
        }
        per_src.push(format!("{src}: none {:.3} -> 5-dot affine {:.3}", mean(&raw0), mean(&c5)));
    }
    let keys: Vec<(usize, String)> = within.keys().chain(across.keys()).cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    for (n, c) in keys {
        let w = within.get(&(n, c.clone())).map_or(f64::NAN, |v| mean(v));
        let a = across.get(&(n, c.clone())).map(|v| (mean(v), v.len())).unwrap_or((f64::NAN, 0));
        println!("  N {n} {c:<7}: within camera (held-out run) {w:.3} | across camera positions {:.3} ({} model-run pairs)", a.0, a.1);
    }
    println!("  across, by source group: {}", per_src.join(" | "));
}

// ---------------------------------------------------------------------------------------------
// Warped frames
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Warp {
    name: &'static str,
    t: [f32; 2],
    s: f32,
    rot_deg: f32,
}

const WARPS: [Warp; 18] = [
    Warp { name: "identity", t: [0.0, 0.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "x +40 px", t: [40.0, 0.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "x -40 px", t: [-40.0, 0.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "x +120 px", t: [120.0, 0.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "x -120 px", t: [-120.0, 0.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "y +40 px", t: [0.0, 40.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "y -40 px", t: [0.0, -40.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "y +120 px", t: [0.0, 120.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "y -120 px", t: [0.0, -120.0], s: 1.0, rot_deg: 0.0 },
    Warp { name: "scale +5 %", t: [0.0, 0.0], s: 1.05, rot_deg: 0.0 },
    Warp { name: "scale -5 %", t: [0.0, 0.0], s: 0.95, rot_deg: 0.0 },
    Warp { name: "scale +15 %", t: [0.0, 0.0], s: 1.15, rot_deg: 0.0 },
    Warp { name: "scale -15 %", t: [0.0, 0.0], s: 0.85, rot_deg: 0.0 },
    Warp { name: "roll +4 deg", t: [0.0, 0.0], s: 1.0, rot_deg: 4.0 },
    Warp { name: "roll -4 deg", t: [0.0, 0.0], s: 1.0, rot_deg: -4.0 },
    Warp { name: "roll +8 deg", t: [0.0, 0.0], s: 1.0, rot_deg: 8.0 },
    Warp { name: "roll -8 deg", t: [0.0, 0.0], s: 1.0, rot_deg: -8.0 },
    Warp { name: "x+80 y+40 s+10% r+4", t: [80.0, 40.0], s: 1.10, rot_deg: 4.0 },
];

/// Per run with a group of two or more runs: sampled frame indices and, per warp, the
/// detections on the warped frames.
type Detection = Option<(FaceLandmarks, Option<EyePatch>)>;
/// A prediction and its per-group contributions.
type Attributed = ([f64; 2], [[f64; 2]; NG]);

pub(crate) struct Warped {
    runs: Vec<(usize, Vec<usize>, Vec<Vec<Detection>>)>,
}

fn warp_image(src: &GrayImage, c: [f32; 2], w: &Warp, half: f32, dst: &mut GrayImage) {
    let (iw, ih) = (src.width as usize, src.height as usize);
    dst.width = src.width;
    dst.height = src.height;
    dst.data.clear();
    dst.data.resize(iw * ih, 128);
    let (cx, cy) = (c[0] + w.t[0], c[1] + w.t[1]);
    let x0 = (cx - half).floor().max(0.0) as usize;
    let x1 = ((cx + half).ceil() as usize).min(iw - 1);
    let y0 = (cy - half).floor().max(0.0) as usize;
    let y1 = ((cy + half).ceil() as usize).min(ih - 1);
    let (sn, cs) = (-w.rot_deg.to_radians()).sin_cos();
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (u, v) = ((x as f32 - cx) / w.s, (y as f32 - cy) / w.s);
            let sx = c[0] + cs * u - sn * v;
            let sy = c[1] + sn * u + cs * v;
            if sx < 0.0 || sy < 0.0 || sx > (iw - 1) as f32 || sy > (ih - 1) as f32 {
                continue;
            }
            let (ax, ay) = (sx.floor() as usize, sy.floor() as usize);
            let (bx, by) = ((ax + 1).min(iw - 1), (ay + 1).min(ih - 1));
            let (fx, fy) = (sx - ax as f32, sy - ay as f32);
            let p = |a: usize, b: usize| f32::from(src.data[b * iw + a]);
            let v = (p(ax, ay) * (1.0 - fx) + p(bx, ay) * fx) * (1.0 - fy) + (p(ax, by) * (1.0 - fx) + p(bx, by) * fx) * fy;
            dst.data[y * iw + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn warp_detect(ctx: &Ctx<'_>) -> Warped {
    let t0 = Instant::now();
    let mut out = Vec::new();
    let mut dst = GrayImage::default();
    for (k, run) in ctx.runs.iter().enumerate() {
        if ctx.groups.iter().filter(|g| **g == ctx.groups[k]).count() < 2 {
            continue;
        }
        let det = &run.modes[ctx.mi].1;
        let frames: Vec<usize> = (0..run.session.frames.len()).filter(|&i| run.session.frames[i].phase == Phase::Collect && i % 3 == 0 && det.landmarks[i].is_some()).collect();
        let mut per_warp = Vec::new();
        for w in &WARPS {
            let mut d = LandmarkDetector::with_options(ctx.model, DetectorOptions { device: ctx.device, ..DetectorOptions::default() }).expect("load model");
            let mut res = Vec::with_capacity(frames.len());
            for &i in &frames {
                let f = &run.session.frames[i];
                let Ok(src) = read_pgm(&f.file) else {
                    res.push(None);
                    continue;
                };
                let base = det.landmarks[i].as_ref().expect("checked");
                let c = base.rigid.nose_bridge;
                let c = [c[0], c[1]];
                let half = 3.2 * base.pose.eye_span * w.s.max(1.0) + w.t[0].abs().max(w.t[1].abs()) * 0.0;
                warp_image(&src, c, w, half, &mut dst);
                let face = if d.is_tracking() {
                    None
                } else {
                    f.face.or_else(|| nearest_box(&run.session.boxes, f.t)).map(|b| {
                        let (bx, by) = (b.x + 0.5 * b.w - c[0], b.y + 0.5 * b.h - c[1]);
                        let (sn, cs) = w.rot_deg.to_radians().sin_cos();
                        let (nx, ny) = (c[0] + w.t[0] + w.s * (cs * bx - sn * by), c[1] + w.t[1] + w.s * (sn * bx + cs * by));
                        FaceBox { x: nx - 0.5 * b.w * w.s, y: ny - 0.5 * b.h * w.s, w: b.w * w.s, h: b.h * w.s }
                    })
                };
                let fr = Frame::Gray(&dst);
                let lm = d.detect(fr, face).ok().flatten().cloned();
                let patch = lm.as_ref().and_then(|l| EyePatch::extract(&fr, &l.right_eye, &l.left_eye));
                res.push(lm.map(|l| (l, patch)));
            }
            per_warp.push(res);
        }
        out.push((k, frames, per_warp));
    }
    println!("warped detections: {} runs x {} warps in {:.0} s", out.len(), WARPS.len(), t0.elapsed().as_secs_f64());
    Warped { runs: out }
}

fn warp_report(ctx: &Ctx<'_>, w: &Warped, cfg: &LandmarkCalibrationConfig, _aspect: &[f64]) {
    // Model per group: the pooled fit on all its runs (the response per unit does not need a
    // held-out run).
    let mut cals: BTreeMap<String, LandmarkCalibration> = BTreeMap::new();
    for (k, _, _) in &w.runs {
        let g = &ctx.groups[*k];
        if !cals.contains_key(g) {
            let members: Vec<usize> = (0..ctx.runs.len()).filter(|&j| &ctx.groups[j] == g).collect();
            if let Some(c) = fit_on(ctx.runs, ctx.passes, &members, cfg) {
                cals.insert(g.clone(), c);
            }
        }
    }
    // Per warp, per frame: (base raw, warped raw, base contrib, warped contrib, cm per px).
    type P = ([f64; 2], [f64; 2], [[f64; 2]; NG], [[f64; 2]; NG], f64);
    let mut per: Vec<Vec<P>> = vec![Vec::new(); WARPS.len()];
    for (k, frames, dets) in &w.runs {
        let Some(cal) = cals.get(&ctx.groups[*k]) else { continue };
        let run = &ctx.runs[*k];
        let fs = run.modes[ctx.mi].1.frame_size;
        let eval = |res: &Vec<Detection>| -> Vec<Option<Attributed>> {
            let mut g = GazeEstimator::new(LandmarkTrackerConfig::default());
            g.set_calibration(cal.clone());
            frames
                .iter()
                .zip(res)
                .map(|(&i, r)| {
                    let o = g.step_with_patch(r.as_ref().map(|x| &x.0), r.as_ref().and_then(|x| x.1), fs, None, run.session.frames[i].t);
                    let raw = o.debug.raw_gaze?;
                    let ob = o.observation?;
                    let raw = [f64::from(raw[0]), f64::from(raw[1])];
                    Some((raw, contrib_of(cal, &ob.features, ob.patch.as_ref(), raw)))
                })
                .collect()
        };
        let base = eval(&dets[0]);
        for (wi, d) in dets.iter().enumerate().skip(1) {
            let pert = eval(d);
            for (j, (b, p)) in base.iter().zip(&pert).enumerate() {
                if let (Some(b), Some(p), Some((l, _))) = (b, p, &dets[0][j]) {
                    let cmpp = EYE_SPAN_CM * f64::from(l.pose.yaw).cos() / f64::from(l.pose.eye_span.max(1.0));
                    per[wi].push((b.0, p.0, b.1, p.1, cmpp));
                }
            }
        }
    }
    println!("warped frames (pooled fit of each group on its own runs; every third collect frame of the groups' runs; response = warped minus unwarped prediction):");
    println!("  {:<22} {:>5} | mean shift x      y    | per unit (x, y)              | physical (head translation of the same image shift; 0 = camera tilt) | by group x: eyes lids head-rot head-pos appear | y: same", "warp", "n");
    for (wi, w) in WARPS.iter().enumerate().skip(1) {
        let v = &per[wi];
        if v.is_empty() {
            continue;
        }
        let n = v.len() as f64;
        let d: [f64; 2] = std::array::from_fn(|a| v.iter().map(|p| p.1[a] - p.0[a]).sum::<f64>() / n);
        let dg: [[f64; NG]; 2] = std::array::from_fn(|a| std::array::from_fn(|g| v.iter().map(|p| p.3[g][a] - p.2[g][a]).sum::<f64>() / n));
        let cm = v.iter().map(|p| p.4).sum::<f64>() / n;
        let (unit, phys) = if w.t != [0.0, 0.0] && w.s == 1.0 && w.rot_deg == 0.0 {
            let (dx, dy) = (f64::from(w.t[0]) * cm, f64::from(w.t[1]) * cm);
            let per100 = 100.0 / f64::from(w.t[0].abs().max(w.t[1].abs()));
            (
                format!("per 100 px ({:.1} cm): {:+.3}, {:+.3}", 100.0 * cm, d[0] * per100, d[1] * per100),
                format!("shift {:+.3}..{:+.3}, {:+.3}..{:+.3} (head {:+.1}, {:+.1} cm)", -dx / SCREENS[0].1, -dx / SCREENS[1].1, dy / SCREENS[0].2, dy / SCREENS[1].2, dx, dy),
            )
        } else if w.s != 1.0 && w.t == [0.0, 0.0] {
            // Gain: regression of the shift on the centred unwarped prediction.
            let m: [f64; 2] = std::array::from_fn(|a| v.iter().map(|p| p.0[a]).sum::<f64>() / n);
            let gain: [f64; 2] = std::array::from_fn(|a| {
                let sxy: f64 = v.iter().map(|p| (p.0[a] - m[a]) * (p.1[a] - p.0[a])).sum();
                let sxx: f64 = v.iter().map(|p| (p.0[a] - m[a]).powi(2)).sum();
                sxy / sxx.max(1e-12)
            });
            let s = f64::from(w.s) - 1.0;
            (
                format!("per +10 %: offset {:+.3}, {:+.3}; gain {:+.3}, {:+.3}", d[0] * 0.1 / s, d[1] * 0.1 / s, gain[0] * 0.1 / s, gain[1] * 0.1 / s),
                format!("offset ~0, gain {:+.3} (head {:.0} % closer)", 1.0 / (1.0 + s) - 1.0, 100.0 * s),
            )
        } else if w.rot_deg != 0.0 && w.t == [0.0, 0.0] {
            (format!("per 5 deg: {:+.3}, {:+.3}", d[0] * 5.0 / f64::from(w.rot_deg), d[1] * 5.0 / f64::from(w.rot_deg)), "0 (head roll)".into())
        } else {
            (String::new(), "combination".into())
        };
        println!(
            "  {:<22} {:>5} | {:+.3} {:+.3} | {unit} | {phys} | {} | {}",
            w.name,
            v.len(),
            d[0],
            d[1],
            dg[0].iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>().join(" "),
            dg[1].iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>().join(" ")
        );
    }
}
