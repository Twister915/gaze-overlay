//! The iPhone calibration: from the FRAMEs collected on the calibration dots (and in the
//! head-movement step) to a mapping from the phone's measurements to the screen, judged by
//! held-out error exactly like the webcam's (`gaze-landmarks`' calibration), so the two can be
//! compared on the same dots.
//!
//! * **Cleaning** per dot and run: untracked frames and blinks out; then a robust z-score
//!   (median / MAD) on the gaze direction drops glances away; at most
//!   [`FitConfig::max_frames_per_dot`] frames, evenly spread, are kept.
//! * **Model**: standardised ridge regression (`gaze_landmarks::ridge`, the webcam
//!   calibration's solver) from a [`FeatureSet`] to the normalized screen position; every dot
//!   of every run weighs the same; the head-movement step's frames (one target, the head
//!   moving) weigh [`FitConfig::head_weight`] dots and teach the model to tell head pitch from
//!   eye rotation.
//! * **Selection** of the feature set and ridge strength by leave-one-dot-out (a dot is a
//!   position over all runs): the simplest set, then the strongest ridge, whose score is within
//!   [`FitConfig::simplicity_tolerance`] of the best.
//! * **Nested leave-one-dot-out**: the whole selection repeated without each dot, which is then
//!   predicted: the honest held-out error (as the webcam reports it: mean over dots of the
//!   mean per-frame distance).
//! * **Leave-one-run-out** with two runs or more: each run predicted by a calibration selected
//!   and fitted on the other runs; the mean over every (run, dot), like the webcam's.
//! * **Covariance** from the held-out residuals: the spread of the dots' mean residuals
//!   (systematic) plus the pooled frame-to-frame scatter.

use std::time::Instant;

use gaze_landmarks::ridge::{LinearModel, prepare};

use super::features::{FeatureSet, PhoneSample};

/// Fit options.
#[derive(Debug, Clone, PartialEq)]
pub struct FitConfig {
    /// A dot needs this many clean frames in a run.
    pub min_frames_per_dot: usize,
    /// At least this many dot positions must be usable.
    pub min_dots: usize,
    /// Frames kept per dot and run (evenly spread).
    pub max_frames_per_dot: usize,
    /// Frames kept from the head-movement step.
    pub max_head_frames: usize,
    /// Weight of the head-movement step, in dots.
    pub head_weight: f64,
    /// Robust z-score beyond which a frame is a glance away.
    pub outlier_z: f32,
    /// Ridge strengths tried.
    pub lambdas: Vec<f64>,
    /// Feature sets tried, simplest first.
    pub sets: Vec<FeatureSet>,
    /// A simpler model / stronger ridge wins when its score is within this fraction of the
    /// best (on the error, not the squared error).
    pub simplicity_tolerance: f64,
    /// A fit whose held-out error is not below this fraction of the constant guess's is
    /// refused.
    pub max_relative_error: f32,
    /// Seconds the nested error may take; beyond it the plain leave-one-dot-out error is used.
    pub nested_budget_seconds: f32,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            min_frames_per_dot: 5,
            min_dots: 5,
            max_frames_per_dot: 12,
            max_head_frames: 120,
            head_weight: 2.0,
            outlier_z: 3.5,
            lambdas: vec![1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3],
            sets: FeatureSet::ALL.to_vec(),
            simplicity_tolerance: 0.03,
            max_relative_error: 0.9,
            nested_budget_seconds: 4.0,
        }
    }
}

/// Frames collected on one dot (or in the head-movement step).
#[derive(Debug, Clone, PartialEq)]
pub struct DotFrames {
    /// Where the dot was (normalized screen position).
    pub target: [f32; 2],
    /// The head-movement step rather than a dot.
    pub head_movement: bool,
    /// The frames, in time order.
    pub frames: Vec<PhoneSample>,
}

/// One calibration run's frames.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhoneRun {
    /// Dots and the head-movement step, in the order shown.
    pub dots: Vec<DotFrames>,
    /// The id of the webcam run recorded at the same time (when the webcam calibrated too), so
    /// the two can be compared on the same runs ([`super::compare`]).
    pub webcam_run: Option<u64>,
}

impl PhoneRun {
    /// Mean gravity direction of the run's frames (unit vector), when the phone sent gravity.
    pub fn gravity(&self) -> Option<[f32; 3]> {
        let mut sum = [0.0f64; 3];
        let mut n = 0;
        for f in self.dots.iter().flat_map(|d| &d.frames) {
            if let Some(g) = f.gravity {
                for k in 0..3 {
                    sum[k] += f64::from(g[k]);
                }
                n += 1;
            }
        }
        let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
        (n > 0 && len > 1e-9).then(|| [(sum[0] / len) as f32, (sum[1] / len) as f32, (sum[2] / len) as f32])
    }

    /// Frames on dots (not the head-movement step).
    pub fn dot_frames(&self) -> usize {
        self.dots.iter().filter(|d| !d.head_movement).map(|d| d.frames.len()).sum()
    }
}

/// A fitted iPhone calibration.
#[derive(Debug, Clone, PartialEq)]
pub struct PhoneCalibration {
    /// Inputs.
    pub set: FeatureSet,
    /// Ridge strength.
    pub lambda: f64,
    /// The mapping.
    pub model: LinearModel,
    /// Added to every prediction (a quick re-centre).
    pub offset: [f64; 2],
    /// Covariance of the dots' mean held-out residuals.
    pub cov_bias: [[f64; 2]; 2],
    /// Pooled frame-to-frame covariance.
    pub cov_noise: [[f64; 2]; 2],
    /// Held-out error (nested when computed): mean over dots of the mean per-frame distance.
    pub held_out_error: f32,
    /// The selected model's own leave-one-dot-out error (optimistic).
    pub loto_error: f32,
    /// The nested error, when computed.
    pub nested_error: Option<f32>,
    /// Leave-one-run-out error, with two runs or more.
    pub run_out_error: Option<f32>,
    /// Runs combined.
    pub runs: u32,
    /// Dot positions used.
    pub dots_used: u32,
    /// Mean gravity of the runs (unit vector, camera space).
    pub gravity: Option<[f32; 3]>,
}

impl PhoneCalibration {
    /// Screen position for a usable sample (not clamped).
    pub fn predict(&self, s: &PhoneSample) -> Option<[f64; 2]> {
        let mut x = Vec::with_capacity(self.set.dim());
        self.set.write(s, &mut x);
        let p = self.model.predict(&x);
        let p = [p[0] + self.offset[0], p[1] + self.offset[1]];
        (p[0].is_finite() && p[1].is_finite()).then_some(p)
    }

    /// The covariance of a prediction (normalized units squared).
    pub fn covariance(&self) -> [[f64; 2]; 2] {
        let mut c = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                c[i][j] = self.cov_bias[i][j] + self.cov_noise[i][j];
            }
        }
        c
    }
}

/// Why a fit failed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum PhoneFitError {
    /// Nothing usable arrived.
    #[error("no usable iPhone frames on the dots")]
    NoData,
    /// Too few dots had enough frames.
    #[error("only {usable} dots had enough iPhone frames, {required} needed")]
    TooFewDots {
        /// Usable dot positions.
        usable: usize,
        /// Required.
        required: usize,
    },
    /// No better than a constant guess.
    #[error("held-out error {error:.3} is not clearly below the constant guess's {baseline:.3}")]
    TooInaccurate {
        /// Held-out error.
        error: f32,
        /// The constant guess's error.
        baseline: f32,
    },
}

/// The outcome of [`fit_runs`].
#[derive(Debug, Clone, PartialEq)]
pub struct FitReport {
    /// The calibration.
    pub calibration: PhoneCalibration,
    /// Dot positions shown (in any run).
    pub dots_total: usize,
    /// The constant guess's held-out error.
    pub baseline: f32,
    /// Whether the nested error was computed.
    pub nested: bool,
    /// Seconds the fit took.
    pub seconds: f64,
}

struct Row {
    sample: PhoneSample,
    target: [f64; 2],
    weight: f64,
    group: usize,
    run: usize,
    dot: bool,
}

struct Data {
    rows: Vec<Row>,
    groups: usize,
    dots_total: usize,
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    if v.is_empty() { f32::NAN } else { v[v.len() / 2] }
}

/// Evenly spread `keep` of `v`.
fn spread<T: Copy>(v: &[T], keep: usize) -> Vec<T> {
    if v.len() <= keep {
        return v.to_vec();
    }
    (0..keep).map(|i| v[i * v.len() / keep]).collect()
}

/// Clean frames of one dot: usable, then no glance away.
fn clean(frames: &[PhoneSample], cfg: &FitConfig, robust: bool) -> Vec<PhoneSample> {
    let usable: Vec<PhoneSample> = frames.iter().copied().filter(PhoneSample::usable).collect();
    if !robust || usable.len() < 4 {
        return usable;
    }
    let mut keep = vec![true; usable.len()];
    for k in 0..3 {
        let mut v: Vec<f32> = usable.iter().map(|s| s.eye_dir[k]).collect();
        let med = median(&mut v);
        let mut dev: Vec<f32> = usable.iter().map(|s| (s.eye_dir[k] - med).abs()).collect();
        let mad = median(&mut dev).max(1e-4) * 1.4826;
        for (i, s) in usable.iter().enumerate() {
            if ((s.eye_dir[k] - med) / mad).abs() > cfg.outlier_z {
                keep[i] = false;
            }
        }
    }
    usable.into_iter().zip(keep).filter(|(_, k)| *k).map(|(s, _)| s).collect()
}

fn same_place(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3
}

fn build(runs: &[PhoneRun], cfg: &FitConfig) -> Data {
    let mut places: Vec<[f32; 2]> = Vec::new();
    let mut place = |t: [f32; 2]| match places.iter().position(|p| same_place(*p, t)) {
        Some(i) => i,
        None => {
            places.push(t);
            places.len() - 1
        }
    };
    let mut rows = Vec::new();
    let mut shown: Vec<[f32; 2]> = Vec::new();
    for (r, run) in runs.iter().enumerate() {
        for d in &run.dots {
            if !d.head_movement && !shown.iter().any(|p| same_place(*p, d.target)) {
                shown.push(d.target);
            }
            let frames = clean(&d.frames, cfg, !d.head_movement);
            let (keep, weight, min) = if d.head_movement {
                (cfg.max_head_frames, cfg.head_weight, cfg.min_frames_per_dot * 2)
            } else {
                (cfg.max_frames_per_dot, 1.0, cfg.min_frames_per_dot)
            };
            if frames.len() < min {
                continue;
            }
            let kept = spread(&frames, keep);
            let w = weight / kept.len() as f64;
            let group = place(d.target);
            for s in kept {
                rows.push(Row { sample: s, target: [f64::from(d.target[0]), f64::from(d.target[1])], weight: w, group, run: r, dot: !d.head_movement });
            }
        }
    }
    Data { rows, groups: places.len(), dots_total: shown.len() }
}

/// Design matrix (row-major) of every row for `set`.
fn design(data: &Data, set: FeatureSet) -> Vec<f64> {
    let mut x = Vec::with_capacity(data.rows.len() * set.dim());
    for r in &data.rows {
        set.write(&r.sample, &mut x);
    }
    x
}

/// Per-group outcome of predicting held-out rows: mean per-frame distance, mean residual,
/// and the residuals.
#[derive(Debug, Clone, Default)]
struct Held {
    /// Per group: (mean distance, mean squared distance, residuals).
    groups: Vec<(f64, f64, Vec<[f64; 2]>)>,
}

impl Held {
    fn error(&self) -> f64 {
        if self.groups.is_empty() {
            return f64::INFINITY;
        }
        self.groups.iter().map(|g| g.0).sum::<f64>() / self.groups.len() as f64
    }
}

fn summarize(residuals: Vec<[f64; 2]>) -> (f64, f64, Vec<[f64; 2]>) {
    let n = residuals.len().max(1) as f64;
    let d: f64 = residuals.iter().map(|r| r[0].hypot(r[1])).sum::<f64>() / n;
    let d2: f64 = residuals.iter().map(|r| r[0] * r[0] + r[1] * r[1]).sum::<f64>() / n;
    (d, d2, residuals)
}

struct Fitter<'a> {
    data: &'a Data,
    cfg: &'a FitConfig,
    /// Design matrices per set (in `cfg.sets` order).
    x: Vec<Vec<f64>>,
    y: Vec<[f64; 2]>,
    w: Vec<f64>,
}

impl<'a> Fitter<'a> {
    fn new(data: &'a Data, cfg: &'a FitConfig) -> Self {
        Self {
            x: cfg.sets.iter().map(|s| design(data, *s)).collect(),
            y: data.rows.iter().map(|r| r.target).collect(),
            w: data.rows.iter().map(|r| r.weight).collect(),
            data,
            cfg,
        }
    }

    fn fit(&self, si: usize, lambda: f64, rows: &[usize]) -> Option<LinearModel> {
        let set = self.cfg.sets[si];
        let n = prepare(&self.x[si], set.dim(), &self.y, &self.w, rows, &set.floors())?;
        n.solve_centred(lambda, &[], &[])
    }

    fn predict(&self, si: usize, m: &LinearModel, i: usize) -> [f64; 2] {
        let p = self.cfg.sets[si].dim();
        m.predict(&self.x[si][i * p..(i + 1) * p])
    }

    /// Leave-one-group-out over `groups` with training rows from `pool`: per (set, lambda) the
    /// held-out outcome.
    fn loto(&self, pool: &[usize], groups: &[usize]) -> Vec<Vec<Held>> {
        let mut out = vec![vec![Held::default(); self.cfg.lambdas.len()]; self.cfg.sets.len()];
        for &g in groups {
            let train: Vec<usize> = pool.iter().copied().filter(|&i| self.data.rows[i].group != g).collect();
            let test: Vec<usize> = pool.iter().copied().filter(|&i| self.data.rows[i].group == g && self.data.rows[i].dot).collect();
            if test.is_empty() {
                continue;
            }
            for si in 0..self.cfg.sets.len() {
                let set = self.cfg.sets[si];
                let Some(normal) = prepare(&self.x[si], set.dim(), &self.y, &self.w, &train, &set.floors()) else { continue };
                for (li, &lambda) in self.cfg.lambdas.iter().enumerate() {
                    let Some(m) = normal.solve_centred(lambda, &[], &[]) else { continue };
                    let res: Vec<[f64; 2]> = test
                        .iter()
                        .map(|&i| {
                            let p = self.predict(si, &m, i);
                            [p[0] - self.y[i][0], p[1] - self.y[i][1]]
                        })
                        .collect();
                    out[si][li].groups.push(summarize(res));
                }
            }
        }
        out
    }

    /// Chooses (set index, lambda index) on `pool` by leave-one-group-out.
    fn select(&self, pool: &[usize], groups: &[usize]) -> Option<(usize, usize, Held)> {
        let mut all = self.loto(pool, groups);
        let complete = |h: &Held| h.groups.len() == groups.iter().filter(|&&g| pool.iter().any(|&i| self.data.rows[i].group == g && self.data.rows[i].dot)).count();
        let best = all.iter().flatten().filter(|h| complete(h)).map(Held::error).fold(f64::INFINITY, f64::min);
        if !best.is_finite() {
            return None;
        }
        let limit = best * (1.0 + self.cfg.simplicity_tolerance);
        for (si, sets) in all.iter_mut().enumerate() {
            // The strongest ridge within the limit.
            if let Some(li) = (0..sets.len()).rev().find(|&li| complete(&sets[li]) && sets[li].error() <= limit) {
                return Some((si, li, std::mem::take(&mut sets[li])));
            }
        }
        None
    }
}

/// A rotation-free 2x2 covariance of `v` about `centre`.
fn covariance(v: &[[f64; 2]], centre: impl Fn(usize) -> [f64; 2]) -> [[f64; 2]; 2] {
    let mut c = [[0.0; 2]; 2];
    if v.is_empty() {
        return c;
    }
    for (i, r) in v.iter().enumerate() {
        let m = centre(i);
        let d = [r[0] - m[0], r[1] - m[1]];
        for a in 0..2 {
            for b in 0..2 {
                c[a][b] += d[a] * d[b];
            }
        }
    }
    let n = v.len() as f64;
    c.iter_mut().flatten().for_each(|x| *x /= n);
    c
}

fn floor_diagonal(mut c: [[f64; 2]; 2], floor: f64) -> [[f64; 2]; 2] {
    c[0][0] = c[0][0].max(floor);
    c[1][1] = c[1][1].max(floor);
    c
}

/// Fits a calibration to `runs` (pooled). See the module docs.
pub fn fit_runs(runs: &[PhoneRun], cfg: &FitConfig) -> Result<FitReport, PhoneFitError> {
    let started = Instant::now();
    let data = build(runs, cfg);
    if !data.rows.iter().any(|r| r.dot) {
        return Err(PhoneFitError::NoData);
    }
    let groups: Vec<usize> = (0..data.groups).filter(|g| data.rows.iter().any(|r| r.group == *g && r.dot)).collect();
    let required = cfg.min_dots.max(3);
    if groups.len() < required {
        return Err(PhoneFitError::TooFewDots { usable: groups.len(), required });
    }
    let fitter = Fitter::new(&data, cfg);
    let all: Vec<usize> = (0..data.rows.len()).collect();
    let Some((si, li, loto)) = fitter.select(&all, &groups) else {
        return Err(PhoneFitError::TooFewDots { usable: 0, required });
    };
    let set = cfg.sets[si];
    let lambda = cfg.lambdas[li];
    let model = fitter.fit(si, lambda, &all).ok_or(PhoneFitError::NoData)?;
    let loto_error = loto.error();
    // Nested: selection without each dot, then that dot predicted.
    let mut nested = Held::default();
    let mut nested_done = true;
    for &g in &groups {
        if started.elapsed().as_secs_f32() > cfg.nested_budget_seconds {
            nested_done = false;
            break;
        }
        let pool: Vec<usize> = all.iter().copied().filter(|&i| data.rows[i].group != g).collect();
        let inner: Vec<usize> = groups.iter().copied().filter(|&h| h != g).collect();
        let Some((si2, li2, _)) = fitter.select(&pool, &inner) else { continue };
        let Some(m) = fitter.fit(si2, cfg.lambdas[li2], &pool) else { continue };
        let res: Vec<[f64; 2]> = all
            .iter()
            .filter(|&&i| data.rows[i].group == g && data.rows[i].dot)
            .map(|&i| {
                let p = fitter.predict(si2, &m, i);
                [p[0] - data.rows[i].target[0], p[1] - data.rows[i].target[1]]
            })
            .collect();
        if !res.is_empty() {
            nested.groups.push(summarize(res));
        }
    }
    let nested_ok = nested_done && nested.groups.len() == groups.len();
    let honest = if nested_ok { &nested } else { &loto };
    let held_out = honest.error();
    // The constant guess: each held-out dot predicted at the mean of the other dots.
    let baseline = {
        let mut sum = 0.0;
        for &g in &groups {
            let others: Vec<[f64; 2]> = all.iter().filter(|&&i| data.rows[i].group != g && data.rows[i].dot).map(|&i| data.rows[i].target).collect();
            let n = others.len().max(1) as f64;
            let m = [others.iter().map(|t| t[0]).sum::<f64>() / n, others.iter().map(|t| t[1]).sum::<f64>() / n];
            let t = data.rows.iter().find(|r| r.group == g).map_or([0.5, 0.5], |r| r.target);
            sum += (t[0] - m[0]).hypot(t[1] - m[1]);
        }
        sum / groups.len() as f64
    };
    if held_out >= f64::from(cfg.max_relative_error) * baseline {
        return Err(PhoneFitError::TooInaccurate { error: held_out as f32, baseline: baseline as f32 });
    }
    // Covariance from the honest residuals.
    let means: Vec<[f64; 2]> = honest
        .groups
        .iter()
        .map(|g| {
            let n = g.2.len().max(1) as f64;
            [g.2.iter().map(|r| r[0]).sum::<f64>() / n, g.2.iter().map(|r| r[1]).sum::<f64>() / n]
        })
        .collect();
    let cov_bias = floor_diagonal(covariance(&means, |_| [0.0, 0.0]), 1e-4);
    let mut flat = Vec::new();
    let mut centre = Vec::new();
    for (g, m) in honest.groups.iter().zip(&means) {
        for r in &g.2 {
            flat.push(*r);
            centre.push(*m);
        }
    }
    let cov_noise = floor_diagonal(covariance(&flat, |i| centre[i]), 1e-5);
    // Leave-one-run-out.
    let run_ids: Vec<usize> = {
        let mut v: Vec<usize> = data.rows.iter().filter(|r| r.dot).map(|r| r.run).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let run_out_error = (run_ids.len() >= 2).then(|| run_out(&fitter, &groups, &run_ids)).flatten();
    let gravity = mean_gravity(runs);
    let calibration = PhoneCalibration {
        set,
        lambda,
        model,
        offset: [0.0, 0.0],
        cov_bias,
        cov_noise,
        held_out_error: held_out as f32,
        loto_error: loto_error as f32,
        nested_error: nested_ok.then_some(nested.error() as f32),
        run_out_error,
        runs: run_ids.len() as u32,
        dots_used: groups.len() as u32,
        gravity,
    };
    Ok(FitReport { calibration, dots_total: data.dots_total, baseline: baseline as f32, nested: nested_ok, seconds: started.elapsed().as_secs_f64() })
}

/// Each run predicted by a calibration selected and fitted on the other runs: the mean over
/// (run, dot) of the dot's mean per-frame distance (every dot of every run weighs the same, as
/// the webcam's leave-one-run-out error and [`super::compare`] average).
fn run_out(fitter: &Fitter<'_>, groups: &[usize], runs: &[usize]) -> Option<f32> {
    let data = fitter.data;
    let mut errors = Vec::new();
    for &r in runs {
        let pool: Vec<usize> = (0..data.rows.len()).filter(|&i| data.rows[i].run != r).collect();
        let inner: Vec<usize> = groups.iter().copied().filter(|&g| pool.iter().any(|&i| data.rows[i].group == g && data.rows[i].dot)).collect();
        if inner.len() < 3 {
            continue;
        }
        let (si, li, _) = fitter.select(&pool, &inner)?;
        let m = fitter.fit(si, fitter.cfg.lambdas[li], &pool)?;
        for &g in groups {
            let res: Vec<[f64; 2]> = (0..data.rows.len())
                .filter(|&i| data.rows[i].run == r && data.rows[i].group == g && data.rows[i].dot)
                .map(|i| {
                    let p = fitter.predict(si, &m, i);
                    [p[0] - data.rows[i].target[0], p[1] - data.rows[i].target[1]]
                })
                .collect();
            if !res.is_empty() {
                errors.push(super::compare::measurement_error(&res));
            }
        }
    }
    (!errors.is_empty()).then(|| super::compare::mean(&errors) as f32)
}

/// The calibration dots usable after cleaning (as [`fit_runs`] cleans them) of the runs that
/// carry a webcam run id, as (that id, dot position).
pub fn comparison_dots(runs: &[PhoneRun], cfg: &FitConfig) -> Vec<(u64, [f32; 2])> {
    runs.iter()
        .filter_map(|r| Some((r.webcam_run?, r)))
        .flat_map(|(id, r)| r.dots.iter().filter(|d| !d.head_movement && clean(&d.frames, cfg, true).len() >= cfg.min_frames_per_dot).map(move |d| (id, d.target)))
        .collect()
}

/// One fold of the comparison with the webcam ([`super::compare::Source::fold`]): selection
/// (as [`fit_runs`] selects) and fit on the dots `train` (webcam run id, position) plus the
/// head-movement step of the runs `head_runs`, and nothing else; then each `test` dot's
/// cleaned frames are predicted. Per `test` dot, the residuals (normalized screen units).
pub fn comparison_fold(runs: &[PhoneRun], cfg: &FitConfig, train: &[(u64, [f32; 2])], head_runs: &[u64], test: &[(u64, [f32; 2])]) -> Option<Vec<Vec<[f64; 2]>>> {
    let listed = |keys: &[(u64, [f32; 2])], id: u64, t: [f32; 2]| keys.iter().any(|(r, p)| *r == id && same_place(*p, t));
    let sub: Vec<PhoneRun> = runs
        .iter()
        .filter_map(|r| {
            let id = r.webcam_run?;
            let dots = r.dots.iter().filter(|d| if d.head_movement { head_runs.contains(&id) } else { listed(train, id, d.target) }).cloned().collect();
            Some(PhoneRun { dots, webcam_run: Some(id) })
        })
        .collect();
    let data = build(&sub, cfg);
    let groups: Vec<usize> = (0..data.groups).filter(|g| data.rows.iter().any(|r| r.group == *g && r.dot)).collect();
    if groups.len() < 3 {
        return None;
    }
    let fitter = Fitter::new(&data, cfg);
    let all: Vec<usize> = (0..data.rows.len()).collect();
    let (si, li, _) = fitter.select(&all, &groups)?;
    let m = fitter.fit(si, cfg.lambdas[li], &all)?;
    let set = cfg.sets[si];
    let mut x = Vec::with_capacity(set.dim());
    let mut out = Vec::with_capacity(test.len());
    for &(id, t) in test {
        let mut res = Vec::new();
        for d in runs.iter().filter(|r| r.webcam_run == Some(id)).flat_map(|r| &r.dots).filter(|d| !d.head_movement && same_place(d.target, t)) {
            // The frames as the fit sees them (cleaned, evenly thinned).
            let frames = clean(&d.frames, cfg, true);
            if frames.len() < cfg.min_frames_per_dot {
                continue;
            }
            for s in spread(&frames, cfg.max_frames_per_dot) {
                x.clear();
                set.write(&s, &mut x);
                let p = m.predict(&x);
                res.push([p[0] - f64::from(d.target[0]), p[1] - f64::from(d.target[1])]);
            }
        }
        if res.is_empty() {
            return None;
        }
        out.push(res);
    }
    Some(out)
}

fn mean_gravity(runs: &[PhoneRun]) -> Option<[f32; 3]> {
    let gs: Vec<[f32; 3]> = runs.iter().filter_map(PhoneRun::gravity).collect();
    if gs.is_empty() {
        return None;
    }
    let s = gs.iter().fold([0.0f32; 3], |a, g| [a[0] + g[0], a[1] + g[1], a[2] + g[2]]);
    let n = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    (n > 1e-6).then(|| [s[0] / n, s[1] / n, s[2] / n])
}

/// Angle between two gravity directions, degrees.
pub fn tilt_degrees(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if na < 1e-6 || nb < 1e-6 {
        return 0.0;
    }
    (dot / (na * nb)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// What a quick re-centre found on the iPhone side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recentre {
    /// Mean dot error before (normalized units, in-sample).
    pub before: f32,
    /// After the offset.
    pub after: f32,
    /// The offset to add.
    pub offset: [f64; 2],
    /// Dots used.
    pub dots: usize,
}

/// A plain offset from the re-centre dots: the mean residual of `cal` over them.
pub fn recentre(cal: &PhoneCalibration, dots: &[DotFrames], cfg: &FitConfig) -> Option<Recentre> {
    let mut per_dot: Vec<Vec<[f64; 2]>> = Vec::new();
    for d in dots.iter().filter(|d| !d.head_movement) {
        let frames = clean(&d.frames, cfg, true);
        if frames.len() < cfg.min_frames_per_dot {
            continue;
        }
        let res: Vec<[f64; 2]> = frames.iter().filter_map(|s| cal.predict(s)).map(|p| [p[0] - f64::from(d.target[0]), p[1] - f64::from(d.target[1])]).collect();
        if !res.is_empty() {
            per_dot.push(res);
        }
    }
    if per_dot.len() < 2 {
        return None;
    }
    let means: Vec<[f64; 2]> = per_dot
        .iter()
        .map(|r| {
            let n = r.len() as f64;
            [r.iter().map(|v| v[0]).sum::<f64>() / n, r.iter().map(|v| v[1]).sum::<f64>() / n]
        })
        .collect();
    let n = means.len() as f64;
    let shift = [-means.iter().map(|m| m[0]).sum::<f64>() / n, -means.iter().map(|m| m[1]).sum::<f64>() / n];
    let err = |o: [f64; 2]| per_dot.iter().map(|r| r.iter().map(|v| (v[0] + o[0]).hypot(v[1] + o[1])).sum::<f64>() / r.len() as f64).sum::<f64>() / n;
    Some(Recentre { before: err([0.0, 0.0]) as f32, after: err(shift) as f32, offset: [cal.offset[0] + shift[0], cal.offset[1] + shift[1]], dots: per_dot.len() })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::phone::features::PhoneSample;
    use gaze_phone::body::{CameraTracking, Frame, FrameState, PhoneClock, TrackingReason};
    use gaze_phone::sim::{Gaze, ZSign, sim_camera, synthetic_face};

    /// The synthetic set-up, in the specification's camera space: a 53 x 30 cm screen in the
    /// phone's plane, its lower edge 5 cm above the camera, the user about 60 cm away.
    pub(crate) fn screen_point(u: f32, v: f32) -> [f32; 3] {
        [0.53 * (u - 0.5), 0.05 + 0.30 * (1.0 - v), 0.0]
    }

    /// A small deterministic pseudo-random generator (no crates).
    pub(crate) struct Rng(u64);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
        }

        /// Roughly normal, mean 0, SD 1.
        pub(crate) fn normal(&mut self) -> f32 {
            let mut s = 0.0;
            for _ in 0..6 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s += (self.0 >> 40) as f32 / (1u64 << 24) as f32;
            }
            (s - 3.0) * std::f32::consts::SQRT_2
        }
    }

    pub(crate) fn sample(g: &Gaze, z: ZSign, gravity: [f32; 3]) -> PhoneSample {
        let frame = Frame {
            clock: PhoneClock { send_ns: 1, echo_pc_ns: 0, echo_hold_ns: 0 },
            state: FrameState { capture_ns: 1, face_tracked: true, camera_tracking: CameraTracking::NORMAL, tracking_reason: TrackingReason::NONE },
            face: Some(synthetic_face(g, z)),
            camera: sim_camera(),
            light: None,
            gravity: Some(gravity),
        };
        PhoneSample::from_frame(&frame, 0.0).expect("synthetic sample")
    }

    pub(crate) const DOTS_13: [[f32; 2]; 13] = [
        [0.5, 0.5],
        [0.08, 0.08],
        [0.5, 0.08],
        [0.92, 0.08],
        [0.08, 0.5],
        [0.92, 0.5],
        [0.08, 0.92],
        [0.5, 0.92],
        [0.92, 0.92],
        [0.29, 0.29],
        [0.71, 0.29],
        [0.29, 0.71],
        [0.71, 0.71],
    ];

    /// A synthetic run: the head at `head` (with small sway), eye noise of `noise` radians,
    /// 30 frames per dot, a head-movement step of 300 frames looking at the centre while
    /// turning, nodding and leaning, and some blinks and glances away.
    pub(crate) fn run(head: [f32; 3], noise: f32, z: ZSign, seed: u64) -> PhoneRun {
        run_at(&DOTS_13, head, noise, z, seed)
    }

    /// [`run`] at the dots `dots`.
    pub(crate) fn run_at(dots_at: &[[f32; 2]], head: [f32; 3], noise: f32, z: ZSign, seed: u64) -> PhoneRun {
        let mut rng = Rng::new(seed);
        let gravity = [0.0, -1.0, 0.0];
        let mut dots = Vec::new();
        for (k, t) in dots_at.iter().enumerate() {
            let target = screen_point(t[0], t[1]);
            let mut frames = Vec::new();
            for i in 0..30 {
                let sway = [0.004 * rng.normal(), 0.004 * rng.normal(), 0.006 * rng.normal()];
                let h = [head[0] + sway[0], head[1] + sway[1], head[2] + sway[2]];
                // Eye noise as a target offset at the screen distance.
                let jitter = noise * h[2];
                let mut aim = [target[0] + jitter * rng.normal(), target[1] + jitter * rng.normal(), target[2]];
                if (i + k) % 17 == 0 {
                    // A glance away.
                    aim[0] += 0.3;
                }
                let blink = if (i + 3 * k) % 23 == 0 { 0.9 } else { 0.0 };
                let g = Gaze { head: h, yaw: 0.02 * rng.normal(), pitch: 0.02 * rng.normal(), target: aim, blink };
                frames.push(sample(&g, z, gravity));
            }
            dots.push(DotFrames { target: *t, head_movement: false, frames });
        }
        let centre = screen_point(0.5, 0.5);
        let mut frames = Vec::new();
        for i in 0..300 {
            let phase = i as f32 / 300.0 * std::f32::consts::TAU;
            let h = [head[0] + 0.05 * (2.0 * phase).sin(), head[1] + 0.04 * phase.sin(), head[2] + 0.08 * (3.0 * phase).cos()];
            let jitter = noise * h[2];
            let aim = [centre[0] + jitter * rng.normal(), centre[1] + jitter * rng.normal(), 0.0];
            let g = Gaze { head: h, yaw: 0.25 * (2.0 * phase).sin(), pitch: 0.2 * phase.cos(), target: aim, blink: 0.0 };
            frames.push(sample(&g, z, gravity));
        }
        dots.push(DotFrames { target: [0.5, 0.5], head_movement: true, frames });
        PhoneRun { dots, webcam_run: None }
    }

    fn cfg() -> FitConfig {
        FitConfig { min_dots: 5, ..FitConfig::default() }
    }

    #[test]
    fn recovers_the_screen_from_synthetic_runs_and_both_signs_agree() {
        let mut errors = Vec::new();
        for z in [ZSign::Positive, ZSign::Negative] {
            let runs = vec![run([0.0, 0.15, 0.6], 0.01, z, 1), run([0.03, 0.12, 0.65], 0.01, z, 2)];
            let r = fit_runs(&runs, &cfg()).unwrap();
            let c = &r.calibration;
            eprintln!(
                "{z:?}: {} lambda {} held-out {:.4} (nested {}), LOTO {:.4}, run-out {:?}, baseline {:.3}, {:.2} s",
                c.set.name(),
                c.lambda,
                c.held_out_error,
                r.nested,
                c.loto_error,
                c.run_out_error,
                r.baseline,
                r.seconds
            );
            assert!(r.nested);
            assert!(c.held_out_error < 0.06, "{}", c.held_out_error);
            assert!(c.run_out_error.is_some_and(|e| e < 0.1));
            assert_eq!((c.runs, c.dots_used), (2, 13));
            // Predictions on a fresh frame land near the target.
            let s = sample(&Gaze { head: [0.01, 0.14, 0.62], yaw: 0.0, pitch: 0.0, target: screen_point(0.3, 0.6), blink: 0.0 }, z, [0.0, -1.0, 0.0]);
            let p = c.predict(&s).unwrap();
            assert!((p[0] - 0.3).abs() < 0.08 && (p[1] - 0.6).abs() < 0.08, "{p:?}");
            errors.push((c.set, c.held_out_error));
        }
        // The face at negative z is the same calibration problem with some signs flipped.
        assert_eq!(errors[0].0, errors[1].0);
        assert!((errors[0].1 - errors[1].1).abs() < 1e-3, "{errors:?}");
    }

    #[test]
    fn head_movement_teaches_head_pitch_apart_from_eye_rotation() {
        // Calibrated with the head-movement step, a nod while looking at one point barely moves
        // the estimate.
        let r = fit_runs(&[run([0.0, 0.15, 0.6], 0.005, ZSign::Positive, 3)], &cfg()).unwrap();
        let c = &r.calibration;
        let target = screen_point(0.5, 0.4);
        let at = |pitch: f32| c.predict(&sample(&Gaze { head: [0.0, 0.15, 0.6], yaw: 0.0, pitch, target, blink: 0.0 }, ZSign::Positive, [0.0, -1.0, 0.0])).unwrap();
        let (up, down) = (at(0.15), at(-0.15));
        assert!((up[1] - down[1]).abs() < 0.05, "nodding moved the estimate from {down:?} to {up:?}");
        assert!(c.set != FeatureSet::Eyes || (up[1] - 0.4).abs() < 0.08);
    }

    #[test]
    fn too_little_data_fails_cleanly() {
        assert_eq!(fit_runs(&[], &cfg()), Err(PhoneFitError::NoData));
        let mut r = run([0.0, 0.15, 0.6], 0.01, ZSign::Positive, 4);
        r.dots.truncate(3);
        assert!(matches!(fit_runs(&[r], &cfg()), Err(PhoneFitError::TooFewDots { usable: 3, .. })));
        // Frames that say nothing about the target: no better than a constant guess.
        let mut r = run([0.0, 0.15, 0.6], 0.01, ZSign::Positive, 5);
        let first = r.dots[0].frames.clone();
        for d in &mut r.dots {
            d.frames = first.clone();
        }
        assert!(matches!(fit_runs(&[r], &cfg()), Err(PhoneFitError::TooInaccurate { .. })));
    }

    #[test]
    fn recentre_removes_an_offset() {
        let r = fit_runs(&[run([0.0, 0.15, 0.6], 0.005, ZSign::Positive, 6)], &cfg()).unwrap();
        let mut c = r.calibration;
        c.offset = [0.05, -0.04];
        let dots: Vec<DotFrames> = [[0.5, 0.5], [0.2, 0.3], [0.8, 0.7]]
            .iter()
            .map(|t| {
                let aim = screen_point(t[0], t[1]);
                let frames = (0..20).map(|_| sample(&Gaze { head: [0.0, 0.15, 0.6], yaw: 0.0, pitch: 0.0, target: aim, blink: 0.0 }, ZSign::Positive, [0.0, -1.0, 0.0])).collect();
                DotFrames { target: *t, head_movement: false, frames }
            })
            .collect();
        let re = recentre(&c, &dots, &cfg()).unwrap();
        assert!(re.before > 0.05 && re.after < re.before / 2.0, "{re:?}");
        assert!(re.offset[0].abs() < 0.03 && re.offset[1].abs() < 0.03, "{re:?}");
        assert!((tilt_degrees([0.0, -1.0, 0.0], [0.0, -0.996, 0.0872]) - 5.0).abs() < 0.1);
    }
}
