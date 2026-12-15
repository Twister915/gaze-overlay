//! Per-user calibration: robust per-target sample cleaning, standardised ridge
//! regression from [`Features`] to normalized screen coordinates, model selection by
//! leave-one-target-out (LOTO) cross-validation, and an error covariance derived from
//! the held-out residuals.
//!
//! The covariance is split in two parts, because they behave differently over time:
//! * `cov_bias` â€” the covariance of each target's *mean* held-out residual: the
//!   systematic error of the mapping at a screen location, which no temporal
//!   averaging removes;
//! * `cov_noise` â€” the pooled within-target scatter of single-frame residuals: the
//!   frame-to-frame noise the temporal filter averages down.
//!
//! The systematic part is modelled as `CÂ·(1 + h)`, where `h` is the leverage of the
//! (eye + head) feature vector under the calibration's design (â‰ˆ squared Mahalanobis
//! distance from the calibrated poses / gaze range divided by the number of targets).
//! `C` is estimated from the LOTO residuals, each divided by `1 + h` of its held-out
//! target, so corner targets (which are extrapolated when left out) do not inflate the
//! covariance of interior points, while points outside the calibrated range (head
//! moved, gaze beyond the targets) get proportionally wider ellipses. At run time the
//! expected per-frame feature-noise contribution is subtracted from `h`.
//! `cov_noise` is inflated by tracking quality in the tracker.

use crate::features::{FeatureSet, Features, HeadReference};
use crate::linalg::{chol_inverse, chol_solve, cholesky, quad_form};
use crate::tracker::Observation;

/// Calibration fitting options.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationConfig {
    /// Samples with confidence below this (or blinks) are discarded.
    pub min_confidence: f32,
    /// Robust z-score (median/MAD of the eye offset) beyond which a sample is an
    /// outlier within its target.
    pub outlier_z: f32,
    /// A target needs at least this many clean samples to be used.
    pub min_samples_per_target: usize,
    /// At least this many usable targets are needed to fit.
    pub min_targets: usize,
    /// Ridge strengths tried (on standardised features, per unit target weight).
    pub lambdas: Vec<f64>,
    /// Feature sets tried.
    pub feature_sets: Vec<FeatureSet>,
    /// A simpler model is preferred if its CV score is within this fraction of the best.
    pub simplicity_tolerance: f64,
    /// `fit` fails with [`CalibrationError::TooInaccurate`] if the held-out mean
    /// error (normalized screen units) exceeds this.
    pub max_mean_error: f32,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.3,
            outlier_z: 3.5,
            min_samples_per_target: 5,
            min_targets: 6,
            lambdas: (0..13).map(|i| 10f64.powf(-4.0 + 0.5 * f64::from(i))).collect(),
            feature_sets: FeatureSet::ALL.to_vec(),
            simplicity_tolerance: 0.05,
            max_mean_error: 0.2,
        }
    }
}

/// Recommended 13-point target layout (normalized screen coords). The first target
/// is the screen centre, where the head reference should be captured.
pub fn default_targets() -> Vec<[f32; 2]> {
    vec![
        [0.5, 0.5],
        [0.1, 0.1],
        [0.5, 0.1],
        [0.9, 0.1],
        [0.9, 0.5],
        [0.9, 0.9],
        [0.5, 0.9],
        [0.1, 0.9],
        [0.1, 0.5],
        [0.3, 0.3],
        [0.7, 0.3],
        [0.7, 0.7],
        [0.3, 0.7],
    ]
}

/// Errors from calibration fitting.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CalibrationError {
    /// The observation was computed against a different head reference than the one
    /// the builder was created with.
    #[error("observation belongs to head reference {got:#x}, builder uses {expected:#x}")]
    ReferenceMismatch {
        /// Builder's reference id.
        expected: u64,
        /// Observation's reference id.
        got: u64,
    },
    /// Not enough targets with enough clean samples.
    #[error("only {usable} usable calibration targets, need at least {required}")]
    TooFewTargets {
        /// Targets that passed cleaning.
        usable: usize,
        /// Required number.
        required: usize,
    },
    /// The best model's held-out error is too large to be useful.
    #[error("calibration too inaccurate: held-out mean error {mean_error:.3} (limit {limit:.3})")]
    TooInaccurate {
        /// Held-out mean error, normalized screen units.
        mean_error: f32,
        /// Configured limit.
        limit: f32,
        /// Full report, for the UI.
        report: Box<CalibrationReport>,
    },
    /// The regression could not be solved (degenerate data).
    #[error("calibration data are degenerate (no model could be fitted)")]
    Degenerate,
}

/// Overall verdict for the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationQuality {
    /// Held-out mean error < 0.04 (â‰ˆ 2.4 cm on a 60 cm wide screen).
    Good,
    /// < 0.08.
    Fair,
    /// Anything worse (but within the configured limit).
    Poor,
}

/// Per-target part of the report.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetReport {
    /// Target position.
    pub target: [f32; 2],
    /// Samples used.
    pub samples_used: usize,
    /// Samples rejected (blink, low confidence, outlier).
    pub samples_rejected: usize,
    /// Whether the target took part in the fit.
    pub used: bool,
    /// Mean held-out (LOTO) error of its frames, normalized units (NaN if unused).
    pub mean_error: f32,
    /// Mean held-out residual (prediction âˆ’ target), normalized units.
    pub bias: [f32; 2],
}

/// Calibration report.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationReport {
    /// Per-target details in the order targets were first seen.
    pub targets: Vec<TargetReport>,
    /// Mean over used targets of their held-out mean error (normalized units).
    pub mean_error: f32,
    /// Median of the per-target held-out errors.
    pub median_error: f32,
    /// Worst per-target held-out error.
    pub max_error: f32,
    /// Held-out per-frame RMS error along x and y.
    pub rms_xy: [f32; 2],
    /// Chosen feature set.
    pub feature_set: FeatureSet,
    /// Chosen ridge strength.
    pub lambda: f64,
    /// Every (feature set, lambda, CV score = mean per-target MSE) tried.
    pub candidates: Vec<(FeatureSet, f64, f64)>,
    /// Verdict.
    pub quality: CalibrationQuality,
}

/// Standardisation + ridge coefficients for one output pair.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LinearModel {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub intercept: [f64; 2],
    /// `p` rows of (x coef, y coef) on standardised inputs.
    pub coef: Vec<[f64; 2]>,
}

impl LinearModel {
    fn predict(&self, x: &[f64]) -> [f64; 2] {
        let mut y = self.intercept;
        for (j, &v) in x.iter().enumerate() {
            let z = (v - self.mean[j]) / self.scale[j];
            y[0] += self.coef[j][0] * z;
            y[1] += self.coef[j][1] * z;
        }
        y
    }
}

/// Extrapolation detector: leverage of a standardised geometric feature vector.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Domain {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    /// `(Z^T W Z + Î» T I)^-1`, row-major.
    pub minv: Vec<f64>,
    /// Expected leverage contributed by single-frame feature noise (subtracted at run
    /// time so that a typical frame at a calibrated pose has `h â‰ˆ 0`-ish leverage).
    pub noise_leverage: f64,
}

impl Domain {
    const SET: FeatureSet = FeatureSet::EyesHead;
    /// Strong shrinkage of the standardised feature correlation matrix (`R + Î»I`).
    /// With ~13 targets in 8 dimensions the sample correlations are mostly spurious
    /// (the head turns with the gaze during calibration, sway is slow); unshrunk, any
    /// ordinary later frame that breaks those correlations looks like extrapolation.
    /// With Î» = 0.5 a feature `k` standard deviations outside the calibrated mean adds
    /// roughly `kÂ² / (1.5 T)` to the leverage.
    const LAMBDA: f64 = 0.5;

    fn leverage(&self, x: &[f64]) -> f64 {
        let z: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(j, &v)| (v - self.mean[j]) / self.scale[j])
            .collect();
        quad_form(&self.minv, &z)
    }

    /// Leverage of a deviation vector (no centring).
    fn leverage_of_deviation(&self, d: &[f64]) -> f64 {
        let z: Vec<f64> = d.iter().enumerate().map(|(j, &v)| v / self.scale[j]).collect();
        quad_form(&self.minv, &z)
    }

    /// Variance inflation `1 + h` (noise-corrected) for a feature vector.
    fn inflation(&self, x: &[f64]) -> f64 {
        1.0 + (self.leverage(x) - self.noise_leverage).max(0.0)
    }
}

/// A fitted per-user calibration (includes the head reference it was fitted against).
/// Serialise with [`Calibration::to_bytes`]; restore with [`Calibration::from_bytes`].
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    pub(crate) reference: HeadReference,
    pub(crate) feature_set: FeatureSet,
    pub(crate) lambda: f64,
    pub(crate) model: LinearModel,
    pub(crate) domain: Domain,
    pub(crate) cov_bias: [[f64; 2]; 2],
    pub(crate) cov_noise: [[f64; 2]; 2],
    pub(crate) mean_error: f32,
    pub(crate) target_count: u32,
}

/// Output of [`Calibration::predict`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    /// Raw (unfiltered) normalized screen position.
    pub pos: [f64; 2],
    /// Systematic-error covariance at this point (already inflated for extrapolation).
    pub cov_bias: [[f64; 2]; 2],
    /// Single-frame noise covariance (before tracking-quality inflation).
    pub cov_noise: [[f64; 2]; 2],
    /// Variance inflation factor `1 + h` applied to the systematic part (>= 1; grows
    /// as the head pose or gaze leaves the calibrated range).
    pub extrapolation: f64,
}

impl Calibration {
    /// The head reference this calibration was fitted against.
    pub fn reference(&self) -> &HeadReference {
        &self.reference
    }

    /// Chosen feature set.
    pub fn feature_set(&self) -> FeatureSet {
        self.feature_set
    }

    /// Chosen ridge strength.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Held-out mean error at fit time (normalized units).
    pub fn mean_error(&self) -> f32 {
        self.mean_error
    }

    /// Number of targets used.
    pub fn target_count(&self) -> u32 {
        self.target_count
    }

    /// Systematic-error covariance at zero leverage (normalized unitsÂ²); a prediction
    /// scales it by `1 + h` ([`Prediction::extrapolation`]).
    pub fn cov_bias(&self) -> [[f64; 2]; 2] {
        self.cov_bias
    }

    /// Single-frame noise covariance (normalized unitsÂ²).
    pub fn cov_noise(&self) -> [[f64; 2]; 2] {
        self.cov_noise
    }

    /// Regression coefficients in raw feature units (screen units per feature unit),
    /// one `[x, y]` pair per input of [`Calibration::feature_set`], in
    /// [`FeatureSet::input_names`] order. For inspection and debugging.
    pub fn coefficients(&self) -> Vec<[f64; 2]> {
        self.model
            .coef
            .iter()
            .zip(&self.model.scale)
            .map(|(c, s)| [c[0] / s, c[1] / s])
            .collect()
    }

    /// Maps features to a screen position with its uncertainty.
    pub fn predict(&self, f: &Features) -> Prediction {
        let mut x = Vec::with_capacity(self.feature_set.dim());
        self.feature_set.build(f, &mut x);
        let pos = self.model.predict(&x);
        let mut g = Vec::with_capacity(Domain::SET.dim());
        Domain::SET.build(f, &mut g);
        let infl = self.domain.inflation(&g);
        let b = self.cov_bias;
        Prediction {
            pos,
            cov_bias: [[b[0][0] * infl, b[0][1] * infl], [b[1][0] * infl, b[1][1] * infl]],
            cov_noise: self.cov_noise,
            extrapolation: infl,
        }
    }
}

#[derive(Debug, Clone)]
struct Group {
    target: [f32; 2],
    samples: Vec<Features>,
    rejected: usize,
}

/// Accumulates calibration samples and fits a [`Calibration`].
///
/// Feed it every frame's [`Observation`] while a target is displayed (skip the first
/// ~0.4 s after the target appears so the eyes have landed). Samples with the same
/// target coordinates form one cross-validation group.
#[derive(Debug, Clone)]
pub struct CalibrationBuilder {
    reference: HeadReference,
    config: CalibrationConfig,
    groups: Vec<Group>,
}

/// Prepared (standardised) normal equations for one training subset.
struct Normal {
    p: usize,
    mean: Vec<f64>,
    scale: Vec<f64>,
    ybar: [f64; 2],
    wsum: f64,
    /// `Z^T W Z`, row-major `p x p`.
    a: Vec<f64>,
    /// `Z^T W (y - ybar)`, `p` rows.
    b: Vec<[f64; 2]>,
}

fn prepare(x: &[f64], p: usize, y: &[[f64; 2]], w: &[f64], rows: &[usize], floors: &[f64]) -> Normal {
    let wsum: f64 = rows.iter().map(|&i| w[i]).sum();
    let mut mean = vec![0.0; p];
    let mut ybar = [0.0; 2];
    for &i in rows {
        for j in 0..p {
            mean[j] += w[i] * x[i * p + j];
        }
        ybar[0] += w[i] * y[i][0];
        ybar[1] += w[i] * y[i][1];
    }
    mean.iter_mut().for_each(|m| *m /= wsum);
    ybar[0] /= wsum;
    ybar[1] /= wsum;
    let mut scale = vec![0.0; p];
    for &i in rows {
        for j in 0..p {
            scale[j] += w[i] * (x[i * p + j] - mean[j]).powi(2);
        }
    }
    for j in 0..p {
        scale[j] = (scale[j] / wsum).sqrt().max(floors[j]);
    }
    let mut a = vec![0.0; p * p];
    let mut b = vec![[0.0; 2]; p];
    let mut z = vec![0.0; p];
    for &i in rows {
        for j in 0..p {
            z[j] = (x[i * p + j] - mean[j]) / scale[j];
        }
        let wi = w[i];
        let dy = [y[i][0] - ybar[0], y[i][1] - ybar[1]];
        for j in 0..p {
            let wz = wi * z[j];
            b[j][0] += wz * dy[0];
            b[j][1] += wz * dy[1];
            for k in j..p {
                a[j * p + k] += wz * z[k];
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            a[j * p + k] = a[k * p + j];
        }
    }
    Normal {
        p,
        mean,
        scale,
        ybar,
        wsum,
        a,
        b,
    }
}

impl Normal {
    /// Cholesky factor of `A + lambda * wsum * diag(pen)` (`pen = None`: identity).
    fn factor(&self, lambda: f64, pen: Option<&[f64]>) -> Option<Vec<f64>> {
        let p = self.p;
        let mut m = self.a.clone();
        for j in 0..p {
            let k = pen.map_or(1.0, |v| v[j]);
            m[j * p + j] += lambda * self.wsum * k + 1e-12;
        }
        cholesky(&mut m, p).then_some(m)
    }

    /// Ridge solution with per-output penalty multipliers (`pen[0]` for screen x,
    /// `pen[1]` for screen y).
    fn solve(&self, lambda: f64, pen: &[Vec<f64>; 2]) -> Option<LinearModel> {
        let p = self.p;
        let mut cols = [Vec::new(), Vec::new()];
        for (o, col) in cols.iter_mut().enumerate() {
            let l = self.factor(lambda, Some(&pen[o]))?;
            let mut c: Vec<f64> = self.b.iter().map(|v| v[o]).collect();
            chol_solve(&l, p, &mut c);
            *col = c;
        }
        let [cx, cy] = cols;
        if !cx.iter().chain(&cy).all(|v| v.is_finite()) {
            return None;
        }
        Some(LinearModel {
            mean: self.mean.clone(),
            scale: self.scale.clone(),
            intercept: self.ybar,
            coef: cx.into_iter().zip(cy).map(|(a, b)| [a, b]).collect(),
        })
    }
}

/// Design matrix for one feature set.
struct Design {
    p: usize,
    x: Vec<f64>,
}

fn robust_center_scale(v: &mut [f32]) -> (f32, f32) {
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    let med = if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) };
    let mut dev: Vec<f32> = v.iter().map(|x| (x - med).abs()).collect();
    dev.sort_unstable_by(f32::total_cmp);
    let mad = if n % 2 == 1 { dev[n / 2] } else { 0.5 * (dev[n / 2 - 1] + dev[n / 2]) };
    (med, 1.4826 * mad)
}

impl CalibrationBuilder {
    /// New builder for observations computed against `reference` (usually the one
    /// returned by the tracker's reference capture at the centre target).
    pub fn new(reference: HeadReference, config: CalibrationConfig) -> Self {
        Self {
            reference,
            config,
            groups: Vec::new(),
        }
    }

    /// The head reference the calibration will contain.
    pub fn reference(&self) -> &HeadReference {
        &self.reference
    }

    /// Adds one frame's observation taken while the user looked at `target`.
    /// Low-confidence frames and blinks are accepted but counted as rejected.
    pub fn add_sample(&mut self, target: [f32; 2], obs: &Observation) -> Result<(), CalibrationError> {
        if obs.reference_id != self.reference.id {
            return Err(CalibrationError::ReferenceMismatch {
                expected: self.reference.id,
                got: obs.reference_id,
            });
        }
        let idx = match self
            .groups
            .iter()
            .position(|g| (g.target[0] - target[0]).abs() < 1e-6 && (g.target[1] - target[1]).abs() < 1e-6)
        {
            Some(i) => i,
            None => {
                self.groups.push(Group {
                    target,
                    samples: Vec::new(),
                    rejected: 0,
                });
                self.groups.len() - 1
            }
        };
        let g = &mut self.groups[idx];
        let ok = !obs.quality.blink
            && obs.quality.confidence >= self.config.min_confidence
            && obs.features.gaze_offset.iter().all(|v| v.is_finite());
        if ok {
            g.samples.push(obs.features.clone());
        } else {
            g.rejected += 1;
        }
        Ok(())
    }

    /// Number of distinct targets seen.
    pub fn target_count(&self) -> usize {
        self.groups.len()
    }

    /// Accepted samples for `target` so far (before outlier rejection).
    pub fn samples_for(&self, target: [f32; 2]) -> usize {
        self.groups
            .iter()
            .find(|g| g.target == target)
            .map_or(0, |g| g.samples.len())
    }

    /// Discards all samples of `target` (e.g. to redo it).
    pub fn clear_target(&mut self, target: [f32; 2]) {
        self.groups.retain(|g| g.target != target);
    }

    /// Fits the calibration. See the module docs for the method.
    pub fn fit(&self) -> Result<(Calibration, CalibrationReport), CalibrationError> {
        let cfg = &self.config;
        // 1. Per-target cleaning (median/MAD on the eye offset).
        let mut reports: Vec<TargetReport> = Vec::new();
        let mut clean: Vec<(usize, Vec<&Features>)> = Vec::new();
        for (gi, g) in self.groups.iter().enumerate() {
            let mut kept: Vec<&Features> = Vec::new();
            let mut rejected = g.rejected;
            if !g.samples.is_empty() {
                let mut xs: Vec<f32> = g.samples.iter().map(|f| f.gaze_offset[0]).collect();
                let mut ys: Vec<f32> = g.samples.iter().map(|f| f.gaze_offset[1]).collect();
                let (mx, sx) = robust_center_scale(&mut xs);
                let (my, sy) = robust_center_scale(&mut ys);
                let (sx, sy) = (sx.max(0.002), sy.max(0.002));
                for f in &g.samples {
                    let zx = (f.gaze_offset[0] - mx).abs() / sx;
                    let zy = (f.gaze_offset[1] - my).abs() / sy;
                    if zx <= cfg.outlier_z && zy <= cfg.outlier_z {
                        kept.push(f);
                    } else {
                        rejected += 1;
                    }
                }
            }
            let used = kept.len() >= cfg.min_samples_per_target;
            reports.push(TargetReport {
                target: g.target,
                samples_used: if used { kept.len() } else { 0 },
                samples_rejected: rejected + if used { 0 } else { kept.len() },
                used,
                mean_error: f32::NAN,
                bias: [f32::NAN; 2],
            });
            if used {
                clean.push((gi, kept));
            }
        }
        let t_count = clean.len();
        if t_count < cfg.min_targets.max(3) {
            return Err(CalibrationError::TooFewTargets {
                usable: t_count,
                required: cfg.min_targets.max(3),
            });
        }

        // 2. Flatten: rows, targets, weights (each target has total weight 1).
        let mut feats: Vec<&Features> = Vec::new();
        let mut y: Vec<[f64; 2]> = Vec::new();
        let mut group_of: Vec<usize> = Vec::new();
        let mut w: Vec<f64> = Vec::new();
        for (t, (gi, kept)) in clean.iter().enumerate() {
            let tg = self.groups[*gi].target;
            for f in kept {
                feats.push(f);
                y.push([f64::from(tg[0]), f64::from(tg[1])]);
                group_of.push(t);
                w.push(1.0 / kept.len() as f64);
            }
        }
        let n = feats.len();
        let rows_of: Vec<Vec<usize>> = (0..t_count)
            .map(|t| (0..n).filter(|&i| group_of[i] == t).collect())
            .collect();
        let build = |set: FeatureSet| -> Design {
            let p = set.dim();
            let mut x = Vec::with_capacity(n * p);
            for f in &feats {
                set.build(f, &mut x);
            }
            Design { p, x }
        };

        // 3. LOTO cross-validation over (feature set, lambda).
        let mut candidates: Vec<(FeatureSet, f64, f64)> = Vec::new();
        // residuals[set][lambda][row]
        let mut all_resid: Vec<Vec<Vec<[f64; 2]>>> = Vec::new();
        for &set in &cfg.feature_sets {
            let d = build(set);
            let floors = set.std_floors();
            let pen = set.penalties();
            let mut resid = vec![vec![[f64::NAN; 2]; n]; cfg.lambdas.len()];
            for t in 0..t_count {
                let train: Vec<usize> = (0..n).filter(|&i| group_of[i] != t).collect();
                let ne = prepare(&d.x, d.p, &y, &w, &train, &floors);
                for (li, &lam) in cfg.lambdas.iter().enumerate() {
                    if let Some(m) = ne.solve(lam, &pen) {
                        for &i in &rows_of[t] {
                            let pr = m.predict(&d.x[i * d.p..(i + 1) * d.p]);
                            resid[li][i] = [pr[0] - y[i][0], pr[1] - y[i][1]];
                        }
                    }
                }
            }
            for (li, &lam) in cfg.lambdas.iter().enumerate() {
                let r = &resid[li];
                let score = if r.iter().any(|v| !v[0].is_finite()) {
                    f64::INFINITY
                } else {
                    (0..t_count)
                        .map(|t| {
                            let rows = &rows_of[t];
                            rows.iter().map(|&i| r[i][0].powi(2) + r[i][1].powi(2)).sum::<f64>()
                                / rows.len() as f64
                        })
                        .sum::<f64>()
                        / t_count as f64
                };
                candidates.push((set, lam, score));
            }
            all_resid.push(resid);
        }
        let best = candidates
            .iter()
            .map(|c| c.2)
            .fold(f64::INFINITY, f64::min);
        if !best.is_finite() {
            return Err(CalibrationError::Degenerate);
        }
        // Simplest acceptable: sets in configured (simplest-first) order, larger lambda first.
        let mut chosen: Option<(usize, usize)> = None;
        'outer: for (si, _) in cfg.feature_sets.iter().enumerate() {
            let mut order: Vec<usize> = (0..cfg.lambdas.len()).collect();
            order.sort_by(|&a, &b| cfg.lambdas[b].total_cmp(&cfg.lambdas[a]));
            for li in order {
                let score = candidates[si * cfg.lambdas.len() + li].2;
                if score <= best * (1.0 + cfg.simplicity_tolerance) {
                    chosen = Some((si, li));
                    break 'outer;
                }
            }
        }
        let (si, li) = chosen.ok_or(CalibrationError::Degenerate)?;
        let set = cfg.feature_sets[si];
        let lambda = cfg.lambdas[li];
        let resid = &all_resid[si][li];

        // 4. Extrapolation model on the geometric features, and each target's leverage
        //    when it was held out (how far its LOTO prediction extrapolated).
        let dd = build(Domain::SET);
        let dfloors = Domain::SET.std_floors();
        let domain_from = |rows: &[usize]| -> Option<Domain> {
            let ne = prepare(&dd.x, dd.p, &y, &w, rows, &dfloors);
            let l = ne.factor(Domain::LAMBDA, None)?;
            Some(Domain {
                mean: ne.mean.clone(),
                scale: ne.scale.clone(),
                minv: chol_inverse(&l, dd.p),
                noise_leverage: 0.0,
            })
        };
        let target_mean = |t: usize| -> Vec<f64> {
            let rows = &rows_of[t];
            let mut m = vec![0.0; dd.p];
            for &i in rows {
                for j in 0..dd.p {
                    m[j] += dd.x[i * dd.p + j] / rows.len() as f64;
                }
            }
            m
        };
        let h_loo: Vec<f64> = (0..t_count)
            .map(|t| {
                let train: Vec<usize> = (0..n).filter(|&i| group_of[i] != t).collect();
                domain_from(&train).map_or(0.0, |d| d.leverage(&target_mean(t)))
            })
            .collect();
        let all: Vec<usize> = (0..n).collect();
        let mut domain = domain_from(&all).ok_or(CalibrationError::Degenerate)?;
        let mut noise_lev = 0.0;
        for t in 0..t_count {
            let m = target_mean(t);
            let rows = &rows_of[t];
            for &i in rows {
                let d: Vec<f64> = (0..dd.p).map(|j| dd.x[i * dd.p + j] - m[j]).collect();
                noise_lev += domain.leverage_of_deviation(&d) / rows.len() as f64;
            }
        }
        domain.noise_leverage = noise_lev / t_count as f64;

        // 5. Error statistics and covariance from held-out residuals.
        let mut cov_bias = [[0.0f64; 2]; 2];
        let mut cov_noise = [[0.0f64; 2]; 2];
        let mut per_target_err = Vec::with_capacity(t_count);
        let mut sq = [0.0f64; 2];
        for (t, (gi, _)) in clean.iter().enumerate() {
            let rows = &rows_of[t];
            let k = rows.len() as f64;
            let b = [
                rows.iter().map(|&i| resid[i][0]).sum::<f64>() / k,
                rows.iter().map(|&i| resid[i][1]).sum::<f64>() / k,
            ];
            let inv_infl = 1.0 / (1.0 + h_loo[t]);
            for i in 0..2 {
                for j in 0..2 {
                    cov_bias[i][j] += b[i] * b[j] * inv_infl;
                }
            }
            let mut err = 0.0;
            for &r in rows {
                let d = [resid[r][0] - b[0], resid[r][1] - b[1]];
                for i in 0..2 {
                    for j in 0..2 {
                        cov_noise[i][j] += d[i] * d[j];
                    }
                }
                err += resid[r][0].hypot(resid[r][1]);
                sq[0] += resid[r][0].powi(2);
                sq[1] += resid[r][1].powi(2);
            }
            let err = (err / k) as f32;
            per_target_err.push(err);
            let rep = &mut reports[*gi];
            rep.mean_error = err;
            rep.bias = [b[0] as f32, b[1] as f32];
        }
        let dof_noise = (n - t_count).max(1) as f64;
        for i in 0..2 {
            for j in 0..2 {
                cov_bias[i][j] /= t_count as f64;
                cov_noise[i][j] /= dof_noise;
            }
        }
        // Floors: never claim better than ~0.5% of the screen systematically or ~0.3%
        // per frame.
        cov_bias[0][0] += 0.005f64.powi(2);
        cov_bias[1][1] += 0.005f64.powi(2);
        cov_noise[0][0] += 0.003f64.powi(2);
        cov_noise[1][1] += 0.003f64.powi(2);

        let mean_error = per_target_err.iter().sum::<f32>() / t_count as f32;
        let mut sorted = per_target_err.clone();
        sorted.sort_unstable_by(f32::total_cmp);
        let median_error = if t_count % 2 == 1 {
            sorted[t_count / 2]
        } else {
            0.5 * (sorted[t_count / 2 - 1] + sorted[t_count / 2])
        };
        let max_error = sorted[t_count - 1];
        let quality = if mean_error < 0.04 {
            CalibrationQuality::Good
        } else if mean_error < 0.08 {
            CalibrationQuality::Fair
        } else {
            CalibrationQuality::Poor
        };
        let report = CalibrationReport {
            targets: reports,
            mean_error,
            median_error,
            max_error,
            rms_xy: [(sq[0] / n as f64).sqrt() as f32, (sq[1] / n as f64).sqrt() as f32],
            feature_set: set,
            lambda,
            candidates,
            quality,
        };
        if mean_error > cfg.max_mean_error {
            tracing::warn!(mean_error, "calibration rejected as too inaccurate");
            return Err(CalibrationError::TooInaccurate {
                mean_error,
                limit: cfg.max_mean_error,
                report: Box::new(report),
            });
        }

        // 6. Final model on all targets.
        let d = build(set);
        let ne = prepare(&d.x, d.p, &y, &w, &all, &set.std_floors());
        let model = ne.solve(lambda, &set.penalties()).ok_or(CalibrationError::Degenerate)?;

        tracing::info!(
            feature_set = set.name(),
            lambda,
            mean_error,
            targets = t_count,
            "calibration fitted"
        );
        Ok((
            Calibration {
                reference: self.reference.clone(),
                feature_set: set,
                lambda,
                model,
                domain,
                cov_bias,
                cov_noise,
                mean_error,
                target_count: t_count as u32,
            },
            report,
        ))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::anchor::Template;
    use crate::synth::Rng;
    use crate::tracker::Quality;

    pub(crate) fn dummy_reference() -> HeadReference {
        let mut r = HeadReference {
            id: 0,
            frame_size: [640, 480],
            bridge: Template {
                width: 4,
                height: 4,
                spacing: 0.02,
                // Zero mean, unit norm (sum of squares of i - 7.5 over 0..16 is 340).
                data: (0..16).map(|i| (i as f32 - 7.5) / 340f32.sqrt()).collect(),
            },
            nose: None,
            anchor_pos: [0.5, 0.4],
            unit: 0.1,
            roll: 0.0,
            eye_offsets: [[-0.5, 0.06], [0.5, 0.06]],
            nose_offset: [0.0, 0.86],
            box_offset: [0.0, -0.2],
            box_unit_ratio: 0.5,
            provisional: false,
        };
        r.id = r.compute_id();
        r
    }

    fn obs(reference: &HeadReference, f: Features, conf: f32) -> Observation {
        Observation {
            timestamp: 0.0,
            reference_id: reference.id,
            features: f,
            quality: Quality {
                confidence: conf,
                ..Quality::default()
            },
        }
    }

    /// Known linear ground truth: screen = AÂ·[eye, head] + c + noise. The fit must
    /// recover it, pick a model with head terms, and report a sensible error.
    #[test]
    fn ridge_recovers_known_linear_map() {
        let reference = dummy_reference();
        let mut b = CalibrationBuilder::new(reference.clone(), CalibrationConfig::default());
        let mut rng = Rng::new(3);
        // Ground truth (inverse direction is what we sample): choose features, compute
        // targets from them.
        let truth = |e: [f32; 2], h: [f32; 2]| -> [f32; 2] {
            [0.5 + 5.0 * e[0] + 0.3 * h[0], 0.5 + 7.0 * e[1] - 0.2 * h[1]]
        };
        let mut test_pts = Vec::new();
        for (k, t) in default_targets().iter().enumerate() {
            // Head drifts per target so head terms are identifiable.
            let h = [rng.range(-0.3, 0.3), rng.range(-0.3, 0.3)];
            // Eye offset that maps to this target given h.
            let e = [(t[0] - 0.5 - 0.3 * h[0]) / 5.0, (t[1] - 0.5 + 0.2 * h[1]) / 7.0];
            for _ in 0..20 {
                let f = Features {
                    gaze_offset: [e[0] + 0.001 * rng.normal(), e[1] + 0.001 * rng.normal()],
                    head_position: h,
                    appearance: vec![0.0; crate::features::APPEARANCE_LEN],
                    ..Features::default()
                };
                b.add_sample(*t, &obs(&reference, f, 0.9)).unwrap();
            }
            // Blinks and garbage get rejected.
            if k % 3 == 0 {
                let mut g = Features {
                    gaze_offset: [0.3, -0.3],
                    ..Features::default()
                };
                b.add_sample(*t, &obs(&reference, g.clone(), 0.9)).unwrap();
                g.gaze_offset = e;
                b.add_sample(*t, &obs(&reference, g, 0.05)).unwrap();
            }
            test_pts.push((e, h));
        }
        let (cal, rep) = b.fit().unwrap();
        assert!(rep.mean_error < 0.02, "mean error {}", rep.mean_error);
        assert_ne!(cal.feature_set(), FeatureSet::Eyes, "head terms must be selected");
        assert!(rep.targets.iter().filter(|t| t.target[0] == 0.5 && t.target[1] == 0.5).all(|t| t.samples_rejected == 2));
        // Prediction on new points.
        for _ in 0..20 {
            let e = [rng.range(-0.08, 0.08), rng.range(-0.06, 0.06)];
            let h = [rng.range(-0.25, 0.25), rng.range(-0.25, 0.25)];
            let f = Features {
                gaze_offset: e,
                head_position: h,
                appearance: vec![0.0; crate::features::APPEARANCE_LEN],
                ..Features::default()
            };
            let p = cal.predict(&f);
            let t = truth(e, h);
            let err = (p.pos[0] - f64::from(t[0])).hypot(p.pos[1] - f64::from(t[1]));
            assert!(err < 0.03, "err {err}");
        }
        // Far outside the calibrated head range â†’ inflated covariance.
        let far = Features {
            gaze_offset: [0.0, 0.0],
            head_position: [3.0, 0.0],
            appearance: vec![0.0; crate::features::APPEARANCE_LEN],
            ..Features::default()
        };
        assert!(cal.predict(&far).extrapolation > 5.0);
        // Mismatched reference is refused.
        let mut other = reference.clone();
        other.id ^= 1;
        assert!(matches!(
            b.clone().add_sample([0.5, 0.5], &obs(&other, Features::default(), 1.0)),
            Err(CalibrationError::ReferenceMismatch { .. })
        ));
    }

    #[test]
    fn too_few_targets_and_hopeless_data_are_rejected() {
        let reference = dummy_reference();
        let mut b = CalibrationBuilder::new(reference.clone(), CalibrationConfig::default());
        let mut rng = Rng::new(5);
        for t in default_targets().iter().take(4) {
            for _ in 0..10 {
                let f = Features {
                    gaze_offset: [rng.range(-0.1, 0.1), rng.range(-0.1, 0.1)],
                    ..Features::default()
                };
                b.add_sample(*t, &obs(&reference, f, 1.0)).unwrap();
            }
        }
        assert!(matches!(b.fit(), Err(CalibrationError::TooFewTargets { usable: 4, .. })));
        // Features unrelated to the targets â†’ too inaccurate.
        for t in default_targets().iter().skip(4) {
            for _ in 0..10 {
                let f = Features {
                    gaze_offset: [rng.range(-0.1, 0.1), rng.range(-0.1, 0.1)],
                    ..Features::default()
                };
                b.add_sample(*t, &obs(&reference, f, 1.0)).unwrap();
            }
        }
        match b.fit() {
            Err(CalibrationError::TooInaccurate { mean_error, report, .. }) => {
                assert!(mean_error > 0.2);
                assert_eq!(report.targets.len(), 13);
            }
            other => panic!("expected TooInaccurate, got {other:?}"),
        }
    }
}
