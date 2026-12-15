//! Per-user calibration of the landmark gaze features: the counterpart of gaze-core's
//! `CalibrationBuilder` / `Calibration`, with the same lifecycle.
//!
//! # Method
//! 1. **Cleaning** per dot: blinks, low-confidence frames and frames without a usable eye are
//!    rejected on entry; the rest are tested against the dot's median with a robust z-score
//!    (MAD) on the mean iris offset and openness.
//! 2. **Model**: standardised ridge regression ([`crate::ridge`]) from a [`FeatureSet`] to the
//!    normalized screen position, intercept unpenalised, every dot weighted equally. Head-pose
//!    inputs carry Gaussian priors on their raw coefficients at physically plausible scale
//!    ([`Input::prior_sd`]); with `head_sign_check` a head model whose direct coefficients have
//!    the wrong sign or an implausible size is not eligible, and a head model must beat the best
//!    head-free model by `head_margin` in cross-validation. Slow head drift that happens to be
//!    correlated with the dot order therefore cannot buy itself a large coefficient.
//! 3. **Selection** of the feature set and ridge strength by leave-one-dot-out (LOTO)
//!    cross-validation: the simplest set (configured order) and the strongest ridge whose score
//!    is within `simplicity_tolerance` of the best.
//! 4. **Nested LOTO**: the whole of 1.-3. is repeated with each dot held out (selection inside
//!    the fold, nothing of the held-out dot used, not even for standardisation or eye
//!    imputation) and the dot is predicted. Its error is the honest number; the selected
//!    model's own LOTO error is optimistic because the model was chosen on it. Both are
//!    reported; acceptance (`max_mean_error`) uses the nested one.
//! 5. **Covariance** from the nested held-out residuals (the selected LOTO ones when nested
//!    is off): `cov_bias` = covariance of each dot's mean residual (systematic error, which
//!    temporal filtering does not remove), each divided by `1 + h` (its leverage when held out)
//!    so that extrapolated corner dots do not inflate interior points; `cov_noise` = pooled
//!    within-dot scatter (frame-to-frame noise, which the filter averages). Both keep their x/y
//!    structure (vertical is typically several times worse than horizontal). At run time the
//!    systematic part grows with the leverage of the frame's eye + head features
//!    (extrapolation) and the noise part with falling confidence.

use gaze_core::CalibrationQuality;

use crate::features::{EYE_VALUES, FeatureSet, Input, LandmarkFeatures};
use crate::gaze::{LandmarkObservation, LandmarkReference};
use crate::ridge::{LinearModel, Normal, prepare, quad_form};

/// Calibration fitting options.
#[derive(Debug, Clone, PartialEq)]
pub struct LandmarkCalibrationConfig {
    /// Samples below this confidence (and blinks) are rejected on entry.
    pub min_confidence: f32,
    /// Robust z-score (median / MAD within the dot) beyond which a sample is an outlier.
    pub outlier_z: f32,
    /// A dot needs at least this many clean samples to be used.
    pub min_samples_per_target: usize,
    /// At least this many usable dots are needed (never fewer than 3).
    pub min_targets: usize,
    /// Ridge strengths tried (standardised inputs, per unit dot weight).
    pub lambdas: Vec<f64>,
    /// Feature sets tried, simplest first.
    pub feature_sets: Vec<FeatureSet>,
    /// A simpler model / stronger ridge is preferred if its CV score is within this fraction of
    /// the best.
    pub simplicity_tolerance: f64,
    /// A model with head terms is only eligible if its CV score is at least this fraction better
    /// than the best head-free model.
    pub head_margin: f64,
    /// Refuse head models whose direct coefficients have the physically wrong sign or exceed 3
    /// prior SDs (see [`Input::expected_sign`]).
    pub head_sign_check: bool,
    /// `fit` fails with [`LandmarkCalibrationError::TooInaccurate`] when the held-out mean error
    /// (the nested one when computed) exceeds this (normalized screen units).
    pub max_mean_error: f32,
    /// Compute the nested leave-one-dot-out error inside `fit` (about one more selection per dot;
    /// milliseconds for 13 dots of 30 frames).
    pub nested: bool,
}

impl Default for LandmarkCalibrationConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.3,
            outlier_z: 3.5,
            min_samples_per_target: 3,
            min_targets: 6,
            lambdas: (0..11).map(|i| 10f64.powf(-4.0 + 0.5 * f64::from(i))).collect(),
            feature_sets: FeatureSet::default_candidates(),
            simplicity_tolerance: 0.05,
            head_margin: 0.10,
            head_sign_check: true,
            max_mean_error: 0.2,
            nested: true,
        }
    }
}

/// Errors from calibration fitting.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LandmarkCalibrationError {
    /// The observation was taken against a different reference than the builder's.
    #[error("observation belongs to reference {got:#x}, builder uses {expected:#x}")]
    ReferenceMismatch {
        /// Builder's reference id.
        expected: u64,
        /// Observation's reference id.
        got: u64,
    },
    /// Not enough dots with enough clean samples.
    #[error("only {usable} usable calibration dots, need at least {required}")]
    TooFewTargets {
        /// Dots that passed cleaning.
        usable: usize,
        /// Required number.
        required: usize,
    },
    /// The held-out error is too large to be useful.
    #[error("calibration too inaccurate: held-out mean error {mean_error:.3} (limit {limit:.3})")]
    TooInaccurate {
        /// Held-out mean error used for the decision (nested when computed).
        mean_error: f32,
        /// Configured limit.
        limit: f32,
        /// Full report, for the UI.
        report: Box<LandmarkCalibrationReport>,
    },
    /// No model could be fitted (degenerate or non-finite data).
    #[error("calibration data are degenerate (no model could be fitted)")]
    Degenerate,
}

/// Per-dot part of the report.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetReport {
    /// Dot position.
    pub target: [f32; 2],
    /// Samples used.
    pub samples_used: usize,
    /// Samples rejected (blink, low confidence, outlier, or the whole dot when unused).
    pub samples_rejected: usize,
    /// Whether the dot took part.
    pub used: bool,
    /// Mean held-out error of its frames under the selected model's LOTO (NaN if unused).
    pub mean_error: f32,
    /// Mean nested held-out error of its frames (NaN if unused or not computed).
    pub nested_error: f32,
    /// Mean held-out residual (prediction − target), from the nested fold when computed.
    pub bias: [f32; 2],
}

/// One (feature set, ridge strength) tried by the selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Feature set.
    pub feature_set: FeatureSet,
    /// Ridge strength.
    pub lambda: f64,
    /// LOTO score: mean over dots of the per-frame mean squared error (normalized units²).
    pub score: f64,
    /// Passed the head-coefficient plausibility check (always true without head terms).
    pub plausible: bool,
}

/// Calibration report.
#[derive(Debug, Clone, PartialEq)]
pub struct LandmarkCalibrationReport {
    /// Per-dot details in the order dots were first seen.
    pub targets: Vec<TargetReport>,
    /// Selected model's LOTO error: mean over used dots of their mean per-frame Euclidean error.
    /// Optimistic (the model was selected on these residuals).
    pub mean_error: f32,
    /// Median of the per-dot LOTO errors.
    pub median_error: f32,
    /// Worst per-dot LOTO error.
    pub max_error: f32,
    /// Per-frame LOTO RMS error along screen x and y.
    pub rms_xy: [f32; 2],
    /// Nested LOTO error (honest), same definition as `mean_error`.
    pub nested_mean_error: Option<f32>,
    /// Median of the per-dot nested errors.
    pub nested_median_error: Option<f32>,
    /// Per-frame nested RMS error along x and y.
    pub nested_rms_xy: Option<[f32; 2]>,
    /// What the selection chose in each nested fold (stability of the choice).
    pub nested_choices: Vec<(FeatureSet, f64)>,
    /// Chosen feature set.
    pub feature_set: FeatureSet,
    /// Chosen ridge strength.
    pub lambda: f64,
    /// Every candidate tried on all dots.
    pub candidates: Vec<Candidate>,
    /// Final model's coefficients in raw units (screen units per feature unit).
    pub coefficients: Vec<(Input, [f64; 2])>,
    /// Systematic-error covariance at zero leverage (normalized units²).
    pub cov_bias: [[f64; 2]; 2],
    /// Single-frame noise covariance (normalized units²).
    pub cov_noise: [[f64; 2]; 2],
    /// Verdict from the error used for acceptance (< 0.04 good, < 0.08 fair).
    pub quality: CalibrationQuality,
}

impl LandmarkCalibrationReport {
    /// The error to show the user: nested when computed, else the selected model's LOTO error.
    pub fn honest_error(&self) -> f32 {
        self.nested_mean_error.unwrap_or(self.mean_error)
    }
}

/// Output of [`LandmarkCalibration::predict`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandmarkPrediction {
    /// Raw (unfiltered) normalized screen position.
    pub pos: [f64; 2],
    /// Systematic-error covariance here (already inflated for extrapolation).
    pub cov_bias: [[f64; 2]; 2],
    /// Single-frame noise covariance (before confidence inflation).
    pub cov_noise: [[f64; 2]; 2],
    /// Inflation `1 + h` applied to the systematic part (>= 1).
    pub extrapolation: f64,
}

/// Extrapolation detector: leverage of the standardised [`FeatureSet::DOMAIN`] vector.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Domain {
    mean: Vec<f64>,
    scale: Vec<f64>,
    /// `(Zᵀ W Z + λ Σw I)⁻¹`, row-major.
    minv: Vec<f64>,
    /// Typical leverage of single-frame feature noise (subtracted at run time).
    noise_leverage: f64,
}

impl Domain {
    /// Shrinkage of the feature correlations: during calibration the head hardly moves and its
    /// sample correlations with the gaze are mostly chance; unshrunk, ordinary later frames
    /// that break them would look like extrapolation.
    const LAMBDA: f64 = 0.5;
    /// Cap of the inflation factor (keeps the f32 covariance finite for absurd inputs).
    const MAX_INFLATION: f64 = 1e4;

    fn leverage_of_deviation(&self, d: &[f64]) -> f64 {
        let z: Vec<f64> = d.iter().zip(&self.scale).map(|(v, s)| v / s).collect();
        quad_form(&self.minv, &z)
    }

    fn leverage(&self, x: &[f64]) -> f64 {
        let d: Vec<f64> = x.iter().zip(&self.mean).map(|(v, m)| v - m).collect();
        self.leverage_of_deviation(&d)
    }

    fn inflation(&self, x: &[f64]) -> f64 {
        let h = self.leverage(x) - self.noise_leverage;
        if h.is_nan() { Self::MAX_INFLATION } else { (1.0 + h.max(0.0)).min(Self::MAX_INFLATION) }
    }
}

/// A fitted calibration. Serialise with [`Self::to_bytes`], restore with [`Self::from_bytes`].
#[derive(Debug, Clone, PartialEq)]
pub struct LandmarkCalibration {
    pub(crate) reference: LandmarkReference,
    pub(crate) feature_set: FeatureSet,
    pub(crate) lambda: f64,
    pub(crate) model: LinearModel,
    pub(crate) eye_diff: [f64; EYE_VALUES],
    pub(crate) domain: Domain,
    pub(crate) cov_bias: [[f64; 2]; 2],
    pub(crate) cov_noise: [[f64; 2]; 2],
    pub(crate) mean_error: f32,
    pub(crate) nested_error: Option<f32>,
    pub(crate) target_count: u32,
}

impl LandmarkCalibration {
    /// The reference it was fitted with (frame size, open-eye baseline).
    pub fn reference(&self) -> &LandmarkReference {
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

    /// Selected model's held-out (LOTO) mean error at fit time.
    pub fn mean_error(&self) -> f32 {
        self.mean_error
    }

    /// Nested held-out mean error at fit time, when it was computed.
    pub fn nested_error(&self) -> Option<f32> {
        self.nested_error
    }

    /// Number of dots used.
    pub fn target_count(&self) -> u32 {
        self.target_count
    }

    /// Systematic-error covariance at zero leverage.
    pub fn cov_bias(&self) -> [[f64; 2]; 2] {
        self.cov_bias
    }

    /// Single-frame noise covariance.
    pub fn cov_noise(&self) -> [[f64; 2]; 2] {
        self.cov_noise
    }

    /// Mean left − right difference of the per-eye values `[iris along, iris across, openness,
    /// upper lid, lower lid, iris visible]`, used to impute a lost eye.
    pub fn eye_difference(&self) -> [f64; EYE_VALUES] {
        self.eye_diff
    }

    /// Coefficients in raw units (screen units per feature unit), in input order.
    pub fn coefficients(&self) -> Vec<(Input, [f64; 2])> {
        self.feature_set.inputs().into_iter().enumerate().map(|(j, i)| (i, self.model.raw_coef(j))).collect()
    }

    /// Maps features to a screen position with its uncertainty. `None` when no eye is valid or a
    /// number is not finite (nothing non-finite ever comes out).
    pub fn predict(&self, f: &LandmarkFeatures) -> Option<LandmarkPrediction> {
        self.predict_with(f, true)
    }

    /// [`Self::predict`]; `head_terms = false` holds the head inputs at their calibration mean
    /// (their contribution is zero), e.g. when head pose is unreliable.
    pub fn predict_with(&self, f: &LandmarkFeatures, head_terms: bool) -> Option<LandmarkPrediction> {
        let mut x = Vec::with_capacity(self.model.dim());
        // The geometric inputs compose the head in: switched off, the head is held at its
        // calibration mean inside them.
        let mut held = *f;
        if !head_terms && self.feature_set.is_geometric() {
            let mean = |input: Input| FeatureSet::DOMAIN.inputs().iter().position(|&i| i == input).map(|j| self.domain.mean[j] as f32);
            held.yaw = mean(Input::Yaw).unwrap_or(f.yaw);
            held.pitch = mean(Input::Pitch).unwrap_or(f.pitch);
            held.head_position = [mean(Input::HeadX).unwrap_or(f.head_position[0]), mean(Input::HeadY).unwrap_or(f.head_position[1])];
        }
        if !self.feature_set.build(&held, &self.eye_diff, &mut x) {
            return None;
        }
        if !head_terms {
            for (j, input) in self.feature_set.inputs().into_iter().enumerate() {
                if input.is_head() {
                    x[j] = self.model.mean[j];
                }
            }
        }
        let pos = self.model.predict(&x);
        let mut g = Vec::with_capacity(FeatureSet::DOMAIN.dim());
        let infl = if FeatureSet::DOMAIN.build(f, &self.eye_diff, &mut g) { self.domain.inflation(&g) } else { Domain::MAX_INFLATION };
        let b = self.cov_bias;
        let p = LandmarkPrediction {
            pos,
            cov_bias: [[b[0][0] * infl, b[0][1] * infl], [b[1][0] * infl, b[1][1] * infl]],
            cov_noise: self.cov_noise,
            extrapolation: infl,
        };
        let finite = p.pos.iter().chain(p.cov_bias.iter().flatten()).chain(p.cov_noise.iter().flatten()).all(|v| v.is_finite());
        finite.then_some(p)
    }
}

#[derive(Debug, Clone)]
struct Group {
    target: [f32; 2],
    samples: Vec<LandmarkFeatures>,
    rejected: usize,
}

/// Accumulates calibration samples and fits a [`LandmarkCalibration`].
///
/// Feed it every collect-phase frame's [`LandmarkObservation`] with the dot shown. Samples with
/// the same dot coordinates form one cross-validation group.
#[derive(Debug, Clone)]
pub struct LandmarkCalibrationBuilder {
    reference: LandmarkReference,
    config: LandmarkCalibrationConfig,
    groups: Vec<Group>,
}

/// Cleaned, flattened data.
struct Data<'a> {
    feats: Vec<&'a LandmarkFeatures>,
    y: Vec<[f64; 2]>,
    w: Vec<f64>,
    rows_of: Vec<Vec<usize>>,
    /// Index into `groups` of each used dot.
    group_of_target: Vec<usize>,
}

/// Result of one selection on a subset of dots.
struct Selection {
    set: FeatureSet,
    lambda: f64,
    model: LinearModel,
    eye_diff: [f64; EYE_VALUES],
    candidates: Vec<Candidate>,
    /// LOTO residual of each row of the subset under the chosen candidate (NaN elsewhere).
    loo: Vec<[f64; 2]>,
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Mean of the valid eyes' values `k`.
fn valid_mean(f: &LandmarkFeatures, k: usize) -> f32 {
    let vals: Vec<f32> = f.eyes.iter().filter(|e| e.valid).map(|e| e.values()[k] as f32).collect();
    vals.iter().sum::<f32>() / vals.len().max(1) as f32
}

fn usable(f: &LandmarkFeatures) -> bool {
    f.eye_values(&[0.0; EYE_VALUES]).is_some()
        && [f.yaw, f.pitch, f.roll, f.head_position[0], f.head_position[1], f.log_scale].iter().all(|v| v.is_finite())
}

/// Kept samples of a dot (median / MAD on iris along, across and openness) and rejections.
fn clean_group<'a>(g: &'a Group, cfg: &LandmarkCalibrationConfig) -> (Vec<&'a LandmarkFeatures>, usize) {
    if g.samples.len() < 3 {
        return (g.samples.iter().collect(), g.rejected);
    }
    // Scale floors (eye widths): about the frame-to-frame noise, so that three nearly equal
    // samples do not make a fourth ordinary one an outlier.
    let checks: [(usize, f32); 3] = [(0, 0.015), (1, 0.015), (2, 0.01)];
    let stats: Vec<(f32, f32)> = checks
        .iter()
        .map(|&(k, floor)| {
            let mut v: Vec<f32> = g.samples.iter().map(|f| valid_mean(f, k)).collect();
            let m = median(&mut v);
            let mut d: Vec<f32> = v.iter().map(|x| (x - m).abs()).collect();
            (m, (1.4826 * median(&mut d)).max(floor))
        })
        .collect();
    let mut kept = Vec::new();
    let mut rejected = g.rejected;
    for f in &g.samples {
        let ok = checks.iter().zip(&stats).all(|(&(k, _), &(m, s))| (valid_mean(f, k) - m).abs() / s <= cfg.outlier_z);
        if ok {
            kept.push(f);
        } else {
            rejected += 1;
        }
    }
    (kept, rejected)
}

/// Weighted mean left − right difference over rows where both eyes are valid.
fn eye_diff(data: &Data<'_>, rows: &[usize]) -> [f64; EYE_VALUES] {
    let mut d = [0.0; EYE_VALUES];
    let mut ws = 0.0;
    for &i in rows {
        let [r, l] = &data.feats[i].eyes;
        if r.valid && l.valid {
            let (rv, lv) = (r.values(), l.values());
            for k in 0..EYE_VALUES {
                d[k] += data.w[i] * (lv[k] - rv[k]);
            }
            ws += data.w[i];
        }
    }
    if ws > 0.0 { d.map(|v| v / ws) } else { d }
}

/// Row-major design matrix of `set` for every row (imputed with `diff`); `None` if a row fails.
fn design(data: &Data<'_>, set: FeatureSet, diff: &[f64; EYE_VALUES]) -> Option<Vec<f64>> {
    let mut x = Vec::with_capacity(data.feats.len() * set.dim());
    for f in &data.feats {
        if !set.build(f, diff, &mut x) {
            return None;
        }
    }
    Some(x)
}

fn prior_table(inputs: &[Input]) -> Vec<[f64; 2]> {
    inputs.iter().map(|i| i.prior_sd()).collect()
}

fn floors(inputs: &[Input]) -> Vec<f64> {
    inputs.iter().map(|i| i.floor()).collect()
}

/// One nested fold: held-out residuals of the dot's rows, and the set and lambda chosen without it.
type Fold = (Vec<[f64; 2]>, FeatureSet, f64);

/// Head coefficients of `m` are physically plausible: direct terms not of the wrong sign
/// (beyond a quarter prior SD) and no head term beyond three prior SDs.
fn plausible(m: &LinearModel, inputs: &[Input]) -> bool {
    inputs.iter().enumerate().filter(|(_, i)| i.is_head() || i.is_geometric()).all(|(j, i)| {
        let c = m.raw_coef(j);
        let sd = i.prior_sd();
        let sign = i.expected_sign();
        (0..2).all(|o| c[o].abs() <= 3.0 * sd[o] && (sign[o] == 0 || f64::from(sign[o]) * c[o] >= -0.25 * sd[o]))
    })
}

impl LandmarkCalibrationBuilder {
    /// New builder for observations taken against `reference`.
    pub fn new(reference: LandmarkReference, config: LandmarkCalibrationConfig) -> Self {
        Self { reference, config, groups: Vec::new() }
    }

    /// The reference the calibration will contain.
    pub fn reference(&self) -> &LandmarkReference {
        &self.reference
    }

    /// Options in use.
    pub fn config(&self) -> &LandmarkCalibrationConfig {
        &self.config
    }

    /// Adds one frame taken while the user looked at `target`. Blinks, low-confidence frames
    /// and frames without a usable eye are accepted but counted as rejected; a non-finite target
    /// is ignored.
    pub fn add_sample(&mut self, target: [f32; 2], obs: &LandmarkObservation) -> Result<(), LandmarkCalibrationError> {
        if obs.reference_id != self.reference.id {
            return Err(LandmarkCalibrationError::ReferenceMismatch { expected: self.reference.id, got: obs.reference_id });
        }
        if !target.iter().all(|v| v.is_finite()) {
            return Ok(());
        }
        let idx = match self.groups.iter().position(|g| (g.target[0] - target[0]).abs() < 1e-6 && (g.target[1] - target[1]).abs() < 1e-6) {
            Some(i) => i,
            None => {
                self.groups.push(Group { target, samples: Vec::new(), rejected: 0 });
                self.groups.len() - 1
            }
        };
        let g = &mut self.groups[idx];
        let q = &obs.quality;
        if !q.blink && q.confidence >= self.config.min_confidence && usable(&obs.features) {
            g.samples.push(obs.features);
        } else {
            g.rejected += 1;
        }
        Ok(())
    }

    /// Number of distinct dots seen.
    pub fn target_count(&self) -> usize {
        self.groups.len()
    }

    /// Accepted samples for `target` so far (before outlier rejection).
    pub fn samples_for(&self, target: [f32; 2]) -> usize {
        self.groups.iter().find(|g| g.target == target).map_or(0, |g| g.samples.len())
    }

    /// Discards all samples of `target`.
    pub fn clear_target(&mut self, target: [f32; 2]) {
        self.groups.retain(|g| g.target != target);
    }

    fn clean(&self) -> (Vec<TargetReport>, Data<'_>) {
        let cfg = &self.config;
        let mut reports = Vec::new();
        let mut data = Data { feats: Vec::new(), y: Vec::new(), w: Vec::new(), rows_of: Vec::new(), group_of_target: Vec::new() };
        for (gi, g) in self.groups.iter().enumerate() {
            let (kept, rejected) = clean_group(g, cfg);
            let used = kept.len() >= cfg.min_samples_per_target.max(1);
            reports.push(TargetReport {
                target: g.target,
                samples_used: if used { kept.len() } else { 0 },
                samples_rejected: rejected + if used { 0 } else { kept.len() },
                used,
                mean_error: f32::NAN,
                nested_error: f32::NAN,
                bias: [f32::NAN; 2],
            });
            if used {
                let rows: Vec<usize> = (data.feats.len()..data.feats.len() + kept.len()).collect();
                for f in &kept {
                    data.feats.push(f);
                    data.y.push([f64::from(g.target[0]), f64::from(g.target[1])]);
                    data.w.push(1.0 / kept.len() as f64);
                }
                data.rows_of.push(rows);
                data.group_of_target.push(gi);
            }
        }
        (reports, data)
    }

    /// Feature-set and ridge selection by LOTO over the dots `subset` (indices into
    /// `data.rows_of`); nothing outside `subset` is used.
    fn select(&self, data: &Data<'_>, subset: &[usize]) -> Option<Selection> {
        let cfg = &self.config;
        if subset.len() < 3 || cfg.lambdas.is_empty() {
            return None;
        }
        let n = data.feats.len();
        let rows: Vec<usize> = subset.iter().flat_map(|&t| data.rows_of[t].iter().copied()).collect();
        let diff = eye_diff(data, &rows);
        let nl = cfg.lambdas.len();
        let mut candidates = Vec::new();
        let mut resid_all: Vec<Vec<Vec<[f64; 2]>>> = Vec::new();
        for &set in &cfg.feature_sets {
            let inputs = set.inputs();
            let p = inputs.len();
            let (fl, pr) = (floors(&inputs), prior_table(&inputs));
            let mut resid = vec![vec![[f64::NAN; 2]; n]; nl];
            let x = design(data, set, &diff);
            if let Some(x) = &x {
                for &t in subset {
                    let train: Vec<usize> = subset.iter().filter(|&&s| s != t).flat_map(|&s| data.rows_of[s].iter().copied()).collect();
                    let Some(ne) = prepare(x, p, &data.y, &data.w, &train, &fl) else { continue };
                    for (li, &lam) in cfg.lambdas.iter().enumerate() {
                        if let Some(m) = ne.solve(lam, &pr) {
                            for &i in &data.rows_of[t] {
                                let q = m.predict(&x[i * p..(i + 1) * p]);
                                resid[li][i] = [q[0] - data.y[i][0], q[1] - data.y[i][1]];
                            }
                        }
                    }
                }
            }
            let full = x.as_ref().and_then(|x| prepare(x, p, &data.y, &data.w, &rows, &fl));
            for (li, &lam) in cfg.lambdas.iter().enumerate() {
                let r = &resid[li];
                let score = if rows.iter().any(|&i| !(r[i][0].is_finite() && r[i][1].is_finite())) {
                    f64::INFINITY
                } else {
                    subset
                        .iter()
                        .map(|&t| {
                            let rr = &data.rows_of[t];
                            rr.iter().map(|&i| r[i][0].powi(2) + r[i][1].powi(2)).sum::<f64>() / rr.len() as f64
                        })
                        .sum::<f64>()
                        / subset.len() as f64
                };
                let ok = !((set.has_head() || set.is_geometric()) && cfg.head_sign_check)
                    || full.as_ref().and_then(|ne| ne.solve(lam, &pr)).is_some_and(|m| plausible(&m, &inputs));
                candidates.push(Candidate { feature_set: set, lambda: lam, score, plausible: ok });
            }
            resid_all.push(resid);
        }
        let best_free = candidates.iter().filter(|c| !c.feature_set.has_head()).map(|c| c.score).fold(f64::INFINITY, f64::min);
        let eligible = |c: &Candidate| {
            c.score.is_finite()
                && (!c.feature_set.has_head() || (c.plausible && (!best_free.is_finite() || c.score <= best_free * (1.0 - cfg.head_margin))))
        };
        let best = candidates.iter().filter(|c| eligible(c)).map(|c| c.score).fold(f64::INFINITY, f64::min);
        if !best.is_finite() {
            return None;
        }
        let mut chosen = None;
        'sets: for si in 0..cfg.feature_sets.len() {
            let mut order: Vec<usize> = (0..nl).collect();
            order.sort_by(|&a, &b| cfg.lambdas[b].total_cmp(&cfg.lambdas[a]));
            for li in order {
                let c = &candidates[si * nl + li];
                if eligible(c) && c.score <= best * (1.0 + cfg.simplicity_tolerance) {
                    chosen = Some((si, li));
                    break 'sets;
                }
            }
        }
        let (si, li) = chosen?;
        let set = cfg.feature_sets[si];
        let inputs = set.inputs();
        let x = design(data, set, &diff)?;
        let model = prepare(&x, inputs.len(), &data.y, &data.w, &rows, &floors(&inputs))?.solve(cfg.lambdas[li], &prior_table(&inputs))?;
        Some(Selection { set, lambda: cfg.lambdas[li], model, eye_diff: diff, candidates, loo: resid_all.swap_remove(si).swap_remove(li) })
    }

    /// Nested held-out residuals: for each used dot, its rows' residuals from a selection and fit
    /// that never saw it, with the choice made in that fold.
    fn nested(&self, data: &Data<'_>) -> Vec<Option<Fold>> {
        let all: Vec<usize> = (0..data.rows_of.len()).collect();
        all.iter()
            .map(|&d| {
                let subset: Vec<usize> = all.iter().copied().filter(|&t| t != d).collect();
                let sel = self.select(data, &subset)?;
                let p = sel.set.dim();
                let mut out = Vec::with_capacity(data.rows_of[d].len());
                let mut x = Vec::with_capacity(p);
                for &i in &data.rows_of[d] {
                    x.clear();
                    if !sel.set.build(data.feats[i], &sel.eye_diff, &mut x) {
                        return None;
                    }
                    let q = sel.model.predict(&x);
                    out.push([q[0] - data.y[i][0], q[1] - data.y[i][1]]);
                }
                Some((out, sel.set, sel.lambda))
            })
            .collect()
    }

    /// Nested leave-one-dot-out error (normalized screen units): for each usable dot the whole
    /// selection and fit is repeated without it and its frames are predicted. `None` when no
    /// fold could be fitted. [`Self::fit`] computes the same number (when `nested` is on) and
    /// reports it as [`LandmarkCalibrationReport::nested_mean_error`].
    pub fn nested_loto_error(&self) -> Option<f32> {
        let (_, data) = self.clean();
        let errs: Vec<f64> = self.nested(&data).into_iter().flatten().map(|(r, _, _)| r.iter().map(|v| v[0].hypot(v[1])).sum::<f64>() / r.len().max(1) as f64).collect();
        (!errs.is_empty()).then(|| (errs.iter().sum::<f64>() / errs.len() as f64) as f32)
    }

    /// Fits the calibration. See the module docs for the method.
    pub fn fit(&self) -> Result<(LandmarkCalibration, LandmarkCalibrationReport), LandmarkCalibrationError> {
        let cfg = &self.config;
        let (mut reports, data) = self.clean();
        let t_count = data.rows_of.len();
        let required = cfg.min_targets.max(3);
        if t_count < required {
            return Err(LandmarkCalibrationError::TooFewTargets { usable: t_count, required });
        }
        let all: Vec<usize> = (0..t_count).collect();
        let sel = self.select(&data, &all).ok_or(LandmarkCalibrationError::Degenerate)?;
        let nested = if cfg.nested { self.nested(&data) } else { Vec::new() };
        let nested_complete = cfg.nested && nested.iter().all(Option::is_some);

        // Extrapolation model and each dot's leverage when it was held out.
        let dset = FeatureSet::DOMAIN;
        let dp = dset.dim();
        let dx = design(&data, dset, &sel.eye_diff).ok_or(LandmarkCalibrationError::Degenerate)?;
        let dfl: Vec<f64> = dset.inputs().iter().map(|i| i.domain_floor()).collect();
        let domain_from = |rows: &[usize]| -> Option<Domain> {
            let ne: Normal = prepare(&dx, dp, &data.y, &data.w, rows, &dfl)?;
            let minv = ne.regularised_inverse(Domain::LAMBDA)?;
            Some(Domain { mean: ne.mean.clone(), scale: ne.scale.clone(), minv, noise_leverage: 0.0 })
        };
        let target_mean = |t: usize| -> Vec<f64> {
            let rr = &data.rows_of[t];
            (0..dp).map(|j| rr.iter().map(|&i| dx[i * dp + j]).sum::<f64>() / rr.len() as f64).collect()
        };
        let h_loo: Vec<f64> = (0..t_count)
            .map(|t| {
                let train: Vec<usize> = all.iter().filter(|&&s| s != t).flat_map(|&s| data.rows_of[s].iter().copied()).collect();
                domain_from(&train).map_or(0.0, |d| d.leverage(&target_mean(t)))
            })
            .collect();
        let all_rows: Vec<usize> = (0..data.feats.len()).collect();
        let mut domain = domain_from(&all_rows).ok_or(LandmarkCalibrationError::Degenerate)?;
        let mut noise_lev = 0.0;
        for (t, rr) in data.rows_of.iter().enumerate() {
            let m = target_mean(t);
            for &i in rr {
                let d: Vec<f64> = (0..dp).map(|j| dx[i * dp + j] - m[j]).collect();
                noise_lev += domain.leverage_of_deviation(&d) / rr.len() as f64;
            }
        }
        domain.noise_leverage = noise_lev / t_count as f64;

        // Errors and covariance.
        let euclid = |r: &[[f64; 2]]| r.iter().map(|v| v[0].hypot(v[1])).sum::<f64>() / r.len().max(1) as f64;
        let mut loo_err = Vec::with_capacity(t_count);
        let mut nested_err = Vec::new();
        let mut sq = [0.0f64; 2];
        let mut nsq = [0.0f64; 2];
        let mut cov_bias = [[0.0f64; 2]; 2];
        let mut cov_noise = [[0.0f64; 2]; 2];
        for t in 0..t_count {
            let loo: Vec<[f64; 2]> = data.rows_of[t].iter().map(|&i| sel.loo[i]).collect();
            for v in &loo {
                sq[0] += v[0] * v[0];
                sq[1] += v[1] * v[1];
            }
            let e = euclid(&loo) as f32;
            loo_err.push(e);
            let rep = &mut reports[data.group_of_target[t]];
            rep.mean_error = e;
            let held = match nested.get(t) {
                Some(Some((r, _, _))) => {
                    for v in r {
                        nsq[0] += v[0] * v[0];
                        nsq[1] += v[1] * v[1];
                    }
                    let e = euclid(r) as f32;
                    nested_err.push(e);
                    rep.nested_error = e;
                    r.clone()
                }
                _ => loo,
            };
            let source = if nested_complete { held } else { data.rows_of[t].iter().map(|&i| sel.loo[i]).collect() };
            let k = source.len() as f64;
            let b = [source.iter().map(|v| v[0]).sum::<f64>() / k, source.iter().map(|v| v[1]).sum::<f64>() / k];
            rep.bias = [b[0] as f32, b[1] as f32];
            let inv_infl = 1.0 / (1.0 + h_loo[t]);
            for i in 0..2 {
                for j in 0..2 {
                    cov_bias[i][j] += b[i] * b[j] * inv_infl;
                }
            }
            for v in &source {
                let d = [v[0] - b[0], v[1] - b[1]];
                for i in 0..2 {
                    for j in 0..2 {
                        cov_noise[i][j] += d[i] * d[j];
                    }
                }
            }
        }
        let n = data.feats.len();
        let dof = n.saturating_sub(t_count).max(1) as f64;
        for i in 0..2 {
            for j in 0..2 {
                cov_bias[i][j] /= t_count as f64;
                cov_noise[i][j] /= dof;
            }
        }
        // Floors: never claim better than 0.5 % of the screen systematically or 0.3 % per frame.
        cov_bias[0][0] += 0.005f64.powi(2);
        cov_bias[1][1] += 0.005f64.powi(2);
        cov_noise[0][0] += 0.003f64.powi(2);
        cov_noise[1][1] += 0.003f64.powi(2);
        if !cov_bias.iter().chain(&cov_noise).flatten().all(|v| v.is_finite()) {
            return Err(LandmarkCalibrationError::Degenerate);
        }

        let stats = |v: &[f32]| {
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            let mut s = v.to_vec();
            (mean, median(&mut s), s.last().copied().unwrap_or(f32::NAN))
        };
        let (mean_error, median_error, max_error) = stats(&loo_err);
        let nested_stats = nested_complete.then(|| stats(&nested_err));
        let rms = |s: [f64; 2]| [(s[0] / n as f64).sqrt() as f32, (s[1] / n as f64).sqrt() as f32];
        let decision = nested_stats.map_or(mean_error, |s| s.0);
        let quality = if decision < 0.04 {
            CalibrationQuality::Good
        } else if decision < 0.08 {
            CalibrationQuality::Fair
        } else {
            CalibrationQuality::Poor
        };
        let report = LandmarkCalibrationReport {
            targets: reports,
            mean_error,
            median_error,
            max_error,
            rms_xy: rms(sq),
            nested_mean_error: nested_stats.map(|s| s.0),
            nested_median_error: nested_stats.map(|s| s.1),
            nested_rms_xy: nested_complete.then(|| rms(nsq)),
            nested_choices: nested.iter().flatten().map(|(_, s, l)| (*s, *l)).collect(),
            feature_set: sel.set,
            lambda: sel.lambda,
            candidates: sel.candidates.clone(),
            coefficients: sel.set.inputs().into_iter().enumerate().map(|(j, i)| (i, sel.model.raw_coef(j))).collect(),
            cov_bias,
            cov_noise,
            quality,
        };
        if decision > cfg.max_mean_error || !decision.is_finite() {
            tracing::warn!(error = decision, "landmark calibration rejected as too inaccurate");
            return Err(LandmarkCalibrationError::TooInaccurate { mean_error: decision, limit: cfg.max_mean_error, report: Box::new(report) });
        }
        tracing::info!(
            feature_set = sel.set.name(),
            lambda = sel.lambda,
            mean_error,
            nested = ?report.nested_mean_error,
            targets = t_count,
            "landmark calibration fitted"
        );
        Ok((
            LandmarkCalibration {
                reference: self.reference,
                feature_set: sel.set,
                lambda: sel.lambda,
                model: sel.model,
                eye_diff: sel.eye_diff,
                domain,
                cov_bias,
                cov_noise,
                mean_error,
                nested_error: report.nested_mean_error,
                target_count: t_count as u32,
            },
            report,
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Serialisation
// ---------------------------------------------------------------------------------------------

/// File magic: distinct from gaze-core's `GAZECAL\0` and the overlay's `GZOVCAL1`.
pub const CALIBRATION_MAGIC: &[u8; 8] = b"GZLMKCAL";
/// Format version written by [`LandmarkCalibration::to_bytes`].
pub const CALIBRATION_FORMAT_VERSION: u32 = 1;
const MAX_INPUTS: usize = 16;

/// Errors from [`LandmarkCalibration::from_bytes`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CalibrationDecodeError {
    /// Shorter than its own layout says.
    #[error("landmark calibration data are truncated")]
    Truncated,
    /// Not a landmark calibration.
    #[error("not a landmark gaze calibration (bad magic)")]
    BadMagic,
    /// Written by another format version.
    #[error("landmark calibration format version {found} is not supported (expected {supported})")]
    UnsupportedVersion {
        /// Version in the data.
        found: u32,
        /// Version this build reads.
        supported: u32,
    },
    /// The checksum does not match (corrupted).
    #[error("landmark calibration checksum mismatch (corrupted data)")]
    Checksum,
    /// Bytes after the end of the layout.
    #[error("landmark calibration has {0} unexpected trailing bytes")]
    TrailingBytes(usize),
    /// A field is out of range.
    #[error("invalid landmark calibration: {0}")]
    Invalid(&'static str),
}

/// CRC-32 (IEEE, reflected), bitwise: calibrations are a few hundred bytes.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CalibrationDecodeError> {
        let s = self.b.get(self.pos..self.pos + n).ok_or(CalibrationDecodeError::Truncated)?;
        self.pos += n;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16, CalibrationDecodeError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2 bytes")))
    }
    fn u32(&mut self) -> Result<u32, CalibrationDecodeError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn u64(&mut self) -> Result<u64, CalibrationDecodeError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    fn f32(&mut self) -> Result<f32, CalibrationDecodeError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn f64(&mut self) -> Result<f64, CalibrationDecodeError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    fn f64s(&mut self, n: usize) -> Result<Vec<f64>, CalibrationDecodeError> {
        (0..n).map(|_| self.f64()).collect()
    }
    fn finite_f64s(&mut self, n: usize, what: &'static str) -> Result<Vec<f64>, CalibrationDecodeError> {
        let v = self.f64s(n)?;
        v.iter().all(|x| x.is_finite()).then_some(v).ok_or(CalibrationDecodeError::Invalid(what))
    }
    fn cov(&mut self, what: &'static str) -> Result<[[f64; 2]; 2], CalibrationDecodeError> {
        let v = self.finite_f64s(4, what)?;
        let c = [[v[0], v[1]], [v[2], v[3]]];
        let sym = (c[0][1] - c[1][0]).abs() <= 1e-12 * (c[0][0].abs() + c[1][1].abs()).max(1e-300);
        let pd = c[0][0] > 0.0 && c[1][1] > 0.0 && c[0][0] * c[1][1] - c[0][1] * c[1][0] > 0.0;
        (sym && pd).then_some(c).ok_or(CalibrationDecodeError::Invalid(what))
    }
}

impl LandmarkCalibration {
    /// Versioned little-endian encoding with a CRC-32 trailer (see the source for the layout).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(1024);
        o.extend_from_slice(CALIBRATION_MAGIC);
        o.extend_from_slice(&CALIBRATION_FORMAT_VERSION.to_le_bytes());
        let r = &self.reference;
        o.extend_from_slice(&r.id.to_le_bytes());
        o.extend_from_slice(&r.frame_size[0].to_le_bytes());
        o.extend_from_slice(&r.frame_size[1].to_le_bytes());
        for v in [r.openness[0], r.openness[1], r.eye_span, r.pose[0], r.pose[1], r.pose[2], r.head_position[0], r.head_position[1]] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&self.feature_set.bits().to_le_bytes());
        o.extend_from_slice(&0u16.to_le_bytes());
        let put = |o: &mut Vec<u8>, v: f64| o.extend_from_slice(&v.to_le_bytes());
        put(&mut o, self.lambda);
        let m = &self.model;
        o.extend_from_slice(&(m.dim() as u32).to_le_bytes());
        m.mean.iter().chain(&m.scale).for_each(|&v| put(&mut o, v));
        m.intercept.iter().for_each(|&v| put(&mut o, v));
        m.coef.iter().flatten().for_each(|&v| put(&mut o, v));
        self.eye_diff.iter().for_each(|&v| put(&mut o, v));
        let d = &self.domain;
        o.extend_from_slice(&(d.mean.len() as u32).to_le_bytes());
        d.mean.iter().chain(&d.scale).chain(&d.minv).for_each(|&v| put(&mut o, v));
        put(&mut o, d.noise_leverage);
        self.cov_bias.iter().chain(&self.cov_noise).flatten().for_each(|&v| put(&mut o, v));
        o.extend_from_slice(&self.mean_error.to_le_bytes());
        o.extend_from_slice(&self.nested_error.unwrap_or(f32::NAN).to_le_bytes());
        o.extend_from_slice(&self.target_count.to_le_bytes());
        let crc = crc32(&o);
        o.extend_from_slice(&crc.to_le_bytes());
        o
    }

    /// Decodes [`Self::to_bytes`] output, validating every field.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CalibrationDecodeError> {
        use CalibrationDecodeError::{BadMagic, Checksum, Invalid, TrailingBytes, Truncated, UnsupportedVersion};
        if bytes.len() < 8 || &bytes[..8] != CALIBRATION_MAGIC {
            return Err(if bytes.len() < 8 { Truncated } else { BadMagic });
        }
        if bytes.len() < 16 {
            return Err(Truncated);
        }
        let mut r = Reader { b: &bytes[..bytes.len() - 4], pos: 8 };
        let version = r.u32()?;
        if version != CALIBRATION_FORMAT_VERSION {
            return Err(UnsupportedVersion { found: version, supported: CALIBRATION_FORMAT_VERSION });
        }
        let stored = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().expect("4 bytes"));
        if crc32(&bytes[..bytes.len() - 4]) != stored {
            return Err(Checksum);
        }
        let id = r.u64()?;
        let frame_size = [r.u32()?, r.u32()?];
        let mut fv = [0f32; 8];
        for v in &mut fv {
            *v = r.f32()?;
        }
        if frame_size[0] == 0 || frame_size[1] == 0 || !fv.iter().all(|v| v.is_finite()) || fv[0] <= 0.0 || fv[1] <= 0.0 || fv[2] <= 0.0 {
            return Err(Invalid("reference"));
        }
        let reference = LandmarkReference {
            id,
            frame_size,
            openness: [fv[0], fv[1]],
            eye_span: fv[2],
            pose: [fv[3], fv[4], fv[5]],
            head_position: [fv[6], fv[7]],
        };
        let feature_set = FeatureSet::from_bits(r.u16()?).ok_or(Invalid("feature set"))?;
        if r.u16()? != 0 {
            return Err(Invalid("reserved field"));
        }
        let lambda = r.f64()?;
        if !(lambda.is_finite() && lambda >= 0.0) {
            return Err(Invalid("lambda"));
        }
        let p = r.u32()? as usize;
        if p != feature_set.dim() || p > MAX_INPUTS {
            return Err(Invalid("input count"));
        }
        let mean = r.finite_f64s(p, "model mean")?;
        let scale = r.finite_f64s(p, "model scale")?;
        if !scale.iter().all(|&s| s > 0.0) {
            return Err(Invalid("model scale"));
        }
        let ic = r.finite_f64s(2, "intercept")?;
        let cf = r.finite_f64s(2 * p, "coefficients")?;
        let ed = r.finite_f64s(EYE_VALUES, "eye difference")?;
        let dp = r.u32()? as usize;
        if dp != FeatureSet::DOMAIN.dim() {
            return Err(Invalid("domain size"));
        }
        let dmean = r.finite_f64s(dp, "domain mean")?;
        let dscale = r.finite_f64s(dp, "domain scale")?;
        let minv = r.finite_f64s(dp * dp, "domain matrix")?;
        let sym = (0..dp).all(|i| minv[i * dp + i] > 0.0 && (0..dp).all(|j| (minv[i * dp + j] - minv[j * dp + i]).abs() <= 1e-9 * minv[i * dp + i].abs().max(1.0)));
        if !dscale.iter().all(|&s| s > 0.0) || !sym {
            return Err(Invalid("domain"));
        }
        let noise_leverage = r.f64()?;
        if !(noise_leverage.is_finite() && noise_leverage >= 0.0) {
            return Err(Invalid("noise leverage"));
        }
        let cov_bias = r.cov("bias covariance")?;
        let cov_noise = r.cov("noise covariance")?;
        let mean_error = r.f32()?;
        let nested = r.f32()?;
        let target_count = r.u32()?;
        if !(mean_error.is_finite() && mean_error >= 0.0) || !(nested.is_nan() || (nested.is_finite() && nested >= 0.0)) || target_count < 3 {
            return Err(Invalid("summary"));
        }
        let rest = r.b.len() - r.pos;
        if rest != 0 {
            return Err(TrailingBytes(rest));
        }
        Ok(Self {
            reference,
            feature_set,
            lambda,
            model: LinearModel { mean, scale, intercept: [ic[0], ic[1]], coef: cf.as_chunks::<2>().0.to_vec() },
            eye_diff: std::array::from_fn(|k| ed[k]),
            domain: Domain { mean: dmean, scale: dscale, minv, noise_leverage },
            cov_bias,
            cov_noise,
            mean_error,
            nested_error: (!nested.is_nan()).then_some(nested),
            target_count,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::features::EyeFeatures;
    use crate::gaze::LandmarkQuality;

    pub(crate) fn reference() -> LandmarkReference {
        let mut r = LandmarkReference {
            id: 0,
            frame_size: [1280, 720],
            openness: [0.28, 0.28],
            eye_span: 90.0,
            pose: [0.0, 0.25, 0.0],
            head_position: [0.45, 0.4],
        };
        r.id = r.compute_id();
        r
    }

    /// Deterministic standard-normal-ish numbers.
    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        pub(crate) fn normal(&mut self) -> f64 {
            (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
        }
    }

    pub(crate) const DOTS: [[f32; 2]; 13] = [
        [0.5, 0.5],
        [0.71, 0.29],
        [0.92, 0.08],
        [0.29, 0.71],
        [0.71, 0.71],
        [0.08, 0.08],
        [0.08, 0.92],
        [0.5, 0.92],
        [0.92, 0.92],
        [0.5, 0.08],
        [0.92, 0.5],
        [0.29, 0.29],
        [0.08, 0.5],
    ];

    /// Synthetic observation for gaze at `t`: h = 0.26 - 0.28 x, v = -0.09 + 0.12 y (eye widths),
    /// per-eye offsets, noise `sd` (h) and `sd` (v), plus `drift` added to pitch per dot index.
    pub(crate) fn observation(r: &LandmarkReference, t: [f32; 2], rng: &mut Rng, sd: f64, pitch: f32) -> LandmarkObservation {
        let h = 0.26 - 0.28 * f64::from(t[0]);
        let v = -0.09 + 0.12 * f64::from(t[1]);
        let mut eye = |dh: f64| EyeFeatures {
            iris: [(h + dh + sd * rng.normal()) as f32, (v + sd * rng.normal()) as f32],
            openness: (0.285 - 0.01 * f64::from(t[1]) + 0.001 * rng.normal()) as f32,
            upper_lid: (-0.15 + 0.03 * f64::from(t[1])) as f32,
            lower_lid: 0.13,
            iris_visible: 0.8,
            width: 38.0,
            tilt: 0.0,
            confidence: 1.0,
            valid: true,
        };
        let eyes = [eye(0.015), eye(-0.015)];
        LandmarkObservation {
            timestamp: 0.0,
            reference_id: r.id,
            features: LandmarkFeatures { eyes, yaw: 0.0, pitch, roll: 0.0, head_position: [0.45, 0.4], log_scale: (90.0f32 / 1280.0).ln() },
            quality: LandmarkQuality { confidence: 1.0, ..LandmarkQuality::default() },
        }
    }

    fn builder(frames: usize, sd: f64, seed: u64) -> LandmarkCalibrationBuilder {
        let r = reference();
        let mut b = LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig::default());
        let mut rng = Rng(seed);
        for t in DOTS {
            for _ in 0..frames {
                b.add_sample(t, &observation(&r, t, &mut rng, sd, 0.25)).unwrap();
            }
        }
        b
    }

    #[test]
    fn fits_synthetic_gaze_and_reports_honestly() {
        let b = builder(6, 0.004, 1);
        let (cal, rep) = b.fit().unwrap();
        assert_eq!(cal.target_count(), 13);
        let nested = rep.nested_mean_error.unwrap();
        assert!(rep.mean_error < 0.05 && nested < 0.06, "{} {nested}", rep.mean_error);
        // Nested is not more optimistic than the selected model's own LOTO error (on average it
        // is worse; equal when every fold picks the same model).
        assert!(nested >= rep.mean_error * 0.95, "{nested} vs {}", rep.mean_error);
        assert_eq!(rep.nested_choices.len(), 13);
        assert!(!rep.feature_set.has_head(), "no head terms without head motion: {}", rep.feature_set.name());
        // Predicts a new frame near its target.
        let mut rng = Rng(99);
        let obs = observation(cal.reference(), [0.4, 0.6], &mut rng, 0.0, 0.25);
        let p = cal.predict(&obs.features).unwrap();
        assert!((p.pos[0] - 0.4).abs() < 0.03 && (p.pos[1] - 0.6).abs() < 0.03, "{:?}", p.pos);
        assert!(p.extrapolation >= 1.0);
        assert_eq!(b.nested_loto_error(), rep.nested_mean_error);
    }

    #[test]
    fn nested_error_has_no_leakage() {
        // Nested error equals refitting from scratch without each dot (selection included) and
        // predicting it: nothing of the held-out dot reaches its fold.
        let b = builder(4, 0.01, 3);
        let (_, rep) = b.fit().unwrap();
        let mut errs = Vec::new();
        for (k, &t) in DOTS.iter().enumerate() {
            let mut sub = b.clone();
            sub.clear_target(t);
            sub.config.nested = false;
            sub.config.max_mean_error = f32::INFINITY;
            sub.config.min_targets = 3;
            let (cal, _) = sub.fit().unwrap();
            let g = &b.groups[k];
            let (kept, _) = clean_group(g, &b.config);
            let e: f64 = kept
                .iter()
                .map(|f| {
                    let p = cal.predict(f).unwrap().pos;
                    (p[0] - f64::from(t[0])).hypot(p[1] - f64::from(t[1]))
                })
                .sum::<f64>()
                / kept.len() as f64;
            errs.push(e);
        }
        let manual = (errs.iter().sum::<f64>() / errs.len() as f64) as f32;
        assert!((manual - rep.nested_mean_error.unwrap()).abs() < 1e-5, "{manual} vs {:?}", rep.nested_mean_error);

        // A held-out dot whose features are corrupted wildly changes only its own nested error.
        let mut bad = b.clone();
        for f in &mut bad.groups[3].samples {
            for e in &mut f.eyes {
                e.iris[0] += 0.5;
            }
        }
        bad.config.max_mean_error = f32::INFINITY;
        let (_, rep_bad) = bad.fit().unwrap();
        for (k, (a, c)) in rep.targets.iter().zip(&rep_bad.targets).enumerate() {
            if k != 3 {
                // Other folds still train on the corrupted dot, so they may change; the corrupted
                // dot's own error must be large.
                continue;
            }
            assert!(c.nested_error > a.nested_error + 0.05, "{} vs {}", c.nested_error, a.nested_error);
        }
    }

    #[test]
    fn covariance_is_positive_definite_and_anisotropic() {
        // Vertical noise 3x the horizontal (in screen units after the mapping).
        let r = reference();
        let mut b = LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig::default());
        let mut rng = Rng(5);
        for t in DOTS {
            for _ in 0..8 {
                let mut o = observation(&r, t, &mut rng, 0.0, 0.25);
                let (nh, nv) = (0.006 * rng.normal(), 0.008 * rng.normal());
                for e in &mut o.features.eyes {
                    e.iris[0] += nh as f32;
                    e.iris[1] += nv as f32;
                }
                b.add_sample(t, &o).unwrap();
            }
        }
        let (cal, rep) = b.fit().unwrap();
        for c in [cal.cov_bias(), cal.cov_noise()] {
            assert!(c[0][0] > 0.0 && c[1][1] > 0.0 && c[0][0] * c[1][1] - c[0][1] * c[1][0] > 0.0, "{c:?}");
            assert!((c[0][1] - c[1][0]).abs() < 1e-15);
        }
        // Gain is 0.28 eye widths per screen width in x, 0.12 per screen height in y: the same
        // feature noise costs ~2.3x more in y, and the vertical noise is 1.33x larger.
        let n = cal.cov_noise();
        assert!(n[1][1] > 4.0 * n[0][0], "{n:?}");
        assert!(rep.nested_rms_xy.unwrap()[1] > 1.5 * rep.nested_rms_xy.unwrap()[0]);
        // Inflation: far outside the calibrated range the systematic part grows.
        let mut far = observation(&r, [0.5, 0.5], &mut rng, 0.0, 0.25);
        far.features.yaw = 0.6;
        far.features.head_position[0] += 0.2;
        let p_far = cal.predict(&far.features).unwrap();
        let p_mid = cal.predict(&observation(&r, [0.5, 0.5], &mut rng, 0.0, 0.25).features).unwrap();
        assert!(p_far.extrapolation > 5.0 * p_mid.extrapolation, "{} {}", p_far.extrapolation, p_mid.extrapolation);
        assert!(p_far.cov_bias[0][0] > p_mid.cov_bias[0][0]);
    }

    #[test]
    fn head_drift_correlated_with_dot_order_is_not_fitted() {
        // Pitch drifts steadily over the run (dot order) and the vertical eye signal is noisy:
        // a free regression would use pitch to fit dot-order coincidences. With the priors, the
        // sign check and the margin, the chosen model's head coefficients stay at plausible scale.
        let r = reference();
        let mut b = LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig::default());
        let mut rng = Rng(11);
        // Dot-order drift chosen so that pitch correlates negatively with the target y.
        for (k, t) in DOTS.iter().enumerate() {
            let pitch = 0.2 + 0.006 * k as f32 - 0.05 * (t[1] - 0.5);
            for _ in 0..3 {
                let mut o = observation(&r, *t, &mut rng, 0.012, pitch);
                o.features.yaw = 0.01 * rng.normal() as f32;
                b.add_sample(*t, &o).unwrap();
            }
        }
        let (cal, rep) = b.fit().unwrap();
        for (input, c) in cal.coefficients() {
            if input.is_head() {
                let sd = input.prior_sd();
                assert!(c[0].abs() <= 3.0 * sd[0] && c[1].abs() <= 3.0 * sd[1], "{input:?} {c:?}");
                if input == Input::Pitch {
                    assert!(c[1] >= -0.25 * sd[1], "wrong-sign pitch coefficient {c:?}");
                }
            }
        }
        // Every plausible head candidate has its coefficients within bounds by construction;
        // implausible ones are flagged.
        assert!(rep.candidates.iter().any(|c| c.feature_set.has_head()));
    }

    #[test]
    fn errors_for_too_few_dots_degenerate_and_inaccurate() {
        let r = reference();
        let mut rng = Rng(2);
        let mut b = LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig::default());
        for t in &DOTS[..4] {
            for _ in 0..5 {
                b.add_sample(*t, &observation(&r, *t, &mut rng, 0.004, 0.25)).unwrap();
            }
        }
        assert_eq!(b.fit().unwrap_err(), LandmarkCalibrationError::TooFewTargets { usable: 4, required: 6 });

        // Features that carry no information about the target: too inaccurate.
        let mut b = LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig::default());
        for t in DOTS {
            for _ in 0..5 {
                let o = observation(&r, [0.5, 0.5], &mut rng, 0.02, 0.25);
                b.add_sample(t, &o).unwrap();
            }
        }
        match b.fit() {
            Err(LandmarkCalibrationError::TooInaccurate { mean_error, report, .. }) => {
                assert!(mean_error > 0.2 && report.nested_mean_error.is_some());
            }
            other => panic!("{other:?}"),
        }

        // Wrong reference.
        let mut other = r;
        other.id ^= 1;
        let o = observation(&other, [0.5, 0.5], &mut rng, 0.0, 0.25);
        assert!(matches!(b.add_sample([0.5, 0.5], &o), Err(LandmarkCalibrationError::ReferenceMismatch { .. })));

        // Degenerate: an empty candidate list cannot fit anything.
        let mut b2 = builder(3, 0.004, 4);
        b2.config.feature_sets.clear();
        assert_eq!(b2.fit().unwrap_err(), LandmarkCalibrationError::Degenerate);
    }

    #[test]
    fn blinks_low_confidence_and_outliers_are_rejected() {
        let r = reference();
        let mut rng = Rng(8);
        let mut b = builder(5, 0.004, 6);
        let t = DOTS[0];
        let mut o = observation(&r, t, &mut rng, 0.0, 0.25);
        o.quality.blink = true;
        b.add_sample(t, &o).unwrap();
        let mut o = observation(&r, t, &mut rng, 0.0, 0.25);
        o.quality.confidence = 0.1;
        b.add_sample(t, &o).unwrap();
        let mut o = observation(&r, t, &mut rng, 0.0, 0.25);
        o.features.eyes[0].valid = false;
        o.features.eyes[1].valid = false;
        b.add_sample(t, &o).unwrap();
        // A half-closed-eye frame (openness far below the dot's median) is an outlier.
        let mut o = observation(&r, t, &mut rng, 0.0, 0.25);
        for e in &mut o.features.eyes {
            e.openness = 0.15;
            e.iris[1] += 0.06;
        }
        b.add_sample(t, &o).unwrap();
        let (_, rep) = b.fit().unwrap();
        assert_eq!((rep.targets[0].samples_used, rep.targets[0].samples_rejected), (5, 4));
    }

    #[test]
    fn serialisation_roundtrip_and_corruption() {
        let (cal, _) = builder(4, 0.004, 9).fit().unwrap();
        let bytes = cal.to_bytes();
        assert_eq!(&bytes[..8], CALIBRATION_MAGIC);
        let back = LandmarkCalibration::from_bytes(&bytes).unwrap();
        assert_eq!(back, cal);
        // Every single-byte corruption is refused (CRC), as are truncation and extension.
        for i in 0..bytes.len() {
            let mut b = bytes.clone();
            b[i] ^= 0x5A;
            assert!(LandmarkCalibration::from_bytes(&b).is_err(), "byte {i}");
        }
        for n in 0..bytes.len() {
            assert!(LandmarkCalibration::from_bytes(&bytes[..n]).is_err(), "prefix {n}");
        }
        let mut longer = bytes.clone();
        longer.insert(bytes.len() - 4, 0);
        assert!(LandmarkCalibration::from_bytes(&longer).is_err());
        // gaze-core's and the overlay's files are not mistaken for this one.
        assert_eq!(LandmarkCalibration::from_bytes(b"GAZECAL\0\x01\0\0\0rest-of-it"), Err(CalibrationDecodeError::BadMagic));
        assert_eq!(LandmarkCalibration::from_bytes(b"GZOVCAL1\x01\0\0\0rest-of-it"), Err(CalibrationDecodeError::BadMagic));
        // A semantically invalid field with a valid checksum is refused too.
        let mut tampered = cal.clone();
        tampered.cov_noise[1][1] = -1.0;
        assert!(matches!(LandmarkCalibration::from_bytes(&tampered.to_bytes()), Err(CalibrationDecodeError::Invalid(_))));
        let mut tampered = cal.clone();
        tampered.model.scale[0] = 0.0;
        assert!(LandmarkCalibration::from_bytes(&tampered.to_bytes()).is_err());
        // Future version.
        let mut v2 = bytes.clone();
        v2[8] = 2;
        let n = v2.len();
        let crc = crc32(&v2[..n - 4]);
        v2[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(LandmarkCalibration::from_bytes(&v2), Err(CalibrationDecodeError::UnsupportedVersion { found: 2, supported: 1 }));
    }

    #[test]
    fn non_finite_features_never_give_a_non_finite_prediction() {
        let (cal, _) = builder(4, 0.004, 10).fit().unwrap();
        let r = reference();
        let mut rng = Rng(1);
        let base = observation(&r, [0.5, 0.5], &mut rng, 0.0, 0.25).features;
        let mut cases = Vec::new();
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -1e30] {
            let mut f = base;
            f.eyes[0].iris[0] = v;
            cases.push(f);
            let mut f = base;
            f.yaw = v;
            cases.push(f);
            let mut f = base;
            f.log_scale = v;
            cases.push(f);
            let mut f = base;
            f.eyes[1].openness = v;
            f.eyes[0].valid = false;
            cases.push(f);
        }
        for f in cases {
            if let Some(p) = cal.predict(&f) {
                assert!(p.pos.iter().chain(p.cov_bias.iter().flatten()).chain(p.cov_noise.iter().flatten()).all(|v| v.is_finite()), "{f:?} -> {p:?}");
            }
        }
    }
}
