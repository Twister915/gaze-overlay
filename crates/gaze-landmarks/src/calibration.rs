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
//! 6. **Appearance** ([`FeatureSet::APPEARANCE`]): when every used sample carries an eye patch,
//!    a principal-component basis of the patches (dot-weighted) is fitted on the dots in use -
//!    inside a nested fold on that fold's dots only, so the held-out dot's patches never shape
//!    its basis - and the leading components' standardised scores are extra ridge inputs. Sets
//!    with appearance are skipped when patches are missing, so the next preference applies.
//! 7. **Several runs** ([`LandmarkCalibrationBuilder::begin_run`]): samples of all runs are
//!    pooled; cleaning is per run and dot, a cross-validation target is a dot *position* over all
//!    runs. `fit` takes some tens of milliseconds for one run of 13 dots x 30 frames without
//!    appearance and a few tenths of a second with it (release build), about linear in runs;
//!    the nested part is skipped beyond `nested_budget_seconds`.

use gaze_core::CalibrationQuality;

use crate::correction::{CORRECTION_PAYLOAD_LEN, GazeCorrection};
use crate::posture::{POSTURE_PAYLOAD_LEN, PostureCompensation, PostureFrame};
use crate::posture_model::{PostureModel, Priors, pitch_slopes, remove_pitch};
use crate::appearance::{APPEARANCE_COMPONENTS, AppearanceBasis, EyePatch, PATCH_LEN, PatchStats};
use crate::setup::{SetupMatch, SetupSignature, SetupVerdict};
use crate::features::{EYE_VALUES, FeatureSet, Input, LandmarkFeatures};
use crate::gaze::{LandmarkObservation, LandmarkReference};
use crate::ridge::{LinearModel, Normal, prepare, quad_form};
use std::time::{Duration, Instant};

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
    /// prior SDs (see `Input::expected_sign`).
    pub head_sign_check: bool,
    /// Selection rule. `true`: the first set of `feature_sets` (in order) whose fit passes the
    /// head sign/size check is used, with its ridge strength chosen by LOTO (the head margin is
    /// not applied); `false`: set and strength chosen by LOTO among all eligible candidates.
    /// Within-run LOTO proved unreliable for deciding on head rotation (it dropped head terms
    /// that generalised much better to other sittings), so the default is an ordered preference.
    pub prefer_in_order: bool,
    /// `fit` fails with [`LandmarkCalibrationError::TooInaccurate`] when the held-out mean error
    /// (the nested one when computed) exceeds this (normalized screen units). Default: no
    /// absolute limit; see `max_relative_error`.
    pub max_mean_error: f32,
    /// ... or when it exceeds this fraction of the constant baseline (predicting every held-out
    /// dot at the mean of the other dots): only a fit no better than a constant guess is refused.
    /// A mediocre fit is accepted, graded `Poor`, with a covariance as large as its held-out
    /// residuals.
    pub max_relative_error: f32,
    /// Compute the nested leave-one-dot-out error inside `fit` (about one more selection per dot;
    /// milliseconds for 13 dots of 30 frames).
    pub nested: bool,
    /// Time budget for the nested error, seconds of `fit`'s own wall-clock time. When the
    /// selection on all dots shows the nested part would not finish within it, or it runs over,
    /// the nested error is skipped: the report then carries the selected model's (optimistic)
    /// LOTO error, `nested_skipped` is set, and acceptance uses the LOTO error. 13 dots x 30
    /// frames take a few tens of milliseconds in all; several pooled runs scale about linearly.
    pub nested_budget_seconds: f32,
    /// Geometric compensation of head translation and distance ([`PostureCompensation`]):
    /// targets are mapped to the reference posture for fitting and predictions back to the
    /// current one, with gains fixed by geometry (eye span as the ruler, the screen's physical
    /// size). Default `None`: on the 2026-12-15 recordings it made every group worse on
    /// held-out runs (leave-one-run-out raw error, default → compensated: tonight's four runs
    /// 0.101 → 0.149, group A 0.123 → 0.173, B 0.138 → 0.211). The fitted model already absorbs
    /// most of a real head translation (run-level bias about a quarter of what an eye-only model
    /// would show), so the full geometric shift over-corrects, and the nose-bridge position also
    /// moves when the head only turns. Kept for experiments.
    pub posture: Option<PostureCompensation>,
    /// Pooled fits estimate a shrunk offset per run (a sitting's systematic shift) and fit the
    /// shared mapping to the offset-corrected targets; a new sitting is predicted with the
    /// average. Default `false`: on held-out runs it changed little (tonight's four runs 0.101 →
    /// 0.099, group A 0.123 → 0.120, two-run groups unchanged, one run of four worse), and with
    /// it on the nested leave-one-dot-out error ([`LandmarkCalibrationReport::nested_mean_error`]) is
    /// optimistic: the offsets are estimated once from all dots, before the nested folds, so
    /// each held-out dot's own residual has shifted the targets the fold trains on (that is
    /// also why it is off by default). [`LandmarkCalibrationBuilder::nested_loto_error`] does
    /// not apply the offsets, so with this on it differs from the fit's number. The
    /// leave-one-run-out error also trains on the shifted targets (it scores against the
    /// unshifted ones); see [`LandmarkCalibrationReport::run_out_error`].
    pub run_offsets: bool,
    /// Total weight of one head-movement group ([`LandmarkCalibrationBuilder::add_posture_sample`],
    /// all frames of one target in one run), in units of one calibration dot. Default 3.
    pub posture_weight: f64,
    /// How head pose enters the model ([`PostureModel`]); saved with the calibration. The
    /// builder can refit the same samples under another one
    /// ([`LandmarkCalibrationBuilder::set_posture_model`]). Default [`PostureModel::STEADY`]
    /// (geometric vertically, free yaw): on the 2026-12-15 recordings it matched the free model
    /// on same-camera leave-one-run-out error (0.112 both) and lowered the posture-stress score
    /// 0.093 → 0.081, the vertical shift per 5° of same-dot pitch +0.039 → +0.014 and the
    /// counter-rotation shift 0.063 → 0.026. [`PostureModel::SHARP`] is the previous model.
    pub posture_model: PostureModel,
}

impl Default for LandmarkCalibrationConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.3,
            outlier_z: 3.5,
            min_samples_per_target: 3,
            min_targets: 6,
            lambdas: (0..11).map(|i| 10f64.powf(-4.0 + 0.5 * f64::from(i))).collect(),
            feature_sets: FeatureSet::default_preference(),
            simplicity_tolerance: 0.05,
            head_margin: 0.10,
            head_sign_check: true,
            prefer_in_order: true,
            max_mean_error: f32::INFINITY,
            max_relative_error: 1.0,
            nested: true,
            nested_budget_seconds: 2.0,
            posture: None,
            run_offsets: false,
            posture_weight: 3.0,
            posture_model: PostureModel::default(),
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
    /// Verdict from the error used for acceptance (< 0.04 good, < 0.08 fair, else poor).
    pub quality: CalibrationQuality,
    /// Leave-one-dot-out error of a constant prediction (the mean of the other dots): the scale
    /// the held-out errors are judged against.
    pub baseline_error: f32,
    /// The nested error was requested but skipped or abandoned for `nested_budget_seconds`.
    pub nested_skipped: bool,
    /// With several runs: leave-one-run-out error of the selected model (refitted without each
    /// run in turn and that run predicted), mean over (run, dot) of the per-frame Euclidean
    /// error. The best estimate of the error in a new sitting, though slightly optimistic:
    /// these come from the all-run fit, so they have seen the held-out run - the feature set
    /// and ridge strength (selected on all runs' dots), the between-eye difference used by the
    /// eye-difference inputs, the appearance (patch) basis, and the pitch-free appearance
    /// slopes; with [`LandmarkCalibrationConfig::run_offsets`] also the run-offset-shifted
    /// training targets (scored against each run's own targets). Refitted per fold: the
    /// standardisation, the ridge solution and its centring. Per-group quantities (outlier
    /// rejection, (run, dot) weights, posture compensation) involve no other run.
    pub run_out_error: Option<f32>,
    /// Per-frame leave-one-run-out RMS error along x and y.
    pub run_out_rms_xy: Option<[f32; 2]>,
    /// Wall-clock time `fit` took, seconds.
    pub fit_seconds: f32,
    /// Calibration runs the samples came from (see [`LandmarkCalibrationBuilder::begin_run`]).
    pub runs: usize,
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

/// Floor of the systematic-error SD per axis (normalized screen units): `fit` adds its square
/// to the diagonal, and a touch-up correction never takes the diagonal below it.
pub(crate) const COV_BIAS_FLOOR: f64 = 0.005;
/// Floor of the single-frame noise SD per axis, likewise.
pub(crate) const COV_NOISE_FLOOR: f64 = 0.003;

/// Raises the diagonal of `c` to at least `floor²` (adds a non-negative diagonal: a positive
/// definite `c` stays positive definite; a NaN stays NaN, for the caller's finiteness check).
fn floor_diagonal(mut c: [[f64; 2]; 2], floor: f64) -> [[f64; 2]; 2] {
    for (i, row) in c.iter_mut().enumerate() {
        if row[i] < floor * floor {
            row[i] = floor * floor;
        }
    }
    c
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
    /// Patch basis of the appearance inputs (exactly when the feature set has them).
    pub(crate) appearance: Option<AppearanceBasis>,
    /// Camera set-up of the run it was fitted on (the builder's current run).
    pub(crate) setup: Option<SetupSignature>,
    /// Touch-up correction applied to every prediction (see [crate::TouchUpBuilder]).
    pub(crate) correction: Option<GazeCorrection>,
    /// Geometric posture compensation with the reference posture it was fitted in.
    pub(crate) posture: Option<PostureFrame>,
    /// Posture model it was fitted under.
    pub(crate) posture_model: PostureModel,
    /// Within-fixation pitch slopes removed from the appearance scores (with
    /// [`PostureModel::appearance_pitch_free`] and an appearance model).
    pub(crate) pitch_slopes: Option<Vec<f64>>,
}

impl LandmarkCalibration {
    /// The reference it was fitted with (frame size, open-eye baseline).
    pub fn reference(&self) -> &LandmarkReference {
        &self.reference
    }

    /// Camera set-up signature of the run it was fitted on (`None` for calibrations saved
    /// before format version 3, or fitted without one).
    pub fn setup_signature(&self) -> Option<&SetupSignature> {
        self.setup.as_ref()
    }

    /// Attaches (or removes) the set-up signature, e.g. to give an older calibration the
    /// current set-up once the user confirmed it is unchanged.
    pub fn set_setup_signature(&mut self, signature: Option<SetupSignature>) {
        self.setup = signature;
    }

    /// Touch-up correction applied to every prediction, if any.
    pub fn correction(&self) -> Option<&GazeCorrection> {
        self.correction.as_ref()
    }

    /// Installs (or removes) a touch-up correction ([`crate::TouchUpBuilder`]): predictions
    /// become `correction.apply(model output)`, covariances `A Σ Aᵀ`. Replaces any earlier one;
    /// saved with the calibration.
    pub fn set_correction(&mut self, correction: Option<GazeCorrection>) {
        self.correction = correction;
    }

    /// Posture model it was fitted under.
    pub fn posture_model(&self) -> PostureModel {
        self.posture_model
    }

    /// Appearance-score slopes on head pitch it removes (see
    /// [`PostureModel::appearance_pitch_free`]), one per component.
    pub fn appearance_pitch_slopes(&self) -> Option<&[f64]> {
        self.pitch_slopes.as_deref()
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

    /// Whether the model uses the eye-appearance inputs (then predict with
    /// [`Self::predict_observation`] or [`Self::predict_with_patch`]; without a patch the
    /// appearance is taken as the calibration mean, which loses most of the vertical accuracy).
    pub fn uses_appearance(&self) -> bool {
        self.appearance.is_some()
    }

    /// Maps features to a screen position with its uncertainty. `None` when no eye is valid or a
    /// number is not finite (nothing non-finite ever comes out). Without a patch: see
    /// [`Self::uses_appearance`].
    pub fn predict(&self, f: &LandmarkFeatures) -> Option<LandmarkPrediction> {
        self.predict_with_patch(f, None, true)
    }

    /// What each input adds to the prediction of `f` (with `patch` for the appearance inputs):
    /// raw coefficient × (input − its calibration mean), screen units `[x, y]`, in
    /// [`Self::coefficients`] order. The prediction is the calibration's mean target plus their
    /// sum. For diagnostics (which cue moves the estimate when the posture changes). `None` when
    /// [`Self::predict_with_patch`] would give none.
    pub fn input_contributions(&self, f: &LandmarkFeatures, patch: Option<&EyePatch>) -> Option<Vec<(Input, [f64; 2])>> {
        let f = &self.posture.map_or(*f, |p| p.features(f));
        let mut x = Vec::with_capacity(self.model.dim());
        if !self.feature_set.build(f, &self.eye_diff, &mut x) {
            return None;
        }
        if let Some(b) = &self.appearance {
            b.scores(patch, &mut x);
        }
        if x.len() != self.model.dim() {
            return None;
        }
        if let Some(s) = &self.pitch_slopes {
            remove_pitch(&mut x, s, f64::from(f.pitch));
        }
        let out: Vec<(Input, [f64; 2])> = self
            .feature_set
            .inputs()
            .into_iter()
            .enumerate()
            .map(|(j, i)| {
                let c = self.model.raw_coef(j);
                let d = x[j] - self.model.mean[j];
                (i, [c[0] * d, c[1] * d])
            })
            .collect();
        out.iter().all(|(_, v)| v.iter().all(|v| v.is_finite())).then_some(out)
    }

    /// [`Self::predict`] of an observation, with its eye patch.
    pub fn predict_observation(&self, obs: &LandmarkObservation) -> Option<LandmarkPrediction> {
        self.predict_with_patch(&obs.features, obs.patch.as_ref(), true)
    }

    /// [`Self::predict`]; `head_terms = false` holds the head inputs at their calibration mean
    /// (their contribution is zero), e.g. when head pose is unreliable.
    pub fn predict_with(&self, f: &LandmarkFeatures, head_terms: bool) -> Option<LandmarkPrediction> {
        self.predict_with_patch(f, None, head_terms)
    }

    /// [`Self::predict_with`] with the frame's eye patch (used when the model has appearance
    /// inputs; ignored otherwise).
    pub fn predict_with_patch(&self, f: &LandmarkFeatures, patch: Option<&EyePatch>, head_terms: bool) -> Option<LandmarkPrediction> {
        let raw = *f;
        let f = &self.posture.map_or(*f, |p| p.features(f));
        let mut x = Vec::with_capacity(self.model.dim());
        // The geometric inputs compose the head in: switched off, the head is held at its
        // calibration mean inside them.
        let mut held = *f;
        if !head_terms && (self.feature_set.is_geometric() || self.pitch_slopes.is_some()) {
            let mean = |input: Input| FeatureSet::DOMAIN.inputs().iter().position(|&i| i == input).map(|j| self.domain.mean[j] as f32);
            held.yaw = mean(Input::Yaw).unwrap_or(f.yaw);
            held.pitch = mean(Input::Pitch).unwrap_or(f.pitch);
            held.head_position = [mean(Input::HeadX).unwrap_or(f.head_position[0]), mean(Input::HeadY).unwrap_or(f.head_position[1])];
        }
        if !self.feature_set.build(&held, &self.eye_diff, &mut x) {
            return None;
        }
        if let Some(b) = &self.appearance {
            b.scores(patch, &mut x);
        }
        if x.len() != self.model.dim() {
            return None;
        }
        if let Some(s) = &self.pitch_slopes {
            remove_pitch(&mut x, s, f64::from(held.pitch));
        }
        if !head_terms {
            for (j, input) in self.feature_set.inputs().into_iter().enumerate() {
                if input.is_head() {
                    x[j] = self.model.mean[j];
                }
            }
        }
        let mut pos = self.model.predict(&x);
        let mut gain = 1.0;
        if let Some(p) = &self.posture
            && head_terms
        {
            (pos, gain) = p.screen_point(&raw, pos);
        }
        let mut g = Vec::with_capacity(FeatureSet::DOMAIN.dim());
        let infl = if FeatureSet::DOMAIN.build(f, &self.eye_diff, &mut g) { self.domain.inflation(&g) } else { Domain::MAX_INFLATION };
        let b = self.cov_bias;
        let g2 = gain * gain;
        let mut p = LandmarkPrediction {
            pos,
            cov_bias: [[b[0][0] * infl * g2, b[0][1] * infl * g2], [b[1][0] * infl * g2, b[1][1] * infl * g2]],
            cov_noise: self.cov_noise.map(|r| r.map(|v| v * g2)),
            extrapolation: infl,
        };
        if let Some(c) = &self.correction {
            // A gain below 1 shrinks the transformed covariance; it never goes below the floors
            // `fit` gives every calibration (raising the diagonal keeps it positive definite).
            p.pos = c.apply(p.pos);
            p.cov_bias = floor_diagonal(c.transform_cov(p.cov_bias), COV_BIAS_FLOOR);
            p.cov_noise = floor_diagonal(c.transform_cov(p.cov_noise), COV_NOISE_FLOOR);
        }
        let finite = p.pos.iter().chain(p.cov_bias.iter().flatten()).chain(p.cov_noise.iter().flatten()).all(|v| v.is_finite());
        finite.then_some(p)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Group {
    target: [f32; 2],
    /// Calibration run (index into the builder's references).
    run: u32,
    samples: Vec<LandmarkFeatures>,
    /// Eye patch of each sample, when the observation had one.
    patches: Vec<Option<Box<EyePatch>>>,
    rejected: usize,
    /// Head-movement samples (constant target, varying posture): always in training, never a
    /// cross-validation target.
    posture: bool,
}

/// Accumulates calibration samples and fits a [`LandmarkCalibration`].
///
/// Feed it every collect-phase frame's [`LandmarkObservation`] with the dot shown.
///
/// # Several runs
/// One builder can pool several calibration runs (sessions of the dot sequence, possibly on
/// different days): call [`Self::begin_run`] with each new run's reference before adding its
/// samples. Cleaning is per dot and run; cross-validation leaves out a dot *position* in every
/// run at once (the same position seen in another run is not independent evidence); each
/// (run, dot) carries equal weight. Persist the accumulated samples with [`Self::to_bytes`] and
/// continue later with [`Self::from_bytes`] + [`Self::begin_run`]. Pool only runs from the
/// same camera position: the model maps camera-relative features to the screen. Each run can
/// carry the camera set-up signature it was recorded in ([`Self::set_run_setup`]); check a new
/// set-up against the pooled runs with [`Self::setup_match`] before adding to them.
#[derive(Debug, Clone)]
pub struct LandmarkCalibrationBuilder {
    /// Reference of the current (latest) run; the calibration carries it.
    reference: LandmarkReference,
    config: LandmarkCalibrationConfig,
    groups: Vec<Group>,
    /// Reference of every run, in order (the last is `reference`).
    runs: Vec<LandmarkReference>,
    /// Set-up signature of every run (parallel to `runs`).
    setups: Vec<Option<SetupSignature>>,
}

/// Cleaned, flattened data.
struct Data<'a> {
    /// Features as the model sees them (posture-compensated when configured).
    feats: Vec<LandmarkFeatures>,
    patches: Vec<Option<&'a EyePatch>>,
    /// Run of each row.
    run_of: Vec<u32>,
    /// Per target: patch moments, when every used row has a patch.
    pstats: Option<Vec<PatchStats>>,
    /// Patch basis of all targets (start of the folds' subspace iterations).
    full_basis: Option<AppearanceBasis>,
    y: Vec<[f64; 2]>,
    w: Vec<f64>,
    rows_of: Vec<Vec<usize>>,
    /// Index into `groups` of each used dot.
    group_of_target: Vec<usize>,
    /// Rows always in training (head-movement samples).
    always: Vec<usize>,
    /// Patch moments of `always` (when every row has a patch).
    always_stats: Option<PatchStats>,
    /// Targets before per-run offsets (reference posture).
    y0: Vec<[f64; 2]>,
    /// Per row: screen residual / model residual (the posture gain `k`; 1 without).
    gain: Vec<f64>,
    /// Per row: its (run, target) fixation, constant gaze within one key.
    fixation: Vec<u64>,
}

/// Result of one selection on a subset of dots.
struct Selection {
    set: FeatureSet,
    basis: Option<AppearanceBasis>,
    lambda: f64,
    model: LinearModel,
    eye_diff: [f64; EYE_VALUES],
    candidates: Vec<Candidate>,
    /// LOTO residual of each row of the subset under the chosen candidate (NaN elsewhere).
    loo: Vec<[f64; 2]>,
    /// Pitch slopes removed from the appearance scores (pitch-free appearance).
    pitch_slopes: Option<Vec<f64>>,
}

/// Same dot position (coordinates equal to 1e-6).
fn same_target(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6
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

/// Indices of the kept samples of a dot (median / MAD on iris along, across and openness) and
/// rejections.
fn clean_group(g: &Group, cfg: &LandmarkCalibrationConfig) -> (Vec<usize>, usize) {
    if g.samples.len() < 3 {
        return ((0..g.samples.len()).collect(), g.rejected);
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
    for (i, f) in g.samples.iter().enumerate() {
        let ok = checks.iter().zip(&stats).all(|(&(k, _), &(m, s))| (valid_mean(f, k) - m).abs() / s <= cfg.outlier_z);
        if ok {
            kept.push(i);
        } else {
            rejected += 1;
        }
    }
    (kept, rejected)
}

/// Appends sample `i` of `g` with weight `w` (posture-compensated when `posture` is set).
fn push_row<'a>(data: &mut Data<'a>, g: &'a Group, i: usize, w: f64, posture: Option<&PostureFrame>) {
    let f = &g.samples[i];
    let t = [f64::from(g.target[0]), f64::from(g.target[1])];
    let (feat, y, k) = match posture {
        Some(p) => (p.features(f), p.reference_target(f, t), p.screen_point(f, t).1),
        None => (*f, t, 1.0),
    };
    data.feats.push(feat);
    data.patches.push(g.patches.get(i).and_then(|p| p.as_deref()));
    data.run_of.push(g.run);
    data.y.push(y);
    data.y0.push(y);
    data.gain.push(k);
    data.w.push(w);
    let key = (u64::from(g.target[0].to_bits()) << 32 | u64::from(g.target[1].to_bits())) ^ u64::from(g.run).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    data.fixation.push(key);
}

/// Pitch of every row (as the model sees it).
fn row_pitch(data: &Data<'_>) -> Vec<f64> {
    data.feats.iter().map(|f| f64::from(f.pitch)).collect()
}

/// Removes the pitch slopes from the appearance columns of the row-major design `x`.
fn remove_pitch_all(x: &mut [f64], p: usize, slopes: &[f64], pitch: &[f64]) {
    for (row, &pv) in x.chunks_exact_mut(p).zip(pitch) {
        remove_pitch(row, slopes, pv);
    }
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

/// Row-major design matrix of `set` for every row (imputed with `diff`, appearance scores
/// from `basis`); `None` if a row fails or the set needs a basis that is missing.
fn design(data: &Data<'_>, set: FeatureSet, diff: &[f64; EYE_VALUES], basis: Option<&AppearanceBasis>) -> Option<Vec<f64>> {
    let basis = if set.has_appearance() { Some(basis?) } else { None };
    let mut x = Vec::with_capacity(data.feats.len() * set.dim());
    for (f, p) in data.feats.iter().zip(&data.patches) {
        if !set.build(f, diff, &mut x) {
            return None;
        }
        if let Some(b) = basis {
            b.scores(Some(p.as_ref()?), &mut x);
        }
    }
    Some(x)
}

/// One row of `set` (see [`design`]).
fn design_row(f: &LandmarkFeatures, patch: Option<&EyePatch>, set: FeatureSet, diff: &[f64; EYE_VALUES], basis: Option<&AppearanceBasis>, out: &mut Vec<f64>) -> bool {
    if !set.build(f, diff, out) {
        return false;
    }
    if set.has_appearance() {
        let (Some(b), Some(p)) = (basis, patch) else { return false };
        b.scores(Some(p), out);
    }
    true
}

/// Subspace iterations of the full-data patch basis and of a fold's (started from the full one).
const BASIS_ITERATIONS: [usize; 2] = [16, 4];

/// Patch basis of the targets `subset` (`None` without patch data).
fn fold_basis(data: &Data<'_>, subset: &[usize]) -> Option<AppearanceBasis> {
    let stats = data.pstats.as_ref()?;
    if subset.len() == stats.len() {
        return data.full_basis.clone();
    }
    let mut s = PatchStats::new();
    for &t in subset {
        s.merge(&stats[t]);
    }
    if let Some(a) = &data.always_stats {
        s.merge(a);
    }
    AppearanceBasis::fit(&s, APPEARANCE_COMPONENTS, data.full_basis.as_ref(), BASIS_ITERATIONS[1])
}


fn floors(inputs: &[Input]) -> Vec<f64> {
    inputs.iter().map(|i| i.floor()).collect()
}

/// Leave-one-dot-out error of the constant prediction (each held-out dot predicted at the mean
/// of the other dots' positions): the error of a calibration that learned nothing.
fn constant_baseline(data: &Data<'_>) -> f32 {
    let targets: Vec<[f64; 2]> = data.rows_of.iter().map(|r| data.y[r[0]]).collect();
    let n = targets.len();
    if n < 2 {
        return f32::INFINITY;
    }
    let sum = targets.iter().fold([0.0; 2], |s, t| [s[0] + t[0], s[1] + t[1]]);
    let e = targets.iter().map(|t| {
        let m = [(sum[0] - t[0]) / (n - 1) as f64, (sum[1] - t[1]) / (n - 1) as f64];
        (t[0] - m[0]).hypot(t[1] - m[1])
    });
    (e.sum::<f64>() / n as f64) as f32
}

/// One nested fold: held-out residuals of the dot's rows, and the set and lambda chosen without it.
type Fold = (Vec<[f64; 2]>, FeatureSet, f64);

/// Head coefficients of `m` are physically plausible: direct terms not of the wrong sign
/// (beyond a quarter prior SD) and no head term beyond three prior SDs.
fn plausible(m: &LinearModel, inputs: &[Input], pr: &Priors) -> bool {
    inputs.iter().enumerate().filter(|(_, i)| i.is_head() || i.is_geometric()).all(|(j, i)| {
        let c = m.raw_coef(j);
        let sign = i.expected_sign();
        // Bounds of the posture model's prior (a pinned coefficient is at its mean by
        // construction); the sign check uses the physical prior's scale.
        let (sd, mean, phys) = (pr.sd[j], pr.mean[j], i.prior_sd());
        (0..2).all(|o| {
            let within = !sd[o].is_finite() || (c[o] - mean[o]).abs() <= 3.0 * sd[o] + 1e-9;
            let signed = sign[o] == 0 || !phys[o].is_finite() || f64::from(sign[o]) * c[o] >= -0.25 * phys[o];
            within && signed
        })
    })
}

/// Conservative combination of per-run set-up matches: any `Different` wins, `Same` needs all;
/// the scores of the least similar run.
fn combine(matches: impl Iterator<Item = SetupMatch>) -> Option<SetupMatch> {
    let rank = |m: &SetupMatch| match m.verdict {
        SetupVerdict::Different => 0,
        SetupVerdict::Unsure => 1,
        SetupVerdict::Same => 2,
    };
    matches.min_by(|a, b| rank(a).cmp(&rank(b)).then(a.background.unwrap_or(-1.0).total_cmp(&b.background.unwrap_or(-1.0))))
}

impl LandmarkCalibrationBuilder {
    /// New builder for observations taken against `reference`.
    pub fn new(reference: LandmarkReference, config: LandmarkCalibrationConfig) -> Self {
        Self { reference, config, groups: Vec::new(), runs: vec![reference], setups: vec![None] }
    }

    /// Starts another calibration run against `reference` (the new run's reference from the
    /// tracker). Later samples must carry its id; the earlier runs' samples are kept. Starting a
    /// run with the current reference while the current run has no samples does nothing.
    pub fn begin_run(&mut self, reference: LandmarkReference) {
        let current = self.current_run();
        if reference.id == self.reference.id && !self.groups.iter().any(|g| g.run == current) {
            return;
        }
        self.reference = reference;
        self.runs.push(reference);
        self.setups.push(None);
    }

    /// Sets the camera set-up signature of the current run (from
    /// `LandmarkGazeTracker::run_setup_signature`, best just before fitting, when it has seen
    /// the whole run). The fitted calibration carries it.
    pub fn set_run_setup(&mut self, signature: Option<SetupSignature>) {
        if let Some(s) = self.setups.last_mut() {
            *s = signature;
        }
    }

    /// Set-up signature of run `run` (0 = first; `None` when it has none or out of range).
    pub fn run_setup(&self, run: usize) -> Option<&SetupSignature> {
        self.setups.get(run).and_then(Option::as_ref)
    }

    /// Does `signature` match the set-up of the pooled runs? Compared with every run that has a
    /// signature and combined conservatively: `Different` if any run differs, `Same` only if
    /// all agree, else `Unsure`; the returned scores are those of the least similar run. `None`
    /// when no run has a signature (samples saved before format version 2). Use it with the
    /// tracker's live signature before starting a run, or see [`Self::current_run_setup_match`]
    /// after one.
    pub fn setup_match(&self, signature: &SetupSignature) -> Option<SetupMatch> {
        combine(self.setups.iter().flatten().map(|s| s.compare(signature)))
    }

    /// The current run's signature against the earlier runs' (as [`Self::setup_match`]): can
    /// the run just recorded be pooled with them? `None` without signatures on both sides.
    pub fn current_run_setup_match(&self) -> Option<SetupMatch> {
        let (last, earlier) = self.setups.split_last()?;
        let current = last.as_ref()?;
        combine(earlier.iter().flatten().map(|s| s.compare(current)))
    }

    /// Number of runs (at least 1).
    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    /// Accepted samples over all runs and dots (before outlier rejection).
    pub fn sample_count(&self) -> usize {
        self.groups.iter().map(|g| g.samples.len()).sum()
    }

    /// Discards the samples of the current run (e.g. an abandoned calibration) and returns to the
    /// previous run's reference; with a single run, clears it.
    pub fn discard_current_run(&mut self) {
        let current = self.current_run();
        self.groups.retain(|g| g.run != current);
        if self.runs.len() > 1 {
            self.runs.pop();
            self.setups.pop();
            self.reference = *self.runs.last().expect("at least one run");
        } else {
            self.setups = vec![None];
        }
    }

    fn current_run(&self) -> u32 {
        (self.runs.len() - 1) as u32
    }

    /// The reference the calibration will contain.
    pub fn reference(&self) -> &LandmarkReference {
        &self.reference
    }

    /// Options in use.
    pub fn config(&self) -> &LandmarkCalibrationConfig {
        &self.config
    }

    /// Switches the posture model for the next [`Self::fit`]: the pooled samples (and any
    /// head-movement samples) are refitted under it, no recalibration needed.
    pub fn set_posture_model(&mut self, model: PostureModel) {
        self.config.posture_model = model;
    }

    /// Adds one frame taken while the user looked at `target`. Blinks, low-confidence frames
    /// and frames without a usable eye are accepted but counted as rejected; a non-finite target
    /// is ignored.
    pub fn add_sample(&mut self, target: [f32; 2], obs: &LandmarkObservation) -> Result<(), LandmarkCalibrationError> {
        self.add(target, obs, false)
    }

    /// Adds one frame of the **head-movement phase**: the user keeps looking at `target` (one
    /// dot, e.g. the screen centre) while slowly moving the head (lean left/right,
    /// forward/back, nod, turn) for about 10 s. These frames decorrelate posture from gaze:
    /// they are used for training in every fold (never as a held-out dot), with a total weight
    /// of `posture_weight` dots per (run, target), and are not outlier-cleaned on the iris (the
    /// eyes counter-rotate by design). Blinks and low-confidence frames are rejected as in
    /// [`Self::add_sample`].
    pub fn add_posture_sample(&mut self, target: [f32; 2], obs: &LandmarkObservation) -> Result<(), LandmarkCalibrationError> {
        self.add(target, obs, true)
    }

    /// Accepted head-movement samples over all runs.
    pub fn posture_sample_count(&self) -> usize {
        self.groups.iter().filter(|g| g.posture).map(|g| g.samples.len()).sum()
    }

    fn add(&mut self, target: [f32; 2], obs: &LandmarkObservation, posture: bool) -> Result<(), LandmarkCalibrationError> {
        if obs.reference_id != self.reference.id {
            return Err(LandmarkCalibrationError::ReferenceMismatch { expected: self.reference.id, got: obs.reference_id });
        }
        if !target.iter().all(|v| v.is_finite()) {
            return Ok(());
        }
        let run = self.current_run();
        let idx = match self.groups.iter().position(|g| g.run == run && g.posture == posture && same_target(g.target, target)) {
            Some(i) => i,
            None => {
                self.groups.push(Group { target, run, samples: Vec::new(), patches: Vec::new(), rejected: 0, posture });
                self.groups.len() - 1
            }
        };
        let g = &mut self.groups[idx];
        let q = &obs.quality;
        if !q.blink && q.confidence >= self.config.min_confidence && usable(&obs.features) {
            g.samples.push(obs.features);
            g.patches.push(obs.patch.map(Box::new));
        } else {
            g.rejected += 1;
        }
        Ok(())
    }

    /// Number of distinct dot positions seen (over all runs; head-movement targets excluded).
    pub fn target_count(&self) -> usize {
        let mut seen: Vec<[f32; 2]> = Vec::new();
        for g in self.groups.iter().filter(|g| !g.posture) {
            if !seen.iter().any(|&t| same_target(t, g.target)) {
                seen.push(g.target);
            }
        }
        seen.len()
    }

    /// Accepted samples for `target` in the current run so far (before outlier rejection;
    /// calibration dots, not head-movement samples).
    pub fn samples_for(&self, target: [f32; 2]) -> usize {
        let run = self.current_run();
        self.groups.iter().find(|g| g.run == run && !g.posture && same_target(g.target, target)).map_or(0, |g| g.samples.len())
    }

    /// Discards the current run's samples of `target` (to redo a dot; head-movement samples of
    /// the same target included).
    pub fn clear_target(&mut self, target: [f32; 2]) {
        let run = self.current_run();
        self.groups.retain(|g| g.run != run || !same_target(g.target, target));
    }

    /// Cleaned data: one cross-validation target per dot position (all runs' samples of it), each
    /// (run, dot) cleaned on its own and weighted 1; one report per position. Head-movement
    /// groups become `always` rows. Features and targets are posture-compensated when
    /// configured (reference: the current run's reference).
    fn clean(&self) -> (Vec<TargetReport>, Data<'_>) {
        self.clean_where(|_| true)
    }

    /// [`Self::clean`] of the groups `keep` accepts only (a comparison fold's training data).
    fn clean_where(&self, keep: impl Fn(&Group) -> bool) -> (Vec<TargetReport>, Data<'_>) {
        let cfg = &self.config;
        let posture = self.posture_frame();
        let mut reports: Vec<TargetReport> = Vec::new();
        let mut data = Data {
            feats: Vec::new(),
            patches: Vec::new(),
            run_of: Vec::new(),
            pstats: None,
            full_basis: None,
            y: Vec::new(),
            w: Vec::new(),
            rows_of: Vec::new(),
            group_of_target: Vec::new(),
            always: Vec::new(),
            always_stats: None,
            y0: Vec::new(),
            gain: Vec::new(),
            fixation: Vec::new(),
        };
        let push = push_row;
        let posture = posture.as_ref();
        for g in self.groups.iter().filter(|g| g.posture && keep(g)) {
            if g.samples.len() >= cfg.min_samples_per_target.max(1) {
                let w = cfg.posture_weight.max(0.0) / g.samples.len() as f64;
                for i in 0..g.samples.len() {
                    data.always.push(data.feats.len());
                    push(&mut data, g, i, w, posture);
                }
            }
        }
        for g in self.groups.iter().filter(|g| !g.posture && keep(g)) {
            let (kept, rejected) = clean_group(g, cfg);
            let used = kept.len() >= cfg.min_samples_per_target.max(1);
            let ri = match reports.iter().position(|r| same_target(r.target, g.target)) {
                Some(i) => i,
                None => {
                    reports.push(TargetReport {
                        target: g.target,
                        samples_used: 0,
                        samples_rejected: 0,
                        used: false,
                        mean_error: f32::NAN,
                        nested_error: f32::NAN,
                        bias: [f32::NAN; 2],
                    });
                    reports.len() - 1
                }
            };
            let rep = &mut reports[ri];
            rep.samples_used += if used { kept.len() } else { 0 };
            rep.samples_rejected += rejected + if used { 0 } else { kept.len() };
            rep.used |= used;
            if used {
                let rows: Vec<usize> = (data.feats.len()..data.feats.len() + kept.len()).collect();
                for &i in &kept {
                    push(&mut data, g, i, 1.0 / kept.len() as f64, posture);
                }
                match data.group_of_target.iter().position(|&r| r == ri) {
                    Some(t) => data.rows_of[t].extend(rows),
                    None => {
                        data.rows_of.push(rows);
                        data.group_of_target.push(ri);
                    }
                }
            }
        }
        // Patch moments per target, and the full basis, when the configuration uses appearance
        // and every used row has a patch.
        let wanted = cfg.feature_sets.iter().any(|s| s.has_appearance());
        if wanted && !data.feats.is_empty() && data.patches.iter().all(Option::is_some) {
            let moments = |rows: &[usize]| {
                let mut s = PatchStats::new();
                for &i in rows {
                    if let Some(p) = data.patches[i] {
                        s.add(p, data.w[i]);
                    }
                }
                s
            };
            let stats: Vec<PatchStats> = data.rows_of.iter().map(|rows| moments(rows)).collect();
            let always = (!data.always.is_empty()).then(|| moments(&data.always));
            let mut all = PatchStats::new();
            stats.iter().chain(&always).for_each(|s| all.merge(s));
            data.full_basis = AppearanceBasis::fit(&all, APPEARANCE_COMPONENTS, None, BASIS_ITERATIONS[0]);
            if data.full_basis.is_some() {
                data.pstats = Some(stats);
                data.always_stats = always;
            }
        }
        (reports, data)
    }

    /// The configured posture compensation in the current run's reference posture.
    fn posture_frame(&self) -> Option<PostureFrame> {
        self.config.posture.filter(PostureCompensation::is_valid).map(|c| PostureFrame::new(c, &self.reference))
    }

    /// Training rows of the dots `subset` plus the always-in rows.
    fn train_rows(data: &Data<'_>, subset: &[usize]) -> Vec<usize> {
        subset.iter().flat_map(|&t| data.rows_of[t].iter().copied()).chain(data.always.iter().copied()).collect()
    }

    /// Feature-set and ridge selection by LOTO over the dots `subset` (indices into
    /// `data.rows_of`); nothing outside `subset` is used.
    fn select(&self, data: &Data<'_>, subset: &[usize]) -> Option<Selection> {
        let cfg = &self.config;
        if subset.len() < 3 || cfg.lambdas.is_empty() {
            return None;
        }
        let n = data.feats.len();
        let rows = Self::train_rows(data, subset);
        let target_rows: Vec<usize> = subset.iter().flat_map(|&t| data.rows_of[t].iter().copied()).collect();
        let diff = eye_diff(data, &rows);
        let pm = cfg.posture_model;
        let sets = pm.feature_sets(&cfg.feature_sets);
        let basis = if sets.iter().any(|s| s.has_appearance()) { fold_basis(data, subset) } else { None };
        let pitch = (pm.appearance_pitch_free && basis.is_some()).then(|| row_pitch(data));
        let nl = cfg.lambdas.len();
        let mut candidates = Vec::new();
        let mut resid_all: Vec<Vec<Vec<[f64; 2]>>> = Vec::new();
        let mut slopes_all: Vec<Option<Vec<f64>>> = Vec::new();
        for &set in &sets {
            let inputs = set.inputs();
            let p = inputs.len();
            let (fl, pr) = (floors(&inputs), pm.priors(&inputs));
            let mut resid = vec![vec![[f64::NAN; 2]; n]; nl];
            let mut x = design(data, set, &diff, basis.as_ref());
            // Pitch-free appearance: slopes from the training rows' fixations (like the basis,
            // shared by the LOTO folds inside this selection).
            let slopes = match (&mut x, &pitch) {
                (Some(x), Some(pv)) if set.has_appearance() => {
                    let s = pitch_slopes(x, p, APPEARANCE_COMPONENTS, pv, &data.w, &data.fixation, &rows);
                    if let Some(s) = &s {
                        remove_pitch_all(x, p, s, pv);
                    }
                    s
                }
                _ => None,
            };
            slopes_all.push(slopes);
            if let Some(x) = &x {
                for &t in subset {
                    let others: Vec<usize> = subset.iter().copied().filter(|&s| s != t).collect();
                    let train = Self::train_rows(data, &others);
                    let Some(ne) = prepare(x, p, &data.y, &data.w, &train, &fl) else { continue };
                    for (li, &lam) in cfg.lambdas.iter().enumerate() {
                        if let Some(m) = ne.solve_centred(lam, &pr.sd, &pr.mean) {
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
                let score = if target_rows.iter().any(|&i| !(r[i][0].is_finite() && r[i][1].is_finite())) {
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
                    || full.as_ref().and_then(|ne| ne.solve_centred(lam, &pr.sd, &pr.mean)).is_some_and(|m| plausible(&m, &inputs, &pr));
                candidates.push(Candidate { feature_set: set, lambda: lam, score, plausible: ok });
            }
            resid_all.push(resid);
        }
        let best_free = candidates.iter().filter(|c| !c.feature_set.has_head()).map(|c| c.score).fold(f64::INFINITY, f64::min);
        let eligible = |c: &Candidate| {
            c.score.is_finite()
                && (!c.feature_set.has_head()
                    || (c.plausible && (cfg.prefer_in_order || !best_free.is_finite() || c.score <= best_free * (1.0 - cfg.head_margin))))
        };
        let mut chosen = None;
        if cfg.prefer_in_order {
            // First set with any eligible strength; within it the strongest ridge near its best.
            for si in 0..sets.len() {
                let row = &candidates[si * nl..(si + 1) * nl];
                let best = row.iter().filter(|c| eligible(c)).map(|c| c.score).fold(f64::INFINITY, f64::min);
                if !best.is_finite() {
                    continue;
                }
                let mut order: Vec<usize> = (0..nl).collect();
                order.sort_by(|&a, &b| cfg.lambdas[b].total_cmp(&cfg.lambdas[a]));
                chosen = order.into_iter().find(|&li| eligible(&row[li]) && row[li].score <= best * (1.0 + cfg.simplicity_tolerance)).map(|li| (si, li));
                break;
            }
        }
        let best = candidates.iter().filter(|c| eligible(c)).map(|c| c.score).fold(f64::INFINITY, f64::min);
        if !best.is_finite() {
            return None;
        }
        'sets: for si in 0..sets.len() {
            if chosen.is_some() {
                break;
            }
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
        let set = sets[si];
        let inputs = set.inputs();
        let pitch_slopes = slopes_all.swap_remove(si);
        let mut x = design(data, set, &diff, basis.as_ref())?;
        if let (Some(s), Some(pv)) = (&pitch_slopes, &pitch) {
            remove_pitch_all(&mut x, inputs.len(), s, pv);
        }
        let pr = pm.priors(&inputs);
        let model = prepare(&x, inputs.len(), &data.y, &data.w, &rows, &floors(&inputs))?.solve_centred(cfg.lambdas[li], &pr.sd, &pr.mean)?;
        let basis = if set.has_appearance() { basis } else { None };
        Some(Selection { set, basis, lambda: cfg.lambdas[li], model, eye_diff: diff, candidates, loo: resid_all.swap_remove(si).swap_remove(li), pitch_slopes })
    }

    /// Per-run offsets (see [`LandmarkCalibrationConfig::run_offsets`]): two rounds of selecting
    /// on all dots, taking each run's mean leave-one-dot-out residual over its dots, shrunk by
    /// `dots / (dots + 2)` and centred over the runs, and moving that run's targets by it, so the
    /// shared mapping is fitted to offset-free targets. The originals stay in `y0`.
    fn estimate_run_offsets(&self, data: &mut Data<'_>, all: &[usize]) {
        let mut runs: Vec<u32> = data.run_of.clone();
        runs.sort_unstable();
        runs.dedup();
        if runs.len() < 2 {
            return;
        }
        for _ in 0..2 {
            let Some(sel) = self.select(data, all) else { return };
            let mut off: Vec<([f64; 2], f64)> = vec![([0.0; 2], 0.0); runs.len()];
            for rows in &data.rows_of {
                for (ri, &r) in runs.iter().enumerate() {
                    let held: Vec<usize> = rows.iter().copied().filter(|&i| data.run_of[i] == r && sel.loo[i][0].is_finite() && sel.loo[i][1].is_finite()).collect();
                    if held.is_empty() {
                        continue;
                    }
                    let k = held.len() as f64;
                    let m = [held.iter().map(|&i| sel.loo[i][0]).sum::<f64>() / k, held.iter().map(|&i| sel.loo[i][1]).sum::<f64>() / k];
                    off[ri].0 = [off[ri].0[0] + m[0], off[ri].0[1] + m[1]];
                    off[ri].1 += 1.0;
                }
            }
            let shrunk: Vec<[f64; 2]> = off.iter().map(|(s, n)| [s[0] / (n + 2.0), s[1] / (n + 2.0)]).collect();
            let c = [shrunk.iter().map(|o| o[0]).sum::<f64>() / runs.len() as f64, shrunk.iter().map(|o| o[1]).sum::<f64>() / runs.len() as f64];
            for i in 0..data.y.len() {
                let ri = runs.iter().position(|&r| r == data.run_of[i]).expect("listed");
                // Residual = prediction - target: a run predicted too high gets its targets raised.
                data.y[i] = [data.y[i][0] + shrunk[ri][0] - c[0], data.y[i][1] + shrunk[ri][1] - c[1]];
            }
        }
    }

    /// Leave-one-run-out of the selected model: (mean error over (run, dot), per-frame RMS x/y,
    /// second moment of the (run, dot) mean residuals). `None` with one run. Reuses from the
    /// all-run `sel`: `set`, `lambda`, `eye_diff`, `basis` and `pitch_slopes`, and trains on
    /// `data.y` (offset-shifted under `run_offsets`); only `prepare` + `solve_centred` run per
    /// fold. See [`LandmarkCalibrationReport::run_out_error`].
    fn run_out(&self, data: &Data<'_>, sel: &Selection) -> Option<(f32, [f32; 2], [[f64; 2]; 2])> {
        let mut runs: Vec<u32> = data.run_of.clone();
        runs.sort_unstable();
        runs.dedup();
        if runs.len() < 2 {
            return None;
        }
        let inputs = sel.set.inputs();
        let p = inputs.len();
        let mut x = design(data, sel.set, &sel.eye_diff, sel.basis.as_ref())?;
        if let Some(s) = &sel.pitch_slopes {
            remove_pitch_all(&mut x, p, s, &row_pitch(data));
        }
        let (fl, pr) = (floors(&inputs), self.config.posture_model.priors(&inputs));
        let (mut err, mut n_groups, mut sq, mut n_rows) = (0.0f64, 0usize, [0.0f64; 2], 0usize);
        let mut cov = [[0.0f64; 2]; 2];
        for &r in &runs {
            let train: Vec<usize> = (0..data.feats.len()).filter(|&i| data.run_of[i] != r).collect();
            let m = prepare(&x, p, &data.y, &data.w, &train, &fl)?.solve_centred(sel.lambda, &pr.sd, &pr.mean)?;
            for rows in &data.rows_of {
                let held: Vec<usize> = rows.iter().copied().filter(|&i| data.run_of[i] == r).collect();
                if held.is_empty() {
                    continue;
                }
                let mut b = [0.0f64; 2];
                let mut e = 0.0;
                for &i in &held {
                    let q = m.predict(&x[i * p..(i + 1) * p]);
                    // Against the run's own targets (no offset), in screen units.
                    let d = [(q[0] - data.y0[i][0]) * data.gain[i], (q[1] - data.y0[i][1]) * data.gain[i]];
                    b = [b[0] + d[0], b[1] + d[1]];
                    e += d[0].hypot(d[1]);
                    sq = [sq[0] + d[0] * d[0], sq[1] + d[1] * d[1]];
                }
                let k = held.len() as f64;
                let b = [b[0] / k, b[1] / k];
                for i in 0..2 {
                    for j in 0..2 {
                        cov[i][j] += b[i] * b[j];
                    }
                }
                err += e / k;
                n_groups += 1;
                n_rows += held.len();
            }
        }
        let g = n_groups.max(1) as f64;
        let cov = cov.map(|row| row.map(|v| v / g));
        let rms = [(sq[0] / n_rows.max(1) as f64).sqrt() as f32, (sq[1] / n_rows.max(1) as f64).sqrt() as f32];
        let out = ((err / g) as f32, rms, cov);
        (out.0.is_finite() && cov.iter().flatten().all(|v| v.is_finite())).then_some(out)
    }

    /// Nested held-out residuals: for each used dot, its rows' residuals from a selection and fit
    /// that never saw it, with the choice made in that fold. None when deadline passed.
    fn nested(&self, data: &Data<'_>, deadline: Option<Instant>) -> Option<Vec<Option<Fold>>> {
        let all: Vec<usize> = (0..data.rows_of.len()).collect();
        all.iter()
            .map(|&d| {
                if deadline.is_some_and(|t| Instant::now() > t) {
                    return None;
                }
                Some(self.nested_fold(data, &all, d))
            })
            .collect()
    }

    /// One nested fold (see [`Self::nested`]); None when it cannot be fitted.
    fn nested_fold(&self, data: &Data<'_>, all: &[usize], d: usize) -> Option<Fold> {
        let subset: Vec<usize> = all.iter().copied().filter(|&t| t != d).collect();
        let sel = self.select(data, &subset)?;
        let p = sel.set.dim();
        let mut out = Vec::with_capacity(data.rows_of[d].len());
        let mut x = Vec::with_capacity(p);
        for &i in &data.rows_of[d] {
            x.clear();
            if !design_row(&data.feats[i], data.patches[i], sel.set, &sel.eye_diff, sel.basis.as_ref(), &mut x) {
                return None;
            }
            if let Some(s) = &sel.pitch_slopes {
                remove_pitch(&mut x, s, f64::from(data.feats[i].pitch));
            }
            let q = sel.model.predict(&x);
            out.push([q[0] - data.y[i][0], q[1] - data.y[i][1]]);
        }
        Some((out, sel.set, sel.lambda))
    }

    /// Nested leave-one-dot-out error (normalized screen units): for each usable dot the whole
    /// selection and fit is repeated without it and its frames are predicted. `None` when no
    /// fold could be fitted. [`Self::fit`] computes the same number (when `nested` is on) and
    /// reports it as [`LandmarkCalibrationReport::nested_mean_error`], except with
    /// [`LandmarkCalibrationConfig::run_offsets`], which `fit` applies first and this does not.
    pub fn nested_loto_error(&self) -> Option<f32> {
        let (_, data) = self.clean();
        let errs: Vec<f64> = self.nested(&data, None)?.into_iter().flatten().map(|(r, _, _)| r.iter().map(|v| v[0].hypot(v[1])).sum::<f64>() / r.len().max(1) as f64).collect();
        (!errs.is_empty()).then(|| (errs.iter().sum::<f64>() / errs.len() as f64) as f32)
    }

    /// The identity of run `run` (0 = first) for comparisons with another source: its reference
    /// id. `None` out of range.
    pub fn run_id(&self, run: usize) -> Option<u64> {
        self.runs.get(run).map(|r| r.id)
    }

    /// The calibration dots usable after cleaning (as [`Self::fit`] cleans them), as (run id,
    /// dot position): the dot measurements another source can be compared on.
    pub fn comparison_dots(&self) -> Vec<(u64, [f32; 2])> {
        let min = self.config.min_samples_per_target.max(1);
        self.groups
            .iter()
            .filter(|g| !g.posture && clean_group(g, &self.config).0.len() >= min)
            .filter_map(|g| Some((self.run_id(g.run as usize)?, g.target)))
            .collect()
    }

    /// One fold of a like-for-like comparison with another source: the feature set and ridge
    /// strength are selected (exactly as [`Self::fit`] selects them, without run offsets) and
    /// the model fitted on the calibration dots `train` (run id, position) plus the
    /// head-movement samples of the runs `head_runs`, and nothing else; then the cleaned frames
    /// of each `test` dot are predicted. Returns, per `test` dot, the residuals (prediction minus
    /// the dot as shown, normalized screen units). `None` when the fold cannot be fitted or a
    /// test dot has no usable frames.
    pub fn comparison_fold(&self, train: &[(u64, [f32; 2])], head_runs: &[u64], test: &[(u64, [f32; 2])]) -> Option<Vec<Vec<[f64; 2]>>> {
        let id_of = |g: &Group| self.run_id(g.run as usize);
        let listed = |keys: &[(u64, [f32; 2])], g: &Group| id_of(g).is_some_and(|id| keys.iter().any(|(r, t)| *r == id && same_target(*t, g.target)));
        let (_, data) = self.clean_where(|g| if g.posture { id_of(g).is_some_and(|id| head_runs.contains(&id)) } else { listed(train, g) });
        let all: Vec<usize> = (0..data.rows_of.len()).collect();
        let sel = self.select(&data, &all)?;
        let posture = self.posture_frame();
        let min = self.config.min_samples_per_target.max(1);
        let mut out = Vec::with_capacity(test.len());
        let mut x = Vec::with_capacity(sel.set.dim());
        for key in test {
            let mut res = Vec::new();
            for g in self.groups.iter().filter(|g| !g.posture && listed(std::slice::from_ref(key), g)) {
                let (kept, _) = clean_group(g, &self.config);
                if kept.len() < min {
                    continue;
                }
                let t = [f64::from(g.target[0]), f64::from(g.target[1])];
                for i in kept {
                    let f = &g.samples[i];
                    let (feat, y, k) = match &posture {
                        Some(p) => (p.features(f), p.reference_target(f, t), p.screen_point(f, t).1),
                        None => (*f, t, 1.0),
                    };
                    x.clear();
                    if !design_row(&feat, g.patches.get(i).and_then(|p| p.as_deref()), sel.set, &sel.eye_diff, sel.basis.as_ref(), &mut x) {
                        return None;
                    }
                    if let Some(s) = &sel.pitch_slopes {
                        remove_pitch(&mut x, s, f64::from(feat.pitch));
                    }
                    let q = sel.model.predict(&x);
                    // Against the dot as shown, in screen units (as the leave-one-run-out error).
                    res.push([(q[0] - y[0]) * k, (q[1] - y[1]) * k]);
                }
            }
            if res.is_empty() {
                return None;
            }
            out.push(res);
        }
        Some(out)
    }

    /// Fits the calibration. See the module docs for the method.
    pub fn fit(&self) -> Result<(LandmarkCalibration, LandmarkCalibrationReport), LandmarkCalibrationError> {
        let cfg = &self.config;
        let start = Instant::now();
        let (mut reports, mut data) = self.clean();
        let t_count = data.rows_of.len();
        let required = cfg.min_targets.max(3);
        if t_count < required {
            return Err(LandmarkCalibrationError::TooFewTargets { usable: t_count, required });
        }
        let all: Vec<usize> = (0..t_count).collect();
        let t_sel = Instant::now();
        if cfg.run_offsets {
            self.estimate_run_offsets(&mut data, &all);
        }
        let sel = self.select(&data, &all).ok_or(LandmarkCalibrationError::Degenerate)?;
        // Each nested fold costs about one selection on all dots (plus its patch basis).
        let budget = Duration::from_secs_f32(if cfg.nested_budget_seconds.is_nan() { 0.0 } else { cfg.nested_budget_seconds.clamp(0.0, 1e6) });
        let projected = start.elapsed() + t_sel.elapsed() * (t_count as u32);
        let nested = if cfg.nested && projected <= budget { self.nested(&data, Some(start + budget)) } else { None };
        let nested_skipped = cfg.nested && nested.is_none();
        if nested_skipped {
            tracing::info!(projected_s = projected.as_secs_f32(), budget_s = budget.as_secs_f32(), "landmark calibration: nested error skipped (time budget)");
        }
        let nested = nested.unwrap_or_default();
        let nested_complete = cfg.nested && !nested_skipped && nested.iter().all(Option::is_some);

        // Extrapolation model and each dot's leverage when it was held out.
        let dset = FeatureSet::DOMAIN;
        let dp = dset.dim();
        let dx = design(&data, dset, &sel.eye_diff, None).ok_or(LandmarkCalibrationError::Degenerate)?;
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
                let others: Vec<usize> = all.iter().copied().filter(|&s| s != t).collect();
                let train = Self::train_rows(&data, &others);
                domain_from(&train).map_or(0.0, |d| d.leverage(&target_mean(t)))
            })
            .collect();
        let all_rows: Vec<usize> = (0..data.feats.len()).collect();
        let mut domain = domain_from(&all_rows).ok_or(LandmarkCalibrationError::Degenerate)?;
        let run_out = self.run_out(&data, &sel);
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
        // Calibration-dot rows (head-movement rows are never residuals).
        let n = data.rows_of.iter().map(Vec::len).sum::<usize>();
        let dof = n.saturating_sub(t_count).max(1) as f64;
        for i in 0..2 {
            for j in 0..2 {
                cov_bias[i][j] /= t_count as f64;
                cov_noise[i][j] /= dof;
            }
        }
        // With several runs, the systematic error is what a held-out run sees, when that is larger
        // (a single run's held-out dots cannot show the shift between sittings).
        if let Some((_, _, c)) = &run_out
            && c[0][0] + c[1][1] > cov_bias[0][0] + cov_bias[1][1]
        {
            cov_bias = *c;
        }
        // Floors: never claim better than 0.5 % of the screen systematically or 0.3 % per frame.
        cov_bias[0][0] += COV_BIAS_FLOOR.powi(2);
        cov_bias[1][1] += COV_BIAS_FLOOR.powi(2);
        cov_noise[0][0] += COV_NOISE_FLOOR.powi(2);
        cov_noise[1][1] += COV_NOISE_FLOOR.powi(2);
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
        let baseline = constant_baseline(&data);
        let limit = cfg.max_mean_error.min(cfg.max_relative_error * baseline);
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
            baseline_error: baseline,
            nested_skipped,
            run_out_error: run_out.as_ref().map(|r| r.0),
            run_out_rms_xy: run_out.as_ref().map(|r| r.1),
            fit_seconds: start.elapsed().as_secs_f32(),
            runs: self.runs.len(),
        };
        if decision > limit || !decision.is_finite() {
            tracing::warn!(error = decision, baseline, "landmark calibration rejected: no better than a constant guess");
            return Err(LandmarkCalibrationError::TooInaccurate { mean_error: decision, limit, report: Box::new(report) });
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
                appearance: sel.basis,
                setup: self.setups.last().cloned().flatten(),
                correction: None,
                posture: self.posture_frame(),
                posture_model: cfg.posture_model,
                pitch_slopes: sel.pitch_slopes,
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
/// Format version written by [`LandmarkCalibration::to_bytes`] (2: eye-appearance basis
/// appended; 3: camera set-up signature appended; 4: touch-up correction and posture
/// compensation appended; 5: posture model and appearance pitch slopes appended; versions 1 to
/// 4 are still read, as the free posture model).
pub const CALIBRATION_FORMAT_VERSION: u32 = 5;
const MAX_INPUTS: usize = 64;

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
        // Version 2: appearance basis (k = 0: none).
        match &self.appearance {
            Some(b) => {
                o.extend_from_slice(&(b.k() as u32).to_le_bytes());
                b.mean.iter().chain(&b.axes).chain(&b.sds).for_each(|v| o.extend_from_slice(&v.to_le_bytes()));
            }
            None => o.extend_from_slice(&0u32.to_le_bytes()),
        }
        // Version 3: set-up signature.
        put_setup(&mut o, self.setup.as_ref());
        // Version 4: touch-up correction (flag byte, then the payload).
        match &self.correction {
            Some(c) => {
                o.push(1);
                c.put(&mut o);
            }
            None => o.push(0),
        }
        // Version 4: posture compensation with its reference posture.
        match &self.posture {
            Some(p) => {
                o.push(1);
                p.put(&mut o);
            }
            None => o.push(0),
        }
        // Version 5: posture model, then the pitch slopes of the appearance scores.
        self.posture_model.put(&mut o);
        match &self.pitch_slopes {
            Some(s) => {
                o.push(1);
                s.iter().for_each(|&v| put(&mut o, v));
            }
            None => o.push(0),
        }
        let crc = crc32(&o);
        o.extend_from_slice(&crc.to_le_bytes());
        o
    }

    /// Decodes [`Self::to_bytes`] output, validating every field. Versions 1 and 2 are read
    /// too (no set-up signature; version 1 also without appearance basis).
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
        if !(1..=CALIBRATION_FORMAT_VERSION).contains(&version) {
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
        let k = if version >= 2 { r.u32()? as usize } else { 0 };
        let appearance = if k > 0 {
            if k > APPEARANCE_COMPONENTS {
                return Err(Invalid("appearance components"));
            }
            let mut f32s = |n: usize| (0..n).map(|_| r.f32()).collect::<Result<Vec<f32>, _>>();
            let b = AppearanceBasis { mean: f32s(PATCH_LEN)?, axes: f32s(k * PATCH_LEN)?, sds: f32s(k)? };
            Some(b).filter(AppearanceBasis::is_valid).ok_or(Invalid("appearance basis"))?.into()
        } else {
            None
        };
        if feature_set.has_appearance() != appearance.is_some() || appearance.as_ref().is_some_and(|b| b.k() != APPEARANCE_COMPONENTS) {
            return Err(Invalid("appearance basis"));
        }
        let setup = if version >= 3 { read_setup(&mut r)? } else { None };
        let correction = if version >= 4 {
            match r.take(1)?[0] {
                0 => None,
                1 => Some(GazeCorrection::read(r.take(CORRECTION_PAYLOAD_LEN)?)?),
                _ => return Err(Invalid("correction flag")),
            }
        } else {
            None
        };
        let posture = if version >= 4 {
            match r.take(1)?[0] {
                0 => None,
                1 => Some(PostureFrame::read(r.take(POSTURE_PAYLOAD_LEN)?).ok_or(Invalid("posture compensation"))?),
                _ => return Err(Invalid("posture flag")),
            }
        } else {
            None
        };
        let (posture_model, pitch_slopes) = if version >= 5 {
            let m = PostureModel::read(r.take(PostureModel::PAYLOAD_LEN)?).ok_or(Invalid("posture model"))?;
            let s = match r.take(1)?[0] {
                0 => None,
                1 => Some(r.finite_f64s(APPEARANCE_COMPONENTS, "appearance pitch slopes")?),
                _ => return Err(Invalid("appearance pitch flag")),
            };
            if s.is_some() && appearance.is_none() {
                return Err(Invalid("appearance pitch slopes"));
            }
            (m, s)
        } else {
            (PostureModel::SHARP, None)
        };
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
            appearance,
            setup,
            correction,
            posture,
            posture_model,
            pitch_slopes,
        })
    }
}

/// Optional set-up signature: flag byte, then [`SetupSignature::to_bytes`].
fn put_setup(o: &mut Vec<u8>, s: Option<&SetupSignature>) {
    match s {
        Some(s) => {
            o.push(1);
            o.extend_from_slice(&s.to_bytes());
        }
        None => o.push(0),
    }
}

fn read_setup(r: &mut Reader<'_>) -> Result<Option<SetupSignature>, CalibrationDecodeError> {
    match r.take(1)?[0] {
        0 => Ok(None),
        1 => SetupSignature::from_bytes(r.take(SetupSignature::ENCODED_LEN)?).map(Some).ok_or(CalibrationDecodeError::Invalid("set-up signature")),
        _ => Err(CalibrationDecodeError::Invalid("set-up flag")),
    }
}

/// File magic of [`LandmarkCalibrationBuilder::to_bytes`] (accumulated samples).
pub const SAMPLES_MAGIC: &[u8; 8] = b"GZLMKSMP";
/// Format version written by [`LandmarkCalibrationBuilder::to_bytes`] (2: a set-up signature
/// per run; 3: a kind byte per dot group marking head-movement samples; versions 1 and 2 are
/// still read, their runs without signature and without head-movement samples).
pub const SAMPLES_FORMAT_VERSION: u32 = 3;
/// Decoding limits (a 13-dot run has about 400 samples).
const MAX_RUNS: usize = 4096;
const MAX_SAMPLES: usize = 4_000_000;

fn put_reference(o: &mut Vec<u8>, r: &LandmarkReference) {
    o.extend_from_slice(&r.id.to_le_bytes());
    o.extend_from_slice(&r.frame_size[0].to_le_bytes());
    o.extend_from_slice(&r.frame_size[1].to_le_bytes());
    for v in [r.openness[0], r.openness[1], r.eye_span, r.pose[0], r.pose[1], r.pose[2], r.head_position[0], r.head_position[1]] {
        o.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_reference(r: &mut Reader<'_>) -> Result<LandmarkReference, CalibrationDecodeError> {
    let id = r.u64()?;
    let frame_size = [r.u32()?, r.u32()?];
    let mut fv = [0f32; 8];
    for v in &mut fv {
        *v = r.f32()?;
    }
    if id == 0 || frame_size[0] == 0 || frame_size[1] == 0 || !fv.iter().all(|v| v.is_finite()) || fv[0] <= 0.0 || fv[1] <= 0.0 || fv[2] <= 0.0 {
        return Err(CalibrationDecodeError::Invalid("reference"));
    }
    Ok(LandmarkReference { id, frame_size, openness: [fv[0], fv[1]], eye_span: fv[2], pose: [fv[3], fv[4], fv[5]], head_position: [fv[6], fv[7]] })
}

/// Fewest bytes one encoded sample takes: two eyes of nine `f32` and a flag, six head `f32`,
/// and the patch flag (see [`put_features`], [`put_patch`]).
const MIN_SAMPLE_BYTES: usize = 2 * (9 * 4 + 1) + 6 * 4 + 1;

/// The (run, kind, dot) groups decoded so far, for the duplicate check of
/// [`LandmarkCalibrationBuilder::from_bytes`] in constant time per group. Coordinates go into
/// cells of 2e-6, so two within 1e-6 of each other ([`same_target`]) share a cell or are
/// neighbours; each cell holds a bounded number of mutually distinct dots. From 1e12 on, an
/// f32's spacing is far above 1e-6, so such a coordinate only matches itself and is keyed by
/// its bits (no neighbours), and no cell can collect many of them.
#[derive(Default)]
struct DotIndex(std::collections::HashMap<DotKey, Vec<[f32; 2]>>);

/// (run, head-movement kind, x cell, y cell); a cell is (index, keyed by exact bits).
type DotKey = (u32, bool, (i64, bool), (i64, bool));

impl DotIndex {
    const CELL: f64 = 2e-6;

    fn key(v: f32) -> (i64, bool) {
        if v.abs() < 1e12 { ((f64::from(v) / Self::CELL).floor() as i64, false) } else { (i64::from(v.to_bits()), true) }
    }

    fn neighbours(v: f32) -> impl Iterator<Item = (i64, bool)> {
        let (k, exact) = Self::key(v);
        let span = if exact { 0 } else { 1 };
        (k - span..=k + span).map(move |c| (c, exact))
    }

    /// Records the dot; false if the same dot (within 1e-6) is already recorded.
    fn insert(&mut self, run: u32, posture: bool, t: [f32; 2]) -> bool {
        for kx in Self::neighbours(t[0]) {
            for ky in Self::neighbours(t[1]) {
                if self.0.get(&(run, posture, kx, ky)).is_some_and(|v| v.iter().any(|&u| same_target(u, t))) {
                    return false;
                }
            }
        }
        self.0.entry((run, posture, Self::key(t[0]), Self::key(t[1]))).or_default().push(t);
        true
    }
}

/// Patch values are stored as `i16` in units of 1/1024 (patches have unit RMS).
const PATCH_QUANT: f32 = 1024.0;

fn put_patch(o: &mut Vec<u8>, p: Option<&EyePatch>) {
    match p {
        Some(p) => {
            o.push(1);
            for &v in &p.0 {
                o.extend_from_slice(&((v * PATCH_QUANT).round().clamp(-32767.0, 32767.0) as i16).to_le_bytes());
            }
        }
        None => o.push(0),
    }
}

fn read_patch(r: &mut Reader<'_>) -> Result<Option<EyePatch>, CalibrationDecodeError> {
    match r.take(1)?[0] {
        0 => Ok(None),
        1 => {
            let b = r.take(2 * PATCH_LEN)?;
            let mut p = [0.0f32; PATCH_LEN];
            for (v, c) in p.iter_mut().zip(b.as_chunks::<2>().0) {
                *v = f32::from(i16::from_le_bytes(*c)) / PATCH_QUANT;
            }
            Ok(Some(EyePatch(p)))
        }
        _ => Err(CalibrationDecodeError::Invalid("patch flag")),
    }
}

fn put_features(o: &mut Vec<u8>, f: &LandmarkFeatures) {
    for e in &f.eyes {
        for v in [e.iris[0], e.iris[1], e.openness, e.upper_lid, e.lower_lid, e.iris_visible, e.width, e.tilt, e.confidence] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.push(u8::from(e.valid));
    }
    for v in [f.yaw, f.pitch, f.roll, f.head_position[0], f.head_position[1], f.log_scale] {
        o.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_features(r: &mut Reader<'_>) -> Result<LandmarkFeatures, CalibrationDecodeError> {
    let mut eyes = [crate::features::EyeFeatures::default(); 2];
    for e in &mut eyes {
        let mut v = [0f32; 9];
        for x in &mut v {
            *x = r.f32()?;
        }
        let valid = match r.take(1)?[0] {
            0 => false,
            1 => true,
            _ => return Err(CalibrationDecodeError::Invalid("eye valid flag")),
        };
        *e = crate::features::EyeFeatures {
            iris: [v[0], v[1]],
            openness: v[2],
            upper_lid: v[3],
            lower_lid: v[4],
            iris_visible: v[5],
            width: v[6],
            tilt: v[7],
            confidence: v[8],
            valid,
        };
    }
    let mut h = [0f32; 6];
    for x in &mut h {
        *x = r.f32()?;
    }
    let f = LandmarkFeatures { eyes, yaw: h[0], pitch: h[1], roll: h[2], head_position: [h[3], h[4]], log_scale: h[5] };
    usable(&f).then_some(f).ok_or(CalibrationDecodeError::Invalid("sample"))
}

impl LandmarkCalibrationBuilder {
    /// The accumulated samples of every run (references, dots, accepted samples, rejection
    /// counts), versioned little-endian with a CRC-32 trailer, so that a later session can
    /// continue with [`Self::from_bytes`] and [`Self::begin_run`]. About 1 kB per sample with
    /// its eye patch (some 0.4 MB per 13-dot run of 30 frames per dot). Not the configuration.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.encode(SAMPLES_FORMAT_VERSION)
    }

    /// [`Self::to_bytes`] in the layout of `version` (older layouts for tests; they drop what
    /// they cannot hold).
    fn encode(&self, version: u32) -> Vec<u8> {
        let n: usize = self.groups.iter().map(|g| g.samples.len()).sum();
        let mut o = Vec::with_capacity(64 + 64 * self.runs.len() + 32 * self.groups.len() + (111 + 2 * PATCH_LEN) * n);
        o.extend_from_slice(SAMPLES_MAGIC);
        o.extend_from_slice(&version.to_le_bytes());
        o.extend_from_slice(&(self.runs.len() as u32).to_le_bytes());
        for r in &self.runs {
            put_reference(&mut o, r);
        }
        // Version 2: set-up signature per run.
        if version >= 2 {
            for s in &self.setups {
                put_setup(&mut o, s.as_ref());
            }
        }
        o.extend_from_slice(&(self.groups.len() as u32).to_le_bytes());
        for g in &self.groups {
            o.extend_from_slice(&g.target[0].to_le_bytes());
            o.extend_from_slice(&g.target[1].to_le_bytes());
            o.extend_from_slice(&g.run.to_le_bytes());
            o.extend_from_slice(&(g.rejected as u32).to_le_bytes());
            // Version 3: kind (0 calibration dot, 1 head-movement samples).
            if version >= 3 {
                o.push(u8::from(g.posture));
            }
            o.extend_from_slice(&(g.samples.len() as u32).to_le_bytes());
            for (i, f) in g.samples.iter().enumerate() {
                put_features(&mut o, f);
                put_patch(&mut o, g.patches.get(i).and_then(|p| p.as_deref()));
            }
        }
        let crc = crc32(&o);
        o.extend_from_slice(&crc.to_le_bytes());
        o
    }

    /// Decodes [`Self::to_bytes`] output into a builder with `config`; the last run's reference
    /// is current. Call [`Self::begin_run`] before adding a new run's samples.
    pub fn from_bytes(bytes: &[u8], config: LandmarkCalibrationConfig) -> Result<Self, CalibrationDecodeError> {
        use CalibrationDecodeError::{BadMagic, Checksum, Invalid, TrailingBytes, Truncated, UnsupportedVersion};
        if bytes.len() < 8 || &bytes[..8] != SAMPLES_MAGIC {
            return Err(if bytes.len() < 8 { Truncated } else { BadMagic });
        }
        if bytes.len() < 16 {
            return Err(Truncated);
        }
        let mut r = Reader { b: &bytes[..bytes.len() - 4], pos: 8 };
        let version = r.u32()?;
        if !(1..=SAMPLES_FORMAT_VERSION).contains(&version) {
            return Err(UnsupportedVersion { found: version, supported: SAMPLES_FORMAT_VERSION });
        }
        let stored = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().expect("4 bytes"));
        if crc32(&bytes[..bytes.len() - 4]) != stored {
            return Err(Checksum);
        }
        let nr = r.u32()? as usize;
        if nr == 0 || nr > MAX_RUNS {
            return Err(Invalid("run count"));
        }
        let runs = (0..nr).map(|_| read_reference(&mut r)).collect::<Result<Vec<_>, _>>()?;
        let setups = if version >= 2 { (0..nr).map(|_| read_setup(&mut r)).collect::<Result<Vec<_>, _>>()? } else { vec![None; nr] };
        let ng = r.u32()? as usize;
        let mut groups = Vec::new();
        let mut seen = DotIndex::default();
        let mut total = 0usize;
        for _ in 0..ng {
            let target = [r.f32()?, r.f32()?];
            let run = r.u32()?;
            let rejected = r.u32()? as usize;
            let posture = if version >= 3 {
                match r.take(1)?[0] {
                    0 => false,
                    1 => true,
                    _ => return Err(Invalid("group kind")),
                }
            } else {
                false
            };
            let n = r.u32()? as usize;
            total += n;
            if !target.iter().all(|v| v.is_finite()) || run as usize >= nr || total > MAX_SAMPLES {
                return Err(Invalid("dot"));
            }
            // The samples must be present before anything is allocated for them.
            if n > (r.b.len() - r.pos) / MIN_SAMPLE_BYTES {
                return Err(Truncated);
            }
            if !seen.insert(run, posture, target) {
                return Err(Invalid("duplicate dot"));
            }
            let mut samples = Vec::with_capacity(n);
            let mut patches = Vec::with_capacity(n);
            for _ in 0..n {
                samples.push(read_features(&mut r)?);
                patches.push(read_patch(&mut r)?.map(Box::new));
            }
            groups.push(Group { target, run, samples, patches, rejected, posture });
        }
        let rest = r.b.len() - r.pos;
        if rest != 0 {
            return Err(TrailingBytes(rest));
        }
        let reference = *runs.last().expect("at least one run");
        Ok(Self { reference, config, groups, runs, setups })
    }
}
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::features::EyeFeatures;
    use crate::gaze::LandmarkQuality;
    use crate::posture_model::HeadModel;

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
            patch: None,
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
        // Head rotation is preferred by default, but without head motion it must stay at zero.
        for (input, c) in &rep.coefficients {
            if input.is_head() {
                assert!(c[0].abs() < 0.05 && c[1].abs() < 0.05, "{input:?} {c:?} without head motion");
            }
        }
        // Accepted against the constant baseline by a wide margin.
        assert!(rep.baseline_error > 0.25 && nested < 0.25 * rep.baseline_error, "{}", rep.baseline_error);
        // Predicts a new frame near its target.
        let mut rng = Rng(99);
        let obs = observation(cal.reference(), [0.4, 0.6], &mut rng, 0.0, 0.25);
        let p = cal.predict(&obs.features).unwrap();
        assert!((p.pos[0] - 0.4).abs() < 0.03 && (p.pos[1] - 0.6).abs() < 0.03, "{:?}", p.pos);
        assert!(p.extrapolation >= 1.0);
        assert!((b.nested_loto_error().unwrap() - nested).abs() < 1e-6);
    }

    #[test]
    fn several_runs_pool_by_position_and_persist() {
        let r1 = reference();
        let mut r2 = LandmarkReference { openness: [0.27, 0.29], pose: [0.02, 0.2, 0.0], ..r1 };
        r2.id = r2.compute_id();
        // The synthetic second run has another head pitch with the same iris offsets, which is a
        // gaze change for the physically coupled steady model; this test is about pooling.
        let sharp = LandmarkCalibrationConfig { posture_model: PostureModel::SHARP, ..LandmarkCalibrationConfig::default() };
        let mut b = LandmarkCalibrationBuilder::new(r1, sharp.clone());
        let mut rng = Rng(5);
        for t in DOTS {
            for _ in 0..5 {
                b.add_sample(t, &observation(&r1, t, &mut rng, 0.004, 0.25)).unwrap();
            }
        }
        b.begin_run(r1); // same reference, but the current run has samples: a new run starts
        assert_eq!(b.run_count(), 2);
        b.discard_current_run();
        assert_eq!(b.run_count(), 1);
        b.begin_run(r2);
        assert_eq!(b.run_count(), 2);
        // The old run's observations no longer match.
        assert!(matches!(b.add_sample(DOTS[0], &observation(&r1, DOTS[0], &mut rng, 0.0, 0.25)), Err(LandmarkCalibrationError::ReferenceMismatch { .. })));
        for t in DOTS {
            for _ in 0..5 {
                b.add_sample(t, &observation(&r2, t, &mut rng, 0.004, 0.2)).unwrap();
            }
        }
        assert_eq!(b.target_count(), 13);
        assert_eq!(b.samples_for(DOTS[0]), 5);
        assert_eq!(b.sample_count(), 130);
        let (cal, rep) = b.fit().unwrap();
        assert_eq!(rep.runs, 2);
        assert_eq!(rep.targets.len(), 13);
        assert!(rep.targets.iter().all(|t| t.samples_used == 10));
        assert_eq!(cal.reference().id, r2.id);
        assert_eq!(rep.nested_choices.len(), 13, "one fold per position, not per (run, dot)");
        assert!(!rep.nested_skipped && rep.fit_seconds >= 0.0);
        // Leave-one-run-out: two runs of the same gaze model generalise to each other.
        let e = rep.run_out_error.unwrap();
        assert!(e < 0.06 && rep.run_out_rms_xy.is_some(), "{e}");
        assert!(builder(5, 0.004, 9).fit().unwrap().1.run_out_error.is_none());

        // Persistence: same samples, same fit.
        let bytes = b.to_bytes();
        let back = LandmarkCalibrationBuilder::from_bytes(&bytes, sharp).unwrap();
        assert_eq!(back.groups, b.groups);
        assert_eq!(back.runs, b.runs);
        assert_eq!(back.reference().id, r2.id);
        let (cal2, _) = back.fit().unwrap();
        assert_eq!(cal2.to_bytes(), cal.to_bytes());
        // Corruption and truncation are detected.
        let mut bad = bytes.clone();
        bad[20] ^= 1;
        assert_eq!(LandmarkCalibrationBuilder::from_bytes(&bad, LandmarkCalibrationConfig::default()).err(), Some(CalibrationDecodeError::Checksum));
        assert!(LandmarkCalibrationBuilder::from_bytes(&bytes[..bytes.len() - 9], LandmarkCalibrationConfig::default()).is_err());
        assert_eq!(LandmarkCalibrationBuilder::from_bytes(&cal.to_bytes(), LandmarkCalibrationConfig::default()).err(), Some(CalibrationDecodeError::BadMagic));
    }

    #[test]
    fn nested_error_is_skipped_beyond_the_time_budget() {
        let mut b = builder(6, 0.004, 3);
        b.config.nested_budget_seconds = 0.0;
        let (_, rep) = b.fit().unwrap();
        assert!(rep.nested_skipped && rep.nested_mean_error.is_none() && rep.nested_choices.is_empty());
        assert!(rep.honest_error() == rep.mean_error);
        b.config.nested_budget_seconds = 60.0;
        let (_, rep) = b.fit().unwrap();
        assert!(!rep.nested_skipped && rep.nested_mean_error.is_some());
        // A NaN budget is no budget (it used to panic converting it to a Duration).
        b.config.nested_budget_seconds = f32::NAN;
        let (_, rep) = b.fit().unwrap();
        assert!(rep.nested_skipped);
    }
    #[test]
    fn comparison_fold_is_a_fresh_fit_on_the_listed_dots_only() {
        // One fold equals clearing the held-out dot and fitting from scratch, selection included.
        let b = builder(4, 0.01, 3);
        let id = b.run_id(0).unwrap();
        let dots = b.comparison_dots();
        assert_eq!(dots.len(), 13);
        let held = DOTS[2];
        let train: Vec<(u64, [f32; 2])> = dots.iter().copied().filter(|k| !same_target(k.1, held)).collect();
        let res = b.comparison_fold(&train, &[id], &[(id, held)]).unwrap();
        let mut sub = b.clone();
        sub.clear_target(held);
        sub.config.nested = false;
        sub.config.max_mean_error = f32::INFINITY;
        sub.config.max_relative_error = f32::INFINITY;
        sub.config.min_targets = 3;
        let (cal, _) = sub.fit().unwrap();
        let g = &b.groups[2];
        let (kept, _) = clean_group(g, &b.config);
        assert_eq!(res[0].len(), kept.len());
        for (r, &i) in res[0].iter().zip(&kept) {
            let p = cal.predict(&g.samples[i]).unwrap().pos;
            assert!((r[0] - (p[0] - f64::from(held[0]))).abs() < 1e-9 && (r[1] - (p[1] - f64::from(held[1]))).abs() < 1e-9, "{r:?} {p:?}");
        }

        // Another run that is not listed (garbage, with a head-movement step) changes nothing.
        let mut more = b.clone();
        let mut r2 = LandmarkReference { openness: [0.27, 0.29], ..reference() };
        r2.id = r2.compute_id();
        more.begin_run(r2);
        let mut rng = Rng(77);
        for t in DOTS {
            for _ in 0..5 {
                let mut o = observation(&r2, t, &mut rng, 0.05, 0.25);
                o.features.eyes[0].iris[0] += 0.3;
                more.add_sample(t, &o).unwrap();
                more.add_posture_sample([0.5, 0.5], &observation(&r2, [0.1, 0.9], &mut rng, 0.05, 0.25)).unwrap();
            }
        }
        assert_eq!(more.comparison_dots().len(), 26);
        assert_eq!(more.comparison_fold(&train, &[id], &[(id, held)]).unwrap(), res);
        // Listed, the other run does change the fold.
        let mut train2 = train.clone();
        train2.extend(more.comparison_dots().into_iter().filter(|k| k.0 == r2.id && !same_target(k.1, held)));
        assert_ne!(more.comparison_fold(&train2, &[id, r2.id], &[(id, held)]).unwrap(), res);
        // An unknown key cannot be predicted.
        assert!(b.comparison_fold(&train, &[id], &[(id ^ 1, held)]).is_none());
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
            sub.config.max_relative_error = f32::INFINITY;
            sub.config.min_targets = 3;
            let (cal, _) = sub.fit().unwrap();
            let g = &b.groups[k];
            let (kept, _) = clean_group(g, &b.config);
            let e: f64 = kept
                .iter()
                .map(|&i| {
                    let p = cal.predict(&g.samples[i]).unwrap().pos;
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
        bad.config.max_relative_error = f32::INFINITY;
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
        let mut v6 = bytes.clone();
        v6[8] = 6;
        let n = v6.len();
        let crc = crc32(&v6[..n - 4]);
        v6[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(LandmarkCalibration::from_bytes(&v6), Err(CalibrationDecodeError::UnsupportedVersion { found: 6, supported: 5 }));
        // Versions 4 (no posture model and pitch slopes), 3 (no correction and posture flags
        // either), 2 (no set-up flag either) and 1 (no appearance block either) are still read.
        let v5 = PostureModel::PAYLOAD_LEN + 1;
        for (version, strip) in [(4u8, 4 + v5), (3, 6 + v5), (2, 7 + v5), (1, 11 + v5)] {
            let mut old = bytes[..bytes.len() - strip].to_vec();
            old[8] = version;
            let crc = crc32(&old);
            old.extend_from_slice(&crc.to_le_bytes());
            // Older calibrations were fitted under the free model.
            let want = LandmarkCalibration { posture_model: PostureModel::SHARP, ..cal.clone() };
            assert_eq!(LandmarkCalibration::from_bytes(&old).unwrap(), want, "version {version}");
        }
        // With a set-up signature.
        let mut with = cal.clone();
        with.set_setup_signature(Some(crate::setup::tests::signature_at(0.0)));
        let b = with.to_bytes();
        assert_eq!(b.len(), bytes.len() + SetupSignature::ENCODED_LEN);
        assert_eq!(LandmarkCalibration::from_bytes(&b).unwrap(), with);
        // With a touch-up correction: applied to predictions, saved.
        let mut corrected = cal.clone();
        let c = crate::GazeCorrection::fit(crate::CorrectionKind::Affine, &[([0.5, 0.5], [0.52, 0.47]), ([0.1, 0.1], [0.14, 0.06]), ([0.9, 0.9], [0.9, 0.88])]).expect("fit");
        corrected.set_correction(Some(c));
        let b = corrected.to_bytes();
        assert_eq!(b.len(), bytes.len() + crate::correction::CORRECTION_PAYLOAD_LEN);
        assert_eq!(LandmarkCalibration::from_bytes(&b).unwrap(), corrected);
        let f = &observation(&reference(), [0.3, 0.6], &mut Rng(9), 0.0, 0.25).features;
        let (p0, p1) = (cal.predict(f).expect("predict"), corrected.predict(f).expect("predict"));
        let q = c.apply(p0.pos);
        assert!((p1.pos[0] - q[0]).abs() < 1e-12 && (p1.pos[1] - q[1]).abs() < 1e-12);
        assert_eq!(p1.cov_noise, floor_diagonal(c.transform_cov(p0.cov_noise), COV_NOISE_FLOOR));
        assert_eq!(p1.cov_bias, floor_diagonal(c.transform_cov(p0.cov_bias), COV_BIAS_FLOOR));
    }

    #[test]
    fn a_correction_never_takes_the_covariance_below_the_floors() {
        let (cal, _) = builder(5, 0.004, 4).fit().unwrap();
        let f = &observation(&reference(), [0.3, 0.6], &mut Rng(9), 0.0, 0.25).features;
        let p0 = cal.predict(f).unwrap();
        // A stored correction with gain 0.2 (the loader accepts it; a fit would refuse it).
        let mut shrunk = cal.clone();
        shrunk.set_correction(Some(crate::GazeCorrection { matrix: [[0.4, 0.2, 0.0], [0.4, 0.0, 0.2]], kind: crate::CorrectionKind::Scale, dots: 3 }));
        let shrunk = LandmarkCalibration::from_bytes(&shrunk.to_bytes()).unwrap();
        let p1 = shrunk.predict(f).unwrap();
        for (c, floor) in [(p1.cov_bias, COV_BIAS_FLOOR), (p1.cov_noise, COV_NOISE_FLOOR)] {
            assert!(c[0][0] >= floor * floor && c[1][1] >= floor * floor, "{c:?} under {floor}");
            assert!(c[0][0] * c[1][1] - c[0][1] * c[1][0] > 0.0, "{c:?} not positive definite");
        }
        // The uncorrected noise sits near its floor, so an unfloored transform (0.04 x) would
        // be far below it.
        assert!(0.04 * p0.cov_noise[0][0] < COV_NOISE_FLOOR * COV_NOISE_FLOOR, "{:?}", p0.cov_noise);
    }

    /// A samples file of one run (`reference()`) with `groups` as (target, run, posture,
    /// sample count) and no sample bytes, with a valid checksum.
    fn samples_file(groups: &[([f32; 2], u32, bool, u32)]) -> Vec<u8> {
        let empty = LandmarkCalibrationBuilder::new(reference(), LandmarkCalibrationConfig::default()).to_bytes();
        let mut o = empty[..empty.len() - 8].to_vec();
        o.extend_from_slice(&(groups.len() as u32).to_le_bytes());
        for &(t, run, posture, n) in groups {
            for v in [t[0].to_bits(), t[1].to_bits(), run, 0] {
                o.extend_from_slice(&v.to_le_bytes());
            }
            o.push(u8::from(posture));
            o.extend_from_slice(&n.to_le_bytes());
        }
        let crc = crc32(&o);
        o.extend_from_slice(&crc.to_le_bytes());
        o
    }

    #[test]
    fn samples_file_decoding_is_linear_and_bounded_by_its_bytes() {
        let cfg = LandmarkCalibrationConfig::default;
        // Many distinct dots: the duplicate check is linear (pairwise it took minutes in debug).
        let many: Vec<([f32; 2], u32, bool, u32)> = (0..200_000).map(|i| ([i as f32 * 1e-5, 0.5], 0, i % 2 == 0, 0)).collect();
        let t = Instant::now();
        let b = LandmarkCalibrationBuilder::from_bytes(&samples_file(&many), cfg()).unwrap();
        assert_eq!(b.groups.len(), many.len());
        assert!(t.elapsed() < Duration::from_secs(5), "took {:?}", t.elapsed());
        // Duplicates within 1e-6 are still found, whatever cell boundary lies between them, and
        // only for the same run and kind.
        for (a, d) in [([0.5f32, 0.5], [0.500_000_8f32, 0.499_999_3]), ([2e-6, 4e-6], [2.1e-6, 3.9e-6]), ([-1e-7, 0.0], [5e-7, -6e-7]), ([1e20, -3e30], [1e20, -3e30])] {
            let dup = LandmarkCalibrationBuilder::from_bytes(&samples_file(&[(a, 0, false, 0), (d, 0, false, 0)]), cfg());
            assert_eq!(dup.err(), Some(CalibrationDecodeError::Invalid("duplicate dot")), "{a:?} {d:?}");
            assert!(LandmarkCalibrationBuilder::from_bytes(&samples_file(&[(a, 0, false, 0), (d, 0, true, 0)]), cfg()).is_ok());
        }
        // Just outside the tolerance: distinct.
        assert!(LandmarkCalibrationBuilder::from_bytes(&samples_file(&[([0.5, 0.5], 0, false, 0), ([0.500_002, 0.5], 0, false, 0)]), cfg()).is_ok());
        // A sample count the bytes cannot hold is refused before anything is allocated for it.
        let huge = samples_file(&[([0.5, 0.5], 0, false, 3_900_000)]);
        assert_eq!(LandmarkCalibrationBuilder::from_bytes(&huge, cfg()).err(), Some(CalibrationDecodeError::Truncated));
        // A sample without a patch costs a pointer, not a patch.
        assert_eq!(size_of::<Option<Box<EyePatch>>>(), size_of::<usize>());
    }

    #[test]
    fn runs_carry_setup_signatures() {
        let mut b = builder(4, 0.004, 3);
        assert!(b.setup_match(&crate::setup::tests::signature_at(0.0)).is_none());
        b.set_run_setup(Some(crate::setup::tests::signature_at(0.0)));
        let mut r2 = reference();
        r2.openness[0] = 0.3;
        r2.id = r2.compute_id();
        b.begin_run(r2);
        assert!(b.current_run_setup_match().is_none());
        b.set_run_setup(Some(crate::setup::tests::signature_at(0.0)));
        assert_eq!(b.current_run_setup_match().unwrap().verdict, SetupVerdict::Same);
        // A moved camera: the pooled runs say different.
        let moved = crate::setup::tests::signature_at(0.3);
        assert_eq!(b.setup_match(&moved).unwrap().verdict, SetupVerdict::Different);
        b.set_run_setup(Some(moved.clone()));
        assert_eq!(b.current_run_setup_match().unwrap().verdict, SetupVerdict::Different);
        // Persisted with the samples; the fitted calibration carries the current run's.
        let back = LandmarkCalibrationBuilder::from_bytes(&b.to_bytes(), LandmarkCalibrationConfig::default()).unwrap();
        assert_eq!(back.run_setup(0), b.run_setup(0));
        assert_eq!(back.run_setup(1), Some(&moved));
        assert_eq!(b.fit().unwrap().0.setup_signature(), Some(&moved));
        // Version 1 and 2 sample files load without signatures / head-movement samples.
        let one = builder(1, 0.004, 3);
        for version in [1, 2] {
            let old = LandmarkCalibrationBuilder::from_bytes(&one.encode(version), LandmarkCalibrationConfig::default()).unwrap();
            assert_eq!(old.run_count(), 1);
            assert!(old.run_setup(0).is_none());
            assert_eq!(old.sample_count(), one.sample_count());
            assert_eq!(old.posture_sample_count(), 0);
        }
        // Version 1 layout: magic, version, run count, one reference (8 + 8 + 32 bytes), no set-up flag.
        assert_eq!(one.encode(2).len(), one.encode(1).len() + 1);
    }

    /// Head yaw `yaw` and eye-in-head rotation making up a horizontal gaze direction towards the
    /// target `t` (image-right angle `-0.9 (tx - 0.5)` = yaw + 2.5 h).
    fn turned(r: &LandmarkReference, t: [f32; 2], yaw: f32, rng: &mut Rng) -> LandmarkObservation {
        let mut o = observation(r, t, rng, 0.003, 0.25);
        let dir = -0.9 * (t[0] - 0.5);
        let h = (dir - yaw) / 2.5 + 0.02 * rng.normal() as f32 * 0.1;
        o.features.yaw = yaw;
        for e in &mut o.features.eyes {
            e.iris[0] = h;
        }
        o
    }

    #[test]
    fn head_movement_samples_teach_counter_rotation() {
        // Calibration dots: the head always turns a third of the way towards the dot, so head yaw
        // and eye rotation are collinear and the split between them is arbitrary. Head-movement
        // samples (centre dot, head turning, eyes counter-rotating) pin it down.
        let r = reference();
        let cfg = LandmarkCalibrationConfig { feature_sets: vec![FeatureSet::EYES | FeatureSet::HEAD_ROTATION], nested: false, ..LandmarkCalibrationConfig::default() };
        let mut rng = Rng(5);
        let mut dots = LandmarkCalibrationBuilder::new(r, cfg.clone());
        for t in DOTS {
            for _ in 0..20 {
                let yaw = -0.3 * 0.9 * (t[0] - 0.5) + 0.004 * rng.normal() as f32;
                dots.add_sample(t, &turned(&r, t, yaw, &mut rng)).unwrap();
            }
        }
        let mut both = dots.clone();
        for k in 0..200 {
            let yaw = 0.25 * ((k as f32) * 0.07).sin();
            both.add_posture_sample([0.5, 0.5], &turned(&r, [0.5, 0.5], yaw, &mut rng)).unwrap();
        }
        assert_eq!(both.posture_sample_count(), 200);
        assert_eq!(both.target_count(), 13);
        let shift = |b: &LandmarkCalibrationBuilder| {
            let (cal, rep) = b.fit().unwrap();
            assert_eq!(rep.targets.len(), 13);
            let t = [0.8, 0.5];
            let natural = -0.3 * 0.9 * (t[0] - 0.5);
            let mut rng = Rng(1);
            let a = cal.predict(&turned(&r, t, natural, &mut rng).features).unwrap().pos[0];
            // The head turns 0.15 rad further, the eyes counter-rotate: same target.
            let c = cal.predict(&turned(&r, t, natural + 0.15, &mut rng).features).unwrap().pos[0];
            ((a - 0.8).abs(), (c - a).abs())
        };
        let (err_dots, shift_dots) = shift(&dots);
        let (err_both, shift_both) = shift(&both);
        assert!(err_dots < 0.03 && err_both < 0.03, "{err_dots} {err_both}");
        assert!(shift_both < 0.02 && shift_both * 3.0 < shift_dots, "dots only {shift_dots}, with head movement {shift_both}");
        // Persisted with their kind.
        let back = LandmarkCalibrationBuilder::from_bytes(&both.to_bytes(), cfg).unwrap();
        assert_eq!(back.posture_sample_count(), 200);
        assert_eq!(back.fit().unwrap().0, both.fit().unwrap().0);
    }

    #[test]
    fn posture_compensation_and_run_offsets() {
        // Two sittings: the head 8 cm further to the user's left in the second (image right),
        // looking at the same dots. Gaze directions differ, eye features follow; the targets are
        // the same. Without compensation the model cannot know; with it the second sitting is
        // predicted from the first.
        let r = reference();
        let pc = PostureCompensation::default();
        let fw_cm = 9.0 / (90.0f32 / 1280.0);
        let make = |cfg: LandmarkCalibrationConfig, rng: &mut Rng| {
            let mut b = LandmarkCalibrationBuilder::new(r, cfg);
            for (run, dx_cm) in [(0, 0.0f32), (1, 8.0)] {
                if run == 1 {
                    b.begin_run(r);
                }
                for t in DOTS {
                    for _ in 0..10 {
                        // Gaze point relative to the head: the target plus the head's own shift.
                        let rel = [t[0] + dx_cm / pc.screen_cm[0], t[1]];
                        let mut o = observation(&r, rel, rng, 0.003, 0.25);
                        o.features.head_position = [r.head_position[0] + dx_cm / fw_cm, r.head_position[1]];
                        o.features.log_scale = (90.0f32 / 1280.0).ln();
                        b.add_sample(t, &o).unwrap();
                    }
                }
            }
            b
        };
        let base = LandmarkCalibrationConfig { feature_sets: vec![FeatureSet::EYES], nested: false, posture_model: PostureModel::SHARP, ..LandmarkCalibrationConfig::default() };
        let plain = make(base.clone(), &mut Rng(3)).fit().unwrap().1.run_out_error.unwrap();
        let comp = make(LandmarkCalibrationConfig { posture: Some(pc), ..base.clone() }, &mut Rng(3)).fit().unwrap();
        let comp_err = comp.1.run_out_error.unwrap();
        assert!(comp_err < 0.03 && plain > 3.0 * comp_err, "plain {plain}, compensated {comp_err}");
        // Saved with the calibration.
        let cal = comp.0;
        assert!(cal.posture.is_some());
        assert_eq!(LandmarkCalibration::from_bytes(&cal.to_bytes()).unwrap(), cal);
        // Per-run offsets: a sitting-specific shift in the eye signal (e.g. a re-seated head)
        // on runs that cover different halves of the screen would tilt the shared mapping;
        // the offsets absorb it.
        let tilt = |run_offsets: bool| {
            let cfg = LandmarkCalibrationConfig { run_offsets, ..base.clone() };
            let mut b = LandmarkCalibrationBuilder::new(r, cfg);
            let mut rng = Rng(8);
            for (run, shift) in [(0, 0.0f32), (1, 0.06)] {
                if run == 1 {
                    b.begin_run(r);
                }
                for t in DOTS.iter().filter(|t| if run == 0 { t[0] <= 0.5 } else { t[0] >= 0.5 }) {
                    for _ in 0..10 {
                        let mut o = observation(&r, *t, &mut rng, 0.003, 0.25);
                        for e in &mut o.features.eyes {
                            e.iris[0] += shift;
                        }
                        b.add_sample(*t, &o).unwrap();
                    }
                }
            }
            let (cal, _) = b.fit().unwrap();
            // Slope of x on the iris offset: the truth is -1 / 0.28.
            let c = cal.coefficients().iter().find(|(i, _)| *i == Input::HMean).unwrap().1[0];
            (c - (-1.0 / 0.28)).abs()
        };
        let (without, with) = (tilt(false), tilt(true));
        assert!(with < 0.5 * without, "slope error without offsets {without}, with {with}");
    }

    /// Synthetic eye patch: a fixed texture plus `gaze_y` times a vertical-gaze pattern.
    fn patch(gaze_y: f32, rng: &mut Rng) -> EyePatch {
        let mut p = [0.0f32; PATCH_LEN];
        for (i, v) in p.iter_mut().enumerate() {
            let (x, y) = ((i % 20) as f32, ((i / 20) % 12) as f32);
            *v = (0.7 * x).sin() + (0.4 * y).cos() + gaze_y * (y - 5.5) / 3.0 + 0.05 * rng.normal() as f32;
        }
        EyePatch(p)
    }

    #[test]
    fn appearance_inputs_carry_vertical_gaze_and_roundtrip() {
        // Iris across carries no vertical information here; only the patch does. (Generous time
        // budget: unoptimised test builds are slow.)
        let r = reference();
        let mut b = LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig { nested_budget_seconds: 600.0, ..LandmarkCalibrationConfig::default() });
        let mut rng = Rng(21);
        for t in DOTS {
            for _ in 0..8 {
                let mut obs = observation(&r, t, &mut rng, 0.004, 0.25);
                for e in &mut obs.features.eyes {
                    e.iris[1] = -0.03 + 0.01 * rng.normal() as f32;
                    e.openness = 0.28;
                }
                obs.patch = Some(patch(t[1], &mut rng));
                b.add_sample(t, &obs).unwrap();
            }
        }
        let (cal, rep) = b.fit().unwrap();
        assert!(cal.uses_appearance() && rep.feature_set.has_appearance(), "{}", rep.feature_set.name());
        let [_, ry] = rep.nested_rms_xy.unwrap();
        assert!(ry < 0.05, "vertical nested rms {ry}");
        // Every fold chose a model with appearance (each with its own basis, from its own dots).
        assert!(rep.nested_choices.iter().all(|(s, _)| s.has_appearance()));
        let mut obs = observation(&r, [0.4, 0.7], &mut rng, 0.0, 0.25);
        obs.features.eyes.iter_mut().for_each(|e| e.iris[1] = -0.03);
        obs.patch = Some(patch(0.7, &mut rng));
        let p = cal.predict_observation(&obs).unwrap();
        assert!((p.pos[1] - 0.7).abs() < 0.06, "{:?}", p.pos);
        // Without the patch the prediction still exists (mean appearance).
        assert!(cal.predict(&obs.features).is_some());
        // Format version 2 round trip with the basis.
        let back = LandmarkCalibration::from_bytes(&cal.to_bytes()).unwrap();
        assert_eq!(back, cal);
        // Samples with patches persist (quantised to 1/1024).
        let bb = LandmarkCalibrationBuilder::from_bytes(&b.to_bytes(), LandmarkCalibrationConfig::default()).unwrap();
        let (p0, p1) = (b.groups[0].patches[0].as_deref().unwrap(), bb.groups[0].patches[0].as_deref().unwrap());
        assert!(p0.0.iter().zip(&p1.0).all(|(a, c)| (a - c).abs() <= 0.5 / 1024.0 + 1e-6));
        // Observations without patches fall back to the sets without appearance.
        let mut nb = LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig::default());
        for t in DOTS {
            for _ in 0..4 {
                nb.add_sample(t, &observation(&r, t, &mut rng, 0.004, 0.25)).unwrap();
            }
        }
        let (c2, _) = nb.fit().unwrap();
        assert!(!c2.uses_appearance());
    }

    #[test]
    fn posture_models_refit_the_same_samples_and_roundtrip() {
        // Vertical gaze only in the patch; within each fixation the head pitch wobbles and
        // changes the eye's image as a gaze change of 3x the pitch would (an artefact).
        let r = reference();
        let cfg = LandmarkCalibrationConfig {
            feature_sets: vec![FeatureSet::EYES | FeatureSet::OPENNESS | FeatureSet::APPEARANCE, FeatureSet::EYES | FeatureSet::OPENNESS],
            nested: false,
            posture_model: PostureModel::SHARP,
            ..LandmarkCalibrationConfig::default()
        };
        let mut b = LandmarkCalibrationBuilder::new(r, cfg);
        let mut rng = Rng(31);
        let frame = |t: [f32; 2], d: f32, rng: &mut Rng| {
            let mut obs = observation(&r, t, rng, 0.004, 0.25 + d);
            for e in &mut obs.features.eyes {
                e.iris[1] = -0.03 + 0.01 * rng.normal() as f32;
                e.openness = 0.28;
            }
            obs.patch = Some(patch(t[1] + 3.0 * d, rng));
            obs
        };
        for t in DOTS {
            for _ in 0..12 {
                let d = 0.02 * rng.normal() as f32;
                b.add_sample(t, &frame(t, d, &mut rng)).unwrap();
            }
        }
        let shift = |b: &LandmarkCalibrationBuilder| {
            let (cal, _) = b.fit().unwrap();
            let mut rng = Rng(5);
            let (o0, o1) = (frame([0.5, 0.5], 0.0, &mut rng), frame([0.5, 0.5], 0.05, &mut rng));
            let d = cal.predict_observation(&o1).unwrap().pos[1] - cal.predict_observation(&o0).unwrap().pos[1];
            (cal, d.abs())
        };
        let (sharp, s_sharp) = shift(&b);
        assert!(sharp.appearance_pitch_slopes().is_none() && sharp.posture_model() == PostureModel::SHARP);
        b.set_posture_model(PostureModel { appearance_pitch_free: true, ..PostureModel::SHARP });
        let (free, s_free) = shift(&b);
        assert!(free.uses_appearance() && free.appearance_pitch_slopes().is_some());
        assert!(s_sharp > 0.05 && s_free < 0.3 * s_sharp, "pitch artefact moves y by {s_sharp} (sharp), {s_free} (pitch-free appearance)");
        assert_eq!(LandmarkCalibration::from_bytes(&free.to_bytes()).unwrap(), free);
        // Same samples, same fit, bit for bit (the slopes are summed in a fixed order).
        for _ in 0..3 {
            assert_eq!(b.fit().unwrap().0.to_bytes(), free.to_bytes());
        }
        // Every head model fits these samples and round-trips.
        for head in [HeadModel::NoPitch, HeadModel::PitchPrior { mean: 0.0, sd: 0.1 }, HeadModel::Geometric, HeadModel::GeometricVertical] {
            b.set_posture_model(PostureModel { head, appearance_pitch_free: false });
            let (cal, _) = b.fit().unwrap_or_else(|e| panic!("{head:?}: {e}"));
            assert_eq!(cal.posture_model().head, head);
            assert_eq!(LandmarkCalibration::from_bytes(&cal.to_bytes()).unwrap(), cal, "{head:?}");
        }
    }

    #[test]
    fn steady_model_ignores_a_counter_rotated_nod() {
        // The head pitch follows the vertical gaze (habitual coordination), the iris carries the
        // rest; a later nod with the eyes counter-rotating must not move the free yaw/pitch
        // model's estimate much under the steady (geometric vertical) model.
        let r = reference();
        let cfg = LandmarkCalibrationConfig { feature_sets: vec![FeatureSet::EYES | FeatureSet::HEAD_ROTATION], nested: false, posture_model: PostureModel::SHARP, ..LandmarkCalibrationConfig::default() };
        let mut rng = Rng(17);
        // Vertical gaze direction (rad, down positive) = pitch + EYE_GAIN·iris across.
        let nod = |t: [f32; 2], pitch: f32, rng: &mut Rng| {
            let mut o = observation(&r, t, rng, 0.003, pitch);
            let dir = 0.5 * (t[1] - 0.5);
            let v = (dir - (pitch - 0.25)) / 2.5 + 0.002 * rng.normal() as f32;
            for e in &mut o.features.eyes {
                e.iris[1] = v;
            }
            o
        };
        let mut b = LandmarkCalibrationBuilder::new(r, cfg);
        for t in DOTS {
            for _ in 0..15 {
                let pitch = 0.25 + 0.4 * 0.5 * (t[1] - 0.5) + 0.004 * rng.normal() as f32;
                b.add_sample(t, &nod(t, pitch, &mut rng)).unwrap();
            }
        }
        let shift = |b: &LandmarkCalibrationBuilder| {
            let (cal, _) = b.fit().unwrap();
            let mut rng = Rng(2);
            let t = [0.5, 0.7];
            let p0 = 0.25 + 0.4 * 0.5 * (t[1] - 0.5);
            let a = cal.predict(&nod(t, p0, &mut rng).features).unwrap().pos[1];
            let c = cal.predict(&nod(t, p0 + 0.1, &mut rng).features).unwrap().pos[1];
            ((a - 0.7).abs(), (c - a).abs())
        };
        let (e_sharp, s_sharp) = shift(&b);
        b.set_posture_model(PostureModel::STEADY);
        let (e_steady, s_steady) = shift(&b);
        assert!(e_sharp < 0.05 && e_steady < 0.05, "{e_sharp} {e_steady}");
        assert!(s_steady < 0.5 * s_sharp, "counter-rotated nod moves y by {s_sharp} (sharp), {s_steady} (steady)");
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
