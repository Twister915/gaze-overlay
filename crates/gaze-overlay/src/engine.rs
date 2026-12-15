//! The tracker seam: everything the [`crate::pipeline::Pipeline`] needs from "a gaze tracker",
//! behind one object-safe trait, [`GazeEngine`], so the classical tracker (gaze-core,
//! [`crate::engine_classical`]) and the face-landmark tracker (gaze-landmarks,
//! [`crate::engine_landmarks`]) are interchangeable.
//!
//! # Division of labour
//!
//! The pipeline keeps everything engine-neutral: the calibration protocol (when a run starts,
//! which dot is open, early failure without eyes, commit/cancel), the saved file and the context
//! it is valid for, face-detection scheduling, confidence gating, status and the preview image.
//! An engine keeps everything specific to its model: its tracker state, its head reference,
//! the samples of the running calibration, and its calibration (which the pipeline only ever
//! handles as the engine's own bytes, [`EngineFit::calibration`]).
//!
//! # Lifecycle of a calibration run, as the pipeline drives it
//!
//! 1. [`GazeEngine::begin_reference_capture`] (run start, and again when the first dot has
//!    settled). Drops the installed calibration and any samples.
//! 2. A later [`GazeEngine::process`] reports [`EngineFrame::reference_captured`]. For gaze-core
//!    that is the head template after `reference_frames` frames; an engine without a template
//!    may report it on the very next frame with a usable face.
//! 3. [`GazeEngine::start_samples`] once, then [`GazeEngine::add_sample`] after every frame
//!    while a dot collects (it uses that frame's measurement).
//! 4. [`GazeEngine::fit`]; the result is installed only later, through
//!    [`GazeEngine::install_calibration`], when the shell accepts it.
//! 5. A run that ends without a new calibration: [`GazeEngine::abandon_run`], then the pipeline
//!    reinstalls the previous calibration (if any).
//!
//! # Choosing the engine
//!
//! [`choose_engine`] applies `[tracking] engine`; [`landmark_loader`] is the single place where
//! the landmark tracker plugs in.

use std::path::{Path, PathBuf};

use gaze_capture::ChromaPlanes;
use gaze_core::{CalibrationError, Quality, TrackingState};
use gaze_types::{FaceBox, GazeEstimate, GrayImage};

use crate::backend::PreviewMarker;
use crate::config::EngineSetting;
use crate::engine_classical::ClassicalEngine;
use crate::pipeline::PipelineConfig;
use crate::recorder::{FeatureRow, LandmarkRow};

/// Which tracker. Recorded in the saved calibration so one never activates for the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EngineKind {
    /// gaze-core: head anchor template, pupil fit, nose parallax.
    #[default]
    Classical,
    /// gaze-landmarks: MediaPipe face mesh through Windows ML.
    Landmarks,
}

impl EngineKind {
    /// Every kind.
    pub const ALL: [Self; 2] = [Self::Classical, Self::Landmarks];

    /// Short name for logs and the preview readout.
    pub fn label(self) -> &'static str {
        match self {
            Self::Classical => "classical",
            Self::Landmarks => "landmarks",
        }
    }

    /// Code in the saved calibration header.
    pub fn code(self) -> u32 {
        match self {
            Self::Classical => 1,
            Self::Landmarks => 2,
        }
    }

    /// Inverse of [`Self::code`].
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.code() == code)
    }
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// One camera frame for an engine: luma, plus the colour planes when the camera was asked for
/// them and the engine takes colour ([`GazeEngine::accepts_color`] and
/// [`crate::pipeline::TRACK_IN_COLOR`]).
#[derive(Debug, Clone, Copy)]
pub struct EngineInput<'a> {
    /// 8-bit luma.
    pub gray: &'a GrayImage,
    /// Half-resolution Cb/Cr planes (4:2:0), raw camera code values.
    pub chroma: Option<&'a ChromaPlanes>,
}

/// What one frame produced, engine-neutral.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EngineFrame {
    /// Tracking state (gaze-landmarks uses the same type; it never reports
    /// `ReferenceNotFound`).
    pub state: TrackingState,
    /// Calibrated, filtered gaze (`None` without a calibration). Not yet confidence-gated.
    pub gaze: Option<GazeEstimate>,
    /// A head-reference capture requested by [`GazeEngine::begin_reference_capture`] completed
    /// on this frame.
    pub reference_captured: bool,
    /// Quality numbers for the session recorder's CSV, in gaze-core's terms. The landmark
    /// engine fills only the engine-neutral ones (openness, validity, blink, confidence); the
    /// recorder leaves the classical-only columns empty for it.
    pub quality: Quality,
    /// The classical tracker's feature values for the recorder, when the frame had a
    /// measurement.
    pub features: Option<FeatureRow>,
    /// The landmark tracker's measurement for the recorder, when the frame had one.
    pub landmarks: Option<LandmarkRow>,
    /// Calibrated, unfiltered gaze.
    pub raw_gaze: Option<[f32; 2]>,
    /// The tracker is failing persistently (e.g. the model keeps erroring): a short message for
    /// an error status. `None` while it works, including through brief hiccups.
    pub failure: Option<String>,
}

/// A successful fit: the engine's own serialised calibration and the numbers for the result
/// card and the log.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineFit {
    /// The engine's calibration bytes (wrapped by [`crate::saved`] with the context).
    pub calibration: Vec<u8>,
    /// Camera frame size the calibration was fitted on.
    pub frame_size: [u32; 2],
    /// The selected model, for the log (e.g. a feature-set name).
    pub model: String,
    /// The selected model's own held-out (leave-one-dot-out) mean error; optimistic.
    pub loto_error: f32,
    /// Median of the per-dot held-out errors.
    pub median_error: f32,
    /// Worst per-dot held-out error.
    pub max_error: f32,
    /// Nested held-out error (honest), when computed.
    pub nested_error: Option<f32>,
    /// Dots that contributed.
    pub dots_used: usize,
    /// Seconds the fit itself took (without the nested error).
    pub fit_seconds: f64,
    /// For an engine that pools calibration runs ([`GazeEngine::keeps_runs`]): what this fit
    /// integrated. `None` for a single-run engine.
    pub pool: Option<PoolOutcome>,
    /// The calibration runs as fitted, for the comparison with the iPhone (landmark tracker
    /// only; `None` otherwise).
    pub comparison: Option<crate::phone::compare::WebcamRuns>,
    /// How much the head moved in the run's head-movement step (`None`: the run had none).
    pub head_movement: Option<HeadMovementCheck>,
}

pub use crate::landmark_pool::HeadMovementCheck;

/// Why [`GazeEngine::finish_touch_up`] produced no correction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TouchUpFailure {
    /// Too few usable frames on the dots (eyes not found, blinks, low confidence).
    TooFewFrames(String),
    /// The dots asked for a correction no plain offset or tilt explains (a large scale change,
    /// a flip): the calibration itself no longer fits, a full calibration is needed.
    Implausible,
    /// The installed calibration changed while the dots were shown (another calibration was
    /// installed or refitted): the correction would land on a calibration it was not fitted for.
    CalibrationChanged,
    /// Anything else (a reason for the log).
    Other(String),
}

impl std::fmt::Display for TouchUpFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooFewFrames(why) => write!(f, "too few usable frames ({why})"),
            Self::Implausible => f.write_str("the dots asked for an implausible correction"),
            Self::CalibrationChanged => f.write_str("the calibration changed while the dots were shown"),
            Self::Other(why) => f.write_str(why),
        }
    }
}

/// A touch-up fitted by [`GazeEngine::finish_touch_up`]: the numbers and the installed
/// calibration's bytes with and without the correction. Nothing is installed yet.
#[derive(Debug, Clone, PartialEq)]
pub struct TouchUpFit {
    /// Mean distance of the dots' median predictions from the dots before the correction
    /// (normalized screen units; the calibration without any earlier correction).
    pub before: f32,
    /// The same after the correction (in-sample, so optimistic).
    pub after: f32,
    /// The calibration's own typical (held-out) error: a correction from a few dots cannot
    /// honestly claim better.
    pub typical: f32,
    /// Dots with enough usable frames.
    pub dots: usize,
    /// The correction's kind, for the log.
    pub kind: String,
    /// The calibration with the new correction.
    pub corrected: Vec<u8>,
    /// The calibration with no correction at all.
    pub uncorrected: Vec<u8>,
}

/// Outcome of [`GazeEngine::refit_pool`].
#[derive(Debug, Clone, PartialEq)]
pub enum PostureRefit {
    /// Nothing to refit (no committed runs).
    Nothing,
    /// The committed runs were refitted: the new calibration (not installed yet).
    Refitted(EngineFit),
    /// The refit failed; the calibration in use stays.
    Failed(FitFailure),
}

/// What a pooled fit integrated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoolOutcome {
    /// Earlier runs the new run was added to (0 for a first run or a fresh start).
    pub earlier: usize,
    /// Runs in the pool once this fit is accepted (`earlier + 1`).
    pub total: usize,
    /// The earlier runs were set aside because the new run evidently comes from another
    /// set-up (camera moved, different seating).
    pub fresh_start: bool,
    /// Leave-one-run-out error of the pooled fit (each run predicted by a calibration fitted on
    /// the others), normalized screen units; `None` for a single run.
    pub run_out_error: Option<f32>,
}

/// Why a fit failed, engine-neutral (both trackers have these four cases), mapped to the
/// user's message by [`crate::messages::fit_failure_text`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FitFailure {
    /// No samples were collected: the head reference never arrived.
    #[error("no calibration samples (no head reference)")]
    NoSamples,
    /// Too few dots gave usable data.
    #[error("only {usable} usable calibration targets, need at least {required}")]
    TooFewTargets {
        /// Dots that passed cleaning.
        usable: usize,
        /// Required number.
        required: usize,
    },
    /// The held-out error is above the limit.
    #[error("calibration too inaccurate: held-out mean error {mean_error:.3} (limit {limit:.3})")]
    TooInaccurate {
        /// The error the decision used.
        mean_error: f32,
        /// The configured limit.
        limit: f32,
    },
    /// No model could be fitted.
    #[error("calibration data are degenerate (no model could be fitted)")]
    Degenerate,
    /// Samples were measured against another head reference.
    #[error("calibration samples belong to another head reference")]
    ReferenceMismatch,
}

impl From<&CalibrationError> for FitFailure {
    fn from(e: &CalibrationError) -> Self {
        match e {
            CalibrationError::TooFewTargets { usable, required } => Self::TooFewTargets { usable: *usable, required: *required },
            CalibrationError::TooInaccurate { mean_error, limit, .. } => Self::TooInaccurate { mean_error: *mean_error, limit: *limit },
            CalibrationError::Degenerate => Self::Degenerate,
            CalibrationError::ReferenceMismatch { .. } => Self::ReferenceMismatch,
        }
    }
}

/// A gaze tracker as the pipeline uses it. See the module docs for the calibration lifecycle.
/// Implementations live on the camera worker thread.
pub trait GazeEngine: Send {
    /// Which tracker this is.
    fn kind(&self) -> EngineKind;

    /// Whether colour frames help ([`EngineInput::chroma`]); the camera is only asked for
    /// colour when this and [`crate::pipeline::TRACK_IN_COLOR`] are both true. Default: no.
    fn accepts_color(&self) -> bool {
        false
    }

    /// The camera (re)opened: forget temporal state; the next frame comes with a face box.
    /// Keeps the reference and calibration.
    fn reset(&mut self);

    /// Changes the temporal smoothing at once (settings window). Default: ignored.
    fn set_temporal(&mut self, temporal: gaze_core::TemporalConfig) {
        let _ = temporal;
    }

    /// The number of runs in a serialized pool ([`Self::pool_bytes`]). Default: not pooling.
    fn pool_len(&self, bytes: &[u8]) -> Option<usize> {
        let _ = bytes;
        None
    }

    /// Whether calibration runs are pooled: each accepted run is added to the earlier ones
    /// (same context), kept with [`Self::pool_bytes`] / [`Self::load_pool`]. Default: no, every
    /// calibration replaces the previous one.
    fn keeps_runs(&self) -> bool {
        false
    }

    /// The committed pool of runs, serialized (`None` when empty or not pooling).
    fn pool_bytes(&self) -> Option<Vec<u8>> {
        None
    }

    /// Replaces the pool with a saved one; the number of runs.
    fn load_pool(&mut self, _bytes: &[u8]) -> Result<usize, String> {
        Err("this tracker keeps no calibration runs".into())
    }

    /// Empties the pool (and drops a fitted run not yet committed).
    fn clear_pool(&mut self) {}

    /// The shell accepted the last successful [`Self::fit`]: the pool becomes what that fit
    /// used (see [`PoolOutcome`]).
    fn commit_run(&mut self) {}

    /// Seconds between OS face detections, given the configured interval (`[tracking]
    /// face_detect_hz`). Asked before every frame; detection also runs at once whenever
    /// tracking is lost. Default: the configured interval.
    fn face_interval(&self, configured: f64) -> f64 {
        configured
    }

    /// Processes one frame captured at `t` (seconds, increasing). `face` is the OS face box
    /// when detection ran on this frame.
    fn process(&mut self, frame: EngineInput<'_>, face: Option<FaceBox>, t: f64) -> EngineFrame;

    /// Preview geometry and readout for the frame last processed. `scale` maps frame pixels to
    /// preview pixels; markers are appended. The readout is one short line (quality numbers,
    /// or what the tracker is waiting for). Only called when a preview frame is due.
    fn preview_overlay(&self, scale: f32, markers: &mut Vec<PreviewMarker>) -> String;

    /// (Re)starts the head-reference capture: drops the installed calibration, the captured
    /// reference and any samples. A later frame reports [`EngineFrame::reference_captured`].
    fn begin_reference_capture(&mut self);

    /// Starts collecting samples against the reference captured on the frame just processed.
    /// False when there is none.
    fn start_samples(&mut self) -> bool;

    /// Adds the measurement of the frame just processed as a sample for the dot at `target`
    /// (normalized screen position). False when that frame had no usable measurement or no
    /// samples are being collected.
    fn add_sample(&mut self, target: [f32; 2]) -> bool;

    /// Whether this engine uses a head-movement step at the end of a run (the user keeps
    /// looking at one dot and moves the head). Default: no.
    fn wants_head_movement(&self) -> bool {
        false
    }

    /// Adds the frame just processed as a head-movement sample: the user looks at `target`
    /// while moving the head. False when it had no usable measurement, no samples are being
    /// collected, or the engine has no such step (the default).
    fn add_head_movement_sample(&mut self, target: [f32; 2]) -> bool {
        let _ = target;
        false
    }

    /// Starts a quick re-centre ("touch-up") of the installed calibration: false when there is
    /// none or the engine cannot (the default).
    fn begin_touch_up(&mut self) -> bool {
        false
    }

    /// Adds the frame just processed for touch-up dot `target`. False when it was not usable.
    fn add_touch_up_sample(&mut self, target: [f32; 2]) -> bool {
        let _ = target;
        false
    }

    /// Fits the touch-up from its samples (which are consumed); installs nothing.
    fn finish_touch_up(&mut self) -> Result<TouchUpFit, TouchUpFailure> {
        Err(TouchUpFailure::Other("this tracker has no quick re-centre".into()))
    }

    /// Drops a touch-up in progress.
    fn cancel_touch_up(&mut self) {}

    /// The camera set-up now against the installed calibration's (refreshed about once a
    /// second while tracking; `None` when either side has no signature). Default: none.
    fn setup_check(&self) -> Option<gaze_landmarks::SetupMatch> {
        None
    }

    /// Switches how later fits treat head pose; true when that changed. Default: the engine
    /// has no such choice.
    fn set_posture_model(&mut self, model: crate::config::PostureModelSetting) -> bool {
        let _ = model;
        false
    }

    /// The posture model a calibration (the engine's bytes) was fitted with, when it is one the
    /// app offers. Default: unknown.
    fn posture_model_of(&self, bytes: &[u8]) -> Option<crate::config::PostureModelSetting> {
        let _ = bytes;
        None
    }

    /// One line about a calibration (the engine's bytes) for the log: model and error.
    /// Default: nothing to say.
    fn describe_calibration(&self, bytes: &[u8]) -> Option<String> {
        let _ = bytes;
        None
    }

    /// Refits the committed runs under the current settings (installs nothing). Default:
    /// nothing to refit.
    fn refit_pool(&mut self) -> PostureRefit {
        PostureRefit::Nothing
    }

    /// Fits a calibration from the samples (which are consumed). Installs nothing.
    fn fit(&mut self) -> Result<EngineFit, FitFailure>;

    /// A calibration run ended without a new calibration (cancelled, failed, or a fit the shell
    /// did not take): abandon any reference capture still running and the samples. The
    /// pipeline then reinstalls the previous calibration, or none. A pooling engine drops only
    /// this run; the committed pool stays as it was.
    fn abandon_run(&mut self);

    /// Validates the engine's calibration bytes; returns the frame size they were fitted on.
    fn decode_calibration(&self, bytes: &[u8]) -> Result<[u32; 2], String>;

    /// Installs a calibration from its bytes (its reference becomes the current one).
    fn install_calibration(&mut self, bytes: &[u8]) -> Result<(), String>;

    /// Removes the installed calibration (gaze stops).
    fn clear_calibration(&mut self);

    /// The installed calibration's bytes (tests and diagnostics).
    fn calibration_bytes(&self) -> Option<Vec<u8>>;
}

// ---- engine selection --------------------------------------------------------------------

/// Where the landmark model is looked for when `[tracking] landmark_model` is empty, relative to
/// the executable's folder, then to the current folder (see [`find_model`]).
pub const DEFAULT_LANDMARK_MODEL: &str = gaze_landmarks::DEFAULT_MODEL_PATH;

/// How many folders above the executable's are searched for the model (a development build in
/// `target\release\` finds `models\` at the repository root, two levels up; a little slack for
/// `target\<triple>\release\`).
pub const MODEL_SEARCH_LEVELS: usize = 4;

/// Result of looking for the landmark model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSearch {
    /// The first candidate that exists.
    pub found: Option<PathBuf>,
    /// Every candidate, in the order tried.
    pub tried: Vec<PathBuf>,
}

/// Candidates for the model file: an absolute `configured` path as is; a relative one (or the
/// default, [`DEFAULT_LANDMARK_MODEL`]) under the executable's folder, then under the current
/// folder, then under each of the [`MODEL_SEARCH_LEVELS`] folders above the executable's (the
/// repository layout of a development build). The first for which `exists` holds is `found`.
pub fn find_model(configured: Option<&Path>, exe_dir: Option<&Path>, current_dir: Option<&Path>, exists: impl Fn(&Path) -> bool) -> ModelSearch {
    // Rebuilt from its components, so the path uses the platform separator throughout (the
    // default is written with `/`, which Windows accepts but shows mixed in the log).
    let rel: PathBuf = configured.unwrap_or(Path::new(DEFAULT_LANDMARK_MODEL)).components().collect();
    let rel = rel.as_path();
    let tried: Vec<PathBuf> = if rel.is_absolute() {
        vec![rel.to_path_buf()]
    } else {
        let above = exe_dir.into_iter().flat_map(|d| d.ancestors().skip(1).take(MODEL_SEARCH_LEVELS));
        let mut v: Vec<PathBuf> = Vec::new();
        for d in [exe_dir, current_dir].into_iter().flatten().chain(above) {
            let p = d.join(rel);
            if !v.contains(&p) {
                v.push(p);
            }
        }
        v
    };
    let found = tried.iter().find(|p| exists(p)).cloned();
    ModelSearch { found, tried }
}

/// [`find_model`] on this machine (the running executable's folder, the current folder).
pub fn find_model_here(configured: Option<&Path>) -> ModelSearch {
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    find_model(configured, exe_dir.as_deref(), cwd.as_deref(), Path::is_file)
}

/// Creates the landmark engine from a model file (on the worker thread; loading takes a moment).
pub type LandmarkLoader = fn(&Path, &PipelineConfig) -> Result<Box<dyn GazeEngine>, String>;

/// The plug-in point for the landmark tracker: [`crate::engine_landmarks::load`].
/// [`choose_engine`] handles `[tracking] engine`, the model search, the fallback, the log line
/// and the banner.
pub fn landmark_loader() -> Option<LandmarkLoader> {
    Some(crate::engine_landmarks::load)
}

/// The tracker [`choose_engine`] would pick, without loading a model (for
/// `--reset-calibration`): `model_found` is whether the model search finds the file. A model
/// that is found but fails to load is not foreseen (the running program falls back then).
pub fn expected_engine(setting: EngineSetting, has_loader: bool, model_found: impl FnOnce() -> bool) -> EngineKind {
    if setting != EngineSetting::Classical && has_loader && model_found() { EngineKind::Landmarks } else { EngineKind::Classical }
}

/// The engine to run, and what to tell the user about the choice.
pub struct EngineChoice {
    /// The engine.
    pub engine: Box<dyn GazeEngine>,
    /// For the preview readout: `"landmarks"`, `"classical"` or `"classical (fallback)"`.
    pub label: String,
    /// One log line.
    pub log: String,
    /// Log it as a warning.
    pub warn: bool,
    /// A short banner, when the configured choice could not be honoured.
    pub banner: Option<String>,
}

impl std::fmt::Debug for EngineChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineChoice")
            .field("engine", &self.engine.kind())
            .field("label", &self.label)
            .field("log", &self.log)
            .field("warn", &self.warn)
            .field("banner", &self.banner)
            .finish()
    }
}

/// Applies `[tracking] engine`:
///
/// * `classical`: the classical tracker.
/// * `auto` / `landmarks`: the landmark tracker when `loader` exists, the model is found
///   (`find`, only called then) and loads; otherwise the classical tracker as a fallback, with a
///   warning line and a short banner. Exception: `auto` in a build without the landmark tracker
///   (`loader` is `None`) uses the classical tracker with an info line and no banner, since
///   there is nothing the user could do about it.
pub fn choose_engine(setting: EngineSetting, cfg: &PipelineConfig, loader: Option<LandmarkLoader>, find: impl FnOnce() -> ModelSearch) -> EngineChoice {
    let classical = || Box::new(ClassicalEngine::new(cfg)) as Box<dyn GazeEngine>;
    let fallback = |why: String, banner: &str| EngineChoice {
        engine: classical(),
        label: "classical (fallback)".into(),
        log: format!("tracking engine: classical, as a fallback: {why}"),
        warn: true,
        banner: Some(format!("Using the classical eye tracker: {banner}")),
    };
    if setting == EngineSetting::Classical {
        return EngineChoice { engine: classical(), label: "classical".into(), log: "tracking engine: classical (set in config.toml)".into(), warn: false, banner: None };
    }
    let Some(load) = loader else {
        if setting == EngineSetting::Auto {
            return EngineChoice {
                engine: classical(),
                label: "classical".into(),
                log: "tracking engine: classical (the landmark tracker is not part of this build)".into(),
                warn: false,
                banner: None,
            };
        }
        return fallback("[tracking] engine = \"landmarks\", but the landmark tracker is not part of this build".into(), "the landmark tracker is not in this build.");
    };
    let search = find();
    let Some(model) = search.found else {
        let tried: Vec<String> = search.tried.iter().map(|p| p.display().to_string()).collect();
        return fallback(format!("the landmark model was not found (looked for {})", tried.join(", ")), "the landmark model file was not found (see the log).");
    };
    match load(&model, cfg) {
        Ok(engine) => EngineChoice { engine, label: "landmarks".into(), log: format!("tracking engine: landmarks (model {})", model.display()), warn: false, banner: None },
        Err(e) => fallback(format!("the landmark model {} did not load: {e}", model.display()), "the landmark model did not load (see the log)."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_round_trip_through_their_codes() {
        for k in EngineKind::ALL {
            assert_eq!(EngineKind::from_code(k.code()), Some(k));
        }
        assert_eq!(EngineKind::from_code(0), None);
        assert_eq!(EngineKind::from_code(3), None);
        assert_eq!(EngineKind::Landmarks.to_string(), "landmarks");
    }

    #[test]
    fn model_search_order() {
        let exe = Path::new("C:\\app");
        let cwd = Path::new("D:\\work");
        let none = |_: &Path| false;
        let m = DEFAULT_LANDMARK_MODEL;
        // Default: next to the executable, then the current folder, then above the executable.
        let s = find_model(None, Some(exe), Some(cwd), none);
        assert_eq!(s.tried, [exe.join(m), cwd.join(m), Path::new("C:\\").join(m)]);
        assert_eq!(s.found, None);
        // One separator throughout, as the log shows it.
        assert!(m.contains('/'), "the constant uses `/`");
        assert_eq!(s.tried[0].display().to_string(), format!("C:\\app\\{}", m.replace('/', "\\")));
        let s = find_model(Some(Path::new("sub/dir/m.onnx")), Some(exe), None, none);
        assert_eq!(s.tried[0].display().to_string(), "C:\\app\\sub\\dir\\m.onnx");
        let s = find_model(None, Some(exe), Some(cwd), |p| p.starts_with(cwd));
        assert_eq!(s.found, Some(cwd.join(m)));
        let s = find_model(None, Some(exe), Some(cwd), |_| true);
        assert_eq!(s.found, Some(exe.join(m)), "the executable's folder first");
        // A development build: target\release\ finds models\ at the repository root.
        let dev = Path::new("C:\\src\\eye-tracking\\target\\release");
        let repo = Path::new("C:\\src\\eye-tracking");
        let s = find_model(None, Some(dev), Some(Path::new("C:\\Windows")), |p| p.starts_with(repo) && !p.starts_with(repo.join("target")));
        assert_eq!(s.found, Some(repo.join(m)));
        assert_eq!(s.tried.len(), 2 + MODEL_SEARCH_LEVELS, "{:?}", s.tried);
        // A configured relative path follows the same order; an absolute one is used as is.
        let s = find_model(Some(Path::new("m.onnx")), Some(exe), None, none);
        assert_eq!(s.tried, [exe.join("m.onnx"), Path::new("C:\\m.onnx").to_path_buf()]);
        let abs = Path::new("E:\\models\\m.onnx");
        let s = find_model(Some(abs), Some(exe), Some(cwd), |_| true);
        assert_eq!((s.tried.as_slice(), s.found.as_deref()), ([abs.to_path_buf()].as_slice(), Some(abs)));
        // Started from its own folder: no candidate twice.
        assert_eq!(find_model(None, Some(exe), Some(exe), none).tried.len(), 2);
    }

    fn loads(_: &Path, cfg: &PipelineConfig) -> Result<Box<dyn GazeEngine>, String> {
        // Stands in for the landmark adapter.
        Ok(Box::new(ClassicalEngine::new(cfg)))
    }

    fn fails(_: &Path, _: &PipelineConfig) -> Result<Box<dyn GazeEngine>, String> {
        Err("the runtime refused it".into())
    }

    #[test]
    fn engine_choice_and_fallbacks() {
        let cfg = PipelineConfig::default();
        let found = || ModelSearch { found: Some(PathBuf::from("C:\\app\\m.onnx")), tried: vec![PathBuf::from("C:\\app\\m.onnx")] };
        let missing = || ModelSearch { found: None, tried: vec![PathBuf::from("C:\\app\\m.onnx"), PathBuf::from("D:\\m.onnx")] };
        let never = || -> ModelSearch { panic!("no model search for this choice") };

        // A build without the landmark tracker: auto quietly uses the classical tracker...
        assert!(landmark_loader().is_some(), "this build has it");
        let c = choose_engine(EngineSetting::Auto, &cfg, None, never);
        assert_eq!((c.engine.kind(), c.label.as_str(), c.warn, c.banner.as_deref()), (EngineKind::Classical, "classical", false, None));
        assert!(c.log.contains("not part of this build"), "{}", c.log);
        // ...an explicit request for landmarks is a visible fallback...
        let c = choose_engine(EngineSetting::Landmarks, &cfg, None, never);
        assert_eq!((c.label.as_str(), c.warn), ("classical (fallback)", true));
        assert!(c.banner.as_deref().is_some_and(|b| b.starts_with("Using the classical eye tracker")), "{c:?}");
        // ...and classical is classical.
        let c = choose_engine(EngineSetting::Classical, &cfg, Some(loads), never);
        assert_eq!((c.label.as_str(), c.warn, c.banner), ("classical", false, None));

        // With the landmark tracker built in.
        for setting in [EngineSetting::Auto, EngineSetting::Landmarks] {
            let c = choose_engine(setting, &cfg, Some(loads), found);
            assert_eq!((c.label.as_str(), c.warn, c.banner.as_deref()), ("landmarks", false, None), "{setting:?}");
            assert!(c.log.contains("m.onnx"), "{}", c.log);
            let c = choose_engine(setting, &cfg, Some(loads), missing);
            assert_eq!((c.engine.kind(), c.label.as_str(), c.warn), (EngineKind::Classical, "classical (fallback)", true));
            assert!(c.log.contains("C:\\app\\m.onnx, D:\\m.onnx") && c.banner.as_deref().is_some_and(|b| b.contains("not found")), "{c:?}");
            let c = choose_engine(setting, &cfg, Some(fails), found);
            assert!(c.log.contains("the runtime refused it") && c.banner.as_deref().is_some_and(|b| b.contains("did not load")), "{c:?}");
        }

        // What --reset-calibration resets.
        assert_eq!(expected_engine(EngineSetting::Classical, true, || panic!("no search")), EngineKind::Classical);
        for setting in [EngineSetting::Auto, EngineSetting::Landmarks] {
            assert_eq!(expected_engine(setting, true, || true), EngineKind::Landmarks);
            assert_eq!(expected_engine(setting, true, || false), EngineKind::Classical);
            assert_eq!(expected_engine(setting, false, || true), EngineKind::Classical);
        }
    }

    #[test]
    fn fit_failures_mirror_gaze_core() {
        let e = CalibrationError::TooFewTargets { usable: 2, required: 6 };
        assert_eq!(FitFailure::from(&e), FitFailure::TooFewTargets { usable: 2, required: 6 });
        assert_eq!(FitFailure::from(&CalibrationError::Degenerate), FitFailure::Degenerate);
        assert_eq!(FitFailure::from(&CalibrationError::ReferenceMismatch { expected: 1, got: 2 }), FitFailure::ReferenceMismatch);
        assert_eq!(FitFailure::from(&e).to_string(), e.to_string());
    }
}
