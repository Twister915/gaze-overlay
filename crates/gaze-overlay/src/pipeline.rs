//! The camera pipeline's pure core: frames in, events out. No threads, no camera, no clock of
//! its own (every call takes the time), so the whole calibration protocol is unit-tested on
//! synthetic video (see `pipeline_tests.rs`). [`crate::camera_backend`] wraps it in a thread.
//!
//! It owns the tracker (a [`GazeEngine`]: the classical gaze-core tracker, or later the
//! face-landmark one) and the decisions about the saved calibration (which one is active, when
//! a saved one applies, what to restore after a cancelled or failed run). Everything
//! tracker-specific (reference, samples, model, calibration format) stays behind the engine;
//! the pipeline handles a calibration only as the engine's bytes plus the context it is valid
//! for.
//!
//! # Calibration protocol
//!
//! * `begin_calibration` starts a fresh head-reference capture. It is restarted when the first
//!   (centre) dot has settled, at `begin_target(0)`, because during the intro card the user is
//!   reading, not fixating; the reference is what every feature is measured against.
//! * Samples are collected only between `begin_target(i)` and `end_target(i)`.
//! * No head reference by `end_target(0)` → an early failure ([`messages::no_eyes`]).
//! * `finish_calibration` fits; on success the calibration is returned with the bytes to save
//!   but is *not* active yet: `commit_calibration` activates it once the shell has accepted the
//!   result, `cancel_calibration` throws it away (the shell gave up waiting, so its card said the
//!   run failed). On failure (and on cancel) the previous calibration is restored.
//! * The result card's error is the nested leave-one-target-out estimate when the engine
//!   computed it; the fit's own held-out error is optimistic because the model was selected on
//!   it.

use gaze_capture::{ChromaPlanes, downscale, downscale_factor};
use gaze_core::{CalibrationConfig, TemporalConfig, TrackerConfig, TrackingState};
use gaze_types::{FaceBox, GazeEstimate, GrayImage};

use crate::backend::{BackendStatus, CalibrationGrade, CalibrationSummary, MarkerColor, PreviewFrame, PreviewMarker};
use crate::config::Config;
use crate::engine::{EngineInput, EngineKind, GazeEngine, PoolOutcome};
use crate::engine_classical::ClassicalEngine;
pub use crate::engine_classical::{NESTED_BUDGET_SECONDS, rot_rect_bounds};
use crate::messages;
use crate::recorder::FrameRecord;
use crate::saved::{self, CalibrationContext};
use crate::status::raw_status;

/// THE SWITCH for colour in live tracking: `true` asks the camera for the colour planes and
/// hands them to an engine that takes colour ([`GazeEngine::accepts_color`]; the classical
/// tracker does not). Off: nothing colour-related is captured or allocated per frame (raw
/// recording still asks for colour for its files, but tracking ignores it).
pub const TRACK_IN_COLOR: bool = false;

/// Pipeline settings (from `[tracking]` and friends).
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineConfig {
    /// gaze-core tracker settings (classical engine).
    pub tracker: TrackerConfig,
    /// gaze-core calibration fit settings (classical engine).
    pub calibration: CalibrationConfig,
    /// Estimates below this confidence are dropped.
    pub min_confidence: f32,
    /// Multiplier on every estimate's covariance.
    pub covariance_scale: f32,
    /// Seconds between face detections while tracking.
    pub face_interval: f64,
    /// Seconds between preview frames (≤ 10 Hz).
    pub preview_interval: f64,
    /// Preview image bound (it is downscaled by an integer factor to fit).
    pub preview_max: [u32; 2],
    /// Hotkey text for "shows the camera" in the no-eyes message.
    pub preview_key: String,
    /// Hotkey text for "calibrate" in the calibration result.
    pub calibrate_key: String,
    /// Hotkey text for the quick re-centre in messages.
    pub recenter_key: String,
    /// How the landmark tracker's calibrations treat head pose.
    pub posture_model: crate::config::PostureModelSetting,
    /// End a run early ([`messages::no_eyes`]) when the first dot closes without a head
    /// reference. Off for raw recording, where every dot is shown regardless.
    pub abort_without_eyes: bool,
    /// Track in colour when the engine takes it ([`TRACK_IN_COLOR`]).
    pub track_in_color: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self::from_config(&Config::default())
    }
}

impl PipelineConfig {
    /// From the loaded config.
    pub fn from_config(cfg: &Config) -> Self {
        let t = &cfg.tracking;
        let mut tracker = TrackerConfig { temporal: TemporalConfig::with_smoothing(t.smoothing), ..TrackerConfig::default() };
        tracker.lost_ncc = t.anchor_lost_ncc;
        tracker.good_ncc = t.anchor_good_ncc;
        tracker.min_eye_quality = t.min_eye_quality;
        tracker.blink_ratio = t.blink_ratio;
        tracker.reference_frames = t.reference_frames;
        tracker.max_coast_seconds = t.max_coast_seconds;
        tracker.face_box.eye_y = t.face_box_eye_y;
        tracker.face_box.eye_dx = t.face_box_eye_dx;
        // `use_parallax = false` also switches the term of an already saved calibration off.
        // Set through the config (not `set_parallax`) because the tracker is rebuilt from it
        // after every calibration run.
        tracker.parallax_gain = if t.use_parallax { t.parallax_gain } else { 0.0 };
        tracker.max_parallax_shift = t.max_parallax_shift;
        let calibration = CalibrationConfig {
            min_confidence: t.calibration_min_confidence,
            max_mean_error: t.calibration_max_error,
            // Never require more dots than are shown.
            min_targets: (t.calibration_min_points.min(cfg.calibration.points)).max(3) as usize,
            use_parallax: t.use_parallax,
            ..CalibrationConfig::default()
        };
        Self {
            tracker,
            calibration,
            min_confidence: t.min_confidence,
            covariance_scale: t.covariance_scale,
            face_interval: 1.0 / f64::from(t.face_detect_hz.max(0.1)),
            preview_interval: 0.1,
            // The panel is up to a quarter of a 4K screen tall; 640x480 keeps it sharp there
            // without shipping full frames to the UI thread.
            preview_max: [640, 480],
            preview_key: cfg.hotkeys.toggle_preview.to_string(),
            calibrate_key: cfg.hotkeys.calibrate.to_string(),
            recenter_key: cfg.hotkeys.recenter.to_string(),
            posture_model: t.posture_model,
            abort_without_eyes: true,
            track_in_color: TRACK_IN_COLOR,
        }
    }
}

/// What one frame produced.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameEvents {
    /// Gaze for the heatmap (confidence-gated, covariance-scaled); `None` while calibrating.
    pub estimate: Option<GazeEstimate>,
    /// Raw (not yet debounced) status.
    pub status: BackendStatus,
    /// Preview frame, when enabled and due.
    pub preview: Option<PreviewFrame>,
    /// Row for the session recorder.
    pub record: FrameRecord,
}

/// A calibration (the engine's bytes) with the context it is valid for.
#[derive(Debug, Clone, PartialEq)]
struct Saved {
    ctx: CalibrationContext,
    blob: Vec<u8>,
}

#[derive(Debug)]
struct Session {
    /// The engine collects samples against the reference captured at the first dot.
    collecting: bool,
    /// The reference capture for this run has been (re)started at the first dot.
    capture_started: bool,
    target: Option<(usize, [f32; 2])>,
    /// The head-movement step's fixation dot while it runs.
    head_movement: Option<(usize, [f32; 2])>,
    shown: usize,
    failure: Option<String>,
    /// A quick re-centre of the calibration in use rather than a calibration run.
    touch_up: bool,
}

/// Mean dot error (normalized screen units) below which a quick re-centre always leaves the
/// calibration uncorrected: "the calibration is fine" (the Good grade ends here). A calibration
/// whose own typical error is larger keeps that larger limit (see [`touch_up_verdict`]).
pub const TOUCH_UP_FINE: f32 = 0.05;

/// What a quick re-centre found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchUpVerdict {
    /// The correction is applied.
    Improved,
    /// The calibration was already close: no correction (any earlier one is removed).
    AlreadyFine,
}

/// The decision of a quick re-centre from its mean dot error before any correction and the
/// calibration's own typical error: dots no further off than the calibration usually is (or
/// than [`TOUCH_UP_FINE`]) show nothing a correction fitted on a few seconds of data could
/// fix, and it might make the rest of the screen worse.
pub fn touch_up_verdict(before: f32, typical: f32) -> TouchUpVerdict {
    let limit = if typical.is_finite() { typical.max(TOUCH_UP_FINE) } else { TOUCH_UP_FINE };
    if before.is_finite() && before < limit { TouchUpVerdict::AlreadyFine } else { TouchUpVerdict::Improved }
}

/// The user's message for a quick re-centre that produced no correction.
fn touch_up_failure_message(e: &crate::engine::TouchUpFailure, cfg: &PipelineConfig) -> String {
    use crate::engine::TouchUpFailure as F;
    match e {
        F::TooFewFrames(_) | F::Other(_) => messages::touch_up_failed(&cfg.preview_key),
        F::Implausible => messages::touch_up_implausible(&cfg.recenter_key, &cfg.calibrate_key),
        F::CalibrationChanged => messages::touch_up_calibration_changed(&cfg.recenter_key),
    }
}

/// The error a quick re-centre's card quotes for "now": the in-sample error after the
/// correction is optimistic (the correction was fitted on those very dots), so it is never
/// quoted below the calibration's own typical error.
pub fn touch_up_after(after: f32, typical: f32) -> f32 {
    if typical.is_finite() { after.max(typical) } else { after }
}

/// A "before" error more than this many times the calibration's typical error (or
/// [`TOUCH_UP_FINE`], whichever is larger) makes a re-centre a rough fix
/// ([`touch_up_is_rough`]).
pub const TOUCH_UP_ROUGH_RATIO: f32 = 2.0;

/// Whether a re-centre's dots were so far off that the correction is only a rough fix: the
/// calibration no longer fits the set-up (typically a moved camera). Measured on recordings, a
/// re-centre after a camera move (before 0.58) left 0.17-0.25 of the screen on fresh dots,
/// about twice a fresh calibration's error, while the in-sample "after" looked far better. Such
/// a card quotes no "now"; its summary error is bounded below by twice the typical error.
pub fn touch_up_is_rough(before: f32, typical: f32) -> bool {
    let typical = if typical.is_finite() { typical.max(TOUCH_UP_FINE) } else { TOUCH_UP_FINE };
    !before.is_finite() || before > TOUCH_UP_ROUGH_RATIO * typical
}

/// Result of a successful calibration: the summary for the user and the file to save.
#[derive(Debug, Clone, PartialEq)]
pub struct Fitted {
    /// For the result card (its error is `nested_error` when available, else `loto_error`).
    pub summary: CalibrationSummary,
    /// Complete `calibration.bin` contents (header + the engine's calibration bytes).
    pub file: Vec<u8>,
    /// What it was fitted for.
    pub context: CalibrationContext,
    /// The fit's own held-out (LOTO) mean error; optimistic, the model was selected on it.
    pub loto_error: f32,
    /// Nested leave-one-target-out error, when it was computed (see [`NESTED_BUDGET_SECONDS`]).
    pub nested_error: Option<f32>,
    /// The runs as fitted, for the comparison with the iPhone (landmark tracker only).
    pub comparison: Option<crate::phone::compare::WebcamRuns>,
    /// What a pooling engine integrated (`None` for a single-run engine).
    pub pool: Option<PoolOutcome>,
}

/// Where the runs a new calibration run is pooled with come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolSource {
    /// The engine's pool already belongs to this context.
    Keep,
    /// The saved pool (its context matches).
    Saved,
    /// None: a new set (no saved pool, another context, or no context yet).
    Empty,
}

/// [`PoolSource`] for a run in context `now`, the engine's pool being for `in_memory` and the
/// saved one for `saved`.
fn pool_source(now: Option<&CalibrationContext>, in_memory: Option<&CalibrationContext>, saved: Option<&CalibrationContext>) -> PoolSource {
    match now {
        Some(c) if in_memory == Some(c) => PoolSource::Keep,
        Some(c) if saved == Some(c) => PoolSource::Saved,
        _ => PoolSource::Empty,
    }
}

/// See the module docs.
pub struct Pipeline {
    cfg: PipelineConfig,
    engine: Box<dyn GazeEngine>,
    /// The engine's name in the preview readout (e.g. "classical (fallback)").
    engine_label: String,
    camera: String,
    frame_size: Option<[u32; 2]>,
    monitor_size: [u32; 2],
    /// The most recent calibration (loaded or committed) and whether it is installed.
    saved: Option<Saved>,
    active: bool,
    /// Fitted by `finish_calibration`, waiting for `commit_calibration` or `cancel_calibration`.
    unconfirmed: Option<Saved>,
    /// A quick re-centre's calibration from `finish_touch_up`, waiting for `commit_touch_up`.
    unconfirmed_touch: Option<Saved>,
    mismatch_logged: Option<CalibrationContext>,
    session: Option<Session>,
    last_face_check: Option<f64>,
    face_due: bool,
    last_state: TrackingState,
    last_face: Option<(FaceBox, f64)>,
    preview_enabled: bool,
    last_preview: Option<f64>,
    preview_note: Option<String>,
    capture_info: Option<String>,
    /// The saved pool of calibration runs (pooling engines): read from disk or written by the
    /// last commit.
    pool_file: Option<Saved>,
    /// How many runs `pool_file` holds (counted once when it is set; `None`: unreadable).
    pool_runs: Option<usize>,
    /// The context the engine's in-memory pool belongs to (`None`: not set up yet).
    pool_ctx: Option<CalibrationContext>,
    /// After a calibration is installed: the first estimates' covariance, for one log line.
    blob_log: Option<BlobLog>,
}

/// Estimates averaged for the "gaze blob" log line after a calibration is installed.
pub const BLOB_LOG_ESTIMATES: u32 = 30;

/// Running sum of estimate covariances.
#[derive(Debug, Clone, Copy, Default)]
struct BlobLog {
    n: u32,
    sum: [[f64; 2]; 2],
}

impl BlobLog {
    /// Adds one covariance; true once [`BLOB_LOG_ESTIMATES`] are in.
    fn add(&mut self, cov: [[f32; 2]; 2]) -> bool {
        if cov.iter().flatten().all(|v| v.is_finite()) {
            for (s, c) in self.sum.iter_mut().flatten().zip(cov.iter().flatten()) {
                *s += f64::from(*c);
            }
            self.n += 1;
        }
        self.n >= BLOB_LOG_ESTIMATES
    }

    fn mean(&self) -> [[f32; 2]; 2] {
        let n = f64::from(self.n.max(1));
        self.sum.map(|r| r.map(|v| (v / n) as f32))
    }
}

/// The log line describing the heatmap blob a calibration implies: the estimate covariance
/// `cov` (normalized units, already scaled by `[tracking] covariance_scale`) as one sigma along
/// its principal axes, in pixels of a `monitor` sized screen and as fractions of the screen
/// height (the unit of `[heatmap] min_sigma`/`max_sigma`).
pub fn describe_blob(cov: [[f32; 2]; 2], monitor: [u32; 2], covariance_scale: f32) -> String {
    let (w, h) = (monitor[0].max(1) as f32, monitor[1].max(1) as f32);
    let sxy = 0.5 * (cov[0][1] + cov[1][0]);
    let Some(e) = crate::heatmap::eigen_sym2(cov[0][0] * w * w, sxy * w * h, cov[1][1] * h * h) else {
        return "calibration installed: the gaze estimates carry no usable covariance".to_string();
    };
    let (s1, s2) = (e.l1.max(0.0).sqrt(), e.l2.max(0.0).sqrt());
    let deg = e.angle.to_degrees().rem_euclid(180.0);
    format!(
        "calibration installed: gaze blob sigma {s1:.0} x {s2:.0} px ({:.3} x {:.3} of the screen height, major axis at {deg:.0} deg from horizontal; mean of the first {BLOB_LOG_ESTIMATES} estimates, covariance_scale {covariance_scale})",
        s1 / h,
        s2 / h,
    )
}

impl Pipeline {
    /// New pipeline with the classical tracker for a monitor of `monitor_size` physical pixels.
    pub fn new(cfg: PipelineConfig, monitor_size: [u32; 2]) -> Self {
        let engine = Box::new(ClassicalEngine::new(&cfg));
        Self::with_engine(cfg, engine, monitor_size)
    }

    /// New pipeline around `engine`.
    pub fn with_engine(cfg: PipelineConfig, engine: Box<dyn GazeEngine>, monitor_size: [u32; 2]) -> Self {
        Self {
            engine_label: engine.kind().label().to_string(),
            engine,
            cfg,
            camera: String::new(),
            frame_size: None,
            monitor_size,
            saved: None,
            active: false,
            unconfirmed: None,
            unconfirmed_touch: None,
            mismatch_logged: None,
            session: None,
            last_face_check: None,
            face_due: true,
            last_state: TrackingState::NoFace,
            last_face: None,
            preview_enabled: false,
            last_preview: None,
            preview_note: None,
            capture_info: None,
            pool_file: None,
            pool_runs: None,
            pool_ctx: None,
            blob_log: None,
        }
    }

    /// Settings in use.
    pub fn config(&self) -> &PipelineConfig {
        &self.cfg
    }

    /// The tracker in use.
    pub fn engine_kind(&self) -> EngineKind {
        self.engine.kind()
    }

    /// Whether the tracker pools calibration runs (saved as `calibration-samples.bin`).
    pub fn engine_keeps_runs(&self) -> bool {
        self.engine.keeps_runs()
    }

    /// The tracker's name in the preview readout.
    pub fn engine_label(&self) -> &str {
        &self.engine_label
    }

    /// Changes the tracker's name in the preview readout (e.g. to mark a fallback).
    pub fn set_engine_label(&mut self, label: impl Into<String>) {
        self.engine_label = label.into();
    }

    /// Whether the camera should deliver the colour planes for tracking.
    pub fn wants_color(&self) -> bool {
        self.cfg.track_in_color && self.engine.accepts_color()
    }

    /// The camera (re)opened: its name, and tracking restarts from the next face box.
    pub fn set_camera(&mut self, name: &str) {
        self.engine.reset();
        self.face_due = true;
        self.last_state = TrackingState::NoFace;
        self.last_face = None;
        if self.camera != name {
            self.camera = name.to_string();
            self.frame_size = None;
            self.sync_calibration();
        }
    }

    /// The overlay monitor's size changed.
    pub fn set_monitor(&mut self, monitor_size: [u32; 2]) {
        if self.monitor_size != monitor_size {
            self.monitor_size = monitor_size;
            self.sync_calibration();
        }
    }

    /// Context a calibration fitted now would be saved with (`None` before the first frame).
    pub fn context(&self) -> Option<CalibrationContext> {
        Some(CalibrationContext { engine: self.engine.kind(), camera: self.camera.clone(), frame_size: self.frame_size?, monitor_size: self.monitor_size })
    }

    /// Loads a saved `calibration.bin`. It becomes active once (and while) the tracker, camera
    /// name, frame size and monitor size match its header. A calibration made by the other
    /// tracker is kept but never used (the usual "needs calibration" state, with a log line).
    pub fn load_saved(&mut self, bytes: &[u8]) -> Result<CalibrationContext, String> {
        let (ctx, blob) = saved::decode(bytes).map_err(|e| e.to_string())?;
        if ctx.engine == self.engine.kind() {
            let fitted_on = self.engine.decode_calibration(blob)?;
            if fitted_on != ctx.frame_size {
                return Err(format!("calibration was fitted on {fitted_on:?} frames but the header says {:?}", ctx.frame_size));
            }
        }
        if self.active {
            self.engine.clear_calibration();
            self.active = false;
        }
        self.saved = Some(Saved { ctx: ctx.clone(), blob: blob.to_vec() });
        self.sync_calibration();
        Ok(ctx)
    }

    /// Loads a saved pool of calibration runs (`calibration-samples.bin`). It is used by the
    /// next calibration run when its context (tracker, camera, frame size, monitor) matches the
    /// one in force then; otherwise that run starts a new pool.
    pub fn load_pool(&mut self, bytes: &[u8]) -> Result<CalibrationContext, String> {
        let (ctx, blob) = saved::decode(bytes).map_err(|e| e.to_string())?;
        if ctx.engine != self.engine.kind() || !self.engine.keeps_runs() {
            return Err(format!("the saved calibration runs belong to the {} tracker, not the one in use", ctx.engine));
        }
        self.pool_runs = self.engine.pool_len(blob);
        self.pool_file = Some(Saved { ctx: ctx.clone(), blob: blob.to_vec() });
        self.pool_ctx = None;
        Ok(ctx)
    }

    /// The pool file to write after a commit (`None` when the engine keeps no runs or the pool
    /// is empty): the context header around the engine's pool bytes.
    pub fn pool_file(&self) -> Option<Vec<u8>> {
        self.pool_file.as_ref().map(|s| saved::encode(&s.ctx, &s.blob))
    }

    /// Before a run: makes the engine's pool the one for the current context (kept when it
    /// already is; the saved one when it matches; empty otherwise, with a log line).
    fn prepare_pool(&mut self) {
        if !self.engine.keeps_runs() {
            return;
        }
        let ctx = self.context();
        let source = pool_source(ctx.as_ref(), self.pool_ctx.as_ref(), self.pool_file.as_ref().map(|f| &f.ctx));
        if source == PoolSource::Keep {
            return;
        }
        self.engine.clear_pool();
        self.pool_ctx = ctx.clone();
        let (Some(ctx), Some(f)) = (ctx, &self.pool_file) else {
            if let Some(ctx) = self.pool_ctx.as_ref() {
                tracing::info!("calibration runs: no saved set; starting a new one ({ctx})");
            }
            return;
        };
        match source {
            PoolSource::Saved => match self.engine.load_pool(&f.blob) {
                Ok(n) => tracing::info!("calibration runs: continuing the saved set of {n} run(s) ({ctx})"),
                Err(e) => tracing::warn!("calibration runs: the saved set cannot be read ({e}); starting a new set"),
            },
            _ => tracing::info!("calibration runs: the saved set was made for {}, not {ctx}; starting a new set", f.ctx),
        }
    }

    /// Forgets the calibration and every pooled run of the tracker in use (the files are the
    /// caller's to delete). A run in progress is cancelled.
    pub fn reset_calibration(&mut self) {
        self.cancel_calibration();
        if self.active {
            self.engine.clear_calibration();
            self.active = false;
        }
        if self.saved.as_ref().is_some_and(|s| s.ctx.engine == self.engine.kind()) {
            self.saved = None;
        }
        self.engine.clear_pool();
        self.pool_file = None;
        self.pool_runs = None;
        self.pool_ctx = None;
        self.mismatch_logged = None;
        tracing::info!("calibration reset: the {} tracker has no calibration and no calibration runs", self.engine.kind());
    }

    /// True when a calibration is installed in the tracker.
    pub fn is_calibrated(&self) -> bool {
        self.active
    }

    /// The calibration runs combined in the calibration in use (trackers that pool runs; the
    /// saved pool counts when it belongs to the calibration in use).
    pub fn calibration_runs(&self) -> Option<usize> {
        let saved = self.saved.as_ref().filter(|_| self.active)?;
        self.pool_file.as_ref().filter(|p| p.ctx == saved.ctx)?;
        self.pool_runs
    }

    /// Settings window: smoothing, confidence gate, blob size, face-detection rate and hotkey
    /// names take effect at once; a changed posture model refits the saved calibration runs.
    /// Returns the `calibration.bin` to save when the calibration in use changed.
    pub fn set_tuning(&mut self, t: &crate::backend::LiveTuning) -> Option<Vec<u8>> {
        let temporal = TemporalConfig::with_smoothing(t.smoothing);
        self.cfg.tracker.temporal = temporal;
        self.engine.set_temporal(temporal);
        self.cfg.min_confidence = t.min_confidence;
        self.cfg.covariance_scale = t.covariance_scale;
        self.cfg.face_interval = 1.0 / f64::from(t.face_detect_hz.max(0.1));
        self.cfg.preview_key = t.preview_key.clone();
        self.cfg.calibrate_key = t.calibrate_key.clone();
        self.cfg.recenter_key = t.recenter_key.clone();
        tracing::debug!(
            "tracking settings changed: smoothing {}, min_confidence {}, covariance_scale {}, face_detect_hz {}",
            t.smoothing,
            t.min_confidence,
            t.covariance_scale,
            t.face_detect_hz
        );
        self.cfg.posture_model = t.posture_model;
        if self.engine.set_posture_model(t.posture_model) {
            tracing::info!("head movement setting changed to \"{}\"", t.posture_model.name());
            return self.refit_saved();
        }
        None
    }

    /// At start-up, after [`Self::load_saved`] and [`Self::load_pool`]: a saved calibration
    /// fitted under another posture model than the configured one is refitted from its saved
    /// runs. Returns the `calibration.bin` to save.
    pub fn upgrade_posture_model(&mut self) -> Option<Vec<u8>> {
        let saved = self.saved.as_ref().filter(|s| s.ctx.engine == self.engine.kind())?;
        let made_with = self.engine.posture_model_of(&saved.blob)?;
        if made_with == self.cfg.posture_model {
            return None;
        }
        tracing::info!(
            "the saved calibration was made with the \"{}\" head movement setting, \"{}\" is configured",
            made_with.name(),
            self.cfg.posture_model.name()
        );
        self.refit_saved()
    }

    /// The head movement setting of the calibration in use (trackers that offer it).
    pub fn calibration_posture_model(&self) -> Option<crate::config::PostureModelSetting> {
        let s = self.saved.as_ref().filter(|_| self.active)?;
        self.engine.posture_model_of(&s.blob)
    }

    /// Refits the saved calibration from its saved runs under the current settings, installs
    /// it (when in use) and returns the file to save. Without runs for it, keeps it and says so.
    fn refit_saved(&mut self) -> Option<Vec<u8>> {
        let saved = self.saved.as_ref().filter(|s| s.ctx.engine == self.engine.kind())?.clone();
        // A full calibration in progress (or awaiting its result card) is fitted, or was, under
        // the setting of its own; the backend calls `upgrade_posture_model` once it ends. A
        // quick re-centre in progress is not waited for: it was measured against the calibration
        // being replaced, so it fails cleanly ("the calibration changed") when it finishes.
        if self.session.as_ref().is_some_and(|s| !s.touch_up) || self.unconfirmed.is_some() || self.unconfirmed_touch.is_some() {
            tracing::info!(
                "a calibration or re-centre is in progress: the saved calibration is refitted for the \"{}\" head movement setting when it ends",
                self.cfg.posture_model.name()
            );
            return None;
        }
        let Some(pool) = self.pool_file.as_ref().filter(|p| p.ctx == saved.ctx).cloned() else {
            tracing::info!(
                "no saved calibration runs for the calibration in use ({}): keeping it as it is; the next calibration uses the \"{}\" head movement setting",
                saved.ctx,
                self.cfg.posture_model.name()
            );
            return None;
        };
        if self.pool_ctx.as_ref() != Some(&saved.ctx) {
            self.engine.clear_pool();
            if let Err(e) = self.engine.load_pool(&pool.blob) {
                tracing::warn!("the saved calibration runs cannot be read ({e}); keeping the calibration in use");
                return None;
            }
            self.pool_ctx = Some(saved.ctx.clone());
        }
        let before = self.engine.describe_calibration(&saved.blob).unwrap_or_default();
        match self.engine.refit_pool() {
            crate::engine::PostureRefit::Refitted(f) => {
                let after = self.engine.describe_calibration(&f.calibration).unwrap_or_default();
                tracing::info!(
                    "calibration refitted from {} saved run(s) for the \"{}\" head movement setting: before {before}; after {after} (a quick re-centre correction, if there was one, is dropped)",
                    f.pool.map_or(0, |p| p.total),
                    self.cfg.posture_model.name(),
                );
                let new = Saved { ctx: saved.ctx.clone(), blob: f.calibration };
                if self.active {
                    self.engine.clear_calibration();
                    self.active = false;
                }
                self.saved = Some(new.clone());
                self.sync_calibration();
                Some(saved::encode(&new.ctx, &new.blob))
            }
            crate::engine::PostureRefit::Failed(e) => {
                tracing::warn!("refitting the saved calibration runs failed ({e}); keeping the calibration in use");
                None
            }
            crate::engine::PostureRefit::Nothing => None,
        }
    }

    /// The camera set-up now against the calibration in use (see
    /// [`GazeEngine::setup_check`]).
    pub fn setup_check(&self) -> Option<gaze_landmarks::SetupMatch> {
        if self.active && self.session.is_none() { self.engine.setup_check() } else { None }
    }

    /// Whether the tracker uses the head-movement step.
    pub fn wants_head_movement(&self) -> bool {
        self.engine.wants_head_movement()
    }

    /// Whether a quick re-centre is possible now (a calibration is in use and the tracker has
    /// one).
    pub fn can_touch_up(&self) -> bool {
        self.active && self.engine.kind() == EngineKind::Landmarks
    }

    /// The installed calibration's bytes (tests).
    #[cfg(test)]
    pub(crate) fn installed_calibration_bytes(&self) -> Option<Vec<u8>> {
        self.engine.calibration_bytes()
    }

    /// True while a calibration run is in progress.
    pub fn is_calibrating(&self) -> bool {
        self.session.is_some()
    }

    /// True while the tracker follows the face (so a guessed face box is not needed).
    pub fn is_tracking(&self) -> bool {
        self.last_state == TrackingState::Tracking
    }

    /// Installs or removes the saved calibration according to the current context.
    fn sync_calibration(&mut self) {
        if self.session.is_some() {
            return; // decided when the run ends
        }
        let ctx = self.context();
        let wanted = match (&self.saved, &ctx) {
            (Some(s), Some(c)) => s.ctx == *c,
            _ => false,
        };
        if wanted && !self.active {
            if let Some(s) = &self.saved {
                match self.engine.install_calibration(&s.blob) {
                    Ok(()) => {
                        tracing::info!("using the saved calibration ({})", s.ctx);
                        self.active = true;
                        self.mismatch_logged = None;
                        self.blob_log = Some(BlobLog::default());
                    }
                    Err(e) => tracing::warn!("the saved calibration ({}) could not be installed: {e}", s.ctx),
                }
            }
        } else if !wanted && self.active {
            self.engine.clear_calibration();
            self.active = false;
            self.blob_log = None;
        }
        if !wanted
            && let (Some(s), Some(c)) = (&self.saved, &ctx)
            && self.mismatch_logged.as_ref() != Some(c)
        {
            if s.ctx.engine == c.engine {
                tracing::warn!("saved calibration is for {} but this is {}; not used - please recalibrate", s.ctx, c);
            } else {
                tracing::warn!(
                    "the saved calibration was made by the {} tracker, but the {} tracker is in use; not used - please recalibrate",
                    s.ctx.engine,
                    c.engine
                );
            }
            self.mismatch_logged = Some(c.clone());
        }
    }

    /// Whether to run face detection on the frame at `t`. Due at the engine's rate (the
    /// configured one, or slower while an engine follows the face by itself, see
    /// [`GazeEngine::face_interval`]), and at once after tracking was lost. Returning `true`
    /// books the slot.
    pub fn needs_face(&mut self, t: f64) -> bool {
        let interval = self.engine.face_interval(self.cfg.face_interval);
        let due = self.face_due || self.last_face_check.is_none_or(|l| t - l >= interval || t < l);
        if due {
            self.face_due = false;
            self.last_face_check = Some(t);
        }
        due
    }

    /// Preview on/off.
    pub fn set_preview_enabled(&mut self, on: bool) {
        self.preview_enabled = on;
        self.last_preview = None;
    }

    /// Extra text for the preview readout (e.g. "face detection unavailable").
    pub fn set_preview_note(&mut self, note: Option<String>) {
        self.preview_note = note;
    }

    /// Capture size and measured frame rate, first in the preview readout (e.g.
    /// "1920x1080 30 fps").
    pub fn set_capture_info(&mut self, info: Option<String>) {
        self.capture_info = info;
    }

    /// Processes one gray frame captured at `t` (shell clock). `face` is the OS face box if
    /// detection ran on this frame.
    pub fn process(&mut self, frame: &GrayImage, face: Option<FaceBox>, t: f64) -> FrameEvents {
        self.process_frame(frame, None, face, t)
    }

    /// [`Self::process`] with the frame's colour planes, when the camera delivered them. They
    /// reach the engine only when [`Self::wants_color`].
    pub fn process_frame(&mut self, frame: &GrayImage, chroma: Option<&ChromaPlanes>, face: Option<FaceBox>, t: f64) -> FrameEvents {
        let size = [frame.width, frame.height];
        if self.frame_size != Some(size) {
            if self.frame_size.is_some() {
                tracing::info!("camera frame size changed to {}x{}", size[0], size[1]);
            }
            self.frame_size = Some(size);
            self.sync_calibration();
        }
        if let Some(b) = face {
            self.last_face = Some((b, t));
        }
        let chroma = chroma.filter(|_| self.wants_color());
        let out = self.engine.process(EngineInput { gray: frame, chroma }, face, t);
        if out.state != TrackingState::Tracking && self.last_state == TrackingState::Tracking {
            self.face_due = true;
        }
        self.last_state = out.state;

        if let Some(s) = &mut self.session {
            if s.touch_up {
                if let Some((_, pos)) = s.target {
                    let _ = self.engine.add_touch_up_sample(pos);
                }
            } else {
                if out.reference_captured && s.capture_started && !s.collecting {
                    s.collecting = self.engine.start_samples();
                    if s.collecting {
                        tracing::info!("calibration: head reference captured");
                    }
                }
                if s.collecting {
                    // Frames without a measurement, or still measured against the previous
                    // reference, are skipped by the engine.
                    if let Some((_, pos)) = s.target {
                        let _ = self.engine.add_sample(pos);
                    } else if let Some((_, pos)) = s.head_movement {
                        let _ = self.engine.add_head_movement_sample(pos);
                    }
                }
            }
        }

        let estimate = if self.session.is_none() {
            out.gaze.filter(|g| g.confidence >= self.cfg.min_confidence && g.pos.iter().all(|v| v.is_finite())).map(|mut g| {
                let k = self.cfg.covariance_scale;
                g.cov = g.cov.map(|r| r.map(|v| v * k));
                g
            })
        } else {
            None
        };
        if let (Some(log), Some(e)) = (&mut self.blob_log, &estimate)
            && log.add(e.cov)
        {
            tracing::info!("{}", describe_blob(log.mean(), self.monitor_size, self.cfg.covariance_scale));
            self.blob_log = None;
        }
        let status = match out.failure {
            Some(message) => BackendStatus::Error(message),
            None => raw_status(out.state, self.active || self.session.is_some()),
        };
        let preview = self.make_preview(frame, t);
        let record = FrameRecord {
            engine: self.engine.kind(),
            t,
            sequence: 0,
            calibrating: self.session.is_some(),
            target: self.session.as_ref().and_then(|s| s.target.or(s.head_movement)),
            state: out.state,
            face,
            quality: out.quality,
            features: out.features,
            landmarks: out.landmarks,
            raw_gaze: out.raw_gaze,
            estimate,
        };
        FrameEvents { estimate, status, preview, record }
    }

    fn make_preview(&mut self, frame: &GrayImage, t: f64) -> Option<PreviewFrame> {
        if !self.preview_enabled || frame.is_empty() {
            return None;
        }
        if self.last_preview.is_some_and(|l| t >= l && t - l < self.cfg.preview_interval) {
            return None;
        }
        self.last_preview = Some(t);
        let [mw, mh] = self.cfg.preview_max;
        let k = downscale_factor(frame.width, frame.height, mw, mh);
        let image = if k <= 1 { frame.clone() } else { downscale(frame, k).ok()? };
        let s = 1.0 / k as f32;
        let mut markers = Vec::new();
        // The OS face box arrives only on detection frames: keep showing the last one briefly.
        if let Some((b, at)) = self.last_face
            && t - at < 0.5
        {
            markers.push(PreviewMarker::Rect { rect: FaceBox { x: b.x * s, y: b.y * s, w: b.w * s, h: b.h * s }, color: MarkerColor::Green });
        }
        let mut info = self.engine.preview_overlay(s, &mut markers);
        if let Some(n) = &self.preview_note {
            info = format!("{n} · {info}");
        }
        info = format!("{} · {info}", self.engine_label);
        if let Some(c) = &self.capture_info {
            info = format!("{c} · {info}");
        }
        Some(PreviewFrame { image, markers, info })
    }

    // ---- calibration -------------------------------------------------------------------

    /// Starts a calibration run (cancelling one in progress or an uncommitted fit).
    pub fn begin_calibration(&mut self) {
        if self.session.is_some() || self.unconfirmed.is_some() {
            self.cancel_calibration();
        }
        self.prepare_pool();
        self.engine.begin_reference_capture();
        self.active = false;
        self.session = Some(Session {
            collecting: false,
            capture_started: false,
            target: None,
            head_movement: None,
            shown: 0,
            failure: None,
            touch_up: false,
        });
    }

    /// The head-movement step begins: the user looks at `pos` (shown as dot `index`) while
    /// moving the head, until [`Self::end_head_movement`].
    pub fn begin_head_movement(&mut self, index: usize, pos: [f32; 2]) {
        if let Some(s) = self.session.as_mut().filter(|s| !s.touch_up) {
            s.target = None;
            s.head_movement = Some((index, pos));
            tracing::info!("calibration: head-movement step started");
        }
    }

    /// The head-movement step is over.
    pub fn end_head_movement(&mut self) {
        if let Some(s) = &mut self.session {
            s.head_movement = None;
        }
    }

    /// Starts a quick re-centre of the calibration in use (dots through `begin_target` /
    /// `end_target`, then [`Self::finish_touch_up`]). Err (the user's message) when there is no
    /// calibration to correct or the tracker has no quick re-centre.
    pub fn begin_touch_up(&mut self) -> Result<(), String> {
        if self.session.is_some() || self.unconfirmed.is_some() {
            self.cancel_calibration();
        }
        self.unconfirmed_touch = None;
        if !self.active {
            return Err(messages::touch_up_needs_calibration(&self.cfg.calibrate_key));
        }
        if !self.engine.begin_touch_up() {
            return Err(messages::TOUCH_UP_UNSUPPORTED.to_string());
        }
        self.session = Some(Session {
            collecting: true,
            capture_started: true,
            target: None,
            head_movement: None,
            shown: 0,
            failure: None,
            touch_up: true,
        });
        tracing::info!("quick re-centre started");
        Ok(())
    }

    /// True while a quick re-centre runs.
    pub fn is_touching_up(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.touch_up)
    }

    /// Fits the quick re-centre. On success the result card's summary and the calibration
    /// file to save (when the calibration changes) are returned; the calibration is installed
    /// only by [`Self::commit_touch_up`]. On failure nothing changes.
    pub fn finish_touch_up(&mut self) -> Result<(CalibrationSummary, Option<Vec<u8>>), String> {
        let Some(s) = self.session.take_if(|s| s.touch_up) else { return Err("No quick re-centre is running.".to_string()) };
        let fit = self.engine.finish_touch_up();
        // A refit during the dots replaced the calibration (and failed this re-centre): the
        // new one goes in now.
        self.sync_calibration();
        let fit = match fit {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!("quick re-centre failed: {e}");
                return Err(touch_up_failure_message(&e, &self.cfg));
            }
        };
        let Some(saved) = self.saved.clone() else { return Err("No calibration is in use.".to_string()) };
        let verdict = touch_up_verdict(fit.before, fit.typical);
        let blob = match verdict {
            TouchUpVerdict::Improved => fit.corrected,
            TouchUpVerdict::AlreadyFine => fit.uncorrected,
        };
        let after = touch_up_after(fit.after, fit.typical);
        tracing::info!(
            "quick re-centre: {} of {} dots usable, {} correction; mean dot error {:.4} before, {:.4} after (in-sample; quoted as {after:.4}, the calibration's typical error being {:.4}); {}",
            fit.dots,
            s.shown,
            fit.kind,
            fit.before,
            fit.after,
            fit.typical,
            match verdict {
                TouchUpVerdict::Improved => "correction applied",
                TouchUpVerdict::AlreadyFine => "the calibration is fine: no correction",
            }
        );
        let changed = blob != saved.blob;
        let file = changed.then(|| saved::encode(&saved.ctx, &blob));
        if changed {
            self.unconfirmed_touch = Some(Saved { ctx: saved.ctx, blob });
        }
        let applied = verdict == TouchUpVerdict::Improved;
        let rough = applied && touch_up_is_rough(fit.before, fit.typical);
        let typical = if fit.typical.is_finite() { fit.typical } else { 0.0 };
        let shown_error = match (applied, rough) {
            (true, true) => after.max(TOUCH_UP_ROUGH_RATIO * typical),
            (true, false) => after,
            (false, _) => fit.before,
        };
        let notes = if rough { vec![messages::touch_up_recalibrate(&self.cfg.calibrate_key)] } else { Vec::new() };
        let summary = CalibrationSummary {
            mean_error: shown_error,
            grade: CalibrationGrade::from_mean_error(shown_error),
            points_used: fit.dots,
            points_total: s.shown.max(fit.dots),
            notes,
            touch_up: Some(crate::backend::TouchUpSummary { before: fit.before, after, applied, rough }),
            run_out_error: None,
        };
        Ok((summary, file))
    }

    /// Installs the calibration of the last successful [`Self::finish_touch_up`] (if it
    /// changed anything). False when there is none.
    pub fn commit_touch_up(&mut self) -> bool {
        let Some(s) = self.unconfirmed_touch.take() else { return false };
        if self.active {
            self.engine.clear_calibration();
            self.active = false;
        }
        self.saved = Some(s);
        self.sync_calibration();
        true
    }

    /// The first dot has settled: (re)start the head-reference capture now, while the user
    /// fixates it. The shell then waits for [`Self::has_reference`] before collecting. Without
    /// this call the capture restarts at `begin_target(0)` instead.
    pub fn begin_reference(&mut self) {
        let Some(s) = &mut self.session else { return };
        self.engine.begin_reference_capture();
        s.capture_started = true;
        s.collecting = false;
        tracing::info!("calibration: capturing the head reference at the first dot");
    }

    /// True once the running calibration has its head reference (from [`Self::begin_reference`]
    /// or the first dot).
    pub fn has_reference(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.capture_started && s.collecting)
    }

    /// Dot `index` at `pos` has settled: collect until `end_target`.
    pub fn begin_target(&mut self, index: usize, pos: [f32; 2]) {
        let Some(s) = &mut self.session else { return };
        if !s.capture_started {
            // Capture the reference while the user fixates the first (centre) dot.
            self.engine.begin_reference_capture();
            s.capture_started = true;
            s.collecting = false;
        }
        s.target = Some((index, pos));
        s.shown = s.shown.max(index + 1);
    }

    /// Dot `index` is done. Returns an early failure message if the run cannot succeed.
    pub fn end_target(&mut self, index: usize) -> Option<String> {
        let s = self.session.as_mut()?;
        if s.target.is_some_and(|(i, _)| i == index) {
            s.target = None;
        }
        if s.failure.is_none() && s.capture_started && !s.collecting {
            tracing::warn!("calibration: no head reference by the end of dot {index}");
            if !self.cfg.abort_without_eyes {
                return None; // keep showing dots; the fit fails at the end if it never comes
            }
            let msg = messages::no_eyes(&self.cfg.preview_key);
            s.failure = Some(msg.clone());
            return Some(msg);
        }
        None
    }

    /// Fits the calibration. On success it is returned with the file to save and waits for
    /// [`Self::commit_calibration`] (or [`Self::cancel_calibration`]); meanwhile no calibration is
    /// active. On failure the previous calibration is restored and the user-facing reason
    /// returned.
    pub fn finish_calibration(&mut self) -> Result<Fitted, String> {
        let Some(s) = self.session.take() else { return Err("No calibration is running.".to_string()) };
        let shown = s.shown;
        let result = match (s.failure, s.collecting) {
            (Some(f), _) => Err(f),
            (None, false) => Err(messages::no_eyes(&self.cfg.preview_key)),
            (None, true) => match self.engine.fit() {
                Ok(fit) => {
                    let used = fit.dots_used;
                    let comparison = fit.comparison.clone();
                    tracing::info!(
                        "calibration fitted ({} tracker) in {:.2} s: {} model, held-out (LOTO) mean error {:.4} (optimistic), median {:.4}, max {:.4}, nested held-out error {}, {used}/{shown} dots",
                        self.engine.kind(),
                        fit.fit_seconds,
                        fit.model,
                        fit.loto_error,
                        fit.median_error,
                        fit.max_error,
                        fit.nested_error.map_or_else(|| "not computed".to_string(), |e| format!("{e:.4}"))
                    );
                    let error = fit.nested_error.unwrap_or(fit.loto_error);
                    let ctx = CalibrationContext { engine: self.engine.kind(), camera: self.camera.clone(), frame_size: fit.frame_size, monitor_size: self.monitor_size };
                    let file = saved::encode(&ctx, &fit.calibration);
                    // Not installed yet: the tracker keeps following the face on the new
                    // reference (the session left no calibration installed), so committing
                    // needs no re-acquisition.
                    self.unconfirmed = Some(Saved { ctx: ctx.clone(), blob: fit.calibration });
                    let mut notes = fit.pool.map(|p| messages::pool_notes(&p, &self.cfg.calibrate_key, &self.cfg.recenter_key)).unwrap_or_default();
                    notes.extend(fit.head_movement.and_then(messages::head_movement_note).map(String::from));
                    let summary = CalibrationSummary {
                        mean_error: error,
                        grade: CalibrationGrade::from_mean_error(error),
                        points_used: used,
                        points_total: shown.max(used),
                        notes,
                        touch_up: None,
                        run_out_error: fit.pool.and_then(|p| p.run_out_error),
                    };
                    return Ok(Fitted {
                        summary,
                        file,
                        context: ctx,
                        loto_error: fit.loto_error,
                        nested_error: fit.nested_error,
                        pool: fit.pool,
                        comparison,
                    });
                }
                Err(e) => {
                    tracing::warn!("calibration fit failed: {e}");
                    Err(messages::fit_failure_text(&e, shown, &self.cfg.preview_key))
                }
            },
        };
        self.restore_previous();
        result
    }

    /// Activates the calibration of the last successful [`Self::finish_calibration`]. Returns
    /// false (and changes nothing) when there is none.
    pub fn commit_calibration(&mut self) -> bool {
        let Some(s) = self.unconfirmed.take() else { return false };
        if self.active {
            // The old one was re-installed meanwhile (e.g. a context change).
            self.engine.clear_calibration();
            self.active = false;
        }
        if self.engine.keeps_runs() {
            self.engine.commit_run();
            self.pool_file = self.engine.pool_bytes().map(|blob| Saved { ctx: s.ctx.clone(), blob });
            self.pool_runs = self.pool_file.as_ref().and_then(|f| self.engine.pool_len(&f.blob));
            self.pool_ctx = Some(s.ctx.clone());
        }
        self.saved = Some(s);
        self.mismatch_logged = None;
        self.sync_calibration();
        true
    }

    /// Abandons a run, or a fitted calibration that was not committed, and restores the
    /// previous calibration. No-op when there is neither.
    pub fn cancel_calibration(&mut self) {
        self.unconfirmed_touch = None;
        if self.session.take_if(|s| s.touch_up).is_some() {
            // The calibration in use stayed installed throughout, unless a refit replaced it
            // meanwhile: that one is installed now.
            self.engine.cancel_touch_up();
            self.sync_calibration();
            tracing::info!("quick re-centre cancelled");
            return;
        }
        let fitted = self.unconfirmed.take().is_some();
        if self.session.take().is_some() || fitted {
            self.restore_previous();
        }
    }

    /// True while a fitted calibration waits for [`Self::commit_calibration`].
    pub fn has_uncommitted_calibration(&self) -> bool {
        self.unconfirmed.is_some()
    }

    /// The run is over without a new calibration: the engine drops its run state (gaze-core
    /// rebuilds its tracker), then the previous calibration is reinstalled.
    fn restore_previous(&mut self) {
        self.engine.abandon_run();
        self.active = false;
        self.face_due = true;
        self.last_state = TrackingState::NoFace;
        self.sync_calibration();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaze_core::RotRect;

    #[test]
    fn blob_log_line() {
        // The live landmark covariance on 2560x1440: 0.08 of the width by 0.126 of the height.
        let cov = [[0.08f32 * 0.08, 0.0], [0.0, 0.126 * 0.126]];
        let line = describe_blob(cov, [2560, 1440], 1.0);
        assert!(line.starts_with("calibration installed: gaze blob sigma 205 x 181 px (0.142 x 0.126 of the screen height, major axis at 0 deg"), "{line}");
        // Rotated 90 degrees: the major axis is vertical.
        let tall = describe_blob([[0.01 * 0.01, 0.0], [0.0, 0.1 * 0.1]], [1000, 1000], 2.0);
        assert!(tall.contains("100 x 10 px (0.100 x 0.010") && tall.contains("at 90 deg") && tall.ends_with("covariance_scale 2)"), "{tall}");
        assert!(describe_blob([[f32::NAN; 2]; 2], [1, 1], 1.0).contains("no usable covariance"));
        let mut log = BlobLog::default();
        for i in 0..BLOB_LOG_ESTIMATES {
            assert_eq!(log.add(if i % 2 == 0 { [[1.0, 0.0], [0.0, 3.0]] } else { [[3.0, 0.0], [0.0, 1.0]] }), i + 1 == BLOB_LOG_ESTIMATES);
        }
        assert!(!log.add([[f32::NAN; 2]; 2]) || log.n == BLOB_LOG_ESTIMATES);
        let m = log.mean();
        assert!((m[0][0] - 2.0).abs() < 1e-6 && (m[1][1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn pool_follows_the_context() {
        let ctx = |camera: &str, monitor: [u32; 2]| CalibrationContext { engine: EngineKind::Landmarks, camera: camera.into(), frame_size: [1920, 1080], monitor_size: monitor };
        let here = ctx("cam", [2560, 1440]);
        let other_screen = ctx("cam", [1920, 1080]);
        let other_camera = ctx("cam 2", [2560, 1440]);
        let other_engine = CalibrationContext { engine: EngineKind::Classical, ..here.clone() };
        // The pool in memory is this context's: kept.
        assert_eq!(pool_source(Some(&here), Some(&here), Some(&other_screen)), PoolSource::Keep);
        // A matching saved pool continues; any other context starts a new set.
        assert_eq!(pool_source(Some(&here), None, Some(&here)), PoolSource::Saved);
        assert_eq!(pool_source(Some(&here), Some(&other_camera), Some(&here)), PoolSource::Saved);
        for saved in [&other_screen, &other_camera, &other_engine] {
            assert_eq!(pool_source(Some(&here), None, Some(saved)), PoolSource::Empty, "{saved}");
        }
        assert_eq!(pool_source(Some(&here), None, None), PoolSource::Empty);
        // No frame yet: no context, no pool.
        assert_eq!(pool_source(None, None, None), PoolSource::Empty);
        assert_eq!(pool_source(None, Some(&here), Some(&here)), PoolSource::Empty);
    }

    /// The classical tracker keeps no runs: nothing pooled, nothing saved beside the
    /// calibration, a pool file is refused.
    #[test]
    fn classical_keeps_no_runs() {
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        assert!(!p.engine_keeps_runs());
        assert!(p.pool_file().is_none());
        let ctx = CalibrationContext { engine: EngineKind::Landmarks, camera: "c".into(), frame_size: [640, 480], monitor_size: [1920, 1080] };
        assert!(p.load_pool(&saved::encode(&ctx, b"x")).is_err());
        p.reset_calibration();
        assert!(!p.is_calibrated());
    }

    #[test]
    fn config_maps_onto_gaze_core() {
        let mut cfg = Config::default();
        cfg.tracking.smoothing = 0.8;
        cfg.tracking.anchor_lost_ncc = 0.5;
        cfg.tracking.face_box_eye_y = 0.4;
        cfg.tracking.face_detect_hz = 4.0;
        cfg.tracking.calibration_min_points = 9;
        cfg.calibration.points = 5;
        let p = PipelineConfig::from_config(&cfg);
        assert_eq!(p.tracker.lost_ncc, 0.5);
        assert_eq!(p.tracker.face_box.eye_y, 0.4);
        assert_eq!(p.tracker.temporal, TemporalConfig::with_smoothing(0.8));
        assert_eq!(p.face_interval, 0.25);
        assert_eq!(p.calibration.min_targets, 5, "never more than the dots shown");
        assert_eq!(p.preview_key, cfg.hotkeys.toggle_preview.to_string());

        // Head-rotation (parallax) knobs.
        let d = PipelineConfig::from_config(&Config::default());
        assert_eq!((d.tracker.parallax_gain, d.tracker.max_parallax_shift), (1.0, 1.0));
        assert!(d.calibration.use_parallax);
        cfg.tracking.parallax_gain = 0.3;
        cfg.tracking.max_parallax_shift = 0.4;
        let p = PipelineConfig::from_config(&cfg);
        assert_eq!((p.tracker.parallax_gain, p.tracker.max_parallax_shift), (0.3, 0.4));
        assert!(p.calibration.use_parallax);
        cfg.tracking.use_parallax = false;
        let p = PipelineConfig::from_config(&cfg);
        assert!(!p.calibration.use_parallax, "new fits leave head rotation out");
        assert_eq!(p.tracker.parallax_gain, 0.0, "and a saved calibration's term is off");
    }

    #[test]
    fn rotated_rect_bounds() {
        let b = rot_rect_bounds(&RotRect { center: [10.0, 20.0], half_size: [4.0, 2.0], angle: 0.0 });
        assert_eq!((b.x, b.y, b.w, b.h), (6.0, 18.0, 8.0, 4.0));
        let b = rot_rect_bounds(&RotRect { center: [0.0, 0.0], half_size: [4.0, 2.0], angle: std::f32::consts::FRAC_PI_2 });
        assert!((b.w - 4.0).abs() < 1e-4 && (b.h - 8.0).abs() < 1e-4);
    }

    #[test]
    fn live_tuning_reaches_the_running_pipeline() {
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        let t = crate::backend::LiveTuning {
            smoothing: 0.8,
            min_confidence: 0.4,
            covariance_scale: 2.5,
            face_detect_hz: 4.0,
            preview_key: "Ctrl+F1".into(),
            calibrate_key: "Ctrl+F2".into(),
            recenter_key: "Ctrl+F3".into(),
            posture_model: crate::config::PostureModelSetting::Sharp,
            ..crate::backend::LiveTuning::from_config(&crate::config::Config::default())
        };
        // The classical tracker has no head movement setting: nothing to refit or save.
        assert_eq!(p.set_tuning(&t), None);
        let c = p.config();
        assert_eq!(c.tracker.temporal, TemporalConfig::with_smoothing(0.8));
        assert_eq!((c.min_confidence, c.covariance_scale, c.face_interval), (0.4, 2.5, 0.25));
        assert_eq!((c.preview_key.as_str(), c.calibrate_key.as_str(), c.recenter_key.as_str()), ("Ctrl+F1", "Ctrl+F2", "Ctrl+F3"));
        assert_eq!(c.posture_model, crate::config::PostureModelSetting::Sharp);
        // The same values as the config gives at start-up.
        let mut cfg = crate::config::Config::default();
        cfg.tracking.smoothing = 0.8;
        assert_eq!(crate::backend::LiveTuning::from_config(&cfg).smoothing, 0.8);
        assert_eq!(p.calibration_runs(), None, "nothing installed");
    }

    /// The quick re-centre's decisions that need no tracker: when the correction is kept off,
    /// and the refusals before any dot is shown.
    #[test]
    fn quick_recentre_decisions_and_refusals() {
        // A good calibration: dots within 0.05 are fine.
        assert_eq!(touch_up_verdict(0.2, 0.03), TouchUpVerdict::Improved);
        assert_eq!(touch_up_verdict(TOUCH_UP_FINE, 0.03), TouchUpVerdict::Improved);
        assert_eq!(touch_up_verdict(TOUCH_UP_FINE - 1e-4, 0.03), TouchUpVerdict::AlreadyFine);
        // A calibration typically off by 0.09: dots off by 0.08 are as good as it gets.
        assert_eq!(touch_up_verdict(0.08, 0.09), TouchUpVerdict::AlreadyFine);
        assert_eq!(touch_up_verdict(0.128, 0.09), TouchUpVerdict::Improved);
        assert_eq!(touch_up_verdict(f32::NAN, 0.03), TouchUpVerdict::Improved, "unknown is not 'fine'");
        assert_eq!(touch_up_verdict(0.04, f32::NAN), TouchUpVerdict::AlreadyFine);
        // "Now" is never quoted better than the calibration itself is.
        assert_eq!(touch_up_after(0.009, 0.09), 0.09);
        assert_eq!(touch_up_after(0.12, 0.09), 0.12);
        assert_eq!(touch_up_after(0.02, f32::NAN), 0.02);
        // Far off (the recorded camera move: 0.580 against a typical 0.09): a rough fix. Small
        // corrections keep the before/after card.
        assert!(touch_up_is_rough(0.58, 0.09));
        assert!(touch_up_is_rough(0.19, 0.09) && !touch_up_is_rough(0.17, 0.09));
        assert!(!touch_up_is_rough(0.09, 0.03), "never rough below twice the 'fine' limit");
        assert!(touch_up_is_rough(0.11, f32::NAN) && touch_up_is_rough(f32::NAN, 0.09));
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        assert!(!p.can_touch_up() && !p.wants_head_movement());
        let err = p.begin_touch_up().unwrap_err();
        assert_eq!(err, messages::touch_up_needs_calibration(&p.config().calibrate_key));
        assert!(!p.is_touching_up());
        assert!(p.finish_touch_up().is_err());
        assert!(!p.commit_touch_up());
        // No head-movement samples reach a tracker without the step, and nothing breaks.
        p.begin_calibration();
        p.begin_head_movement(13, [0.5, 0.5]);
        p.end_head_movement();
        p.cancel_calibration();
        assert!(p.setup_check().is_none());
    }

    #[test]
    fn face_detection_schedule() {
        let mut p = Pipeline::new(PipelineConfig { face_interval: 0.2, ..PipelineConfig::default() }, [1920, 1080]);
        assert!(p.needs_face(0.0), "first frame");
        assert!(!p.needs_face(0.1));
        assert!(p.needs_face(0.2));
        assert!(!p.needs_face(0.3));
        // Lost tracking makes the next frame due immediately.
        p.last_state = TrackingState::Tracking;
        p.face_due = false;
        let blank = GrayImage::new(64, 48);
        p.process(&blank, None, 0.31);
        assert!(p.needs_face(0.32));
        assert!(!p.needs_face(0.33));
        // A clock step backwards never stalls detection.
        assert!(p.needs_face(0.01));
    }

    #[test]
    fn no_calibration_without_a_run() {
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        assert!(p.finish_calibration().is_err());
        assert!(!p.commit_calibration() && !p.has_uncommitted_calibration());
        assert_eq!(p.end_target(0), None);
        p.cancel_calibration();
        assert!(!p.is_calibrated());
        let ev = p.process(&GrayImage::new(64, 48), None, 0.0);
        assert_eq!(ev.status, BackendStatus::NoFace);
        assert!(ev.estimate.is_none() && ev.preview.is_none());
        assert_eq!(p.context().unwrap().frame_size, [64, 48]);
        assert_eq!(p.context().unwrap().engine, EngineKind::Classical);
    }

    #[test]
    fn corrupt_saved_files_are_refused() {
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        assert!(p.load_saved(b"garbage").is_err());
        let ctx = CalibrationContext { engine: EngineKind::Classical, camera: "Cam".into(), frame_size: [640, 480], monitor_size: [1920, 1080] };
        let err = p.load_saved(&saved::encode(&ctx, b"not a gaze-core blob")).unwrap_err();
        assert!(!err.is_empty());
        assert!(!p.is_calibrated());
    }

    /// The colour switch: off by default, and even on it only matters for an engine that takes
    /// colour (the classical one does not), so no chroma is requested or passed on.
    #[test]
    fn colour_only_for_engines_that_take_it() {
        const { assert!(!TRACK_IN_COLOR, "colour in live tracking is off until it is shown to help") };
        let p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        assert!(!p.config().track_in_color && !p.wants_color());
        let p = Pipeline::new(PipelineConfig { track_in_color: true, ..PipelineConfig::default() }, [1920, 1080]);
        assert!(!p.wants_color(), "the classical tracker is gray only");
        assert_eq!((p.engine_kind(), p.engine_label()), (EngineKind::Classical, "classical"));
    }

    /// The readout names the tracker, after the capture info and before the quality numbers.
    #[test]
    fn preview_readout_names_the_engine() {
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        p.set_preview_enabled(true);
        p.set_capture_info(Some("64x48 30 fps".into()));
        p.set_engine_label("classical (fallback)");
        let ev = p.process(&GrayImage::new(64, 48), None, 0.0);
        assert_eq!(ev.preview.expect("due").info, "64x48 30 fps · classical (fallback) · looking for a face");
        p.set_preview_note(Some("no face detector: centre your face".into()));
        let ev = p.process(&GrayImage::new(64, 48), None, 1.0);
        assert_eq!(ev.preview.expect("due").info, "64x48 30 fps · classical (fallback) · no face detector: centre your face · looking for a face");
    }
}
