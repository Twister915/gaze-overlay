//! The seam between the application shell and a gaze source.
//!
//! The shell (UI thread) owns one `Box<dyn GazeBackend>` and drives it; a backend normally runs
//! its own worker thread(s) (camera capture, CV) and hands results over through
//! [`GazeBackend::poll`].
//!
//! # Threading contract
//!
//! * Every trait method is called **on the UI thread** and must return quickly (well under a
//!   millisecond is the goal; never block on the camera or on heavy maths). Do real work on
//!   your own thread and exchange data through a channel or `Mutex`.
//! * When new data is ready (an estimate, a status change, a preview frame, a calibration
//!   result) call [`UiWaker::wake`] from any thread. The shell blocks in its message loop when
//!   idle and only polls after a wake (or when it is rendering anyway). Wakes are coalesced, so
//!   calling `wake` for every camera frame is fine and cheap.
//! * The backend is `Send` so it can be constructed on another thread, but the shell only ever
//!   uses it from the UI thread.
//!
//! # Lifecycle
//!
//! 1. Constructed by [`crate::Integration::make_backend`] (before any window exists).
//! 2. [`start`](GazeBackend::start) once, with the waker, the target monitor and the shell
//!    clock. Open the camera here (asynchronously) and report [`BackendStatus::Starting`] until
//!    it delivers.
//! 3. [`poll`](GazeBackend::poll) repeatedly. [`set_target_monitor`](GazeBackend::set_target_monitor)
//!    when the monitor geometry changes. [`set_active`](GazeBackend::set_active) whenever the
//!    shell's need for gaze changes (release the camera while inactive). Calibration calls as
//!    described below.
//! 4. [`shutdown`](GazeBackend::shutdown) once at exit (also on the panic-unwind path via
//!    `Drop` of the shell). Stop and join your threads; release the camera.
//!
//! # Coordinates and time
//!
//! [`GazeEstimate::pos`] is normalized to the *target monitor*: `(0,0)` top-left, `(1,1)`
//! bottom-right, may fall slightly outside. `cov` is in normalized units² (x and y normalized by
//! width and height respectively).
//!
//! `timestamp` is the time the frame was **captured**, in seconds on the [`ShellClock`] passed
//! to `start` (the same clock the shell uses for rendering, decay and banners). The shell
//! weights each sample by the gap to the previous one and ages the gaze ring from it, so
//! timestamps must be increasing and must not lie in the future. A backend fed by
//! `gaze-capture` converts with [`ShellClock::convert_capture`].
//!
//! # Calibration protocol (driven by the UI)
//!
//! ```text
//! begin_calibration()
//!   for each target i (first is the screen centre):
//!       ... travel/settle phase: target moving, eyes settling, do NOT sample ...
//!       [i == 0 only] begin_reference()   // the centre dot has settled: (re)capture the head
//!                                         // reference; the dot waits until poll() reports
//!                                         // BackendUpdate::reference_ready, then settles again
//!       begin_target(i, pos)   // collect samples for target i from now
//!       end_target(i)          // stop collecting for target i
//! finish_calibration()         // fit the model; report the result via poll()
//!   ... BackendUpdate::calibration_result = Some(Ok(summary) | Err(reason)) ...
//! ```
//!
//! `begin_reference()` returns `false` when the backend has no such step (the default); the
//! shell then does not wait. If the reference does not arrive within
//! `calibration.reference_timeout_seconds` the shell shows [`crate::messages::no_eyes`] and
//! calls `cancel_calibration()`, unless the backend keeps runs going regardless
//! ([`GazeBackend::raw_recording`]), in which case every dot is shown in full anyway.
//!
//! Alongside these calls the shell reports every screen change through
//! [`GazeBackend::calibration_stage`] (default: ignored), for backends that label recordings.
//!
//! `cancel_calibration()` may come at any point after `begin_calibration()`, including while a
//! target is open (the shell calls `end_target` first) or while a result is being computed
//! (discard it). After cancel, keep using the previous calibration. Targets may repeat an index
//! only after a new `begin_calibration()`.
//!
//! `finish_calibration()` must not block: compute on your thread and deliver the result through
//! [`BackendUpdate::calibration_result`] (then call `wake`). The shell shows "Computing…" until it
//! arrives or `calibration.compute_timeout_seconds` passes.
//!
//! A backend may also deliver `Err(reason)` **early**, while targets are still being shown
//! (e.g. the eyes were never found at the first target). The shell then stops the run, shows
//! the reason and calls `cancel_calibration()`; no `finish_calibration()` follows.
//!
//! The shell only calls `begin_calibration()` while the status says
//! [`can_calibrate`](BackendStatus::can_calibrate); it first makes the backend active and
//! waits for the camera if necessary.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gaze_types::{FaceBox, GazeEstimate, GrayImage};

/// The shell's monotonic clock: seconds since an origin `Instant` fixed when the shell started.
///
/// Every time the shell handles (frame times, banner ages, heat decay, [`GazeEstimate::timestamp`])
/// is on this clock. Cheap to copy; give it to worker threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShellClock {
    origin: Instant,
}

impl Default for ShellClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ShellClock {
    /// A clock whose zero is now.
    pub fn new() -> Self {
        Self { origin: Instant::now() }
    }

    /// A clock whose zero is `origin`.
    pub fn starting_at(origin: Instant) -> Self {
        Self { origin }
    }

    /// The zero of this clock.
    pub fn origin(&self) -> Instant {
        self.origin
    }

    /// Seconds since the origin.
    pub fn now(&self) -> f64 {
        self.at(Instant::now())
    }

    /// `t` in seconds on this clock (negative before the origin).
    pub fn at(&self, t: Instant) -> f64 {
        match t.checked_duration_since(self.origin) {
            Some(d) => d.as_secs_f64(),
            None => -self.origin.duration_since(t).as_secs_f64(),
        }
    }

    /// Seconds to subtract from a `gaze-capture` timestamp (seconds since
    /// [`gaze_capture::clock_epoch`]) to put it on this clock.
    pub fn capture_offset(&self) -> f64 {
        gaze_capture::seconds_since_epoch(self.origin)
    }

    /// Converts a `gaze-capture` timestamp (e.g. `Frame::timestamp`, seconds since
    /// [`gaze_capture::clock_epoch`]) to seconds on this clock.
    pub fn convert_capture(&self, capture_seconds: f64) -> f64 {
        capture_to_shell(capture_seconds, self.capture_offset())
    }
}

/// Pure part of [`ShellClock::convert_capture`]: `capture - offset`, where `offset` is the shell
/// origin expressed on the capture clock.
pub fn capture_to_shell(capture_seconds: f64, offset: f64) -> f64 {
    capture_seconds - offset
}

/// High-level tracking state, shown in banners and the tray tooltip.
#[derive(Debug, Clone, PartialEq)]
pub enum BackendStatus {
    /// Opening the camera / loading models.
    Starting,
    /// Nothing needs gaze right now (heatmap hidden, no preview, not calibrating), so the camera
    /// is off. The shell re-activates the backend on demand.
    Paused,
    /// No usable camera. The string is a short, complete sentence saying why and what to do
    /// (shown to the user as is).
    NoCamera(String),
    /// Camera works but no face is visible.
    NoFace,
    /// Producing estimates with a valid calibration.
    Tracking,
    /// Producing (rough) estimates, but the user should calibrate.
    NeedsCalibration,
    /// The gaze source is the iPhone and it is not sending (off, not paired, not connected,
    /// quiet). The string says why and what to do. A calibration can still run (the webcam
    /// part works without the phone).
    NoPhone(String),
    /// Something failed; the string is shown to the user.
    Error(String),
}

impl BackendStatus {
    /// Short human-readable description.
    pub fn describe(&self) -> String {
        match self {
            Self::Starting => "Starting camera…".to_string(),
            Self::Paused => "Paused (camera off)".to_string(),
            Self::NoCamera(reason) => reason.clone(),
            Self::NoFace => "No face in view".to_string(),
            Self::Tracking => "Tracking".to_string(),
            Self::NeedsCalibration => "Needs calibration".to_string(),
            Self::Error(e) => e.clone(),
            Self::NoPhone(e) => e.clone(),
        }
    }

    /// True when calibration can be attempted.
    pub fn can_calibrate(&self) -> bool {
        matches!(self, Self::NoFace | Self::Tracking | Self::NeedsCalibration | Self::NoPhone(_))
    }

    /// True while the backend is (re)starting the camera, so a calibration request should wait
    /// for it rather than be refused.
    pub fn is_warming_up(&self) -> bool {
        matches!(self, Self::Starting | Self::Paused)
    }
}

impl fmt::Display for BackendStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

/// Colour of a preview marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MarkerColor {
    /// Neutral (white).
    #[default]
    White,
    /// Good / detected (green).
    Green,
    /// Warning (yellow).
    Yellow,
    /// Problem (red).
    Red,
    /// Secondary info (cyan).
    Cyan,
}

impl MarkerColor {
    /// Straight-alpha RGBA.
    pub fn rgba(self) -> [f32; 4] {
        match self {
            Self::White => [1.0, 1.0, 1.0, 0.95],
            Self::Green => [0.3, 1.0, 0.45, 0.95],
            Self::Yellow => [1.0, 0.85, 0.2, 0.95],
            Self::Red => [1.0, 0.3, 0.3, 0.95],
            Self::Cyan => [0.3, 0.9, 1.0, 0.95],
        }
    }
}

/// Debug overlay drawn on top of the camera preview, in **image pixel coordinates**.
#[derive(Debug, Clone, PartialEq)]
pub enum PreviewMarker {
    /// Rectangle outline (e.g. face box, eye regions).
    Rect {
        /// The rectangle.
        rect: FaceBox,
        /// Outline colour.
        color: MarkerColor,
    },
    /// Filled dot (e.g. landmarks, pupil centres).
    Point {
        /// Centre `[x, y]`.
        pos: [f32; 2],
        /// Dot colour.
        color: MarkerColor,
    },
    /// Circle outline (e.g. a fitted iris).
    Circle {
        /// Centre `[x, y]`.
        center: [f32; 2],
        /// Radius, image pixels.
        radius: f32,
        /// Outline colour.
        color: MarkerColor,
    },
    /// Thin line through `points` (e.g. an eyelid contour, a rotated crop), drawn as a dotted
    /// trace.
    Polyline {
        /// Vertices `[x, y]`.
        points: Vec<[f32; 2]>,
        /// Join the last vertex back to the first.
        closed: bool,
        /// Line colour.
        color: MarkerColor,
    },
}

/// A camera frame for the debug preview panel plus markers.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PreviewFrame {
    /// Grayscale image (any size; downscale large frames to ~320 px wide to save bandwidth).
    pub image: GrayImage,
    /// Overlays in image pixel coordinates.
    pub markers: Vec<PreviewMarker>,
    /// Optional one-line readout (tracking quality numbers) shown under the preview.
    pub info: String,
}

/// Calibration quality grade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationGrade {
    /// Mean error < 3% of the screen.
    Excellent,
    /// < 5%.
    Good,
    /// < 8%.
    Fair,
    /// Anything worse.
    Poor,
}

impl CalibrationGrade {
    /// Grade for a mean error in normalized units (suggested default mapping).
    pub fn from_mean_error(err: f32) -> Self {
        if !err.is_finite() {
            Self::Poor
        } else if err < 0.03 {
            Self::Excellent
        } else if err < 0.05 {
            Self::Good
        } else if err < 0.08 {
            Self::Fair
        } else {
            Self::Poor
        }
    }

    /// Display name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Excellent => "Excellent",
            Self::Good => "Good",
            Self::Fair => "Fair",
            Self::Poor => "Poor",
        }
    }
}

/// Outcome of a successful calibration.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSummary {
    /// Mean error between targets and fitted gaze, in normalized screen units
    /// (distance in a space where both axes span 0..1).
    pub mean_error: f32,
    /// Quality grade (use [`CalibrationGrade::from_mean_error`] unless you know better).
    pub grade: CalibrationGrade,
    /// Targets that contributed usable samples.
    pub points_used: usize,
    /// Targets shown.
    pub points_total: usize,
    /// Further lines for the result card, in order (e.g. how many calibration runs the result
    /// combines and what to do next).
    pub notes: Vec<String>,
    /// Set for a quick re-centre ([`GazeBackend::begin_touch_up`]) instead of a calibration.
    pub touch_up: Option<TouchUpSummary>,
    /// Leave-one-run-out error (normalized screen units): each run predicted by a calibration
    /// fitted on the others. Only for a calibration that combines two or more runs.
    pub run_out_error: Option<f32>,
}

/// What a quick re-centre found ([`CalibrationSummary::touch_up`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchUpSummary {
    /// Mean distance from the dots before (normalized screen units).
    pub before: f32,
    /// What the card may quote for "now" (never below the calibration's own typical error;
    /// not quoted at all when `rough`).
    pub after: f32,
    /// The correction is in use; false: the calibration was already close, so none is.
    pub applied: bool,
    /// The dots were off by much more than the calibration's typical error (see
    /// [`crate::pipeline::touch_up_is_rough`]): the correction is a rough fix whose remaining
    /// error the dots cannot measure, so the card quotes no "now" and advises recalibrating.
    pub rough: bool,
}

/// Everything that happened since the previous [`GazeBackend::poll`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackendUpdate {
    /// New estimates in chronological order (may be empty). Report estimates with
    /// `confidence == 0` only if you want them to count as "tracking lost"; they draw nothing.
    pub estimates: Vec<GazeEstimate>,
    /// Current status (always set, even if unchanged).
    pub status: BackendStatus,
    /// A new preview frame, if preview is enabled and one is ready.
    pub preview: Option<PreviewFrame>,
    /// Result of the last `finish_calibration`, delivered exactly once.
    pub calibration_result: Option<Result<CalibrationSummary, String>>,
    /// With a successful calibration result of the landmark tracker: the runs it was fitted on,
    /// for the comparison with the iPhone. The shell ignores it.
    pub webcam_runs: Option<crate::phone::compare::WebcamRuns>,
    /// The head reference requested by the latest [`GazeBackend::begin_reference`] of the
    /// current run has been captured. A level, not an event: keep reporting `true` until the run
    /// ends or the reference is requested again.
    pub reference_ready: bool,
    /// A one-time message for a warning banner (e.g. which tracker runs as a fallback).
    pub notice: Option<String>,
    /// A one-time message: the camera seems to have moved since the calibration.
    pub camera_moved: Option<String>,
}

impl BackendUpdate {
    /// An update carrying only a status.
    pub fn status(status: BackendStatus) -> Self {
        Self { estimates: Vec::new(), status, preview: None, calibration_result: None, webcam_runs: None, reference_ready: false, notice: None, camera_moved: None }
    }
}

/// What the settings window shows about the running backend ([`GazeBackend::info`]). `None`
/// fields are not known (yet).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BackendInfo {
    /// The camera's name.
    pub camera: Option<String>,
    /// The capture mode in use, e.g. `"1920x1080 NV12 at 30 fps"`.
    pub mode: Option<String>,
    /// The frame rate the camera actually delivers.
    pub fps: Option<f64>,
    /// The tracker in use, e.g. `"landmarks"` or `"classical (fallback)"`.
    pub tracker: Option<String>,
    /// Why the tracker in use is not the one asked for.
    pub tracker_note: Option<String>,
    /// A calibration is in use.
    pub calibrated: Option<bool>,
    /// Calibration runs combined in it (trackers that pool runs).
    pub runs: Option<usize>,
    /// The tracker combines calibration runs ("Add another run").
    pub keeps_runs: bool,
    /// Calibration runs end with the head-movement step.
    pub head_movement: bool,
    /// A quick re-centre is possible now (a calibration is in use and the tracker has one).
    pub touch_up: bool,
    /// The head movement setting the calibration in use was made with (`"steady"`/`"sharp"`).
    pub posture_model: Option<&'static str>,
    /// Where the live gaze comes from.
    pub source: crate::config::GazeSource,
    /// The iPhone input, when the backend has one.
    pub phone: Option<crate::phone::worker::PhoneState>,
    /// The last like-for-like comparison of the webcam and the iPhone since the app started.
    pub comparison: Option<crate::phone::compare::Comparison>,
}

/// The settings a running backend takes without a restart ([`GazeBackend::set_tuning`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LiveTuning {
    /// `[tracking] smoothing`.
    pub smoothing: f32,
    /// `[tracking] min_confidence`.
    pub min_confidence: f32,
    /// `[tracking] covariance_scale`.
    pub covariance_scale: f32,
    /// `[tracking] face_detect_hz`.
    pub face_detect_hz: f32,
    /// Hotkey text in messages: camera preview.
    pub preview_key: String,
    /// Hotkey text in messages: calibrate.
    pub calibrate_key: String,
    /// Hotkey text in messages: quick re-centre.
    pub recenter_key: String,
    /// `[tracking] posture_model` (a change refits the saved calibration runs).
    pub posture_model: crate::config::PostureModelSetting,
    /// `[phone] enabled`.
    pub phone_enabled: bool,
    /// `[phone] port`.
    pub phone_port: u16,
    /// `[phone] source`.
    pub gaze_source: crate::config::GazeSource,
    /// `[calibration] compute_timeout_seconds`: how long the shell waits for a result.
    pub compute_timeout_seconds: f32,
}

impl LiveTuning {
    /// From the config.
    pub fn from_config(cfg: &crate::config::Config) -> Self {
        let t = &cfg.tracking;
        Self {
            smoothing: t.smoothing,
            min_confidence: t.min_confidence,
            covariance_scale: t.covariance_scale,
            face_detect_hz: t.face_detect_hz,
            preview_key: cfg.hotkeys.toggle_preview.to_string(),
            calibrate_key: cfg.hotkeys.calibrate.to_string(),
            recenter_key: cfg.hotkeys.recenter.to_string(),
            posture_model: t.posture_model,
            phone_enabled: cfg.phone.enabled,
            phone_port: u16::try_from(cfg.phone.port).unwrap_or(gaze_phone::DEFAULT_PORT),
            gaze_source: cfg.phone.source,
            compute_timeout_seconds: cfg.calibration.compute_timeout_seconds,
        }
    }
}

/// What the calibration screen shows, reported through [`GazeBackend::calibration_stage`]
/// whenever it changes. Positions are normalized to the target monitor.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationStage {
    /// The instructions card. Carries the run's plan.
    Intro {
        /// Dot positions in presentation order.
        targets: Vec<[f32; 2]>,
        /// Seconds the instructions are shown.
        intro_seconds: f64,
        /// Seconds each dot moves/settles before collecting.
        travel_seconds: f64,
        /// Seconds each dot collects.
        collect_seconds: f64,
        /// Longest wait for the head reference at the first dot.
        reference_timeout_seconds: f64,
    },
    /// Dot `index` is moving to `pos` and settling (no samples).
    Travel {
        /// Dot index.
        index: usize,
        /// Where it is going.
        pos: [f32; 2],
    },
    /// The first dot waits for the head reference.
    WaitReference {
        /// Dot index (0).
        index: usize,
        /// Its position.
        pos: [f32; 2],
    },
    /// Dot `index` collects samples.
    Collect {
        /// Dot index.
        index: usize,
        /// Its position.
        pos: [f32; 2],
    },
    /// The head-movement step: the user keeps looking at the dot at `pos` and moves the head.
    Posture {
        /// Dot index (one past the last calibration dot).
        index: usize,
        /// Its position.
        pos: [f32; 2],
    },
    /// A quick re-centre's dot `index` collects samples.
    TouchUp {
        /// Dot index.
        index: usize,
        /// Its position.
        pos: [f32; 2],
    },
    /// Waiting for the fit.
    Computing,
    /// The result card (success or failure).
    Result,
    /// The calibration screen closed (finished or cancelled).
    Closed,
}

impl CalibrationStage {
    /// Short label for logs and CSV files: `intro`, `travel`, `wait_reference`, `collect`,
    /// `posture`, `touchup`, `computing`, `result` or `closed`.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Intro { .. } => "intro",
            Self::Travel { .. } => "travel",
            Self::WaitReference { .. } => "wait_reference",
            Self::Collect { .. } => "collect",
            Self::Posture { .. } => "posture",
            Self::TouchUp { .. } => "touchup",
            Self::Computing => "computing",
            Self::Result => "result",
            Self::Closed => "closed",
        }
    }

    /// The dot shown, if any.
    pub fn target(&self) -> Option<(usize, [f32; 2])> {
        match *self {
            Self::Travel { index, pos }
            | Self::WaitReference { index, pos }
            | Self::Collect { index, pos }
            | Self::Posture { index, pos }
            | Self::TouchUp { index, pos } => Some((index, pos)),
            _ => None,
        }
    }
}

/// Physical geometry of the monitor the overlay covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetMonitor {
    /// Left edge in virtual-desktop physical pixels.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Width in physical pixels.
    pub width: u32,
    /// Height in physical pixels.
    pub height: u32,
    /// Effective DPI (96 = 100% scaling).
    pub dpi: u32,
}

impl TargetMonitor {
    /// Normalizes a virtual-desktop pixel position to this monitor (`(0,0)` top-left).
    pub fn normalize(&self, x: i32, y: i32) -> [f32; 2] {
        [
            (x - self.left) as f32 / self.width.max(1) as f32,
            (y - self.top) as f32 / self.height.max(1) as f32,
        ]
    }

    /// True if the virtual-desktop pixel lies on this monitor.
    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.left && y >= self.top && i64::from(x) < i64::from(self.left) + i64::from(self.width) && i64::from(y) < i64::from(self.top) + i64::from(self.height)
    }
}

/// Wakes the UI thread's message loop. Cheap, thread-safe, coalescing. Clone freely.
#[derive(Clone)]
pub struct UiWaker {
    inner: Arc<WakerInner>,
}

struct WakerInner {
    pending: AtomicBool,
    post: Box<dyn Fn() + Send + Sync>,
}

impl UiWaker {
    /// Creates a waker that runs `post` (e.g. `PostMessageW` to the shell's window) when a wake
    /// is not already pending.
    pub fn new(post: impl Fn() + Send + Sync + 'static) -> Self {
        Self { inner: Arc::new(WakerInner { pending: AtomicBool::new(false), post: Box::new(post) }) }
    }

    /// A waker that does nothing (tests, CLI tools).
    pub fn noop() -> Self {
        Self::new(|| {})
    }

    /// Requests a poll on the UI thread. Coalesced: at most one wake is outstanding.
    pub fn wake(&self) {
        if !self.inner.pending.swap(true, Ordering::AcqRel) {
            (self.inner.post)();
        }
    }

    /// Called by the shell right **before** it polls the backend, so data arriving during or
    /// after the poll triggers a new wake. Backends never need to call this.
    pub fn acknowledge(&self) {
        self.inner.pending.store(false, Ordering::Release);
    }
}

impl fmt::Debug for UiWaker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UiWaker").field("pending", &self.inner.pending.load(Ordering::Relaxed)).finish()
    }
}

/// A gaze source driven by the shell. See the module docs for the full contract.
pub trait GazeBackend: Send {
    /// Short name for logs (e.g. `"simulated"`, `"webcam"`).
    fn name(&self) -> &str;

    /// Called once before the first poll. Keep the waker and the clock; start your threads.
    /// [`GazeEstimate::timestamp`] must be on `clock`.
    fn start(&mut self, waker: UiWaker, monitor: TargetMonitor, clock: ShellClock);

    /// The overlay moved to another monitor or the resolution/DPI changed.
    fn set_target_monitor(&mut self, monitor: TargetMonitor);

    /// Whether anything currently needs gaze (heatmap shown, calibration running or preview
    /// on). While inactive a camera backend should release the camera (webcam light off) and
    /// report [`BackendStatus::Paused`]; it reopens it when activated again. Backends start
    /// active; the shell calls this right after `start` and on every change. Non-blocking.
    fn set_active(&mut self, active: bool) {
        let _ = active;
    }

    /// Non-blocking: everything new since the previous call.
    fn poll(&mut self) -> BackendUpdate;

    /// A calibration run starts (intro text is showing).
    fn begin_calibration(&mut self);

    /// The first (centre) dot has settled: (re)start capturing the head reference and report
    /// [`BackendUpdate::reference_ready`] once it is captured. Returns `false` if this backend
    /// has no such step (the default), so the shell does not wait.
    fn begin_reference(&mut self) -> bool {
        false
    }

    /// The calibration screen changed (see [`CalibrationStage`]). Purely informational; the
    /// protocol calls above are what matter. Default: ignored.
    fn calibration_stage(&mut self, stage: &CalibrationStage) {
        let _ = stage;
    }

    /// The folder raw camera recordings go to, when raw recording is on. Calibration runs then
    /// never stop early: every dot is shown in full even without a head reference. Default:
    /// `None`.
    fn raw_recording(&self) -> Option<&std::path::Path> {
        None
    }

    /// Start collecting samples for target `index` at normalized `pos`.
    fn begin_target(&mut self, index: usize, pos: [f32; 2]);

    /// Stop collecting samples for target `index`.
    fn end_target(&mut self, index: usize);

    /// After the last target, when [`BackendInfo::head_movement`] is set and the step is
    /// switched on: the user keeps looking at `pos` (shown as dot `index`) and moves the head
    /// until [`Self::end_head_movement`]. Default: ignored.
    fn begin_head_movement(&mut self, index: usize, pos: [f32; 2]) {
        let _ = (index, pos);
    }

    /// The head-movement step is over. Default: ignored.
    fn end_head_movement(&mut self) {}

    /// A quick re-centre starts instead of a calibration run (when [`BackendInfo::touch_up`]
    /// says one is possible): the dots follow through `begin_target` / `end_target`, then
    /// `finish_calibration` delivers a [`CalibrationSummary`] with
    /// [`touch_up`](CalibrationSummary::touch_up) set; `cancel_calibration` keeps the
    /// calibration as it was. Default: ignored (the shell checks `info().touch_up` first).
    fn begin_touch_up(&mut self) {}

    /// All targets shown; fit the model and deliver the result through `poll` (non-blocking).
    fn finish_calibration(&mut self);

    /// Abort the current calibration run; discard partial data and any pending result.
    fn cancel_calibration(&mut self);

    /// Enable/disable producing [`PreviewFrame`]s (disabled initially).
    fn set_preview_enabled(&mut self, enabled: bool);

    /// "Reset calibration": forget the calibration and every saved calibration run of the
    /// tracker in use (files included). A run in progress is cancelled. Default: nothing to
    /// forget.
    fn reset_calibration(&mut self) {}

    /// Settings that changed while running (settings window): apply them without a restart.
    /// Default: ignored (the shell restarts the backend for everything else).
    fn set_tuning(&mut self, tuning: &LiveTuning) {
        let _ = tuning;
    }

    /// For the settings window: camera, mode, measured rate, tracker, calibration. Cheap (a
    /// copy of what the worker last published). Default: nothing known.
    fn info(&self) -> BackendInfo {
        BackendInfo::default()
    }

    /// The iPhone pairing file changed (paired, re-paired or unpaired in the settings window).
    /// Default: no iPhone input.
    fn phone_pairing_changed(&mut self) {}

    /// Whether the settings window's iPhone tab is open (the phone may connect then, to show
    /// its status). Default: no iPhone input.
    fn set_phone_wanted(&mut self, wanted: bool) {
        let _ = wanted;
    }

    /// Stop threads and release the camera. Called once at exit; must not take long (< 1 s).
    fn shutdown(&mut self) {}
}

/// Backend used when no real gaze source is available: reports [`BackendStatus::NoCamera`].
#[derive(Debug, Clone)]
pub struct UnavailableBackend {
    reason: String,
    pending_result: bool,
}

impl UnavailableBackend {
    /// Creates a backend that always reports `NoCamera(reason)`.
    pub fn new(reason: impl Into<String>) -> Self {
        Self { reason: reason.into(), pending_result: false }
    }
}

impl GazeBackend for UnavailableBackend {
    fn name(&self) -> &str {
        "unavailable"
    }
    fn start(&mut self, _waker: UiWaker, _monitor: TargetMonitor, _clock: ShellClock) {}
    fn set_target_monitor(&mut self, _monitor: TargetMonitor) {}
    fn poll(&mut self) -> BackendUpdate {
        let mut u = BackendUpdate::status(BackendStatus::NoCamera(self.reason.clone()));
        if std::mem::take(&mut self.pending_result) {
            u.calibration_result = Some(Err(self.reason.clone()));
        }
        u
    }
    fn begin_calibration(&mut self) {}
    fn begin_target(&mut self, _index: usize, _pos: [f32; 2]) {}
    fn end_target(&mut self, _index: usize) {}
    fn finish_calibration(&mut self) {
        self.pending_result = true;
    }
    fn cancel_calibration(&mut self) {
        self.pending_result = false;
    }
    fn set_preview_enabled(&mut self, _enabled: bool) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn calibration_stage_labels_and_targets() {
        let intro = CalibrationStage::Intro { targets: vec![[0.5, 0.5]], intro_seconds: 4.0, travel_seconds: 0.8, collect_seconds: 1.0, reference_timeout_seconds: 10.0 };
        let cases = [
            (intro, "intro", None),
            (CalibrationStage::Travel { index: 2, pos: [0.1, 0.9] }, "travel", Some((2, [0.1, 0.9]))),
            (CalibrationStage::WaitReference { index: 0, pos: [0.5, 0.5] }, "wait_reference", Some((0, [0.5, 0.5]))),
            (CalibrationStage::Collect { index: 3, pos: [0.9, 0.1] }, "collect", Some((3, [0.9, 0.1]))),
            (CalibrationStage::Computing, "computing", None),
            (CalibrationStage::Result, "result", None),
            (CalibrationStage::Closed, "closed", None),
        ];
        for (stage, label, target) in cases {
            assert_eq!((stage.label(), stage.target()), (label, target), "{stage:?}");
        }
        // The protocol additions default to "no head reference, no raw recording".
        let mut b = UnavailableBackend::new("test");
        assert!(!b.begin_reference());
        b.calibration_stage(&CalibrationStage::Computing);
        assert!(b.raw_recording().is_none());
        assert!(!BackendUpdate::status(BackendStatus::Tracking).reference_ready);
    }

    #[test]
    fn waker_coalesces_until_acknowledged() {
        let count = Arc::new(AtomicUsize::new(0));
        let c = count.clone();
        let w = UiWaker::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
        });
        w.wake();
        w.wake();
        w.clone().wake();
        assert_eq!(count.load(Ordering::SeqCst), 1);
        w.acknowledge();
        w.wake();
        assert_eq!(count.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn waker_works_across_threads() {
        let count = Arc::new(AtomicUsize::new(0));
        let c = count.clone();
        let w = UiWaker::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let w = w.clone();
                std::thread::spawn(move || {
                    for _ in 0..100 {
                        w.wake();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn grades() {
        assert_eq!(CalibrationGrade::from_mean_error(0.01), CalibrationGrade::Excellent);
        assert_eq!(CalibrationGrade::from_mean_error(0.04), CalibrationGrade::Good);
        assert_eq!(CalibrationGrade::from_mean_error(0.07), CalibrationGrade::Fair);
        assert_eq!(CalibrationGrade::from_mean_error(0.2), CalibrationGrade::Poor);
        assert_eq!(CalibrationGrade::from_mean_error(f32::NAN), CalibrationGrade::Poor);
    }

    #[test]
    fn capture_timestamps_convert_to_the_shell_clock() {
        use std::time::Duration;
        // Pure conversion.
        assert_eq!(capture_to_shell(10.5, 2.0), 8.5);
        assert_eq!(capture_to_shell(1.0, 3.0), -2.0);
        // The same Instant expressed on both clocks agrees, whether the shell started before or
        // after the capture crate's epoch was pinned.
        let epoch = gaze_capture::clock_epoch();
        for origin in [epoch + Duration::from_millis(1500), epoch.checked_sub(Duration::from_millis(700)).unwrap_or(epoch)] {
            let clock = ShellClock::starting_at(origin);
            for t in [origin, origin + Duration::from_millis(16), origin + Duration::from_secs(3600)] {
                let via_capture = clock.convert_capture(gaze_capture::seconds_since_epoch(t));
                assert!((via_capture - clock.at(t)).abs() < 1e-6, "{via_capture} vs {}", clock.at(t));
            }
        }
        // A frame captured "now" is (about) the shell's now, never in its future by more than
        // rounding.
        let clock = ShellClock::new();
        let shell_now = clock.now();
        let frame = clock.convert_capture(gaze_capture::now_seconds());
        assert!(frame >= shell_now - 1e-6 && frame - shell_now < 0.5, "{frame} vs {shell_now}");
        assert!(clock.at(clock.origin()) == 0.0);
    }

    #[test]
    fn status_text_is_the_reason_itself() {
        assert_eq!(BackendStatus::NoCamera("Camera is in use by another app.".into()).describe(), "Camera is in use by another app.");
        assert!(BackendStatus::Paused.is_warming_up() && BackendStatus::Starting.is_warming_up());
        assert!(!BackendStatus::Paused.can_calibrate());
    }

    #[test]
    fn target_monitor_maths() {
        let m = TargetMonitor { left: -1920, top: 0, width: 1920, height: 1080, dpi: 96 };
        assert_eq!(m.normalize(-1920, 0), [0.0, 0.0]);
        assert_eq!(m.normalize(-960, 540), [0.5, 0.5]);
        assert!(m.contains(-1, 1079));
        assert!(!m.contains(0, 0));
        assert!(!m.contains(-1921, 0));
    }

    #[test]
    fn unavailable_backend_reports_no_camera_and_fails_calibration() {
        let mut b = UnavailableBackend::new("not integrated");
        assert!(matches!(b.poll().status, BackendStatus::NoCamera(_)));
        assert!(!b.poll().status.can_calibrate());
        b.finish_calibration();
        assert!(matches!(b.poll().calibration_result, Some(Err(_))));
        assert!(b.poll().calibration_result.is_none());
    }
}
