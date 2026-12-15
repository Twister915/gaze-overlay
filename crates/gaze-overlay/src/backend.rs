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
//! 2. [`start`](GazeBackend::start) once, with the waker and the target monitor. Open the
//!    camera here (asynchronously) and report [`BackendStatus::Starting`] until it delivers.
//! 3. [`poll`](GazeBackend::poll) repeatedly. [`set_target_monitor`](GazeBackend::set_target_monitor)
//!    when the monitor geometry changes. Calibration calls as described below.
//! 4. [`shutdown`](GazeBackend::shutdown) once at exit (also on the panic-unwind path via
//!    `Drop` of the shell). Stop and join your threads; release the camera.
//!
//! # Coordinates
//!
//! [`GazeEstimate::pos`] is normalized to the *target monitor*: `(0,0)` top-left, `(1,1)`
//! bottom-right, may fall slightly outside. `cov` is in normalized units² (x and y normalized by
//! width and height respectively). `timestamp` is seconds on any monotonic clock of your choice;
//! the shell only uses differences between consecutive estimates (to weight samples by the
//! time they represent), so they must be increasing and in seconds.
//!
//! # Calibration protocol (driven by the UI)
//!
//! ```text
//! begin_calibration()
//!   for each target i (first is the screen centre):
//!       ... travel/settle phase: target moving, eyes settling, do NOT sample ...
//!       begin_target(i, pos)   // collect samples for target i from now
//!       end_target(i)          // stop collecting for target i
//! finish_calibration()         // fit the model; report the result via poll()
//!   ... BackendUpdate::calibration_result = Some(Ok(summary) | Err(reason)) ...
//! ```
//!
//! `cancel_calibration()` may come at any point after `begin_calibration()`, including while a
//! target is open (the shell calls `end_target` first) or while a result is being computed
//! (discard it). After cancel, keep using the previous calibration. Targets may repeat an index
//! only after a new `begin_calibration()`.
//!
//! `finish_calibration()` must not block: compute on your thread and deliver the result through
//! [`BackendUpdate::calibration_result`] (then call `wake`). The shell shows "Computing…" until it
//! arrives or `calibration.compute_timeout_seconds` passes.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gaze_types::{FaceBox, GazeEstimate, GrayImage};

/// High-level tracking state, shown in banners and the tray tooltip.
#[derive(Debug, Clone, PartialEq)]
pub enum BackendStatus {
    /// Opening the camera / loading models.
    Starting,
    /// No usable camera. The string says why (shown to the user).
    NoCamera(String),
    /// Camera works but no face is visible.
    NoFace,
    /// Producing estimates with a valid calibration.
    Tracking,
    /// Producing (rough) estimates, but the user should calibrate.
    NeedsCalibration,
    /// Something failed; the string is shown to the user.
    Error(String),
}

impl BackendStatus {
    /// Short human-readable description.
    pub fn describe(&self) -> String {
        match self {
            Self::Starting => "Starting camera…".to_string(),
            Self::NoCamera(reason) => format!("Camera not found: {reason}"),
            Self::NoFace => "No face detected".to_string(),
            Self::Tracking => "Tracking".to_string(),
            Self::NeedsCalibration => "Needs calibration".to_string(),
            Self::Error(e) => format!("Error: {e}"),
        }
    }

    /// True when calibration can be attempted.
    pub fn can_calibrate(&self) -> bool {
        matches!(self, Self::NoFace | Self::Tracking | Self::NeedsCalibration)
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
}

/// A camera frame for the debug preview panel plus markers.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PreviewFrame {
    /// Grayscale image (any size; downscale large frames to ~320 px wide to save bandwidth).
    pub image: GrayImage,
    /// Overlays in image pixel coordinates.
    pub markers: Vec<PreviewMarker>,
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
}

impl BackendUpdate {
    /// An update carrying only a status.
    pub fn status(status: BackendStatus) -> Self {
        Self { estimates: Vec::new(), status, preview: None, calibration_result: None }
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

    /// Called once before the first poll. Keep the waker; start your threads.
    fn start(&mut self, waker: UiWaker, monitor: TargetMonitor);

    /// The overlay moved to another monitor or the resolution/DPI changed.
    fn set_target_monitor(&mut self, monitor: TargetMonitor);

    /// Non-blocking: everything new since the previous call.
    fn poll(&mut self) -> BackendUpdate;

    /// A calibration run starts (intro text is showing).
    fn begin_calibration(&mut self);

    /// Start collecting samples for target `index` at normalized `pos`.
    fn begin_target(&mut self, index: usize, pos: [f32; 2]);

    /// Stop collecting samples for target `index`.
    fn end_target(&mut self, index: usize);

    /// All targets shown; fit the model and deliver the result through `poll` (non-blocking).
    fn finish_calibration(&mut self);

    /// Abort the current calibration run; discard partial data and any pending result.
    fn cancel_calibration(&mut self);

    /// Enable/disable producing [`PreviewFrame`]s (disabled initially).
    fn set_preview_enabled(&mut self, enabled: bool);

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
    fn start(&mut self, _waker: UiWaker, _monitor: TargetMonitor) {}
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
