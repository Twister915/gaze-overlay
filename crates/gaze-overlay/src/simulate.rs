//! `--simulate`: a fully functional fake gaze source. Gaze follows the mouse cursor with
//! Gaussian noise and a matching covariance; before calibration it carries a small systematic
//! offset (so calibrating visibly "fixes" it); calibration always succeeds with a plausible
//! error; a synthetic camera preview with face/eye markers is produced when enabled.
//!
//! The logic lives in [`SimCore`] (pure, time injected, unit-tested); [`SimulatedBackend`]
//! runs it on a worker thread at `simulate.rate_hz` and implements [`GazeBackend`].

use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use gaze_types::{FaceBox, GazeEstimate, GrayImage};

use crate::backend::{
    BackendStatus, BackendUpdate, CalibrationGrade, CalibrationSummary, GazeBackend, MarkerColor, PreviewFrame, PreviewMarker,
    ShellClock, TargetMonitor, UiWaker,
};
use crate::calibration::XorShift64;
use crate::config::SimulateConfig;

/// Seconds reported as `Starting` after start.
pub const STARTUP_SECONDS: f64 = 0.5;
/// Delay before the fake calibration result arrives.
pub const COMPUTE_SECONDS: f64 = 0.6;
/// Preview frame interval.
pub const PREVIEW_INTERVAL: f64 = 0.1;
/// Preview size.
pub const PREVIEW_SIZE: (u32, u32) = (160, 120);
/// Systematic offset before calibration (normalized).
pub const UNCALIBRATED_BIAS: [f32; 2] = [0.035, -0.025];
/// Seconds of "face in view" (cursor on the monitor) the fake head reference takes.
pub const REFERENCE_SECONDS: f64 = 0.4;

/// Source of cursor positions (physical pixels).
pub type CursorFn = Box<dyn FnMut() -> Option<[i32; 2]> + Send>;

/// What one tick produced.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SimOutput {
    /// New estimate, if tracking.
    pub estimate: Option<GazeEstimate>,
    /// New preview frame.
    pub preview: Option<PreviewFrame>,
    /// Calibration result that became ready.
    pub result: Option<Result<CalibrationSummary, String>>,
}

/// The simulation state machine.
#[derive(Debug, Clone)]
pub struct SimCore {
    cfg: SimulateConfig,
    rng: XorShift64,
    start: f64,
    monitor: TargetMonitor,
    status: BackendStatus,
    calibrated: bool,
    calibrating: bool,
    open_target: Option<usize>,
    targets_done: usize,
    finish_at: Option<f64>,
    preview_enabled: bool,
    last_preview: f64,
    last_cursor: Option<[i32; 2]>,
    /// Face-in-view time accumulated towards the requested head reference.
    reference_progress: Option<f64>,
    reference_ready: bool,
    last_tick: Option<f64>,
}

impl SimCore {
    /// New simulation started at `now`.
    pub fn new(cfg: SimulateConfig, monitor: TargetMonitor, now: f64, seed: u64) -> Self {
        Self {
            cfg,
            rng: XorShift64::new(seed),
            start: now,
            monitor,
            status: BackendStatus::Starting,
            calibrated: false,
            calibrating: false,
            open_target: None,
            targets_done: 0,
            finish_at: None,
            preview_enabled: false,
            last_preview: f64::NEG_INFINITY,
            last_cursor: None,
            reference_progress: None,
            reference_ready: false,
            last_tick: None,
        }
    }

    /// `begin_reference`: the fake reference is ready after [`REFERENCE_SECONDS`] with the
    /// cursor on the monitor (the simulated "face in view"); never while it is off.
    pub fn begin_reference(&mut self) {
        if self.calibrating {
            self.reference_progress = Some(0.0);
            self.reference_ready = false;
        }
    }

    /// True once the requested reference is "captured".
    pub fn reference_ready(&self) -> bool {
        self.reference_ready
    }

    /// Current status.
    pub fn status(&self) -> &BackendStatus {
        &self.status
    }

    /// True after a successful calibration.
    pub fn is_calibrated(&self) -> bool {
        self.calibrated
    }

    /// Updates the monitor geometry.
    pub fn set_monitor(&mut self, m: TargetMonitor) {
        self.monitor = m;
    }

    /// Enables/disables preview frames.
    pub fn set_preview_enabled(&mut self, on: bool) {
        self.preview_enabled = on;
        if on {
            self.last_preview = f64::NEG_INFINITY;
        }
    }

    /// `begin_calibration`.
    pub fn begin_calibration(&mut self) {
        self.calibrating = true;
        self.open_target = None;
        self.targets_done = 0;
        self.finish_at = None;
        self.reference_progress = None;
        self.reference_ready = false;
    }

    /// `begin_target`.
    pub fn begin_target(&mut self, index: usize) {
        if self.calibrating {
            self.open_target = Some(index);
        }
    }

    /// `end_target`.
    pub fn end_target(&mut self, index: usize) {
        if self.calibrating && self.open_target == Some(index) {
            self.open_target = None;
            self.targets_done += 1;
        }
    }

    /// `finish_calibration` at `now`.
    pub fn finish_calibration(&mut self, now: f64) {
        if self.calibrating {
            self.calibrating = false;
            self.finish_at = Some(now + COMPUTE_SECONDS);
        }
    }

    /// `cancel_calibration`.
    pub fn cancel_calibration(&mut self) {
        self.calibrating = false;
        self.open_target = None;
        self.finish_at = None;
        self.reference_progress = None;
        self.reference_ready = false;
    }

    fn make_result(&mut self) -> Result<CalibrationSummary, String> {
        if self.targets_done == 0 {
            return Err("no calibration points were collected".to_string());
        }
        let jitter = 1.0 + 0.15 * self.rng.next_gaussian().clamp(-2.0, 2.0);
        let err = (self.cfg.calibration_error * jitter).max(0.002);
        Ok(CalibrationSummary {
            mean_error: err,
            grade: CalibrationGrade::from_mean_error(err),
            points_used: self.targets_done,
            points_total: self.targets_done,
            notes: Vec::new(),
            touch_up: None,
            run_out_error: None,
        })
    }

    /// Advances to `now` with the current cursor position.
    pub fn tick(&mut self, now: f64, cursor: Option<[i32; 2]>) -> SimOutput {
        let mut out = SimOutput::default();
        if let Some(t) = self.finish_at
            && now >= t
        {
            self.finish_at = None;
            let r = self.make_result();
            if r.is_ok() {
                self.calibrated = true;
            }
            out.result = Some(r);
        }
        let on_monitor = cursor.filter(|c| self.monitor.contains(c[0], c[1]));
        if on_monitor.is_some() {
            self.last_cursor = on_monitor;
        }
        let dt = self.last_tick.map_or(0.0, |l| (now - l).clamp(0.0, 0.5));
        self.last_tick = Some(now);
        if let Some(p) = &mut self.reference_progress
            && self.calibrating
            && on_monitor.is_some()
        {
            *p += dt;
            if *p >= REFERENCE_SECONDS {
                self.reference_progress = None;
                self.reference_ready = true;
            }
        }
        self.status = if now - self.start < STARTUP_SECONDS {
            BackendStatus::Starting
        } else if on_monitor.is_none() {
            BackendStatus::NoFace
        } else if !self.calibrated {
            BackendStatus::NeedsCalibration
        } else {
            BackendStatus::Tracking
        };

        if let (Some(c), false) = (on_monitor, matches!(self.status, BackendStatus::Starting)) {
            out.estimate = Some(self.estimate(now, c));
        }
        if self.preview_enabled && now - self.last_preview >= PREVIEW_INTERVAL && now - self.start >= STARTUP_SECONDS {
            self.last_preview = now;
            out.preview = Some(self.preview(on_monitor.is_some()));
        }
        out
    }

    fn estimate(&mut self, now: f64, c: [i32; 2]) -> GazeEstimate {
        let p = self.monitor.normalize(c[0], c[1]);
        let bias = if self.calibrated { [0.0, 0.0] } else { UNCALIBRATED_BIAS };
        let aspect = self.monitor.width.max(1) as f32 / self.monitor.height.max(1) as f32;
        // Noise/sigma are fractions of the screen height; x is normalized by width.
        let ny = self.cfg.noise;
        let nx = ny / aspect;
        let pos = [p[0] + bias[0] + nx * self.rng.next_gaussian(), p[1] + bias[1] + ny * self.rng.next_gaussian()];
        let sy = self.cfg.sigma * if self.calibrated { 1.0 } else { 1.5 };
        let sx = sy / aspect;
        let conf = 0.7 + 0.3 * self.rng.next_f32();
        GazeEstimate { pos, cov: [[sx * sx, 0.0], [0.0, sy * sy]], confidence: conf, timestamp: now }
    }

    /// Synthetic camera frame: a soft face that shifts with the cursor, darker eyes.
    fn preview(&mut self, face: bool) -> PreviewFrame {
        let (w, h) = PREVIEW_SIZE;
        let gaze = self.last_cursor.map(|c| self.monitor.normalize(c[0], c[1])).unwrap_or([0.5, 0.5]);
        let fx = w as f32 * (0.5 + 0.12 * (gaze[0] - 0.5));
        let fy = h as f32 * (0.47 + 0.08 * (gaze[1] - 0.5));
        let (rx, ry) = (w as f32 * 0.17, h as f32 * 0.3);
        let eyes = [[fx - rx * 0.42, fy - ry * 0.2], [fx + rx * 0.42, fy - ry * 0.2]];
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let mut v = 40.0 + 30.0 * (py / h as f32);
                if face {
                    let d = ((px - fx) / rx).powi(2) + ((py - fy) / ry).powi(2);
                    v += 120.0 * (1.0 - d).clamp(0.0, 1.0).sqrt();
                    for e in eyes {
                        let de = ((px - e[0]).powi(2) + (py - e[1]).powi(2)).sqrt();
                        v -= 90.0 * (1.0 - de / (rx * 0.16)).clamp(0.0, 1.0);
                    }
                }
                v += 6.0 * self.rng.next_gaussian();
                data.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
        let mut markers = Vec::new();
        if face {
            markers.push(PreviewMarker::Rect { rect: FaceBox { x: fx - rx, y: fy - ry, w: 2.0 * rx, h: 2.0 * ry }, color: MarkerColor::Green });
            for e in eyes {
                markers.push(PreviewMarker::Point { pos: e, color: MarkerColor::Cyan });
            }
        }
        let info = if face { "simulated face" } else { "no face (cursor is off this monitor)" };
        PreviewFrame { image: GrayImage { width: w, height: h, data }, markers, info: info.to_string() }
    }
}

#[derive(Default)]
struct Outbox {
    estimates: Vec<GazeEstimate>,
    preview: Option<PreviewFrame>,
    result: Option<Result<CalibrationSummary, String>>,
}

struct Shared {
    core: SimCore,
    out: Outbox,
}

/// The `--simulate` backend.
pub struct SimulatedBackend {
    cfg: SimulateConfig,
    clock: ShellClock,
    shared: Arc<Mutex<Shared>>,
    cursor: Option<CursorFn>,
    stop: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

/// Most estimates buffered between polls (older ones are dropped).
const MAX_QUEUED: usize = 512;

impl SimulatedBackend {
    /// Backend reading the real cursor.
    pub fn new(cfg: SimulateConfig) -> Self {
        Self::with_cursor(cfg, Box::new(crate::platform::cursor_pos))
    }

    /// Backend with an injected cursor source (tests).
    pub fn with_cursor(cfg: SimulateConfig, cursor: CursorFn) -> Self {
        let clock = ShellClock::new();
        let monitor = TargetMonitor { left: 0, top: 0, width: 1, height: 1, dpi: 96 };
        let seed = 0x9E37_79B9_7F4A_7C15 ^ u64::from(std::process::id());
        Self {
            shared: Arc::new(Mutex::new(Shared { core: SimCore::new(cfg.clone(), monitor, 0.0, seed), out: Outbox::default() })),
            cfg,
            clock,
            cursor: Some(cursor),
            stop: None,
            thread: None,
        }
    }

    fn now(&self) -> f64 {
        self.clock.now()
    }

    fn lock(&self) -> MutexGuard<'_, Shared> {
        // A panic on the worker cannot leave the state inconsistent in a way that matters for a
        // simulation; keep going.
        self.shared.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl GazeBackend for SimulatedBackend {
    fn name(&self) -> &str {
        "simulated (mouse)"
    }

    fn start(&mut self, waker: UiWaker, monitor: TargetMonitor, clock: ShellClock) {
        if self.thread.is_some() {
            return;
        }
        // Estimates are timestamped on the shell's clock (see the `backend` module docs).
        self.clock = clock;
        let now = self.now();
        {
            let mut s = self.lock();
            let preview = s.core.preview_enabled;
            s.core = SimCore::new(self.cfg.clone(), monitor, now, s.core.rng.next_u64());
            s.core.set_preview_enabled(preview);
        }
        let Some(mut cursor) = self.cursor.take() else { return };
        let (tx, rx) = mpsc::channel::<()>();
        let shared = self.shared.clone();
        let clock = self.clock;
        let interval = Duration::from_secs_f64(1.0 / f64::from(self.cfg.rate_hz.clamp(1.0, 240.0)));
        let spawn = std::thread::Builder::new().name("gaze-sim".into()).spawn(move || {
            loop {
                match rx.recv_timeout(interval) {
                    Err(RecvTimeoutError::Timeout) => {}
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                }
                let c = cursor();
                let now = clock.now();
                {
                    let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
                    let o = s.core.tick(now, c);
                    if let Some(e) = o.estimate {
                        s.out.estimates.push(e);
                        let n = s.out.estimates.len();
                        if n > MAX_QUEUED {
                            s.out.estimates.drain(..n - MAX_QUEUED);
                        }
                    }
                    if o.preview.is_some() {
                        s.out.preview = o.preview;
                    }
                    if o.result.is_some() {
                        s.out.result = o.result;
                    }
                }
                waker.wake();
            }
        });
        match spawn {
            Ok(h) => {
                self.thread = Some(h);
                self.stop = Some(tx);
            }
            Err(e) => tracing::error!("could not start the simulation thread: {e}"),
        }
    }

    fn set_target_monitor(&mut self, monitor: TargetMonitor) {
        self.lock().core.set_monitor(monitor);
    }

    fn poll(&mut self) -> BackendUpdate {
        let mut s = self.lock();
        let status = if self.thread.is_some() { s.core.status().clone() } else { BackendStatus::Error("simulation not running".into()) };
        BackendUpdate {
            estimates: std::mem::take(&mut s.out.estimates),
            status,
            preview: s.out.preview.take(),
            calibration_result: s.out.result.take(),
            webcam_runs: None,
            reference_ready: s.core.reference_ready(),
            notice: None,
            camera_moved: None,
        }
    }

    fn begin_calibration(&mut self) {
        let mut s = self.lock();
        s.core.begin_calibration();
        s.out.result = None;
    }

    fn begin_reference(&mut self) -> bool {
        self.lock().core.begin_reference();
        true
    }

    fn begin_target(&mut self, index: usize, _pos: [f32; 2]) {
        self.lock().core.begin_target(index);
    }

    fn end_target(&mut self, index: usize) {
        self.lock().core.end_target(index);
    }

    fn finish_calibration(&mut self) {
        let now = self.now();
        self.lock().core.finish_calibration(now);
    }

    fn cancel_calibration(&mut self) {
        let mut s = self.lock();
        s.core.cancel_calibration();
        s.out.result = None;
    }

    fn reset_calibration(&mut self) {
        let mut s = self.lock();
        s.core.cancel_calibration();
        s.core.calibrated = false;
        s.out.result = None;
    }

    fn set_preview_enabled(&mut self, enabled: bool) {
        let mut s = self.lock();
        s.core.set_preview_enabled(enabled);
        if !enabled {
            s.out.preview = None;
        }
    }

    fn shutdown(&mut self) {
        self.stop = None; // disconnects the channel: the worker exits at its next wait
        if let Some(h) = self.thread.take()
            && h.join().is_err()
        {
            tracing::warn!("simulation thread panicked");
        }
    }
}

impl Drop for SimulatedBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn cfg() -> SimulateConfig {
        SimulateConfig { noise: 0.01, sigma: 0.04, rate_hz: 200.0, calibration_error: 0.03 }
    }

    fn mon() -> TargetMonitor {
        TargetMonitor { left: 0, top: 0, width: 1920, height: 1080, dpi: 96 }
    }

    #[test]
    fn status_sequence_and_estimates() {
        let mut c = SimCore::new(cfg(), mon(), 10.0, 1);
        let o = c.tick(10.1, Some([960, 540]));
        assert_eq!(*c.status(), BackendStatus::Starting);
        assert!(o.estimate.is_none());
        let o = c.tick(10.6, Some([-5, 540]));
        assert_eq!(*c.status(), BackendStatus::NoFace);
        assert!(o.estimate.is_none());
        let o = c.tick(10.7, None);
        assert_eq!(*c.status(), BackendStatus::NoFace);
        assert!(o.estimate.is_none());
        let o = c.tick(10.8, Some([960, 540]));
        assert_eq!(*c.status(), BackendStatus::NeedsCalibration);
        let e = o.estimate.unwrap();
        assert_eq!(e.timestamp, 10.8);
        assert!((0.7..=1.0).contains(&e.confidence));
        assert!(e.cov[0][0] > 0.0 && e.cov[1][1] > e.cov[0][0], "x variance is smaller in width-normalized units");
        assert_eq!(e.cov[0][1], 0.0);
    }

    #[test]
    fn estimates_follow_cursor_with_noise_and_bias() {
        let mut c = SimCore::new(cfg(), mon(), 0.0, 7);
        let mut sum = [0.0f64; 2];
        let n = 2000;
        for i in 0..n {
            let e = c.tick(1.0 + i as f64 * 0.01, Some([480, 810])).estimate.unwrap();
            sum[0] += f64::from(e.pos[0]);
            sum[1] += f64::from(e.pos[1]);
        }
        let mean = [sum[0] / n as f64, sum[1] / n as f64];
        assert!((mean[0] - (0.25 + f64::from(UNCALIBRATED_BIAS[0]))).abs() < 0.003, "{mean:?}");
        assert!((mean[1] - (0.75 + f64::from(UNCALIBRATED_BIAS[1]))).abs() < 0.003, "{mean:?}");
    }

    #[test]
    fn calibration_succeeds_and_removes_bias() {
        let mut c = SimCore::new(cfg(), mon(), 0.0, 3);
        c.tick(1.0, Some([960, 540]));
        c.begin_calibration();
        for i in 0..13 {
            c.begin_target(i);
            c.end_target(i);
        }
        c.finish_calibration(2.0);
        assert!(c.tick(2.3, Some([960, 540])).result.is_none());
        let r = c.tick(2.7, Some([960, 540])).result.expect("result").expect("ok");
        assert_eq!((r.points_used, r.points_total), (13, 13));
        assert!((0.01..0.06).contains(&r.mean_error), "{r:?}");
        assert!(c.is_calibrated());
        c.tick(2.8, Some([960, 540]));
        assert_eq!(*c.status(), BackendStatus::Tracking);
        // Bias gone: mean close to the cursor.
        let mut sx = 0.0;
        for i in 0..1000 {
            sx += c.tick(3.0 + i as f64 * 0.01, Some([960, 540])).estimate.unwrap().pos[0];
        }
        assert!((sx / 1000.0 - 0.5).abs() < 0.003);
    }

    #[test]
    fn cancel_and_empty_calibration() {
        let mut c = SimCore::new(cfg(), mon(), 0.0, 3);
        c.begin_calibration();
        c.begin_target(0);
        c.cancel_calibration();
        c.finish_calibration(1.0); // not calibrating any more: ignored
        assert!(c.tick(5.0, Some([1, 1])).result.is_none());
        c.begin_calibration();
        c.finish_calibration(5.0);
        let r = c.tick(6.0, Some([1, 1])).result.unwrap();
        assert!(r.is_err());
        assert!(!c.is_calibrated());
    }

    #[test]
    fn reference_needs_the_face_in_view() {
        let mut c = SimCore::new(cfg(), mon(), 0.0, 3);
        c.tick(1.0, Some([960, 540]));
        c.begin_reference(); // not calibrating: ignored
        c.tick(2.0, Some([960, 540]));
        assert!(!c.reference_ready());
        c.begin_calibration();
        c.begin_reference();
        // Cursor off the monitor ("no face"): never ready.
        for i in 0..100 {
            c.tick(2.0 + 0.05 * f64::from(i), Some([-5, 540]));
        }
        assert!(!c.reference_ready());
        // Back on: ready after REFERENCE_SECONDS.
        let t0 = 7.0;
        c.tick(t0, Some([960, 540]));
        c.tick(t0 + 0.2, Some([960, 540]));
        assert!(!c.reference_ready());
        c.tick(t0 + REFERENCE_SECONDS + 0.01, Some([960, 540]));
        assert!(c.reference_ready());
        // A new run starts over.
        c.begin_calibration();
        assert!(!c.reference_ready());
        c.begin_reference();
        c.cancel_calibration();
        c.tick(20.0, Some([960, 540]));
        assert!(!c.reference_ready());
    }

    #[test]
    fn preview_frames() {
        let mut c = SimCore::new(cfg(), mon(), 0.0, 3);
        assert!(c.tick(1.0, Some([10, 10])).preview.is_none());
        c.set_preview_enabled(true);
        let p = c.tick(1.0, Some([10, 10])).preview.expect("preview");
        assert_eq!((p.image.width, p.image.height), PREVIEW_SIZE);
        assert_eq!(p.image.data.len(), (PREVIEW_SIZE.0 * PREVIEW_SIZE.1) as usize);
        assert_eq!(p.markers.len(), 3);
        assert!(c.tick(1.05, Some([10, 10])).preview.is_none(), "rate limited");
        let p = c.tick(1.2, None).preview.expect("preview without face");
        assert!(p.markers.is_empty());
    }

    #[test]
    fn backend_thread_runs_wakes_and_stops() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let wakes = Arc::new(AtomicUsize::new(0));
        let w2 = wakes.clone();
        let waker = UiWaker::new(move || {
            w2.fetch_add(1, Ordering::SeqCst);
        });
        let mut b = SimulatedBackend::with_cursor(cfg(), Box::new(|| Some([100, 100])));
        b.set_preview_enabled(true);
        b.start(waker.clone(), mon(), ShellClock::new());
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got = 0;
        let mut preview = false;
        while Instant::now() < deadline && (got < 5 || !preview) {
            std::thread::sleep(Duration::from_millis(20));
            waker.acknowledge();
            let u = b.poll();
            got += u.estimates.len();
            preview |= u.preview.is_some();
        }
        assert!(got >= 5, "estimates: {got}");
        assert!(preview);
        assert!(wakes.load(Ordering::SeqCst) > 0);
        let t0 = Instant::now();
        b.shutdown();
        assert!(t0.elapsed() < Duration::from_secs(1), "shutdown is prompt");
        assert!(matches!(b.poll().status, BackendStatus::Error(_)));
    }
}
