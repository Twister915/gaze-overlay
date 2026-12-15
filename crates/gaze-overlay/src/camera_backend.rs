//! The real gaze source: a [`GazeBackend`] that runs the webcam, the Windows face detector and
//! the [`Pipeline`] on one worker thread.
//!
//! * Every trait method is a non-blocking message send; results come back through a small
//!   mutex-protected outbox, and the UI is woken only when there is something new.
//! * The camera is opened from `[camera]`, retried every ~2 s while busy/unplugged (~10 s for
//!   problems the user has to fix), and closed while the shell says nothing needs gaze.
//! * Face detection runs at `[tracking] face_detect_hz` and at once when tracking is lost. If
//!   Windows has no face detector, a fixed "face in the middle of the frame" guess is used.
//! * The thread runs one notch below normal priority (`[tracking] lower_priority`).
//! * Raw recording (`--record-raw`) asks the camera for the colour planes too and hands every
//!   frame of a calibration run to a [`RawRecorder`] (its own writer thread; this thread never
//!   waits for the disk).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use gaze_capture::{Camera, CameraRequest, CapturePreference, CaptureError, DeviceSelector, FaceFinder, Frame};
use gaze_types::{FaceBox, GazeEstimate};

use crate::backend::{
    BackendInfo, BackendStatus, BackendUpdate, CalibrationStage, CalibrationSummary, GazeBackend, LiveTuning, PreviewFrame, ShellClock,
    TargetMonitor, UiWaker,
};
use crate::config::{CameraConfig, Config, EngineSetting};
use crate::engine;
use crate::frame_rate::{self, FrameRateMonitor};
use crate::messages::{self, RETRY_FAST, camera_error_status};
use crate::pipeline::{Fitted, Pipeline, PipelineConfig};
use crate::raw_recorder::{RawConfig, RawFrame, RawRecorder};
use crate::recorder::{Recorder, RecorderConfig};
use crate::saved;
use crate::setup_watch::{SetupEvent, SetupWatch};
use crate::status::{DebounceTimes, StatusDebouncer};

/// Most estimates queued for the UI (≈ 8 s at 30 fps); older ones are dropped.
pub const MAX_QUEUED_ESTIMATES: usize = 256;
/// Seconds without a frame before the camera is considered stalled and reopened.
pub const STALL_SECONDS: f64 = 5.0;
/// How long `Camera::open` may take (device start + first frame).
pub const OPEN_TIMEOUT: Duration = Duration::from_secs(6);
/// How long `shutdown` waits for the worker before detaching it.
pub const SHUTDOWN_WAIT: Duration = Duration::from_millis(900);
/// Per-call frame wait; bounds how late a command is handled while the camera runs.
const FRAME_WAIT: Duration = Duration::from_millis(200);

/// `[camera] device` → selector: `""`/`"default"` = first camera, a number = index, anything
/// else = part of the name.
pub fn device_selector(device: &str) -> DeviceSelector {
    let d = device.trim();
    if d.is_empty() || d.eq_ignore_ascii_case("default") {
        DeviceSelector::First
    } else if let Ok(i) = d.parse::<usize>() {
        DeviceSelector::Index(i)
    } else {
        DeviceSelector::NameContains(d.to_string())
    }
}

/// Largest capture size worth processing.
pub const MAX_CAPTURE: [u32; 2] = [1920, 1080];

/// The capture mode policy (not configurable): the largest mode up to [`MAX_CAPTURE`] that
/// runs at 30 fps; if none does, the largest at 24 fps; else the fastest. Uncompressed (NV12,
/// then YUY2) before MJPG at the same size and rate. Rates above 30 count as 30: more frames
/// would only cost CPU at 1080p, and 30 Hz is the tracker's design rate.
pub fn capture_preference() -> CapturePreference {
    CapturePreference { max_width: MAX_CAPTURE[0], max_height: MAX_CAPTURE[1], min_fps: 30.0, fallback_fps: 24.0, max_useful_fps: 30.0 }
}

/// The camera request for a config (luma only).
pub fn camera_request(c: &CameraConfig) -> CameraRequest {
    CameraRequest { device: device_selector(&c.device), preference: capture_preference(), open_timeout: OPEN_TIMEOUT, capture_chroma: false }
}

/// A face box guess for systems without a face detector: a face-sized square in the middle of
/// the frame, a little above centre (where a webcam user's face usually is).
pub fn guess_face_box(width: u32, height: u32) -> FaceBox {
    let s = 0.22 * width as f32;
    FaceBox { x: 0.5 * (width as f32 - s), y: 0.45 * height as f32 - 0.5 * s, w: s, h: s }
}

/// The head of a raw recording's `metadata.txt`.
fn raw_header(tracker: &str, camera: &str, frame_size: Option<[u32; 2]>, monitor: [u32; 2], chroma: bool) -> String {
    let size = frame_size.map_or_else(|| "unknown".to_string(), |[w, h]| format!("{w}x{h}"));
    let chroma_size = frame_size.map_or_else(|| "unknown".to_string(), |[w, h]| format!("{}x{}", w.div_ceil(2), h.div_ceil(2)));
    format!(
        "gaze-overlay {} raw calibration recording\ntracker: {tracker}\ncamera: {camera}\nframe size: {size} (luma), {chroma_size} (each chroma plane, when present)\nchroma requested: {}\nmonitor: {}x{} physical pixels (dot positions are fractions of it)\n",
        env!("CARGO_PKG_VERSION"),
        if chroma { "yes" } else { "no" },
        monitor[0],
        monitor[1],
    )
}

/// Everything the worker needs, taken from the config.
#[derive(Debug, Clone)]
pub struct CameraSettings {
    /// Which camera and format.
    pub request: CameraRequest,
    /// Tracking settings.
    pub pipeline: PipelineConfig,
    /// Run the worker below normal priority.
    pub lower_priority: bool,
    /// Where the calibration is saved/loaded.
    pub calibration_path: PathBuf,
    /// Session recording, if enabled.
    pub recorder: Option<RecorderConfig>,
    /// Raw recording of calibration runs, if enabled (takes precedence over `recorder`).
    pub raw: Option<RawConfig>,
    /// Status debounce times.
    pub debounce: DebounceTimes,
    /// `[tracking] engine`.
    pub engine: EngineSetting,
    /// `[tracking] landmark_model` (`None` = the default location).
    pub landmark_model: Option<PathBuf>,
}

impl CameraSettings {
    /// From the loaded config (with `--record` / `--record-raw` already folded into
    /// `config.debug`).
    pub fn from_config(cfg: &Config) -> Self {
        let raw = cfg.debug.record_raw_dir.clone().map(|dir| RawConfig::new(dir, u64::from(cfg.debug.record_raw_max_mb) << 20));
        let recorder = cfg.debug.record_dir.clone().filter(|_| raw.is_none()).map(|dir| RecorderConfig {
            dir,
            frame_every: cfg.debug.record_frame_every,
            max_bytes: u64::from(cfg.debug.record_max_mb) << 20,
            seconds_after: f64::from(cfg.debug.record_seconds_after),
        });
        if raw.is_some() && cfg.debug.record_dir.is_some() {
            tracing::warn!("both raw recording and normal recording are configured; only the raw recording runs");
        }
        let mut request = camera_request(&cfg.camera);
        let mut pipeline = PipelineConfig::from_config(cfg);
        if raw.is_some() {
            // Colour for offline work, and every dot shown even without eyes.
            request.capture_chroma = true;
            pipeline.abort_without_eyes = false;
        }
        Self {
            request,
            pipeline,
            lower_priority: cfg.tracking.lower_priority,
            calibration_path: saved::default_path(),
            recorder,
            raw,
            debounce: DebounceTimes::default(),
            engine: cfg.tracking.engine,
            landmark_model: cfg.tracking.landmark_model.clone(),
        }
    }
}

#[derive(Debug)]
enum Cmd {
    Monitor([u32; 2]),
    Active(bool),
    Preview(bool),
    Begin(u64),
    /// Run `g`: restart the head-reference capture; request number `n`.
    Reference(u64, u64),
    /// The calibration screen changed at shell time `t` (raw recording labels).
    Stage(f64, CalibrationStage),
    BeginTarget(u64, usize, [f32; 2]),
    EndTarget(u64, usize),
    /// Run `g`'s head-movement step starts (dot index and position) or ends (`None`).
    HeadMovement(u64, Option<(usize, [f32; 2])>),
    /// Run `g` is a quick re-centre rather than a calibration.
    BeginTouchUp(u64),
    Finish(u64),
    /// The shell took run `g`'s successful result: activate and save it.
    Commit(u64),
    Cancel(u64),
    /// "Reset calibration" (tray menu).
    ResetCalibration,
    /// Settings changed while running.
    Tuning(LiveTuning),
    Shutdown,
}

/// Commands after which no calibration or re-centre may be pending any more, so a head
/// movement setting chosen during it can be applied to the calibration in use. A `Finish`
/// whose fit fails is the end of its run: the shell sends neither `Commit` nor `Cancel` for a
/// failed result.
fn may_end_a_run(c: &Cmd) -> bool {
    matches!(c, Cmd::Finish(_) | Cmd::Commit(_) | Cmd::Cancel(_))
}

#[derive(Debug)]
struct Outbox {
    estimates: VecDeque<GazeEstimate>,
    status: BackendStatus,
    preview: Option<PreviewFrame>,
    result: Option<(u64, Result<CalibrationSummary, String>)>,
    /// With a calibration result: the runs it was fitted on (landmark tracker).
    webcam_runs: Option<(u64, crate::phone::compare::WebcamRuns)>,
    /// Run and request number of the latest head reference captured.
    reference: Option<(u64, u64)>,
    /// A one-time message for the user (the tracker fallback).
    notice: Option<String>,
    /// A one-time message: the camera seems to have moved.
    camera_moved: Option<String>,
    /// For the settings window.
    info: BackendInfo,
}

impl Outbox {
    fn new() -> Self {
        Self {
            estimates: VecDeque::new(),
            status: BackendStatus::Starting,
            preview: None,
            result: None,
            webcam_runs: None,
            reference: None,
            notice: None,
            camera_moved: None,
            info: BackendInfo::default(),
        }
    }
}

type SharedOutbox = Arc<Mutex<Outbox>>;

fn lock(o: &SharedOutbox) -> std::sync::MutexGuard<'_, Outbox> {
    o.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The webcam backend. See the module docs.
pub struct CameraBackend {
    settings: Option<CameraSettings>,
    tx: Option<Sender<Cmd>>,
    outbox: SharedOutbox,
    thread: Option<JoinHandle<()>>,
    done: Option<Receiver<()>>,
    generation: u64,
    current: Option<u64>,
    shut_down: bool,
    /// Latest head-reference request of the current run.
    reference_request: u64,
    /// Raw recording root, if on.
    raw_dir: Option<PathBuf>,
    clock: ShellClock,
}

impl CameraBackend {
    /// A backend that will open the camera described by `settings` once started.
    pub fn new(settings: CameraSettings) -> Self {
        Self {
            raw_dir: settings.raw.as_ref().map(|r| r.dir.clone()),
            settings: Some(settings),
            tx: None,
            outbox: Arc::new(Mutex::new(Outbox::new())),
            thread: None,
            done: None,
            generation: 0,
            current: None,
            shut_down: false,
            reference_request: 0,
            clock: ShellClock::new(),
        }
    }

    fn send(&self, c: Cmd) {
        if let Some(tx) = &self.tx {
            // A dead worker already reported its error status; nothing more to do.
            let _ = tx.send(c);
        }
    }
}

impl GazeBackend for CameraBackend {
    fn name(&self) -> &str {
        "webcam"
    }

    fn start(&mut self, waker: UiWaker, monitor: TargetMonitor, clock: ShellClock) {
        let Some(settings) = self.settings.take() else { return };
        self.clock = clock;
        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let outbox = Arc::clone(&self.outbox);
        let spawned = std::thread::Builder::new().name("gaze-camera".into()).spawn(move || {
            let guard = PanicGuard { outbox: Arc::clone(&outbox), waker: waker.clone() };
            Worker::new(settings, rx, outbox, waker, clock, [monitor.width, monitor.height]).run();
            drop(guard);
            let _ = done_tx.send(());
        });
        match spawned {
            Ok(h) => {
                self.thread = Some(h);
                self.tx = Some(tx);
                self.done = Some(done_rx);
            }
            Err(e) => {
                tracing::error!("cannot start the camera thread: {e}");
                lock(&self.outbox).status = BackendStatus::Error(messages::TRACKING_CRASHED.into());
            }
        }
    }

    fn set_target_monitor(&mut self, monitor: TargetMonitor) {
        self.send(Cmd::Monitor([monitor.width, monitor.height]));
    }

    fn set_active(&mut self, active: bool) {
        self.send(Cmd::Active(active));
    }

    fn poll(&mut self) -> BackendUpdate {
        let mut o = lock(&self.outbox);
        let mut commit = None;
        let mut webcam_runs = None;
        let result = match o.result.take() {
            Some((g, r)) if Some(g) == self.current => {
                self.current = None;
                webcam_runs = o.webcam_runs.take().filter(|(r, _)| *r == g).map(|(_, d)| d);
                // The shell is still waiting for this run (it clears `current` through
                // `cancel_calibration` whenever it stops waiting), so the fit is accepted.
                if r.is_ok() {
                    commit = Some(g);
                }
                Some(r)
            }
            Some((g, _)) => {
                // Arrived after the shell gave up or cancelled; the worker discards the fit
                // when the `Cancel` the shell sent reaches it.
                tracing::debug!("dropping a stale calibration result (run {g})");
                None
            }
            None => None,
        };
        let reference_ready = self.current.is_some_and(|g| o.reference == Some((g, self.reference_request)));
        let update = BackendUpdate {
            estimates: o.estimates.drain(..).collect(),
            status: o.status.clone(),
            preview: o.preview.take(),
            calibration_result: result,
            webcam_runs,
            reference_ready,
            notice: o.notice.take(),
            camera_moved: o.camera_moved.take(),
        };
        drop(o);
        if let Some(g) = commit {
            self.send(Cmd::Commit(g));
        }
        update
    }

    fn begin_calibration(&mut self) {
        self.generation += 1;
        self.current = Some(self.generation);
        self.send(Cmd::Begin(self.generation));
    }

    fn begin_reference(&mut self) -> bool {
        let Some(g) = self.current else { return false };
        // A new request number: a reference captured for an earlier request no longer counts.
        self.reference_request += 1;
        self.send(Cmd::Reference(g, self.reference_request));
        true
    }

    fn calibration_stage(&mut self, stage: &CalibrationStage) {
        if self.raw_dir.is_some() {
            self.send(Cmd::Stage(self.clock.now(), stage.clone()));
        }
    }

    fn raw_recording(&self) -> Option<&Path> {
        self.raw_dir.as_deref()
    }

    fn begin_target(&mut self, index: usize, pos: [f32; 2]) {
        if let Some(g) = self.current {
            self.send(Cmd::BeginTarget(g, index, pos));
        }
    }

    fn end_target(&mut self, index: usize) {
        if let Some(g) = self.current {
            self.send(Cmd::EndTarget(g, index));
        }
    }

    fn begin_head_movement(&mut self, index: usize, pos: [f32; 2]) {
        if let Some(g) = self.current {
            self.send(Cmd::HeadMovement(g, Some((index, pos))));
        }
    }

    fn end_head_movement(&mut self) {
        if let Some(g) = self.current {
            self.send(Cmd::HeadMovement(g, None));
        }
    }

    fn begin_touch_up(&mut self) {
        self.generation += 1;
        self.current = Some(self.generation);
        self.send(Cmd::BeginTouchUp(self.generation));
    }

    fn finish_calibration(&mut self) {
        if let Some(g) = self.current {
            self.send(Cmd::Finish(g));
        }
    }

    fn cancel_calibration(&mut self) {
        // Also sent after a result was delivered (early failure): the worker ignores it unless
        // that run is still open.
        let g = self.current.take().unwrap_or(self.generation);
        self.send(Cmd::Cancel(g));
    }

    fn set_preview_enabled(&mut self, enabled: bool) {
        self.send(Cmd::Preview(enabled));
    }

    fn reset_calibration(&mut self) {
        // A result still on its way belongs to a run the reset cancels.
        self.current = None;
        lock(&self.outbox).result = None;
        self.send(Cmd::ResetCalibration);
    }

    fn set_tuning(&mut self, tuning: &LiveTuning) {
        self.send(Cmd::Tuning(tuning.clone()));
    }

    fn info(&self) -> BackendInfo {
        lock(&self.outbox).info.clone()
    }

    fn shutdown(&mut self) {
        if self.shut_down {
            return;
        }
        self.shut_down = true;
        self.send(Cmd::Shutdown);
        self.tx = None;
        let finished = match &self.done {
            Some(rx) => !matches!(rx.recv_timeout(SHUTDOWN_WAIT), Err(RecvTimeoutError::Timeout)),
            None => true,
        };
        if let Some(h) = self.thread.take() {
            if finished {
                let _ = h.join();
            } else {
                // Stuck in a driver call (e.g. a slow camera open); the OS reclaims it at exit.
                tracing::warn!("camera thread did not stop within {SHUTDOWN_WAIT:?}; detaching it");
            }
        }
    }
}

impl Drop for CameraBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Reports a worker panic to the UI.
struct PanicGuard {
    outbox: SharedOutbox,
    waker: UiWaker,
}

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            lock(&self.outbox).status = BackendStatus::Error(messages::TRACKING_CRASHED.into());
            self.waker.wake();
        }
    }
}

enum FaceSource {
    /// Not created yet (created on the worker when the camera first opens).
    Pending,
    Ready(FaceFinder),
    /// No system detector: use [`guess_face_box`].
    Guess,
}

/// Lowers the calling thread's priority one notch.
fn lower_thread_priority() {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // SAFETY: GetCurrentThread returns a pseudo-handle for the calling thread that needs no
    // closing; changing our own thread's priority has no memory-safety implications.
    if let Err(e) = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) } {
        tracing::warn!("could not lower the camera thread priority: {e}");
    }
}

struct Worker {
    settings: CameraSettings,
    rx: Receiver<Cmd>,
    outbox: SharedOutbox,
    waker: UiWaker,
    clock: ShellClock,
    pipeline: Pipeline,
    debouncer: StatusDebouncer,
    recorder: Option<Recorder>,
    raw: Option<RawRecorder>,
    /// Run and request number of a head reference being captured.
    reference_request: Option<(u64, u64)>,
    camera: Option<Camera>,
    camera_desc: String,
    /// For the settings window: the camera's name and mode (kept while it is closed).
    camera_name: Option<String>,
    camera_mode: Option<String>,
    /// Why the tracker in use is not the one asked for.
    tracker_note: Option<String>,
    /// Delivered frame size of the open camera.
    frame_size: Option<[u32; 2]>,
    /// The frame rate the camera actually delivers.
    rate: FrameRateMonitor,
    /// The capture text last given to the preview readout.
    capture_info: String,
    faces: FaceSource,
    active: bool,
    next_open: f64,
    last_frame: f64,
    last_t: f64,
    last_error: Option<String>,
    run: Option<u64>,
    /// A successful fit delivered to the shell but not yet accepted: its run and file.
    unconfirmed: Option<(u64, Fitted)>,
    /// A quick re-centre delivered but not yet accepted: its run and the calibration file
    /// (`None`: nothing changes).
    unconfirmed_touch: Option<(u64, Option<Vec<u8>>)>,
    /// Whether the camera moved since the calibration.
    setup_watch: SetupWatch,
    /// Shell time of the next look at the set-up check.
    next_setup_check: f64,
    monitor: [u32; 2],
}

impl Worker {
    fn new(settings: CameraSettings, rx: Receiver<Cmd>, outbox: SharedOutbox, waker: UiWaker, clock: ShellClock, monitor: [u32; 2]) -> Self {
        Self {
            pipeline: Pipeline::new(settings.pipeline.clone(), monitor),
            debouncer: StatusDebouncer::new(BackendStatus::Starting, settings.debounce),
            recorder: settings.recorder.clone().map(Recorder::new),
            raw: settings.raw.clone().map(RawRecorder::new),
            reference_request: None,
            settings,
            rx,
            outbox,
            waker,
            clock,
            camera: None,
            camera_desc: String::new(),
            camera_name: None,
            camera_mode: None,
            tracker_note: None,
            frame_size: None,
            rate: FrameRateMonitor::new(),
            capture_info: String::new(),
            faces: FaceSource::Pending,
            active: true,
            next_open: f64::NEG_INFINITY,
            last_frame: 0.0,
            last_t: f64::NEG_INFINITY,
            last_error: None,
            run: None,
            unconfirmed: None,
            unconfirmed_touch: None,
            setup_watch: SetupWatch::new(),
            next_setup_check: f64::NEG_INFINITY,
            monitor,
        }
    }

    fn run(mut self) {
        if self.settings.lower_priority {
            lower_thread_priority();
        }
        self.choose_engine();
        self.load_saved();
        self.publish_info();
        loop {
            let wait = if self.camera.is_some() {
                Duration::ZERO
            } else if !self.active {
                Duration::from_secs(3600)
            } else {
                Duration::from_secs_f64((self.next_open - self.clock.now()).clamp(0.0, 0.2))
            };
            if !self.handle_commands(wait) {
                break;
            }
            if !self.active {
                continue;
            }
            if self.camera.is_none() {
                if self.clock.now() >= self.next_open {
                    self.open_camera();
                }
                continue;
            }
            self.step();
        }
        self.close_camera();
        if let Some(r) = &mut self.recorder {
            r.stop();
        }
        if let Some(r) = &mut self.raw {
            // Part of the shell's shutdown budget; a writer still busy finishes on its own.
            r.finish("the app is closing", Duration::from_millis(500));
        }
    }

    /// Applies `[tracking] engine` (loading a model happens here, on the worker thread, while
    /// the status still says "starting"). Before [`Self::load_saved`]: the saved calibration
    /// must be read by the engine that will use it.
    fn choose_engine(&mut self) {
        let model = self.settings.landmark_model.clone();
        let choice = engine::choose_engine(self.settings.engine, &self.settings.pipeline, engine::landmark_loader(), || {
            engine::find_model_here(model.as_deref())
        });
        if choice.warn {
            tracing::warn!("{}", choice.log);
        } else {
            tracing::info!("{}", choice.log);
        }
        self.pipeline = Pipeline::with_engine(self.settings.pipeline.clone(), choice.engine, self.monitor);
        self.pipeline.set_engine_label(choice.label);
        self.tracker_note = choice.banner.clone();
        if let Some(text) = choice.banner {
            lock(&self.outbox).notice = Some(text);
            self.waker.wake();
        }
    }

    /// What the settings window shows ([`GazeBackend::info`]); after anything it shows changed.
    fn publish_info(&mut self) {
        let info = BackendInfo {
            camera: self.camera_name.clone(),
            mode: self.camera_mode.clone(),
            fps: self.camera.as_ref().and(self.rate.rate()),
            tracker: Some(self.pipeline.engine_label().to_string()),
            tracker_note: self.tracker_note.clone(),
            calibrated: Some(self.pipeline.is_calibrated()),
            runs: self.pipeline.calibration_runs(),
            keeps_runs: self.pipeline.engine_keeps_runs(),
            head_movement: self.pipeline.wants_head_movement(),
            touch_up: self.pipeline.can_touch_up(),
            posture_model: self.pipeline.calibration_posture_model().map(|m| m.name()),
            ..BackendInfo::default()
        };
        let mut o = lock(&self.outbox);
        if o.info != info {
            o.info = info;
        }
    }

    fn load_saved(&mut self) {
        let path = &self.settings.calibration_path;
        match std::fs::read(path) {
            Ok(bytes) => match self.pipeline.load_saved(&bytes) {
                Ok(ctx) => tracing::info!("loaded the saved calibration ({ctx})"),
                Err(e) => tracing::warn!("discarding the saved calibration {}: {e}", path.display()),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => tracing::info!("no saved calibration yet"),
            Err(e) => tracing::warn!("cannot read the saved calibration {}: {e}", path.display()),
        }
        if !self.pipeline.engine_keeps_runs() {
            return;
        }
        let path = saved::samples_path(&self.settings.calibration_path);
        match std::fs::read(&path) {
            Ok(bytes) => match self.pipeline.load_pool(&bytes) {
                Ok(ctx) => tracing::info!("loaded the saved calibration runs ({ctx})"),
                Err(e) => tracing::info!("not using the saved calibration runs {}: {e}; the next calibration starts a new set", path.display()),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => tracing::info!("no saved calibration runs yet"),
            Err(e) => tracing::warn!("cannot read the saved calibration runs {}: {e}; the next calibration starts a new set", path.display()),
        }
        // A calibration made under the other head movement setting is refitted from its runs.
        if let Some(file) = self.pipeline.upgrade_posture_model() {
            self.save_calibration(&file, "refitted for the head movement setting");
        }
    }

    /// Writes `calibration.bin`; `why` for the log.
    fn save_calibration(&self, file: &[u8], why: &str) {
        let path = &self.settings.calibration_path;
        match saved::save_atomic(path, file) {
            Ok(()) => tracing::info!("calibration ({why}) saved to {}", path.display()),
            Err(e) => tracing::warn!("could not save the calibration ({why}) to {}: {e}", path.display()),
        }
    }

    /// After a commit: the calibration and the pooled runs beside it (see
    /// [`saved::save_committed`] for the order). A new set (an automatic fresh start, or a first
    /// run for another camera or screen) keeps the set it replaces as a single backup file;
    /// after "Reset calibration" there is none to keep.
    fn save_commit(&self, g: u64, f: &Fitted) {
        let path = &self.settings.calibration_path;
        let pool = self.pipeline.pool_file();
        let new_set = f.pool.is_some_and(|p| p.earlier == 0);
        let w = saved::save_committed(path, &f.file, pool.as_deref(), new_set);
        let samples = saved::samples_path(path);
        let backup = saved::samples_backup_path(path);
        match w.backup {
            Some(Ok(())) => tracing::info!("the replaced calibration runs are kept in {}", backup.display()),
            Some(Err(e)) => tracing::warn!("could not keep the replaced calibration runs as {}: {e}", backup.display()),
            None => {}
        }
        match (w.pool, &pool) {
            (Some(Ok(())), Some(bytes)) => tracing::info!("calibration runs saved to {} ({} KB)", samples.display(), bytes.len() / 1024),
            (Some(Err(e)), _) => tracing::warn!("could not save the calibration runs to {}: {e}", samples.display()),
            _ => {}
        }
        match w.calibration {
            Ok(()) => tracing::info!("calibration run {g} accepted and saved to {} ({})", path.display(), f.context),
            Err(e) => tracing::warn!("could not save the calibration to {}: {e}", path.display()),
        }
    }

    /// "Reset calibration": the pipeline forgets, then the files of the tracker in use go.
    fn reset_calibration(&mut self) {
        self.run = None;
        self.unconfirmed = None;
        self.unconfirmed_touch = None;
        self.setup_watch.reset();
        self.pipeline.reset_calibration();
        match saved::reset_files(&self.settings.calibration_path, self.pipeline.engine_kind()) {
            Ok(removed) if removed.is_empty() => tracing::info!("calibration reset: no saved files to remove"),
            Ok(removed) => {
                for p in removed {
                    tracing::info!("calibration reset: removed {}", p.display());
                }
            }
            Err(e) => tracing::warn!("calibration reset: could not remove the saved files: {e}"),
        }
    }

    /// Handles queued commands, first waiting up to `wait` for one. False = stop the thread.
    fn handle_commands(&mut self, wait: Duration) -> bool {
        let mut next = if wait.is_zero() {
            match self.rx.try_recv() {
                Ok(c) => Some(c),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return false,
            }
        } else {
            match self.rx.recv_timeout(wait) {
                Ok(c) => Some(c),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return false,
            }
        };
        while let Some(c) = next {
            if !self.handle(c) {
                return false;
            }
            self.publish_info();
            next = match self.rx.try_recv() {
                Ok(c) => Some(c),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return false,
            };
        }
        true
    }

    fn handle(&mut self, c: Cmd) -> bool {
        let now = self.clock.now();
        // A calibration or re-centre that ends may leave a calibration made under another head
        // movement setting than the one chosen meanwhile (see `Pipeline::refit_saved`).
        let ends_a_run = may_end_a_run(&c);
        match c {
            Cmd::Shutdown => return false,
            Cmd::Monitor(size) => {
                self.monitor = size;
                self.pipeline.set_monitor(size);
            }
            Cmd::Active(a) if a != self.active => {
                self.active = a;
                if a {
                    tracing::info!("gaze needed again: opening the camera");
                    self.next_open = now;
                    self.last_error = None;
                    self.set_status(BackendStatus::Starting, now);
                } else {
                    tracing::info!("nothing needs gaze: closing the camera");
                    self.close_camera();
                    self.set_status(BackendStatus::Paused, now);
                }
            }
            Cmd::Active(_) => {}
            Cmd::Preview(on) => {
                self.pipeline.set_preview_enabled(on);
                if !on {
                    lock(&self.outbox).preview = None;
                }
            }
            Cmd::BeginTouchUp(g) => {
                self.unconfirmed = None;
                self.unconfirmed_touch = None;
                if self.run.take().is_some() {
                    self.pipeline.cancel_calibration();
                }
                match self.pipeline.begin_touch_up() {
                    Ok(()) => {
                        self.run = Some(g);
                        if let Some(r) = &mut self.raw {
                            let chroma = self.settings.request.capture_chroma || self.pipeline.wants_color();
                            let header = raw_header(self.pipeline.engine_label(), &self.camera_desc, self.frame_size, self.monitor, chroma);
                            r.start(&format!("{header}session: quick re-centre (dots in the \"touchup\" phase)\n"));
                        }
                    }
                    Err(msg) => {
                        tracing::info!("quick re-centre not started: {msg}");
                        self.deliver(g, Err(msg));
                    }
                }
            }
            Cmd::HeadMovement(g, step) if self.run == Some(g) => match step {
                Some((i, pos)) => self.pipeline.begin_head_movement(i, pos),
                None => self.pipeline.end_head_movement(),
            },
            Cmd::Begin(g) => {
                self.run = Some(g);
                // An uncommitted fit of an earlier run is dropped by `begin_calibration` too.
                self.unconfirmed = None;
                self.unconfirmed_touch = None;
                self.reference_request = None;
                lock(&self.outbox).reference = None;
                self.pipeline.begin_calibration();
                tracing::info!("calibration run {g} started");
                if let Some(r) = &mut self.recorder {
                    r.start(&format!(
                        "gaze-overlay {} calibration recording\ntracker: {}\ncamera: {}\nmonitor: {}x{}\nsettings: {:#?}\n",
                        env!("CARGO_PKG_VERSION"),
                        self.pipeline.engine_label(),
                        self.camera_desc,
                        self.monitor[0],
                        self.monitor[1],
                        self.pipeline.config()
                    ));
                }
                if let Some(r) = &mut self.raw {
                    let chroma = self.settings.request.capture_chroma || self.pipeline.wants_color();
                    let header = raw_header(self.pipeline.engine_label(), &self.camera_desc, self.frame_size, self.monitor, chroma);
                    r.start(&header);
                }
            }
            Cmd::Reference(g, n) if self.run == Some(g) => {
                self.pipeline.begin_reference();
                self.reference_request = Some((g, n));
            }
            Cmd::Stage(t, stage) => {
                if let Some(r) = &mut self.raw {
                    r.stage(t, &stage);
                }
            }
            Cmd::BeginTarget(g, i, pos) if self.run == Some(g) => self.pipeline.begin_target(i, pos),
            Cmd::EndTarget(g, i) if self.run == Some(g) => {
                if let Some(msg) = self.pipeline.end_target(i) {
                    self.deliver(g, Err(msg));
                }
            }
            Cmd::Finish(g) if self.run == Some(g) && self.pipeline.is_touching_up() => {
                self.run = None;
                let result = self.pipeline.finish_touch_up().map(|(summary, file)| {
                    self.unconfirmed_touch = Some((g, file));
                    summary
                });
                if let Some(r) = &mut self.raw {
                    r.stop(if result.is_ok() { "quick re-centre finished" } else { "quick re-centre failed" });
                }
                self.deliver(g, result);
            }
            Cmd::Finish(g) if self.run == Some(g) => {
                self.run = None;
                // Activated and saved only on `Commit`: the shell may have given up waiting
                // (compute timeout) by the time the fit is done.
                let result = self.pipeline.finish_calibration().map(|f| {
                    let summary = f.summary.clone();
                    lock(&self.outbox).webcam_runs = f.comparison.clone().map(|d| (g, d));
                    self.unconfirmed = Some((g, f));
                    summary
                });
                if let Some(r) = &mut self.recorder {
                    r.calibration_ended(now);
                }
                if let Some(r) = &mut self.raw {
                    r.stop(if result.is_ok() { "calibration finished (fit succeeded)" } else { "calibration finished (fit failed)" });
                }
                self.deliver(g, result);
            }
            Cmd::Commit(g) if self.unconfirmed.as_ref().is_some_and(|(r, _)| *r == g) => {
                let Some((_, f)) = self.unconfirmed.take() else { return true };
                if self.pipeline.commit_calibration() {
                    self.save_commit(g, &f);
                    // The new calibration carries this run's camera view.
                    self.setup_watch.reset();
                }
            }
            Cmd::Commit(g) if self.unconfirmed_touch.as_ref().is_some_and(|(r, _)| *r == g) => {
                let Some((_, file)) = self.unconfirmed_touch.take() else { return true };
                match file {
                    Some(file) if self.pipeline.commit_touch_up() => self.save_calibration(&file, "quick re-centre"),
                    Some(_) => {}
                    None => tracing::info!("quick re-centre: the calibration is unchanged"),
                }
            }
            Cmd::Cancel(g) if self.run == Some(g) => {
                self.run = None;
                self.pipeline.cancel_calibration();
                tracing::info!("calibration run {g} cancelled; previous calibration kept");
                if let Some(r) = &mut self.recorder {
                    r.calibration_ended(now);
                }
                if let Some(r) = &mut self.raw {
                    r.stop("calibration cancelled");
                }
            }
            Cmd::Cancel(g) if self.unconfirmed.as_ref().is_some_and(|(r, _)| *r == g) => {
                self.unconfirmed = None;
                self.pipeline.cancel_calibration();
                tracing::warn!("calibration run {g} finished after the overlay stopped waiting for it; discarded, previous calibration kept");
            }
            Cmd::Cancel(g) if self.unconfirmed_touch.as_ref().is_some_and(|(r, _)| *r == g) => {
                self.unconfirmed_touch = None;
                self.pipeline.cancel_calibration();
                tracing::warn!("quick re-centre {g} finished after the overlay stopped waiting for it; discarded");
            }
            Cmd::ResetCalibration => {
                // A run still open ends as a cancelled one (recordings closed too).
                if let Some(g) = self.run {
                    self.handle(Cmd::Cancel(g));
                }
                self.reset_calibration();
            }
            Cmd::Tuning(t) => {
                if let Some(file) = self.pipeline.set_tuning(&t) {
                    self.save_calibration(&file, "refitted for the head movement setting");
                }
            }
            Cmd::Reference(..)
            | Cmd::BeginTarget(..)
            | Cmd::EndTarget(..)
            | Cmd::HeadMovement(..)
            | Cmd::Finish(_)
            | Cmd::Commit(_)
            | Cmd::Cancel(_) => {}
        }
        if ends_a_run && let Some(file) = self.pipeline.upgrade_posture_model() {
            self.save_calibration(&file, "refitted for the head movement setting chosen during the run");
        }
        true
    }

    fn deliver(&mut self, generation: u64, result: Result<CalibrationSummary, String>) {
        lock(&self.outbox).result = Some((generation, result));
        self.waker.wake();
    }

    fn set_status(&mut self, raw: BackendStatus, now: f64) {
        if let Some(s) = self.debouncer.update(raw, now) {
            lock(&self.outbox).status = s;
            self.waker.wake();
        }
    }

    fn open_camera(&mut self) {
        let mut req = self.settings.request.clone();
        // Colour for tracking only when the switch is on and the engine takes it.
        req.capture_chroma |= self.pipeline.wants_color();
        match Camera::open(&req) {
            Ok(cam) => {
                let info = cam.info();
                self.camera_desc = format!("{} ({})", info.device.name, info.format);
                self.camera_name = Some(info.device.name.clone());
                self.camera_mode = Some(info.format.to_string());
                self.frame_size = Some([info.format.width, info.format.height]);
                self.rate.reset();
                self.set_capture_info(None);
                tracing::info!("camera open: {} (automatic mode: the largest up to {}x{} at 30 fps)", self.camera_desc, MAX_CAPTURE[0], MAX_CAPTURE[1]);
                self.pipeline.set_camera(&info.device.name);
                self.camera = Some(cam);
                self.last_frame = self.clock.now();
                self.last_error = None;
                self.ensure_face_finder();
                self.publish_info();
            }
            Err(e) => self.camera_failed(&e, "open"),
        }
    }

    fn ensure_face_finder(&mut self) {
        if !matches!(self.faces, FaceSource::Pending) {
            return;
        }
        match FaceFinder::new() {
            Ok(f) => {
                self.faces = FaceSource::Ready(f);
                self.pipeline.set_preview_note(None);
            }
            Err(CaptureError::FaceDetectionUnsupported(why)) => {
                tracing::warn!("{} ({why}); assuming the face is in the middle of the frame", messages::FACE_DETECTION_MISSING);
                self.faces = FaceSource::Guess;
                self.pipeline.set_preview_note(Some("no face detector: centre your face".into()));
            }
            Err(e) => {
                // Transient (e.g. timeout): guess for now, retry at the next camera open.
                tracing::warn!("face detector unavailable for now: {e}");
                self.pipeline.set_preview_note(Some("face detector not ready".into()));
            }
        }
    }

    fn camera_failed(&mut self, e: &CaptureError, what: &str) {
        let now = self.clock.now();
        let (status, retry) = camera_error_status(e);
        let text = e.to_string();
        if self.last_error.as_deref() != Some(text.as_str()) {
            tracing::warn!("camera {what} failed: {text} (retrying every {retry:.0} s)");
            self.last_error = Some(text);
        }
        self.close_camera();
        self.next_open = now + retry;
        self.set_status(status, now);
    }

    fn close_camera(&mut self) {
        if let Some(cam) = self.camera.take() {
            drop(cam);
            tracing::info!("camera closed");
            self.publish_info();
        }
    }

    fn step(&mut self) {
        let Some(cam) = &self.camera else { return };
        match cam.next_frame(FRAME_WAIT) {
            Ok(frame) => self.on_frame(frame),
            Err(CaptureError::Timeout { .. }) => {
                let now = self.clock.now();
                if now - self.last_frame > STALL_SECONDS {
                    tracing::warn!("no camera frame for {STALL_SECONDS} s; reopening");
                    self.close_camera();
                    self.next_open = now + RETRY_FAST;
                    self.set_status(BackendStatus::NoCamera(messages::CAMERA_STALLED.into()), now);
                }
            }
            Err(e) => self.camera_failed(&e, "stream"),
        }
    }

    /// The capture size and measured rate in the preview readout (`None` = not measured yet).
    fn set_capture_info(&mut self, fps: Option<f64>) {
        let text = match (self.frame_size, fps) {
            (Some([w, h]), Some(r)) => format!("{w}x{h} {r:.0} fps"),
            (Some([w, h]), None) => format!("{w}x{h}"),
            (None, _) => String::new(),
        };
        if text != self.capture_info {
            self.pipeline.set_capture_info((!text.is_empty()).then(|| text.clone()));
            self.capture_info = text;
            self.publish_info();
        }
    }

    /// Measures the delivered frame rate on the camera's clock and logs what matters.
    fn measure_rate(&mut self, frame: &Frame) {
        let t = frame.device_time_hns.map_or(frame.timestamp, |d| d as f64 * 1e-7);
        if let Some(e) = self.rate.push(frame.sequence, t) {
            let (line, warn) = frame_rate::describe(e, self.frame_size);
            if warn {
                tracing::warn!("{line}");
            } else {
                tracing::info!("{line}");
            }
        }
        self.set_capture_info(self.rate.rate());
    }

    /// About once a second: has the camera moved since the calibration in use? (Also keeps
    /// the settings window's calibration state current: it changes with the frames.)
    fn watch_setup(&mut self, now: f64) {
        self.publish_info();
        let check = self.pipeline.setup_check();
        match self.setup_watch.update(now, check.as_ref()) {
            Some(SetupEvent::Warn(line)) => {
                tracing::warn!("{line}");
                let cfg = self.pipeline.config();
                lock(&self.outbox).camera_moved = Some(messages::camera_moved(&cfg.recenter_key, &cfg.calibrate_key));
                self.waker.wake();
            }
            Some(SetupEvent::Log(line)) => tracing::info!("{line}"),
            None => {}
        }
    }

    fn on_frame(&mut self, frame: Frame) {
        let now = self.clock.now();
        // Shell time of capture: increasing, never in the future.
        let mut t = self.clock.convert_capture(frame.timestamp).min(now);
        if t <= self.last_t {
            t = self.last_t + 1e-6;
        }
        self.last_t = t;
        self.last_frame = now;
        self.measure_rate(&frame);
        let face_checked = self.pipeline.needs_face(t);
        let face = if face_checked {
            match &mut self.faces {
                FaceSource::Ready(f) => f.find(&frame.image).unwrap_or_else(|e| {
                    tracing::debug!("face detection failed: {e}");
                    None
                }),
                FaceSource::Guess | FaceSource::Pending => {
                    (!self.pipeline.is_tracking()).then(|| guess_face_box(frame.image.width, frame.image.height))
                }
            }
        } else {
            None
        };
        let mut ev = self.pipeline.process_frame(&frame.image, frame.chroma.as_ref(), face, t);
        ev.record.sequence = frame.sequence;
        if now >= self.next_setup_check {
            self.next_setup_check = now + 1.0;
            self.watch_setup(now);
        }
        if let Some(r) = &mut self.recorder {
            r.record(&ev.record, &frame.image);
        }
        let mut image = Some(frame.image);
        if let Some(r) = self.raw.as_mut().filter(|r| r.wants_frames())
            && let Some(img) = image.take()
        {
            let raw = RawFrame {
                record: ev.record.clone(),
                arrival_t: self.clock.at(frame.arrived_at),
                device_time_hns: frame.device_time_hns,
                camera_dropped: frame.dropped,
                face_checked,
                image: img,
                chroma: frame.chroma,
            };
            // Taken frames go to the disk; a refused one (queue full) comes back for reuse.
            image = r.record(raw).map(|f| f.image);
        }
        if let (Some(cam), Some(img)) = (&self.camera, image) {
            cam.recycle(img);
        }
        let reference_ready = self.reference_request.filter(|_| self.pipeline.has_reference());
        let mut wake = false;
        {
            let mut o = lock(&self.outbox);
            if let Some(r) = reference_ready {
                o.reference = Some(r);
                self.reference_request = None;
                wake = true;
            }
            if let Some(e) = ev.estimate {
                o.estimates.push_back(e);
                while o.estimates.len() > MAX_QUEUED_ESTIMATES {
                    o.estimates.pop_front();
                }
                wake = true;
            }
            if let Some(p) = ev.preview {
                o.preview = Some(p);
                wake = true;
            }
            if let Some(s) = self.debouncer.update(ev.status, t) {
                o.status = s;
                wake = true;
            }
        }
        if wake {
            self.waker.wake();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_names() {
        assert_eq!(device_selector("default"), DeviceSelector::First);
        assert_eq!(device_selector(" DEFAULT "), DeviceSelector::First);
        assert_eq!(device_selector(""), DeviceSelector::First);
        assert_eq!(device_selector("1"), DeviceSelector::Index(1));
        assert_eq!(device_selector("Logitech"), DeviceSelector::NameContains("Logitech".into()));
    }

    /// The automatic mode choice on the shapes of real cameras' native lists.
    #[test]
    fn automatic_capture_mode() {
        use gaze_capture::{NativeFormat, VideoSubtype::*, choose_format};
        let nf = |index, subtype, width, height, fps_num, fps_den| NativeFormat { index, subtype, width, height, fps_num, fps_den };
        let p = capture_preference();
        let r = camera_request(&CameraConfig { device: "2".into() });
        assert_eq!((r.device, r.open_timeout, r.preference, r.capture_chroma), (DeviceSelector::Index(2), OPEN_TIMEOUT, p, false));
        let pick = |list: &[NativeFormat]| choose_format(list, &p).map(|f| f.to_string());
        // C920 shape: NV12/MJPG/H264 at 30 up to 1080p, YUY2 1080p at 5 and 2304x1536 at 2.
        let mut c920 = Vec::new();
        for (i, (w, h)) in [(640, 480), (1280, 720), (1600, 896), (1920, 1080)].into_iter().enumerate() {
            let i = i as u32 * 10;
            c920.extend([nf(i, Yuy2, w, h, if w > 640 { 5 } else { 30 }, 1), nf(i + 1, Nv12, w, h, 30, 1), nf(i + 2, Mjpg, w, h, 30, 1), nf(i + 3, H264, w, h, 30, 1)]);
        }
        c920.push(nf(99, Yuy2, 2304, 1536, 2, 1));
        assert_eq!(pick(&c920).as_deref(), Some("NV12 1920x1080@30.00"));
        // A 60 fps camera: rates above 30 buy nothing, so the uncompressed 30 fps mode wins
        // over MJPG at 60, and 1080p30 over 720p60.
        let fast = [nf(0, Mjpg, 1920, 1080, 60, 1), nf(1, Nv12, 1920, 1080, 30, 1), nf(2, Nv12, 1280, 720, 60, 1)];
        assert_eq!(pick(&fast).as_deref(), Some("NV12 1920x1080@30.00"));
        // A 4K camera is capped at 1080p.
        let uhd = [nf(0, Mjpg, 3840, 2160, 30, 1), nf(1, Mjpg, 2560, 1440, 30, 1), nf(2, Mjpg, 1920, 1080, 30, 1)];
        assert_eq!(pick(&uhd).as_deref(), Some("MJPG 1920x1080@30.00"));
        // A laptop camera with 720p at 30 at most.
        let laptop = [nf(0, Yuy2, 1280, 720, 10, 1), nf(1, Mjpg, 1280, 720, 30, 1), nf(2, Yuy2, 640, 480, 30, 1)];
        assert_eq!(pick(&laptop).as_deref(), Some("MJPG 1280x720@30.00"));
        // Nothing at 30: 24 fps at the largest size, then the fastest.
        let slow = [nf(0, Yuy2, 1920, 1080, 15, 1), nf(1, Yuy2, 1280, 720, 24, 1), nf(2, Yuy2, 640, 480, 25, 1)];
        assert_eq!(pick(&slow).as_deref(), Some("YUY2 1280x720@24.00"));
        let slower = [nf(0, Yuy2, 1920, 1080, 5, 1), nf(1, Yuy2, 1280, 720, 15, 1)];
        assert_eq!(pick(&slower).as_deref(), Some("YUY2 1280x720@15.00"));
    }

    #[test]
    fn guessed_face_is_centred_and_inside() {
        let b = guess_face_box(1280, 720);
        assert!((b.x + 0.5 * b.w - 640.0).abs() < 1e-3);
        assert!(b.x > 0.0 && b.y > 0.0 && b.x + b.w < 1280.0 && b.y + b.h < 720.0);
    }

    /// The thread, the command protocol and the outbox, without a camera: `start` is never
    /// called here (it would open the webcam), so this checks only the UI-side bookkeeping.
    #[test]
    fn ui_side_never_blocks_before_start() {
        let mut b = CameraBackend::new(CameraSettings::from_config(&Config::default()));
        b.begin_calibration();
        b.begin_target(0, [0.5, 0.5]);
        b.set_active(false);
        let u = b.poll();
        assert_eq!(u.status, BackendStatus::Starting);
        assert!(u.estimates.is_empty() && u.calibration_result.is_none());
        // A stale result (older run) is dropped; the current one is delivered once.
        lock(&b.outbox).result = Some((0, Err("old".into())));
        assert!(b.poll().calibration_result.is_none());
        lock(&b.outbox).result = Some((1, Err("now".into())));
        assert_eq!(b.poll().calibration_result, Some(Err("now".into())));
        lock(&b.outbox).result = Some((1, Err("again".into())));
        assert!(b.poll().calibration_result.is_none(), "delivered at most once per run");
        b.shutdown();
        b.shutdown();
    }

    /// A head movement setting chosen while a run was going is applied once the run ends, also
    /// when it ends with a failed fit (for which the shell sends no Commit or Cancel).
    #[test]
    fn a_failed_run_also_ends_it_for_the_deferred_refit() {
        assert!(may_end_a_run(&Cmd::Finish(3)), "a failed Finish is the last command of its run");
        assert!(may_end_a_run(&Cmd::Commit(3)) && may_end_a_run(&Cmd::Cancel(3)));
        assert!(!may_end_a_run(&Cmd::Begin(3)) && !may_end_a_run(&Cmd::EndTarget(3, 0)));
    }

    /// The UI side tells the worker to activate a fit only when the shell takes the result.
    #[test]
    fn only_results_the_shell_takes_are_committed() {
        use crate::backend::CalibrationGrade;
        let ok = || Ok(CalibrationSummary { mean_error: 0.05, grade: CalibrationGrade::Fair, points_used: 13, points_total: 13, notes: Vec::new(), touch_up: None, run_out_error: None });
        let mut b = CameraBackend::new(CameraSettings::from_config(&Config::default()));
        let (tx, rx) = mpsc::channel();
        b.tx = Some(tx);
        let sent = |rx: &Receiver<Cmd>| rx.try_iter().map(|c| format!("{c:?}")).collect::<Vec<_>>();
        // Run 1 arrives while the shell waits: committed.
        b.begin_calibration();
        b.finish_calibration();
        lock(&b.outbox).result = Some((1, ok()));
        assert!(b.poll().calibration_result.is_some());
        assert_eq!(sent(&rx), ["Begin(1)", "Finish(1)", "Commit(1)"]);
        // Run 2: the shell's compute timeout fires first (it cancels), then the fit arrives.
        b.begin_calibration();
        b.finish_calibration();
        b.cancel_calibration();
        lock(&b.outbox).result = Some((2, ok()));
        assert!(b.poll().calibration_result.is_none());
        assert_eq!(sent(&rx), ["Begin(2)", "Finish(2)", "Cancel(2)"], "no commit for a run the shell gave up on");
        // Run 3: a failure is delivered but there is nothing to commit.
        b.begin_calibration();
        b.finish_calibration();
        lock(&b.outbox).result = Some((3, Err("no".into())));
        assert!(b.poll().calibration_result.is_some());
        assert_eq!(sent(&rx), ["Begin(3)", "Finish(3)"]);
        b.tx = None;
    }

    /// The head-reference signal is per request: only the latest request of the current run
    /// counts, and it is a level until the run ends.
    #[test]
    fn reference_ready_follows_the_latest_request() {
        let mut b = CameraBackend::new(CameraSettings::from_config(&Config::default()));
        let (tx, rx) = mpsc::channel();
        b.tx = Some(tx);
        assert!(!b.begin_reference(), "no run, nothing to wait for");
        b.begin_calibration();
        assert!(b.begin_reference());
        assert!(!b.poll().reference_ready);
        lock(&b.outbox).reference = Some((1, 1));
        assert!(b.poll().reference_ready);
        assert!(b.poll().reference_ready, "a level, not an event");
        // Requested again: the old capture no longer counts.
        assert!(b.begin_reference());
        assert!(!b.poll().reference_ready);
        lock(&b.outbox).reference = Some((1, 2));
        assert!(b.poll().reference_ready);
        // A new run: the previous run's reference never counts.
        b.cancel_calibration();
        assert!(!b.poll().reference_ready);
        b.begin_calibration();
        assert!(!b.poll().reference_ready);
        let sent: Vec<String> = rx.try_iter().map(|c| format!("{c:?}")).collect();
        assert_eq!(sent, ["Begin(1)", "Reference(1, 1)", "Reference(1, 2)", "Cancel(1)", "Begin(2)"]);
        // Stage reports only matter (and are only sent) when raw recording is on.
        b.calibration_stage(&CalibrationStage::Computing);
        assert_eq!(rx.try_iter().count(), 0);
        assert!(b.raw_recording().is_none());
        b.tx = None;
    }

    #[test]
    fn raw_recording_settings() {
        let mut cfg = Config::default();
        let plain = CameraSettings::from_config(&cfg);
        assert!(!plain.request.capture_chroma && plain.raw.is_none() && plain.pipeline.abort_without_eyes);
        cfg.debug.record_dir = Some(PathBuf::from("C:\\rec"));
        cfg.debug.record_raw_dir = Some(PathBuf::from("D:\\raw"));
        let s = CameraSettings::from_config(&cfg);
        assert!(s.request.capture_chroma, "raw recording saves the colour planes");
        assert!(!s.pipeline.abort_without_eyes, "and never stops a run early");
        assert!(s.recorder.is_none(), "raw takes precedence over the normal recording");
        let raw = s.raw.clone().unwrap();
        assert_eq!((raw.dir, raw.max_bytes), (PathBuf::from("D:\\raw"), 4000u64 << 20));
        let b = CameraBackend::new(s);
        assert_eq!(b.raw_recording(), Some(Path::new("D:\\raw")));
        // Without raw recording the normal one still works and stays luma-only.
        cfg.debug.record_raw_dir = None;
        let s = CameraSettings::from_config(&cfg);
        assert!(s.recorder.is_some() && !s.request.capture_chroma);
        let h = raw_header("landmarks", "Cam (1280x720 @ 30.00 fps)", Some([1279, 719]), [3840, 2160], true);
        assert!(h.contains("frame size: 1279x719 (luma), 640x360 (each chroma plane") && h.contains("monitor: 3840x2160"), "{h}");
        assert!(h.contains("\ntracker: landmarks\ncamera: Cam"), "{h}");
    }

    /// The worker measures the delivered rate on the camera clock and shows it, with the
    /// capture size, in the preview readout.
    #[test]
    fn worker_measures_the_delivered_frame_rate() {
        use crate::pipeline_tests::MONITOR;
        use gaze_types::GrayImage;
        use std::time::Instant;
        let (_tx, rx) = mpsc::channel();
        let mut w = Worker::new(CameraSettings::from_config(&Config::default()), rx, Arc::new(Mutex::new(Outbox::new())), UiWaker::noop(), ShellClock::new(), MONITOR);
        w.frame_size = Some([64, 48]);
        w.pipeline.set_preview_enabled(true);
        let feed = |w: &mut Worker, from: u64, n: u64, hns_per_frame: i64| {
            for seq in from..from + n {
                let now = Instant::now();
                w.on_frame(Frame {
                    image: GrayImage { width: 64, height: 48, data: vec![90; 64 * 48] },
                    timestamp: gaze_capture::seconds_since_epoch(now),
                    captured_at: now,
                    arrived_at: now,
                    device_time_hns: Some(5_000_000_000 + seq as i64 * hns_per_frame),
                    sequence: seq,
                    dropped: 0,
                    chroma: None,
                });
            }
        };
        feed(&mut w, 1, 30, 333_333);
        assert_eq!(w.capture_info, "64x48", "size first, the rate once measured");
        feed(&mut w, 31, 170, 333_333);
        assert_eq!(w.capture_info, "64x48 30 fps");
        assert!((w.rate.rate().unwrap() - 30.0).abs() < 0.01);
        // Dim light: the camera halves its rate.
        feed(&mut w, 201, 150, 666_667);
        assert_eq!(w.capture_info, "64x48 15 fps");
        // A reopened camera starts over.
        w.rate.reset();
        w.set_capture_info(None);
        assert_eq!(w.capture_info, "64x48");
    }

    /// The worker in raw mode on synthetic frames: every frame of the run (luma and chroma) is
    /// handed to the raw recorder, labelled by phase; nothing after the run ends.
    #[test]
    fn worker_saves_every_frame_of_a_run_in_raw_mode() {
        use crate::pipeline_tests::{CAMERA, MONITOR, Sim};
        use gaze_capture::ChromaPlanes;
        use gaze_types::GrayImage;
        use std::time::Instant;
        let dir = std::env::temp_dir().join(format!("gaze-overlay-worker-raw-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = Config::default();
        cfg.debug.record_raw_dir = Some(dir.join("raw"));
        let mut settings = CameraSettings::from_config(&cfg);
        settings.calibration_path = dir.join("calibration.bin");
        let (_tx, rx) = mpsc::channel();
        let outbox = Arc::new(Mutex::new(Outbox::new()));
        let clock = ShellClock::new();
        let mut w = Worker::new(settings, rx, Arc::clone(&outbox), UiWaker::noop(), clock, MONITOR);
        w.pipeline.set_camera(CAMERA);
        w.camera_desc = "Synthetic Cam".into();
        w.frame_size = Some([640, 480]);
        let mut sim = Sim::new(5);
        let mut seq = 0u64;
        let mut feed = |w: &mut Worker, n: usize| {
            for _ in 0..n {
                let (image, _, _) = sim.next([0.5, 0.5]);
                seq += 1;
                let now = Instant::now();
                let plane = || GrayImage { width: 320, height: 240, data: vec![128; 320 * 240] };
                w.on_frame(Frame {
                    image,
                    timestamp: gaze_capture::seconds_since_epoch(now),
                    captured_at: now,
                    arrived_at: now,
                    device_time_hns: Some(seq as i64 * 333_333),
                    sequence: seq,
                    dropped: 0,
                    chroma: Some(ChromaPlanes { u: plane(), v: plane() }),
                });
            }
        };
        feed(&mut w, 3); // before the run: not recorded
        assert!(w.handle(Cmd::Begin(1)));
        let run_dir = w.raw.as_ref().and_then(|r| r.session_dir()).expect("recording").to_path_buf();
        assert!(w.handle(Cmd::Stage(clock.now(), CalibrationStage::Intro {
            targets: vec![[0.5, 0.5]],
            intro_seconds: 4.0,
            travel_seconds: 0.8,
            collect_seconds: 1.0,
            reference_timeout_seconds: 10.0,
        })));
        // Frames captured strictly after each stage report.
        std::thread::sleep(Duration::from_millis(5));
        feed(&mut w, 4);
        assert!(w.handle(Cmd::Reference(1, 1)));
        assert!(w.handle(Cmd::Stage(clock.now(), CalibrationStage::WaitReference { index: 0, pos: [0.5, 0.5] })));
        std::thread::sleep(Duration::from_millis(5));
        feed(&mut w, 4);
        assert!(w.handle(Cmd::Cancel(1)));
        feed(&mut w, 3); // after the run: not recorded
        let summaries = w.raw.as_mut().unwrap().finish("test", Duration::from_secs(10));
        let s = summaries.last().expect("writer finished");
        assert_eq!((s.frames_written, s.frames_dropped), (8, 0), "{s:?}");
        assert_eq!(s.stop_reason, "calibration cancelled");
        let csv = std::fs::read_to_string(run_dir.join("frames.csv")).unwrap();
        let phases: Vec<&str> = csv.lines().skip(1).map(|l| l.split(',').next().unwrap()).collect();
        assert_eq!(phases, ["intro", "intro", "intro", "intro", "wait_reference", "wait_reference", "wait_reference", "wait_reference"]);
        assert!(run_dir.join("frame-000004.pgm").exists() && run_dir.join("frame-000004.u.pgm").exists() && run_dir.join("frame-000011.v.pgm").exists());
        assert!(!run_dir.join("frame-000003.pgm").exists() && !run_dir.join("frame-000012.pgm").exists());
        let meta = std::fs::read_to_string(run_dir.join("metadata.txt")).unwrap();
        assert!(meta.contains("camera: Synthetic Cam") && meta.contains("frame size: 640x480 (luma), 320x240"), "{meta}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The worker side of the same protocol, on synthetic video: a fit is activated and saved
    /// only on `Commit`; one that completes after the shell gave up (its compute timeout sends
    /// `Cancel`) is discarded and the previous calibration stays, in memory and on disk.
    #[test]
    fn late_calibration_results_are_discarded() {
        use crate::pipeline_tests::{CAMERA, MONITOR, Sim, run_dots};
        let dir = std::env::temp_dir().join(format!("gaze-overlay-worker-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut settings = CameraSettings::from_config(&Config::default());
        settings.calibration_path = dir.join("calibration.bin");
        let path = settings.calibration_path.clone();
        let (_tx, rx) = mpsc::channel();
        let outbox = Arc::new(Mutex::new(Outbox::new()));
        let mut w = Worker::new(settings, rx, Arc::clone(&outbox), UiWaker::noop(), ShellClock::new(), MONITOR);
        w.pipeline.set_camera(CAMERA);
        let mut sim = Sim::new(11);
        for _ in 0..30 {
            sim.feed(&mut w.pipeline, [0.5, 0.5]);
        }
        let run = |w: &mut Worker, sim: &mut Sim, g: u64| {
            assert!(w.handle(Cmd::Begin(g)));
            assert_eq!(run_dots(&mut w.pipeline, sim, g, |_| false), Some(Ok(())));
            assert!(w.handle(Cmd::Finish(g)));
            let (rg, r) = lock(&outbox).result.take().expect("result delivered");
            assert_eq!(rg, g);
            r.expect("the fit succeeds")
        };

        // 1. Taken by the shell in time.
        run(&mut w, &mut sim, 1);
        assert!(!w.pipeline.is_calibrated() && !path.exists(), "nothing changes before the shell takes it");
        w.handle(Cmd::Commit(1));
        assert!(w.pipeline.is_calibrated());
        let first = std::fs::read(&path).expect("saved on commit");

        // 2. Finished after the shell gave up.
        run(&mut w, &mut sim, 2);
        w.handle(Cmd::Cancel(2));
        w.handle(Cmd::Commit(2)); // can't happen (the shell sends none), and would be ignored
        assert!(w.unconfirmed.is_none() && !w.pipeline.has_uncommitted_calibration());
        assert!(w.pipeline.is_calibrated(), "the previous calibration is back in use");
        assert_eq!(std::fs::read(&path).unwrap(), first, "the saved file is untouched");
        let (_, blob) = saved::decode(&first).unwrap();
        assert_eq!(w.pipeline.installed_calibration_bytes(), Some(blob.to_vec()));
        assert!(!saved::samples_path(&path).exists(), "the classical tracker keeps no runs");

        // 3. Reset (tray menu), here in the middle of a run: the run ends, the calibration and
        // its file are gone.
        assert!(w.handle(Cmd::Begin(3)));
        assert!(w.handle(Cmd::ResetCalibration));
        assert!(w.run.is_none() && !w.pipeline.is_calibrating());
        sim.feed(&mut w.pipeline, [0.5, 0.5]);
        assert!(!w.pipeline.is_calibrated() && !path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The worker applies `[tracking] engine` before loading the saved calibration: the label
    /// reaches the preview readout, and only a choice that could not be honoured leaves a notice
    /// for the user.
    #[test]
    fn worker_applies_the_engine_setting() {
        use crate::engine::EngineKind;
        use crate::pipeline_tests::MONITOR;
        let worker = |setting: EngineSetting| {
            let mut cfg = Config::default();
            cfg.tracking.engine = setting;
            let mut settings = CameraSettings::from_config(&cfg);
            assert_eq!(settings.engine, setting);
            settings.landmark_model = Some(PathBuf::from("no-such-dir/none.onnx"));
            let (_tx, rx) = mpsc::channel();
            let outbox = Arc::new(Mutex::new(Outbox::new()));
            let mut w = Worker::new(settings, rx, Arc::clone(&outbox), UiWaker::noop(), ShellClock::new(), MONITOR);
            w.choose_engine();
            let notice = lock(&outbox).notice.take();
            (w, notice)
        };
        let (w, notice) = worker(EngineSetting::Classical);
        assert_eq!((w.pipeline.engine_label(), notice), ("classical", None));
        // Landmarks (asked for, or auto) with the model missing: the fallback, labelled, with a
        // banner.
        for setting in [EngineSetting::Auto, EngineSetting::Landmarks] {
            let (w, notice) = worker(setting);
            assert_eq!((w.pipeline.engine_kind(), w.pipeline.engine_label()), (EngineKind::Classical, "classical (fallback)"));
            assert!(notice.expect("a banner").starts_with("Using the classical eye tracker"));
        }
        // The notice reaches the shell once.
        let mut b = CameraBackend::new(CameraSettings::from_config(&Config::default()));
        lock(&b.outbox).notice = Some("x".into());
        assert_eq!(b.poll().notice.as_deref(), Some("x"));
        assert_eq!(b.poll().notice, None);
    }
}
