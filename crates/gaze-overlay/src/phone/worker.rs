//! The iPhone receiver thread and its UI-side handle ([`PhoneInput`]).
//!
//! The thread owns the UDP socket and the protocol's [`Receiver`]; it sends nothing except the
//! receiver's authenticated replies. The socket is open only while the iPhone input is on, a
//! phone is paired, and something needs it: the overlay needs gaze, a calibration is running,
//! or the settings window's iPhone tab is open. Before it closes, the phone gets a BYE.
//!
//! Frames become [`PhoneSample`]s on the app's clock (the receiver moves capture times to the
//! PC clock, which takes care of the clock offset and the network latency). They feed:
//!
//! * the live estimate, through the calibration and the same temporal filter as the webcam;
//! * the calibration: the frames of each dot's window (trimmed at both ends) and of the
//!   head-movement step, taken from a 20 s history once the window's last frame can have
//!   arrived; the fit runs on its own thread, so the socket keeps being served;
//! * the "phone moved" check: gravity compared with the calibration's;
//! * the raw recording (`phone.csv`), only when raw recording is on, during calibration runs.

use std::collections::VecDeque;
use std::io::{ErrorKind, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver as ChannelRx, Sender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gaze_core::filter::{GazeFilter, TemporalConfig};
use gaze_phone::body::{ByeReason, PcState};
use gaze_phone::session::{EndReason, Event, FrameEvent, Output, Receiver, TimeSource};
use gaze_types::GazeEstimate;

use super::features::PhoneSample;
use super::fit::{DotFrames, FitConfig, PhoneCalibration, PhoneRun, fit_runs, recentre, tilt_degrees};
use super::store::{MAX_RUNS, PhoneFiles};
use crate::backend::{ShellClock, UiWaker};
use crate::config::{Config, GazeSource};

/// Seconds of frames kept for the calibration windows.
const HISTORY_SECONDS: f64 = 20.0;
/// Most frames kept in the history.
const HISTORY_FRAMES: usize = 4000;
/// Seconds dropped at the start and end of a dot's window.
const DOT_TRIM: (f64, f64) = (0.15, 0.05);
/// Seconds dropped at the start of the head-movement step.
const HEAD_TRIM: f64 = 0.3;
/// A window is harvested once this long has passed after it ends (later frames than that
/// have been captured after the window anyway).
const HARVEST_DELAY: f64 = 0.4;
/// Seconds without a frame after which the phone counts as quiet.
pub const QUIET_SECONDS: f64 = 1.0;
/// Runs whose gravity differs by more than this are not combined (degrees).
const POOL_TILT_DEGREES: f32 = 3.0;
/// "Phone moved" fires after this tilt (degrees) for [`MOVED_SECONDS`] ...
const MOVED_DEGREES: f32 = 5.0;
const MOVED_SECONDS: f64 = 2.0;
/// ... and re-arms below this.
const REARM_DEGREES: f32 = 3.0;
/// Raw recording: largest `phone.csv`.
const RAW_MAX_BYTES: u64 = 64 << 20;
/// Estimates kept for the UI between polls.
const MAX_QUEUED: usize = 512;
/// Datagrams handled per loop before commands are looked at again.
const BATCH: usize = 256;
/// The socket's read time-out (the loop's tick).
const TICK: Duration = Duration::from_millis(20);
/// Retry a failed bind after this long.
const BIND_RETRY: Duration = Duration::from_secs(5);
/// Dropped datagrams are logged at most this often.
const DROP_LOG_INTERVAL: Duration = Duration::from_secs(30);

/// The app's clock in nanoseconds for the protocol (never 0).
pub fn clock_ns(clock: &ShellClock) -> u64 {
    (clock.now().max(0.0) * 1e9) as u64 + 1
}

fn ns_to_seconds(ns: u64) -> f64 {
    ns.saturating_sub(1) as f64 / 1e9
}

/// Settings of the iPhone input.
#[derive(Debug, Clone, PartialEq)]
pub struct PhoneSettings {
    /// `[phone] enabled`.
    pub enabled: bool,
    /// `[phone] port`.
    pub port: u16,
    /// `[phone] source`.
    pub source: GazeSource,
    /// `[tracking] smoothing`.
    pub smoothing: f32,
    /// `[tracking] covariance_scale`.
    pub covariance_scale: f32,
}

impl PhoneSettings {
    /// From the config.
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            enabled: cfg.phone.enabled,
            port: u16::try_from(cfg.phone.port).unwrap_or(gaze_phone::DEFAULT_PORT),
            source: cfg.phone.source,
            smoothing: cfg.tracking.smoothing,
            covariance_scale: cfg.tracking.covariance_scale,
        }
    }
}

/// Where things live (fixed for the thread's life).
#[derive(Debug, Clone, PartialEq)]
pub struct PhoneEnvironment {
    /// The pairing and calibration files.
    pub files: PhoneFiles,
    /// Address to listen on: every adapter in the app, loopback in tests.
    pub bind: IpAddr,
    /// Raw recording folder, when raw recording is on.
    pub raw_dir: Option<PathBuf>,
    /// Fit options.
    pub fit: FitConfig,
}

impl PhoneEnvironment {
    /// The app's: the data folder, every adapter, raw recording as configured.
    pub fn from_config(cfg: &Config) -> Self {
        Self { files: PhoneFiles::default_location(), bind: IpAddr::V4(Ipv4Addr::UNSPECIFIED), raw_dir: cfg.debug.record_raw_dir.clone(), fit: FitConfig::default() }
    }
}

/// The connected phone, for the settings window.
#[derive(Debug, Clone, PartialEq)]
pub struct PhoneDevice {
    /// Model, as the app reported it.
    pub model: Option<String>,
    /// iOS version.
    pub os: Option<String>,
    /// App version.
    pub app: Option<String>,
    /// Where it sends from.
    pub peer: SocketAddr,
}

/// What the iPhone input is doing (for the status and the settings window).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhoneState {
    /// `[phone] enabled`.
    pub enabled: bool,
    /// A pairing key exists.
    pub paired: bool,
    /// The pairing file could not be read.
    pub pairing_error: Option<String>,
    /// The socket's address while open.
    pub listening: Option<SocketAddr>,
    /// Why the socket could not be opened.
    pub listen_error: Option<String>,
    /// The connected phone.
    pub device: Option<PhoneDevice>,
    /// Clock time of the newest frame (seconds).
    pub last_frame: Option<f64>,
    /// Frames per second received.
    pub fps: Option<f32>,
    /// The newest frame had a tracked face.
    pub face: bool,
    /// How capture times are found.
    pub time: Option<TimeSource>,
    /// Why the last session ended.
    pub ended: Option<String>,
    /// The calibration in use.
    pub calibration: Option<CalibrationFacts>,
    /// Calibration file problem.
    pub calibration_error: Option<String>,
    /// Tilt since the calibration (degrees).
    pub tilt: Option<f32>,
    /// Datagrams dropped since the thread started.
    pub dropped: u64,
}

impl PhoneState {
    /// Frames are arriving (the newest is less than [`QUIET_SECONDS`] old at `now`).
    pub fn streaming(&self, now: f64) -> bool {
        self.device.is_some() && self.last_frame.is_some_and(|t| now - t < QUIET_SECONDS)
    }
}

/// The calibration in use, in brief.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationFacts {
    /// Held-out error (normalized units).
    pub held_out: f32,
    /// Whether that is the nested error.
    pub nested: bool,
    /// Leave-one-run-out error.
    pub run_out: Option<f32>,
    /// Runs combined.
    pub runs: u32,
    /// Feature set name.
    pub model: &'static str,
    /// A quick re-centre offset is applied.
    pub offset: bool,
}

impl CalibrationFacts {
    fn of(c: &PhoneCalibration) -> Self {
        Self { held_out: c.held_out_error, nested: c.nested_error.is_some(), run_out: c.run_out_error, runs: c.runs, model: c.set.name(), offset: c.offset != [0.0, 0.0] }
    }
}

/// The iPhone side of a calibration run or quick re-centre.
#[derive(Debug, Clone, PartialEq)]
pub enum PhoneOutcome {
    /// A calibration was fitted.
    Calibrated {
        /// Held-out error.
        held_out: f32,
        /// It is the nested error.
        nested: bool,
        /// Leave-one-run-out error (two runs or more).
        run_out: Option<f32>,
        /// Runs combined.
        runs: u32,
        /// Earlier runs set aside because the phone was turned since.
        set_aside: usize,
        /// Dots with enough frames / dots shown.
        dots: (u32, usize),
        /// The runs the fit used and its options (for the comparison with the webcam).
        data: super::compare::Shared<super::compare::PhoneRuns>,
    },
    /// A quick re-centre.
    Recentred {
        /// Error before.
        before: f32,
        /// Error after.
        after: f32,
        /// The offset is worth applying.
        applied: bool,
    },
}

/// What a calibration run of the iPhone came to (or why it failed).
pub type RunResult = Result<PhoneOutcome, String>;

/// What [`PhoneInput::poll`] collected since the last call.
#[derive(Debug, Default)]
pub struct Polled {
    /// New gaze estimates (only while the iPhone is the source and no run is going).
    pub estimates: Vec<GazeEstimate>,
    /// A run's result, with the generation it belongs to.
    pub result: Option<(u64, RunResult)>,
    /// The phone has just been found turned by this many degrees since its calibration.
    pub moved: Option<f32>,
    /// The current state.
    pub state: PhoneState,
}

#[derive(Debug)]
enum Cmd {
    Settings(PhoneSettings),
    Active(bool),
    Wanted(bool),
    Pairing,
    Begin(u64),
    BeginTouchUp(u64),
    Target(u64, [f32; 2], f64),
    EndTarget(u64, f64),
    HeadMovement(u64, Option<[f32; 2]>, f64),
    Finish(u64, f64),
    Commit(u64, Option<u64>),
    Cancel(u64),
    Reset,
    Shutdown,
}

#[derive(Debug, Default)]
struct Outbox {
    estimates: VecDeque<GazeEstimate>,
    result: Option<(u64, RunResult)>,
    moved: Option<f32>,
    state: PhoneState,
}

type Shared = Arc<Mutex<Outbox>>;

fn lock(o: &Shared) -> std::sync::MutexGuard<'_, Outbox> {
    o.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The UI side of the iPhone input. Never blocks except in [`PhoneInput::shutdown`].
pub struct PhoneInput {
    tx: Option<Sender<Cmd>>,
    outbox: Shared,
    thread: Option<JoinHandle<()>>,
    clock: ShellClock,
}

impl PhoneInput {
    /// Starts the thread (the socket opens only when needed).
    pub fn start(env: PhoneEnvironment, settings: PhoneSettings, waker: UiWaker, clock: ShellClock) -> Self {
        let (tx, rx) = mpsc::channel();
        let outbox: Shared = Arc::new(Mutex::new(Outbox::default()));
        let shared = Arc::clone(&outbox);
        let c = clock;
        let thread = std::thread::Builder::new()
            .name("gaze-phone".into())
            .spawn(move || Worker::new(env, settings, rx, shared, waker, c).run())
            .map_err(|e| tracing::error!("cannot start the iPhone thread: {e}"))
            .ok();
        Self { tx: thread.as_ref().map(|_| tx), outbox, thread, clock }
    }

    fn send(&self, c: Cmd) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(c);
        }
    }

    /// New settings.
    pub fn set_settings(&self, s: PhoneSettings) {
        self.send(Cmd::Settings(s));
    }

    /// Whether the overlay needs gaze.
    pub fn set_active(&self, a: bool) {
        self.send(Cmd::Active(a));
    }

    /// Whether the settings window's iPhone tab is open.
    pub fn set_wanted(&self, w: bool) {
        self.send(Cmd::Wanted(w));
    }

    /// The pairing file changed (paired or unpaired).
    pub fn pairing_changed(&self) {
        self.send(Cmd::Pairing);
    }

    /// Run `g` starts.
    pub fn begin(&self, g: u64) {
        self.send(Cmd::Begin(g));
    }

    /// Quick re-centre `g` starts.
    pub fn begin_touch_up(&self, g: u64) {
        self.send(Cmd::BeginTouchUp(g));
    }

    /// A dot settled at `pos`.
    pub fn begin_target(&self, g: u64, pos: [f32; 2]) {
        self.send(Cmd::Target(g, pos, self.clock.now()));
    }

    /// The dot's window ends.
    pub fn end_target(&self, g: u64) {
        self.send(Cmd::EndTarget(g, self.clock.now()));
    }

    /// The head-movement step starts (`Some`) or ends.
    pub fn head_movement(&self, g: u64, pos: Option<[f32; 2]>) {
        self.send(Cmd::HeadMovement(g, pos, self.clock.now()));
    }

    /// All dots shown: fit.
    pub fn finish(&self, g: u64) {
        self.send(Cmd::Finish(g, self.clock.now()));
    }

    /// The shell accepted run `g`: use and save the iPhone calibration. `webcam_run` is the id of
    /// the webcam run recorded with it (when the webcam calibrated too), kept with the run.
    pub fn commit(&self, g: u64, webcam_run: Option<u64>) {
        self.send(Cmd::Commit(g, webcam_run));
    }

    /// Run `g` is abandoned.
    pub fn cancel(&self, g: u64) {
        self.send(Cmd::Cancel(g));
    }

    /// Forget the iPhone calibration (not the pairing).
    pub fn reset(&self) {
        self.send(Cmd::Reset);
    }

    /// New estimates, the result of a run if it arrived, the tilt (degrees) when the phone has
    /// just been found turned since its calibration, and the state.
    pub fn poll(&self) -> Polled {
        let mut o = lock(&self.outbox);
        Polled { estimates: o.estimates.drain(..).collect(), result: o.result.take(), moved: o.moved.take(), state: o.state.clone() }
    }

    /// The state only.
    pub fn state(&self) -> PhoneState {
        lock(&self.outbox).state.clone()
    }

    /// Closes the socket (with a BYE) and stops the thread.
    pub fn shutdown(&mut self) {
        self.send(Cmd::Shutdown);
        self.tx = None;
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for PhoneInput {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct Window {
    target: [f32; 2],
    head: bool,
    from: f64,
    to: f64,
}

struct Run {
    g: u64,
    touch_up: bool,
    open: Option<([f32; 2], bool, f64)>,
    windows: Vec<Window>,
    dots: Vec<DotFrames>,
    finish_at: Option<f64>,
}

enum Unconfirmed {
    Calibration(u64, Box<PhoneCalibration>, Vec<PhoneRun>),
    Offset(u64, [f64; 2]),
}

type FitResult = (u64, Result<(Box<PhoneCalibration>, Vec<PhoneRun>, PhoneOutcome), String>);

struct RawCsv {
    file: std::io::BufWriter<std::fs::File>,
    written: u64,
    full: bool,
}

struct Worker {
    env: PhoneEnvironment,
    settings: PhoneSettings,
    rx: ChannelRx<Cmd>,
    outbox: Shared,
    waker: UiWaker,
    clock: ShellClock,
    receiver: Receiver,
    socket: Option<UdpSocket>,
    bind_failed_at: Option<(Instant, u16)>,
    active: bool,
    wanted: bool,
    state: PhoneState,
    history: VecDeque<PhoneSample>,
    calibration: Option<PhoneCalibration>,
    runs: Vec<PhoneRun>,
    run: Option<Run>,
    unconfirmed: Option<Unconfirmed>,
    fit_rx: Option<ChannelRx<FitResult>>,
    fit_run: Option<u64>,
    filter: GazeFilter,
    gravity: Option<[f32; 3]>,
    tilted_since: Option<f64>,
    moved_armed: bool,
    rate: VecDeque<f64>,
    raw: Option<RawCsv>,
    last_drop_log: Instant,
    logged_drops: u64,
    face_lost_sent: bool,
}

impl Worker {
    fn new(env: PhoneEnvironment, settings: PhoneSettings, rx: ChannelRx<Cmd>, outbox: Shared, waker: UiWaker, clock: ShellClock) -> Self {
        let filter = GazeFilter::new(TemporalConfig::with_smoothing(settings.smoothing));
        let mut w = Self {
            env,
            settings,
            rx,
            outbox,
            waker,
            clock,
            receiver: Receiver::new(Some(env!("CARGO_PKG_VERSION").to_string())),
            socket: None,
            bind_failed_at: None,
            active: true,
            wanted: false,
            state: PhoneState::default(),
            history: VecDeque::new(),
            calibration: None,
            runs: Vec::new(),
            run: None,
            unconfirmed: None,
            fit_rx: None,
            fit_run: None,
            filter,
            gravity: None,
            tilted_since: None,
            moved_armed: true,
            rate: VecDeque::new(),
            raw: None,
            last_drop_log: Instant::now(),
            logged_drops: 0,
            face_lost_sent: false,
        };
        w.load_key();
        match w.env.files.load_calibration() {
            Ok(Some((c, runs))) => {
                tracing::info!("iPhone calibration loaded: {} model, held-out error {:.4}, {} run(s)", c.set.name(), c.held_out_error, c.runs);
                w.calibration = Some(c);
                w.runs = runs;
            }
            Ok(None) => {}
            Err(e) => {
                tracing::warn!("{e}");
                w.state.calibration_error = Some(e);
            }
        }
        w
    }

    fn load_key(&mut self) {
        let key = match self.env.files.load_key() {
            Ok(k) => {
                self.state.pairing_error = None;
                k
            }
            Err(e) => {
                tracing::warn!("iPhone pairing: {e}");
                self.state.pairing_error = Some(e);
                None
            }
        };
        let mut out = Output::default();
        if let Err(e) = self.receiver.set_key(key, &mut out) {
            tracing::warn!("iPhone pairing key unusable: {e}");
        }
        self.state.paired = self.receiver.is_paired();
        self.flush(out);
    }

    fn run(mut self) {
        loop {
            if !self.commands() {
                break;
            }
            self.update_socket();
            self.receive();
            let now_ns = clock_ns(&self.clock);
            let mut out = Output::default();
            self.receiver.tick(now_ns, &mut out);
            self.flush(out);
            self.harvest();
            self.collect_fit();
            self.log_drops();
            self.publish();
        }
        self.close_socket();
        self.publish();
    }

    /// Handles queued commands; waits a tick for one when the socket is closed. `false` on
    /// shutdown.
    fn commands(&mut self) -> bool {
        if self.socket.is_none() {
            match self.rx.recv_timeout(TICK) {
                Ok(c) => {
                    if !self.handle(c) {
                        return false;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return false,
            }
        }
        loop {
            match self.rx.try_recv() {
                Ok(c) => {
                    if !self.handle(c) {
                        return false;
                    }
                }
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => return false,
            }
        }
    }

    fn handle(&mut self, c: Cmd) -> bool {
        match c {
            Cmd::Shutdown => return false,
            Cmd::Settings(s) => {
                if s.smoothing != self.settings.smoothing {
                    self.filter.set_config(TemporalConfig::with_smoothing(s.smoothing));
                }
                if s.port != self.settings.port && self.socket.is_some() {
                    tracing::info!("iPhone input: port changed to {}", s.port);
                    self.close_socket();
                }
                if s.enabled != self.settings.enabled {
                    tracing::info!("iPhone input {}", if s.enabled { "turned on" } else { "turned off" });
                }
                if s.source != self.settings.source {
                    tracing::info!("gaze source: {}", s.source.name());
                    self.filter.reset();
                }
                self.bind_failed_at = None;
                self.settings = s;
            }
            Cmd::Active(a) => self.active = a,
            Cmd::Wanted(w) => self.wanted = w,
            Cmd::Pairing => {
                self.load_key();
                self.bind_failed_at = None;
            }
            Cmd::Begin(g) | Cmd::BeginTouchUp(g) => {
                let touch_up = matches!(c, Cmd::BeginTouchUp(_));
                self.unconfirmed = None;
                self.fit_rx = None;
                self.stop_raw("superseded by a new run");
                self.run = Some(Run { g, touch_up, open: None, windows: Vec::new(), dots: Vec::new(), finish_at: None });
                self.start_raw(g, touch_up);
            }
            Cmd::Target(g, pos, t) if self.run_is(g) => {
                self.raw_event(t, &format!("target_begin {:.4} {:.4}", pos[0], pos[1]));
                if let Some(r) = &mut self.run {
                    r.open = Some((pos, false, t));
                }
            }
            Cmd::HeadMovement(g, Some(pos), t) if self.run_is(g) => {
                self.raw_event(t, &format!("head_movement_begin {:.4} {:.4}", pos[0], pos[1]));
                if let Some(r) = &mut self.run {
                    r.open = Some((pos, true, t));
                }
            }
            Cmd::EndTarget(g, t) | Cmd::HeadMovement(g, None, t) if self.run_is(g) => {
                self.raw_event(t, "window_end");
                if let Some(r) = &mut self.run
                    && let Some((target, head, from)) = r.open.take()
                {
                    r.windows.push(Window { target, head, from, to: t });
                }
            }
            Cmd::Finish(g, t) if self.run_is(g) => {
                if let Some(r) = &mut self.run {
                    r.finish_at = Some(t);
                }
            }
            Cmd::Commit(g, webcam_run) => self.commit(g, webcam_run),
            Cmd::Cancel(g) => {
                if self.run_is(g) {
                    self.run = None;
                    self.stop_raw("cancelled");
                }
                if self.unconfirmed.as_ref().is_some_and(|u| u.run() == g) {
                    self.unconfirmed = None;
                }
                if self.fit_run == Some(g) {
                    self.fit_rx = None;
                    self.fit_run = None;
                }
            }
            Cmd::Reset => {
                if self.run.take().is_some() {
                    self.stop_raw("cancelled (reset)");
                }
                self.unconfirmed = None;
                self.fit_rx = None;
                self.fit_run = None;
                self.calibration = None;
                self.runs.clear();
                self.filter.reset();
                self.state.calibration_error = None;
                self.tilted_since = None;
                self.moved_armed = true;
                match self.env.files.delete_calibration() {
                    Ok(true) => tracing::info!("iPhone calibration deleted ({})", self.env.files.calibration().display()),
                    Ok(false) => {}
                    Err(e) => tracing::warn!("cannot delete {}: {e}", self.env.files.calibration().display()),
                }
            }
            Cmd::Target(..) | Cmd::EndTarget(..) | Cmd::HeadMovement(..) | Cmd::Finish(..) => {}
        }
        true
    }

    fn run_is(&self, g: u64) -> bool {
        self.run.as_ref().is_some_and(|r| r.g == g)
    }

    fn needed(&self) -> bool {
        self.settings.enabled && self.receiver.is_paired() && (self.active || self.wanted || self.run.is_some() || self.fit_rx.is_some())
    }

    fn update_socket(&mut self) {
        let state = if self.run.is_some() {
            PcState::CALIBRATING
        } else if self.active && self.settings.source == GazeSource::Iphone && self.calibration.is_some() {
            PcState::LIVE
        } else {
            PcState::CONNECTED
        };
        self.receiver.set_state(state);
        if !self.needed() {
            if self.socket.is_some() {
                self.close_socket();
            }
            self.state.listen_error = None;
            return;
        }
        if self.socket.is_some() {
            return;
        }
        if let Some((at, port)) = self.bind_failed_at
            && port == self.settings.port
            && at.elapsed() < BIND_RETRY
        {
            return;
        }
        match self.open_socket() {
            Ok(s) => {
                let addr = s.local_addr().ok();
                tracing::info!("iPhone input: listening on UDP {}", addr.map_or_else(|| "?".to_string(), |a| a.to_string()));
                self.state.listening = addr;
                self.state.listen_error = None;
                self.bind_failed_at = None;
                self.socket = Some(s);
            }
            Err(e) => {
                let msg = if e.kind() == ErrorKind::AddrInUse {
                    format!("UDP port {} is in use by another program; choose another port in Settings, iPhone tab, and pair again.", self.settings.port)
                } else {
                    format!("Cannot listen on UDP port {}: {e}", self.settings.port)
                };
                if self.state.listen_error.as_deref() != Some(&msg) {
                    tracing::warn!("iPhone input: {msg}");
                }
                self.state.listen_error = Some(msg);
                self.bind_failed_at = Some((Instant::now(), self.settings.port));
            }
        }
    }

    fn open_socket(&self) -> std::io::Result<UdpSocket> {
        let s = UdpSocket::bind(SocketAddr::new(self.env.bind, self.settings.port))?;
        s.set_read_timeout(Some(TICK))?;
        Ok(s)
    }

    fn close_socket(&mut self) {
        let mut out = Output::default();
        self.receiver.close(&mut out);
        self.flush(out);
        if self.socket.take().is_some() {
            tracing::info!("iPhone input: stopped listening");
        }
        self.state.listening = None;
    }

    /// Sends the replies and handles the events.
    fn flush(&mut self, out: Output) {
        if let Some(s) = &self.socket {
            for r in &out.replies {
                if let Err(e) = s.send_to(&r.datagram, r.to) {
                    tracing::debug!("iPhone input: cannot send to {}: {e}", r.to);
                }
            }
        }
        for e in out.events {
            self.event(e);
        }
    }

    fn receive(&mut self) {
        let Some(socket) = &self.socket else { return };
        let mut buf = [0u8; 2048];
        let mut got: Vec<(Vec<u8>, SocketAddr, u64)> = Vec::new();
        for i in 0..BATCH {
            if i == 1 {
                // After the first wait, read only what is already queued.
                let _ = socket.set_nonblocking(true);
            }
            match socket.recv_from(&mut buf) {
                Ok((n, from)) => got.push((buf[..n].to_vec(), from, clock_ns(&self.clock))),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => break,
                // An ICMP "port unreachable" for an earlier reply (Windows reports it on the
                // next receive), or a datagram larger than the buffer: nothing to act on.
                Err(_) => {}
            }
        }
        let _ = socket.set_nonblocking(false);
        for (datagram, from, now) in got {
            let mut out = Output::default();
            // Every refusal is counted by the receiver and logged in bulk.
            let _ = self.receiver.handle(&datagram, from, now, &mut out);
            self.flush(out);
        }
    }

    fn event(&mut self, e: Event) {
        match e {
            Event::Connected(p) => {
                tracing::info!(
                    "iPhone connected from {} ({}, iOS {}, app {})",
                    p.peer,
                    p.device_model.as_deref().unwrap_or("unknown model"),
                    p.os_version.as_deref().unwrap_or("?"),
                    p.app_version.as_deref().unwrap_or("?")
                );
                self.state.device = Some(PhoneDevice { model: p.device_model, os: p.os_version, app: p.app_version, peer: p.peer });
                self.state.ended = None;
                self.rate.clear();
            }
            Event::Ended(reason) => {
                let text = match reason {
                    EndReason::Timeout => "no data from the iPhone for 3 seconds".to_string(),
                    EndReason::Bye(r) if r == ByeReason::USER_STOPPED => "stopped on the iPhone".to_string(),
                    EndReason::Bye(r) => format!("the iPhone ended the session (reason {})", r.0),
                    EndReason::Replaced => "another session of the paired iPhone took over".to_string(),
                    EndReason::Closed => "this PC stopped listening".to_string(),
                    EndReason::Unpaired => "unpaired".to_string(),
                };
                tracing::info!("iPhone session ended: {text}");
                self.state.device = None;
                self.state.ended = Some(text);
                self.state.fps = None;
                self.state.face = false;
                self.push_lost();
            }
            Event::ClockUnusable => tracing::warn!("iPhone: its capture and send times are not on one clock; using arrival times (less exact)"),
            Event::Frame(f) => self.frame(f),
        }
    }

    fn frame(&mut self, f: FrameEvent) {
        let t = ns_to_seconds(f.capture_pc_ns);
        let arrival = ns_to_seconds(f.arrival_ns);
        self.state.last_frame = Some(arrival);
        self.state.time = Some(f.time);
        self.rate.push_back(arrival);
        while self.rate.front().is_some_and(|x| arrival - x > 2.0) {
            self.rate.pop_front();
        }
        if self.rate.len() >= 2 {
            let span = arrival - self.rate[0];
            if span > 0.2 {
                self.state.fps = Some(((self.rate.len() - 1) as f64 / span) as f32);
            }
        }
        if let Some(g) = f.frame.gravity
            && g.iter().all(|v| v.is_finite())
        {
            self.gravity = Some(match self.gravity {
                Some(p) => [0.9 * p[0] + 0.1 * g[0], 0.9 * p[1] + 0.1 * g[1], 0.9 * p[2] + 0.1 * g[2]],
                None => g,
            });
        }
        let sample = PhoneSample::from_frame(&f.frame, t);
        self.state.face = sample.is_some_and(|s| s.tracked);
        self.raw_frame(&f, arrival, sample.as_ref());
        let Some(s) = sample else {
            self.push_lost();
            return;
        };
        self.history.push_back(s);
        while self.history.len() > HISTORY_FRAMES || self.history.front().is_some_and(|h| t - h.t > HISTORY_SECONDS) {
            self.history.pop_front();
        }
        if self.settings.source != GazeSource::Iphone || self.run.is_some() {
            return;
        }
        if !s.usable() {
            if !s.tracked {
                self.push_lost();
            }
            return;
        }
        let Some(cal) = &self.calibration else { return };
        let Some(p) = cal.predict(&s) else { return };
        let scale = f64::from(self.settings.covariance_scale);
        let c = cal.covariance();
        let r = [[c[0][0] * scale, c[0][1] * scale], [c[1][0] * scale, c[1][1] * scale]];
        self.filter.update(t, p, r);
        let Some((x, cov)) = self.filter.estimate() else { return };
        let est = GazeEstimate {
            pos: [x[0].clamp(-0.5, 1.5) as f32, x[1].clamp(-0.5, 1.5) as f32],
            cov: [[cov[0][0] as f32, cov[0][1] as f32], [cov[1][0] as f32, cov[1][1] as f32]],
            confidence: 1.0,
            timestamp: t,
        };
        self.face_lost_sent = false;
        let mut o = lock(&self.outbox);
        o.estimates.push_back(est);
        while o.estimates.len() > MAX_QUEUED {
            o.estimates.pop_front();
        }
        drop(o);
        self.waker.wake();
    }

    /// One "tracking lost" estimate (confidence 0) when the face goes away.
    fn push_lost(&mut self) {
        if self.face_lost_sent || self.settings.source != GazeSource::Iphone {
            return;
        }
        self.face_lost_sent = true;
        self.filter.reset();
        let t = self.clock.now();
        lock(&self.outbox).estimates.push_back(GazeEstimate { pos: [0.5, 0.5], cov: [[1.0, 0.0], [0.0, 1.0]], confidence: 0.0, timestamp: t });
        self.waker.wake();
    }

    /// Moves finished windows' frames into the run; starts the fit once every window is in.
    fn harvest(&mut self) {
        let now = self.clock.now();
        let Some(run) = &mut self.run else { return };
        let newest = self.history.back().map_or(f64::NEG_INFINITY, |s| s.t);
        let mut i = 0;
        while i < run.windows.len() {
            let w = &run.windows[i];
            if now < w.to + HARVEST_DELAY && newest < w.to {
                i += 1;
                continue;
            }
            let w = run.windows.remove(i);
            let (from, to) = if w.head { (w.from + HEAD_TRIM, w.to) } else { (w.from + DOT_TRIM.0, w.to - DOT_TRIM.1) };
            let frames: Vec<PhoneSample> = self.history.iter().filter(|s| s.t >= from && s.t <= to).copied().collect();
            run.dots.push(DotFrames { target: w.target, head_movement: w.head, frames });
        }
        let ready = run.finish_at.is_some_and(|f| (run.windows.is_empty() && run.open.is_none()) || now >= f + 2.0 * HARVEST_DELAY);
        if !ready {
            return;
        }
        let Some(run) = self.run.take() else { return };
        let frames: usize = run.dots.iter().map(|d| d.frames.len()).sum();
        tracing::info!("iPhone: run {} collected {frames} frames on {} windows", run.g, run.dots.len());
        self.stop_raw("finished");
        let g = run.g;
        let new = PhoneRun { dots: run.dots, webcam_run: None };
        if run.touch_up {
            let result = match &self.calibration {
                None => Err("no iPhone calibration to re-centre".to_string()),
                Some(cal) => match recentre(cal, &new.dots, &self.env.fit) {
                    None => Err("too few iPhone frames on the re-centre dots".to_string()),
                    Some(re) => {
                        let applied = re.after < re.before * 0.8;
                        tracing::info!("iPhone quick re-centre: error {:.4} -> {:.4} on {} dots{}", re.before, re.after, re.dots, if applied { "" } else { " (not worth applying)" });
                        if applied {
                            self.unconfirmed = Some(Unconfirmed::Offset(g, re.offset));
                        }
                        Ok(PhoneOutcome::Recentred { before: re.before, after: re.after, applied })
                    }
                },
            };
            self.deliver(g, result);
            return;
        }
        // Earlier runs are combined only when the phone stands as it did then.
        let new_gravity = new.gravity();
        let (keep, aside): (Vec<PhoneRun>, Vec<PhoneRun>) = self.runs.iter().cloned().partition(|r| match (r.gravity(), new_gravity) {
            (Some(a), Some(b)) => tilt_degrees(a, b) <= POOL_TILT_DEGREES,
            _ => true,
        });
        let set_aside = aside.len();
        let mut pool: Vec<PhoneRun> = keep.into_iter().rev().take(MAX_RUNS - 1).collect::<Vec<_>>().into_iter().rev().collect();
        pool.push(new);
        let fit = self.env.fit.clone();
        let (tx, rx) = mpsc::channel();
        let waker = self.waker.clone();
        let spawned = std::thread::Builder::new().name("gaze-phone-fit".into()).spawn(move || {
            let result = fit_runs(&pool, &fit).map(|r| {
                let c = &r.calibration;
                tracing::info!(
                    "iPhone calibration: {} model, ridge {}, held-out error {:.4} ({}), LOTO {:.4}, leave-one-run-out {}, constant guess {:.4}, {} run(s), dots {}/{}, {:.2} s",
                    c.set.name(),
                    c.lambda,
                    c.held_out_error,
                    if r.nested { "nested" } else { "LOTO, nested skipped" },
                    c.loto_error,
                    c.run_out_error.map_or_else(|| "n/a".to_string(), |e| format!("{e:.4}")),
                    r.baseline,
                    c.runs,
                    c.dots_used,
                    r.dots_total,
                    r.seconds
                );
                let outcome = PhoneOutcome::Calibrated {
                    held_out: c.held_out_error,
                    nested: r.nested,
                    run_out: c.run_out_error,
                    runs: c.runs,
                    set_aside,
                    dots: (c.dots_used, r.dots_total),
                    data: super::compare::Shared::new(super::compare::PhoneRuns { runs: pool.clone(), cfg: fit.clone() }),
                };
                (Box::new(r.calibration), pool, outcome)
            });
            if let Err(e) = &result {
                tracing::info!("iPhone calibration failed: {e}");
            }
            let _ = tx.send((g, result.map_err(|e| e.to_string())));
            waker.wake();
        });
        match spawned {
            Ok(_) => {
                self.fit_rx = Some(rx);
                self.fit_run = Some(g);
            }
            Err(e) => self.deliver(g, Err(format!("cannot start the iPhone fit: {e}"))),
        }
    }

    fn collect_fit(&mut self) {
        let Some(rx) = &self.fit_rx else { return };
        match rx.try_recv() {
            Ok((g, result)) => {
                self.fit_rx = None;
                self.fit_run = None;
                let result = result.map(|(cal, runs, outcome)| {
                    self.unconfirmed = Some(Unconfirmed::Calibration(g, cal, runs));
                    outcome
                });
                self.deliver(g, result);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                let g = self.fit_run.take().unwrap_or_default();
                self.fit_rx = None;
                self.deliver(g, Err("the iPhone fit stopped unexpectedly".into()));
            }
        }
    }

    fn deliver(&mut self, g: u64, result: Result<PhoneOutcome, String>) {
        lock(&self.outbox).result = Some((g, result));
        self.waker.wake();
    }

    fn commit(&mut self, g: u64, webcam_run: Option<u64>) {
        match self.unconfirmed.take() {
            Some(Unconfirmed::Calibration(r, cal, mut runs)) if r == g => {
                if let Some(new) = runs.last_mut() {
                    new.webcam_run = webcam_run;
                }
                if let Err(e) = self.env.files.save_calibration(&cal, &runs) {
                    tracing::warn!("cannot save the iPhone calibration to {}: {e}", self.env.files.calibration().display());
                } else {
                    tracing::info!("iPhone calibration saved to {}", self.env.files.calibration().display());
                }
                self.calibration = Some(*cal);
                self.runs = runs;
                self.filter.reset();
                self.state.calibration_error = None;
                self.tilted_since = None;
                self.moved_armed = true;
            }
            Some(Unconfirmed::Offset(r, offset)) if r == g => {
                if let Some(cal) = &mut self.calibration {
                    cal.offset = offset;
                    if let Err(e) = self.env.files.save_calibration(cal, &self.runs) {
                        tracing::warn!("cannot save the iPhone calibration to {}: {e}", self.env.files.calibration().display());
                    }
                    self.filter.reset();
                }
            }
            other => self.unconfirmed = other,
        }
    }

    /// The tilt check and the published state.
    fn publish(&mut self) {
        let now = self.clock.now();
        self.state.enabled = self.settings.enabled;
        self.state.paired = self.receiver.is_paired();
        self.state.calibration = self.calibration.as_ref().map(CalibrationFacts::of);
        self.state.dropped = self.receiver.drops().total();
        self.state.tilt = match (self.calibration.as_ref().and_then(|c| c.gravity), self.gravity, self.state.streaming(now)) {
            (Some(a), Some(b), true) => Some(tilt_degrees(a, b)),
            _ => None,
        };
        let mut moved = None;
        match self.state.tilt {
            Some(d) if d > MOVED_DEGREES => {
                let since = *self.tilted_since.get_or_insert(now);
                if self.moved_armed && now - since >= MOVED_SECONDS && self.run.is_none() {
                    self.moved_armed = false;
                    tracing::warn!("the iPhone is tilted {d:.1} degrees from where it was calibrated");
                    moved = Some(d);
                }
            }
            Some(d) => {
                self.tilted_since = None;
                if d < REARM_DEGREES {
                    self.moved_armed = true;
                }
            }
            None => self.tilted_since = None,
        }
        let mut o = lock(&self.outbox);
        let changed = o.state != self.state || moved.is_some();
        if changed {
            o.state = self.state.clone();
            if moved.is_some() {
                o.moved = moved;
            }
        }
        drop(o);
        if changed {
            self.waker.wake();
        }
    }

    fn log_drops(&mut self) {
        let total = self.receiver.drops().total();
        if total > self.logged_drops && self.last_drop_log.elapsed() >= DROP_LOG_INTERVAL {
            let kinds: Vec<String> = self.receiver.drops().nonzero().iter().map(|(l, n)| format!("{l} {n}")).collect();
            tracing::info!("iPhone input: {} datagrams dropped so far ({})", total, kinds.join(", "));
            self.logged_drops = total;
            self.last_drop_log = Instant::now();
        }
    }

    // ---- raw recording ----

    fn start_raw(&mut self, g: u64, touch_up: bool) {
        let Some(root) = &self.env.raw_dir else { return };
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let dir = root.join(format!("gaze-phone-{}", crate::recorder::utc_stamp(unix)));
        let opened = std::fs::create_dir_all(&dir).and_then(|()| std::fs::File::create(dir.join("phone.csv")));
        match opened {
            Ok(f) => {
                let mut file = std::io::BufWriter::new(f);
                let header = format!(
                    "# gaze-overlay {} iPhone recording, {} {g}\n# t: capture time on the app clock (s); arrival: arrival time (s); vectors in the phone's camera space\nkind,t,arrival,time_source,counter,tracked,eye_x,eye_y,eye_z,look_x,look_y,look_z,head_x,head_y,head_z,fwd_x,fwd_y,fwd_z,{},blink,gravity_x,gravity_y,gravity_z,event\n",
                    env!("CARGO_PKG_VERSION"),
                    if touch_up { "quick re-centre" } else { "calibration run" },
                    super::features::EYE_SHAPES.join(",")
                );
                let ok = file.write_all(header.as_bytes()).is_ok();
                tracing::info!("iPhone raw recording: {}", dir.display());
                self.raw = ok.then_some(RawCsv { file, written: header.len() as u64, full: false });
            }
            Err(e) => tracing::warn!("cannot start the iPhone raw recording in {}: {e}", dir.display()),
        }
    }

    fn raw_line(&mut self, line: &str) {
        let Some(r) = &mut self.raw else { return };
        if r.full {
            return;
        }
        if r.written + line.len() as u64 > RAW_MAX_BYTES {
            r.full = true;
            let _ = r.file.write_all(b"# size limit reached; recording stopped\n");
            return;
        }
        if r.file.write_all(line.as_bytes()).is_err() {
            r.full = true;
        }
        r.written += line.len() as u64;
    }

    fn raw_event(&mut self, t: f64, what: &str) {
        if self.raw.is_some() {
            let blanks = ",".repeat(26);
            self.raw_line(&format!("event,{t:.6},,,,{blanks},{what}\n"));
        }
    }

    fn raw_frame(&mut self, f: &FrameEvent, arrival: f64, s: Option<&PhoneSample>) {
        if self.raw.is_none() {
            return;
        }
        let t = ns_to_seconds(f.capture_pc_ns);
        let source = match f.time {
            TimeSource::Corrected => "corrected",
            TimeSource::Estimated => "estimated",
            TimeSource::Arrival => "arrival",
        };
        let mut line = format!("frame,{t:.6},{arrival:.6},{source},{},{}", f.counter, u8::from(f.frame.state.face_tracked));
        match s {
            Some(s) => {
                for v in s.eye_dir.iter().chain(&s.look_dir).chain(&s.head_pos).chain(&s.head_fwd).chain(&s.eye_shapes).chain(std::iter::once(&s.blink)) {
                    line.push_str(&format!(",{v:.6}"));
                }
            }
            None => line.push_str(&",".repeat(21)),
        }
        match f.frame.gravity {
            Some(g) => line.push_str(&format!(",{:.5},{:.5},{:.5}", g[0], g[1], g[2])),
            None => line.push_str(",,,"),
        }
        line.push_str(",\n");
        self.raw_line(&line);
    }

    fn stop_raw(&mut self, why: &str) {
        if self.raw.is_some() {
            self.raw_line(&format!("# {why}\n"));
        }
        if let Some(mut r) = self.raw.take() {
            let _ = r.file.flush();
        }
    }
}

impl Unconfirmed {
    fn run(&self) -> u64 {
        match self {
            Self::Calibration(g, ..) | Self::Offset(g, _) => *g,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaze_phone::keys::{PAIRING_KEY_LEN, PairingKey};

    fn wait(p: &PhoneInput, what: &str, done: impl Fn(&PhoneState) -> bool) -> PhoneState {
        let start = Instant::now();
        loop {
            let s = p.state();
            if done(&s) {
                return s;
            }
            assert!(start.elapsed() < Duration::from_secs(10), "timed out waiting for {what}: {s:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The socket is open only while the input is on, paired and needed; raw recording writes
    /// `phone.csv` only when raw recording is on.
    #[test]
    fn socket_only_when_needed_and_raw_only_when_on() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-phone-worker-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let files = PhoneFiles { dir: dir.join("data") };
        let env = PhoneEnvironment { files: files.clone(), bind: IpAddr::V4(Ipv4Addr::LOCALHOST), raw_dir: Some(dir.join("raw")), fit: FitConfig::default() };
        let settings = PhoneSettings { enabled: true, port: 0, source: GazeSource::Webcam, smoothing: 0.5, covariance_scale: 1.0 };
        let mut p = PhoneInput::start(env, settings.clone(), UiWaker::noop(), ShellClock::new());
        p.set_active(true);
        // Not paired: nothing to listen for.
        wait(&p, "state", |s| s.enabled && !s.paired);
        std::thread::sleep(Duration::from_millis(60));
        assert!(p.state().listening.is_none());
        files.save_key(&PairingKey::from_bytes([3u8; PAIRING_KEY_LEN])).unwrap();
        p.pairing_changed();
        wait(&p, "listening", |s| s.paired && s.listening.is_some());
        // Nothing needs it.
        p.set_active(false);
        wait(&p, "closed", |s| s.listening.is_none());
        // The settings tab is open.
        p.set_wanted(true);
        wait(&p, "open for the settings tab", |s| s.listening.is_some());
        p.set_wanted(false);
        wait(&p, "closed again", |s| s.listening.is_none());
        // A calibration run needs it, and records raw.
        p.begin(1);
        p.begin_target(1, [0.25, 0.75]);
        p.end_target(1);
        wait(&p, "open for the run", |s| s.listening.is_some());
        p.cancel(1);
        wait(&p, "closed after the run", |s| s.listening.is_none());
        // Turned off: closed even when needed.
        p.set_active(true);
        wait(&p, "open", |s| s.listening.is_some());
        p.set_settings(PhoneSettings { enabled: false, ..settings });
        wait(&p, "off", |s| !s.enabled && s.listening.is_none());
        p.shutdown();
        let runs: Vec<_> = std::fs::read_dir(dir.join("raw")).unwrap().flatten().collect();
        assert_eq!(runs.len(), 1);
        assert!(runs[0].file_name().to_string_lossy().starts_with("gaze-phone-"));
        let csv = std::fs::read_to_string(runs[0].path().join("phone.csv")).unwrap();
        assert!(csv.contains("kind,t,arrival") && csv.contains("target_begin 0.2500 0.7500") && csv.contains("# cancelled"), "{csv}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_raw_recording_unless_it_is_on() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-phone-noraw-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let env = PhoneEnvironment { files: PhoneFiles { dir: dir.join("data") }, bind: IpAddr::V4(Ipv4Addr::LOCALHOST), raw_dir: None, fit: FitConfig::default() };
        let settings = PhoneSettings { enabled: true, port: 0, source: GazeSource::Webcam, smoothing: 0.5, covariance_scale: 1.0 };
        let mut p = PhoneInput::start(env, settings, UiWaker::noop(), ShellClock::new());
        p.begin(1);
        p.begin_target(1, [0.5, 0.5]);
        p.end_target(1);
        p.cancel(1);
        p.shutdown();
        assert!(!dir.exists(), "nothing may be written");
    }
}
