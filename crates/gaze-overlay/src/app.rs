//! The application: owns the windows, renderer, backend, tray and hotkeys, and runs the
//! message/render loop on the UI thread.
//!
//! # Loop
//!
//! ```text
//! loop {
//!     pump Win32 messages  -> queued WinEvents (hotkeys, tray, display changes, close)
//!     handle events
//!     acknowledge waker; backend.poll() -> estimates become pending splats, status, preview
//!     advance calibration (time-based) -> backend calls
//!     if there is something to show: render (≤ max_fps), show the overlay after the first
//!         content frame; else present one transparent frame and hide (hide_when_idle)
//!     sleep in MsgWaitForMultipleObjectsEx until a message/wake or the next deadline
//!         (next frame while animating; INFINITE when idle)
//! }
//! ```
//!
//! Focus: the overlay is never activated (styles + SW_SHOWNOACTIVATE + SWP_NOACTIVATE); the
//! only `SetForegroundWindow` is on the hidden control window right before the tray menu, as
//! Win32 requires, after the user clicked the tray (so the game already lost focus).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use gaze_types::GazeEstimate;

use crate::backend::{BackendStatus, BackendUpdate, GazeBackend, PreviewMarker, UiWaker};
use crate::calibration::{CalibrationAction, CalibrationFlow, CalibrationTimings, Phase, calibration_targets};
use crate::config::{Config, LoadedConfig};
use crate::gpu::renderer::{FrameStatus, GpuError, GpuOptions, Renderer};
use crate::gpu::scene::{CompositeSettings, FrameInput, HeatInput};
use crate::heatmap::{DensityBound, SampleClock, SplatParams, SplatSettings, decay_factor, splat_from_estimate};
use crate::hotkey::Hotkey;
use crate::platform::hotkeys::{HotkeyRegistry, ids};
use crate::platform::monitor::{self, MonitorInfo};
use crate::platform::timer::{self, WaitTimer};
use crate::platform::tray::{MenuCommand, MenuState, TrayIcon};
use crate::platform::window::{self, OwnedWindow, WinEvent};
use crate::platform::{console, shell};
use crate::ui::{self, BannerKind, Banners, PreviewUi, UiState};

/// How long the gaze ring stays after the last estimate.
pub const RING_TIMEOUT: f64 = 0.5;
/// Interval between topmost re-assertions while visible.
pub const TOPMOST_INTERVAL: f64 = 1.0;
/// Banner lifetimes.
pub const BANNER_INFO: f64 = 4.0;
/// Banner lifetime for warnings.
pub const BANNER_WARN: f64 = 7.0;
/// Banner lifetime for errors.
pub const BANNER_ERROR: f64 = 9.0;
/// Most splats kept between frames.
pub const MAX_PENDING_SPLATS: usize = 128;

/// Time until the earliest of `next_frame` and `deadlines`, or `None` (wait for messages
/// only). Never negative.
pub fn compute_timeout(now: f64, next_frame: Option<f64>, deadlines: &[Option<f64>]) -> Option<Duration> {
    let earliest = next_frame.into_iter().chain(deadlines.iter().flatten().copied()).filter(|t| t.is_finite()).fold(None, |acc: Option<f64>, t| {
        Some(acc.map_or(t, |a| a.min(t)))
    })?;
    Some(Duration::from_secs_f64((earliest - now).clamp(0.0, 3600.0)))
}

/// Retry delay after the `n`-th consecutive GPU failure (0-based).
pub fn gpu_backoff(n: u32) -> f64 {
    (0.5 * f64::from(2u32.saturating_pow(n.min(6)))).min(30.0)
}

/// Startup inputs gathered by [`crate::run`].
pub struct StartupInfo {
    /// Loaded configuration (with warnings/errors to surface).
    pub loaded: LoadedConfig,
    /// `--simulate`.
    pub simulate: bool,
    /// A console is attached.
    pub console: bool,
    /// Log file path, if logging to a file.
    pub log_path: Option<PathBuf>,
}

struct Gpu {
    // Drop order: renderer (surface) before the window it presents to.
    renderer: Renderer,
    window: OwnedWindow,
}

/// The running application.
pub struct App {
    cfg: Config,
    config_path: PathBuf,
    simulate: bool,
    clock: Instant,

    backend: Box<dyn GazeBackend>,
    waker: UiWaker,

    gpu: Option<Gpu>,
    gpu_failures: u32,
    gpu_retry_at: Option<f64>,
    monitor: MonitorInfo,

    tray: Option<TrayIcon>,
    hotkeys: HotkeyRegistry,
    timer: Option<WaitTimer>,
    control: OwnedWindow,

    heat_enabled: bool,
    preview_enabled: bool,
    status: BackendStatus,
    banners: Banners,
    calibration: Option<CalibrationFlow>,
    calibration_runs: u64,
    awaiting_result: bool,

    pending: Vec<SplatParams>,
    sample_clock: SampleClock,
    bound: DensityBound,
    last_heat_update: Option<f64>,
    last_gaze: Option<(GazeEstimate, f64)>,
    preview_markers: Vec<PreviewMarker>,

    visible: bool,
    /// The last presented frame had content (so an idle transition must present a clear one).
    content_shown: bool,
    dirty: bool,
    next_frame: f64,
    last_topmost: f64,
    failed_frames: u32,
    quit: bool,
}

impl App {
    /// Creates windows, renderer, tray and hotkeys and starts the backend. On error returns a
    /// message for the user (the caller shows it).
    pub fn new(info: StartupInfo, backend: Box<dyn GazeBackend>) -> Result<Self, String> {
        let StartupInfo { loaded, simulate, console: has_console, log_path } = info;
        let cfg = loaded.config.clone();
        let clock = Instant::now();

        let monitors = monitor::enumerate_monitors();
        let (idx, mon_warning) = monitor::select_monitor(&monitors, cfg.overlay.monitor).ok_or("no monitors found")?;
        let monitor = monitors[idx].clone();
        tracing::info!(
            "overlay monitor {idx}: {}x{} at ({}, {}), dpi {}, {}",
            monitor.rect.width(),
            monitor.rect.height(),
            monitor.rect.left,
            monitor.rect.top,
            monitor.dpi,
            monitor.device
        );

        let control = window::create_control_window().map_err(|e| format!("could not create the control window: {e}"))?;
        if has_console {
            console::install_ctrl_handler(control.hwnd());
        }
        let waker = window::make_waker(&control);
        let timer = match WaitTimer::new() {
            Ok(t) => Some(t),
            Err(e) => {
                tracing::warn!("no waitable timer ({e}); frame pacing falls back to message timeouts");
                None
            }
        };

        let mut app = Self {
            config_path: loaded.path.clone(),
            simulate,
            clock,
            backend,
            waker,
            gpu: None,
            gpu_failures: 0,
            gpu_retry_at: None,
            monitor,
            tray: None,
            hotkeys: HotkeyRegistry::new(control.hwnd()),
            timer,
            control,
            heat_enabled: true,
            preview_enabled: false,
            status: BackendStatus::Starting,
            banners: Banners::default(),
            calibration: None,
            calibration_runs: 0,
            awaiting_result: false,
            pending: Vec::new(),
            sample_clock: SampleClock::default(),
            bound: DensityBound::default(),
            last_heat_update: None,
            last_gaze: None,
            preview_markers: Vec::new(),
            visible: false,
            content_shown: false,
            dirty: true,
            next_frame: 0.0,
            last_topmost: f64::NEG_INFINITY,
            failed_frames: 0,
            quit: false,
            cfg,
        };

        // GPU first: if transparency is impossible, fail before touching tray/hotkeys.
        app.create_gpu().map_err(|e| e.to_string())?;

        match TrayIcon::new(app.control.hwnd(), &app.tooltip()) {
            Ok(t) => app.tray = Some(t),
            Err(e) => tracing::warn!("tray icon unavailable: {e}"),
        }
        app.register_hotkeys();

        // Surface config problems.
        let now = app.now();
        if let Some(e) = &loaded.error {
            tracing::error!("config: {e}");
            app.banners.push(format!("config.toml ignored ({e}); using defaults"), BannerKind::Error, now, BANNER_ERROR, Some("config"));
        } else if !loaded.warnings.is_empty() {
            for w in &loaded.warnings {
                tracing::warn!("config: {w}");
            }
            let first = &loaded.warnings[0];
            let more = if loaded.warnings.len() > 1 { format!(" (+{} more, see log)", loaded.warnings.len() - 1) } else { String::new() };
            app.banners.push(format!("Config: {first}{more}"), BannerKind::Warning, now, BANNER_WARN, Some("config"));
        }
        if loaded.created {
            tracing::info!("created default config at {}", loaded.path.display());
        }
        if let Some(w) = mon_warning {
            tracing::warn!("{w}");
            app.banners.push(w, BannerKind::Warning, now, BANNER_WARN, Some("monitor"));
        }
        if let Some(p) = &log_path {
            tracing::info!("logging to {}", p.display());
        }
        if simulate {
            app.banners.push("Simulation: gaze follows the mouse", BannerKind::Info, now, BANNER_INFO, Some("mode"));
        }

        let target = app.monitor.target();
        let waker = app.waker.clone();
        tracing::info!("starting gaze backend: {}", app.backend.name());
        app.backend.start(waker, target);
        Ok(app)
    }

    fn now(&self) -> f64 {
        self.clock.elapsed().as_secs_f64()
    }

    fn gpu_options(&self) -> GpuOptions {
        GpuOptions {
            power_preference: self.cfg.overlay.power_preference,
            monitor: self.monitor.handle,
            debug: std::env::var_os("GAZE_GPU_DEBUG").is_some_and(|v| v != "0"),
            divisor: self.cfg.heatmap.resolution_divisor,
            colormap: self.cfg.overlay.colormap,
        }
    }

    /// Creates the overlay window (hidden) and its renderer, presenting one transparent frame
    /// before the window can ever be shown.
    fn create_gpu(&mut self) -> Result<(), GpuError> {
        let rect = self.monitor.rect;
        let window = window::create_overlay_window(rect).map_err(|e| GpuError::Surface(format!("overlay window: {e}")))?;
        let mut renderer = Renderer::new(window.raw(), rect.width(), rect.height(), self.gpu_options())?;
        let presented = match renderer.present_clear() {
            FrameStatus::Presented => true,
            FrameStatus::Reconfigured | FrameStatus::Skipped => false,
            FrameStatus::Lost => return Err(GpuError::Device("device lost during startup".into())),
        };
        tracing::info!("renderer ready on {}", renderer.summary());
        self.gpu = Some(Gpu { renderer, window });
        self.visible = false;
        self.bound.clear();
        self.last_heat_update = None;
        self.dirty = true;
        self.content_shown = false;
        // Only ever shown after a transparent (or content) frame was actually presented.
        if !self.cfg.overlay.hide_when_idle && presented {
            self.show_overlay();
        }
        Ok(())
    }

    fn drop_gpu(&mut self) {
        if let Some(g) = self.gpu.take() {
            window::hide(&g.window);
            drop(g);
        }
        self.visible = false;
    }

    fn on_gpu_failure(&mut self, why: &str) {
        let now = self.now();
        tracing::error!("GPU failure: {why}; recreating the renderer");
        self.drop_gpu();
        self.gpu_retry_at = Some(now + gpu_backoff(self.gpu_failures));
        self.gpu_failures = self.gpu_failures.saturating_add(1);
        self.update_tooltip();
    }

    fn try_recover_gpu(&mut self, now: f64) {
        let Some(at) = self.gpu_retry_at else { return };
        if now < at {
            return;
        }
        self.gpu_retry_at = None;
        match self.create_gpu() {
            Ok(()) => {
                tracing::info!("renderer recovered");
                self.gpu_failures = 0;
                self.banners.push("Graphics reset - overlay restored", BannerKind::Info, now, BANNER_INFO, Some("gpu"));
            }
            Err(e) => {
                tracing::error!("renderer recreation failed: {e}");
                self.gpu_retry_at = Some(now + gpu_backoff(self.gpu_failures));
                self.gpu_failures = self.gpu_failures.saturating_add(1);
            }
        }
        self.update_tooltip();
    }

    fn show_overlay(&mut self) {
        if let Some(g) = &self.gpu {
            window::show_no_activate(&g.window);
            self.visible = true;
            self.last_topmost = self.now();
        }
    }

    fn hide_overlay(&mut self) {
        if let Some(g) = &self.gpu {
            window::hide(&g.window);
        }
        self.visible = false;
    }

    fn register_hotkeys(&mut self) {
        let now = self.now();
        let keys: [(i32, Hotkey, &str); 4] = [
            (ids::CALIBRATE, self.cfg.hotkeys.calibrate, "calibrate"),
            (ids::TOGGLE_HEATMAP, self.cfg.hotkeys.toggle_heatmap, "toggle_heatmap"),
            (ids::TOGGLE_PREVIEW, self.cfg.hotkeys.toggle_preview, "toggle_preview"),
            (ids::QUIT, self.cfg.hotkeys.quit, "quit"),
        ];
        let mut failed = Vec::new();
        for (id, key, name) in keys {
            if let Err(e) = self.hotkeys.register(id, key) {
                tracing::warn!("hotkey {name} = {key} is unavailable ({e}); use the tray menu or change [hotkeys] {name}");
                failed.push(format!("{key}"));
            }
        }
        if !failed.is_empty() {
            self.banners.push(
                format!("Hotkey {} is taken by another app - use the tray menu or edit config.toml", failed.join(", ")),
                BannerKind::Warning,
                now,
                BANNER_WARN,
                Some("hotkeys"),
            );
        }
    }

    fn tooltip(&self) -> String {
        let state = if self.gpu.is_none() && self.gpu_retry_at.is_some() {
            "graphics recovering".to_string()
        } else {
            self.status.describe()
        };
        let heat = if self.heat_enabled { "heatmap on" } else { "heatmap off" };
        let mode = if self.simulate { " [simulated]" } else { "" };
        format!("gaze-overlay{mode} - {state}, {heat}")
    }

    fn update_tooltip(&mut self) {
        let t = self.tooltip();
        if let Some(tray) = &mut self.tray {
            tray.set_tooltip(&t);
        }
    }

    /// Runs until quit. Returns the process exit code.
    pub fn run(mut self) -> ExitCode {
        loop {
            if !window::pump_messages() {
                self.quit = true;
            }
            for ev in window::take_events() {
                self.handle_event(ev);
            }
            if self.quit {
                break;
            }
            self.waker.acknowledge();
            let update = self.backend.poll();
            let now = self.now();
            self.handle_update(update, now);
            self.advance_calibration(now);
            self.banners.prune(now);
            self.try_recover_gpu(now);

            let timeout = self.frame(now);
            timer::wait(self.timer.as_ref(), timeout);
        }
        self.shutdown();
        ExitCode::SUCCESS
    }

    fn handle_event(&mut self, ev: WinEvent) {
        match ev {
            WinEvent::Hotkey(id) => match id {
                ids::CALIBRATE => self.toggle_calibration(),
                ids::TOGGLE_HEATMAP => self.toggle_heatmap(),
                ids::TOGGLE_PREVIEW => self.toggle_preview(),
                ids::QUIT => self.quit = true,
                ids::CANCEL => self.cancel_calibration(),
                _ => {}
            },
            WinEvent::TrayActivate => self.show_tray_menu(),
            WinEvent::DisplayChanged | WinEvent::DpiChanged => self.refit(),
            WinEvent::CloseRequested | WinEvent::EndSession => self.quit = true,
            WinEvent::TaskbarCreated => {
                if let Some(t) = &mut self.tray {
                    t.readd();
                }
            }
        }
    }

    fn show_tray_menu(&mut self) {
        let s = MenuState {
            calibrating: self.calibration.is_some(),
            heatmap: self.heat_enabled,
            preview: self.preview_enabled,
            calibrate_key: self.cfg.hotkeys.calibrate.to_string(),
            heatmap_key: self.cfg.hotkeys.toggle_heatmap.to_string(),
            preview_key: self.cfg.hotkeys.toggle_preview.to_string(),
            quit_key: self.cfg.hotkeys.quit.to_string(),
        };
        match crate::platform::tray::show_menu(self.control.hwnd(), &s) {
            Some(MenuCommand::Calibrate) => self.toggle_calibration(),
            Some(MenuCommand::ToggleHeatmap) => self.toggle_heatmap(),
            Some(MenuCommand::TogglePreview) => self.toggle_preview(),
            Some(MenuCommand::OpenConfigFolder) => {
                if let Some(dir) = self.config_path.parent() {
                    shell::open_folder(dir);
                }
            }
            Some(MenuCommand::Quit) => self.quit = true,
            None => {}
        }
    }

    fn refit(&mut self) {
        let monitors = monitor::enumerate_monitors();
        let Some((idx, warning)) = monitor::select_monitor(&monitors, self.cfg.overlay.monitor) else {
            tracing::warn!("display change: no monitors");
            return;
        };
        let m = monitors[idx].clone();
        if m.rect == self.monitor.rect && m.dpi == self.monitor.dpi && m.handle == self.monitor.handle {
            if let Some(g) = &self.gpu {
                window::reassert_topmost(&g.window);
            }
            return;
        }
        tracing::info!("display change: overlay now {}x{} at ({}, {}), dpi {}", m.rect.width(), m.rect.height(), m.rect.left, m.rect.top, m.dpi);
        if let Some(w) = warning {
            let now = self.now();
            self.banners.push(w, BannerKind::Warning, now, BANNER_WARN, Some("monitor"));
        }
        self.monitor = m;
        let divisor = self.cfg.heatmap.resolution_divisor;
        if let Some(g) = &mut self.gpu {
            window::fit_to_rect(&g.window, self.monitor.rect);
            g.renderer.resize(self.monitor.rect.width(), self.monitor.rect.height(), divisor);
        }
        self.bound.clear();
        self.pending.clear();
        self.last_heat_update = None;
        self.backend.set_target_monitor(self.monitor.target());
        self.dirty = true;
    }

    fn toggle_heatmap(&mut self) {
        self.heat_enabled = !self.heat_enabled;
        self.pending.clear();
        self.bound.clear();
        self.last_heat_update = None;
        if let Some(g) = &mut self.gpu {
            g.renderer.clear_heat();
        }
        let now = self.now();
        let text = if self.heat_enabled { "Heatmap on" } else { "Heatmap off" };
        self.banners.push(text, BannerKind::Info, now, 1.5, Some("toggle"));
        self.update_tooltip();
        self.dirty = true;
    }

    fn toggle_preview(&mut self) {
        self.preview_enabled = !self.preview_enabled;
        self.backend.set_preview_enabled(self.preview_enabled);
        if !self.preview_enabled {
            self.preview_markers.clear();
            if let Some(g) = &mut self.gpu {
                g.renderer.clear_preview();
            }
        }
        self.dirty = true;
    }

    fn toggle_calibration(&mut self) {
        if self.calibration.is_some() {
            self.cancel_calibration();
        } else {
            self.start_calibration();
        }
    }

    fn start_calibration(&mut self) {
        let now = self.now();
        if !self.status.can_calibrate() {
            self.banners.push(format!("Can't calibrate now: {}", self.status.describe()), BannerKind::Warning, now, BANNER_WARN, Some("calibration"));
            self.dirty = true;
            return;
        }
        self.calibration_runs += 1;
        let c = &self.cfg.calibration;
        let targets = calibration_targets(c.points, c.margin, self.calibration_runs);
        self.backend.begin_calibration();
        self.calibration = Some(CalibrationFlow::new(targets, CalibrationTimings::from_config(c), now));
        self.awaiting_result = false;
        if let Err(e) = self.hotkeys.register(ids::CANCEL, Hotkey::ESCAPE) {
            tracing::warn!("Esc hotkey unavailable during calibration ({e}); use {} to cancel", self.cfg.hotkeys.calibrate);
        }
        self.banners.remove_key("calibration");
        // Gaze during calibration is not "real" viewing; start the heatmap fresh afterwards.
        self.pending.clear();
        self.bound.clear();
        if let Some(g) = &mut self.gpu {
            g.renderer.clear_heat();
        }
        self.dirty = true;
        tracing::info!("calibration started ({} points)", self.calibration.as_ref().map_or(0, |f| f.targets().len()));
    }

    fn cancel_calibration(&mut self) {
        let now = self.now();
        let Some(flow) = &mut self.calibration else { return };
        // Once the result is in, "cancel" just dismisses the card: the new calibration stays.
        let in_progress = !matches!(flow.phase(), Phase::Result | Phase::Done);
        let actions = flow.cancel(now);
        self.apply_calibration_actions(actions);
        if in_progress {
            self.backend.cancel_calibration();
            self.banners.push("Calibration cancelled", BannerKind::Info, now, 2.0, Some("calibration"));
            tracing::info!("calibration cancelled");
        }
        self.awaiting_result = false;
        self.calibration = None;
        self.dirty = true;
    }

    fn apply_calibration_actions(&mut self, actions: Vec<CalibrationAction>) {
        for a in actions {
            match a {
                CalibrationAction::BeginTarget { index, pos } => self.backend.begin_target(index, pos),
                CalibrationAction::EndTarget { index } => self.backend.end_target(index),
                CalibrationAction::Finish => {
                    self.awaiting_result = true;
                    self.backend.finish_calibration();
                }
                CalibrationAction::Closed => self.hotkeys.unregister(ids::CANCEL),
            }
        }
    }

    fn advance_calibration(&mut self, now: f64) {
        let Some(flow) = &mut self.calibration else { return };
        // Several transitions can be due after a stall (e.g. the tray menu); `update` performs
        // one per call, bounded here.
        let mut actions = Vec::new();
        for _ in 0..8 {
            let a = flow.update(now);
            if a.is_empty() {
                break;
            }
            actions.extend(a);
        }
        let timed_out = self.awaiting_result && flow.phase() != Phase::Computing;
        let finished = flow.is_finished();
        if let Some(Err(e)) = flow.result()
            && timed_out
        {
            tracing::warn!("calibration: {e}");
        }
        self.apply_calibration_actions(actions);
        if timed_out {
            // The flow gave up waiting: tell the backend to discard the computation.
            self.awaiting_result = false;
            self.backend.cancel_calibration();
        }
        if finished {
            self.calibration = None;
            self.dirty = true;
        }
    }

    fn handle_update(&mut self, u: BackendUpdate, now: f64) {
        if u.status != self.status {
            self.on_status_change(&u.status, now);
            self.status = u.status;
            self.update_tooltip();
            self.dirty = true;
        }
        if let Some(r) = u.calibration_result {
            let delivered = match &mut self.calibration {
                Some(flow) if self.awaiting_result => flow.deliver_result(r.clone(), now),
                _ => false,
            };
            match (&r, delivered) {
                (Ok(s), true) => tracing::info!("calibration result: mean error {:.4} ({}), {}/{} points", s.mean_error, s.grade.label(), s.points_used, s.points_total),
                (Err(e), true) => tracing::warn!("calibration failed: {e}"),
                (_, false) => tracing::debug!("ignoring calibration result outside the computing phase"),
            }
            if delivered {
                self.awaiting_result = false;
                self.dirty = true;
            }
        }
        if let Some(p) = u.preview
            && self.preview_enabled
        {
            if let Some(g) = &mut self.gpu {
                g.renderer.set_preview(&p.image);
            }
            self.preview_markers = p.markers;
            self.dirty = true;
        }
        let collecting_heat = self.heat_enabled && self.calibration.is_none();
        let aspect = self.monitor.rect.width().max(1) as f32 / self.monitor.rect.height().max(1) as f32;
        let h = &self.cfg.heatmap;
        let settings = SplatSettings { decay_seconds: h.decay_seconds, min_sigma: h.min_sigma, max_sigma: h.max_sigma, intensity: h.intensity };
        for est in u.estimates {
            let dt = self.sample_clock.sample_dt(est.timestamp);
            if collecting_heat && let Some(s) = splat_from_estimate(&est, aspect, &settings, dt) {
                self.pending.push(s);
            }
            if est.pos[0].is_finite() && est.pos[1].is_finite() {
                self.last_gaze = Some((est, now));
            }
        }
        if self.pending.len() > MAX_PENDING_SPLATS {
            let n = self.pending.len() - MAX_PENDING_SPLATS;
            self.pending.drain(..n);
        }
    }

    fn on_status_change(&mut self, s: &BackendStatus, now: f64) {
        tracing::info!("tracking status: {}", s.describe());
        match s {
            BackendStatus::NoCamera(_) => self.banners.push(s.describe(), BannerKind::Warning, now, BANNER_WARN, Some("status")),
            BackendStatus::Error(_) => self.banners.push(s.describe(), BannerKind::Error, now, BANNER_ERROR, Some("status")),
            BackendStatus::NeedsCalibration => self.banners.push(
                format!("Not calibrated - press {} to calibrate", self.cfg.hotkeys.calibrate),
                BannerKind::Info,
                now,
                BANNER_INFO,
                Some("status"),
            ),
            BackendStatus::Tracking => self.banners.remove_key("status"),
            BackendStatus::Starting | BackendStatus::NoFace => {}
        }
        if matches!(s, BackendStatus::NoFace | BackendStatus::NoCamera(_) | BackendStatus::Error(_)) {
            self.sample_clock.reset();
        }
    }

    /// Renders if needed and returns how long to sleep.
    fn frame(&mut self, now: f64) -> Option<Duration> {
        let interval = 1.0 / f64::from(self.cfg.overlay.max_fps.max(1));
        let calibrating = self.calibration.is_some();
        let threshold = self.cfg.heatmap.threshold;
        let heat_live = self.heat_enabled && !calibrating && (!self.pending.is_empty() || self.bound.may_exceed(threshold));
        let ring = self.cfg.overlay.show_gaze_ring
            && self.heat_enabled
            && !calibrating
            && self.last_gaze.as_ref().is_some_and(|(_, t)| now - t < RING_TIMEOUT);
        let animating = heat_live || ring || calibrating || !self.banners.is_empty();
        let has_content = animating || self.preview_enabled;

        if self.gpu.is_none() {
            // Recovering: wake for the retry (and keep draining backend wakes).
            self.pending.clear();
            return compute_timeout(now, None, &[self.gpu_retry_at]);
        }

        let due = now >= self.next_frame;
        if has_content && (self.dirty || (animating && due)) {
            if !due {
                // Dirty but the frame budget is spent: render at the next slot.
                return compute_timeout(now, Some(self.next_frame), &[]);
            }
            self.render(now, heat_live, ring);
            self.next_frame = now + interval;
        } else if !has_content && (self.content_shown || self.dirty) {
            // Nothing to show: one transparent frame, then hide.
            if let Some(g) = &mut self.gpu {
                match g.renderer.present_clear() {
                    FrameStatus::Lost => {
                        self.on_gpu_failure("surface lost");
                        return compute_timeout(now, None, &[self.gpu_retry_at]);
                    }
                    FrameStatus::Presented if !self.cfg.overlay.hide_when_idle && !self.visible => self.show_overlay(),
                    _ => {}
                }
            }
            self.dirty = false;
            self.content_shown = false;
            if self.cfg.overlay.hide_when_idle && self.visible {
                self.hide_overlay();
            }
        }

        if self.visible && now - self.last_topmost >= TOPMOST_INTERVAL {
            if let Some(g) = &self.gpu {
                window::reassert_topmost(&g.window);
            }
            self.last_topmost = now;
        }

        let next_topmost = self.visible.then_some(self.last_topmost + TOPMOST_INTERVAL);
        if animating {
            compute_timeout(now, Some(self.next_frame), &[next_topmost])
        } else {
            let cal_deadline = self.calibration.as_ref().and_then(|f| f.next_deadline());
            compute_timeout(now, None, &[next_topmost, cal_deadline, self.gpu_retry_at])
        }
    }

    fn render(&mut self, now: f64, heat_live: bool, ring: bool) {
        let Some(g) = &mut self.gpu else { return };
        self.dirty = false;

        let heat_update = if heat_live {
            let dt = self.last_heat_update.map_or(0.0, |t| now - t);
            let decay = decay_factor(dt, self.cfg.heatmap.decay_seconds);
            let added: f32 = self.pending.iter().map(|s| s.weight).sum();
            self.bound.step(decay, added);
            self.last_heat_update = Some(now);
            Some(decay)
        } else {
            None
        };

        let status_text = self.status.describe();
        let cancel_hint = if self.hotkeys.is_registered(ids::CANCEL) { "Esc".to_string() } else { self.cfg.hotkeys.calibrate.to_string() };
        let preview_size = g.renderer.preview_size();
        let state = UiState {
            screen: [self.monitor.rect.width() as f32, self.monitor.rect.height() as f32],
            scale: self.monitor.scale(),
            now,
            banners: self.banners.list(),
            calibration: self.calibration.as_ref().map(|f| f.view(now)),
            backdrop_alpha: self.cfg.calibration.backdrop_alpha,
            cancel_hint: &cancel_hint,
            gaze_ring: if ring { self.last_gaze.as_ref().map(|(e, _)| e.pos) } else { None },
            preview: self.preview_enabled.then_some(PreviewUi { image_size: preview_size, markers: &self.preview_markers, status: &status_text }),
        };
        let items = {
            let mut m = g.renderer.text_measurer();
            ui::build(&state, &mut m)
        };
        let h = &self.cfg.heatmap;
        let frame = FrameInput {
            time: now as f32,
            heat_update: heat_update.map(|decay| HeatInput { decay, splats: &self.pending }),
            heat_visible: self.heat_enabled && self.calibration.is_none() && self.bound.may_exceed(h.threshold),
            composite: CompositeSettings { opacity: self.cfg.overlay.opacity, threshold: h.threshold, softness: h.softness, saturation: h.intensity },
            ui: &items,
        };
        let status = g.renderer.render(&frame);
        if heat_update.is_some() {
            self.pending.clear();
        }
        g.renderer.maintain();
        match status {
            FrameStatus::Presented => {
                self.failed_frames = 0;
                self.content_shown = true;
                if !self.visible {
                    self.show_overlay();
                }
            }
            FrameStatus::Skipped | FrameStatus::Reconfigured => {
                self.dirty = true;
                self.failed_frames += 1;
                // Never presenting (e.g. a broken swapchain) must not keep us retrying at full rate.
                if self.failed_frames > 3 * self.cfg.overlay.max_fps.max(10) {
                    self.failed_frames = 0;
                    self.on_gpu_failure("no frame could be presented for several seconds");
                }
            }
            FrameStatus::Lost => self.on_gpu_failure("surface or device lost"),
        }
    }

    fn shutdown(&mut self) {
        tracing::info!("shutting down");
        // Ends an open target and cancels an unfinished calibration (keeps a finished one).
        self.cancel_calibration();
        self.backend.shutdown();
        console::clear_ctrl_target();
        self.tray = None;
        self.drop_gpu();
    }
}

impl Drop for App {
    fn drop(&mut self) {
        // Normal exit already ran `shutdown`; this covers unwinding. Fields then drop:
        // hotkeys (unregistered) and windows (destroyed).
        self.tray = None;
        self.drop_gpu();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeouts() {
        assert_eq!(compute_timeout(5.0, None, &[]), None);
        assert_eq!(compute_timeout(5.0, None, &[None, None]), None);
        assert_eq!(compute_timeout(5.0, Some(5.5), &[]), Some(Duration::from_secs_f64(0.5)));
        assert_eq!(compute_timeout(5.0, Some(5.5), &[Some(5.25), None]), Some(Duration::from_secs_f64(0.25)));
        // Past deadlines: zero, never negative.
        assert_eq!(compute_timeout(5.0, Some(4.0), &[]), Some(Duration::ZERO));
        // Non-finite deadlines are ignored.
        assert_eq!(compute_timeout(5.0, None, &[Some(f64::INFINITY)]), None);
    }

    #[test]
    fn backoff_grows_and_caps() {
        assert_eq!(gpu_backoff(0), 0.5);
        assert_eq!(gpu_backoff(1), 1.0);
        assert_eq!(gpu_backoff(3), 4.0);
        assert_eq!(gpu_backoff(10), 30.0);
        assert_eq!(gpu_backoff(u32::MAX), 30.0);
    }
}
