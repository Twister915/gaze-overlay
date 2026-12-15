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
use std::time::Duration;

use gaze_types::GazeEstimate;

mod settings_ui;

use crate::Integration;
use crate::backend::{BackendStatus, BackendUpdate, CalibrationStage, CalibrationSummary, GazeBackend, PreviewMarker, ShellClock, UiWaker};
use crate::calibration::{CalibrationAction, CalibrationFlow, CalibrationTimings, Phase, calibration_targets};
use crate::config::{Config, LoadedConfig};
use crate::config_edit::KeyEdit;
use crate::platform::settings_window;
use crate::settings_model::SettingsModel;
use crate::gpu::renderer::{FrameStatus, GpuError, GpuOptions, Renderer};
use crate::gpu::scene::{CompositeSettings, FrameInput, HeatInput};
use crate::heatmap::{DensityBound, SampleClock, SplatParams, SplatSettings, decay_factor, splat_from_estimate, tone_scale};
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
/// How long a calibration request waits for the camera to start before giving up.
pub const CALIBRATION_WAIT: f64 = 15.0;

/// What the idle path does after presenting a transparent frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdleClear {
    /// Keep trying to present the clear frame.
    pub dirty: bool,
    /// Old content may still be on screen.
    pub content_shown: bool,
    /// Hide the window now.
    pub hide: bool,
    /// Show the window now (`hide_when_idle = false`, first presented frame).
    pub show: bool,
    /// Wake again at the frame rate to retry.
    pub retry: bool,
}

/// Outcome of an idle `present_clear` (not `Lost`, which is a GPU failure). Only a presented
/// frame proves the old content is gone; otherwise keep retrying, but still hide the window
/// when idle hiding is on (that removes the stale content from view).
pub fn idle_clear(status: FrameStatus, hide_when_idle: bool, visible: bool, content_shown: bool) -> IdleClear {
    let presented = status == FrameStatus::Presented;
    IdleClear {
        dirty: !presented,
        content_shown: content_shown && !presented,
        hide: hide_when_idle && visible,
        show: presented && !hide_when_idle && !visible,
        retry: !presented && !hide_when_idle,
    }
}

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

/// Tray tooltip text (kept under the 127-character tooltip limit).
pub fn tooltip_text(simulate: bool, status: &BackendStatus, heat: bool, calibrating: bool, gpu_dead: bool, gpu_recovering: bool) -> String {
    let state = if gpu_dead {
        "Graphics unavailable - restart the app".to_string()
    } else if gpu_recovering {
        "Graphics recovering…".to_string()
    } else if calibrating {
        "Calibrating".to_string()
    } else {
        status.describe()
    };
    let heat = if heat { "heatmap on" } else { "heatmap off" };
    let mode = if simulate { " (simulated)" } else { "" };
    let mut s = format!("gaze-overlay{mode}: {state} | {heat}");
    if s.chars().count() > 127 {
        s = s.chars().take(126).collect::<String>() + "…";
    }
    s
}

/// Startup inputs gathered by [`crate::run`].
pub struct StartupInfo {
    /// Loaded configuration (with warnings/errors to surface).
    pub loaded: LoadedConfig,
    /// Command-line settings (`--record`, `--record-raw`): in force, never written to the file.
    pub overrides: Vec<KeyEdit>,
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
pub struct App<'a> {
    cfg: Config,
    config_path: PathBuf,
    log_path: Option<PathBuf>,
    clock: ShellClock,
    /// Makes backends (restarts after settings changes) and runs the camera test.
    integration: &'a dyn Integration,
    /// The settings in force and edits not yet written (the settings window edits these).
    settings: SettingsModel,
    /// The settings window and its state.
    ui: settings_ui::SettingsUi,
    /// The last calibration result this session (settings window).
    last_calibration: Option<CalibrationSummary>,
    /// A left click on the tray icon shows the menu at this time, unless a double-click
    /// (settings) came first.
    tray_click_at: Option<f64>,

    backend: Box<dyn GazeBackend>,
    waker: UiWaker,

    gpu: Option<Gpu>,
    gpu_failures: u32,
    gpu_retry_at: Option<f64>,
    /// Set when the renderer cannot be recreated at all (permanent error): no more retries.
    gpu_dead: Option<String>,
    monitor: MonitorInfo,
    backend_shut_down: bool,
    /// Last value sent to `backend.set_active`.
    active_sent: Option<bool>,
    /// A calibration was requested while the camera was starting: when it was asked for.
    pending_calibration: Option<f64>,
    /// That request is a quick re-centre.
    pending_touch_up: bool,
    /// `banners.revision()` at the last render.
    banner_rev_drawn: u64,
    /// The "not calibrated" hint was shown once this session.
    calibration_hint_shown: bool,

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
    /// Stage last reported to the backend (`calibration_stage`).
    stage_sent: Option<CalibrationStage>,
    /// "Recording raw frames to ..." while raw recording is on.
    recording_notice: Option<String>,

    pending: Vec<SplatParams>,
    sample_clock: SampleClock,
    bound: DensityBound,
    last_heat_update: Option<f64>,
    last_gaze: Option<(GazeEstimate, f64)>,
    preview_markers: Vec<PreviewMarker>,
    preview_info: String,

    visible: bool,
    /// The last presented frame had content (so an idle transition must present a clear one).
    content_shown: bool,
    dirty: bool,
    next_frame: f64,
    last_topmost: f64,
    failed_frames: u32,
    quit: bool,
}

impl<'a> App<'a> {
    /// Creates windows, renderer, tray and hotkeys and starts the backend. On error returns a
    /// message for the user (the caller shows it).
    pub fn new(info: StartupInfo, integration: &'a dyn Integration) -> Result<Self, String> {
        let StartupInfo { loaded, overrides, simulate, console: has_console, log_path } = info;
        // The settings window edits the file as it is on disk (the template if there is none).
        let text = std::fs::read_to_string(&loaded.path).unwrap_or_else(|_| crate::config::default_config_text());
        let settings = SettingsModel::new(text, overrides, simulate);
        if settings.config() != &loaded.config {
            tracing::warn!("settings: the file changed while starting; using what it holds now");
        }
        let cfg = settings.config().clone();
        let backend = integration.make_backend(simulate, &cfg);
        let clock = ShellClock::new();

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
            log_path: log_path.clone(),
            clock,
            integration,
            settings,
            ui: settings_ui::SettingsUi::default(),
            last_calibration: None,
            tray_click_at: None,
            backend,
            waker,
            gpu: None,
            gpu_failures: 0,
            gpu_retry_at: None,
            gpu_dead: None,
            monitor,
            backend_shut_down: false,
            active_sent: None,
            pending_calibration: None,
            pending_touch_up: false,
            banner_rev_drawn: u64::MAX,
            calibration_hint_shown: false,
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
            stage_sent: None,
            recording_notice: None,
            pending: Vec::new(),
            sample_clock: SampleClock::default(),
            bound: DensityBound::default(),
            last_heat_update: None,
            last_gaze: None,
            preview_markers: Vec::new(),
            preview_info: String::new(),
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
            // First launch: say where the app is, without showing or focusing any window.
            let text = format!(
                "gaze-overlay runs in the notification area. Double-click its icon for settings; press {} to calibrate.",
                app.cfg.hotkeys.calibrate
            );
            if let Some(t) = &mut app.tray {
                t.notify("gaze-overlay is running", &text);
            }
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
        if let Some(dir) = app.backend.raw_recording() {
            let notice = format!("Recording raw frames to {}", dir.display());
            tracing::info!("raw recording on: every camera frame of each calibration run goes to a new folder in {}", dir.display());
            app.banners.push(
                format!("Raw recording on: calibration runs save every camera frame to {}", dir.display()),
                BannerKind::Warning,
                now,
                BANNER_ERROR,
                Some("raw"),
            );
            app.recording_notice = Some(notice);
        }

        let target = app.monitor.target();
        let waker = app.waker.clone();
        tracing::info!("starting gaze backend: {}", app.backend.name());
        app.backend.start(waker, target, app.clock);
        app.sync_active();
        Ok(app)
    }

    fn now(&self) -> f64 {
        self.clock.now()
    }

    /// The overlay monitor's work area (without the taskbar) in overlay pixels.
    fn work_area(&self) -> [f32; 4] {
        let (r, w) = (self.monitor.rect, self.monitor.work);
        ui::local_work_area([r.left, r.top, r.right, r.bottom], [w.left, w.top, w.right, w.bottom])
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
        let window = window::create_overlay_window(rect, self.cfg.overlay.click_through).map_err(|e| GpuError::Surface(format!("overlay window: {e}")))?;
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
            Err(e) if e.is_permanent() => {
                // E.g. no adapter or no transparent surface format any more: retrying cannot help.
                tracing::error!("renderer recreation failed permanently: {e}; the overlay stays off until restarted");
                self.gpu_dead = Some(e.to_string());
                self.pending.clear();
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

    /// Registers the hotkeys from the config. While the settings window's Hotkeys page is in
    /// use they are only tried (registered and released at once), so pressing one there
    /// reaches the hotkey box instead of triggering it; the outcome is shown on that page.
    fn register_hotkeys(&mut self) {
        let now = self.now();
        // In [`crate::settings_model::HOTKEYS`] order.
        const IDS: [i32; crate::settings_model::HOTKEY_COUNT] = [ids::CALIBRATE, ids::RECENTER, ids::TOGGLE_HEATMAP, ids::TOGGLE_PREVIEW, ids::QUIT];
        let configured = crate::settings_model::configured_hotkeys(&self.cfg);
        let suspended = self.ui.hotkeys_suspended;
        let mut failed = Vec::new();
        for (i, ((id, key), (name, _))) in IDS.into_iter().zip(configured).zip(crate::settings_model::HOTKEYS).enumerate() {
            match self.hotkeys.register(id, key) {
                Ok(()) => self.ui.hotkey_errors[i] = None,
                Err(e) => {
                    tracing::warn!("hotkey {name} = {key} is unavailable ({e}); use the tray menu or change it in the settings");
                    failed.push(format!("{key}"));
                    self.ui.hotkey_errors[i] = Some(e);
                }
            }
            if suspended {
                self.hotkeys.unregister(id);
            }
        }
        if !failed.is_empty() && !suspended {
            self.banners.push(
                format!("Hotkey {} is taken by another app - use the tray menu, or change it in Settings", failed.join(", ")),
                BannerKind::Warning,
                now,
                BANNER_WARN,
                Some("hotkeys"),
            );
            self.dirty = true;
        }
    }

    fn tooltip(&self) -> String {
        tooltip_text(
            self.settings.demo(),
            &self.status,
            self.heat_enabled,
            self.calibration.is_some(),
            self.gpu_dead.is_some(),
            self.gpu.is_none() && self.gpu_retry_at.is_some(),
        )
    }

    /// Tells the backend whether anything needs gaze (heatmap, calibration, preview), so it
    /// can turn the camera off otherwise.
    fn sync_active(&mut self) {
        let active = self.heat_enabled || self.preview_enabled || self.calibration.is_some() || self.pending_calibration.is_some();
        if self.active_sent != Some(active) {
            self.active_sent = Some(active);
            self.backend.set_active(active);
        }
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
            for ev in settings_window::take_events() {
                self.handle_ui_event(ev);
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
            let settings_deadline = self.settings_tick(now);

            let timeout = self.frame(now);
            let timeout = match (timeout, compute_timeout(now, None, &[settings_deadline, self.tray_click_at])) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            timer::wait(self.timer.as_ref(), timeout);
        }
        self.shutdown();
        ExitCode::SUCCESS
    }

    fn handle_event(&mut self, ev: WinEvent) {
        match ev {
            WinEvent::Hotkey(id) => match id {
                ids::CALIBRATE => self.toggle_calibration(),
                ids::RECENTER => self.start_touch_up(),
                ids::TOGGLE_HEATMAP => self.toggle_heatmap(),
                ids::TOGGLE_PREVIEW => self.toggle_preview(),
                ids::QUIT => self.quit = true,
                ids::CANCEL => self.cancel_calibration(),
                _ => {}
            },
            WinEvent::TrayActivate => {
                self.tray_click_at = None;
                self.show_tray_menu();
            }
            WinEvent::TrayClick => {
                // SAFETY: plain query.
                let dbl = f64::from(unsafe { windows::Win32::UI::Input::KeyboardAndMouse::GetDoubleClickTime() }) / 1000.0;
                self.tray_click_at = Some(self.now() + dbl.clamp(0.1, 1.0));
            }
            WinEvent::TrayDoubleClick | WinEvent::BalloonClick => {
                self.tray_click_at = None;
                self.open_settings();
            }
            WinEvent::DisplayChanged | WinEvent::DpiChanged => {
                self.refit();
                self.ui.monitors_stale = true;
                self.refresh_settings();
            }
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
            recenter_key: self.cfg.hotkeys.recenter.to_string(),
            can_recenter: self.calibration.is_none() && self.backend.info().touch_up,
            heatmap_key: self.cfg.hotkeys.toggle_heatmap.to_string(),
            preview_key: self.cfg.hotkeys.toggle_preview.to_string(),
            quit_key: self.cfg.hotkeys.quit.to_string(),
        };
        match crate::platform::tray::show_menu(self.control.hwnd(), &s) {
            Some(MenuCommand::Settings) => self.open_settings(),
            Some(MenuCommand::Calibrate) => self.toggle_calibration(),
            Some(MenuCommand::Recenter) => self.start_touch_up(),
            Some(MenuCommand::ResetCalibration) => self.reset_calibration(),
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
        let text = if self.heat_enabled { "Heatmap on" } else { "Heatmap off (camera off)" };
        self.banners.push(text, BannerKind::Info, now, 1.5, Some("toggle"));
        self.sync_active();
        self.update_tooltip();
        self.dirty = true;
        self.refresh_settings();
    }

    fn toggle_preview(&mut self) {
        self.preview_enabled = !self.preview_enabled;
        self.backend.set_preview_enabled(self.preview_enabled);
        if !self.preview_enabled {
            self.preview_markers.clear();
            self.preview_info.clear();
            if let Some(g) = &mut self.gpu {
                g.renderer.clear_preview();
            }
        }
        self.sync_active();
        self.dirty = true;
        self.refresh_settings();
    }

    fn toggle_calibration(&mut self) {
        if self.calibration.is_some() {
            self.cancel_calibration();
        } else if self.pending_calibration.is_some() {
            self.pending_calibration = None;
            let now = self.now();
            self.banners.push("Calibration cancelled", BannerKind::Info, now, 2.0, Some("calibration"));
            self.sync_active();
            self.dirty = true;
        } else {
            self.start_calibration();
        }
    }

    /// Quick re-centre (hotkey, tray, settings): three dots correct the calibration in use. A
    /// second press while one runs cancels it; during a calibration it does nothing.
    pub(crate) fn start_touch_up(&mut self) {
        let now = self.now();
        if let Some(flow) = &self.calibration {
            if flow.is_touch_up() {
                self.cancel_calibration();
            } else {
                tracing::info!("quick re-centre ignored: a calibration is running");
            }
            return;
        }
        if self.pending_calibration.is_some() {
            return;
        }
        if self.settings.demo() {
            self.banners.push("Quick re-centre needs the camera; demo mode has none.", BannerKind::Info, now, BANNER_INFO, Some("calibration"));
            self.dirty = true;
            return;
        }
        if self.status.is_warming_up() {
            self.pending_calibration = Some(now);
            self.pending_touch_up = true;
            self.sync_active();
            self.banners.push("Starting the camera for a quick re-centre…", BannerKind::Info, now, CALIBRATION_WAIT, Some("calibration"));
            self.dirty = true;
            return;
        }
        if !self.status.can_calibrate() {
            self.banners.push(format!("Can't re-centre: {}", self.status.describe()), BannerKind::Warning, now, BANNER_WARN, Some("calibration"));
            self.dirty = true;
            return;
        }
        self.pending_calibration = None;
        let info = self.backend.info();
        if !info.touch_up {
            let text = if info.calibrated == Some(false) || info.keeps_runs {
                crate::messages::touch_up_needs_calibration(&self.cfg.hotkeys.calibrate.to_string())
            } else {
                crate::messages::TOUCH_UP_UNSUPPORTED.to_string()
            };
            tracing::info!("quick re-centre not possible: {text}");
            self.banners.push(text, BannerKind::Info, now, BANNER_INFO, Some("calibration"));
            self.dirty = true;
            return;
        }
        self.backend.begin_touch_up();
        self.calibration = Some(CalibrationFlow::touch_up(CalibrationTimings::from_config(&self.cfg.calibration), now));
        self.begin_flow();
        tracing::info!("quick re-centre started");
    }

    /// What every calibration screen (a run or a quick re-centre) starts with.
    fn begin_flow(&mut self) {
        self.awaiting_result = false;
        self.stage_sent = None;
        self.report_stage();
        if let Err(e) = self.hotkeys.register(ids::CANCEL, Hotkey::ESCAPE) {
            tracing::warn!("Esc hotkey unavailable during calibration ({e}); use {} to cancel", self.cfg.hotkeys.calibrate);
        }
        self.banners.remove_key("calibration");
        self.banners.remove_key("setup");
        // Gaze during calibration is not "real" viewing; start the heatmap fresh afterwards.
        self.pending.clear();
        self.bound.clear();
        if let Some(g) = &mut self.gpu {
            g.renderer.clear_heat();
        }
        self.sync_active();
        self.update_tooltip();
        self.dirty = true;
    }

    fn start_calibration(&mut self) {
        let now = self.now();
        if self.status.is_warming_up() {
            // The camera is off (paused) or still opening: turn it on and start once it runs.
            self.pending_calibration = Some(now);
            self.pending_touch_up = false;
            self.sync_active();
            self.banners.push("Starting the camera for calibration…", BannerKind::Info, now, CALIBRATION_WAIT, Some("calibration"));
            self.dirty = true;
            return;
        }
        if !self.status.can_calibrate() {
            self.banners.push(format!("Can't calibrate: {}", self.status.describe()), BannerKind::Warning, now, BANNER_WARN, Some("calibration"));
            self.dirty = true;
            return;
        }
        self.pending_calibration = None;
        self.calibration_runs += 1;
        let c = &self.cfg.calibration;
        let targets = calibration_targets(c.points, c.margin, self.calibration_runs);
        // The first dot waits for the backend's head reference; a raw recording keeps going
        // without one (every dot is shown, for the data).
        let no_eyes = crate::messages::no_eyes(&self.cfg.hotkeys.toggle_preview.to_string());
        let persistent = self.backend.raw_recording().is_some();
        // The head-movement step, for trackers that use it.
        let head = if self.backend.info().head_movement { f64::from(c.head_movement_seconds) } else { 0.0 };
        self.backend.begin_calibration();
        self.calibration = Some(
            CalibrationFlow::new(targets, CalibrationTimings::from_config(c), now).with_reference_wait(no_eyes, persistent).with_head_movement(head),
        );
        self.begin_flow();
        tracing::info!(
            "calibration started ({} points{})",
            self.calibration.as_ref().map_or(0, |f| f.targets().len()),
            if head > 0.0 { format!(", then {head:.0} s of head movement") } else { String::new() }
        );
    }

    /// A calibration request waiting for the camera: start it, or give up.
    fn check_pending_calibration(&mut self, now: f64) {
        let Some(asked) = self.pending_calibration else { return };
        if self.status.can_calibrate() {
            self.pending_calibration = None;
            if self.pending_touch_up {
                self.start_touch_up();
            } else {
                self.start_calibration();
            }
        } else if matches!(self.status, BackendStatus::NoCamera(_) | BackendStatus::Error(_)) {
            // The status banner already says what is wrong.
            self.pending_calibration = None;
            self.banners.remove_key("calibration");
            self.sync_active();
        } else if now - asked >= CALIBRATION_WAIT {
            self.pending_calibration = None;
            self.banners.push("The camera didn't start - can't calibrate. See the log.", BannerKind::Warning, now, BANNER_WARN, Some("calibration"));
            self.sync_active();
            self.dirty = true;
        }
    }

    /// Tray "Reset calibration": a run in progress is cancelled, then the backend forgets the
    /// calibration and every saved calibration run; the not-calibrated banner follows with the
    /// status.
    fn reset_calibration(&mut self) {
        if self.calibration.is_some() {
            self.cancel_calibration();
        }
        self.pending_calibration = None;
        self.backend.reset_calibration();
        tracing::info!("calibration reset from the tray menu");
        let now = self.now();
        let text = crate::messages::calibration_reset(&self.cfg.hotkeys.calibrate.to_string());
        self.banners.push(text, BannerKind::Info, now, BANNER_INFO, Some("calibration"));
        // The next "not calibrated" banner is the full first-time one.
        self.calibration_hint_shown = false;
        self.sync_active();
        self.update_tooltip();
        self.dirty = true;
    }

    fn cancel_calibration(&mut self) {
        let now = self.now();
        let Some(flow) = &mut self.calibration else { return };
        // Once the result is in, "cancel" just dismisses the card: the new calibration stays.
        let in_progress = !matches!(flow.phase(), Phase::Result | Phase::Done);
        let what = if flow.is_touch_up() { "Quick re-centre" } else { "Calibration" };
        let actions = flow.cancel(now);
        self.apply_calibration_actions(actions);
        if in_progress {
            self.backend.cancel_calibration();
            self.banners.push(format!("{what} cancelled"), BannerKind::Info, now, 2.0, Some("calibration"));
            tracing::info!("{} cancelled", what.to_lowercase());
        }
        self.awaiting_result = false;
        self.calibration = None;
        self.report_stage();
        self.sync_active();
        self.update_tooltip();
        self.dirty = true;
    }

    fn apply_calibration_actions(&mut self, actions: Vec<CalibrationAction>) {
        for a in actions {
            match a {
                CalibrationAction::BeginTarget { index, pos } => self.backend.begin_target(index, pos),
                CalibrationAction::EndTarget { index } => self.backend.end_target(index),
                CalibrationAction::BeginHeadMovement { index, pos } => self.backend.begin_head_movement(index, pos),
                CalibrationAction::EndHeadMovement => self.backend.end_head_movement(),
                CalibrationAction::Finish => {
                    self.awaiting_result = true;
                    self.backend.finish_calibration();
                }
                CalibrationAction::StartReference => {
                    if !self.backend.begin_reference() {
                        // A backend without a head reference: nothing to wait for.
                        let now = self.now();
                        if let Some(flow) = &mut self.calibration {
                            flow.reference_ready(now);
                        }
                    }
                }
                CalibrationAction::CancelBackend => {
                    // The first dot gave up waiting for the eyes: the run is over.
                    if let Some(Err(e)) = self.calibration.as_ref().and_then(|f| f.result()) {
                        tracing::warn!("calibration: {e}");
                    }
                    self.backend.cancel_calibration();
                }
                CalibrationAction::Closed => self.hotkeys.unregister(ids::CANCEL),
            }
        }
        self.report_stage();
    }

    /// Tells the backend when the calibration screen changes (raw recordings label frames
    /// with it). Once per change.
    fn report_stage(&mut self) {
        let stage = self.calibration.as_ref().map_or(CalibrationStage::Closed, CalibrationFlow::stage);
        if self.stage_sent.as_ref() != Some(&stage) {
            if stage == CalibrationStage::Closed && self.stage_sent.is_none() {
                // Nothing was ever reported: nothing to close.
                return;
            }
            self.backend.calibration_stage(&stage);
            self.stage_sent = (stage != CalibrationStage::Closed).then_some(stage);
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
            self.report_stage();
            self.sync_active();
            self.update_tooltip();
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
        if let Some(text) = u.notice {
            self.banners.push(text, BannerKind::Warning, now, BANNER_WARN, Some("engine"));
            self.dirty = true;
        }
        if let Some(text) = u.camera_moved
            && self.calibration.is_none()
        {
            self.banners.push(text, BannerKind::Warning, now, BANNER_ERROR, Some("setup"));
            self.dirty = true;
        }
        self.check_pending_calibration(now);
        if u.reference_ready
            && let Some(flow) = &mut self.calibration
            && flow.is_waiting_for_reference()
            && flow.reference_ready(now)
        {
            tracing::info!("calibration: eyes found, starting the first dot");
            self.report_stage();
            self.dirty = true;
        }
        if let Some(r) = u.calibration_result {
            let mut early_fail = Vec::new();
            let delivered = match &mut self.calibration {
                Some(flow) if self.awaiting_result => flow.deliver_result(r.clone(), now),
                // The backend gave up while dots were still shown (e.g. eyes never found).
                Some(flow)
                    if !self.awaiting_result
                        && matches!(
                            flow.phase(),
                            Phase::Intro | Phase::Travel(_) | Phase::WaitReference | Phase::Collect(_) | Phase::HeadTravel | Phase::HeadMove
                        ) =>
                {
                    match &r {
                        Err(e) => {
                            early_fail = flow.fail(e.clone(), now);
                            true
                        }
                        Ok(_) => false,
                    }
                }
                _ => false,
            };
            let early = delivered && !self.awaiting_result;
            match (&r, delivered) {
                (Ok(s), true) if s.touch_up.is_some() => {
                    tracing::info!("quick re-centre result: {}", crate::messages::touch_up_lines(s.touch_up.as_ref().expect("checked")).1.join(" "));
                }
                (Ok(s), true) => {
                    tracing::info!("calibration result: mean error {:.4} ({}), {}/{} points", s.mean_error, s.grade.label(), s.points_used, s.points_total);
                    self.last_calibration = Some(s.clone());
                    // A new calibration carries the camera view it was made with.
                    self.banners.remove_key("setup");
                }
                (Err(e), true) => tracing::warn!("calibration failed: {e}"),
                (_, false) => tracing::debug!("ignoring calibration result outside the computing phase"),
            }
            if early {
                self.apply_calibration_actions(early_fail);
                self.backend.cancel_calibration();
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
            self.preview_info = p.info;
            self.dirty = true;
        }
        let collecting_heat = self.heat_enabled && self.calibration.is_none();
        let aspect = self.monitor.rect.width().max(1) as f32 / self.monitor.rect.height().max(1) as f32;
        let h = &self.cfg.heatmap;
        let settings = SplatSettings {
            decay_seconds: h.decay_seconds,
            min_sigma: h.min_sigma,
            max_sigma: h.max_sigma,
            intensity: h.intensity,
            uncertainty_dimming: h.uncertainty_dimming,
        };
        for est in u.estimates {
            let dt = self.sample_clock.sample_dt(est.timestamp);
            if collecting_heat && let Some(s) = splat_from_estimate(&est, aspect, &settings, dt) {
                self.pending.push(s);
            }
            if est.pos[0].is_finite() && est.pos[1].is_finite() {
                // Age the ring from the capture time (backend timestamps are on our clock).
                let at = if est.timestamp.is_finite() { est.timestamp.min(now) } else { now };
                self.last_gaze = Some((est, at));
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
            BackendStatus::NoCamera(_) | BackendStatus::NoPhone(_) => self.banners.push(s.describe(), BannerKind::Warning, now, BANNER_ERROR, Some("status")),
            BackendStatus::Error(_) => self.banners.push(s.describe(), BannerKind::Error, now, BANNER_ERROR, Some("status")),
            BackendStatus::NeedsCalibration if self.calibration.is_none() => {
                // First time this session: say exactly what to do, and leave it up longer.
                let (text, secs) = if self.calibration_hint_shown {
                    (format!("Not calibrated - press {} to calibrate", self.cfg.hotkeys.calibrate), BANNER_INFO)
                } else {
                    (format!("Not calibrated yet: press {} and follow the dots with your eyes", self.cfg.hotkeys.calibrate), BANNER_ERROR)
                };
                self.calibration_hint_shown = true;
                self.banners.push(text, BannerKind::Info, now, secs, Some("status"));
            }
            BackendStatus::NeedsCalibration => {}
            BackendStatus::Tracking | BackendStatus::Paused => self.banners.remove_key("status"),
            BackendStatus::Starting | BackendStatus::NoFace => {}
        }
        if matches!(s, BackendStatus::NoFace | BackendStatus::NoCamera(_) | BackendStatus::NoPhone(_) | BackendStatus::Error(_) | BackendStatus::Paused) {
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
        // Banners need per-frame redraws only while fading; in between, one redraw when the
        // set changes, and a wake-up when the next fade-out starts.
        let animating = heat_live || ring || calibrating || self.banners.animating(now);
        let has_content = animating || self.preview_enabled || !self.banners.is_empty();
        if self.banners.revision() != self.banner_rev_drawn {
            self.dirty = true;
        }
        let pending_cal_deadline = self.pending_calibration.map(|t| t + CALIBRATION_WAIT);

        if self.gpu.is_none() {
            // Recovering: wake for the retry (and keep draining backend wakes).
            self.pending.clear();
            return compute_timeout(now, None, &[self.gpu_retry_at, pending_cal_deadline]);
        }

        let due = now >= self.next_frame;
        let mut retry_clear = false;
        if has_content && (self.dirty || (animating && due)) {
            if !due {
                // Dirty but the frame budget is spent: render at the next slot.
                return compute_timeout(now, Some(self.next_frame), &[]);
            }
            self.render(now, heat_live, ring);
            self.next_frame = now + interval;
        } else if !has_content && (self.content_shown || self.dirty) {
            // Nothing to show: one transparent frame, then hide.
            let status = match &mut self.gpu {
                Some(g) => g.renderer.present_clear(),
                None => FrameStatus::Skipped,
            };
            if status == FrameStatus::Lost {
                self.on_gpu_failure("surface lost");
                return compute_timeout(now, None, &[self.gpu_retry_at]);
            }
            let r = idle_clear(status, self.cfg.overlay.hide_when_idle, self.visible, self.content_shown);
            self.dirty = r.dirty;
            self.content_shown = r.content_shown;
            if r.show {
                self.show_overlay();
            }
            if r.hide {
                self.hide_overlay();
            }
            retry_clear = r.retry;
        }

        if self.visible && now - self.last_topmost >= TOPMOST_INTERVAL {
            if let Some(g) = &self.gpu {
                window::reassert_topmost(&g.window);
            }
            self.last_topmost = now;
        }

        let next_topmost = self.visible.then_some(self.last_topmost + TOPMOST_INTERVAL);
        if animating {
            compute_timeout(now, Some(self.next_frame), &[next_topmost, pending_cal_deadline])
        } else {
            let cal_deadline = self.calibration.as_ref().and_then(|f| f.next_deadline());
            let retry = retry_clear.then_some(now + interval);
            compute_timeout(now, retry, &[next_topmost, cal_deadline, self.gpu_retry_at, self.banners.next_fade(now), pending_cal_deadline])
        }
    }

    fn render(&mut self, now: f64, heat_live: bool, ring: bool) {
        let work_area = self.work_area();
        let Some(g) = &mut self.gpu else { return };
        self.dirty = false;
        self.banner_rev_drawn = self.banners.revision();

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

        let status_text = if self.preview_info.is_empty() { self.status.describe() } else { format!("{} · {}", self.status.describe(), self.preview_info) };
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
            work_area,
            preview_height: self.cfg.overlay.preview_height,
            recording: self.recording_notice.as_deref(),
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
            composite: CompositeSettings {
                opacity: self.cfg.overlay.opacity,
                threshold: h.threshold,
                softness: h.softness,
                saturation: tone_scale(h.intensity, h.decay_seconds, h.fixation_seconds),
            },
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

    /// Stops the backend exactly once (camera released, threads joined).
    fn shutdown_backend(&mut self) {
        if !self.backend_shut_down {
            self.backend_shut_down = true;
            self.backend.shutdown();
        }
    }

    fn shutdown(&mut self) {
        tracing::info!("shutting down");
        // Settings changed in the last moments are still saved.
        self.flush_config();
        self.ui.window = None;
        // Ends an open target and cancels an unfinished calibration (keeps a finished one).
        self.cancel_calibration();
        self.shutdown_backend();
        console::clear_ctrl_target();
        self.tray = None;
        self.drop_gpu();
    }
}

impl Drop for App<'_> {
    fn drop(&mut self) {
        // Normal exit already ran `shutdown`; this covers unwinding. Fields then drop:
        // hotkeys (unregistered) and windows (destroyed). The backend is stopped here too so
        // the camera is released (never `cancel_calibration`: that could save state while
        // unwinding).
        self.shutdown_backend();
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
    fn idle_clear_only_forgets_content_once_presented() {
        use FrameStatus::*;
        // Presented: done; hide (idle hiding) or show (no idle hiding, first frame).
        let r = idle_clear(Presented, true, true, true);
        assert_eq!(r, IdleClear { dirty: false, content_shown: false, hide: true, show: false, retry: false });
        let r = idle_clear(Presented, false, false, true);
        assert_eq!(r, IdleClear { dirty: false, content_shown: false, hide: false, show: true, retry: false });
        // Not presented: stale content may still be on screen.
        for s in [Skipped, Reconfigured] {
            // Idle hiding: hide anyway (that removes it from view) and keep content_shown.
            let r = idle_clear(s, true, true, true);
            assert_eq!(r, IdleClear { dirty: true, content_shown: true, hide: true, show: false, retry: false });
            // No idle hiding: keep the window and retry at the frame rate.
            let r = idle_clear(s, false, true, true);
            assert_eq!(r, IdleClear { dirty: true, content_shown: true, hide: false, show: false, retry: true });
        }
    }

    #[test]
    fn tooltip_reflects_status_and_fits() {
        let t = tooltip_text(false, &BackendStatus::Tracking, true, false, false, false);
        assert_eq!(t, "gaze-overlay: Tracking | heatmap on");
        assert!(tooltip_text(false, &BackendStatus::Paused, false, false, false, false).contains("Paused (camera off) | heatmap off"));
        assert!(tooltip_text(true, &BackendStatus::Tracking, true, true, false, false).contains("(simulated): Calibrating"));
        assert!(tooltip_text(false, &BackendStatus::Tracking, true, false, true, true).contains("restart"));
        let long = BackendStatus::NoCamera("x".repeat(300));
        assert!(tooltip_text(false, &long, true, false, false, false).chars().count() <= 127);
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
