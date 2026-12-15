//! The settings window's presenter: fills the controls from the [`SettingsModel`] and the
//! running app, turns what the user did into model changes, and carries out the resulting
//! [`Action`]s on the app (live where possible; a backend restart for the camera, the tracker,
//! recording and demo mode). Writes to `config.toml` are debounced (a slider drag is one write).

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};

use super::App;
use crate::backend::{BackendInfo, BackendStatus, LiveTuning};
use crate::config::{KEYS, key_spec};
use crate::config_edit::write_edits;
use crate::platform::settings_window::{SettingsWindow, UiEvent};
use crate::platform::{monitor, shell};
use crate::settings_layout::{Page, ids};
use crate::settings_model::{
    Action, HOTKEY_COUNT, HOTKEYS, RecordingMode, SliderScale, camera_choices, default_recording_folder, float_text, hotkey_text, key_choices, monitor_choices,
    recording_cap_key, recording_mode, recording_settings, slider_label, value_from_input,
};
use crate::settings_view::SLIDERS;
use crate::ui::BannerKind;

/// Seconds after the last change before `config.toml` is written.
const WRITE_DELAY: f64 = 0.7;
/// Seconds after the last restart-class change before the backend restarts (arrowing through
/// a drop-down restarts once).
const RESTART_DELAY: f64 = 0.8;
/// How often the window's live texts (camera, tracker, calibration) are refreshed.
const REFRESH_INTERVAL: f64 = 1.0;

/// `BN_CLICKED`, `CBN_SELCHANGE`, `EN_CHANGE`, `EN_KILLFOCUS`.
const BN_CLICKED: u16 = 0;
const CBN_SELCHANGE: u16 = 1;
const EN_CHANGE: u16 = 0x300;
const EN_KILLFOCUS: u16 = 0x200;
/// `IDOK`: Enter in the window.
const IDOK: u16 = 1;

/// The settings window and what it shows besides the model.
#[derive(Default)]
pub(super) struct SettingsUi {
    pub(super) window: Option<SettingsWindow>,
    /// When the pending edits are written.
    write_at: Option<f64>,
    /// When the backend restarts with the new settings.
    restart_at: Option<f64>,
    refresh_at: f64,
    /// Camera names (from the last listing).
    cameras: Vec<String>,
    monitors: Vec<String>,
    pub(super) monitors_stale: bool,
    camera_test: Option<Receiver<Result<String, String>>>,
    camera_test_text: String,
    folder_pick: Option<Receiver<Option<PathBuf>>>,
    /// The recording folder chosen while recording is off.
    rec_folder: Option<PathBuf>,
    rec_status: String,
    /// The reset confirmation is showing.
    confirm_reset: bool,
    /// The Advanced row being edited.
    adv_row: Option<usize>,
    adv_status: String,
    /// The Advanced status line reports a problem.
    adv_error: bool,
    /// Registration failures and input errors per hotkey.
    pub(super) hotkey_errors: [Option<String>; HOTKEY_COUNT],
    hotkey_input: [Option<String>; HOTKEY_COUNT],
    active: bool,
    pub(super) hotkeys_suspended: bool,
    last_info: BackendInfo,
}

impl App<'_> {
    /// Tray "Settings…", double-click or notification click: create the window if needed and
    /// show it (the only way it ever appears).
    pub(super) fn open_settings(&mut self) {
        if self.ui.window.is_none() {
            match SettingsWindow::create() {
                Ok(w) => self.ui.window = Some(w),
                Err(e) => {
                    tracing::error!("could not create the settings window: {e}");
                    let now = self.now();
                    self.banners.push("The settings window could not be opened (see the log)", BannerKind::Error, now, super::BANNER_ERROR, Some("settings"));
                    self.dirty = true;
                    return;
                }
            }
        }
        self.list_cameras();
        self.ui.monitors_stale = true;
        self.refresh_settings();
        if let Some(w) = &mut self.ui.window {
            w.show();
        }
        tracing::info!("settings window opened");
    }

    fn list_cameras(&mut self) {
        if self.settings.demo() {
            return;
        }
        match self.integration.list_cameras() {
            Ok(list) => self.ui.cameras = list,
            Err(e) => tracing::warn!("settings: {e}"),
        }
    }

    fn hide_settings(&mut self) {
        if let Some(w) = &self.ui.window {
            w.hide();
        }
        self.ui.confirm_reset = false;
        self.ui.active = false;
        self.sync_hotkey_suspension();
        // Closing writes what is pending at once.
        self.flush_config();
    }

    /// Hotkeys are only tried, not held, while the Hotkeys page is in use (see
    /// `register_hotkeys`).
    fn sync_hotkey_suspension(&mut self) {
        let suspend = self.ui.active && self.ui.window.as_ref().is_some_and(|w| w.is_visible() && w.page() == Page::Hotkeys);
        if suspend != self.ui.hotkeys_suspended {
            self.ui.hotkeys_suspended = suspend;
            tracing::debug!("hotkeys {}", if suspend { "paused while editing them" } else { "active again" });
            self.register_hotkeys();
            self.refresh_settings();
        }
    }

    /// Timers and background results; returns the next deadline.
    pub(super) fn settings_tick(&mut self, now: f64) -> Option<f64> {
        if self.tray_click_at.is_some_and(|t| now >= t) {
            self.tray_click_at = None;
            self.show_tray_menu();
        }
        if self.ui.write_at.is_some_and(|t| now >= t) {
            self.flush_config();
        }
        if self.ui.restart_at.is_some_and(|t| now >= t) && self.ui.camera_test.is_none() {
            self.ui.restart_at = None;
            self.restart_backend("the new settings");
        }
        self.poll_camera_test();
        self.poll_folder_pick();
        let visible = self.ui.window.as_ref().is_some_and(SettingsWindow::is_visible);
        if visible && now >= self.ui.refresh_at {
            self.ui.refresh_at = now + REFRESH_INTERVAL;
            let info = self.backend.info();
            if info != self.ui.last_info {
                self.ui.last_info = info;
            }
            self.refresh_settings();
        }
        let refresh = visible.then_some(self.ui.refresh_at);
        [self.ui.write_at, self.ui.restart_at, refresh].into_iter().flatten().reduce(f64::min)
    }

    /// Writes the pending edits now (debounce over, window closed, app quitting).
    pub(super) fn flush_config(&mut self) {
        self.ui.write_at = None;
        let pending = self.settings.pending().to_vec();
        if pending.is_empty() {
            return;
        }
        let template = crate::config::default_config_text();
        match write_edits(&self.config_path, self.settings.disk_text(), &template, &pending) {
            Ok(text) => {
                let keys: Vec<String> =
                    pending.iter().map(|e| format!("{}.{} = {}", e.section, e.key, e.value.as_deref().unwrap_or("default"))).collect();
                tracing::info!("settings saved to {}: {}", self.config_path.display(), keys.join(", "));
                let actions = self.settings.written(text);
                if !actions.is_empty() {
                    tracing::info!("config.toml had changed on disk; those settings apply too");
                    self.apply_settings_actions(&actions);
                }
            }
            Err(e) => {
                tracing::warn!("could not save the settings: {e}");
                let now = self.now();
                self.banners.push(format!("Settings not saved: {e}"), BannerKind::Warning, now, super::BANNER_WARN, Some("settings"));
                self.dirty = true;
            }
        }
    }

    /// Carries out what a settings change needs.
    fn apply_settings_actions(&mut self, actions: &[Action]) {
        let now = self.now();
        self.cfg = self.settings.config().clone();
        for a in actions {
            match a {
                Action::Redraw => self.dirty = true,
                Action::SetColormap => {
                    if let Some(g) = &self.gpu {
                        g.renderer.set_colormap(self.cfg.overlay.colormap);
                    }
                    self.dirty = true;
                }
                Action::MoveMonitor => self.refit(),
                Action::RecreateRenderer => {
                    tracing::info!("settings: recreating the overlay renderer");
                    self.drop_gpu();
                    if let Err(e) = self.create_gpu() {
                        tracing::error!("renderer recreation failed: {e}");
                        self.gpu_retry_at = Some(now + super::gpu_backoff(0));
                    }
                }
                Action::ReregisterHotkeys => self.register_hotkeys(),
                Action::TuneBackend => self.backend.set_tuning(&LiveTuning::from_config(&self.cfg)),
                Action::RestartBackend => self.ui.restart_at = Some(now + RESTART_DELAY),
                Action::WriteConfig => self.ui.write_at = Some(now + WRITE_DELAY),
            }
        }
        self.update_tooltip();
    }

    /// Stops the gaze backend and starts a new one from the settings in force (camera,
    /// tracker, recording, demo mode). A calibration in progress is cancelled.
    pub(super) fn restart_backend(&mut self, why: &str) {
        let now = self.now();
        if self.calibration.is_some() {
            self.cancel_calibration();
        }
        self.pending_calibration = None;
        tracing::info!("restarting the gaze backend for {why}");
        self.shutdown_backend();
        self.cfg = self.settings.config().clone();
        self.backend = self.integration.make_backend(self.settings.demo(), &self.cfg);
        self.backend_shut_down = false;
        self.active_sent = None;
        self.stage_sent = None;
        self.status = BackendStatus::Starting;
        self.pending.clear();
        self.sample_clock.reset();
        self.last_gaze = None;
        self.preview_markers.clear();
        self.preview_info.clear();
        if let Some(g) = &mut self.gpu {
            g.renderer.clear_preview();
        }
        self.recording_notice = self.backend.raw_recording().map(|dir| format!("Recording raw frames to {}", dir.display()));
        tracing::info!("starting gaze backend: {}", self.backend.name());
        let waker = self.waker.clone();
        self.backend.start(waker, self.monitor.target(), self.clock);
        if self.preview_enabled {
            self.backend.set_preview_enabled(true);
        }
        self.sync_active();
        let text = if self.settings.demo() { "Demo mode: the gaze follows the mouse" } else { "Tracking restarted with the new settings" };
        self.banners.push(text, BannerKind::Info, now, super::BANNER_INFO, Some("mode"));
        self.update_tooltip();
        self.dirty = true;
        self.ui.last_info = BackendInfo::default();
        self.refresh_settings();
    }

    /// A model change: on success the actions run; on failure the message goes to `status`
    /// (a text control) or a banner. The controls are refreshed either way.
    fn set_setting(&mut self, section: &str, key: &str, value: Option<String>, status: Option<u16>) -> bool {
        let result = self.settings.set(section, key, value);
        let ok = result.is_ok();
        match result {
            Ok(actions) => {
                if !actions.is_empty() {
                    // Debug only: a slider drag sets many values (the write is logged once).
                    tracing::debug!("setting {section}.{key} = {} ({actions:?})", self.settings.value(section, key));
                }
                self.apply_settings_actions(&actions);
                match status {
                    Some(ids::ADV_STATUS) => {
                        self.ui.adv_error = false;
                        self.ui.adv_status = if actions.contains(&Action::RestartBackend) {
                            "Applied; tracking restarts in a moment.".into()
                        } else if actions.is_empty() {
                            "No change.".into()
                        } else {
                            "Applied.".into()
                        }
                    }
                    Some(ids::REC_STATUS) => self.ui.rec_status.clear(),
                    _ => {}
                }
            }
            Err(e) => {
                tracing::info!("setting {section}.{key} refused: {e}");
                let hotkey = status.and_then(|id| ids::HOTKEY_STATUS.iter().position(|s| *s == id));
                match (status, hotkey) {
                    (Some(ids::ADV_STATUS), _) => {
                        self.ui.adv_status = e;
                        self.ui.adv_error = true;
                    }
                    (Some(ids::REC_STATUS), _) => self.ui.rec_status = e,
                    (_, Some(i)) => self.ui.hotkey_input[i] = Some(e),
                    _ => {
                        let now = self.now();
                        self.banners.push(format!("Setting not changed: {e}"), BannerKind::Warning, now, super::BANNER_WARN, Some("settings"));
                        self.dirty = true;
                    }
                }
            }
        }
        self.refresh_settings();
        ok
    }

    /// Handles one event from the settings window.
    pub(super) fn handle_ui_event(&mut self, ev: UiEvent) {
        if self.ui.window.is_none() {
            return;
        }
        match ev {
            UiEvent::Close => self.hide_settings(),
            UiEvent::Activated(a) => {
                self.ui.active = a;
                self.sync_hotkey_suspension();
            }
            UiEvent::TabChanged => {
                if let Some(w) = &mut self.ui.window {
                    w.sync_page();
                }
                self.ui.confirm_reset = false;
                self.sync_hotkey_suspension();
                self.refresh_settings();
            }
            UiEvent::DpiChanged => {
                if let Some(w) = &mut self.ui.window {
                    w.on_dpi_changed();
                }
            }
            UiEvent::ListSelection => {
                let row = self.ui.window.as_ref().and_then(SettingsWindow::selected_row);
                if row != self.ui.adv_row {
                    self.ui.adv_row = row;
                    self.ui.adv_status.clear();
                    self.ui.adv_error = false;
                    if let (Some(w), Some(k)) = (&mut self.ui.window, row.and_then(|r| KEYS.get(r))) {
                        w.forget_text(ids::ADV_VALUE);
                        let v = self.settings.value(k.section, k.key);
                        w.set_text(ids::ADV_VALUE, &v);
                    }
                    self.refresh_settings();
                }
            }
            UiEvent::Slider(id) => self.on_slider(id),
            UiEvent::Command { id, code } => self.on_command(id, code),
        }
    }

    fn on_slider(&mut self, id: u16) {
        let Some(&(_, value_id, section, key)) = SLIDERS.iter().find(|s| s.0 == id) else { return };
        let (Some(w), Some(spec)) = (&mut self.ui.window, key_spec(section, key)) else { return };
        let Some(scale) = SliderScale::for_key(spec) else { return };
        let v = scale.from_pos(w.slider(id));
        w.set_text(value_id, &slider_label(key, v));
        self.set_setting(section, key, Some(float_text(v)), None);
    }

    fn combo(&self, id: u16) -> Option<usize> {
        self.ui.window.as_ref().and_then(|w| w.combo_index(id))
    }

    fn checked(&self, id: u16) -> bool {
        self.ui.window.as_ref().is_some_and(|w| w.checked(id))
    }

    fn on_command(&mut self, id: u16, code: u16) {
        let cfg = self.settings.config().clone();
        if let Some(i) = ids::HOTKEY.iter().position(|h| *h == id) {
            if code == EN_CHANGE {
                self.hotkey_typed(i);
            }
            return;
        }
        if let Some(i) = ids::HOTKEY_DEFAULT.iter().position(|h| *h == id) {
            if code == BN_CLICKED {
                self.ui.hotkey_input[i] = None;
                self.set_setting("hotkeys", HOTKEYS[i].0, None, Some(ids::HOTKEY_STATUS[i]));
            }
            return;
        }
        match (id, code) {
            (ids::CAMERA, CBN_SELCHANGE) => {
                let c = camera_choices(&self.ui.cameras, &cfg.camera.device);
                if let Some(v) = self.combo(id).and_then(|i| c.values.get(i)) {
                    self.set_setting("camera", "device", Some(v.clone()), None);
                }
            }
            (ids::CAMERA_TEST, BN_CLICKED) => self.start_camera_test(),
            (ids::MONITOR, CBN_SELCHANGE) => {
                let c = monitor_choices(&self.ui.monitors, cfg.overlay.monitor);
                if let Some(v) = self.combo(id).and_then(|i| c.values.get(i)) {
                    self.set_setting("overlay", "monitor", Some(v.clone()), None);
                }
            }
            (ids::COLORMAP, CBN_SELCHANGE) => self.choice_changed(id, "overlay", "colormap"),
            (ids::TRACKER, CBN_SELCHANGE) => self.choice_changed(id, "tracking", "engine"),
            (ids::POSTURE, CBN_SELCHANGE) => self.choice_changed(id, "tracking", "posture_model"),
            (ids::CAL_POINTS, CBN_SELCHANGE) => self.choice_changed(id, "calibration", "points"),
            (ids::RING, BN_CLICKED) => {
                let on = self.checked(id);
                self.set_setting("overlay", "show_gaze_ring", Some(on.to_string()), None);
            }
            (ids::HEATMAP_ON, BN_CLICKED) => {
                if self.checked(id) != self.heat_enabled {
                    self.toggle_heatmap();
                }
            }
            (ids::PREVIEW_ON, BN_CLICKED) => {
                if self.checked(id) != self.preview_enabled {
                    self.toggle_preview();
                }
            }
            (ids::CAL_START, BN_CLICKED) => {
                self.toggle_calibration();
                self.refresh_settings();
            }
            (ids::CAL_RECENTER, BN_CLICKED) => {
                self.start_touch_up();
                self.refresh_settings();
            }
            (ids::CAL_RESET, BN_CLICKED) => {
                self.ui.confirm_reset = true;
                self.refresh_settings();
                if let Some(w) = &self.ui.window {
                    w.focus(ids::CAL_CONFIRM_NO);
                }
            }
            (ids::CAL_CONFIRM_YES, BN_CLICKED) => {
                self.ui.confirm_reset = false;
                self.reset_calibration();
                self.last_calibration = None;
                self.refresh_settings();
                if let Some(w) = &self.ui.window {
                    w.focus(ids::CAL_RESET);
                }
            }
            (ids::CAL_CONFIRM_NO, BN_CLICKED) => {
                self.ui.confirm_reset = false;
                self.refresh_settings();
                if let Some(w) = &self.ui.window {
                    w.focus(ids::CAL_RESET);
                }
            }
            (ids::REC_MODE, CBN_SELCHANGE) => {
                let mode = match self.combo(id) {
                    Some(1) => RecordingMode::Session,
                    Some(2) => RecordingMode::EveryFrame,
                    _ => RecordingMode::Off,
                };
                let folder = self.recording_folder();
                for (key, value) in recording_settings(mode, &folder) {
                    if !self.set_setting("debug", key, value, Some(ids::REC_STATUS)) {
                        break;
                    }
                }
            }
            (ids::REC_BROWSE, BN_CLICKED) => self.start_folder_pick(),
            (ids::REC_OPEN, BN_CLICKED) => shell::open_folder(&self.recording_folder()),
            (ids::REC_CAP, EN_KILLFOCUS) => self.apply_cap(),
            (ids::DEMO, BN_CLICKED) => {
                let on = self.checked(id);
                let actions = self.settings.set_demo(on);
                tracing::info!("demo mode {} from the settings window", if on { "on" } else { "off" });
                self.apply_settings_actions(&actions);
                // At once: nothing to debounce.
                if self.ui.restart_at.take().is_some() {
                    self.restart_backend(if on { "demo mode" } else { "the camera (demo mode off)" });
                }
            }
            (ids::ADV_SET, BN_CLICKED) => self.apply_advanced(),
            (ids::ADV_RESET, BN_CLICKED) => {
                if let Some(k) = self.ui.adv_row.and_then(|r| KEYS.get(r)) {
                    self.set_setting(k.section, k.key, None, Some(ids::ADV_STATUS));
                    if let Some(w) = &mut self.ui.window {
                        w.forget_text(ids::ADV_VALUE);
                        let v = self.settings.value(k.section, k.key);
                        w.set_text(ids::ADV_VALUE, &v);
                    }
                }
            }
            (ids::ABOUT_LOG, BN_CLICKED) => {
                let dir = self.log_path.as_ref().and_then(|p| p.parent().map(std::path::Path::to_path_buf)).unwrap_or_else(crate::config::app_data_dir);
                shell::open_folder(&dir);
            }
            (ids::ABOUT_CONFIG, BN_CLICKED) => {
                if let Some(dir) = self.config_path.parent() {
                    shell::open_folder(dir);
                }
            }
            (IDOK, _) => match self.ui.window.as_ref().and_then(SettingsWindow::focused) {
                Some(ids::ADV_VALUE) => self.apply_advanced(),
                Some(ids::REC_CAP) => self.apply_cap(),
                _ => {}
            },
            _ => {}
        }
    }

    /// A hotkey box changed: a usable combination is set (and registered) at once; otherwise
    /// the box goes back to the setting and its status line says why.
    fn hotkey_typed(&mut self, i: usize) {
        let code = self.ui.window.as_ref().map_or(0, |w| w.hotkey(ids::HOTKEY[i]));
        if code & 0xFF == 0 {
            // Only modifiers so far (or cleared): wait for the key.
            return;
        }
        let (key, _) = HOTKEYS[i];
        match hotkey_text(code) {
            Ok(text) => {
                self.ui.hotkey_input[i] = None;
                self.set_setting("hotkeys", key, Some(text), Some(ids::HOTKEY_STATUS[i]));
            }
            Err(e) => {
                self.ui.hotkey_input[i] = Some(e);
                self.refresh_settings();
            }
        }
    }

    fn choice_changed(&mut self, id: u16, section: &str, key: &str) {
        let Some(spec) = key_spec(section, key) else { return };
        let c = key_choices(spec, &[], &self.settings.value(section, key));
        if let Some(v) = self.combo(id).and_then(|i| c.values.get(i)) {
            self.set_setting(section, key, Some(v.clone()), None);
        }
    }

    fn apply_advanced(&mut self) {
        let Some(k) = self.ui.adv_row.and_then(|r| KEYS.get(r)) else {
            self.ui.adv_status = "Select a setting in the list first.".into();
            self.ui.adv_error = true;
            self.refresh_settings();
            return;
        };
        let typed = self.ui.window.as_ref().map(|w| w.text(ids::ADV_VALUE)).unwrap_or_default();
        if typed.trim().is_empty() {
            self.ui.adv_status = "Type a value, or use Reset to default.".into();
            self.ui.adv_error = true;
            self.refresh_settings();
            return;
        }
        let value = value_from_input(k, &typed);
        if self.set_setting(k.section, k.key, Some(value), Some(ids::ADV_STATUS))
            && let Some(w) = &mut self.ui.window
        {
            w.forget_text(ids::ADV_VALUE);
            let v = self.settings.value(k.section, k.key);
            w.set_text(ids::ADV_VALUE, &v);
        }
    }

    fn apply_cap(&mut self) {
        let text = self.ui.window.as_ref().map(|w| w.text(ids::REC_CAP)).unwrap_or_default();
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let (mode, _) = recording_mode(self.settings.config());
        let key = recording_cap_key(mode);
        if self.settings.value("debug", key) != text {
            self.set_setting("debug", key, Some(text.to_string()), Some(ids::REC_STATUS));
        }
    }

    /// The folder in force, else the one chosen while recording was off, else the default.
    fn recording_folder(&self) -> PathBuf {
        recording_mode(self.settings.config()).1.or_else(|| self.ui.rec_folder.clone()).unwrap_or_else(default_recording_folder)
    }

    fn start_folder_pick(&mut self) {
        if self.ui.folder_pick.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let initial = self.recording_folder();
        let waker = self.waker.clone();
        let spawned = std::thread::Builder::new().name("folder-picker".into()).spawn(move || {
            let picked = shell::pick_folder("Folder for gaze-overlay recordings", Some(&initial));
            let _ = tx.send(picked);
            waker.wake();
        });
        match spawned {
            Ok(_) => {
                self.ui.folder_pick = Some(rx);
                if let Some(w) = &self.ui.window {
                    w.enable(ids::REC_BROWSE, false);
                }
            }
            Err(e) => tracing::warn!("could not start the folder picker: {e}"),
        }
    }

    fn poll_folder_pick(&mut self) {
        let Some(rx) = &self.ui.folder_pick else { return };
        let picked = match rx.try_recv() {
            Ok(p) => p,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => None,
        };
        self.ui.folder_pick = None;
        if let Some(w) = &self.ui.window {
            w.enable(ids::REC_BROWSE, true);
        }
        let Some(dir) = picked else { return };
        let (mode, _) = recording_mode(self.settings.config());
        if mode == RecordingMode::Off {
            self.ui.rec_folder = Some(dir);
            self.refresh_settings();
        } else {
            for (key, value) in recording_settings(mode, &dir) {
                if !self.set_setting("debug", key, value, Some(ids::REC_STATUS)) {
                    break;
                }
            }
        }
    }

    /// "Test camera": the backend stops (the camera is free), the test runs on its own thread,
    /// then the backend starts again.
    fn start_camera_test(&mut self) {
        if self.ui.camera_test.is_some() {
            return;
        }
        if self.calibration.is_some() {
            self.cancel_calibration();
        }
        self.pending_calibration = None;
        tracing::info!("camera test from the settings window: stopping tracking while it runs");
        self.shutdown_backend();
        self.backend = Box::new(crate::backend::UnavailableBackend::new("Camera test running"));
        self.backend_shut_down = false;
        self.active_sent = None;
        let job = self.integration.camera_test_job(self.settings.config());
        let (tx, rx) = std::sync::mpsc::channel();
        let waker = self.waker.clone();
        let spawned = std::thread::Builder::new().name("camera-test".into()).spawn(move || {
            let _ = tx.send(job());
            waker.wake();
        });
        match spawned {
            Ok(_) => {
                self.ui.camera_test = Some(rx);
                self.ui.camera_test_text = "Testing the camera (a few seconds)…".into();
            }
            Err(e) => {
                self.ui.camera_test_text = format!("Could not start the test: {e}");
                self.restart_backend("the end of the camera test");
            }
        }
        self.refresh_settings();
    }

    fn poll_camera_test(&mut self) {
        let Some(rx) = &self.ui.camera_test else { return };
        let result = match rx.try_recv() {
            Ok(r) => r,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err("The camera test stopped unexpectedly (see the log).".into()),
        };
        self.ui.camera_test = None;
        self.ui.camera_test_text = match result {
            Ok(s) => s,
            Err(e) => e,
        };
        self.ui.restart_at = None;
        self.restart_backend("the end of the camera test");
        self.list_cameras();
    }

    /// Fills every control from the model and the running app (only what changed is written).
    pub(super) fn refresh_settings(&mut self) {
        if self.ui.window.is_none() {
            return;
        }
        if self.ui.monitors_stale {
            self.ui.monitors_stale = false;
            self.ui.monitors = monitor::enumerate_monitors()
                .iter()
                .map(|m| format!("{}x{}, {}%{}", m.rect.width(), m.rect.height(), (m.dpi * 100 + 48) / 96, if m.primary { ", primary" } else { "" }))
                .collect();
        }
        let rec_folder = self.recording_folder();
        let view = crate::settings_view::build(&crate::settings_view::ViewInputs {
            model: &self.settings,
            info: &self.ui.last_info,
            status: self.status.describe(),
            cameras: &self.ui.cameras,
            monitors: &self.ui.monitors,
            calibrating: self.calibration.is_some() || self.pending_calibration.is_some(),
            last_calibration: self.last_calibration.as_ref(),
            camera_test_running: self.ui.camera_test.is_some(),
            camera_test_text: &self.ui.camera_test_text,
            rec_folder,
            rec_status: &self.ui.rec_status,
            confirm_reset: self.ui.confirm_reset,
            adv_row: self.ui.adv_row,
            adv_status: &self.ui.adv_status,
            adv_error: self.ui.adv_error,
            hotkey_errors: &self.ui.hotkey_errors,
            hotkey_input: &self.ui.hotkey_input,
            hotkeys_suspended: self.ui.hotkeys_suspended,
            heat_enabled: self.heat_enabled,
            preview_enabled: self.preview_enabled,
            config_path: &self.config_path,
            log_path: self.log_path.as_deref(),
            data_dir: crate::config::app_data_dir(),
        });
        if let Some(w) = self.ui.window.as_mut() {
            view.apply(w);
        }
    }
}
