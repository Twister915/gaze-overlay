//! The settings window's presenter: fills the controls from the [`SettingsModel`] and the
//! running app, turns what the user did into model changes, and carries out the resulting
//! [`Action`]s on the app (live where possible; a backend restart for the camera, the tracker,
//! recording and demo mode). Writes to `config.toml` are debounced (a slider drag is one write).

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};

use super::App;
use crate::backend::{BackendInfo, BackendStatus, LiveTuning};
use crate::config::{CALIBRATION_POINTS, COLORMAPS, KEYS, key_spec};
use crate::config_edit::write_edits;
use crate::platform::settings_window::{SettingsWindow, UiEvent};
use crate::platform::{monitor, shell};
use crate::settings_layout::{Page, ids};
use crate::settings_model::{
    Action, HOTKEYS, RecordingMode, SliderScale, applies_column, calibration_state_text, camera_choices, default_recording_folder, float_text,
    hotkey_text, hotkey_to_control, key_choices, key_help, monitor_choices, recording_cap_key, recording_mode, recording_settings, slider_label,
    value_from_input,
};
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

/// The sliders: control, value text, key.
const SLIDERS: [(u16, u16, &str, &str); 6] = [
    (ids::OPACITY, ids::OPACITY_VALUE, "overlay", "opacity"),
    (ids::DECAY, ids::DECAY_VALUE, "heatmap", "decay_seconds"),
    (ids::DIMMING, ids::DIMMING_VALUE, "heatmap", "uncertainty_dimming"),
    (ids::BLOB, ids::BLOB_VALUE, "tracking", "covariance_scale"),
    (ids::SMOOTHING, ids::SMOOTHING_VALUE, "tracking", "smoothing"),
    (ids::CONFIDENCE, ids::CONFIDENCE_VALUE, "tracking", "min_confidence"),
];

const TRACKER_LABELS: [&str; 3] = ["Automatic (the landmark model when it loads)", "Landmark model", "Classical"];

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
    /// Registration failures and input errors per hotkey.
    pub(super) hotkey_errors: [Option<String>; 4],
    hotkey_input: [Option<String>; 4],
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
                    (Some(ids::ADV_STATUS), _) => self.ui.adv_status = e,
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
            self.refresh_settings();
            return;
        };
        let typed = self.ui.window.as_ref().map(|w| w.text(ids::ADV_VALUE)).unwrap_or_default();
        if typed.trim().is_empty() {
            self.ui.adv_status = "Type a value, or use Reset to default.".into();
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
        let cfg = self.settings.config().clone();
        let demo = self.settings.demo();
        let info = self.ui.last_info.clone();
        let calibrating = self.calibration.is_some() || self.pending_calibration.is_some();
        let status = self.status.describe();
        let ui = &self.ui;
        // Texts computed first (borrowing self), then written.
        let camera_in_use = if demo {
            "Demo mode is on: no camera in use (see the Demo mode tab).".to_string()
        } else if ui.camera_test.is_some() {
            "Tracking is paused while the camera test runs.".to_string()
        } else {
            match (&info.camera, &info.mode) {
                (Some(name), Some(mode)) => {
                    let fps = info.fps.map_or_else(|| "rate not measured yet".to_string(), |f| format!("measured {f:.1} fps"));
                    format!("In use: {name}\r\n{mode}, {fps}")
                }
                _ => format!("Not open: {status}"),
            }
        };
        let tracker_in_use = match (&info.tracker, &info.tracker_note) {
            (_, _) if demo => "Demo mode: no eye tracker runs.".to_string(),
            (Some(t), Some(note)) => format!("In use: {t}\r\n{note}"),
            (Some(t), None) => format!("In use: {t}"),
            (None, _) => format!("Starting ({status})"),
        };
        let cal_state = if demo {
            "Demo mode: calibration is simulated (follow the dots with the mouse).".to_string()
        } else {
            calibration_state_text(&info, self.last_calibration.as_ref())
        };
        let cal_start = if calibrating {
            "&Cancel calibration"
        } else if info.keeps_runs && info.calibrated == Some(true) {
            "&Add another run"
        } else {
            "&Calibrate"
        };
        let tracker_name = info.tracker.clone().unwrap_or_else(|| "current".into());
        let guidance = if info.keeps_runs {
            "Calibrating again adds a run: the result gets steadier with every run. Moved the camera, the screen or where you sit? \
             Reset the calibration first, then calibrate: runs from an old setup make the result worse. Each tracker keeps its own calibration."
        } else {
            "Calibrating again replaces the calibration. Moved the camera, the screen or where you sit? Calibrate again. \
             Each tracker keeps its own calibration."
        };
        let (rec_mode, _) = recording_mode(&cfg);
        let rec_folder = self.recording_folder();
        let cap_key = recording_cap_key(rec_mode);
        let rec_status = if !ui.rec_status.is_empty() {
            ui.rec_status.clone()
        } else if self.settings.override_of("debug", "record_dir").is_some() || self.settings.override_of("debug", "record_raw_dir").is_some() {
            "Recording was switched on by the command line for this session; choosing here replaces that.".into()
        } else {
            String::new()
        };
        let hotkey_status: Vec<String> = (0..4)
            .map(|i| {
                let h = [cfg.hotkeys.calibrate, cfg.hotkeys.toggle_heatmap, cfg.hotkeys.toggle_preview, cfg.hotkeys.quit][i];
                if let Some(e) = &ui.hotkey_input[i] {
                    e.clone()
                } else if let Some(e) = &ui.hotkey_errors[i] {
                    format!("{h} is taken by another app: {}", e.trim_end_matches('.'))
                } else if hotkey_to_control(h).is_none() {
                    format!("{h} (with the Windows key; set in config.toml)")
                } else {
                    String::new()
                }
            })
            .collect();
        let rows: Vec<[String; 4]> = KEYS
            .iter()
            .map(|k| {
                let mut v = self.settings.value(k.section, k.key);
                if self.settings.override_of(k.section, k.key).is_some() {
                    v.push_str(" (command line)");
                }
                [k.name(), v, self.settings.default_value(k.section, k.key), applies_column(k)]
            })
            .collect();
        let adv_help = match ui.adv_row.and_then(|r| KEYS.get(r)) {
            Some(k) => key_help(k),
            None => "Every setting of config.toml. Select one to see what it does, change it below, or put it back to its default.".into(),
        };
        let about = format!(
            "gaze-overlay {}\r\nMemory allocator: {}\r\nSettings file: {}\r\nLog file: {}\r\nCalibrations: {}\r\n\r\n\
             Everything here is also in the settings file, and the command line has options for developers (see the README).",
            env!("CARGO_PKG_VERSION"),
            crate::allocator_name(),
            self.config_path.display(),
            self.log_path.as_ref().map_or_else(|| "none (logging to the console)".to_string(), |p| p.display().to_string()),
            crate::config::app_data_dir().display(),
        );
        let camera = camera_choices(&ui.cameras, &cfg.camera.device);
        let monitor_c = monitor_choices(&ui.monitors, cfg.overlay.monitor);
        let colormap_labels: Vec<&str> = vec!["Inferno", "Viridis", "Glow"];
        debug_assert_eq!(colormap_labels.len(), COLORMAPS.len());
        let colormap = key_spec("overlay", "colormap").map(|s| key_choices(s, &colormap_labels, &self.settings.value("overlay", "colormap")));
        let tracker = key_spec("tracking", "engine").map(|s| key_choices(s, &TRACKER_LABELS, &self.settings.value("tracking", "engine")));
        let point_labels: Vec<String> = CALIBRATION_POINTS.iter().map(|n| format!("{n} dots")).collect();
        let point_refs: Vec<&str> = point_labels.iter().map(String::as_str).collect();
        let points = key_spec("calibration", "points").map(|s| key_choices(s, &point_refs, &self.settings.value("calibration", "points")));
        let rec_labels = vec![
            "Off".to_string(),
            format!("Session data: tracking data and 1 frame in {}", cfg.debug.record_frame_every.max(1)),
            "Every frame of each calibration run (about 2.8 GB a run)".to_string(),
        ];
        let sliders: Vec<(u16, u16, u32, String)> = SLIDERS
            .iter()
            .filter_map(|&(id, value_id, section, key)| {
                let scale = SliderScale::for_key(key_spec(section, key)?)?;
                let v: f32 = self.settings.value(section, key).parse().ok()?;
                Some((id, value_id, scale.to_pos(v), slider_label(key, v)))
            })
            .collect();
        let heat = self.heat_enabled;
        let preview = self.preview_enabled;
        let camera_test_running = ui.camera_test.is_some();
        let camera_test_text = ui.camera_test_text.clone();
        let confirm = ui.confirm_reset;
        let adv_status = ui.adv_status.clone();
        let codes: Vec<u16> = [cfg.hotkeys.calibrate, cfg.hotkeys.toggle_heatmap, cfg.hotkeys.toggle_preview, cfg.hotkeys.quit]
            .iter()
            .map(|h| hotkey_to_control(*h).unwrap_or(0))
            .collect();
        let suspended = ui.hotkeys_suspended;
        let cap = self.settings.value("debug", cap_key);

        let Some(w) = self.ui.window.as_mut() else { return };
        // Camera.
        w.set_combo(ids::CAMERA, &camera.labels, camera.selected);
        w.enable(ids::CAMERA, !demo);
        w.set_text(ids::CAMERA_IN_USE, &camera_in_use);
        w.enable(ids::CAMERA_TEST, !camera_test_running && !demo);
        w.set_text(ids::CAMERA_TEST_RESULT, &camera_test_text);
        w.set_text(
            ids::CAMERA_NOTE,
            "Changing the camera restarts tracking. The camera runs in automatic mode: its highest resolution up to 1920x1080, at 30 fps. \
             The test stops tracking for a few seconds.",
        );
        // Display.
        w.set_combo(ids::MONITOR, &monitor_c.labels, monitor_c.selected);
        if let Some(c) = &colormap {
            w.set_combo(ids::COLORMAP, &c.labels, c.selected);
        }
        for (id, value_id, pos, label) in &sliders {
            w.set_slider(*id, *pos);
            w.set_text(*value_id, label);
        }
        w.set_check(ids::RING, cfg.overlay.show_gaze_ring);
        w.set_check(ids::HEATMAP_ON, heat);
        w.set_check(ids::PREVIEW_ON, preview);
        w.set_text(
            ids::DISPLAY_NOTE,
            "Changes show at once. \"Show the heatmap\" and \"Show the camera preview\" are for this session, like their hotkeys and \
             tray items; everything else is saved. Dim uncertain estimates: 0 = an uncertain estimate is only drawn wider; 1 = also fainter.",
        );
        // Tracking.
        if let Some(c) = &tracker {
            w.set_combo(ids::TRACKER, &c.labels, c.selected);
        }
        w.set_text(ids::TRACKER_IN_USE, &tracker_in_use);
        w.set_text(
            ids::TRACKING_NOTE,
            "Changing the tracker restarts tracking; each tracker keeps its own calibration. Smoothing: more is steadier but lags. \
             Minimum confidence: estimates below it are not drawn. Both apply at once.",
        );
        // Calibration.
        w.set_text(ids::CAL_STATE, &cal_state);
        w.set_text(ids::CAL_START, cal_start);
        w.set_text(
            ids::CAL_CONFIRM_TEXT,
            &format!("Forget the calibration and every calibration run of the {tracker_name} tracker? This cannot be undone."),
        );
        w.set_visible(ids::CAL_CONFIRM_TEXT, confirm);
        w.set_visible(ids::CAL_CONFIRM_YES, confirm);
        w.set_visible(ids::CAL_CONFIRM_NO, confirm);
        w.enable(ids::CAL_RESET, !confirm);
        if let Some(c) = &points {
            w.set_combo(ids::CAL_POINTS, &c.labels, c.selected);
        }
        w.set_text(ids::CAL_GUIDANCE, guidance);
        // Hotkeys.
        for i in 0..4 {
            // The setting in force, except in the box being typed into (a refused combination
            // stays there, the status says why).
            if w.focused() != Some(ids::HOTKEY[i]) {
                w.set_hotkey(ids::HOTKEY[i], codes[i]);
            }
            w.set_text(ids::HOTKEY_STATUS[i], &hotkey_status[i]);
        }
        w.set_text(
            ids::HOTKEY_NOTE,
            if suspended {
                "Click a box and press the new combination (Ctrl, Alt or Shift with a key); it applies at once. \"Default\" puts one \
                 back. The hotkeys are paused while this page is in front, so pressing one here does not trigger it."
            } else {
                "Click a box and press the new combination (Ctrl, Alt or Shift with a key); it applies at once. \"Default\" puts one \
                 back. The hotkeys pause while this page is in front, so pressing one here does not trigger it."
            },
        );
        // Recording.
        let rec_index = match rec_mode {
            RecordingMode::Off => 0,
            RecordingMode::Session => 1,
            RecordingMode::EveryFrame => 2,
        };
        w.set_combo(ids::REC_MODE, &rec_labels, rec_index);
        w.set_text(ids::REC_FOLDER, &rec_folder.display().to_string());
        if w.focused() != Some(ids::REC_CAP) {
            w.set_text(ids::REC_CAP, &cap);
        }
        w.set_text(ids::REC_STATUS, &rec_status);
        w.set_text(
            ids::REC_PRIVACY,
            "Privacy: recordings contain images from your webcam (your face) and where you looked. They stay on this PC, in the folder \
             above; nothing is uploaded. Delete the folder to remove them. Recording is for diagnosing tracking problems; changing it \
             restarts tracking. The size cap applies to the selected kind of recording.",
        );
        // Demo mode.
        w.set_check(ids::DEMO, demo);
        w.set_text(
            ids::DEMO_NOTE,
            "Try the overlay without a camera: the gaze point follows the mouse. This is for this session only (the next start uses the \
             camera again; start with --simulate to begin in demo mode). Switching restarts tracking.",
        );
        // Advanced.
        w.set_rows(rows);
        w.set_text(ids::ADV_HELP, &adv_help);
        w.set_text(ids::ADV_STATUS, &adv_status);
        // About.
        w.set_text(ids::ABOUT_TEXT, &about);
    }
}
