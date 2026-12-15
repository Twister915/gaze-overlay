//! Everything the settings window shows, computed from the settings model and the running
//! app's state ([`ViewInputs`]) into plain texts and choices ([`SettingsView`]), then written to
//! the window by [`SettingsView::apply`] (only what changed reaches the controls). Keeping the
//! texts out of the presenter lets them be tested, and lets the snapshot test fill a hidden
//! window with a representative state.

use std::path::{Path, PathBuf};

use crate::backend::{BackendInfo, CalibrationSummary};
use crate::config::{CALIBRATION_POINTS, COLORMAPS, KEYS, key_spec};
use crate::settings_layout::ids;
use crate::settings_model::{
    HOTKEY_COUNT, RecordingMode, SettingsModel, SliderScale, applies_column, calibration_state_text, camera_choices, configured_hotkeys, hotkey_to_control,
    key_choices, tracker_name,
    key_help, monitor_choices, recording_cap_key, recording_mode, slider_label,
};

/// The sliders: control, value text, key.
pub const SLIDERS: [(u16, u16, &str, &str); 7] = [
    (ids::OPACITY, ids::OPACITY_VALUE, "overlay", "opacity"),
    (ids::DECAY, ids::DECAY_VALUE, "heatmap", "decay_seconds"),
    (ids::DIMMING, ids::DIMMING_VALUE, "heatmap", "uncertainty_dimming"),
    (ids::BLOB, ids::BLOB_VALUE, "tracking", "covariance_scale"),
    (ids::SMOOTHING, ids::SMOOTHING_VALUE, "tracking", "smoothing"),
    (ids::CONFIDENCE, ids::CONFIDENCE_VALUE, "tracking", "min_confidence"),
    (ids::CAL_HEAD, ids::CAL_HEAD_VALUE, "calibration", "head_movement_seconds"),
];

/// The tracker drop-down's entries, in [`crate::config::ENGINES`] order.
pub const TRACKER_LABELS: [&str; 3] = ["Automatic (the landmark model when it loads)", "Landmark model", "Classical"];

/// The head movement drop-down's entries, in [`crate::config::POSTURE_MODELS`] order.
pub const POSTURE_LABELS: [&str; 2] = ["Steadier (recommended)", "Sharper when sitting still"];

/// What the view is computed from.
pub struct ViewInputs<'a> {
    /// The settings.
    pub model: &'a SettingsModel,
    /// What the backend reports (camera, tracker, calibration).
    pub info: &'a BackendInfo,
    /// The backend's status, described (when the camera is not open).
    pub status: String,
    /// Camera names from the last listing.
    pub cameras: &'a [String],
    /// Monitor descriptions, by index.
    pub monitors: &'a [String],
    /// A calibration is running or waiting to be saved.
    pub calibrating: bool,
    /// The last calibration of this session.
    pub last_calibration: Option<&'a CalibrationSummary>,
    /// The camera test is running.
    pub camera_test_running: bool,
    /// The camera test's result (or progress).
    pub camera_test_text: &'a str,
    /// The recording folder shown.
    pub rec_folder: PathBuf,
    /// The Recording page's status line (an error, usually empty).
    pub rec_status: &'a str,
    /// The reset confirmation is showing.
    pub confirm_reset: bool,
    /// The Advanced row selected.
    pub adv_row: Option<usize>,
    /// The Advanced page's status line.
    pub adv_status: &'a str,
    /// That line reports a problem (a refused value).
    pub adv_error: bool,
    /// Registration failures, per hotkey.
    pub hotkey_errors: &'a [Option<String>; HOTKEY_COUNT],
    /// Refused input, per hotkey.
    pub hotkey_input: &'a [Option<String>; HOTKEY_COUNT],
    /// The hotkeys are paused (the Hotkeys page is in front).
    pub hotkeys_suspended: bool,
    /// The heatmap is shown (session switch).
    pub heat_enabled: bool,
    /// The camera preview is shown (session switch).
    pub preview_enabled: bool,
    /// `config.toml`.
    pub config_path: &'a Path,
    /// The log file, if logging to one.
    pub log_path: Option<&'a Path>,
    /// Where calibrations are kept.
    pub data_dir: PathBuf,
}

/// A drop-down's entries and selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Combo {
    /// Entries.
    pub labels: Vec<String>,
    /// Selected entry.
    pub selected: usize,
}

/// Everything the window shows.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingsView {
    /// Demo mode is on.
    pub demo: bool,
    /// Camera drop-down.
    pub camera: Combo,
    /// Camera in use.
    pub camera_in_use: String,
    /// The test may start.
    pub camera_test_enabled: bool,
    /// The test's result.
    pub camera_test_text: String,
    /// Camera page note.
    pub camera_note: &'static str,
    /// Monitor drop-down.
    pub monitor: Combo,
    /// Colour map drop-down.
    pub colormap: Option<Combo>,
    /// Sliders: control, value control, position, value text.
    pub sliders: Vec<(u16, u16, u32, String)>,
    /// Gaze ring.
    pub ring: bool,
    /// Heatmap shown.
    pub heat: bool,
    /// Preview shown.
    pub preview: bool,
    /// Display page note.
    pub display_note: &'static str,
    /// Tracker drop-down.
    pub tracker: Option<Combo>,
    /// Tracker in use.
    pub tracker_in_use: String,
    /// Head movement (posture model) drop-down.
    pub posture: Option<Combo>,
    /// Tracking page note.
    pub tracking_note: &'static str,
    /// Calibration state.
    pub cal_state: String,
    /// The calibrate button's text.
    pub cal_start: &'static str,
    /// A quick re-centre may start.
    pub cal_recenter: bool,
    /// The reset question.
    pub cal_confirm: String,
    /// The reset question shows.
    pub confirm_reset: bool,
    /// Dots drop-down.
    pub points: Option<Combo>,
    /// Calibration guidance.
    pub cal_guidance: &'static str,
    /// Hotkey control codes.
    pub hotkey_codes: [u16; HOTKEY_COUNT],
    /// Hotkey status lines.
    pub hotkey_status: [String; HOTKEY_COUNT],
    /// Hotkeys page note.
    pub hotkey_note: &'static str,
    /// The hotkey status lines that report a problem.
    pub hotkey_error: [bool; HOTKEY_COUNT],
    /// The recording status line reports a problem.
    pub rec_error: bool,
    /// The Advanced status line reports a problem.
    pub adv_error: bool,
    /// What a calibration is.
    pub cal_intro: &'static str,
    /// Recording drop-down.
    pub rec_mode: Combo,
    /// Recording folder.
    pub rec_folder: String,
    /// Size cap.
    pub rec_cap: String,
    /// Recording status line.
    pub rec_status: String,
    /// Privacy note.
    pub rec_privacy: &'static str,
    /// Demo page note.
    pub demo_note: &'static str,
    /// Advanced table rows: key, value, default, applies.
    pub rows: Vec<[String; 4]>,
    /// Advanced help.
    pub adv_help: String,
    /// Advanced status line.
    pub adv_status: String,
    /// About text.
    pub about: String,
}

/// The Hotkeys page's line for a combination Windows refused (`error` is its message).
pub fn hotkey_error_text(key: &str, error: &str) -> String {
    if error.to_ascii_lowercase().contains("already registered") {
        format!("{key} is already used by another app: choose another combination.")
    } else {
        format!("{key} could not be set up ({}): choose another combination.", error.trim_end_matches('.'))
    }
}

/// Computes the view.
pub fn build(inp: &ViewInputs<'_>) -> SettingsView {
    let m = inp.model;
    let cfg = m.config();
    let demo = m.demo();
    let info = inp.info;
    let status = &inp.status;
    let camera_in_use = if demo {
        "Demo mode is on: no camera in use (see the Demo mode tab).".to_string()
    } else if inp.camera_test_running {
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
        (Some(t), Some(note)) => format!("In use: {}\r\n{note}", tracker_name(t)),
        (Some(t), None) => format!("In use: {}", tracker_name(t)),
        (None, _) => format!("Starting ({status})"),
    };
    let cal_state = if demo {
        "Demo mode: calibration is simulated (follow the dots with the mouse).".to_string()
    } else {
        calibration_state_text(info, inp.last_calibration)
    };
    let cal_start = if inp.calibrating {
        "&Cancel calibration"
    } else if info.keeps_runs && info.calibrated == Some(true) {
        "&Add another run"
    } else {
        "&Calibrate"
    };
    let tracker_label = info.tracker.as_deref().map_or_else(|| "current".to_string(), tracker_name);
    let cal_guidance = if info.keeps_runs {
        "Another run makes it steadier: the runs are combined, and the second run helps most (mainly up and down). \
         The last step of a run (looking at the centre dot while moving your head) teaches it your head movements; slide it \
         to off to skip it. Moved the camera a little? Quick re-centre (three dots) reduces the offset. Moved it a lot, or \
         sitting quite differently? Use Reset calibration first, then Calibrate: runs from the old set-up would make it worse."
    } else {
        "Calibrating again replaces this calibration. Moved the camera or the screen, or sitting quite differently? \
         Calibrate again."
    };
    let (rec, _) = recording_mode(cfg);
    let rec_error = !inp.rec_status.is_empty();
    let rec_status = if rec_error {
        inp.rec_status.to_string()
    } else if m.override_of("debug", "record_dir").is_some() || m.override_of("debug", "record_raw_dir").is_some() {
        "Recording was switched on by the command line for this session; choosing here replaces that.".into()
    } else {
        String::new()
    };
    let keys = configured_hotkeys(cfg);
    let hotkey_error: [bool; HOTKEY_COUNT] = std::array::from_fn(|i| inp.hotkey_input[i].is_some() || inp.hotkey_errors[i].is_some());
    let hotkey_status: [String; HOTKEY_COUNT] = std::array::from_fn(|i| {
        let h = keys[i];
        if let Some(e) = &inp.hotkey_input[i] {
            e.clone()
        } else if let Some(e) = &inp.hotkey_errors[i] {
            hotkey_error_text(&h.to_string(), e)
        } else if hotkey_to_control(h).is_none() {
            format!("{h} uses the Windows key, which this box cannot show; change it in the Advanced tab.")
        } else {
            String::new()
        }
    });
    let hotkey_codes: [u16; HOTKEY_COUNT] = std::array::from_fn(|i| hotkey_to_control(keys[i]).unwrap_or(0));
    let rows: Vec<[String; 4]> = KEYS
        .iter()
        .map(|k| {
            let mut v = m.value(k.section, k.key);
            if m.override_of(k.section, k.key).is_some() {
                v.push_str(" (command line)");
            }
            [k.name(), v, m.default_value(k.section, k.key), applies_column(k)]
        })
        .collect();
    let adv_help = match inp.adv_row.and_then(|r| KEYS.get(r)) {
        Some(k) => key_help(k),
        None => "Every setting of config.toml. Select one to see what it does, change it below, or put it back to its default.".into(),
    };
    let about = format!(
        "gaze-overlay {}\r\nMemory allocator: {}\r\nSettings file: {}\r\nLog file: {}\r\nCalibrations: {}\r\n\r\n\
         Everything here is also in the settings file, and the command line has options for developers (see the README).",
        env!("CARGO_PKG_VERSION"),
        crate::allocator_name(),
        inp.config_path.display(),
        inp.log_path.map_or_else(|| "none (logging to the console)".to_string(), |p| p.display().to_string()),
        inp.data_dir.display(),
    );
    let c = camera_choices(inp.cameras, &cfg.camera.device);
    let camera = Combo { labels: c.labels, selected: c.selected };
    let c = monitor_choices(inp.monitors, cfg.overlay.monitor);
    let monitor = Combo { labels: c.labels, selected: c.selected };
    let colormap_labels = ["Inferno", "Viridis", "Glow"];
    debug_assert_eq!(colormap_labels.len(), COLORMAPS.len());
    let choice = |section: &str, key: &str, labels: &[&str]| {
        key_spec(section, key).map(|s| {
            let c = key_choices(s, labels, &m.value(section, key));
            Combo { labels: c.labels, selected: c.selected }
        })
    };
    let colormap = choice("overlay", "colormap", &colormap_labels);
    let tracker = choice("tracking", "engine", &TRACKER_LABELS);
    let posture = choice("tracking", "posture_model", &POSTURE_LABELS);
    let point_labels: Vec<String> = CALIBRATION_POINTS.iter().map(|n| format!("{n} dots")).collect();
    let point_refs: Vec<&str> = point_labels.iter().map(String::as_str).collect();
    let points = choice("calibration", "points", &point_refs);
    let rec_mode = Combo {
        labels: vec![
            "Off".to_string(),
            format!("Session data: tracking data and 1 frame in {}", cfg.debug.record_frame_every.max(1)),
            "Every frame of each calibration run (about 2.8 GB a run)".to_string(),
        ],
        selected: match rec {
            RecordingMode::Off => 0,
            RecordingMode::Session => 1,
            RecordingMode::EveryFrame => 2,
        },
    };
    let sliders = SLIDERS
        .iter()
        .filter_map(|&(id, value_id, section, key)| {
            let scale = SliderScale::for_key(key_spec(section, key)?)?;
            let v: f32 = m.value(section, key).parse().ok()?;
            Some((id, value_id, scale.to_pos(v), slider_label(key, v)))
        })
        .collect();
    SettingsView {
        demo,
        camera,
        camera_in_use,
        camera_test_enabled: !inp.camera_test_running && !demo,
        camera_test_text: inp.camera_test_text.to_string(),
        camera_note: "Changing the camera restarts tracking. The camera runs in automatic mode: its highest resolution up to 1920x1080, \
                      at 30 fps. The test stops tracking for a few seconds.",
        monitor,
        colormap,
        sliders,
        ring: cfg.overlay.show_gaze_ring,
        heat: inp.heat_enabled,
        preview: inp.preview_enabled,
        display_note: "Changes show at once. When the tracker is unsure where you look, its spot is drawn bigger; \"Fade unsure \
                       spots\" also makes it fainter (0 = only bigger, 1 = much fainter). \"Show the heatmap\" and \"Show the camera \
                       preview\" last for this session, like their hotkeys; everything else is saved.",
        tracker,
        tracker_in_use,
        posture,
        tracking_note: "Changing the tracker restarts tracking, and each tracker needs its own calibration. Smoothing: more makes the \
                        spot steadier but slower to follow your eyes. Hide unsure estimates: moments when the tracker is less sure than \
                        this are not drawn. Head movement (landmark model): with \"Steadier\" the spot moves less when you lean back, \
                        sit lower or nod; \"Sharper\" is a little more precise while you sit as you did when calibrating. All apply at \
                        once; the calibration is recomputed from its saved runs.",
        cal_intro: "A calibration teaches the tracker where on the screen you are looking: for about a minute you follow a dot with \
                    your eyes, and at the end you keep looking at the centre dot while moving your head. It is kept for the next \
                    start. A quick re-centre (three dots, a few seconds) reduces an offset after the camera was nudged.",
        cal_state,
        cal_start,
        cal_recenter: !inp.calibrating && !demo && info.touch_up,
        cal_confirm: format!("Forget the calibration and every calibration run of the {tracker_label} tracker? This cannot be undone."),
        confirm_reset: inp.confirm_reset,
        points,
        cal_guidance,
        hotkey_codes,
        hotkey_status,
        hotkey_error,
        rec_error,
        adv_error: inp.adv_error,
        hotkey_note: if inp.hotkeys_suspended {
            "Click a box and press the new combination (Ctrl, Alt or Shift with a key); it applies at once. \"Default\" puts one back. \
             The hotkeys are paused while this page is in front, so pressing one here does not trigger it."
        } else {
            "Click a box and press the new combination (Ctrl, Alt or Shift with a key); it applies at once. \"Default\" puts one back. \
             The hotkeys pause while this page is in front, so pressing one here does not trigger it."
        },
        rec_mode,
        rec_folder: inp.rec_folder.display().to_string(),
        rec_cap: m.value("debug", recording_cap_key(rec)),
        rec_status,
        rec_privacy: "Privacy: recordings contain images from your webcam (your face) and where you looked. They stay on this PC, in the \
                      folder above; nothing is uploaded. Delete the folder to remove them. Recording is for diagnosing tracking problems; \
                      changing it restarts tracking. The size cap applies to the selected kind of recording.",
        demo_note: "Try the overlay without a camera: the gaze point follows the mouse. This is for this session only (the next start uses \
                    the camera again; start with --simulate to begin in demo mode). Switching restarts tracking.",
        rows,
        adv_help,
        adv_status: inp.adv_status.to_string(),
        about,
    }
}

#[cfg(windows)]
impl SettingsView {
    /// Writes the view to the window (only what changed).
    pub fn apply(&self, w: &mut crate::platform::settings_window::SettingsWindow) {
        // Camera.
        w.set_combo(ids::CAMERA, &self.camera.labels, self.camera.selected);
        w.enable(ids::CAMERA, !self.demo);
        w.set_text(ids::CAMERA_IN_USE, &self.camera_in_use);
        w.enable(ids::CAMERA_TEST, self.camera_test_enabled);
        w.set_text(ids::CAMERA_TEST_RESULT, &self.camera_test_text);
        w.set_text(ids::CAMERA_NOTE, self.camera_note);
        // Display.
        w.set_combo(ids::MONITOR, &self.monitor.labels, self.monitor.selected);
        if let Some(c) = &self.colormap {
            w.set_combo(ids::COLORMAP, &c.labels, c.selected);
        }
        for (id, value_id, pos, label) in &self.sliders {
            w.set_slider(*id, *pos);
            w.set_text(*value_id, label);
        }
        w.set_check(ids::RING, self.ring);
        w.set_check(ids::HEATMAP_ON, self.heat);
        w.set_check(ids::PREVIEW_ON, self.preview);
        w.set_text(ids::DISPLAY_NOTE, self.display_note);
        // Tracking.
        if let Some(c) = &self.tracker {
            w.set_combo(ids::TRACKER, &c.labels, c.selected);
        }
        w.set_text(ids::TRACKER_IN_USE, &self.tracker_in_use);
        if let Some(c) = &self.posture {
            w.set_combo(ids::POSTURE, &c.labels, c.selected);
        }
        w.set_text(ids::TRACKING_NOTE, self.tracking_note);
        // Calibration.
        w.set_text(ids::CAL_INTRO, self.cal_intro);
        w.set_text(ids::CAL_STATE, &self.cal_state);
        w.set_text(ids::CAL_START, self.cal_start);
        w.enable(ids::CAL_RECENTER, self.cal_recenter);
        w.set_text(ids::CAL_CONFIRM_TEXT, &self.cal_confirm);
        w.set_visible(ids::CAL_CONFIRM_TEXT, self.confirm_reset);
        w.set_visible(ids::CAL_CONFIRM_YES, self.confirm_reset);
        w.set_visible(ids::CAL_CONFIRM_NO, self.confirm_reset);
        w.enable(ids::CAL_RESET, !self.confirm_reset);
        if let Some(c) = &self.points {
            w.set_combo(ids::CAL_POINTS, &c.labels, c.selected);
        }
        w.set_text(ids::CAL_GUIDANCE, self.cal_guidance);
        // Hotkeys.
        for i in 0..HOTKEY_COUNT {
            // The setting in force, except in the box being typed into (a refused combination
            // stays there, the status says why).
            if w.focused() != Some(ids::HOTKEY[i]) {
                w.set_hotkey(ids::HOTKEY[i], self.hotkey_codes[i]);
            }
            w.set_text(ids::HOTKEY_STATUS[i], &self.hotkey_status[i]);
            w.set_error(ids::HOTKEY_STATUS[i], self.hotkey_error[i]);
        }
        w.set_text(ids::HOTKEY_NOTE, self.hotkey_note);
        // Recording.
        w.set_combo(ids::REC_MODE, &self.rec_mode.labels, self.rec_mode.selected);
        w.set_text(ids::REC_FOLDER, &self.rec_folder);
        if w.focused() != Some(ids::REC_CAP) {
            w.set_text(ids::REC_CAP, &self.rec_cap);
        }
        w.set_text(ids::REC_STATUS, &self.rec_status);
        w.set_error(ids::REC_STATUS, self.rec_error);
        w.set_text(ids::REC_PRIVACY, self.rec_privacy);
        // Demo mode.
        w.set_check(ids::DEMO, self.demo);
        w.set_text(ids::DEMO_NOTE, self.demo_note);
        // Advanced.
        w.set_rows(self.rows.clone());
        w.set_text(ids::ADV_HELP, &self.adv_help);
        w.set_text(ids::ADV_STATUS, &self.adv_status);
        w.set_error(ids::ADV_STATUS, self.adv_error);
        // About.
        w.set_text(ids::ABOUT_TEXT, &self.about);
    }
}
