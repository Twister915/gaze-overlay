//! The settings window's model, free of Win32 so it can be tested: the values in force, edits
//! with validation, the mapping from a change to what the running app must do ([`Action`]),
//! and the pure conversions the controls need (slider scales, hotkey-control codes, camera and
//! monitor lists, recording modes).
//!
//! Every edit goes through the same path as a hand edit of `config.toml`: the edit is applied to
//! the file text ([`crate::config_edit`]), the text is parsed by the config parser, and a new
//! warning means the value is refused (with the parser's message). So the window can never put
//! a value in force that the file would not give.

use std::path::{Path, PathBuf};

use crate::config::{
    Apply, Config, KEYS, KeyKind, KeySpec, TEMPLATE_MARKER, key_spec, parse_config, parse_config_with_notes, toml_string, value_text,
};
use crate::config_edit::{KeyEdit, apply_edits, apply_settings_edits};
use crate::hotkey::{Hotkey, Modifiers};

/// What the running app does after a settings change, in this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Action {
    /// Nothing but a redraw: the value is read every frame (or at the next calibration).
    Redraw,
    /// Upload the new colour map.
    SetColormap,
    /// Move the overlay to the configured monitor.
    MoveMonitor,
    /// Recreate the overlay window and renderer.
    RecreateRenderer,
    /// Re-register the global hotkeys.
    ReregisterHotkeys,
    /// Hand the running tracker its live-tunable values (smoothing, confidence, blob size,
    /// face detection rate, hotkey names in its messages).
    TuneBackend,
    /// Stop the gaze backend and start a new one from the new settings.
    RestartBackend,
    /// Write the pending edits to `config.toml`.
    WriteConfig,
}

/// The actions for going from `old` to `new` (without [`Action::WriteConfig`]): one per kind,
/// sorted. `demo`: the demo (mouse) backend runs, so `[simulate]` changes restart it.
pub fn actions_for(old: &Config, new: &Config, demo: bool) -> Vec<Action> {
    let mut out = Vec::new();
    for k in KEYS {
        if value_text(old, k.section, k.key) == value_text(new, k.section, k.key) {
            continue;
        }
        let actions: &[Action] = match k.apply {
            Apply::Live => &[Action::Redraw],
            Apply::Colormap => &[Action::SetColormap, Action::Redraw],
            Apply::Monitor => &[Action::MoveMonitor],
            Apply::Renderer => &[Action::RecreateRenderer],
            Apply::Hotkeys => &[Action::ReregisterHotkeys, Action::TuneBackend],
            Apply::Tuning => &[Action::TuneBackend],
            Apply::Backend => &[Action::RestartBackend],
            Apply::Demo if demo => &[Action::RestartBackend],
            Apply::Demo => &[],
        };
        out.extend_from_slice(actions);
    }
    out.sort();
    out.dedup();
    // A new renderer takes the colour map with it; a new backend takes every tuning value.
    if out.contains(&Action::RecreateRenderer) {
        out.retain(|a| *a != Action::SetColormap);
    }
    if out.contains(&Action::RestartBackend) {
        out.retain(|a| *a != Action::TuneBackend);
    }
    out
}

/// Parses `text` with the command-line `overrides` applied on top. A file that is not valid
/// TOML counts as empty (the app runs on defaults then); the error comes back too.
fn effective(text: &str, overrides: &[KeyEdit]) -> (Config, Vec<String>, Option<String>) {
    let (base, error) = match apply_edits(text, &[]) {
        Ok(_) => (text, None),
        Err(e) => ("", Some(e)),
    };
    let merged = apply_edits(base, overrides).unwrap_or_else(|_| base.to_string());
    match parse_config_with_notes(&merged) {
        Ok((c, w, _)) => (c, w, error),
        Err(e) => (Config::default(), Vec::new(), Some(e)),
    }
}

/// The settings in force, and edits not yet written to disk.
#[derive(Debug, Clone)]
pub struct SettingsModel {
    /// What `config.toml` held when last read or written.
    disk_text: String,
    /// `disk_text` with the pending edits.
    text: String,
    pending: Vec<KeyEdit>,
    /// Command-line settings (`--record`, `--record-raw`): in force, never written.
    overrides: Vec<KeyEdit>,
    demo: bool,
    config: Config,
    warnings: Vec<String>,
    /// Why the file cannot be edited (not valid TOML).
    file_error: Option<String>,
}

impl SettingsModel {
    /// From the text of `config.toml` (the template when it does not exist), the command-line
    /// overrides and whether demo mode (`--simulate`) is on.
    pub fn new(text: String, overrides: Vec<KeyEdit>, demo: bool) -> Self {
        let (config, warnings, file_error) = effective(&text, &overrides);
        Self { disk_text: text.clone(), text, pending: Vec::new(), overrides, demo, config, warnings, file_error }
    }

    /// The configuration in force.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Demo mode (gaze follows the mouse). Session only: not written to the file.
    pub fn demo(&self) -> bool {
        self.demo
    }

    /// Why the file cannot be edited, if it cannot.
    pub fn file_error(&self) -> Option<&str> {
        self.file_error.as_deref()
    }

    /// The text last read from or written to disk.
    pub fn disk_text(&self) -> &str {
        &self.disk_text
    }

    /// The value in force as TOML text.
    pub fn value(&self, section: &str, key: &str) -> String {
        value_text(&self.config, section, key).unwrap_or_default()
    }

    /// The default as TOML text.
    pub fn default_value(&self, section: &str, key: &str) -> String {
        value_text(&Config::default(), section, key).unwrap_or_default()
    }

    /// True if the value in force is the default.
    pub fn is_default(&self, section: &str, key: &str) -> bool {
        self.value(section, key) == self.default_value(section, key)
    }

    /// The command-line value in force for this key (not written to the file), if any.
    pub fn override_of(&self, section: &str, key: &str) -> Option<&str> {
        self.overrides.iter().find(|o| o.section == section && o.key == key).and_then(|o| o.value.as_deref())
    }

    /// Sets `section.key` to `value` (TOML text; `None` or the default itself = back to the
    /// default). On success the change is in force and pending for the file; returns what the
    /// app must do. On error (an invalid value, or a file that cannot be edited) nothing
    /// changes and the message says why, in the parser's words.
    pub fn set(&mut self, section: &str, key: &str, value: Option<String>) -> Result<Vec<Action>, String> {
        let spec = key_spec(section, key).ok_or_else(|| format!("unknown setting {section}.{key}"))?;
        if let Some(e) = &self.file_error {
            return Err(e.clone());
        }
        let default = self.default_value(section, key);
        let value = value.map(|v| v.trim().to_string()).filter(|v| *v != default);
        let edit = KeyEdit { section: spec.section.into(), key: spec.key.into(), value, default };
        let text = apply_settings_edits(&self.text, std::slice::from_ref(&edit))?;
        // A setting chosen here replaces the command line's.
        let overrides: Vec<KeyEdit> = self.overrides.iter().filter(|o| !(o.section == section && o.key == key)).cloned().collect();
        let (config, warnings, error) = effective(&text, &overrides);
        if let Some(e) = error {
            return Err(e);
        }
        if let Some(w) = warnings.iter().find(|w| !self.warnings.contains(w)) {
            return Err(w.clone());
        }
        // What the parser made of it is what was asked (e.g. `0.50` is `0.5`).
        let asked = match &edit.value {
            Some(v) => parse_config(&format!("{TEMPLATE_MARKER}\n[{section}]\n{key} = {v}\n"))
                .ok()
                .and_then(|(c, _)| value_text(&c, section, key))
                .ok_or_else(|| format!("{section}.{key}: `{v}` is not a valid value"))?,
            None => edit.default.clone(),
        };
        if value_text(&config, section, key).as_deref() != Some(asked.as_str()) {
            return Err(format!("{section}.{key} = {asked} did not take effect; edit config.toml by hand"));
        }
        let mut actions = actions_for(&self.config, &config, self.demo);
        if text != self.text {
            self.pending.retain(|p| !(p.section == edit.section && p.key == edit.key));
            self.pending.push(edit);
            actions.push(Action::WriteConfig);
        }
        self.text = text;
        self.overrides = overrides;
        self.config = config;
        self.warnings = warnings;
        Ok(actions)
    }

    /// Switches demo mode (session only).
    pub fn set_demo(&mut self, on: bool) -> Vec<Action> {
        if on == self.demo {
            return Vec::new();
        }
        self.demo = on;
        vec![Action::RestartBackend]
    }

    /// The edits not yet on disk (for [`crate::config_edit::write_edits`]).
    pub fn pending(&self) -> &[KeyEdit] {
        &self.pending
    }

    /// The pending edits were written and the file now holds `text` (which may include changes
    /// made by someone else meanwhile): those take effect too. Returns what the app must do for
    /// them.
    pub fn written(&mut self, text: String) -> Vec<Action> {
        self.pending.clear();
        self.reload(text)
    }

    /// The file was read again (or written with others' changes): its settings take effect.
    pub fn reload(&mut self, text: String) -> Vec<Action> {
        let mut t = text.clone();
        if !self.pending.is_empty()
            && let Ok(with) = apply_settings_edits(&text, &self.pending)
        {
            t = with;
        }
        let (config, warnings, error) = effective(&t, &self.overrides);
        let actions = actions_for(&self.config, &config, self.demo);
        self.disk_text = text;
        self.text = t;
        self.config = config;
        self.warnings = warnings;
        self.file_error = error;
        actions
    }
}

// ---- slider scales ---------------------------------------------------------------------------

/// Positions of a settings slider.
pub const SLIDER_STEPS: u32 = 200;

/// Maps a number key onto a slider: linear, or logarithmic for ranges spanning two orders of
/// magnitude or more (decay time, blob size scale). Values come back rounded to two
/// significant digits, so the file gets `2.5`, not `2.4987`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliderScale {
    /// Smallest value.
    pub min: f32,
    /// Largest value.
    pub max: f32,
    /// Logarithmic.
    pub log: bool,
}

impl SliderScale {
    /// The scale of a [`KeyKind::Float`] key.
    pub fn for_key(spec: &KeySpec) -> Option<Self> {
        match spec.kind {
            KeyKind::Float { min, max } => Some(Self { min, max, log: min > 0.0 && max / min >= 100.0 }),
            _ => None,
        }
    }

    /// Slider position (0..=[`SLIDER_STEPS`]) for `v`.
    pub fn to_pos(&self, v: f32) -> u32 {
        let v = v.clamp(self.min, self.max);
        let t = if self.log { (v / self.min).ln() / (self.max / self.min).ln() } else { (v - self.min) / (self.max - self.min).max(1e-9) };
        (t * SLIDER_STEPS as f32).round().clamp(0.0, SLIDER_STEPS as f32) as u32
    }

    /// The value at slider position `pos`, rounded (see the type docs) and within range.
    pub fn from_pos(&self, pos: u32) -> f32 {
        let t = f64::from(pos.min(SLIDER_STEPS)) / f64::from(SLIDER_STEPS);
        let (min, max) = (f64::from(self.min), f64::from(self.max));
        let v = if self.log { min * (max / min).powf(t) } else { min + (max - min) * t };
        (round_two_digits(v) as f32).clamp(self.min, self.max)
    }
}

/// `v` rounded to two significant digits (`0.7549` → `0.75`, `2.4987` → `2.5`, `13.4` → `13`).
pub fn round_two_digits(v: f64) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let mag = 10f64.powf(v.abs().log10().floor() - 1.0);
    (v / mag).round() * mag
}

/// TOML text for a number typed or chosen in the window (`f32` `Debug`, always with a decimal
/// point, so TOML reads a float).
pub fn float_text(v: f32) -> String {
    format!("{v:?}")
}

// ---- hotkey control --------------------------------------------------------------------------

/// `HOTKEYF_SHIFT`, `HOTKEYF_CONTROL`, `HOTKEYF_ALT` of the hotkey control.
const HKF_SHIFT: u8 = 0x1;
const HKF_CONTROL: u8 = 0x2;
const HKF_ALT: u8 = 0x4;

/// The hotkey a standard hotkey control holds (`HKM_GETHOTKEY`: virtual key in the low byte,
/// `HOTKEYF_*` in the high byte). `None` when it is empty.
pub fn hotkey_from_control(code: u16) -> Option<Hotkey> {
    let vk = u32::from(code & 0xFF);
    let f = (code >> 8) as u8;
    if vk == 0 {
        return None;
    }
    let mut m = Modifiers::NONE;
    for (bit, md) in [(HKF_CONTROL, Modifiers::CTRL), (HKF_ALT, Modifiers::ALT), (HKF_SHIFT, Modifiers::SHIFT)] {
        if f & bit != 0 {
            m = m | md;
        }
    }
    Some(Hotkey::new(m, vk))
}

/// The hotkey control's code for `h` (`HKM_SETHOTKEY`). `None` for one with the Windows key,
/// which that control cannot show (the window shows it as text then).
pub fn hotkey_to_control(h: Hotkey) -> Option<u16> {
    if h.modifiers.contains(Modifiers::WIN) || h.vk > 0xFF {
        return None;
    }
    let mut f = 0u8;
    for (md, bit) in [(Modifiers::CTRL, HKF_CONTROL), (Modifiers::ALT, HKF_ALT), (Modifiers::SHIFT, HKF_SHIFT)] {
        if h.modifiers.contains(md) {
            f |= bit;
        }
    }
    Some(u16::from(f) << 8 | h.vk as u16)
}

/// The config text for a hotkey from the control, or why it cannot be used.
pub fn hotkey_text(code: u16) -> Result<String, String> {
    let h = hotkey_from_control(code).ok_or("Press a key combination, e.g. Ctrl+Alt+C.")?;
    if h.modifiers.is_empty() {
        return Err("Use Ctrl, Alt or Shift with the key: a global hotkey without one would block that key in every app.".into());
    }
    let s = h.to_string();
    crate::hotkey::parse_hotkey(&s).map_err(|_| format!("{s} cannot be used as a hotkey."))?;
    Ok(toml_string(&s))
}

/// The hotkey keys, in the window's order, with their labels.
/// No `&` mnemonics on that page: Alt+letter is something a hotkey box must be able to capture.
pub const HOTKEYS: [(&str, &str); HOTKEY_COUNT] = [
    ("calibrate", "Calibrate / cancel"),
    ("recenter", "Quick re-centre"),
    ("toggle_heatmap", "Show/hide heatmap"),
    ("toggle_preview", "Camera preview"),
    ("quit", "Quit"),
];

/// Number of hotkeys ([`HOTKEYS`]).
pub const HOTKEY_COUNT: usize = 5;

/// The configured hotkeys in [`HOTKEYS`] order.
pub fn configured_hotkeys(cfg: &Config) -> [Hotkey; HOTKEY_COUNT] {
    let k = &cfg.hotkeys;
    [k.calibrate, k.recenter, k.toggle_heatmap, k.toggle_preview, k.quit]
}

// ---- choice lists ----------------------------------------------------------------------------

/// A drop-down: labels, the config text of each, and the selected entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choices {
    /// What the list shows.
    pub labels: Vec<String>,
    /// The TOML text each entry writes.
    pub values: Vec<String>,
    /// The entry in force.
    pub selected: usize,
}

/// The camera drop-down: "Default" and every camera found. A camera is written by name (by
/// index when two have the same name). A configured camera that is not connected stays listed.
pub fn camera_choices(names: &[String], configured: &str) -> Choices {
    let mut labels = vec!["Default (the first camera)".to_string()];
    let mut values = vec![toml_string("default")];
    for (i, n) in names.iter().enumerate() {
        labels.push(n.clone());
        let unique = names.iter().filter(|m| *m == n).count() == 1;
        values.push(if unique { toml_string(n) } else { toml_string(&i.to_string()) });
    }
    let c = configured.trim();
    let selected = if c.is_empty() || c.eq_ignore_ascii_case("default") {
        0
    } else if let Ok(i) = c.parse::<usize>() {
        if i < names.len() { i + 1 } else { usize::MAX }
    } else {
        let needle = c.to_lowercase();
        names.iter().position(|n| n.to_lowercase().contains(&needle)).map_or(usize::MAX, |i| i + 1)
    };
    let selected = if selected == usize::MAX {
        labels.push(format!("{c} (not connected)"));
        values.push(toml_string(c));
        labels.len() - 1
    } else {
        selected
    };
    Choices { labels, values, selected }
}

/// The monitor drop-down: "Primary" and every monitor (`describe` gives the label of each, in
/// index order). Numbered as in the config and `--list-monitors`: from 0, left to right.
pub fn monitor_choices(describe: &[String], configured: crate::config::MonitorSelect) -> Choices {
    let mut labels = vec!["Primary monitor".to_string()];
    let mut values = vec![toml_string("primary")];
    for (i, d) in describe.iter().enumerate() {
        labels.push(format!("{i}: {d}"));
        values.push(i.to_string());
    }
    let selected = match configured {
        crate::config::MonitorSelect::Primary => 0,
        crate::config::MonitorSelect::Index(i) if i < describe.len() => i + 1,
        crate::config::MonitorSelect::Index(i) => {
            labels.push(format!("{i}: not connected"));
            values.push(i.to_string());
            labels.len() - 1
        }
    };
    Choices { labels, values, selected }
}

/// A [`KeyKind::Choice`] or [`KeyKind::IntChoice`] key as a drop-down with these labels.
pub fn key_choices(spec: &KeySpec, labels: &[&str], current: &str) -> Choices {
    let values: Vec<String> = match spec.kind {
        KeyKind::Choice(c) => c.iter().map(|s| toml_string(s)).collect(),
        KeyKind::IntChoice(c) => c.iter().map(u32::to_string).collect(),
        _ => Vec::new(),
    };
    let labels: Vec<String> = values.iter().enumerate().map(|(i, v)| labels.get(i).map_or_else(|| v.trim_matches('"').to_string(), |s| s.to_string())).collect();
    let selected = values.iter().position(|v| v == current).unwrap_or(0);
    Choices { labels, values, selected }
}

// ---- recording -------------------------------------------------------------------------------

/// The recording choice of the Recording page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordingMode {
    /// Nothing is recorded.
    Off,
    /// Each calibration and the seconds after it: tracking data and every Nth frame
    /// (`[debug] record_dir`).
    Session,
    /// Every camera frame of each calibration run (`[debug] record_raw_dir`).
    EveryFrame,
}

/// The mode and folder in force (every-frame recording wins, as in the backend).
pub fn recording_mode(cfg: &Config) -> (RecordingMode, Option<PathBuf>) {
    match (&cfg.debug.record_raw_dir, &cfg.debug.record_dir) {
        (Some(d), _) => (RecordingMode::EveryFrame, Some(d.clone())),
        (None, Some(d)) => (RecordingMode::Session, Some(d.clone())),
        (None, None) => (RecordingMode::Off, None),
    }
}

/// The `[debug]` settings for a mode and folder: `(key, value)` with `None` = off (default).
pub fn recording_settings(mode: RecordingMode, folder: &Path) -> [(&'static str, Option<String>); 2] {
    let dir = Some(toml_string(&folder.display().to_string()));
    match mode {
        RecordingMode::Off => [("record_dir", None), ("record_raw_dir", None)],
        RecordingMode::Session => [("record_raw_dir", None), ("record_dir", dir)],
        RecordingMode::EveryFrame => [("record_dir", None), ("record_raw_dir", dir)],
    }
}

/// The size-cap key of a mode.
pub fn recording_cap_key(mode: RecordingMode) -> &'static str {
    if mode == RecordingMode::EveryFrame { "record_raw_max_mb" } else { "record_max_mb" }
}

/// Where recordings go when no folder was chosen yet.
pub fn default_recording_folder() -> PathBuf {
    crate::config::app_data_dir().join("recordings")
}

// ---- texts -----------------------------------------------------------------------------------

/// When a change of this key takes effect, for the Advanced table.
pub fn applies_text(spec: &KeySpec) -> &'static str {
    match spec.apply {
        Apply::Live | Apply::Colormap | Apply::Monitor | Apply::Hotkeys | Apply::Tuning => "at once",
        Apply::Renderer => "at once (redraws the overlay)",
        Apply::Backend => "restarts tracking",
        Apply::Demo => "restarts demo mode",
    }
}

/// The Advanced table's "Applies" column: what the key is for and when it takes effect.
pub fn applies_column(spec: &KeySpec) -> String {
    use crate::config::KeyScope;
    let when = match spec.apply {
        Apply::Renderer => "at once (redraws)",
        _ => applies_text(spec),
    };
    match spec.scope {
        KeyScope::General => when.to_string(),
        KeyScope::Classical => format!("classical tracker only; {when}"),
        KeyScope::Landmarks => format!("landmark tracker only; {when}"),
        KeyScope::Demo => format!("demo mode only; {when}"),
        KeyScope::Recording => format!("recording; {when}"),
        KeyScope::Phone => format!("iPhone input; {when}"),
    }
}

/// The Advanced page's help for a key: what it does, its range and default, when it applies.
pub fn key_help(spec: &KeySpec) -> String {
    let range = match spec.kind {
        KeyKind::Float { min, max } => format!(" Range {min} to {max}."),
        KeyKind::Int { min, max } => format!(" Range {min} to {max}."),
        KeyKind::Choice(c) => format!(" One of: {}.", c.join(", ")),
        KeyKind::IntChoice(c) => format!(" One of: {}.", c.iter().map(u32::to_string).collect::<Vec<_>>().join(", ")),
        KeyKind::Bool => " true or false.".to_string(),
        _ => String::new(),
    };
    let default = value_text(&Config::default(), spec.section, spec.key).unwrap_or_default();
    let scope = match spec.scope {
        crate::config::KeyScope::General => String::new(),
        s => format!(" ({})", s.label()),
    };
    format!("{}{scope}: {}{range} Default: {default}. Takes effect: {}.", spec.name(), spec.help, applies_text(spec))
}

/// TOML text for what was typed in the Advanced page's value box: text keys may be typed
/// without quotes (`viridis`, `Ctrl+Alt+C`, a folder path); numbers and switches as they are.
pub fn value_from_input(spec: &KeySpec, input: &str) -> String {
    let t = input.trim();
    let quoted = t.starts_with('"') || t.starts_with('\'');
    let text_key = matches!(spec.kind, KeyKind::Choice(_) | KeyKind::Hotkey | KeyKind::Camera | KeyKind::ModelFile | KeyKind::Folder);
    let monitor_name = spec.kind == KeyKind::Monitor && t.parse::<u32>().is_err();
    if (text_key || monitor_name) && !quoted { toml_string(t) } else { t.to_string() }
}

/// The text next to a slider.
pub fn slider_label(key: &str, v: f32) -> String {
    match key {
        "decay_seconds" => format!("{} s", float_text(v)),
        "covariance_scale" => format!("{} x", float_text(v)),
        "opacity" => format!("{:.0} %", v * 100.0),
        "min_confidence" => format!("below {:.0} %", v * 100.0),
        "head_movement_seconds" if v <= 0.0 => "off".to_string(),
        "head_movement_seconds" => format!("{} s", float_text(v)),
        _ => float_text(v),
    }
}

/// The head movement setting's name for people (`"steady"` / `"sharp"`, as in the config).
pub fn posture_model_name(name: &str) -> &'static str {
    match name {
        "sharp" => "sharper when sitting still",
        _ => "steadier when you move",
    }
}

/// A tracker's name for people, from the label the backend reports (`"landmarks"`,
/// `"classical"`, `"classical (fallback)"`).
pub fn tracker_name(label: &str) -> String {
    match label {
        "landmarks" => "landmark model".to_string(),
        "classical (fallback)" => "classical".to_string(),
        other => other.to_string(),
    }
}

/// The Calibration page's state line.
pub fn calibration_state_text(info: &crate::backend::BackendInfo, last: Option<&crate::backend::CalibrationSummary>) -> String {
    let tracker = info.tracker.as_deref().map_or_else(|| "current".to_string(), tracker_name);
    let mut s = match (info.calibrated, info.runs) {
        (Some(true), Some(n)) if n > 1 => format!("Now: calibrated for the {tracker} tracker, {n} runs combined."),
        (Some(true), _) => format!("Now: calibrated for the {tracker} tracker."),
        (Some(false), _) => format!("Now: not calibrated yet for the {tracker} tracker. Press Calibrate."),
        (None, _) => "The calibration state shows once tracking runs.".to_string(),
    };
    if let (Some(true), Some(m)) = (info.calibrated, info.posture_model) {
        s.push_str(&format!(" Head movement: {}.", posture_model_name(m)));
    }
    if let Some(c) = last {
        s.push_str(&format!(
            " Last result this session: typically off by {} ({}), {} of {} dots usable.",
            crate::messages::screen_error_phrase(c.mean_error),
            c.grade.label(),
            c.points_used,
            c.points_total
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MonitorSelect, default_config_text};

    fn model() -> SettingsModel {
        SettingsModel::new(default_config_text(), Vec::new(), false)
    }

    #[test]
    fn live_and_restart_classes() {
        let d = Config::default();
        let with = |f: &dyn Fn(&mut Config)| {
            let mut c = d.clone();
            f(&mut c);
            c
        };
        use Action::*;
        let cases: Vec<(Config, Vec<Action>)> = vec![
            (with(&|c| c.overlay.opacity = 0.3), vec![Redraw]),
            (with(&|c| c.heatmap.decay_seconds = 5.0), vec![Redraw]),
            (with(&|c| c.heatmap.uncertainty_dimming = 0.5), vec![Redraw]),
            (with(&|c| c.overlay.show_gaze_ring = false), vec![Redraw]),
            (with(&|c| c.overlay.colormap = crate::colormap::ColormapKind::Glow), vec![Redraw, SetColormap]),
            (with(&|c| c.overlay.monitor = MonitorSelect::Index(1)), vec![MoveMonitor]),
            (with(&|c| c.heatmap.resolution_divisor = 4), vec![RecreateRenderer]),
            (with(&|c| c.overlay.power_preference = crate::config::PowerPreferenceSetting::LowPower), vec![RecreateRenderer]),
            (with(&|c| c.hotkeys.quit = crate::hotkey::parse_hotkey("Ctrl+Alt+F4").unwrap()), vec![ReregisterHotkeys, TuneBackend]),
            (with(&|c| c.tracking.smoothing = 0.8), vec![TuneBackend]),
            (with(&|c| c.tracking.covariance_scale = 2.0), vec![TuneBackend]),
            (with(&|c| c.tracking.min_confidence = 0.3), vec![TuneBackend]),
            (with(&|c| c.camera.device = "1".into()), vec![RestartBackend]),
            (with(&|c| c.tracking.engine = crate::config::EngineSetting::Classical), vec![RestartBackend]),
            (with(&|c| c.debug.record_dir = Some("C:\\r".into())), vec![RestartBackend]),
            (with(&|c| c.simulate.noise = 0.1), vec![]),
            (with(&|c| c.calibration.travel_seconds = 1.5), vec![Redraw]),
            // Combined: the renderer takes the colour map, the restart takes the tuning.
            (
                with(&|c| {
                    c.overlay.colormap = crate::colormap::ColormapKind::Glow;
                    c.heatmap.resolution_divisor = 4;
                    c.tracking.smoothing = 0.8;
                    c.tracking.engine = crate::config::EngineSetting::Classical;
                }),
                vec![Redraw, RecreateRenderer, RestartBackend],
            ),
        ];
        for (new, expected) in cases {
            assert_eq!(actions_for(&d, &new, false), expected, "{:?}", expected);
        }
        assert!(actions_for(&d, &d, true).is_empty());
        // In demo mode the simulator's settings restart it.
        assert_eq!(actions_for(&d, &with(&|c| c.simulate.noise = 0.1), true), vec![RestartBackend]);
    }

    #[test]
    fn every_key_has_an_action() {
        let d = Config::default();
        let c = crate::config::tests::every_key_changed();
        for k in KEYS {
            let mut m = model();
            let actions = m.set(k.section, k.key, value_text(&c, k.section, k.key)).unwrap_or_else(|e| panic!("{}: {e}", k.name()));
            assert_eq!(actions.last(), Some(&Action::WriteConfig), "{}", k.name());
            if k.apply != Apply::Demo {
                assert!(actions.len() >= 2, "{}: {actions:?}", k.name());
            }
            assert_eq!(m.value(k.section, k.key), value_text(&c, k.section, k.key).unwrap());
            assert!(!m.is_default(k.section, k.key));
            // And back.
            let back = m.set(k.section, k.key, None).unwrap();
            assert!(back.contains(&Action::WriteConfig), "{}", k.name());
            assert_eq!(m.config(), &d, "{}", k.name());
        }
    }

    #[test]
    fn invalid_values_are_refused_with_the_parsers_words() {
        let mut m = model();
        let e = m.set("overlay", "opacity", Some("1.5".into())).unwrap_err();
        assert!(e.contains("overlay.opacity") && e.contains("0..=1"), "{e}");
        let e = m.set("hotkeys", "quit", Some("\"Ctrl+Alt+C\"".into())).unwrap_err();
        assert!(e.contains("hotkeys.calibrate") && e.contains("hotkeys.quit"), "{e}");
        let e = m.set("calibration", "points", Some("7".into())).unwrap_err();
        assert!(e.contains("7 is not supported"), "{e}");
        let e = m.set("heatmap", "max_sigma", Some("0.01".into())).unwrap_err();
        assert!(e.contains("max_sigma"), "{e}");
        assert!(m.set("tracking", "landmark_model", Some("\"x.bin\"".into())).is_err());
        assert!(m.set("overlay", "opacity", Some("lots".into())).is_err());
        assert!(m.set("overlay", "nope", Some("1".into())).is_err());
        // Nothing changed, nothing pending.
        assert_eq!(m.config(), &Config::default());
        assert!(m.pending().is_empty());
    }

    #[test]
    fn edits_are_pending_until_written_and_defaults_are_not_pinned() {
        let mut m = model();
        assert_eq!(m.set("overlay", "opacity", Some("0.5".into())).unwrap(), vec![Action::Redraw, Action::WriteConfig]);
        assert_eq!(m.set("overlay", "opacity", Some("0.6".into())).unwrap(), vec![Action::Redraw, Action::WriteConfig]);
        assert_eq!(m.pending().len(), 1, "the latest value of a key replaces the earlier edit");
        // The same value again: nothing to do.
        assert!(m.set("overlay", "opacity", Some("0.6".into())).unwrap().is_empty());
        // Setting a tuning key to its default value keeps it commented out.
        assert!(m.set("tracking", "smoothing", Some("0.5".into())).unwrap().is_empty());
        let out = apply_edits(m.disk_text(), m.pending()).unwrap();
        assert!(out.contains("\nopacity = 0.6\n") && out.contains("\n# smoothing = 0.5\n"));
        // Written, with someone else's change on disk meanwhile: it takes effect.
        let theirs = out.replace("colormap = \"inferno\"", "colormap = \"glow\"");
        let actions = m.written(theirs);
        assert!(m.pending().is_empty());
        assert_eq!(actions, vec![Action::Redraw, Action::SetColormap]);
        assert_eq!(m.config().overlay.colormap.name(), "glow");
    }

    #[test]
    fn command_line_overrides_are_in_force_but_never_written() {
        let o = vec![KeyEdit::set("debug", "record_dir", "'D:\\rec'", "\"\"")];
        let mut m = SettingsModel::new(default_config_text(), o, false);
        assert_eq!(m.config().debug.record_dir, Some(PathBuf::from("D:\\rec")));
        assert_eq!(m.override_of("debug", "record_dir"), Some("'D:\\rec'"));
        // Another key: the override stays, and is not in the file.
        m.set("overlay", "opacity", Some("0.5".into())).unwrap();
        assert!(m.config().debug.record_dir.is_some());
        assert!(!apply_edits(m.disk_text(), m.pending()).unwrap().contains("D:\\rec"));
        // Choosing the key in the window replaces the override (and is written).
        let a = m.set("debug", "record_dir", None).unwrap();
        assert!(a.contains(&Action::RestartBackend), "{a:?}");
        assert_eq!((m.config().debug.record_dir.as_deref(), m.override_of("debug", "record_dir")), (None, None));
    }

    #[test]
    fn a_broken_file_runs_on_defaults_and_refuses_edits() {
        let mut m = SettingsModel::new("[overlay\nopacity = ".into(), Vec::new(), false);
        assert!(m.file_error().is_some_and(|e| e.contains("not valid TOML")));
        assert_eq!(m.config(), &Config::default());
        assert!(m.set("overlay", "opacity", Some("0.5".into())).unwrap_err().contains("not valid TOML"));
        // Fixed on disk: read again.
        let a = m.reload("[overlay]\nopacity = 0.5\n".into());
        assert_eq!((a, m.file_error()), (vec![Action::Redraw], None));
    }

    #[test]
    fn an_old_default_chosen_in_an_old_template_file_takes_effect() {
        let old = "[heatmap]\ndecay_seconds = 2.5\n".to_string();
        let mut m = SettingsModel::new(old, Vec::new(), false);
        let d = Config::default().heatmap.decay_seconds;
        assert_eq!(m.config().heatmap.decay_seconds, d, "an old default is unpinned");
        m.set("heatmap", "decay_seconds", Some("3.0".into())).unwrap();
        m.set("heatmap", "decay_seconds", Some("2.5".into())).unwrap();
        assert_eq!(m.config().heatmap.decay_seconds, 2.5);
        let written = crate::config_edit::apply_settings_edits(m.disk_text(), m.pending()).unwrap();
        assert!(written.starts_with(TEMPLATE_MARKER));
        assert_eq!(parse_config(&written).unwrap().0.heatmap.decay_seconds, 2.5);
    }

    #[test]
    fn demo_mode_is_a_restart() {
        let mut m = model();
        assert_eq!(m.set_demo(true), vec![Action::RestartBackend]);
        assert!(m.demo() && m.set_demo(true).is_empty());
        assert_eq!(m.set("simulate", "noise", Some("0.1".into())).unwrap(), vec![Action::RestartBackend, Action::WriteConfig]);
    }

    #[test]
    fn sliders() {
        let lin = SliderScale::for_key(key_spec("overlay", "opacity").unwrap()).unwrap();
        assert!(!lin.log);
        assert_eq!((lin.to_pos(0.0), lin.to_pos(0.75), lin.to_pos(1.0), lin.to_pos(7.0)), (0, 150, 200, 200));
        assert_eq!((lin.from_pos(0), lin.from_pos(150), lin.from_pos(200)), (0.0, 0.75, 1.0));
        let log = SliderScale::for_key(key_spec("heatmap", "decay_seconds").unwrap()).unwrap();
        assert!(log.log);
        for v in [0.1f32, 0.5, 2.5, 10.0, 60.0] {
            let back = log.from_pos(log.to_pos(v));
            assert!((back - v).abs() / v < 0.05, "{v} -> {back}");
        }
        assert_eq!((log.from_pos(0), log.from_pos(200)), (0.1, 60.0));
        assert!(SliderScale::for_key(key_spec("tracking", "covariance_scale").unwrap()).unwrap().log);
        assert!(SliderScale::for_key(key_spec("overlay", "max_fps").unwrap()).is_none());
        // Monotonic, in range, and round values that write tidily.
        for s in [lin, log] {
            let mut prev = -1.0;
            for p in 0..=SLIDER_STEPS {
                let v = s.from_pos(p);
                assert!(v >= prev && (s.min..=s.max).contains(&v), "{p}: {v}");
                assert!(float_text(v).len() <= 5, "{p}: {}", float_text(v));
                prev = v;
            }
        }
        assert_eq!((round_two_digits(0.7549), round_two_digits(2.4987), round_two_digits(13.4), round_two_digits(0.0)), (0.75, 2.5, 13.0, 0.0));
    }

    #[test]
    fn hotkey_control_codes() {
        use crate::hotkey::parse_hotkey;
        for s in ["Ctrl+Alt+C", "Shift+F9", "Ctrl+Shift+Alt+Home", "Alt+5"] {
            let h = parse_hotkey(s).unwrap();
            let code = hotkey_to_control(h).unwrap();
            assert_eq!(hotkey_from_control(code), Some(h), "{s}");
            assert_eq!(hotkey_text(code).unwrap(), format!("\"{h}\""));
        }
        assert_eq!(hotkey_to_control(parse_hotkey("Ctrl+Alt+C").unwrap()), Some(0x0600 | 0x43));
        assert_eq!(hotkey_to_control(parse_hotkey("Win+Shift+P").unwrap()), None);
        assert_eq!(hotkey_from_control(0), None);
        assert!(hotkey_text(0).is_err());
        assert!(hotkey_text(0x43).unwrap_err().contains("Ctrl, Alt or Shift"));
        // The extended-key flag is ignored.
        assert_eq!(hotkey_from_control(0x0A00 | 0x24), Some(parse_hotkey("Ctrl+Home").unwrap()));
    }

    #[test]
    fn camera_list() {
        let names = vec!["Logitech BRIO".to_string(), "Integrated Camera".to_string()];
        let c = camera_choices(&names, "default");
        assert_eq!((c.labels.len(), c.selected, c.values[1].as_str()), (3, 0, "\"Logitech BRIO\""));
        assert_eq!(camera_choices(&names, "1").selected, 2);
        assert_eq!(camera_choices(&names, "brio").selected, 1);
        let gone = camera_choices(&names, "Razer Kiyo");
        assert_eq!((gone.selected, gone.labels[3].as_str(), gone.values[3].as_str()), (3, "Razer Kiyo (not connected)", "\"Razer Kiyo\""));
        // Two cameras with one name are written by index.
        let twins = vec!["USB Camera".to_string(), "USB Camera".to_string()];
        assert_eq!(camera_choices(&twins, "1").values, ["\"default\"", "\"0\"", "\"1\""]);
        assert_eq!(camera_choices(&[], "").labels, ["Default (the first camera)"]);
    }

    #[test]
    fn monitor_and_key_lists() {
        let mons = vec!["2560x1440, 150%".to_string(), "1920x1080, 100%".to_string()];
        let c = monitor_choices(&mons, MonitorSelect::Index(1));
        assert_eq!((c.selected, c.labels[2].as_str(), c.values[2].as_str()), (2, "1: 1920x1080, 100%", "1"));
        assert_eq!(monitor_choices(&mons, MonitorSelect::Primary).values[0], "\"primary\"");
        assert_eq!(monitor_choices(&mons, MonitorSelect::Index(5)).selected, 3);
        let e = key_choices(key_spec("tracking", "engine").unwrap(), &["Automatic", "Landmark model", "Classical"], "\"classical\"");
        assert_eq!((e.selected, e.labels[1].as_str(), e.values[1].as_str()), (2, "Landmark model", "\"landmarks\""));
        let p = key_choices(key_spec("calibration", "points").unwrap(), &[], "9");
        assert_eq!((p.labels, p.selected), (vec!["5".to_string(), "9".into(), "13".into()], 1));
    }

    #[test]
    fn advanced_page_texts_and_input() {
        let spec = |s, k| key_spec(s, k).unwrap();
        assert_eq!(value_from_input(spec("overlay", "colormap"), "viridis"), "\"viridis\"");
        assert_eq!(value_from_input(spec("overlay", "colormap"), " 'glow' "), "'glow'");
        assert_eq!(value_from_input(spec("hotkeys", "quit"), "Ctrl+Alt+F4"), "\"Ctrl+Alt+F4\"");
        assert_eq!(value_from_input(spec("debug", "record_dir"), "C:\\gaze rec"), "'C:\\gaze rec'");
        assert_eq!(value_from_input(spec("overlay", "monitor"), "1"), "1");
        assert_eq!(value_from_input(spec("overlay", "monitor"), "primary"), "\"primary\"");
        assert_eq!(value_from_input(spec("overlay", "opacity"), " 0.5 "), "0.5");
        assert_eq!(value_from_input(spec("overlay", "show_gaze_ring"), "false"), "false");
        // Every key: its own value, as typed without quotes, is accepted by the model.
        let c = crate::config::tests::every_key_changed();
        for k in KEYS {
            let v = value_text(&c, k.section, k.key).unwrap();
            let typed = if v.starts_with('"') { v.trim_matches('"').replace("\\\"", "\"") } else { v.clone() };
            if typed.contains('"') || typed.contains('\'') {
                continue; // a name with quotes in it needs the quotes typed too
            }
            let mut m = model();
            m.set(k.section, k.key, Some(value_from_input(k, &typed))).unwrap_or_else(|e| panic!("{}: {typed}: {e}", k.name()));
            assert_eq!(m.value(k.section, k.key), v, "{}", k.name());
            let help = key_help(k);
            assert!(help.starts_with(&k.name()) && help.contains("Default: ") && help.ends_with('.'), "{help}");
            assert!(!applies_column(k).is_empty());
        }
        assert_eq!(applies_column(spec("tracking", "blink_ratio")), "classical tracker only; restarts tracking");
        assert_eq!(applies_column(spec("overlay", "opacity")), "at once");
        assert_eq!((slider_label("decay_seconds", 2.5), slider_label("opacity", 0.75), slider_label("covariance_scale", 1.0)), ("2.5 s".into(), "75 %".into(), "1.0 x".into()));
    }

    #[test]
    fn recording_modes() {
        let mut m = model();
        assert_eq!(recording_mode(m.config()), (RecordingMode::Off, None));
        let dir = Path::new("D:\\gaze rec");
        for mode in [RecordingMode::Session, RecordingMode::EveryFrame, RecordingMode::Off] {
            for (k, v) in recording_settings(mode, dir) {
                m.set("debug", k, v).unwrap();
            }
            let (got, folder) = recording_mode(m.config());
            assert_eq!(got, mode);
            assert_eq!(folder.as_deref(), (mode != RecordingMode::Off).then_some(dir));
        }
        assert_eq!((recording_cap_key(RecordingMode::Session), recording_cap_key(RecordingMode::EveryFrame)), ("record_max_mb", "record_raw_max_mb"));
        assert!(default_recording_folder().ends_with("recordings"));
    }

    /// The quick re-centre, the head-movement step and the head movement setting in the model.
    #[test]
    fn recentre_head_movement_and_posture_entries() {
        let spec = |s, k| key_spec(s, k).unwrap();
        let mut m = model();
        // Five hotkeys, the re-centre second, each the configured one.
        assert_eq!(HOTKEYS.map(|(k, _)| k), ["calibrate", "recenter", "toggle_heatmap", "toggle_preview", "quit"]);
        let cfg = m.config().clone();
        assert_eq!(configured_hotkeys(&cfg)[1], cfg.hotkeys.recenter);
        assert_eq!(cfg.hotkeys.recenter.to_string(), "Ctrl+Alt+R");
        m.set("hotkeys", "recenter", Some(value_from_input(spec("hotkeys", "recenter"), "Ctrl+Shift+F7"))).unwrap();
        assert_eq!(configured_hotkeys(m.config())[1].to_string(), "Ctrl+Shift+F7");
        // The same combination twice is refused.
        assert!(m.set("hotkeys", "recenter", Some(value_from_input(spec("hotkeys", "recenter"), &cfg.hotkeys.calibrate.to_string()))).is_err());
        // The head-movement step: a live slider, 0 = off.
        assert_eq!(applies_column(spec("calibration", "head_movement_seconds")), "landmark tracker only; at once");
        assert_eq!(SliderScale::for_key(spec("calibration", "head_movement_seconds")).map(|s| (s.min, s.max)), Some((0.0, 30.0)));
        assert_eq!((slider_label("head_movement_seconds", 0.0), slider_label("head_movement_seconds", 10.0)), ("off".into(), "10.0 s".into()));
        // The head movement setting: a choice under [tracking], steady by default, applied
        // without a restart.
        assert_eq!(m.value("tracking", "posture_model"), "\"steady\"");
        assert_eq!(applies_column(spec("tracking", "posture_model")), "landmark tracker only; at once");
        let c = key_choices(spec("tracking", "posture_model"), &crate::settings_view::POSTURE_LABELS, &m.value("tracking", "posture_model"));
        assert_eq!((c.labels[c.selected].as_str(), c.labels.len()), ("Steadier (recommended)", 2));
        m.set("tracking", "posture_model", Some(c.values[1].clone())).unwrap();
        assert_eq!(m.config().tracking.posture_model, crate::config::PostureModelSetting::Sharp);
        let mut before = m.config().clone();
        before.tracking.posture_model = crate::config::PostureModelSetting::Steady;
        assert_eq!(actions_for(&before, m.config(), false), vec![Action::TuneBackend]);
        // The calibration state line names the setting the calibration was made with.
        let info = crate::backend::BackendInfo {
            tracker: Some("landmarks".into()),
            calibrated: Some(true),
            runs: Some(4),
            keeps_runs: true,
            posture_model: Some("steady"),
            ..Default::default()
        };
        assert_eq!(calibration_state_text(&info, None), "Now: calibrated for the landmark model tracker, 4 runs combined. Head movement: steadier when you move.");
        let sharp = crate::backend::BackendInfo { posture_model: Some("sharp"), ..info.clone() };
        assert!(calibration_state_text(&sharp, None).ends_with("Head movement: sharper when sitting still."));
        let none = crate::backend::BackendInfo { calibrated: Some(false), ..info };
        assert!(!calibration_state_text(&none, None).contains("Head movement"));
    }
}
