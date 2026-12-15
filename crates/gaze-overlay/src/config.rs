//! Typed configuration loaded from `%APPDATA%\gaze-overlay\config.toml`.
//!
//! * Parsed with `toml`'s parse-only API (no serde) via [`crate::toml_lite`]. Every key is optional; missing keys take their
//!   default.
//! * Out-of-range numbers are clamped, wrongly-typed or invalid values fall back to the default;
//!   both produce a warning naming the key (e.g. `heatmap.decay_seconds`). Unknown keys and
//!   sections produce warnings too.
//! * If the file cannot be read or is not valid TOML, all defaults are used and
//!   [`LoadedConfig::error`] explains why, so a typo never prevents startup.
//! * On first run the file is created from [`default_config_text`], which documents every key.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::toml_lite::{Table, Value};

use crate::colormap::ColormapKind;
use crate::hotkey::{Hotkey, parse_hotkey};

/// Which monitor the overlay covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MonitorSelect {
    /// The primary monitor.
    #[default]
    Primary,
    /// Index as printed by `--list-monitors` (sorted left-to-right, then top-to-bottom).
    Index(usize),
}

/// GPU adapter preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerPreferenceSetting {
    /// Use the adapter that drives the target monitor; otherwise wgpu's default.
    #[default]
    Auto,
    /// Prefer the integrated/low-power GPU.
    LowPower,
    /// Prefer the discrete/high-performance GPU.
    HighPerformance,
}

impl PowerPreferenceSetting {
    /// Config-file spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::LowPower => "low-power",
            Self::HighPerformance => "high-performance",
        }
    }
}

/// `[overlay]`
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayConfig {
    /// Target monitor.
    pub monitor: MonitorSelect,
    /// Overall heatmap opacity, 0..=1.
    pub opacity: f32,
    /// Heatmap colormap.
    pub colormap: ColormapKind,
    /// Draw a small ring at the latest gaze estimate.
    pub show_gaze_ring: bool,
    /// GPU adapter preference.
    pub power_preference: PowerPreferenceSetting,
    /// Frame-rate cap while something is animating.
    pub max_fps: u32,
    /// Hide the window entirely while nothing is drawn (lets the game keep independent flip).
    pub hide_when_idle: bool,
    /// Clicks pass through the overlay (`WS_EX_LAYERED | WS_EX_TRANSPARENT`). Only a diagnostic
    /// switch for the first live run: with `false` the overlay swallows mouse clicks.
    pub click_through: bool,
    /// Camera preview height as a fraction of the monitor height.
    pub preview_height: f32,
}

/// `[heatmap]`
#[derive(Debug, Clone, PartialEq)]
pub struct HeatmapConfig {
    /// Exponential decay time constant in seconds.
    pub decay_seconds: f32,
    /// Minimum Gaussian standard deviation, fraction of screen height.
    pub min_sigma: f32,
    /// Maximum Gaussian standard deviation, fraction of screen height.
    pub max_sigma: f32,
    /// Steady-state peak density for a constant confident gaze (1.0 = full colormap).
    pub intensity: f32,
    /// Density below which the heatmap is fully transparent.
    pub threshold: f32,
    /// Width of the soft ramp above `threshold`.
    pub softness: f32,
    /// Accumulation buffer is 1/N of the screen per axis.
    pub resolution_divisor: u32,
    /// A steady, confident gaze held this long reaches the warm upper part of the colormap
    /// (3/4 of the way up); longer fixations get hotter without ever clipping.
    pub fixation_seconds: f32,
}

/// `[calibration]`
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationConfig {
    /// Number of targets: 5, 9 or 13.
    pub points: u32,
    /// Margin of the outer targets, fraction of the screen.
    pub margin: f32,
    /// Intro text duration (s).
    pub intro_seconds: f32,
    /// Travel/settle time before each collect window (s).
    pub travel_seconds: f32,
    /// Collect (dwell) window per target (s).
    pub collect_seconds: f32,
    /// Result card duration (s).
    pub result_seconds: f32,
    /// Give up waiting for the backend's result after this long (s).
    pub compute_timeout_seconds: f32,
    /// Opacity of the dark backdrop during calibration, 0..=1.
    pub backdrop_alpha: f32,
    /// The first dot waits this long for the eyes to be found before the run gives up (s).
    pub reference_timeout_seconds: f32,
}

/// `[hotkeys]`
#[derive(Debug, Clone, PartialEq)]
pub struct HotkeysConfig {
    /// Start/cancel calibration.
    pub calibrate: Hotkey,
    /// Show/hide the heatmap.
    pub toggle_heatmap: Hotkey,
    /// Show/hide the camera preview.
    pub toggle_preview: Hotkey,
    /// Quit the app.
    pub quit: Hotkey,
}

/// `[camera]` — parsed and exposed for the camera integrator; unused by the shell itself.
/// The capture mode is not configurable: the backend picks the largest mode up to 1920x1080
/// that runs at 30 fps (see `camera_backend::capture_preference`).
#[derive(Debug, Clone, PartialEq)]
pub struct CameraConfig {
    /// `"default"`, a device index (`"0"`, `"1"`…) or a substring of the device name.
    pub device: String,
}

/// `[tracking]` — tuning knobs of the camera pipeline. None of the computer vision has met a
/// real face yet, so the values most likely to need adjusting live here (see the generated
/// config file for what each does).
#[derive(Debug, Clone, PartialEq)]
pub struct TrackingConfig {
    /// Temporal smoothing of the gaze estimate, 0 (none) ..= 0.99 (very heavy).
    pub smoothing: f32,
    /// Windows face detections per second while tracking (also run at once when tracking is lost).
    pub face_detect_hz: f32,
    /// Estimates with a confidence below this are not sent to the heatmap.
    pub min_confidence: f32,
    /// Multiplier on every estimate's covariance (variance units; 4 = blobs twice as wide).
    pub covariance_scale: f32,
    /// Run the tracking thread one notch below normal priority so the game always wins the CPU.
    pub lower_priority: bool,
    /// Head-anchor match (NCC) below which the anchor counts as lost.
    pub anchor_lost_ncc: f32,
    /// Head-anchor match at which the anchor counts as fully reliable.
    pub anchor_good_ncc: f32,
    /// Minimum iris-localisation quality for an eye to be used.
    pub min_eye_quality: f32,
    /// An eye whose openness drops below this fraction of its open baseline counts as closed.
    pub blink_ratio: f32,
    /// Frames averaged into the head reference at the first calibration dot.
    pub reference_frames: u32,
    /// Seconds an estimate is extrapolated through a blink or lost anchor.
    pub max_coast_seconds: f32,
    /// Eye line in the Windows face box, fraction of the box height from its top.
    pub face_box_eye_y: f32,
    /// Distance of each eye from the face-box centre, fraction of the box width.
    pub face_box_eye_dx: f32,
    /// Calibration samples below this tracking confidence are discarded.
    pub calibration_min_confidence: f32,
    /// A calibration whose held-out mean error (fraction of the screen) exceeds this is rejected.
    pub calibration_max_error: f32,
    /// Calibration dots that must yield usable data.
    pub calibration_min_points: u32,
    /// Scale of the head-rotation (nose parallax) correction at run time: 1 = as fitted, 0 = off.
    pub parallax_gain: f32,
    /// Largest gaze shift the head-rotation correction may apply, fraction of the screen per axis.
    pub max_parallax_shift: f32,
    /// Use head rotation at all: `false` fits new calibrations without it and switches the
    /// correction of a saved one off (as if `parallax_gain` were 0).
    pub use_parallax: bool,
}

/// `[debug]` — offline-diagnosis recording.
#[derive(Debug, Clone, PartialEq)]
pub struct DebugConfig {
    /// Record every calibration (and the following `record_seconds_after`) into this folder.
    /// `None` = off. `--record <DIR>` sets it from the command line.
    pub record_dir: Option<PathBuf>,
    /// Save every Nth camera frame as a PGM image while recording.
    pub record_frame_every: u32,
    /// Stop saving (images first, then the CSV) once the folder holds this many megabytes.
    pub record_max_mb: u32,
    /// Seconds to keep recording after a calibration ends.
    pub record_seconds_after: f32,
    /// Raw recording: save every camera frame (luma and chroma planes) of each calibration run
    /// into this folder. `None` = off. `--record-raw <DIR>` sets it from the command line. Takes
    /// precedence over `record_dir`.
    pub record_raw_dir: Option<PathBuf>,
    /// Stop a raw recording once it holds this many megabytes.
    pub record_raw_max_mb: u32,
}

/// `[simulate]` — the `--simulate` backend.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulateConfig {
    /// Std-dev of position noise, fraction of screen height.
    pub noise: f32,
    /// Reported covariance std-dev, fraction of screen height.
    pub sigma: f32,
    /// Estimates per second.
    pub rate_hz: f32,
    /// Mean error reported by the fake calibration, normalized units.
    pub calibration_error: f32,
}

/// The whole configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// `[overlay]`
    pub overlay: OverlayConfig,
    /// `[heatmap]`
    pub heatmap: HeatmapConfig,
    /// `[calibration]`
    pub calibration: CalibrationConfig,
    /// `[hotkeys]`
    pub hotkeys: HotkeysConfig,
    /// `[camera]`
    pub camera: CameraConfig,
    /// `[tracking]`
    pub tracking: TrackingConfig,
    /// `[simulate]`
    pub simulate: SimulateConfig,
    /// `[debug]`
    pub debug: DebugConfig,
}

impl Default for Config {
    fn default() -> Self {
        // Tracking defaults come from gaze-core so the two never drift apart.
        let tc = gaze_core::TrackerConfig::default();
        let cc = gaze_core::CalibrationConfig::default();
        Self {
            overlay: OverlayConfig {
                monitor: MonitorSelect::Primary,
                opacity: 0.75,
                colormap: ColormapKind::Inferno,
                show_gaze_ring: true,
                power_preference: PowerPreferenceSetting::Auto,
                max_fps: 60,
                hide_when_idle: true,
                click_through: true,
                preview_height: 0.25,
            },
            heatmap: HeatmapConfig {
                decay_seconds: 2.5,
                min_sigma: 0.035,
                max_sigma: 0.35,
                intensity: 1.0,
                threshold: 0.06,
                softness: 0.12,
                resolution_divisor: 8,
                fixation_seconds: 1.0,
            },
            calibration: CalibrationConfig {
                points: 13,
                margin: 0.08,
                intro_seconds: 4.0,
                travel_seconds: 0.8,
                collect_seconds: 1.0,
                result_seconds: 3.0,
                compute_timeout_seconds: 20.0,
                backdrop_alpha: 0.6,
                reference_timeout_seconds: 10.0,
            },
            hotkeys: HotkeysConfig {
                calibrate: parse_hotkey("Ctrl+Alt+C").expect("valid default"),
                toggle_heatmap: parse_hotkey("Ctrl+Alt+H").expect("valid default"),
                toggle_preview: parse_hotkey("Ctrl+Alt+P").expect("valid default"),
                quit: parse_hotkey("Ctrl+Alt+Q").expect("valid default"),
            },
            camera: CameraConfig { device: "default".to_string() },
            tracking: TrackingConfig {
                smoothing: 0.5,
                face_detect_hz: 6.0,
                min_confidence: 0.15,
                covariance_scale: 1.0,
                lower_priority: true,
                anchor_lost_ncc: tc.lost_ncc,
                anchor_good_ncc: tc.good_ncc,
                min_eye_quality: tc.min_eye_quality,
                blink_ratio: tc.blink_ratio,
                reference_frames: tc.reference_frames,
                max_coast_seconds: tc.max_coast_seconds,
                face_box_eye_y: tc.face_box.eye_y,
                face_box_eye_dx: tc.face_box.eye_dx,
                calibration_min_confidence: cc.min_confidence,
                calibration_max_error: cc.max_mean_error,
                calibration_min_points: cc.min_targets as u32,
                parallax_gain: tc.parallax_gain,
                max_parallax_shift: tc.max_parallax_shift,
                use_parallax: cc.use_parallax,
            },
            simulate: SimulateConfig {
                noise: 0.012,
                sigma: 0.04,
                rate_hz: 30.0,
                calibration_error: 0.03,
            },
            debug: DebugConfig {
                record_dir: None,
                record_frame_every: 10,
                record_max_mb: 500,
                record_seconds_after: 30.0,
                record_raw_dir: None,
                record_raw_max_mb: 4000,
            },
        }
    }
}

/// Result of [`load_or_create`].
#[derive(Debug, Clone)]
pub struct LoadedConfig {
    /// The effective configuration (defaults where the file was missing/invalid).
    pub config: Config,
    /// The file that was (or would have been) read.
    pub path: PathBuf,
    /// Non-fatal problems, one per key.
    pub warnings: Vec<String>,
    /// Worth one log line each, but no banner (e.g. keys older versions used).
    pub notes: Vec<String>,
    /// Set when the whole file was ignored (unreadable or not valid TOML).
    pub error: Option<String>,
    /// True if the file did not exist and a default one was written.
    pub created: bool,
}

/// `%APPDATA%\gaze-overlay` (falls back to the current directory if `APPDATA` is unset).
pub fn app_data_dir() -> PathBuf {
    match std::env::var_os("APPDATA") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir).join("gaze-overlay"),
        _ => PathBuf::from("gaze-overlay"),
    }
}

/// Default config file path: `%APPDATA%\gaze-overlay\config.toml`.
pub fn default_config_path() -> PathBuf {
    app_data_dir().join("config.toml")
}

/// Reads `path`, creating it with documented defaults if it does not exist.
pub fn load_or_create(path: &Path) -> LoadedConfig {
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let (config, warnings, notes, error) = match parse_config_with_notes(&text) {
                Ok((config, warnings, notes)) => (config, warnings, notes, None),
                Err(e) => (Config::default(), Vec::new(), Vec::new(), Some(e)),
            };
            LoadedConfig { config, path: path.to_path_buf(), warnings, notes, error, created: false }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut warnings = Vec::new();
            let created = match write_default(path) {
                Ok(()) => true,
                Err(e) => {
                    warnings.push(format!("could not create default config at {}: {e}", path.display()));
                    false
                }
            };
            LoadedConfig { config: Config::default(), path: path.to_path_buf(), warnings, notes: Vec::new(), error: None, created }
        }
        Err(e) => LoadedConfig {
            config: Config::default(),
            path: path.to_path_buf(),
            warnings: Vec::new(),
            notes: Vec::new(),
            error: Some(format!("could not read {}: {e}", path.display())),
            created: false,
        },
    }
}

fn write_default(path: &Path) -> std::io::Result<()> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, default_config_text())
}

/// Parses config text. `Err` only if the text is not valid TOML; otherwise returns the config
/// plus per-key warnings.
pub fn parse_config(text: &str) -> Result<(Config, Vec<String>), String> {
    parse_config_with_notes(text).map(|(c, w, _)| (c, w))
}

/// [`parse_config`] plus notes: things worth one log line but no warning (keys of older
/// versions that are no longer used).
pub fn parse_config_with_notes(text: &str) -> Result<(Config, Vec<String>, Vec<String>), String> {
    let table: Table = text.parse::<Table>().map_err(|e| format!("config is not valid TOML: {e}"))?;
    let mut warnings = Vec::new();
    let mut notes = Vec::new();
    let config = config_from_table(&table, &mut warnings, &mut notes);
    Ok((config, warnings, notes))
}

const SECTIONS: [&str; 8] = ["overlay", "heatmap", "calibration", "hotkeys", "camera", "tracking", "simulate", "debug"];

/// `[camera]` keys of earlier versions: the capture mode is now chosen automatically.
const RETIRED_CAMERA_KEYS: &[&str] = &["width", "height", "fps"];

fn config_from_table(root: &Table, warnings: &mut Vec<String>, notes: &mut Vec<String>) -> Config {
    let d = Config::default();
    for (key, value) in root {
        if !SECTIONS.contains(&key.as_str()) {
            warnings.push(format!("unknown section or key `{key}` ignored"));
        } else if !value.is_table() {
            warnings.push(format!("`{key}` must be a section ([{key}]), found {}; using defaults", value.type_str()));
        }
    }

    let mut s = Section::new(root, "overlay", warnings);
    let overlay = OverlayConfig {
        monitor: s.parse("monitor", d.overlay.monitor, parse_monitor),
        opacity: s.f32("opacity", d.overlay.opacity, 0.0, 1.0),
        colormap: s.parse("colormap", d.overlay.colormap, |v| {
            let name = v.as_str().ok_or_else(|| "expected a string".to_string())?;
            ColormapKind::from_name(name).ok_or_else(|| {
                let all: Vec<_> = ColormapKind::ALL.iter().map(|k| k.name()).collect();
                format!("unknown colormap `{name}` (expected one of {})", all.join(", "))
            })
        }),
        show_gaze_ring: s.bool("show_gaze_ring", d.overlay.show_gaze_ring),
        power_preference: s.parse("power_preference", d.overlay.power_preference, |v| {
            match v.as_str().map(str::to_ascii_lowercase).as_deref() {
                Some("auto") => Ok(PowerPreferenceSetting::Auto),
                Some("low-power" | "low_power" | "low") => Ok(PowerPreferenceSetting::LowPower),
                Some("high-performance" | "high_performance" | "high") => Ok(PowerPreferenceSetting::HighPerformance),
                _ => Err("expected \"auto\", \"low-power\" or \"high-performance\"".to_string()),
            }
        }),
        max_fps: s.u32("max_fps", d.overlay.max_fps, 10, 240),
        hide_when_idle: s.bool("hide_when_idle", d.overlay.hide_when_idle),
        click_through: s.bool("click_through", d.overlay.click_through),
        preview_height: s.f32("preview_height", d.overlay.preview_height, 0.1, 0.6),
    };
    s.finish();

    let mut s = Section::new(root, "heatmap", warnings);
    let mut heatmap = HeatmapConfig {
        decay_seconds: s.f32("decay_seconds", d.heatmap.decay_seconds, 0.1, 60.0),
        min_sigma: s.f32("min_sigma", d.heatmap.min_sigma, 0.005, 0.3),
        max_sigma: s.f32("max_sigma", d.heatmap.max_sigma, 0.01, 1.0),
        intensity: s.f32("intensity", d.heatmap.intensity, 0.05, 10.0),
        threshold: s.f32("threshold", d.heatmap.threshold, 0.001, 0.9),
        softness: s.f32("softness", d.heatmap.softness, 0.001, 2.0),
        resolution_divisor: s.u32("resolution_divisor", d.heatmap.resolution_divisor, 2, 16),
        fixation_seconds: s.f32("fixation_seconds", d.heatmap.fixation_seconds, 0.1, 30.0),
    };
    if heatmap.max_sigma < heatmap.min_sigma {
        s.warn(format!(
            "heatmap.max_sigma ({}) is smaller than heatmap.min_sigma ({}); using min_sigma for both",
            heatmap.max_sigma, heatmap.min_sigma
        ));
        heatmap.max_sigma = heatmap.min_sigma;
    }
    s.finish();

    let mut s = Section::new(root, "calibration", warnings);
    let calibration = CalibrationConfig {
        points: s.parse("points", d.calibration.points, |v| match v.as_integer() {
            Some(n @ (5 | 9 | 13)) => Ok(n as u32),
            Some(n) => Err(format!("{n} is not supported (expected 5, 9 or 13)")),
            None => Err("expected an integer (5, 9 or 13)".to_string()),
        }),
        margin: s.f32("margin", d.calibration.margin, 0.02, 0.3),
        intro_seconds: s.f32("intro_seconds", d.calibration.intro_seconds, 0.0, 15.0),
        travel_seconds: s.f32("travel_seconds", d.calibration.travel_seconds, 0.2, 5.0),
        collect_seconds: s.f32("collect_seconds", d.calibration.collect_seconds, 0.3, 10.0),
        result_seconds: s.f32("result_seconds", d.calibration.result_seconds, 0.5, 30.0),
        compute_timeout_seconds: s.f32("compute_timeout_seconds", d.calibration.compute_timeout_seconds, 1.0, 300.0),
        backdrop_alpha: s.f32("backdrop_alpha", d.calibration.backdrop_alpha, 0.0, 1.0),
        reference_timeout_seconds: s.f32("reference_timeout_seconds", d.calibration.reference_timeout_seconds, 1.0, 120.0),
    };
    s.finish();

    let mut s = Section::new(root, "hotkeys", warnings);
    let hotkeys = HotkeysConfig {
        calibrate: s.hotkey("calibrate", d.hotkeys.calibrate),
        toggle_heatmap: s.hotkey("toggle_heatmap", d.hotkeys.toggle_heatmap),
        toggle_preview: s.hotkey("toggle_preview", d.hotkeys.toggle_preview),
        quit: s.hotkey("quit", d.hotkeys.quit),
    };
    let all = [
        ("calibrate", hotkeys.calibrate),
        ("toggle_heatmap", hotkeys.toggle_heatmap),
        ("toggle_preview", hotkeys.toggle_preview),
        ("quit", hotkeys.quit),
    ];
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            if all[i].1 == all[j].1 {
                s.warn(format!(
                    "hotkeys.{} and hotkeys.{} are both {}; only the first will work",
                    all[i].0, all[j].0, all[i].1
                ));
            }
        }
    }
    s.finish();

    let mut s = Section::new(root, "camera", warnings);
    let camera = CameraConfig {
        device: s.parse("device", d.camera.device.clone(), |v| match v {
            Value::String(s) if !s.trim().is_empty() => Ok(s.trim().to_string()),
            Value::Integer(n) if *n >= 0 => Ok(n.to_string()),
            _ => Err("expected \"default\", a device index or a name".to_string()),
        }),
    };
    let retired = s.retired(RETIRED_CAMERA_KEYS);
    if !retired.is_empty() {
        notes.push(format!(
            "config: [camera] {} no longer used; the camera mode is chosen automatically (the largest up to 1920x1080 at 30 fps). You can delete {}.",
            if retired.len() == 1 { format!("{} is", retired[0]) } else { format!("{} are", retired.join(", ")) },
            if retired.len() == 1 { "it" } else { "them" }
        ));
    }
    s.finish();

    let mut s = Section::new(root, "tracking", warnings);
    let t = &d.tracking;
    let mut tracking = TrackingConfig {
        smoothing: s.f32("smoothing", t.smoothing, 0.0, 0.99),
        face_detect_hz: s.f32("face_detect_hz", t.face_detect_hz, 0.5, 30.0),
        min_confidence: s.f32("min_confidence", t.min_confidence, 0.0, 1.0),
        covariance_scale: s.f32("covariance_scale", t.covariance_scale, 0.1, 25.0),
        lower_priority: s.bool("lower_priority", t.lower_priority),
        anchor_lost_ncc: s.f32("anchor_lost_ncc", t.anchor_lost_ncc, 0.2, 0.95),
        anchor_good_ncc: s.f32("anchor_good_ncc", t.anchor_good_ncc, 0.25, 0.99),
        min_eye_quality: s.f32("min_eye_quality", t.min_eye_quality, 0.0, 1.0),
        blink_ratio: s.f32("blink_ratio", t.blink_ratio, 0.1, 0.95),
        reference_frames: s.u32("reference_frames", t.reference_frames, 3, 60),
        max_coast_seconds: s.f32("max_coast_seconds", t.max_coast_seconds, 0.0, 3.0),
        face_box_eye_y: s.f32("face_box_eye_y", t.face_box_eye_y, 0.15, 0.65),
        face_box_eye_dx: s.f32("face_box_eye_dx", t.face_box_eye_dx, 0.1, 0.4),
        calibration_min_confidence: s.f32("calibration_min_confidence", t.calibration_min_confidence, 0.0, 1.0),
        calibration_max_error: s.f32("calibration_max_error", t.calibration_max_error, 0.02, 1.0),
        calibration_min_points: s.u32("calibration_min_points", t.calibration_min_points, 3, 13),
        parallax_gain: s.f32("parallax_gain", t.parallax_gain, 0.0, 2.0),
        max_parallax_shift: s.f32("max_parallax_shift", t.max_parallax_shift, 0.0, 2.0),
        use_parallax: s.bool("use_parallax", t.use_parallax),
    };
    if tracking.anchor_good_ncc <= tracking.anchor_lost_ncc {
        s.warn(format!(
            "tracking.anchor_good_ncc ({}) must be above tracking.anchor_lost_ncc ({}); using {}",
            tracking.anchor_good_ncc,
            tracking.anchor_lost_ncc,
            (tracking.anchor_lost_ncc + 0.05).min(0.99)
        ));
        tracking.anchor_good_ncc = (tracking.anchor_lost_ncc + 0.05).min(0.99);
    }
    s.finish();

    let mut s = Section::new(root, "simulate", warnings);
    let simulate = SimulateConfig {
        noise: s.f32("noise", d.simulate.noise, 0.0, 0.5),
        sigma: s.f32("sigma", d.simulate.sigma, 0.001, 0.5),
        rate_hz: s.f32("rate_hz", d.simulate.rate_hz, 1.0, 240.0),
        calibration_error: s.f32("calibration_error", d.simulate.calibration_error, 0.0, 0.5),
    };
    s.finish();

    let mut s = Section::new(root, "debug", warnings);
    let folder = |v: &Value| match v {
        Value::String(p) if p.trim().is_empty() => Ok(None),
        Value::String(p) => Ok(Some(PathBuf::from(p.trim()))),
        other => Err(format!("expected a folder path string (\"\" = off), found {}", other.type_str())),
    };
    let debug = DebugConfig {
        record_dir: s.parse("record_dir", d.debug.record_dir.clone(), folder),
        record_frame_every: s.u32("record_frame_every", d.debug.record_frame_every, 1, 10_000),
        record_max_mb: s.u32("record_max_mb", d.debug.record_max_mb, 10, 1_000_000),
        record_seconds_after: s.f32("record_seconds_after", d.debug.record_seconds_after, 0.0, 3600.0),
        record_raw_dir: s.parse("record_raw_dir", d.debug.record_raw_dir.clone(), folder),
        record_raw_max_mb: s.u32("record_raw_max_mb", d.debug.record_raw_max_mb, 10, 1_000_000),
    };
    s.finish();

    Config { overlay, heatmap, calibration, hotkeys, camera, tracking, simulate, debug }
}

fn parse_monitor(v: &Value) -> Result<MonitorSelect, String> {
    match v {
        Value::String(s) if s.eq_ignore_ascii_case("primary") => Ok(MonitorSelect::Primary),
        Value::String(s) => s
            .trim()
            .parse::<usize>()
            .map(MonitorSelect::Index)
            .map_err(|_| format!("expected \"primary\" or a monitor index, found \"{s}\"")),
        Value::Integer(n) if *n >= 0 => Ok(MonitorSelect::Index(*n as usize)),
        Value::Integer(n) => Err(format!("monitor index {n} is negative")),
        other => Err(format!("expected \"primary\" or a monitor index, found {}", other.type_str())),
    }
}

/// Reads keys from one section, tracking which keys were consumed and collecting warnings.
struct Section<'a> {
    name: &'static str,
    table: Option<&'a Table>,
    seen: BTreeSet<&'static str>,
    warnings: &'a mut Vec<String>,
}

impl<'a> Section<'a> {
    fn new(root: &'a Table, name: &'static str, warnings: &'a mut Vec<String>) -> Self {
        let table = root.get(name).and_then(Value::as_table);
        Self { name, table, seen: BTreeSet::new(), warnings }
    }

    fn warn(&mut self, msg: String) {
        self.warnings.push(msg);
    }

    fn get(&mut self, key: &'static str) -> Option<&'a Value> {
        self.seen.insert(key);
        self.table.and_then(|t| t.get(key))
    }

    fn parse<T>(&mut self, key: &'static str, default: T, f: impl FnOnce(&Value) -> Result<T, String>) -> T {
        let Some(v) = self.get(key) else { return default };
        match f(v) {
            Ok(x) => x,
            Err(e) => {
                let name = self.name;
                self.warn(format!("{name}.{key}: {e}; using the default"));
                default
            }
        }
    }

    fn number(&mut self, key: &'static str) -> Option<Result<f64, String>> {
        let v = self.get(key)?;
        Some(match v {
            Value::Integer(n) => Ok(*n as f64),
            Value::Float(x) if x.is_finite() => Ok(*x),
            Value::Float(x) => Err(format!("{x} is not a finite number")),
            other => Err(format!("expected a number, found {}", other.type_str())),
        })
    }

    fn f32(&mut self, key: &'static str, default: f32, min: f32, max: f32) -> f32 {
        let name = self.name;
        match self.number(key) {
            None => default,
            Some(Err(e)) => {
                self.warn(format!("{name}.{key}: {e}; using the default {default}"));
                default
            }
            Some(Ok(x)) => {
                let clamped = x.clamp(f64::from(min), f64::from(max)) as f32;
                if x < f64::from(min) || x > f64::from(max) {
                    self.warn(format!("{name}.{key} = {x} is outside {min}..={max}; clamped to {clamped}"));
                }
                clamped
            }
        }
    }

    fn u32(&mut self, key: &'static str, default: u32, min: u32, max: u32) -> u32 {
        let name = self.name;
        let Some(v) = self.get(key) else { return default };
        match v {
            Value::Integer(n) => {
                let clamped = (*n).clamp(i64::from(min), i64::from(max)) as u32;
                if *n < i64::from(min) || *n > i64::from(max) {
                    self.warn(format!("{name}.{key} = {n} is outside {min}..={max}; clamped to {clamped}"));
                }
                clamped
            }
            other => {
                self.warn(format!(
                    "{name}.{key}: expected an integer, found {}; using the default {default}",
                    other.type_str()
                ));
                default
            }
        }
    }

    fn bool(&mut self, key: &'static str, default: bool) -> bool {
        self.parse(key, default, |v| {
            v.as_bool().ok_or_else(|| format!("expected true or false, found {}", v.type_str()))
        })
    }

    fn hotkey(&mut self, key: &'static str, default: Hotkey) -> Hotkey {
        self.parse(key, default, |v| {
            let s = v.as_str().ok_or_else(|| format!("expected a string like \"Ctrl+Alt+C\", found {}", v.type_str()))?;
            let h = parse_hotkey(s).map_err(|e| format!("\"{s}\": {e}"))?;
            if h.modifiers.is_empty() {
                return Err(format!(
                    "\"{s}\" has no modifier; a global hotkey without Ctrl/Alt/Shift/Win would block that key in every app"
                ));
            }
            Ok(h)
        })
    }

    /// Marks keys that older versions used as known (no "unknown key" warning) and returns the
    /// ones present, in `keys` order.
    fn retired(&mut self, keys: &[&'static str]) -> Vec<&'static str> {
        keys.iter().copied().filter(|k| self.get(k).is_some()).collect()
    }

    fn finish(self) {
        let Some(table) = self.table else { return };
        for key in table.keys() {
            if !self.seen.contains(key.as_str()) {
                self.warnings.push(format!("unknown key `{}.{key}` ignored", self.name));
            }
        }
    }
}

fn fmt_f32(x: f32) -> String {
    // Debug formatting is the shortest representation that round-trips and always has a
    // decimal point (so TOML sees a float).
    format!("{x:?}")
}

/// The documented default config file. Every key is present with its default value.
pub fn default_config_text() -> String {
    let d = Config::default();
    let mut s = String::new();
    let o = &d.overlay;
    let h = &d.heatmap;
    let c = &d.calibration;
    let k = &d.hotkeys;
    let cam = &d.camera;
    let sim = &d.simulate;
    let t = &d.tracking;
    let dbg = &d.debug;
    let colormaps: Vec<_> = ColormapKind::ALL.iter().map(|k| k.name()).collect();
    let _ = write!(
        s,
        r#"# gaze-overlay configuration.
# Edit and restart the app to apply. Delete this file to get the defaults back.
# Invalid values fall back to their defaults (see gaze-overlay.log next to this file).

[overlay]
# Which monitor to cover: "primary" or an index from `gaze-overlay --list-monitors`.
monitor = "primary"
# Overall heatmap opacity, 0.0 - 1.0.
opacity = {opacity}
# Heatmap colours: {colormaps}.
colormap = "{colormap}"
# Draw a small ring where you are looking right now.
show_gaze_ring = {ring}
# GPU choice: "auto" (the GPU driving the monitor), "low-power" or "high-performance".
power_preference = "{power}"
# Frame-rate cap while the overlay is animating (10 - 240). It renders nothing when idle.
max_fps = {max_fps}
# Hide the window completely while there is nothing to draw.
hide_when_idle = {hide}
# DIAGNOSTIC ONLY. true = mouse clicks pass through the overlay to the game. Set false only to
# check whether click-through is what hides the overlay on your system; while false the
# overlay swallows every click on its monitor.
click_through = {click_through}
# Camera preview (Ctrl+Alt+P by default) height as a fraction of the monitor height
# (0.1 - 0.6). It sits in the bottom-right corner, above the taskbar.
preview_height = {preview_height}

[heatmap]
# Seconds for the heat to fade to ~37% (exponential time constant).
decay_seconds = {decay}
# Smallest blob size (standard deviation) as a fraction of screen height. Keeps a very
# confident estimate from turning into a pinpoint.
min_sigma = {min_sigma}
# Largest blob size, fraction of screen height.
max_sigma = {max_sigma}
# Heat added by a steady, confident gaze (its long-run peak). Colours are scaled to it, so
# this mostly decides how soon heat crosses `threshold` and becomes visible.
intensity = {intensity}
# Heat below this is fully transparent...
threshold = {threshold}
# ...and it fades in over this much additional heat.
softness = {softness}
# The heat buffer is 1/N of the screen resolution per axis (2 - 16).
resolution_divisor = {divisor}
# Seconds of steady looking that reach the warm upper part of the colormap (3/4 of the way
# up). Shorter glances stay in the cool colours; longer stares get hotter but never turn into
# a flat white blob. Lower = hotter heatmap.
fixation_seconds = {fixation}

[calibration]
# Number of targets: 5, 9 or 13.
points = {points}
# Distance of the outer targets from the screen edge, fraction of the screen.
margin = {margin}
# Seconds of instructions before the first target.
intro_seconds = {intro}
# Seconds for the target to move and your eyes to settle (no samples taken).
travel_seconds = {travel}
# Seconds of looking at each target while samples are collected.
collect_seconds = {collect}
# Seconds the result card stays up.
result_seconds = {result}
# Give up waiting for the calibration result after this many seconds.
compute_timeout_seconds = {timeout}
# Darkness of the backdrop during calibration, 0.0 - 1.0.
backdrop_alpha = {backdrop}
# The first (centre) dot waits up to this many seconds for your eyes to be found before the
# run gives up (1 - 120).
reference_timeout_seconds = {ref_timeout}

[hotkeys]
# Global hotkeys: modifiers (Ctrl, Alt, Shift, Win) plus one key, e.g. "Ctrl+Shift+F9".
calibrate = "{hk_cal}"
toggle_heatmap = "{hk_heat}"
toggle_preview = "{hk_prev}"
quit = "{hk_quit}"

[camera]
# "default" (first camera), an index from `gaze-overlay --list-cameras` ("0", "1", ...) or
# part of the camera's name, e.g. "Logitech".
device = "{device}"
# The capture mode is chosen automatically: the largest the camera offers up to 1920x1080
# that runs at 30 fps (24 if none does), uncompressed (NV12, YUY2) before MJPG. The log and
# the camera preview show what was chosen and the frame rate actually delivered.

# Tuning for the eye tracker. The defaults have only been tested on synthetic faces, so the
# first real session may need adjusting here. Record a session ([debug] below) before guessing.
[tracking]
# Smoothing of the gaze point: 0.0 = jittery but fast, 0.99 = very smooth but laggy.
smoothing = {smoothing}
# Windows face detections per second while tracking (it also runs at once when tracking is
# lost). Higher = faster recovery, more CPU.
face_detect_hz = {face_hz}
# Estimates less confident than this (0.0 - 1.0) are not drawn. Raise it if stray blobs
# appear when you look away or blink.
min_confidence = {min_conf}
# Multiplies the uncertainty of every estimate: 4.0 = blobs twice as wide, 0.25 = half.
covariance_scale = {cov_scale}
# Run tracking below normal thread priority so the game always gets the CPU first.
lower_priority = {lower_prio}
# Head anchor (skin between the eyes) match quality, 0 - 1: below anchor_lost_ncc tracking is
# lost; at anchor_good_ncc it is fully trusted. The match already allows for light that is
# brighter on one side of the face; lower both a little only if tracking keeps dropping and
# the preview's "anchor" number stays low.
anchor_lost_ncc = {lost_ncc}
anchor_good_ncc = {good_ncc}
# Minimum iris-detection quality (0 - 1) for an eye to be used. Lower it if eyes are rarely
# found (small face in the image, glasses); raise it if the gaze point is very noisy.
min_eye_quality = {eye_q}
# An eye counts as closed below this fraction of its normal openness.
blink_ratio = {blink}
# Camera frames averaged at the first calibration dot to learn your head's reference.
reference_frames = {ref_frames}
# Seconds the gaze point is held through a blink or a lost frame.
max_coast_seconds = {coast}
# Where the eyes sit inside the box Windows' face detector draws, used to find them: eye line
# as a fraction of the box height from the top, and each eye's distance from the box centre as
# a fraction of the box width. Check with the camera preview (Ctrl+Alt+P by default).
face_box_eye_y = {eye_y}
face_box_eye_dx = {eye_dx}
# Calibration: samples below this tracking confidence are discarded...
calibration_min_confidence = {cal_conf}
# ...a calibration worse than this mean error (fraction of the screen) is rejected...
calibration_max_error = {cal_err_max}
# ...and at least this many dots must give usable data.
calibration_min_points = {cal_points}
# Head-rotation correction, measured from the nose. It is strong (a small nose movement moves
# the gaze a lot), so camera noise on the nose shows up as gaze jitter. If the gaze point
# jitters or swims when you move your head, lower parallax_gain (1.0 = full correction,
# 0.0 = none; 0.0 - 2.0).
parallax_gain = {px_gain}
# Largest shift the head-rotation correction may apply, fraction of the screen per axis
# (0.0 - 2.0). Turning towards a screen corner legitimately needs about 0.5.
max_parallax_shift = {px_shift}
# false = ignore head rotation entirely: calibrations are fitted without it and the correction
# of a saved one is switched off. Calibrate again after changing this.
use_parallax = {use_px}

[simulate]
# Settings for `gaze-overlay --simulate` (gaze follows the mouse cursor).
# Position noise (standard deviation), fraction of screen height.
noise = {noise}
# Reported uncertainty (standard deviation), fraction of screen height.
sigma = {sigma}
# Gaze estimates per second.
rate_hz = {rate}
# Mean error the fake calibration reports, in normalized screen units.
calibration_error = {cal_err}

[debug]
# Record each calibration and the following record_seconds_after seconds for offline
# diagnosis: a CSV of per-frame tracking data plus every Nth camera frame as a PGM image.
# "" = off. Use single quotes for Windows paths, e.g. record_dir = 'C:\gaze-recordings'.
# `gaze-overlay --record <DIR>` does the same for one run.
record_dir = "{record_dir}"
record_frame_every = {rec_every}
# Stop writing once the folder holds this many megabytes (images stop first).
record_max_mb = {rec_mb}
record_seconds_after = {rec_after}
# Raw recording for offline work on the tracker: during each calibration run EVERY camera frame
# is saved (gray image plus its two colour planes, as PGM) with a CSV row saying which dot was
# showing. About 3.1 MB per 1080p frame (93 MB/s at 30 fps): some 2.8 GB for a 30 s run. Runs
# never stop early in this mode. Takes precedence over record_dir. `gaze-overlay --record-raw
# <DIR>` does the same for one run. "" = off.
record_raw_dir = "{raw_dir}"
# Stop a raw recording once it holds this many megabytes (per run). A disk slower than about
# 100 MB/s drops frames (counted in the CSV and the metadata) rather than slowing tracking.
record_raw_max_mb = {raw_mb}
"#,
        opacity = fmt_f32(o.opacity),
        colormaps = colormaps.join(", "),
        colormap = o.colormap.name(),
        ring = o.show_gaze_ring,
        power = o.power_preference.name(),
        max_fps = o.max_fps,
        hide = o.hide_when_idle,
        click_through = o.click_through,
        preview_height = fmt_f32(o.preview_height),
        fixation = fmt_f32(h.fixation_seconds),
        ref_timeout = fmt_f32(c.reference_timeout_seconds),
        raw_dir = dbg.record_raw_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default().replace('\\', "\\\\"),
        raw_mb = dbg.record_raw_max_mb,
        decay = fmt_f32(h.decay_seconds),
        min_sigma = fmt_f32(h.min_sigma),
        max_sigma = fmt_f32(h.max_sigma),
        intensity = fmt_f32(h.intensity),
        threshold = fmt_f32(h.threshold),
        softness = fmt_f32(h.softness),
        divisor = h.resolution_divisor,
        points = c.points,
        margin = fmt_f32(c.margin),
        intro = fmt_f32(c.intro_seconds),
        travel = fmt_f32(c.travel_seconds),
        collect = fmt_f32(c.collect_seconds),
        result = fmt_f32(c.result_seconds),
        timeout = fmt_f32(c.compute_timeout_seconds),
        backdrop = fmt_f32(c.backdrop_alpha),
        hk_cal = k.calibrate,
        hk_heat = k.toggle_heatmap,
        hk_prev = k.toggle_preview,
        hk_quit = k.quit,
        device = cam.device,
        smoothing = fmt_f32(t.smoothing),
        face_hz = fmt_f32(t.face_detect_hz),
        min_conf = fmt_f32(t.min_confidence),
        cov_scale = fmt_f32(t.covariance_scale),
        lower_prio = t.lower_priority,
        lost_ncc = fmt_f32(t.anchor_lost_ncc),
        good_ncc = fmt_f32(t.anchor_good_ncc),
        eye_q = fmt_f32(t.min_eye_quality),
        blink = fmt_f32(t.blink_ratio),
        ref_frames = t.reference_frames,
        coast = fmt_f32(t.max_coast_seconds),
        eye_y = fmt_f32(t.face_box_eye_y),
        eye_dx = fmt_f32(t.face_box_eye_dx),
        cal_conf = fmt_f32(t.calibration_min_confidence),
        cal_err_max = fmt_f32(t.calibration_max_error),
        cal_points = t.calibration_min_points,
        px_gain = fmt_f32(t.parallax_gain),
        px_shift = fmt_f32(t.max_parallax_shift),
        use_px = t.use_parallax,
        noise = fmt_f32(sim.noise),
        sigma = fmt_f32(sim.sigma),
        rate = fmt_f32(sim.rate_hz),
        cal_err = fmt_f32(sim.calibration_error),
        record_dir = dbg.record_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default().replace('\\', "\\\\"),
        rec_every = dbg.record_frame_every,
        rec_mb = dbg.record_max_mb,
        rec_after = fmt_f32(dbg.record_seconds_after),
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_text_round_trips_without_warnings() {
        let text = default_config_text();
        let (cfg, warnings) = parse_config(&text).expect("default text is valid TOML");
        assert!(warnings.is_empty(), "{warnings:#?}");
        assert_eq!(cfg, Config::default());
    }

    #[test]
    fn default_text_mentions_every_key() {
        // Every key the parser knows appears in the default text: parse it, then check that
        // the root and each section have exactly the expected number of keys.
        let table: Table = default_config_text().parse().unwrap();
        let expected = [
            ("overlay", 9),
            ("heatmap", 8),
            ("calibration", 9),
            ("hotkeys", 4),
            ("camera", 1),
            ("tracking", 19),
            ("simulate", 4),
            ("debug", 6),
        ];
        assert_eq!(table.len(), expected.len());
        for (section, n) in expected {
            assert_eq!(table.get(section).and_then(Value::as_table).unwrap().len(), n, "[{section}]");
        }
    }

    #[test]
    fn tracking_defaults_follow_gaze_core() {
        let d = Config::default();
        let tc = gaze_core::TrackerConfig::default();
        let cc = gaze_core::CalibrationConfig::default();
        assert_eq!(d.tracking.anchor_lost_ncc, tc.lost_ncc);
        assert_eq!(d.tracking.reference_frames, tc.reference_frames);
        assert_eq!(d.tracking.face_box_eye_y, tc.face_box.eye_y);
        assert_eq!(d.tracking.calibration_max_error, cc.max_mean_error);
        assert_eq!(d.tracking.calibration_min_points as usize, cc.min_targets);
        assert_eq!((d.tracking.parallax_gain, d.tracking.max_parallax_shift), (tc.parallax_gain, tc.max_parallax_shift));
        assert_eq!(d.tracking.use_parallax, cc.use_parallax);
        assert!(d.overlay.click_through);
        assert_eq!(d.debug.record_dir, None);
    }

    #[test]
    fn new_tracking_overlay_and_debug_keys_are_read() {
        let (cfg, w) = parse_config(
            r#"
            [overlay]
            click_through = false
            [tracking]
            smoothing = 0.7
            face_detect_hz = 10
            min_confidence = 0.3
            covariance_scale = 2.5
            lower_priority = false
            anchor_lost_ncc = 0.5
            anchor_good_ncc = 0.8
            min_eye_quality = 0.2
            blink_ratio = 0.5
            reference_frames = 20
            max_coast_seconds = 0.3
            face_box_eye_y = 0.4
            face_box_eye_dx = 0.22
            calibration_min_confidence = 0.25
            calibration_max_error = 0.15
            calibration_min_points = 5
            parallax_gain = 0.4
            max_parallax_shift = 0.3
            use_parallax = false
            [debug]
            record_dir = 'C:\gaze rec'
            record_frame_every = 5
            record_max_mb = 50
            record_seconds_after = 10
            "#,
        )
        .unwrap();
        assert!(w.is_empty(), "{w:#?}");
        assert!(!cfg.overlay.click_through);
        let t = &cfg.tracking;
        assert_eq!((t.smoothing, t.face_detect_hz, t.min_confidence, t.covariance_scale), (0.7, 10.0, 0.3, 2.5));
        assert!(!t.lower_priority);
        assert_eq!((t.anchor_lost_ncc, t.anchor_good_ncc, t.min_eye_quality, t.blink_ratio), (0.5, 0.8, 0.2, 0.5));
        assert_eq!((t.reference_frames, t.max_coast_seconds), (20, 0.3));
        assert_eq!((t.face_box_eye_y, t.face_box_eye_dx), (0.4, 0.22));
        assert_eq!((t.calibration_min_confidence, t.calibration_max_error, t.calibration_min_points), (0.25, 0.15, 5));
        assert_eq!((t.parallax_gain, t.max_parallax_shift, t.use_parallax), (0.4, 0.3, false));
        assert_eq!(cfg.debug.record_dir, Some(PathBuf::from("C:\\gaze rec")));
        assert_eq!((cfg.debug.record_frame_every, cfg.debug.record_max_mb, cfg.debug.record_seconds_after), (5, 50, 10.0));
        // Empty record_dir means off.
        let (cfg, w) = parse_config("[debug]\nrecord_dir = \"\"").unwrap();
        assert!(w.is_empty() && cfg.debug.record_dir.is_none());
    }

    #[test]
    fn keys_added_after_the_first_live_run() {
        let d = Config::default();
        assert_eq!(
            (d.calibration.reference_timeout_seconds, d.heatmap.fixation_seconds, d.overlay.preview_height),
            (10.0, 1.0, 0.25)
        );
        assert_eq!((d.debug.record_raw_dir.as_deref(), d.debug.record_raw_max_mb), (None, 4000));
        let (cfg, w) = parse_config(
            "[overlay]\npreview_height = 0.4\n[heatmap]\nfixation_seconds = 2\n[calibration]\nreference_timeout_seconds = 30\n[debug]\nrecord_raw_dir = 'D:\\raw'\nrecord_raw_max_mb = 3000",
        )
        .unwrap();
        assert!(w.is_empty(), "{w:#?}");
        assert_eq!((cfg.overlay.preview_height, cfg.heatmap.fixation_seconds, cfg.calibration.reference_timeout_seconds), (0.4, 2.0, 30.0));
        assert_eq!((cfg.debug.record_raw_dir, cfg.debug.record_raw_max_mb), (Some(PathBuf::from("D:\\raw")), 3000));
        let (cfg, w) = parse_config("[calibration]\nreference_timeout_seconds = 0\n[overlay]\npreview_height = 2\n[debug]\nrecord_raw_dir = 1").unwrap();
        assert_eq!((cfg.calibration.reference_timeout_seconds, cfg.overlay.preview_height, cfg.debug.record_raw_dir), (1.0, 0.6, None));
        assert_eq!(w.len(), 3, "{w:#?}");
        // A config written before these keys existed (every other key explicit) gets their
        // defaults without a warning.
        let old: String = default_config_text()
            .lines()
            .filter(|l| !["preview_height", "fixation_seconds", "reference_timeout_seconds", "record_raw_"].iter().any(|k| l.starts_with(k)))
            .map(|l| format!("{l}\n"))
            .collect();
        let (cfg, w) = parse_config(&old).unwrap();
        assert!(w.is_empty(), "{w:#?}");
        assert_eq!(cfg, d);
    }

    /// `[camera] width/height/fps` were removed (the mode is automatic). Old files that still
    /// set them load as before: no warning (so no banner), one note for the log.
    #[test]
    fn retired_camera_keys_are_ignored_with_one_note() {
        let old = "[camera]\ndevice = \"Logitech\"\nwidth = 1280\nheight = 720\nfps = 30\n";
        let (cfg, w, notes) = parse_config_with_notes(old).unwrap();
        assert!(w.is_empty(), "{w:#?}");
        assert_eq!(cfg.camera, CameraConfig { device: "Logitech".into() });
        assert_eq!(notes.len(), 1, "{notes:#?}");
        assert!(notes[0].contains("width, height, fps are no longer used") && notes[0].contains("automatically"), "{notes:#?}");
        // Bad values in them do not matter either.
        let (_, w, notes) = parse_config_with_notes("[camera]\nfps = \"fast\"").unwrap();
        assert!(w.is_empty(), "{w:#?}");
        assert!(notes[0].contains("fps is no longer used") && notes[0].contains("delete it"), "{notes:#?}");
        // The generated default no longer has them, and a current file has no notes.
        let text = default_config_text();
        assert!(!text.contains("\nwidth =") && !text.contains("\nfps ="));
        assert!(parse_config_with_notes(&text).unwrap().2.is_empty());
        // Unknown keys in [camera] still warn.
        let (_, w) = parse_config("[camera]\nresolution = 1080").unwrap();
        assert_eq!(w, ["unknown key `camera.resolution` ignored"]);
    }

    #[test]
    fn bad_tracking_values_warn_and_fall_back() {
        let (cfg, w) = parse_config(
            "[tracking]\nanchor_lost_ncc = 0.9\nanchor_good_ncc = 0.6\ncovariance_scale = 0\nreference_frames = \"many\"\n[debug]\nrecord_dir = 3",
        )
        .unwrap();
        let d = Config::default();
        assert_eq!(cfg.tracking.anchor_lost_ncc, 0.9);
        assert!((cfg.tracking.anchor_good_ncc - 0.95).abs() < 1e-6);
        assert_eq!(cfg.tracking.covariance_scale, 0.1);
        assert_eq!(cfg.tracking.reference_frames, d.tracking.reference_frames);
        assert_eq!(cfg.debug.record_dir, None);
        assert_eq!(w.len(), 4, "{w:#?}");
        for key in ["tracking.anchor_good_ncc", "tracking.covariance_scale", "tracking.reference_frames", "debug.record_dir"] {
            assert!(w.iter().any(|m| m.starts_with(key)), "missing warning for {key}: {w:#?}");
        }
    }

    #[test]
    fn parallax_keys_are_validated() {
        let d = Config::default();
        let (cfg, w) = parse_config("[tracking]\nparallax_gain = -1\nmax_parallax_shift = 5\nuse_parallax = \"no\"").unwrap();
        assert_eq!(cfg.tracking.parallax_gain, 0.0);
        assert_eq!(cfg.tracking.max_parallax_shift, 2.0);
        assert_eq!(cfg.tracking.use_parallax, d.tracking.use_parallax);
        assert_eq!(w.len(), 3, "{w:#?}");
        for key in ["tracking.parallax_gain", "tracking.max_parallax_shift", "tracking.use_parallax"] {
            assert!(w.iter().any(|m| m.starts_with(key)), "missing warning for {key}: {w:#?}");
        }
        let (cfg, w) = parse_config("[tracking]\nparallax_gain = nan").unwrap();
        assert_eq!((cfg.tracking.parallax_gain, w.len()), (d.tracking.parallax_gain, 1));
        // The generated file documents them with their defaults.
        let text = default_config_text();
        for key in ["parallax_gain = 1.0", "max_parallax_shift = 1.0", "use_parallax = true"] {
            assert!(text.contains(key), "{key} missing from the default config");
        }
    }

    #[test]
    fn default_text_round_trips_with_a_record_dir() {
        // A Windows path written into the generated text must survive TOML escaping.
        let mut d = Config::default();
        d.debug.record_dir = Some(PathBuf::from("C:\\Users\\me\\rec"));
        let text = default_config_text().replace("record_dir = \"\"", "record_dir = \"C:\\\\Users\\\\me\\\\rec\"");
        let (cfg, w) = parse_config(&text).unwrap();
        assert!(w.is_empty(), "{w:#?}");
        assert_eq!(cfg.debug.record_dir, d.debug.record_dir);
    }

    #[test]
    fn empty_file_is_all_defaults() {
        let (cfg, warnings) = parse_config("").unwrap();
        assert!(warnings.is_empty());
        assert_eq!(cfg, Config::default());
    }

    #[test]
    fn values_are_read() {
        let (cfg, warnings) = parse_config(
            r#"
            [overlay]
            monitor = 1
            opacity = 0.5
            colormap = "Glow"
            show_gaze_ring = false
            power_preference = "high-performance"
            [heatmap]
            decay_seconds = 4
            resolution_divisor = 4
            [calibration]
            points = 9
            [hotkeys]
            calibrate = "ctrl+shift+f9"
            [camera]
            device = 2
            fps = 60
            [tracking]
            smoothing = 0.25
            "#,
        )
        .unwrap();
        assert!(warnings.is_empty(), "{warnings:#?}");
        assert_eq!(cfg.overlay.monitor, MonitorSelect::Index(1));
        assert_eq!(cfg.overlay.opacity, 0.5);
        assert_eq!(cfg.overlay.colormap, ColormapKind::Glow);
        assert!(!cfg.overlay.show_gaze_ring);
        assert_eq!(cfg.overlay.power_preference, PowerPreferenceSetting::HighPerformance);
        assert_eq!(cfg.heatmap.decay_seconds, 4.0);
        assert_eq!(cfg.heatmap.resolution_divisor, 4);
        assert_eq!(cfg.calibration.points, 9);
        assert_eq!(cfg.hotkeys.calibrate.to_string(), "Ctrl+Shift+F9");
        assert_eq!(cfg.camera.device, "2");
        assert_eq!(cfg.tracking.smoothing, 0.25);
        // Untouched keys keep defaults.
        assert_eq!(cfg.heatmap.min_sigma, Config::default().heatmap.min_sigma);
        let (cfg, _) = parse_config("[overlay]\nmonitor = \"2\"").unwrap();
        assert_eq!(cfg.overlay.monitor, MonitorSelect::Index(2));
        let (cfg, _) = parse_config("[overlay]\nmonitor = \"PRIMARY\"").unwrap();
        assert_eq!(cfg.overlay.monitor, MonitorSelect::Primary);
    }

    fn warnings_for(text: &str) -> (Config, Vec<String>) {
        parse_config(text).unwrap()
    }

    #[test]
    fn out_of_range_is_clamped_with_named_warning() {
        let (cfg, w) = warnings_for("[overlay]\nopacity = 1.7\n[heatmap]\nresolution_divisor = 100\ndecay_seconds = -3");
        assert_eq!(cfg.overlay.opacity, 1.0);
        assert_eq!(cfg.heatmap.resolution_divisor, 16);
        assert_eq!(cfg.heatmap.decay_seconds, 0.1);
        assert_eq!(w.len(), 3, "{w:#?}");
        assert!(w[0].contains("overlay.opacity"));
        assert!(w.iter().any(|m| m.contains("heatmap.resolution_divisor")));
        assert!(w.iter().any(|m| m.contains("heatmap.decay_seconds")));
    }

    #[test]
    fn wrong_types_and_bad_values_fall_back() {
        let (cfg, w) = warnings_for(
            r#"
            [overlay]
            opacity = "lots"
            colormap = "jet"
            show_gaze_ring = 1
            power_preference = "turbo"
            monitor = -1
            [calibration]
            points = 7
            [hotkeys]
            calibrate = "Ctrl+Banana"
            quit = "Q"
            "#,
        );
        let d = Config::default();
        assert_eq!(cfg.overlay, d.overlay);
        assert_eq!(cfg.calibration.points, 13);
        assert_eq!(cfg.hotkeys, d.hotkeys);
        assert_eq!(w.len(), 8, "{w:#?}");
        for key in [
            "overlay.opacity",
            "overlay.colormap",
            "overlay.show_gaze_ring",
            "overlay.power_preference",
            "overlay.monitor",
            "calibration.points",
            "hotkeys.calibrate",
            "hotkeys.quit",
        ] {
            assert!(w.iter().any(|m| m.starts_with(key)), "missing warning for {key}: {w:#?}");
        }
    }

    #[test]
    fn nan_and_inf_rejected() {
        let (cfg, w) = warnings_for("[heatmap]\nintensity = nan\nthreshold = inf");
        assert_eq!(cfg.heatmap.intensity, Config::default().heatmap.intensity);
        assert_eq!(cfg.heatmap.threshold, Config::default().heatmap.threshold);
        assert_eq!(w.len(), 2);
    }

    #[test]
    fn unknown_keys_and_sections_warn() {
        let (cfg, w) = warnings_for("top = 1\n[overlay]\nopacityy = 0.3\n[extra]\nx = 1");
        assert_eq!(cfg, Config::default());
        assert_eq!(w.len(), 3, "{w:#?}");
        assert!(w.iter().any(|m| m.contains("`overlay.opacityy`")));
        assert!(w.iter().any(|m| m.contains("`top`")));
        assert!(w.iter().any(|m| m.contains("`extra`")));
    }

    #[test]
    fn section_of_wrong_type_warns() {
        let (cfg, w) = warnings_for("overlay = 3");
        assert_eq!(cfg, Config::default());
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("overlay"));
    }

    #[test]
    fn sigma_order_and_duplicate_hotkeys() {
        let (cfg, w) = warnings_for("[heatmap]\nmin_sigma = 0.1\nmax_sigma = 0.05");
        assert_eq!(cfg.heatmap.max_sigma, 0.1);
        assert_eq!(w.len(), 1);
        let (_, w) = warnings_for("[hotkeys]\nquit = \"Ctrl+Alt+C\"");
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("hotkeys.calibrate") && w[0].contains("hotkeys.quit"));
    }

    #[test]
    fn invalid_toml_is_an_error() {
        let e = parse_config("[overlay\nopacity = ").unwrap_err();
        assert!(e.contains("TOML"), "{e}");
    }

    #[test]
    fn load_or_create_writes_and_reads_back() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-test-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub").join("config.toml");
        let first = load_or_create(&path);
        assert!(first.created && first.error.is_none() && first.warnings.is_empty());
        assert_eq!(first.config, Config::default());
        let second = load_or_create(&path);
        assert!(!second.created && second.error.is_none() && second.warnings.is_empty());
        assert_eq!(second.config, Config::default());
        std::fs::write(&path, "this is = = not toml").unwrap();
        let third = load_or_create(&path);
        assert!(third.error.is_some());
        assert_eq!(third.config, Config::default());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
