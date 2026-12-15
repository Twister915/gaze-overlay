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

/// `[tracking] engine`: which eye tracker runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineSetting {
    /// The face-landmark tracker when its model loads, otherwise the classical one.
    #[default]
    Auto,
    /// The face-landmark tracker (the classical one, with a banner, if it cannot run).
    Landmarks,
    /// The classical tracker (head anchor and pupil fit).
    Classical,
}

impl EngineSetting {
    /// Config-file spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Landmarks => "landmarks",
            Self::Classical => "classical",
        }
    }
}

/// `[tracking] posture_model`: how the landmark tracker's calibration treats head pose (its
/// two presets, `gaze_landmarks::PostureModel::STEADY` and `SHARP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PostureModelSetting {
    /// Vertical gaze from geometry: steadier when you lean back, sit lower or nod (the
    /// library's default).
    #[default]
    Steady,
    /// Head turns and nods fitted freely: sharpest while you sit as during calibration.
    Sharp,
}

impl PostureModelSetting {
    /// Config-file spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::Steady => "steady",
            Self::Sharp => "sharp",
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
    /// How much wider (less certain) estimates are dimmed: the exponent of the splat's
    /// `(min_sigma² / (σ₁σ₂))` peak factor, 0 = not at all, 1 = same total mass (see
    /// [`crate::heatmap`]).
    pub uncertainty_dimming: f32,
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
    /// The head-movement step at the end of each run (landmark tracker): seconds of looking at
    /// the centre dot while moving the head; 0 = off.
    pub head_movement_seconds: f32,
}

/// `[hotkeys]`
#[derive(Debug, Clone, PartialEq)]
pub struct HotkeysConfig {
    /// Start/cancel calibration.
    pub calibrate: Hotkey,
    /// Quick re-centre (three dots) of the calibration in use.
    pub recenter: Hotkey,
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

/// `[tracking]` — which tracker, and tuning knobs of the camera pipeline (see the generated
/// config file for what each does).
#[derive(Debug, Clone, PartialEq)]
pub struct TrackingConfig {
    /// Which eye tracker runs.
    pub engine: EngineSetting,
    /// The face-landmark model file; `None` = [`crate::engine::DEFAULT_LANDMARK_MODEL`] next to
    /// the executable, then in the current folder. A relative path is looked up the same way.
    pub landmark_model: Option<PathBuf>,
    /// How the landmark tracker's calibration treats head pose.
    pub posture_model: PostureModelSetting,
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

/// `[phone] source`: where the live gaze comes from. Never changed by the app on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GazeSource {
    /// The webcam tracker.
    #[default]
    Webcam,
    /// The iPhone (needs `[phone] enabled`).
    Iphone,
}

impl GazeSource {
    /// Config-file spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::Webcam => "webcam",
            Self::Iphone => "iphone",
        }
    }
}

/// `[phone]` — the optional iPhone input (off by default; nothing listens on the network while
/// it is off).
#[derive(Debug, Clone, PartialEq)]
pub struct PhoneConfig {
    /// Listen for the paired iPhone on the local network.
    pub enabled: bool,
    /// UDP port (it is part of the pairing code).
    pub port: u32,
    /// Where the live gaze comes from.
    pub source: GazeSource,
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
    /// `[phone]`
    pub phone: PhoneConfig,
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
                uncertainty_dimming: crate::heatmap::DEFAULT_UNCERTAINTY_DIMMING,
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
                head_movement_seconds: 10.0,
            },
            hotkeys: HotkeysConfig {
                calibrate: parse_hotkey("Ctrl+Alt+C").expect("valid default"),
                recenter: parse_hotkey("Ctrl+Alt+R").expect("valid default"),
                toggle_heatmap: parse_hotkey("Ctrl+Alt+H").expect("valid default"),
                toggle_preview: parse_hotkey("Ctrl+Alt+P").expect("valid default"),
                quit: parse_hotkey("Ctrl+Alt+Q").expect("valid default"),
            },
            camera: CameraConfig { device: "default".to_string() },
            tracking: TrackingConfig {
                engine: EngineSetting::Auto,
                landmark_model: None,
                posture_model: PostureModelSetting::Steady,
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
            phone: PhoneConfig { enabled: false, port: u32::from(gaze_phone::DEFAULT_PORT), source: GazeSource::Webcam },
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
/// versions that are no longer used, values an older template pinned).
pub fn parse_config_with_notes(text: &str) -> Result<(Config, Vec<String>, Vec<String>), String> {
    let table: Table = text.parse::<Table>().map_err(|e| format!("config is not valid TOML: {e}"))?;
    let mut warnings = Vec::new();
    let mut notes = Vec::new();
    // Files without the current template's first line were written by the old template (or by
    // hand): their copies of old defaults are dropped (see `OLD_TEMPLATE_DEFAULTS`).
    let unpinned = if text.contains(TEMPLATE_MARKER) { Vec::new() } else { old_template_defaults_in(&table) };
    let config = config_from_table(&table, &unpinned, &mut warnings, &mut notes);
    if !unpinned.is_empty() {
        notes.push(unpinned_note(&table, &unpinned));
    }
    Ok((config, warnings, notes))
}

/// The sections, in file order.
pub const SECTIONS: [&str; 9] = ["overlay", "heatmap", "calibration", "hotkeys", "camera", "tracking", "phone", "simulate", "debug"];

/// What a key holds, with its valid range: the parser reads numbers through this table, and the
/// settings window builds its controls and checks input from it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KeyKind {
    /// A number, clamped to `min..=max`.
    Float {
        /// Smallest value.
        min: f32,
        /// Largest value.
        max: f32,
    },
    /// A whole number, clamped to `min..=max`.
    Int {
        /// Smallest value.
        min: u32,
        /// Largest value.
        max: u32,
    },
    /// `true` or `false`.
    Bool,
    /// One of these strings.
    Choice(&'static [&'static str]),
    /// One of these whole numbers.
    IntChoice(&'static [u32]),
    /// A hotkey such as `"Ctrl+Alt+C"` (with at least one modifier).
    Hotkey,
    /// `"primary"` or a monitor index.
    Monitor,
    /// `"default"`, a camera index or part of a camera name.
    Camera,
    /// An `.onnx` file path (`""` = the default location).
    ModelFile,
    /// A folder path (`""` = off).
    Folder,
}

/// Which part of the app a key matters for (the settings window labels the others).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyScope {
    /// The overlay or both trackers.
    General,
    /// The classical tracker only (the landmark tracker has its own values).
    Classical,
    /// The landmark tracker only.
    Landmarks,
    /// Demo mode (`--simulate`) only.
    Demo,
    /// Recording for offline diagnosis.
    Recording,
    /// The iPhone input.
    Phone,
}

impl KeyScope {
    /// For the settings window's "Applies to" column.
    pub fn label(self) -> &'static str {
        match self {
            Self::General => "Both trackers",
            Self::Classical => "Classical tracker only",
            Self::Landmarks => "Landmark tracker only",
            Self::Demo => "Demo mode",
            Self::Recording => "Recording",
            Self::Phone => "iPhone input",
        }
    }
}

/// How a running app takes a changed key into account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Apply {
    /// Read every frame or at the next calibration: nothing to do.
    Live,
    /// Upload the new colour map.
    Colormap,
    /// Move the overlay to another monitor.
    Monitor,
    /// Recreate the overlay window and its renderer (a fraction of a second).
    Renderer,
    /// Re-register the global hotkeys.
    Hotkeys,
    /// Hand the tracker the new value while it runs.
    Tuning,
    /// Restart the gaze backend (camera and tracker).
    Backend,
    /// Restart the backend when it is the demo (mouse) one; nothing otherwise.
    Demo,
}

/// One config key.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeySpec {
    /// `[section]`.
    pub section: &'static str,
    /// The key.
    pub key: &'static str,
    /// Type and range.
    pub kind: KeyKind,
    /// What it matters for.
    pub scope: KeyScope,
    /// How a change takes effect.
    pub apply: Apply,
    /// One line for the settings window.
    pub help: &'static str,
}

impl KeySpec {
    /// `section.key`.
    pub fn name(&self) -> String {
        format!("{}.{}", self.section, self.key)
    }
}

/// Spelling of `[overlay] power_preference`.
pub const POWER_PREFERENCES: &[&str] = &["auto", "low-power", "high-performance"];
/// Spelling of `[tracking] engine`.
pub const ENGINES: &[&str] = &["auto", "landmarks", "classical"];
/// Spelling of `[overlay] colormap` (the names of [`ColormapKind::ALL`]).
pub const COLORMAPS: &[&str] = &["inferno", "viridis", "glow"];
/// `[calibration] points`.
pub const CALIBRATION_POINTS: &[u32] = &[5, 9, 13];
/// Spelling of `[tracking] posture_model`.
pub const POSTURE_MODELS: &[&str] = &["steady", "sharp"];
/// Spelling of `[phone] source`.
pub const GAZE_SOURCES: &[&str] = &["webcam", "iphone"];

/// Every key the parser reads, in file order.
pub const KEYS: &[KeySpec] = {
    use Apply::*;
    use KeyKind::*;
    use KeyScope::{Classical as C, Demo as D, General as G, Landmarks as L, Phone as P, Recording as R};
    const fn k(section: &'static str, key: &'static str, kind: KeyKind, scope: KeyScope, apply: Apply, help: &'static str) -> KeySpec {
        KeySpec { section, key, kind, scope, apply, help }
    }
    const fn f(min: f32, max: f32) -> KeyKind {
        Float { min, max }
    }
    const fn i(min: u32, max: u32) -> KeyKind {
        Int { min, max }
    }
    &[
        k("overlay", "monitor", KeyKind::Monitor, G, Apply::Monitor, "Which monitor the overlay covers: \"primary\" or a monitor number."),
        k("overlay", "opacity", f(0.0, 1.0), G, Live, "How solid the heatmap looks: 0 = invisible, 1 = fully solid where the heat is highest."),
        k("overlay", "colormap", Choice(COLORMAPS), G, Colormap, "Heatmap colours."),
        k("overlay", "show_gaze_ring", Bool, G, Live, "Draw a small ring where you are looking right now."),
        k("overlay", "power_preference", Choice(POWER_PREFERENCES), G, Renderer, "Which GPU draws the overlay: the one driving the monitor (auto), the integrated or the discrete one."),
        k("overlay", "max_fps", i(10, 240), G, Live, "Most overlay redraws per second while it changes (lower saves a little GPU time)."),
        k("overlay", "hide_when_idle", Bool, G, Live, "Hide the overlay window completely while there is nothing to draw."),
        k("overlay", "click_through", Bool, G, Renderer, "DIAGNOSTIC ONLY: false makes the overlay swallow every mouse click on its monitor."),
        k("overlay", "preview_height", f(0.1, 0.6), G, Live, "Camera preview height as a fraction of the monitor height."),
        k("heatmap", "decay_seconds", f(0.1, 60.0), G, Live, "How long the heat lingers: seconds until a spot has faded to about a third."),
        k("heatmap", "min_sigma", f(0.005, 0.3), G, Live, "Smallest spot size, as a fraction of the screen height."),
        k("heatmap", "max_sigma", f(0.01, 1.0), G, Live, "Largest spot size, as a fraction of the screen height."),
        k("heatmap", "intensity", f(0.05, 10.0), G, Live, "Heat a steady, confident look adds; mainly moves where the faint edge of a spot ends."),
        k("heatmap", "threshold", f(0.001, 0.9), G, Live, "Heat below this level is not drawn at all."),
        k("heatmap", "softness", f(0.001, 2.0), G, Live, "How gradually faint heat fades in above that level."),
        k("heatmap", "resolution_divisor", i(2, 16), G, Renderer, "Heatmap detail: it is computed at 1/N of the screen resolution (higher = less GPU work, blurrier)."),
        k("heatmap", "fixation_seconds", f(0.1, 30.0), G, Live, "Seconds of steady looking that reach the warm colours (lower = hotter heatmap)."),
        k("heatmap", "uncertainty_dimming", f(0.0, 1.0), G, Live, "When the tracker is unsure where you look, its spot is drawn bigger; this also makes it fainter: 0 = only bigger, 1 = bigger and much fainter."),
        k("calibration", "points", IntChoice(CALIBRATION_POINTS), G, Backend, "Number of calibration dots."),
        k("calibration", "margin", f(0.02, 0.3), G, Live, "Distance of the outer dots from the screen edge, fraction of the screen."),
        k("calibration", "intro_seconds", f(0.0, 15.0), G, Live, "Seconds of instructions before the first dot."),
        k("calibration", "travel_seconds", f(0.2, 5.0), G, Live, "Seconds for a dot to move and your eyes to settle."),
        k("calibration", "collect_seconds", f(0.3, 10.0), G, Live, "Seconds of looking at each dot while samples are taken."),
        k("calibration", "result_seconds", f(0.5, 30.0), G, Live, "Seconds the result card stays up."),
        k("calibration", "compute_timeout_seconds", f(1.0, 300.0), G, Tuning, "Give up waiting for the calibration result after this many seconds."),
        k("calibration", "backdrop_alpha", f(0.0, 1.0), G, Live, "Darkness of the backdrop during calibration."),
        k("calibration", "reference_timeout_seconds", f(1.0, 120.0), G, Live, "How long the first dot waits for your eyes to be found."),
        k("calibration", "head_movement_seconds", f(0.0, 30.0), L, Live, "The last step of each calibration: seconds of looking at the centre dot while moving your head (0 = skip it)."),
        k("hotkeys", "calibrate", Hotkey, G, Hotkeys, "Start or cancel calibration."),
        k("hotkeys", "recenter", Hotkey, L, Hotkeys, "Quick re-centre: three dots that reduce an offset of the calibration after the camera or you moved a little."),
        k("hotkeys", "toggle_heatmap", Hotkey, G, Hotkeys, "Show or hide the heatmap."),
        k("hotkeys", "toggle_preview", Hotkey, G, Hotkeys, "Show or hide the camera preview."),
        k("hotkeys", "quit", Hotkey, G, Hotkeys, "Quit gaze-overlay."),
        k("camera", "device", Camera, G, Backend, "\"default\" (the first camera), a camera number or part of the camera's name."),
        k("tracking", "engine", Choice(ENGINES), G, Backend, "Which eye tracker runs: auto (the landmark model when it loads), landmarks or classical."),
        k("tracking", "landmark_model", ModelFile, G, Backend, "The face-landmark model file (empty = the one in the app's models folder)."),
        k("tracking", "posture_model", Choice(POSTURE_MODELS), L, Tuning, "When you move your head: steady = the heatmap moves less when you lean back, sit lower or nod; sharp = a little more precise while you sit as you did when calibrating."),
        k("tracking", "smoothing", f(0.0, 0.99), G, Tuning, "Smoothing of the gaze point: 0 = jittery but fast, 0.99 = very smooth but laggy."),
        k("tracking", "face_detect_hz", f(0.5, 30.0), G, Tuning, "How often per second Windows looks for your face while tracking (more costs CPU)."),
        k("tracking", "min_confidence", f(0.0, 1.0), G, Tuning, "Moments when the tracker is less sure than this are not drawn (0 = draw everything)."),
        k("tracking", "covariance_scale", f(0.1, 25.0), G, Tuning, "Makes every spot bigger or smaller (4 = twice as wide)."),
        k("tracking", "lower_priority", Bool, G, Backend, "Run tracking below normal thread priority so the game gets the CPU first."),
        k("tracking", "anchor_lost_ncc", f(0.2, 0.95), C, Backend, "How closely the patch between the eyes must still match its first look before tracking counts as lost."),
        k("tracking", "anchor_good_ncc", f(0.25, 0.99), C, Backend, "How closely that patch must match to be fully trusted."),
        k("tracking", "min_eye_quality", f(0.0, 1.0), C, Backend, "How clearly an iris must be found for that eye to be used."),
        k("tracking", "blink_ratio", f(0.1, 0.95), C, Backend, "An eye counts as closed below this fraction of its normal openness."),
        k("tracking", "reference_frames", i(3, 60), C, Backend, "Camera frames averaged at the first calibration dot."),
        k("tracking", "max_coast_seconds", f(0.0, 3.0), G, Backend, "Seconds the gaze point is held through a blink or a lost frame."),
        k("tracking", "face_box_eye_y", f(0.15, 0.65), C, Backend, "Eye line in the Windows face box, fraction of its height from the top."),
        k("tracking", "face_box_eye_dx", f(0.1, 0.4), C, Backend, "Each eye's distance from the face-box centre, fraction of its width."),
        k("tracking", "calibration_min_confidence", f(0.0, 1.0), G, Backend, "During calibration, measurements the tracker is less sure of than this are left out."),
        k("tracking", "calibration_max_error", f(0.02, 1.0), C, Backend, "A calibration that is off by more than this on average (fraction of the screen) is refused."),
        k("tracking", "calibration_min_points", i(3, 13), G, Backend, "Calibration dots that must give usable data."),
        k("tracking", "parallax_gain", f(0.0, 2.0), C, Backend, "Strength of the head-rotation correction (1 = full, 0 = none)."),
        k("tracking", "max_parallax_shift", f(0.0, 2.0), C, Backend, "Largest shift the head-rotation correction may apply, fraction of the screen."),
        k("tracking", "use_parallax", Bool, G, Backend, "Use head rotation at all (calibrate again after changing this)."),
        k("phone", "enabled", Bool, P, Tuning, "Listen on the local network for the paired iPhone (off: the app uses no network at all)."),
        k("phone", "port", i(1024, 65535), P, Tuning, "UDP port the iPhone sends to; it is part of the pairing code, so pair again after changing it."),
        k("phone", "source", Choice(GAZE_SOURCES), P, Tuning, "Where the heatmap's gaze comes from: the webcam or the iPhone. Never switched automatically."),
        k("simulate", "noise", f(0.0, 0.5), D, Demo, "How much the demo gaze point wobbles, as a fraction of the screen height."),
        k("simulate", "sigma", f(0.001, 0.5), D, Demo, "How unsure the demo gaze claims to be (its spot size), as a fraction of the screen height."),
        k("simulate", "rate_hz", f(1.0, 240.0), D, Demo, "Gaze estimates per second."),
        k("simulate", "calibration_error", f(0.0, 0.5), D, Demo, "The error the demo calibration pretends to have."),
        k("debug", "record_dir", Folder, R, Backend, "Session recording: each calibration plus the seconds after it (CSV and every Nth frame). Empty = off."),
        k("debug", "record_frame_every", i(1, 10_000), R, Backend, "Session recording saves every Nth camera frame."),
        k("debug", "record_max_mb", i(10, 1_000_000), R, Backend, "Session recording stops at this many megabytes."),
        k("debug", "record_seconds_after", f(0.0, 3600.0), R, Backend, "Session recording keeps going this many seconds after a calibration."),
        k("debug", "record_raw_dir", Folder, R, Backend, "Every-frame recording of each calibration run (about 2.8 GB per run). Empty = off."),
        k("debug", "record_raw_max_mb", i(10, 1_000_000), R, Backend, "Every-frame recording stops at this many megabytes per run."),
    ]
};

/// The table entry for `section.key`.
pub fn key_spec(section: &str, key: &str) -> Option<&'static KeySpec> {
    KEYS.iter().find(|k| k.section == section && k.key == key)
}

/// Quotes `s` as a TOML string: a literal string (`'...'`, no escapes) when it has backslashes
/// (Windows paths) and can be one, otherwise a basic string with escapes.
pub fn toml_string(s: &str) -> String {
    if s.contains('\\') && !s.contains('\'') && !s.chars().any(char::is_control) {
        return format!("'{s}'");
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn path_text(p: Option<&Path>) -> String {
    toml_string(&p.map(|p| p.display().to_string()).unwrap_or_default())
}

/// The TOML text of `section.key` in `cfg` (as it would be written after `key = `), or `None`
/// for a key not in [`KEYS`].
pub fn value_text(cfg: &Config, section: &str, key: &str) -> Option<String> {
    let (o, h, c, k, t, s, d) = (&cfg.overlay, &cfg.heatmap, &cfg.calibration, &cfg.hotkeys, &cfg.tracking, &cfg.simulate, &cfg.debug);
    let f = |x: f32| fmt_f32(x);
    Some(match (section, key) {
        ("overlay", "monitor") => match o.monitor {
            MonitorSelect::Primary => toml_string("primary"),
            MonitorSelect::Index(i) => i.to_string(),
        },
        ("overlay", "opacity") => f(o.opacity),
        ("overlay", "colormap") => toml_string(o.colormap.name()),
        ("overlay", "show_gaze_ring") => o.show_gaze_ring.to_string(),
        ("overlay", "power_preference") => toml_string(o.power_preference.name()),
        ("overlay", "max_fps") => o.max_fps.to_string(),
        ("overlay", "hide_when_idle") => o.hide_when_idle.to_string(),
        ("overlay", "click_through") => o.click_through.to_string(),
        ("overlay", "preview_height") => f(o.preview_height),
        ("heatmap", "decay_seconds") => f(h.decay_seconds),
        ("heatmap", "min_sigma") => f(h.min_sigma),
        ("heatmap", "max_sigma") => f(h.max_sigma),
        ("heatmap", "intensity") => f(h.intensity),
        ("heatmap", "threshold") => f(h.threshold),
        ("heatmap", "softness") => f(h.softness),
        ("heatmap", "resolution_divisor") => h.resolution_divisor.to_string(),
        ("heatmap", "fixation_seconds") => f(h.fixation_seconds),
        ("heatmap", "uncertainty_dimming") => f(h.uncertainty_dimming),
        ("calibration", "points") => c.points.to_string(),
        ("calibration", "margin") => f(c.margin),
        ("calibration", "intro_seconds") => f(c.intro_seconds),
        ("calibration", "travel_seconds") => f(c.travel_seconds),
        ("calibration", "collect_seconds") => f(c.collect_seconds),
        ("calibration", "result_seconds") => f(c.result_seconds),
        ("calibration", "compute_timeout_seconds") => f(c.compute_timeout_seconds),
        ("calibration", "backdrop_alpha") => f(c.backdrop_alpha),
        ("calibration", "reference_timeout_seconds") => f(c.reference_timeout_seconds),
        ("calibration", "head_movement_seconds") => f(c.head_movement_seconds),
        ("hotkeys", "calibrate") => toml_string(&k.calibrate.to_string()),
        ("hotkeys", "recenter") => toml_string(&k.recenter.to_string()),
        ("hotkeys", "toggle_heatmap") => toml_string(&k.toggle_heatmap.to_string()),
        ("hotkeys", "toggle_preview") => toml_string(&k.toggle_preview.to_string()),
        ("hotkeys", "quit") => toml_string(&k.quit.to_string()),
        ("camera", "device") => toml_string(&cfg.camera.device),
        ("tracking", "engine") => toml_string(t.engine.name()),
        ("tracking", "landmark_model") => path_text(t.landmark_model.as_deref()),
        ("tracking", "posture_model") => toml_string(t.posture_model.name()),
        ("tracking", "smoothing") => f(t.smoothing),
        ("tracking", "face_detect_hz") => f(t.face_detect_hz),
        ("tracking", "min_confidence") => f(t.min_confidence),
        ("tracking", "covariance_scale") => f(t.covariance_scale),
        ("tracking", "lower_priority") => t.lower_priority.to_string(),
        ("tracking", "anchor_lost_ncc") => f(t.anchor_lost_ncc),
        ("tracking", "anchor_good_ncc") => f(t.anchor_good_ncc),
        ("tracking", "min_eye_quality") => f(t.min_eye_quality),
        ("tracking", "blink_ratio") => f(t.blink_ratio),
        ("tracking", "reference_frames") => t.reference_frames.to_string(),
        ("tracking", "max_coast_seconds") => f(t.max_coast_seconds),
        ("tracking", "face_box_eye_y") => f(t.face_box_eye_y),
        ("tracking", "face_box_eye_dx") => f(t.face_box_eye_dx),
        ("tracking", "calibration_min_confidence") => f(t.calibration_min_confidence),
        ("tracking", "calibration_max_error") => f(t.calibration_max_error),
        ("tracking", "calibration_min_points") => t.calibration_min_points.to_string(),
        ("tracking", "parallax_gain") => f(t.parallax_gain),
        ("tracking", "max_parallax_shift") => f(t.max_parallax_shift),
        ("tracking", "use_parallax") => t.use_parallax.to_string(),
        ("simulate", "noise") => f(s.noise),
        ("simulate", "sigma") => f(s.sigma),
        ("simulate", "rate_hz") => f(s.rate_hz),
        ("simulate", "calibration_error") => f(s.calibration_error),
        ("debug", "record_dir") => path_text(d.record_dir.as_deref()),
        ("debug", "record_frame_every") => d.record_frame_every.to_string(),
        ("debug", "record_max_mb") => d.record_max_mb.to_string(),
        ("debug", "record_seconds_after") => f(d.record_seconds_after),
        ("debug", "record_raw_dir") => path_text(d.record_raw_dir.as_deref()),
        ("debug", "record_raw_max_mb") => d.record_raw_max_mb.to_string(),
        ("phone", "enabled") => cfg.phone.enabled.to_string(),
        ("phone", "port") => cfg.phone.port.to_string(),
        ("phone", "source") => toml_string(cfg.phone.source.name()),
        _ => return None,
    })
}

/// The range of a [`KeyKind::Float`] key (the parser's clamp).
fn float_range(section: &str, key: &str) -> (f32, f32) {
    match key_spec(section, key).map(|k| k.kind) {
        Some(KeyKind::Float { min, max }) => (min, max),
        other => panic!("{section}.{key} is not a number key in KEYS ({other:?})"),
    }
}

/// The range of a [`KeyKind::Int`] key.
fn int_range(section: &str, key: &str) -> (u32, u32) {
    match key_spec(section, key).map(|k| k.kind) {
        Some(KeyKind::Int { min, max }) => (min, max),
        other => panic!("{section}.{key} is not a whole-number key in KEYS ({other:?})"),
    }
}

/// `[camera]` keys of earlier versions: the capture mode is now chosen automatically.
const RETIRED_CAMERA_KEYS: &[&str] = &["width", "height", "fps"];

/// First line of the generated file. Its presence means the file was written by the current
/// template, where tuning keys are commented out, so every active key is the user's choice.
pub const TEMPLATE_MARKER: &str = "# gaze-overlay configuration (template 2).";

/// A value an old template wrote.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Old {
    /// A number (integer or float; compared numerically, exactly).
    N(f64),
    /// A boolean.
    B(bool),
    /// A string.
    S(&'static str),
}

/// Every key the first template (all versions before template 2) wrote uncommented that the
/// current one leaves commented out, with every value any of those versions wrote for it.
/// Frozen: keys added later were never pinned. In a file without [`TEMPLATE_MARKER`] a key
/// holding exactly one of these values is treated as unset, so it follows the code's default
/// from now on (e.g. `face_box_eye_y` 0.36, then 0.425 in gaze-core).
const OLD_TEMPLATE_DEFAULTS: &[(&str, &str, &[Old])] = {
    use Old::{B, N, S};
    &[
        ("overlay", "show_gaze_ring", &[B(true)]),
        ("overlay", "power_preference", &[S("auto")]),
        ("overlay", "max_fps", &[N(60.0)]),
        ("overlay", "hide_when_idle", &[B(true)]),
        ("overlay", "click_through", &[B(true)]),
        ("overlay", "preview_height", &[N(0.25)]),
        ("heatmap", "decay_seconds", &[N(2.5)]),
        ("heatmap", "min_sigma", &[N(0.035)]),
        ("heatmap", "max_sigma", &[N(0.35)]),
        ("heatmap", "intensity", &[N(1.0)]),
        ("heatmap", "threshold", &[N(0.06)]),
        ("heatmap", "softness", &[N(0.12)]),
        ("heatmap", "resolution_divisor", &[N(8.0)]),
        ("heatmap", "fixation_seconds", &[N(1.0)]),
        ("calibration", "points", &[N(13.0)]),
        ("calibration", "margin", &[N(0.08)]),
        ("calibration", "intro_seconds", &[N(2.5), N(4.0)]),
        ("calibration", "travel_seconds", &[N(0.8)]),
        ("calibration", "collect_seconds", &[N(1.0)]),
        ("calibration", "result_seconds", &[N(3.0)]),
        ("calibration", "compute_timeout_seconds", &[N(20.0)]),
        ("calibration", "backdrop_alpha", &[N(0.6)]),
        ("calibration", "reference_timeout_seconds", &[N(10.0)]),
        ("tracking", "smoothing", &[N(0.5)]),
        ("tracking", "face_detect_hz", &[N(6.0)]),
        ("tracking", "min_confidence", &[N(0.15)]),
        ("tracking", "covariance_scale", &[N(1.0)]),
        ("tracking", "lower_priority", &[B(true)]),
        ("tracking", "anchor_lost_ncc", &[N(0.55)]),
        ("tracking", "anchor_good_ncc", &[N(0.85)]),
        ("tracking", "min_eye_quality", &[N(0.25)]),
        ("tracking", "blink_ratio", &[N(0.55)]),
        ("tracking", "reference_frames", &[N(12.0)]),
        ("tracking", "max_coast_seconds", &[N(0.5)]),
        ("tracking", "face_box_eye_y", &[N(0.36), N(0.425)]),
        ("tracking", "face_box_eye_dx", &[N(0.25), N(0.215)]),
        ("tracking", "calibration_min_confidence", &[N(0.3)]),
        ("tracking", "calibration_max_error", &[N(0.2)]),
        ("tracking", "calibration_min_points", &[N(6.0)]),
        ("tracking", "parallax_gain", &[N(1.0)]),
        ("tracking", "max_parallax_shift", &[N(1.0)]),
        ("tracking", "use_parallax", &[B(true)]),
        ("simulate", "noise", &[N(0.012)]),
        ("simulate", "sigma", &[N(0.04)]),
        ("simulate", "rate_hz", &[N(30.0)]),
        ("simulate", "calibration_error", &[N(0.03)]),
        ("debug", "record_dir", &[S("")]),
        ("debug", "record_frame_every", &[N(10.0)]),
        ("debug", "record_max_mb", &[N(500.0)]),
        ("debug", "record_seconds_after", &[N(30.0)]),
        ("debug", "record_raw_dir", &[S("")]),
        ("debug", "record_raw_max_mb", &[N(2500.0), N(4000.0)]),
    ]
};

fn matches_old(v: &Value, old: Old) -> bool {
    match (v, old) {
        (Value::Integer(n), Old::N(x)) => *n as f64 == x,
        (Value::Float(f), Old::N(x)) => *f == x,
        (Value::Boolean(b), Old::B(x)) => *b == x,
        (Value::String(s), Old::S(x)) => s == x,
        _ => false,
    }
}

/// The keys of `root` that hold a value the old template wrote, as `(section, key)`.
/// The keys of `text` that hold a value an old template wrote, which the parser treats as
/// unset (empty for a current-template file or one that does not parse). The settings window
/// comments these out and adds [`TEMPLATE_MARKER`] the first time it writes such a file, so
/// from then on every active line means what it says (and a value the user picks there that
/// happens to equal an old default is not dropped).
pub fn unpinned_keys(text: &str) -> Vec<(&'static str, &'static str)> {
    if text.contains(TEMPLATE_MARKER) {
        return Vec::new();
    }
    text.parse::<Table>().map(|t| old_template_defaults_in(&t)).unwrap_or_default()
}

fn old_template_defaults_in(root: &Table) -> Vec<(&'static str, &'static str)> {
    OLD_TEMPLATE_DEFAULTS
        .iter()
        .filter(|(section, key, olds)| {
            root.get(section).and_then(Value::as_table).and_then(|t| t.get(key)).is_some_and(|v| olds.iter().any(|o| matches_old(v, *o)))
        })
        .map(|(s, k, _)| (*s, *k))
        .collect()
}

/// TOML-ish text of a value for the log.
fn show_value(v: &Value) -> String {
    match v {
        Value::String(s) => format!("\"{s}\""),
        Value::Integer(n) => n.to_string(),
        Value::Float(x) => format!("{x:?}"),
        Value::Boolean(b) => b.to_string(),
        other => other.type_str().to_string(),
    }
}

/// The one log line about keys whose old-template values were dropped.
fn unpinned_note(root: &Table, unpinned: &[(&'static str, &'static str)]) -> String {
    let defaults: Table = uncommented(&default_config_text()).parse().unwrap_or_default();
    let get = |t: &Table, s: &str, k: &str| t.get(s).and_then(Value::as_table).and_then(|t| t.get(k)).cloned();
    let mut changed = Vec::new();
    let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
    for &(section, key) in unpinned {
        match groups.last_mut() {
            Some((s, keys)) if *s == section => keys.push(key),
            _ => groups.push((section, vec![key])),
        }
        if let (Some(old), Some(new)) = (get(root, section, key), get(&defaults, section, key))
            && !same_value(&new, &old)
        {
            changed.push(format!("{section}.{key} {} -> {}", show_value(&old), show_value(&new)));
        }
    }
    let listed: Vec<String> = groups.iter().map(|(s, keys)| format!("[{s}] {}", keys.join(", "))).collect();
    let one = unpinned.len() == 1;
    let mut s = format!(
        "config: {} setting{} in config.toml still {} the value an older version wrote there, so {} the app's built-in default{}.",
        unpinned.len(),
        if one { "" } else { "s" },
        if one { "holds" } else { "hold" },
        if one { "it now follows" } else { "they now follow" },
        if one { "" } else { "s" },
    );
    if !changed.is_empty() {
        let _ = write!(s, " Default{} that changed since: {}.", if changed.len() == 1 { "" } else { "s" }, changed.join(", "));
    }
    let _ = write!(
        s,
        " {}: {}. Settings you changed are kept. To stop this note, delete config.toml (the new one lists these settings commented out) and set your changes again.",
        if one { "It is" } else { "They are" },
        listed.join("; ")
    );
    s
}

/// Two parsed values are the same number, boolean or string.
fn same_value(a: &Value, b: &Value) -> bool {
    let num = |v: &Value| match v {
        Value::Integer(n) => Some(*n as f64),
        Value::Float(x) => Some(*x),
        _ => None,
    };
    match (num(a), num(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// `text` with every commented-out setting (`# key = value`) made active.
fn uncommented(text: &str) -> String {
    text.lines()
        .map(|l| match l.strip_prefix("# ") {
            Some(rest) if is_setting_line(rest) => rest,
            _ => l,
        })
        .fold(String::with_capacity(text.len()), |mut s, l| {
            s.push_str(l);
            s.push('\n');
            s
        })
}

/// `key = ...` with a lower-case key.
fn is_setting_line(l: &str) -> bool {
    l.split_once(" = ").is_some_and(|(k, _)| !k.is_empty() && k.chars().all(|c| c.is_ascii_lowercase() || c == '_'))
}

fn config_from_table(root: &Table, unpinned: &[(&'static str, &'static str)], warnings: &mut Vec<String>, notes: &mut Vec<String>) -> Config {
    let d = Config::default();
    for (key, value) in root {
        if !SECTIONS.contains(&key.as_str()) {
            warnings.push(format!("unknown section or key `{key}` ignored"));
        } else if !value.is_table() {
            warnings.push(format!("`{key}` must be a section ([{key}]), found {}; using defaults", value.type_str()));
        }
    }
    let unpinned_in = |section: &str| -> Vec<&'static str> { unpinned.iter().filter(|(s, _)| *s == section).map(|(_, k)| *k).collect() };

    let mut s = Section::new(root, "overlay", warnings, unpinned_in("overlay"));
    let overlay = OverlayConfig {
        monitor: s.parse("monitor", d.overlay.monitor, parse_monitor),
        opacity: s.f32("opacity", d.overlay.opacity),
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
        max_fps: s.u32("max_fps", d.overlay.max_fps),
        hide_when_idle: s.bool("hide_when_idle", d.overlay.hide_when_idle),
        click_through: s.bool("click_through", d.overlay.click_through),
        preview_height: s.f32("preview_height", d.overlay.preview_height),
    };
    s.finish();

    let mut s = Section::new(root, "heatmap", warnings, unpinned_in("heatmap"));
    let mut heatmap = HeatmapConfig {
        decay_seconds: s.f32("decay_seconds", d.heatmap.decay_seconds),
        min_sigma: s.f32("min_sigma", d.heatmap.min_sigma),
        max_sigma: s.f32("max_sigma", d.heatmap.max_sigma),
        intensity: s.f32("intensity", d.heatmap.intensity),
        threshold: s.f32("threshold", d.heatmap.threshold),
        softness: s.f32("softness", d.heatmap.softness),
        resolution_divisor: s.u32("resolution_divisor", d.heatmap.resolution_divisor),
        fixation_seconds: s.f32("fixation_seconds", d.heatmap.fixation_seconds),
        uncertainty_dimming: s.f32("uncertainty_dimming", d.heatmap.uncertainty_dimming),
    };
    if heatmap.max_sigma < heatmap.min_sigma {
        s.warn(format!(
            "heatmap.max_sigma ({}) is smaller than heatmap.min_sigma ({}); using min_sigma for both",
            heatmap.max_sigma, heatmap.min_sigma
        ));
        heatmap.max_sigma = heatmap.min_sigma;
    }
    s.finish();

    let mut s = Section::new(root, "calibration", warnings, unpinned_in("calibration"));
    let calibration = CalibrationConfig {
        points: s.parse("points", d.calibration.points, |v| match v.as_integer() {
            Some(n @ (5 | 9 | 13)) => Ok(n as u32),
            Some(n) => Err(format!("{n} is not supported (expected 5, 9 or 13)")),
            None => Err("expected an integer (5, 9 or 13)".to_string()),
        }),
        margin: s.f32("margin", d.calibration.margin),
        intro_seconds: s.f32("intro_seconds", d.calibration.intro_seconds),
        travel_seconds: s.f32("travel_seconds", d.calibration.travel_seconds),
        collect_seconds: s.f32("collect_seconds", d.calibration.collect_seconds),
        result_seconds: s.f32("result_seconds", d.calibration.result_seconds),
        compute_timeout_seconds: s.f32("compute_timeout_seconds", d.calibration.compute_timeout_seconds),
        backdrop_alpha: s.f32("backdrop_alpha", d.calibration.backdrop_alpha),
        reference_timeout_seconds: s.f32("reference_timeout_seconds", d.calibration.reference_timeout_seconds),
        head_movement_seconds: s.f32("head_movement_seconds", d.calibration.head_movement_seconds),
    };
    s.finish();

    let mut s = Section::new(root, "hotkeys", warnings, unpinned_in("hotkeys"));
    let hotkeys = HotkeysConfig {
        calibrate: s.hotkey("calibrate", d.hotkeys.calibrate),
        recenter: s.hotkey("recenter", d.hotkeys.recenter),
        toggle_heatmap: s.hotkey("toggle_heatmap", d.hotkeys.toggle_heatmap),
        toggle_preview: s.hotkey("toggle_preview", d.hotkeys.toggle_preview),
        quit: s.hotkey("quit", d.hotkeys.quit),
    };
    let all = [
        ("calibrate", hotkeys.calibrate),
        ("recenter", hotkeys.recenter),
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

    let mut s = Section::new(root, "camera", warnings, unpinned_in("camera"));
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

    let mut s = Section::new(root, "tracking", warnings, unpinned_in("tracking"));
    let t = &d.tracking;
    let mut tracking = TrackingConfig {
        engine: s.parse("engine", t.engine, |v| match v.as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("auto") => Ok(EngineSetting::Auto),
            Some("landmarks" | "landmark") => Ok(EngineSetting::Landmarks),
            Some("classical") => Ok(EngineSetting::Classical),
            _ => Err("expected \"auto\", \"landmarks\" or \"classical\"".to_string()),
        }),
        landmark_model: s.parse("landmark_model", t.landmark_model.clone(), |v| match v {
            Value::String(p) if p.trim().is_empty() => Ok(None),
            Value::String(p) => {
                let path = PathBuf::from(p.trim());
                if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
                    Ok(Some(path))
                } else {
                    Err(format!("\"{}\" is not an .onnx model file", p.trim()))
                }
            }
            other => Err(format!("expected the path of the .onnx model (\"\" = the default location), found {}", other.type_str())),
        }),
        posture_model: s.parse("posture_model", t.posture_model, |v| match v.as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("steady") => Ok(PostureModelSetting::Steady),
            Some("sharp") => Ok(PostureModelSetting::Sharp),
            _ => Err("expected \"steady\" or \"sharp\"".to_string()),
        }),
        smoothing: s.f32("smoothing", t.smoothing),
        face_detect_hz: s.f32("face_detect_hz", t.face_detect_hz),
        min_confidence: s.f32("min_confidence", t.min_confidence),
        covariance_scale: s.f32("covariance_scale", t.covariance_scale),
        lower_priority: s.bool("lower_priority", t.lower_priority),
        anchor_lost_ncc: s.f32("anchor_lost_ncc", t.anchor_lost_ncc),
        anchor_good_ncc: s.f32("anchor_good_ncc", t.anchor_good_ncc),
        min_eye_quality: s.f32("min_eye_quality", t.min_eye_quality),
        blink_ratio: s.f32("blink_ratio", t.blink_ratio),
        reference_frames: s.u32("reference_frames", t.reference_frames),
        max_coast_seconds: s.f32("max_coast_seconds", t.max_coast_seconds),
        face_box_eye_y: s.f32("face_box_eye_y", t.face_box_eye_y),
        face_box_eye_dx: s.f32("face_box_eye_dx", t.face_box_eye_dx),
        calibration_min_confidence: s.f32("calibration_min_confidence", t.calibration_min_confidence),
        calibration_max_error: s.f32("calibration_max_error", t.calibration_max_error),
        calibration_min_points: s.u32("calibration_min_points", t.calibration_min_points),
        parallax_gain: s.f32("parallax_gain", t.parallax_gain),
        max_parallax_shift: s.f32("max_parallax_shift", t.max_parallax_shift),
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

    let mut s = Section::new(root, "phone", warnings, unpinned_in("phone"));
    let phone = PhoneConfig {
        enabled: s.bool("enabled", d.phone.enabled),
        port: s.u32("port", d.phone.port),
        source: s.parse("source", d.phone.source, |v| match v.as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("webcam") => Ok(GazeSource::Webcam),
            Some("iphone" | "phone") => Ok(GazeSource::Iphone),
            _ => Err("expected \"webcam\" or \"iphone\"".to_string()),
        }),
    };
    s.finish();

    let mut s = Section::new(root, "simulate", warnings, unpinned_in("simulate"));
    let simulate = SimulateConfig {
        noise: s.f32("noise", d.simulate.noise),
        sigma: s.f32("sigma", d.simulate.sigma),
        rate_hz: s.f32("rate_hz", d.simulate.rate_hz),
        calibration_error: s.f32("calibration_error", d.simulate.calibration_error),
    };
    s.finish();

    let mut s = Section::new(root, "debug", warnings, unpinned_in("debug"));
    let folder = |v: &Value| match v {
        Value::String(p) if p.trim().is_empty() => Ok(None),
        Value::String(p) => Ok(Some(PathBuf::from(p.trim()))),
        other => Err(format!("expected a folder path string (\"\" = off), found {}", other.type_str())),
    };
    let debug = DebugConfig {
        record_dir: s.parse("record_dir", d.debug.record_dir.clone(), folder),
        record_frame_every: s.u32("record_frame_every", d.debug.record_frame_every),
        record_max_mb: s.u32("record_max_mb", d.debug.record_max_mb),
        record_seconds_after: s.f32("record_seconds_after", d.debug.record_seconds_after),
        record_raw_dir: s.parse("record_raw_dir", d.debug.record_raw_dir.clone(), folder),
        record_raw_max_mb: s.u32("record_raw_max_mb", d.debug.record_raw_max_mb),
    };
    s.finish();

    Config { overlay, heatmap, calibration, hotkeys, camera, tracking, phone, simulate, debug }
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
    /// Keys read as absent: an old template's copies of old defaults.
    unpinned: Vec<&'static str>,
}

impl<'a> Section<'a> {
    fn new(root: &'a Table, name: &'static str, warnings: &'a mut Vec<String>, unpinned: Vec<&'static str>) -> Self {
        let table = root.get(name).and_then(Value::as_table);
        Self { name, table, seen: BTreeSet::new(), warnings, unpinned }
    }

    fn warn(&mut self, msg: String) {
        self.warnings.push(msg);
    }

    fn get(&mut self, key: &'static str) -> Option<&'a Value> {
        self.seen.insert(key);
        if self.unpinned.contains(&key) {
            return None;
        }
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

    /// A [`KeyKind::Float`] key, clamped to its range in [`KEYS`].
    fn f32(&mut self, key: &'static str, default: f32) -> f32 {
        let name = self.name;
        let (min, max) = float_range(name, key);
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

    /// A [`KeyKind::Int`] key, clamped to its range in [`KEYS`].
    fn u32(&mut self, key: &'static str, default: u32) -> u32 {
        let name = self.name;
        let (min, max) = int_range(name, key);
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

/// The documented default config file. Every key is present: the ones a user is expected to
/// set (monitor, opacity, colormap, hotkeys, camera, tracking engine) with their value, every
/// tuning key commented out with its current default (`# key = value`), so that defaults keep
/// coming from the code when they improve.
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
        r#"{marker}
# Edit and restart the app to apply. Delete this file to get the defaults back.
# Invalid values fall back to their defaults (see gaze-overlay.log next to this file).
#
# Settings that start with # are not set: the app uses its built-in default (the value
# shown), which an update may improve. To change one, delete the # and the space after it.

[overlay]
# Which monitor to cover: "primary" or an index from `gaze-overlay --list-monitors`.
monitor = "primary"
# Overall heatmap opacity, 0.0 - 1.0.
opacity = {opacity}
# Heatmap colours: {colormaps}.
colormap = "{colormap}"
# Draw a small ring where you are looking right now.
# show_gaze_ring = {ring}
# GPU choice: "auto" (the GPU driving the monitor), "low-power" or "high-performance".
# power_preference = "{power}"
# Frame-rate cap while the overlay is animating (10 - 240). It renders nothing when idle.
# max_fps = {max_fps}
# Hide the window completely while there is nothing to draw.
# hide_when_idle = {hide}
# DIAGNOSTIC ONLY. true = mouse clicks pass through the overlay to the game. Set false only to
# check whether click-through is what hides the overlay on your system; while false the
# overlay swallows every click on its monitor.
# click_through = {click_through}
# Camera preview (Ctrl+Alt+P by default) height as a fraction of the monitor height
# (0.1 - 0.6). It sits in the bottom-right corner, above the taskbar.
# preview_height = {preview_height}

[heatmap]
# Seconds for the heat to fade to ~37% (exponential time constant).
# decay_seconds = {decay}
# Smallest blob size (standard deviation) as a fraction of screen height. Keeps a very
# confident estimate from turning into a pinpoint.
# min_sigma = {min_sigma}
# Largest blob size, fraction of screen height.
# max_sigma = {max_sigma}
# Heat added by a steady, confident gaze (its long-run peak). Colours are scaled to it, so
# this mostly decides how soon heat crosses `threshold` and becomes visible.
# intensity = {intensity}
# Heat below this is fully transparent...
# threshold = {threshold}
# ...and it fades in over this much additional heat.
# softness = {softness}
# The heat buffer is 1/N of the screen resolution per axis (2 - 16).
# resolution_divisor = {divisor}
# Seconds of steady looking that reach the warm upper part of the colormap (3/4 of the way
# up). Shorter glances stay in the cool colours; longer stares get hotter but never turn into
# a flat white blob. Lower = hotter heatmap.
# fixation_seconds = {fixation}
# How much less certain estimates are dimmed (0.0 - 1.0). An uncertain estimate is drawn as a
# wider blob; this decides how much fainter it gets too. 0.0 = not at all (only the size shows
# the uncertainty), 1.0 = the same heat spread thinner (a wide blob may barely show).
# uncertainty_dimming = {dimming}

[calibration]
# Number of targets: 5, 9 or 13.
# points = {points}
# Distance of the outer targets from the screen edge, fraction of the screen.
# margin = {margin}
# Seconds of instructions before the first target.
# intro_seconds = {intro}
# Seconds for the target to move and your eyes to settle (no samples taken).
# travel_seconds = {travel}
# Seconds of looking at each target while samples are collected.
# collect_seconds = {collect}
# Seconds the result card stays up.
# result_seconds = {result}
# Give up waiting for the calibration result after this many seconds.
# compute_timeout_seconds = {timeout}
# Darkness of the backdrop during calibration, 0.0 - 1.0.
# backdrop_alpha = {backdrop}
# The first (centre) dot waits up to this many seconds for your eyes to be found before the
# run gives up (1 - 120).
# reference_timeout_seconds = {ref_timeout}
# The last step of each calibration (landmark tracker): you keep looking at the centre dot for
# this many seconds while slowly turning your head, nodding and leaning closer and back. It
# teaches the tracker what a head movement looks like without a change of gaze, so the heatmap
# moves less when you shift in your seat. 0 = skip the step (0 - 30).
# head_movement_seconds = {head_move}

[hotkeys]
# Global hotkeys: modifiers (Ctrl, Alt, Shift, Win) plus one key, e.g. "Ctrl+Shift+F9".
calibrate = "{hk_cal}"
# Quick re-centre (landmark tracker): three dots, about five seconds, that correct the
# calibration in use after the camera or you moved a little.
recenter = "{hk_recenter}"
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

[tracking]
# Which eye tracker to use: "auto" (the face-landmark model when it is found and loads,
# otherwise the classical tracker), "landmarks" or "classical". The log and the camera preview
# say which one runs.
engine = "{engine}"
# The face-landmark model file. "" = {default_model} in the app's folder (or in the current
# folder, or in a folder above the app's). A relative path is looked up the same way.
# landmark_model = "{landmark_model}"
# How the landmark tracker's calibration treats head pose: "steady" makes the heatmap move less
# when you lean back, sit lower or nod; "sharp" is a little more precise while you sit as you
# did when calibrating. Changing it refits the saved calibration runs at once (no new
# calibration needed).
# posture_model = "{posture_model}"
#
# Tuning. Settings marked "classical engine only" do nothing for the landmark tracker, which
# uses its own built-in values for those; the rest apply to both trackers. Record a session
# ([debug] below) before changing them.
# Smoothing of the gaze point: 0.0 = jittery but fast, 0.99 = very smooth but laggy.
# smoothing = {smoothing}
# Windows face detections per second while tracking (it also runs at once when tracking is
# lost). Higher = faster recovery, more CPU. The landmark tracker follows the face by itself:
# it uses this rate only while it is finding the face, and once a second otherwise.
# face_detect_hz = {face_hz}
# Estimates less confident than this (0.0 - 1.0) are not drawn. Raise it if stray blobs
# appear when you look away or blink.
# min_confidence = {min_conf}
# Multiplies the uncertainty of every estimate: 4.0 = blobs twice as wide, 0.25 = half.
# covariance_scale = {cov_scale}
# Run tracking below normal thread priority so the game always gets the CPU first.
# lower_priority = {lower_prio}
# Head anchor (skin between the eyes) match quality, 0 - 1: below anchor_lost_ncc tracking is
# lost; at anchor_good_ncc it is fully trusted. The match already allows for light that is
# brighter on one side of the face; lower both a little only if tracking keeps dropping and
# the preview's "anchor" number stays low. Classical engine only.
# anchor_lost_ncc = {lost_ncc}
# anchor_good_ncc = {good_ncc}
# Minimum iris-detection quality (0 - 1) for an eye to be used. Lower it if eyes are rarely
# found (small face in the image, glasses); raise it if the gaze point is very noisy.
# Classical engine only.
# min_eye_quality = {eye_q}
# An eye counts as closed below this fraction of its normal openness. Classical engine only.
# blink_ratio = {blink}
# Camera frames averaged at the first calibration dot to learn your head's reference.
# Classical engine only.
# reference_frames = {ref_frames}
# Seconds the gaze point is held through a blink or a lost frame.
# max_coast_seconds = {coast}
# Where the eyes sit inside the box Windows' face detector draws, used to find them: eye line
# as a fraction of the box height from the top, and each eye's distance from the box centre as
# a fraction of the box width. Check with the camera preview (Ctrl+Alt+P by default).
# Classical engine only.
# face_box_eye_y = {eye_y}
# face_box_eye_dx = {eye_dx}
# Calibration: samples below this tracking confidence are discarded...
# calibration_min_confidence = {cal_conf}
# ...a calibration worse than this mean error (fraction of the screen) is rejected (classical
# engine only: the landmark tracker refuses only a calibration no better than a guess)...
# calibration_max_error = {cal_err_max}
# ...and at least this many dots must give usable data.
# calibration_min_points = {cal_points}
# Head-rotation correction, measured from the nose. It is strong (a small nose movement moves
# the gaze a lot), so camera noise on the nose shows up as gaze jitter. If the gaze point
# jitters or swims when you move your head, lower parallax_gain (1.0 = full correction,
# 0.0 = none; 0.0 - 2.0). Classical engine only.
# parallax_gain = {px_gain}
# Largest shift the head-rotation correction may apply, fraction of the screen per axis
# (0.0 - 2.0). Turning towards a screen corner legitimately needs about 0.5. Classical engine
# only.
# max_parallax_shift = {px_shift}
# Set to false to ignore head rotation entirely: calibrations are fitted without it and the
# correction of a saved one is switched off (both trackers). Calibrate again after changing
# this.
# use_parallax = {use_px}

[phone]
# The optional iPhone input: the gaze-overlay iPhone app measures your face with the phone's
# TrueDepth camera and sends the measurements to this PC over the local network, encrypted and
# authenticated with the key of the pairing (Settings, iPhone tab). Off by default; while off
# the app opens no network socket at all.
# enabled = {phone_enabled}
# UDP port to listen on (1024 - 65535). It is part of the pairing code: pair again after
# changing it.
# port = {phone_port}
# Where the heatmap's gaze comes from: "webcam" or "iphone". The app never switches on its
# own; when the chosen source stops, the overlay says so. A calibration always measures both
# when the iPhone input is on, so you can compare them.
# source = "{phone_source}"

[simulate]
# Settings for `gaze-overlay --simulate` (gaze follows the mouse cursor).
# Position noise (standard deviation), fraction of screen height.
# noise = {noise}
# Reported uncertainty (standard deviation), fraction of screen height.
# sigma = {sigma}
# Gaze estimates per second.
# rate_hz = {rate}
# Mean error the fake calibration reports, in normalized screen units.
# calibration_error = {cal_err}

[debug]
# Record each calibration and the following record_seconds_after seconds for offline
# diagnosis: a CSV of per-frame tracking data plus every Nth camera frame as a PGM image.
# "" = off. Use single quotes for Windows paths, e.g. record_dir = 'C:\gaze-recordings'.
# `gaze-overlay --record <DIR>` does the same for one run.
# record_dir = "{record_dir}"
# record_frame_every = {rec_every}
# Stop writing once the folder holds this many megabytes (images stop first).
# record_max_mb = {rec_mb}
# record_seconds_after = {rec_after}
# Raw recording for offline work on the tracker: during each calibration run EVERY camera frame
# is saved (gray image plus its two colour planes, as PGM) with a CSV row saying which dot was
# showing. About 3.1 MB per 1080p frame (93 MB/s at 30 fps): some 2.8 GB for a 30 s run. Runs
# never stop early in this mode. Takes precedence over record_dir. `gaze-overlay --record-raw
# <DIR>` does the same for one run. "" = off.
# record_raw_dir = "{raw_dir}"
# Stop a raw recording once it holds this many megabytes (per run). A disk slower than about
# 100 MB/s drops frames (counted in the CSV and the metadata) rather than slowing tracking.
# record_raw_max_mb = {raw_mb}
"#,
        marker = TEMPLATE_MARKER,
        engine = t.engine.name(),
        default_model = crate::engine::DEFAULT_LANDMARK_MODEL.replace('/', "\\"),
        landmark_model = t.landmark_model.as_ref().map(|p| p.display().to_string()).unwrap_or_default().replace('\\', "\\\\"),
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
        dimming = fmt_f32(h.uncertainty_dimming),
        ref_timeout = fmt_f32(c.reference_timeout_seconds),
        head_move = fmt_f32(c.head_movement_seconds),
        posture_model = t.posture_model.name(),
        hk_recenter = k.recenter,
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
        phone_enabled = d.phone.enabled,
        phone_port = d.phone.port,
        phone_source = d.phone.source.name(),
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
pub(crate) mod tests {
    use super::*;

    /// Commented-out keys the first template never wrote (so never pinned).
    const ADDED_AFTER_TEMPLATE_1: &[&str] = &["landmark_model", "uncertainty_dimming", "head_movement_seconds", "posture_model", "enabled", "port", "source"];

    #[test]
    fn default_text_round_trips_without_warnings() {
        let text = default_config_text();
        let (cfg, warnings) = parse_config(&text).expect("default text is valid TOML");
        assert!(warnings.is_empty(), "{warnings:#?}");
        assert_eq!(cfg, Config::default());
    }

    #[test]
    fn default_text_mentions_every_key() {
        // Every key the parser knows appears in the default text (most commented out): parse it
        // with them made active, then check that the root and each section have exactly the
        // expected number of keys.
        let text = uncommented(&default_config_text());
        let table: Table = text.parse().unwrap();
        let expected = [
            ("overlay", 9),
            ("heatmap", 9),
            ("calibration", 10),
            ("hotkeys", 5),
            ("camera", 1),
            ("tracking", 22),
            ("phone", 3),
            ("simulate", 4),
            ("debug", 6),
        ];
        assert_eq!(table.len(), expected.len());
        for (section, n) in expected {
            assert_eq!(table.get(section).and_then(Value::as_table).unwrap().len(), n, "[{section}]");
        }
        // Uncommented, it still means the defaults, with no warning.
        let (cfg, w) = parse_config(&text).unwrap();
        assert!(w.is_empty(), "{w:#?}");
        assert_eq!(cfg, Config::default());
    }

    /// A config with every key away from its default (and in range).
    pub(crate) fn every_key_changed() -> Config {
        let mut c = Config::default();
        let o = &mut c.overlay;
        (o.monitor, o.opacity, o.colormap, o.show_gaze_ring) = (MonitorSelect::Index(1), 0.5, ColormapKind::Glow, false);
        (o.power_preference, o.max_fps, o.hide_when_idle, o.click_through, o.preview_height) = (PowerPreferenceSetting::LowPower, 30, false, false, 0.3);
        let h = &mut c.heatmap;
        (h.decay_seconds, h.min_sigma, h.max_sigma, h.intensity, h.threshold) = (4.0, 0.02, 0.5, 2.0, 0.1);
        (h.softness, h.resolution_divisor, h.fixation_seconds, h.uncertainty_dimming) = (0.2, 4, 2.0, 0.7);
        let k = &mut c.calibration;
        (k.points, k.margin, k.intro_seconds, k.travel_seconds, k.collect_seconds) = (9, 0.1, 2.0, 1.0, 1.5);
        (k.result_seconds, k.compute_timeout_seconds, k.backdrop_alpha, k.reference_timeout_seconds) = (5.0, 30.0, 0.4, 20.0);
        k.head_movement_seconds = 0.0;
        let hk = &mut c.hotkeys;
        hk.calibrate = parse_hotkey("Ctrl+Shift+F9").unwrap();
        hk.recenter = parse_hotkey("Ctrl+Shift+F8").unwrap();
        hk.toggle_heatmap = parse_hotkey("Alt+F10").unwrap();
        hk.toggle_preview = parse_hotkey("Win+Shift+P").unwrap();
        hk.quit = parse_hotkey("Ctrl+Alt+End").unwrap();
        c.camera.device = "Logitech \"BRIO\" 4K".into();
        let t = &mut c.tracking;
        (t.engine, t.landmark_model, t.smoothing, t.face_detect_hz) = (EngineSetting::Classical, Some(PathBuf::from("D:\\m\\mesh.onnx")), 0.7, 10.0);
        t.posture_model = PostureModelSetting::Sharp;
        (t.min_confidence, t.covariance_scale, t.lower_priority, t.anchor_lost_ncc, t.anchor_good_ncc) = (0.3, 2.0, false, 0.5, 0.8);
        (t.min_eye_quality, t.blink_ratio, t.reference_frames, t.max_coast_seconds) = (0.3, 0.5, 20, 0.3);
        (t.face_box_eye_y, t.face_box_eye_dx, t.calibration_min_confidence, t.calibration_max_error) = (0.4, 0.2, 0.25, 0.15);
        (t.calibration_min_points, t.parallax_gain, t.max_parallax_shift, t.use_parallax) = (5, 0.5, 0.4, false);
        c.phone = PhoneConfig { enabled: true, port: 50123, source: GazeSource::Iphone };
        let s = &mut c.simulate;
        (s.noise, s.sigma, s.rate_hz, s.calibration_error) = (0.02, 0.05, 60.0, 0.05);
        let d = &mut c.debug;
        (d.record_dir, d.record_frame_every, d.record_max_mb, d.record_seconds_after) = (Some(PathBuf::from("C:\\gaze rec's")), 5, 50, 10.0);
        (d.record_raw_dir, d.record_raw_max_mb) = (Some(PathBuf::from("E:\\raw")), 3000);
        c
    }

    /// The key table is exactly the parser's keys (the template lists them all), in file order,
    /// and every key's value text reads back as the same value.
    #[test]
    fn key_table_matches_parser_and_template() {
        let text = default_config_text();
        let table: Table = uncommented(&text).parse().unwrap();
        let mut in_text: Vec<String> = SECTIONS.iter().flat_map(|s| table.get(s).and_then(Value::as_table).unwrap().keys().map(move |k| format!("{s}.{k}"))).collect();
        let mut in_table: Vec<String> = KEYS.iter().map(KeySpec::name).collect();
        // File order: sections in SECTIONS order, keys in template order.
        let positions: Vec<usize> = KEYS.iter().map(|k| text.find(&format!("\n{} = ", k.key)).or_else(|| text.find(&format!("\n# {} = ", k.key))).unwrap()).collect();
        assert!(positions.windows(2).all(|w| w[0] < w[1]), "KEYS is not in file order");
        in_text.sort();
        in_table.sort();
        assert_eq!(in_text, in_table);
        // The choices are the parser's spellings.
        assert_eq!(COLORMAPS, ColormapKind::ALL.map(ColormapKind::name));
        assert_eq!(ENGINES, [EngineSetting::Auto, EngineSetting::Landmarks, EngineSetting::Classical].map(EngineSetting::name));
        let p = [PowerPreferenceSetting::Auto, PowerPreferenceSetting::LowPower, PowerPreferenceSetting::HighPerformance];
        assert_eq!(POWER_PREFERENCES, p.map(PowerPreferenceSetting::name));

        let d = Config::default();
        let c = every_key_changed();
        for k in KEYS {
            let dv = value_text(&d, k.section, k.key).unwrap();
            // The template shows the default value text (active or commented out).
            assert!(text.contains(&format!("\n{} = {dv}\n", k.key)) || text.contains(&format!("\n# {} = {dv}\n", k.key)), "{}: {dv}", k.name());
            let (back, w) = parse_config(&format!("[{}]\n{} = {dv}\n", k.section, k.key)).unwrap();
            assert!(w.is_empty(), "{}: {w:?}", k.name());
            assert_eq!(back, d, "{}", k.name());
            // A changed value reads back as itself and differs from the default.
            let cv = value_text(&c, k.section, k.key).unwrap();
            assert_ne!(cv, dv, "{} is not changed in every_key_changed", k.name());
            let (back, w) = parse_config(&format!("[{}]\n{} = {cv}\n", k.section, k.key)).unwrap();
            assert!(w.is_empty(), "{}: {w:?}", k.name());
            assert_eq!(value_text(&back, k.section, k.key).unwrap(), cv, "{}", k.name());
            // Numbers have a range the default lies in.
            match k.kind {
                KeyKind::Float { min, max } => assert!(min < max && (min..=max).contains(&dv.parse::<f32>().unwrap()), "{}", k.name()),
                KeyKind::Int { min, max } => assert!(min < max && (min..=max).contains(&dv.parse::<u32>().unwrap()), "{}", k.name()),
                _ => {}
            }
        }
        assert_eq!(value_text(&d, "overlay", "nope"), None);
        assert!(key_spec("heatmap", "uncertainty_dimming").is_some() && key_spec("heatmap", "nope").is_none());
    }

    #[test]
    fn toml_strings_round_trip() {
        for s in ["", "primary", "C:\\gaze rec", "it's C:\\x", "say \"hi\"", "tab\there", "line\nbreak", "\u{1}", "Ünïcødé"] {
            let text = format!("v = {}", toml_string(s));
            let t: Table = text.parse().unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(t.get("v").and_then(Value::as_str), Some(s), "{text}");
        }
        assert_eq!(toml_string("C:\\x"), "'C:\\x'");
        assert_eq!(toml_string("auto"), "\"auto\"");
    }

    /// The generated file sets only what a user is expected to choose; every tuning key is
    /// commented out so that its default keeps coming from the code.
    #[test]
    fn generated_file_pins_only_user_settings() {
        let text = default_config_text();
        assert!(text.starts_with(TEMPLATE_MARKER));
        let table: Table = text.parse().unwrap();
        let mut active: Vec<String> = table
            .iter()
            .flat_map(|(s, v)| v.as_table().unwrap().keys().map(move |k| format!("{s}.{k}")).collect::<Vec<_>>())
            .collect();
        active.sort();
        let mut expected = vec![
            "overlay.monitor",
            "overlay.opacity",
            "overlay.colormap",
            "hotkeys.calibrate",
            "hotkeys.recenter",
            "hotkeys.toggle_heatmap",
            "hotkeys.toggle_preview",
            "hotkeys.quit",
            "camera.device",
            "tracking.engine",
        ];
        expected.sort();
        assert_eq!(active, expected);
        assert!(text.contains("\n# face_box_eye_y = 0.425\n"), "tuning keys show their default");
        assert!(text.contains("\n# landmark_model = \"\"\n") && text.contains("\nengine = \"auto\"\n"));
    }

    /// The table of values the old template pinned covers exactly the keys the new template
    /// comments out, and holds each one's current default too (the last old template wrote it).
    #[test]
    fn old_template_table_matches_the_template() {
        let new: Table = uncommented(&default_config_text()).parse().unwrap();
        let active: Table = default_config_text().parse().unwrap();
        let mut commented = Vec::new();
        for (section, keys) in &new {
            for (key, value) in keys.as_table().unwrap() {
                let is_active = active.get(section).and_then(Value::as_table).is_some_and(|t| t.get(key).is_some());
                if !is_active && !ADDED_AFTER_TEMPLATE_1.contains(&key.as_str()) {
                    commented.push((section.clone(), key.clone(), value.clone()));
                }
            }
        }
        assert_eq!(commented.len(), OLD_TEMPLATE_DEFAULTS.len());
        for (section, key, value) in &commented {
            let entry = OLD_TEMPLATE_DEFAULTS.iter().find(|(s, k, _)| s == section && k == key);
            let (_, _, olds) = entry.unwrap_or_else(|| panic!("{section}.{key} missing from OLD_TEMPLATE_DEFAULTS"));
            assert!(olds.iter().any(|o| matches_old(value, *o)), "{section}.{key}: current default {value:?} not in {olds:?}");
        }
    }

    /// A config.toml written by the old template (every key active, no marker) follows the
    /// current defaults wherever it still holds a value that template wrote; changed values are
    /// kept, and one note says what happened.
    #[test]
    fn old_template_defaults_are_not_pinned() {
        // The old template: everything active, no marker, no engine keys, and the defaults of
        // its day.
        let mut old = String::new();
        for line in uncommented(&default_config_text()).lines() {
            if line.starts_with(TEMPLATE_MARKER) || line.starts_with("engine =") || ADDED_AFTER_TEMPLATE_1.iter().any(|k| line.starts_with(&format!("{k} ="))) {
                continue;
            }
            let line = match line {
                "face_box_eye_y = 0.425" => "face_box_eye_y = 0.36",
                "face_box_eye_dx = 0.215" => "face_box_eye_dx = 0.25",
                "intro_seconds = 4.0" => "intro_seconds = 2.5",
                "record_raw_max_mb = 4000" => "record_raw_max_mb = 2500",
                "smoothing = 0.5" => "smoothing = 0.7", // the user's own choice
                l => l,
            };
            old.push_str(line);
            old.push('\n');
        }
        for line in ["face_box_eye_y = 0.36\n", "intro_seconds = 2.5\n", "smoothing = 0.7\n", "record_raw_max_mb = 2500\n"] {
            assert!(old.contains(line), "{line} not in {old}");
        }
        let (cfg, w, notes) = parse_config_with_notes(&old).unwrap();
        assert!(w.is_empty(), "{w:#?}");
        let mut expected = Config::default();
        expected.tracking.smoothing = 0.7;
        assert_eq!(cfg, expected, "old defaults follow the code; the user's change stays");
        assert_eq!(notes.len(), 1, "{notes:#?}");
        let n = &notes[0];
        for part in [
            "tracking.face_box_eye_y 0.36 -> 0.425",
            "tracking.face_box_eye_dx 0.25 -> 0.215",
            "calibration.intro_seconds 2.5 -> 4.0",
            "debug.record_raw_max_mb 2500 -> 4000",
            "[heatmap] decay_seconds",
            "[tracking] face_detect_hz",
        ] {
            assert!(n.contains(part), "{part}: {n}");
        }
        assert!(n.starts_with(&format!("config: {} settings", OLD_TEMPLATE_DEFAULTS.len() - 1)), "{n}");
        assert!(!n.contains("smoothing"), "the user's value is kept, not listed: {n}");
        assert!(!n.contains("opacity") && !n.contains("monitor") && !n.contains("calibrate"), "user settings are never touched: {n}");
        assert_eq!(n.lines().count(), 1);

        // A file from the new template means what it says, even an old default...
        let current = format!("{TEMPLATE_MARKER}\n[tracking]\nface_box_eye_y = 0.36\n[calibration]\nintro_seconds = 2.5\n");
        let (cfg, w, notes) = parse_config_with_notes(&current).unwrap();
        assert!(w.is_empty() && notes.is_empty(), "{w:#?} {notes:#?}");
        assert_eq!((cfg.tracking.face_box_eye_y, cfg.calibration.intro_seconds), (0.36, 2.5));
        // ...and a key whose old default is unchanged reads the same either way.
        let (cfg, _, notes) = parse_config_with_notes("[heatmap]\ndecay_seconds = 2.5\nmin_sigma = 0.05\n").unwrap();
        assert_eq!((cfg.heatmap.decay_seconds, cfg.heatmap.min_sigma), (2.5, 0.05));
        assert!(notes[0].contains("1 setting in") && notes[0].contains("[heatmap] decay_seconds") && !notes[0].contains("changed since"), "{notes:#?}");
        // The exact sentences, without and with changed defaults.
        assert_eq!(
            notes[0],
            "config: 1 setting in config.toml still holds the value an older version wrote there, so it now follows the app's built-in default. It is: [heatmap] decay_seconds. Settings you changed are kept. To stop this note, delete config.toml (the new one lists these settings commented out) and set your changes again."
        );
        let (_, _, notes) = parse_config_with_notes("[tracking]\nface_box_eye_y = 0.36\nface_box_eye_dx = 0.25\nsmoothing = 0.5\n").unwrap();
        assert_eq!(
            notes[0],
            "config: 3 settings in config.toml still hold the value an older version wrote there, so they now follow the app's built-in defaults. Defaults that changed since: tracking.face_box_eye_y 0.36 -> 0.425, tracking.face_box_eye_dx 0.25 -> 0.215. They are: [tracking] smoothing, face_box_eye_y, face_box_eye_dx. Settings you changed are kept. To stop this note, delete config.toml (the new one lists these settings commented out) and set your changes again."
        );
        let (_, _, notes) = parse_config_with_notes("[calibration]\nintro_seconds = 2.5\n").unwrap();
        assert!(notes[0].contains("default. Default that changed since: calibration.intro_seconds 2.5 -> 4.0. It is: [calibration] intro_seconds."), "{notes:#?}");
        // An integer written for a float default is the same value.
        let (_, _, notes) = parse_config_with_notes("[heatmap]\nintensity = 1\n").unwrap();
        assert!(notes[0].contains("[heatmap] intensity"), "{notes:#?}");
    }

    #[test]
    fn engine_and_model_settings() {
        let d = Config::default();
        assert_eq!((d.tracking.engine, d.tracking.landmark_model.as_deref()), (EngineSetting::Auto, None));
        let (cfg, w) = parse_config("[tracking]\nengine = \"Classical\"\nlanding = 1\nlandmark_model = 'D:\\models\\mesh.onnx'").unwrap();
        assert_eq!(cfg.tracking.engine, EngineSetting::Classical);
        assert_eq!(cfg.tracking.landmark_model, Some(PathBuf::from("D:\\models\\mesh.onnx")));
        assert_eq!(w, ["unknown key `tracking.landing` ignored"]);
        let (cfg, w) = parse_config("[tracking]\nengine = \"landmarks\"\nlandmark_model = \"\"").unwrap();
        assert!(w.is_empty());
        assert_eq!((cfg.tracking.engine, cfg.tracking.landmark_model), (EngineSetting::Landmarks, None));
        let (cfg, w) = parse_config("[tracking]\nengine = \"neural\"\nlandmark_model = \"model.bin\"").unwrap();
        assert_eq!((cfg.tracking.engine, cfg.tracking.landmark_model), (EngineSetting::Auto, None));
        assert_eq!(w.len(), 2, "{w:#?}");
        assert!(w[0].starts_with("tracking.engine: expected \"auto\""), "{w:#?}");
        assert!(w[1].starts_with("tracking.landmark_model: \"model.bin\" is not an .onnx"), "{w:#?}");
        let (_, w) = parse_config("[tracking]\nengine = 2\nlandmark_model = 2").unwrap();
        assert_eq!(w.len(), 2, "{w:#?}");
        for e in [EngineSetting::Auto, EngineSetting::Landmarks, EngineSetting::Classical] {
            let (cfg, w) = parse_config(&format!("[tracking]\nengine = \"{}\"", e.name())).unwrap();
            assert!(w.is_empty());
            assert_eq!(cfg.tracking.engine, e);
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
        let text = default_config_text().replace("\n# record_dir = \"\"", "\nrecord_dir = \"C:\\\\Users\\\\me\\\\rec\"");
        assert!(text.contains("\nrecord_dir = \"C:"), "the key is in the template");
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
