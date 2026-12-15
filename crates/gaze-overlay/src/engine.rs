//! The tracker seam: everything the [`crate::pipeline::Pipeline`] needs from "a gaze tracker",
//! behind one object-safe trait, [`GazeEngine`], so the classical tracker (gaze-core,
//! [`crate::engine_classical`]) and the face-landmark tracker (gaze-landmarks, to come) are
//! interchangeable.
//!
//! # Division of labour
//!
//! The pipeline keeps everything engine-neutral: the calibration protocol (when a run starts,
//! which dot is open, early failure without eyes, commit/cancel), the saved file and the context
//! it is valid for, face-detection scheduling, confidence gating, status and the preview image.
//! An engine keeps everything specific to its model: its tracker state, its head reference,
//! the samples of the running calibration, and its calibration (which the pipeline only ever
//! handles as the engine's own bytes, [`EngineFit::calibration`]).
//!
//! # Lifecycle of a calibration run, as the pipeline drives it
//!
//! 1. [`GazeEngine::begin_reference_capture`] (run start, and again when the first dot has
//!    settled). Drops the installed calibration and any samples.
//! 2. A later [`GazeEngine::process`] reports [`EngineFrame::reference_captured`]. For gaze-core
//!    that is the head template after `reference_frames` frames; an engine without a template
//!    may report it on the very next frame with a usable face.
//! 3. [`GazeEngine::start_samples`] once, then [`GazeEngine::add_sample`] after every frame
//!    while a dot collects (it uses that frame's measurement).
//! 4. [`GazeEngine::fit`]; the result is installed only later, through
//!    [`GazeEngine::install_calibration`], when the shell accepts it.
//! 5. A run that ends without a new calibration: [`GazeEngine::abandon_run`], then the pipeline
//!    reinstalls the previous calibration (if any).
//!
//! # Choosing the engine
//!
//! [`choose_engine`] applies `[tracking] engine`; [`landmark_loader`] is the single place where
//! the landmark tracker plugs in.

use std::path::{Path, PathBuf};

use gaze_capture::ChromaPlanes;
use gaze_core::{CalibrationError, Quality, TrackingState};
use gaze_types::{FaceBox, GazeEstimate, GrayImage};

use crate::backend::PreviewMarker;
use crate::config::EngineSetting;
use crate::engine_classical::ClassicalEngine;
use crate::pipeline::PipelineConfig;
use crate::recorder::FeatureRow;

/// Which tracker. Recorded in the saved calibration so one never activates for the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineKind {
    /// gaze-core: head anchor template, pupil fit, nose parallax.
    Classical,
    /// gaze-landmarks: MediaPipe face mesh through Windows ML.
    Landmarks,
}

impl EngineKind {
    /// Every kind.
    pub const ALL: [Self; 2] = [Self::Classical, Self::Landmarks];

    /// Short name for logs and the preview readout.
    pub fn label(self) -> &'static str {
        match self {
            Self::Classical => "classical",
            Self::Landmarks => "landmarks",
        }
    }

    /// Code in the saved calibration header.
    pub fn code(self) -> u32 {
        match self {
            Self::Classical => 1,
            Self::Landmarks => 2,
        }
    }

    /// Inverse of [`Self::code`].
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.code() == code)
    }
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// One camera frame for an engine: luma, plus the colour planes when the camera was asked for
/// them and the engine takes colour ([`GazeEngine::accepts_color`] and
/// [`crate::pipeline::TRACK_IN_COLOR`]).
#[derive(Debug, Clone, Copy)]
pub struct EngineInput<'a> {
    /// 8-bit luma.
    pub gray: &'a GrayImage,
    /// Half-resolution Cb/Cr planes (4:2:0), raw camera code values.
    pub chroma: Option<&'a ChromaPlanes>,
}

/// What one frame produced, engine-neutral.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EngineFrame {
    /// Tracking state (gaze-landmarks uses the same type; it never reports
    /// `ReferenceNotFound`).
    pub state: TrackingState,
    /// Calibrated, filtered gaze (`None` without a calibration). Not yet confidence-gated.
    pub gaze: Option<GazeEstimate>,
    /// A head-reference capture requested by [`GazeEngine::begin_reference_capture`] completed
    /// on this frame.
    pub reference_captured: bool,
    /// Quality numbers for the session recorder's CSV, in gaze-core's terms (another engine
    /// maps its own numbers onto these columns).
    pub quality: Quality,
    /// Feature values for the session recorder, when the frame had a measurement.
    pub features: Option<FeatureRow>,
    /// Calibrated, unfiltered gaze.
    pub raw_gaze: Option<[f32; 2]>,
}

/// A successful fit: the engine's own serialised calibration and the numbers for the result
/// card and the log.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineFit {
    /// The engine's calibration bytes (wrapped by [`crate::saved`] with the context).
    pub calibration: Vec<u8>,
    /// Camera frame size the calibration was fitted on.
    pub frame_size: [u32; 2],
    /// The selected model, for the log (e.g. a feature-set name).
    pub model: String,
    /// The selected model's own held-out (leave-one-dot-out) mean error; optimistic.
    pub loto_error: f32,
    /// Median of the per-dot held-out errors.
    pub median_error: f32,
    /// Worst per-dot held-out error.
    pub max_error: f32,
    /// Nested held-out error (honest), when computed.
    pub nested_error: Option<f32>,
    /// Dots that contributed.
    pub dots_used: usize,
    /// Seconds the fit itself took (without the nested error).
    pub fit_seconds: f64,
}

/// Why a fit failed, engine-neutral (both trackers have these four cases), mapped to the
/// user's message by [`crate::messages::fit_failure_text`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FitFailure {
    /// No samples were collected: the head reference never arrived.
    #[error("no calibration samples (no head reference)")]
    NoSamples,
    /// Too few dots gave usable data.
    #[error("only {usable} usable calibration targets, need at least {required}")]
    TooFewTargets {
        /// Dots that passed cleaning.
        usable: usize,
        /// Required number.
        required: usize,
    },
    /// The held-out error is above the limit.
    #[error("calibration too inaccurate: held-out mean error {mean_error:.3} (limit {limit:.3})")]
    TooInaccurate {
        /// The error the decision used.
        mean_error: f32,
        /// The configured limit.
        limit: f32,
    },
    /// No model could be fitted.
    #[error("calibration data are degenerate (no model could be fitted)")]
    Degenerate,
    /// Samples were measured against another head reference.
    #[error("calibration samples belong to another head reference")]
    ReferenceMismatch,
}

impl From<&CalibrationError> for FitFailure {
    fn from(e: &CalibrationError) -> Self {
        match e {
            CalibrationError::TooFewTargets { usable, required } => Self::TooFewTargets { usable: *usable, required: *required },
            CalibrationError::TooInaccurate { mean_error, limit, .. } => Self::TooInaccurate { mean_error: *mean_error, limit: *limit },
            CalibrationError::Degenerate => Self::Degenerate,
            CalibrationError::ReferenceMismatch { .. } => Self::ReferenceMismatch,
        }
    }
}

/// A gaze tracker as the pipeline uses it. See the module docs for the calibration lifecycle.
/// Implementations live on the camera worker thread.
pub trait GazeEngine: Send {
    /// Which tracker this is.
    fn kind(&self) -> EngineKind;

    /// Whether colour frames help ([`EngineInput::chroma`]); the camera is only asked for
    /// colour when this and [`crate::pipeline::TRACK_IN_COLOR`] are both true. Default: no.
    fn accepts_color(&self) -> bool {
        false
    }

    /// The camera (re)opened: forget temporal state; the next frame comes with a face box.
    /// Keeps the reference and calibration.
    fn reset(&mut self);

    /// Processes one frame captured at `t` (seconds, increasing). `face` is the OS face box
    /// when detection ran on this frame.
    fn process(&mut self, frame: EngineInput<'_>, face: Option<FaceBox>, t: f64) -> EngineFrame;

    /// Preview geometry and readout for the frame last processed. `scale` maps frame pixels to
    /// preview pixels; markers are appended. The readout is one short line (quality numbers,
    /// or what the tracker is waiting for). Only called when a preview frame is due.
    fn preview_overlay(&self, scale: f32, markers: &mut Vec<PreviewMarker>) -> String;

    /// (Re)starts the head-reference capture: drops the installed calibration, the captured
    /// reference and any samples. A later frame reports [`EngineFrame::reference_captured`].
    fn begin_reference_capture(&mut self);

    /// Starts collecting samples against the reference captured on the frame just processed.
    /// False when there is none.
    fn start_samples(&mut self) -> bool;

    /// Adds the measurement of the frame just processed as a sample for the dot at `target`
    /// (normalized screen position). False when that frame had no usable measurement or no
    /// samples are being collected.
    fn add_sample(&mut self, target: [f32; 2]) -> bool;

    /// Fits a calibration from the samples (which are consumed). Installs nothing.
    fn fit(&mut self) -> Result<EngineFit, FitFailure>;

    /// A calibration run ended without a new calibration (cancelled, failed, or a fit the shell
    /// did not take): abandon any reference capture still running and the samples. The
    /// pipeline then reinstalls the previous calibration, or none.
    fn abandon_run(&mut self);

    /// Validates the engine's calibration bytes; returns the frame size they were fitted on.
    fn decode_calibration(&self, bytes: &[u8]) -> Result<[u32; 2], String>;

    /// Installs a calibration from its bytes (its reference becomes the current one).
    fn install_calibration(&mut self, bytes: &[u8]) -> Result<(), String>;

    /// Removes the installed calibration (gaze stops).
    fn clear_calibration(&mut self);

    /// The installed calibration's bytes (tests and diagnostics).
    fn calibration_bytes(&self) -> Option<Vec<u8>>;
}

// ---- engine selection --------------------------------------------------------------------

/// Where the landmark model is looked for when `[tracking] landmark_model` is empty, relative to
/// the executable's folder, then to the current folder. Same as gaze-landmarks'
/// `DEFAULT_MODEL_PATH` (not a dependency yet).
pub const DEFAULT_LANDMARK_MODEL: &str = "models/face_landmark_detector.winml.onnx";

/// Result of looking for the landmark model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSearch {
    /// The first candidate that exists.
    pub found: Option<PathBuf>,
    /// Every candidate, in the order tried.
    pub tried: Vec<PathBuf>,
}

/// Candidates for the model file: an absolute `configured` path as is; a relative one (or the
/// default, [`DEFAULT_LANDMARK_MODEL`]) under the executable's folder, then under the current
/// folder. The first for which `exists` holds is `found`.
pub fn find_model(configured: Option<&Path>, exe_dir: Option<&Path>, current_dir: Option<&Path>, exists: impl Fn(&Path) -> bool) -> ModelSearch {
    let rel = configured.unwrap_or(Path::new(DEFAULT_LANDMARK_MODEL));
    let tried: Vec<PathBuf> = if rel.is_absolute() {
        vec![rel.to_path_buf()]
    } else {
        let mut v: Vec<PathBuf> = [exe_dir, current_dir].into_iter().flatten().map(|d| d.join(rel)).collect();
        v.dedup();
        v
    };
    let found = tried.iter().find(|p| exists(p)).cloned();
    ModelSearch { found, tried }
}

/// [`find_model`] on this machine (the running executable's folder, the current folder).
pub fn find_model_here(configured: Option<&Path>) -> ModelSearch {
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    find_model(configured, exe_dir.as_deref(), cwd.as_deref(), Path::is_file)
}

/// Creates the landmark engine from a model file (on the worker thread; loading takes a moment).
pub type LandmarkLoader = fn(&Path, &PipelineConfig) -> Result<Box<dyn GazeEngine>, String>;

/// THE PLUG-IN POINT for the landmark tracker. `None` in this build: gaze-landmarks is not a
/// dependency yet. Once it is, return `Some(loader)` where `loader` builds the adapter
/// (`LandmarkGazeTracker::new(model, config)` wrapped in a [`GazeEngine`]); nothing else in the
/// app changes: [`choose_engine`] already handles `[tracking] engine`, the model search, the
/// fallback, the log line and the banner.
pub fn landmark_loader() -> Option<LandmarkLoader> {
    None
}

/// The engine to run, and what to tell the user about the choice.
pub struct EngineChoice {
    /// The engine.
    pub engine: Box<dyn GazeEngine>,
    /// For the preview readout: `"landmarks"`, `"classical"` or `"classical (fallback)"`.
    pub label: String,
    /// One log line.
    pub log: String,
    /// Log it as a warning.
    pub warn: bool,
    /// A short banner, when the configured choice could not be honoured.
    pub banner: Option<String>,
}

impl std::fmt::Debug for EngineChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineChoice")
            .field("engine", &self.engine.kind())
            .field("label", &self.label)
            .field("log", &self.log)
            .field("warn", &self.warn)
            .field("banner", &self.banner)
            .finish()
    }
}

/// Applies `[tracking] engine`:
///
/// * `classical`: the classical tracker.
/// * `auto` / `landmarks`: the landmark tracker when `loader` exists, the model is found
///   (`find`, only called then) and loads; otherwise the classical tracker as a fallback, with a
///   warning line and a short banner. Exception: `auto` in a build without the landmark tracker
///   (`loader` is `None`) uses the classical tracker with an info line and no banner, since
///   there is nothing the user could do about it.
pub fn choose_engine(setting: EngineSetting, cfg: &PipelineConfig, loader: Option<LandmarkLoader>, find: impl FnOnce() -> ModelSearch) -> EngineChoice {
    let classical = || Box::new(ClassicalEngine::new(cfg)) as Box<dyn GazeEngine>;
    let fallback = |why: String, banner: &str| EngineChoice {
        engine: classical(),
        label: "classical (fallback)".into(),
        log: format!("tracking engine: classical, as a fallback: {why}"),
        warn: true,
        banner: Some(format!("Using the classical eye tracker: {banner}")),
    };
    if setting == EngineSetting::Classical {
        return EngineChoice { engine: classical(), label: "classical".into(), log: "tracking engine: classical (set in config.toml)".into(), warn: false, banner: None };
    }
    let Some(load) = loader else {
        if setting == EngineSetting::Auto {
            return EngineChoice {
                engine: classical(),
                label: "classical".into(),
                log: "tracking engine: classical (the landmark tracker is not part of this build)".into(),
                warn: false,
                banner: None,
            };
        }
        return fallback("[tracking] engine = \"landmarks\", but the landmark tracker is not part of this build".into(), "the landmark tracker is not in this build.");
    };
    let search = find();
    let Some(model) = search.found else {
        let tried: Vec<String> = search.tried.iter().map(|p| p.display().to_string()).collect();
        return fallback(format!("the landmark model was not found (looked for {})", tried.join(", ")), "the landmark model file was not found (see the log).");
    };
    match load(&model, cfg) {
        Ok(engine) => EngineChoice { engine, label: "landmarks".into(), log: format!("tracking engine: landmarks (model {})", model.display()), warn: false, banner: None },
        Err(e) => fallback(format!("the landmark model {} did not load: {e}", model.display()), "the landmark model did not load (see the log)."),
    }
}

// ---- colour ------------------------------------------------------------------------------

/// Interleaved 8-bit RGB from luma and 4:2:0 chroma planes (BT.601 limited range, the usual
/// webcam encoding), into `out` (resized; its allocation is reused frame to frame). For an
/// engine that takes RGB, e.g. gaze-landmarks' `Frame::Rgb`. False (and `out` untouched) when
/// the plane sizes do not match the luma.
pub fn yuv420_to_rgb_into(gray: &GrayImage, chroma: &ChromaPlanes, out: &mut Vec<u8>) -> bool {
    let (w, h) = (gray.width as usize, gray.height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let ok = gray.data.len() == w * h
        && [&chroma.u, &chroma.v].iter().all(|p| p.width as usize == cw && p.height as usize == ch && p.data.len() == cw * ch);
    if !ok {
        return false;
    }
    out.resize(w * h * 3, 0);
    // Fixed point (<< 16): Y' = 1.164 (Y - 16); R = Y' + 1.596 V'; G = Y' - 0.392 U' - 0.813 V';
    // B = Y' + 2.017 U' (U' = U - 128, V' = V - 128).
    let clamp = |x: i32| (x >> 16).clamp(0, 255) as u8;
    for y in 0..h {
        let row = &gray.data[y * w..(y + 1) * w];
        let crow = (y / 2) * cw;
        let dst = &mut out[y * w * 3..(y + 1) * w * 3];
        for (x, (&luma, px)) in row.iter().zip(dst.as_chunks_mut::<3>().0).enumerate() {
            let yy = 76_309 * (i32::from(luma) - 16);
            let u = i32::from(chroma.u.data[crow + x / 2]) - 128;
            let v = i32::from(chroma.v.data[crow + x / 2]) - 128;
            px[0] = clamp(yy + 104_597 * v + 32_768);
            px[1] = clamp(yy - 25_675 * u - 53_279 * v + 32_768);
            px[2] = clamp(yy + 132_201 * u + 32_768);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_round_trip_through_their_codes() {
        for k in EngineKind::ALL {
            assert_eq!(EngineKind::from_code(k.code()), Some(k));
        }
        assert_eq!(EngineKind::from_code(0), None);
        assert_eq!(EngineKind::from_code(3), None);
        assert_eq!(EngineKind::Landmarks.to_string(), "landmarks");
    }

    #[test]
    fn model_search_order() {
        let exe = Path::new("C:\\app");
        let cwd = Path::new("D:\\work");
        let none = |_: &Path| false;
        // Default: next to the executable, then the current folder.
        let s = find_model(None, Some(exe), Some(cwd), none);
        assert_eq!(s.tried, [exe.join(DEFAULT_LANDMARK_MODEL), cwd.join(DEFAULT_LANDMARK_MODEL)]);
        assert_eq!(s.found, None);
        let s = find_model(None, Some(exe), Some(cwd), |p| p.starts_with(cwd));
        assert_eq!(s.found, Some(cwd.join(DEFAULT_LANDMARK_MODEL)));
        let s = find_model(None, Some(exe), Some(cwd), |_| true);
        assert_eq!(s.found, Some(exe.join(DEFAULT_LANDMARK_MODEL)), "the executable's folder first");
        // A configured relative path follows the same order; an absolute one is used as is.
        let s = find_model(Some(Path::new("m.onnx")), Some(exe), None, none);
        assert_eq!(s.tried, [exe.join("m.onnx")]);
        let abs = Path::new("E:\\models\\m.onnx");
        let s = find_model(Some(abs), Some(exe), Some(cwd), |_| true);
        assert_eq!((s.tried.as_slice(), s.found.as_deref()), ([abs.to_path_buf()].as_slice(), Some(abs)));
        // Started from its own folder: one candidate, not two.
        assert_eq!(find_model(None, Some(exe), Some(exe), none).tried.len(), 1);
    }

    fn loads(_: &Path, cfg: &PipelineConfig) -> Result<Box<dyn GazeEngine>, String> {
        // Stands in for the landmark adapter.
        Ok(Box::new(ClassicalEngine::new(cfg)))
    }

    fn fails(_: &Path, _: &PipelineConfig) -> Result<Box<dyn GazeEngine>, String> {
        Err("the runtime refused it".into())
    }

    #[test]
    fn engine_choice_and_fallbacks() {
        let cfg = PipelineConfig::default();
        let found = || ModelSearch { found: Some(PathBuf::from("C:\\app\\m.onnx")), tried: vec![PathBuf::from("C:\\app\\m.onnx")] };
        let missing = || ModelSearch { found: None, tried: vec![PathBuf::from("C:\\app\\m.onnx"), PathBuf::from("D:\\m.onnx")] };
        let never = || -> ModelSearch { panic!("no model search for this choice") };

        // This build (no loader): auto quietly uses the classical tracker...
        let c = choose_engine(EngineSetting::Auto, &cfg, landmark_loader(), never);
        assert_eq!((c.engine.kind(), c.label.as_str(), c.warn, c.banner.as_deref()), (EngineKind::Classical, "classical", false, None));
        assert!(c.log.contains("not part of this build"), "{}", c.log);
        // ...an explicit request for landmarks is a visible fallback...
        let c = choose_engine(EngineSetting::Landmarks, &cfg, None, never);
        assert_eq!((c.label.as_str(), c.warn), ("classical (fallback)", true));
        assert!(c.banner.as_deref().is_some_and(|b| b.starts_with("Using the classical eye tracker")), "{c:?}");
        // ...and classical is classical.
        let c = choose_engine(EngineSetting::Classical, &cfg, Some(loads), never);
        assert_eq!((c.label.as_str(), c.warn, c.banner), ("classical", false, None));

        // With the landmark tracker built in.
        for setting in [EngineSetting::Auto, EngineSetting::Landmarks] {
            let c = choose_engine(setting, &cfg, Some(loads), found);
            assert_eq!((c.label.as_str(), c.warn, c.banner.as_deref()), ("landmarks", false, None), "{setting:?}");
            assert!(c.log.contains("m.onnx"), "{}", c.log);
            let c = choose_engine(setting, &cfg, Some(loads), missing);
            assert_eq!((c.engine.kind(), c.label.as_str(), c.warn), (EngineKind::Classical, "classical (fallback)", true));
            assert!(c.log.contains("C:\\app\\m.onnx, D:\\m.onnx") && c.banner.as_deref().is_some_and(|b| b.contains("not found")), "{c:?}");
            let c = choose_engine(setting, &cfg, Some(fails), found);
            assert!(c.log.contains("the runtime refused it") && c.banner.as_deref().is_some_and(|b| b.contains("did not load")), "{c:?}");
        }
    }

    #[test]
    fn fit_failures_mirror_gaze_core() {
        let e = CalibrationError::TooFewTargets { usable: 2, required: 6 };
        assert_eq!(FitFailure::from(&e), FitFailure::TooFewTargets { usable: 2, required: 6 });
        assert_eq!(FitFailure::from(&CalibrationError::Degenerate), FitFailure::Degenerate);
        assert_eq!(FitFailure::from(&CalibrationError::ReferenceMismatch { expected: 1, got: 2 }), FitFailure::ReferenceMismatch);
        assert_eq!(FitFailure::from(&e).to_string(), e.to_string());
    }

    #[test]
    fn rgb_from_camera_planes() {
        let gray = GrayImage { width: 3, height: 3, data: vec![16, 235, 126, 16, 235, 126, 126, 126, 126] };
        let plane = |v: u8| GrayImage { width: 2, height: 2, data: vec![v; 4] };
        let mut out = Vec::new();
        // No colour: black, white and mid gray.
        assert!(yuv420_to_rgb_into(&gray, &ChromaPlanes { u: plane(128), v: plane(128) }, &mut out));
        assert_eq!(out.len(), 27);
        assert_eq!(&out[..9], &[0, 0, 0, 255, 255, 255, 128, 128, 128]);
        // Strong Cr: red up, green down.
        assert!(yuv420_to_rgb_into(&gray, &ChromaPlanes { u: plane(128), v: plane(200) }, &mut out));
        assert!(out[6] > 200 && out[7] < 90 && (i32::from(out[8]) - 128).abs() <= 1, "{:?}", &out[6..9]);
        // Mismatched planes are refused and leave the buffer alone.
        let before = out.clone();
        assert!(!yuv420_to_rgb_into(&gray, &ChromaPlanes { u: GrayImage::new(1, 1), v: plane(128) }, &mut out));
        assert_eq!(out, before);
    }
}
