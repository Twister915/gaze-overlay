//! Pure-Rust computer vision and calibration maths for webcam gaze estimation.
//!
//! Consumes grayscale frames ([`GrayImage`]) plus an optional, jittery OS face box
//! ([`FaceBox`]) and produces a [`GazeEstimate`] (normalized screen position with an
//! honest covariance and a confidence) once a per-user [`Calibration`] is loaded.
//!
//! # Method (short)
//! * **Head anchor** ([`anchor`]): a zero-mean NCC template of the region between the
//!   eyes (inner brow ends + nose bridge; no iris or lid margin, so gaze-invariant),
//!   tracked every frame by local multi-scale search + Gauss-Newton sub-pixel
//!   refinement of position and scale. A second template on the lower nose gives
//!   yaw/pitch parallax. Templates are averaged over ~12 frames when captured and are
//!   stored inside the calibration, so every session uses the same anchor.
//! * **Iris centres** ([`pupil`]): means-of-gradients (Timm & Barth) coarse
//!   localisation, then a robust circle fit to sub-sample limbus edges on a
//!   point-symmetric ray fan left/right of the iris (avoids the lids; unbiased for
//!   foreshortened irises), glint suppression, openness for blink detection.
//! * **Features** ([`features`]): iris offsets from the anchor in face units (the
//!   gaze signal), head position/scale/roll/parallax, eye appearance patches.
//! * **Calibration** ([`calibration`]): per-target median/MAD cleaning, standardised
//!   ridge regression, feature set and ridge strength by leave-one-target-out CV,
//!   error covariance from the held-out residuals (systematic + per-frame parts),
//!   extrapolation-aware inflation.
//! * **Filtering** ([`filter`]): Kalman random walk with a saccade gate.
//!
//! # Usage
//! ```no_run
//! use gaze_core::{CalibrationBuilder, CalibrationConfig, GazeTracker, default_targets};
//! # fn frames() -> impl Iterator<Item = (gaze_core::GrayImage, Option<gaze_core::FaceBox>, f64)> { std::iter::empty() }
//! let mut tracker = GazeTracker::default();
//! // --- calibration (UI shows each target; skip ~0.4 s after it appears) ---
//! tracker.begin_reference_capture();            // while the centre dot is shown
//! let mut builder = None;
//! for (frame, face, t) in frames() {
//!     let out = tracker.process(&frame, face, t);
//!     if let Some(r) = out.new_reference { builder = Some(CalibrationBuilder::new(r, CalibrationConfig::default())); }
//!     let target = [0.5, 0.5];                  // whatever target is on screen now
//!     if let (Some(b), Some(obs)) = (builder.as_mut(), out.observation.as_ref()) { b.add_sample(target, obs).ok(); }
//! }
//! let (cal, report) = builder.unwrap().fit().expect("calibration");  // report.mean_error etc.
//! std::fs::write("calibration.bin", cal.to_bytes()).ok();
//! tracker.set_calibration(cal);
//! // --- runtime ---
//! for (frame, face, t) in frames() {
//!     if let Some(g) = tracker.process(&frame, face, t).gaze { /* draw heatmap from g.pos, g.cov */ }
//! }
//! # let _ = (default_targets(), report);
//! ```

#![forbid(unsafe_code)]
// Index loops are the clearest form for the small dense numerics in this crate.
#![allow(clippy::needless_range_loop)]

pub use gaze_types::{FaceBox, GazeEstimate, GrayImage};

pub mod anchor;
pub mod calibration;
pub mod eyes;
pub mod features;
pub mod filter;
pub mod imgproc;
pub(crate) mod linalg;
pub mod persist;
pub mod pupil;
pub mod synth;
pub mod tracker;

pub use calibration::{
    default_targets, Calibration, CalibrationBuilder, CalibrationConfig, CalibrationError,
    CalibrationQuality, CalibrationReport, Prediction, TargetReport,
};
pub use eyes::{find_eye_pair, EyeCandidate, EyePair, EyePairSearch};
pub use features::{FeatureSet, Features, HeadReference};
pub use filter::{GazeFilter, TemporalConfig};
pub use linalg::mahalanobis2;
pub use persist::DecodeError;
pub use pupil::{PupilResult, RotRect};
pub use tracker::{
    FaceBoxGeometry, FrameDebug, FrameOutput, GazeTracker, Observation, Quality, TrackerConfig,
    TrackingState,
};

/// Umbrella error for integrators that want a single error type.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// Calibration fitting failed.
    #[error(transparent)]
    Calibration(#[from] CalibrationError),
    /// A stored calibration could not be decoded.
    #[error(transparent)]
    Decode(#[from] DecodeError),
}
