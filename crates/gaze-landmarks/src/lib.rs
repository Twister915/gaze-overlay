//! Pretrained face-mesh landmarks for the gaze overlay, evaluated with the in-box Windows ML
//! runtime (`Windows.AI.MachineLearning`), no extra inference crates.
//!
//! # Pipeline
//!
//! 1. **Crop.** A square, rotated crop of the frame (MediaPipe's face-landmark ROI): on
//!    acquisition from the Windows face-detector box, then — tracking — from the previous
//!    frame's landmarks (bounding box × 1.5, rotated so the outer eye corners are level).
//!    Resampled bilinearly, area-filtered when shrinking, to 192 × 192, values in `[0, 1]`.
//! 2. **Model.** MediaPipe Face Mesh (468 points; the Qualcomm AI Hub ONNX export of the
//!    MediaPipe weights, Apache-2.0, see `models/README.md`). Outputs a presence score and the
//!    468 points in crop-normalised coordinates, mapped back exactly through the crop (including
//!    rotation).
//! 3. **Eyes.** Corners and seven upper/lower lid points per eye come from the mesh. The mesh
//!    has no iris points, so the iris centre and radius are fitted inside the lid outline
//!    ([`iris`]).
//! 4. **Head pose.** Rigid points (nose tip/bridge, forehead, chin, cheeks, eye corners) and a
//!    weak-perspective yaw/pitch/roll ([`mesh::head_pose`]).
//!
//! 5. **Gaze** ([LandmarkGazeTracker]): per-eye iris offsets in the eye's corner frame, lid
//!    and openness cues and head pose ([LandmarkFeatures]), blink detection, a per-user
//!    calibration ([LandmarkCalibrationBuilder] → [LandmarkCalibration]: standardised ridge,
//!    model selection and nested leave-one-dot-out error, anisotropic error covariance) and
//!    gaze-core's Kalman filter. Same lifecycle as gaze-core's GazeTracker.
//! 6. **Eye appearance** ([EyePatch]): each eye resampled into a small canonical patch from its
//!    two corners, normalised; the calibration fits a principal-component basis on its own frames
//!    and uses the leading components as extra regression inputs ([FeatureSet::APPEARANCE], on by
//!    default). On the dense recordings this roughly halved the error on held-out runs, most of
//!    it vertical. Calibrations can pool several runs ([LandmarkCalibrationBuilder::begin_run]).
//! 7. **Posture.** Head-movement samples ([LandmarkCalibrationBuilder::add_posture_sample]: the
//!    user fixates one dot and moves the head) enter every training fold and are never scored
//!    as a held-out dot. [LandmarkCalibrationConfig::posture] ([PostureCompensation]) maps head
//!    translation and distance geometrically, and [LandmarkCalibrationConfig::run_offsets]
//!    gives each pooled run its own offset; both are off by default (they did not help on
//!    held-out runs; see their docs). [LandmarkCalibrationConfig::posture_model]
//!    ([PostureModel]) decides how head pose enters the model: free yaw and pitch, pitch
//!    dropped, shrunk or tied to the geometric gain, fully geometric gains, geometric only
//!    vertically, and optionally appearance with its within-fixation pitch dependence removed.
//!    [PostureModel::SHARP] and [PostureModel::STEADY] are the presets an app can offer; the
//!    builder refits the same samples under either
//!    ([LandmarkCalibrationBuilder::set_posture_model]). STEADY (geometric vertically, free
//!    yaw) is the default: same held-out error as the free model on the 2026-12-15 recordings,
//!    a third of its vertical drift under a change of head pitch.
//! 8. **Touch-up** ([TouchUpBuilder] → [GazeCorrection]): a few dots after calibrating, fitted
//!    as an offset, per-axis scale or affine map on top of the calibration
//!    ([LandmarkCalibration::set_correction]); saved with it, or on its own (`GZLMKCOR`).
//!
//! # Formats
//!
//! Calibrations (`GZLMKCAL`) are at version 5 (4 added the touch-up correction and the
//! posture frame, 5 the posture model and the appearance pitch slopes), sample files (`GZLMKSMP`) at version 3 (adds the sample kind: calibration dot or
//! head movement). Older versions are still read.
//!
//! # Cost
//!
//! [DetectorOptions::max_crop_taps] (default 3) caps the area filter of the crop resampler: at
//! 1080p the crop costs about what 720p does (detect median about 4.4-4.9 ms instead of up to
//! 10.8 ms with the old cap of 8), with the same landmark stability and held-out error. 2
//! brings 1080p to about 720p's 3 ms at a small cost in iris confidence.
//!
//! # Conventions
//!
//! Image coordinates are pixel-index coordinates: `(0, 0)` is the centre of the top-left pixel.
//! "Left"/"right" eye are the subject's (the right eye is on the image left for an unmirrored
//! webcam).
//!
//! # Colour
//!
//! The model was trained on RGB. Grayscale frames are fed as R = G = B = luma ([`Frame::Gray`]);
//! an RGB frame can be passed as [`Frame::Rgb`], or the camera's planar 4:2:0 as
//! [`Frame::Yuv420`] (converted only inside the crops: about 0.3-0.4 ms over gray instead of a
//! full-frame pass). Expect a modest gain from real colour (skin/lip/sclera contrast is partly chromatic), mostly in presence robustness and
//! lip/oval points, less on the eye corners, which are luminance edges.
//!
//! # Threading
//!
//! [`LandmarkDetector`] is `Send + Sync`; its methods take `&mut self`. Create it once, use it
//! from one worker thread.
//!
//! # Fallback
//!
//! Every constructor error ([`LandmarkError`]) means the landmark path is unavailable (model
//! file missing or not prepared, runtime refused it, no device); the app should log it and
//! keep using the classical tracker.

#![warn(missing_docs)]

mod appearance;
mod calibration;
mod correction;
mod detector;
mod error;
mod features;
mod frame;
mod gaze;
mod geometry;
pub mod iris;
pub mod mesh;
pub mod onnx_prep;
mod posture;
mod posture_model;
pub mod ridge;
mod setup;
mod winml;

pub use detector::{
    CropSource, DetectorOptions, EyeLandmarks, FaceLandmarks, INPUT_SIZE, LandmarkDetector, RigidPoints, StageTimes,
};
pub use calibration::{
    CALIBRATION_FORMAT_VERSION, CALIBRATION_MAGIC, Candidate, CalibrationDecodeError, LandmarkCalibration,
    LandmarkCalibrationBuilder, LandmarkCalibrationConfig, LandmarkCalibrationError, LandmarkCalibrationReport,
    LandmarkPrediction, SAMPLES_FORMAT_VERSION, SAMPLES_MAGIC, TargetReport,
};
pub use correction::{CORRECTION_FORMAT_VERSION, CORRECTION_MAGIC, CorrectionKind, GazeCorrection, TouchUpBuilder, TouchUpDot, TouchUpError, TouchUpReport};
pub use appearance::{APPEARANCE_COMPONENTS, EyePatch, PATCH, PATCH_LEN, PatchSpec, eye_patch};
pub use error::LandmarkError;
pub use features::{EyeFeatures, FeatureSet, Input, LandmarkFeatures};
pub use gaze::{
    EyeDebug, GazeEstimator, LandmarkDebug, LandmarkFrameOutput, LandmarkGazeTracker, LandmarkObservation, LandmarkQuality,
    LandmarkReference, LandmarkTrackerConfig,
};
pub use gaze_core::{CalibrationQuality, GazeFilter, TemporalConfig, TrackingState};
pub use frame::{Frame, sample_crop_nchw, sample_crop_nchw_with_taps, yuv_to_rgb};
pub use geometry::{RotatedRect, rect_from_face_box, rect_from_points};
pub use mesh::HeadPose;
pub use posture::PostureCompensation;
pub use posture_model::{HeadModel, PostureModel};
pub use setup::{SETUP_MAGIC, SetupAccumulator, SetupMatch, SetupPose, SetupSignature, SetupVerdict};
pub use winml::{ActiveDevice, DevicePreference};

/// Default location of the prepared model, relative to the workspace root.
pub const DEFAULT_MODEL_PATH: &str = "models/face_landmark_detector.winml.onnx";
