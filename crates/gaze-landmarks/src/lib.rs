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
mod detector;
mod error;
mod features;
mod frame;
mod gaze;
mod geometry;
pub mod iris;
pub mod mesh;
pub mod onnx_prep;
mod ridge;
mod winml;

pub use detector::{
    CropSource, DetectorOptions, EyeLandmarks, FaceLandmarks, INPUT_SIZE, LandmarkDetector, RigidPoints, StageTimes,
};
pub use calibration::{
    CALIBRATION_FORMAT_VERSION, CALIBRATION_MAGIC, Candidate, CalibrationDecodeError, LandmarkCalibration,
    LandmarkCalibrationBuilder, LandmarkCalibrationConfig, LandmarkCalibrationError, LandmarkCalibrationReport,
    LandmarkPrediction, SAMPLES_FORMAT_VERSION, SAMPLES_MAGIC, TargetReport,
};
pub use appearance::{APPEARANCE_COMPONENTS, EyePatch, PATCH, PATCH_LEN, PatchSpec, eye_patch};
pub use error::LandmarkError;
pub use features::{EyeFeatures, FeatureSet, Input, LandmarkFeatures};
pub use gaze::{
    EyeDebug, GazeEstimator, LandmarkDebug, LandmarkFrameOutput, LandmarkGazeTracker, LandmarkObservation, LandmarkQuality,
    LandmarkReference, LandmarkTrackerConfig,
};
pub use gaze_core::{CalibrationQuality, GazeFilter, TemporalConfig, TrackingState};
pub use frame::{Frame, sample_crop_nchw, yuv_to_rgb};
pub use geometry::{RotatedRect, rect_from_face_box, rect_from_points};
pub use mesh::HeadPose;
pub use winml::{ActiveDevice, DevicePreference};

/// Default location of the prepared model, relative to the workspace root.
pub const DEFAULT_MODEL_PATH: &str = "models/face_landmark_detector.winml.onnx";
