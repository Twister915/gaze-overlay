//! Error type.

use std::path::PathBuf;

/// Everything that can go wrong creating or running a [`crate::LandmarkDetector`].
///
/// Every variant except [`LandmarkError::InvalidFrame`] means "the landmark path is unusable";
/// the app should log it and fall back to the classical pipeline.
#[derive(Debug, thiserror::Error)]
pub enum LandmarkError {
    /// The model file does not exist (or cannot be read).
    #[error("landmark model not found at {path}: {reason} (see models/README.md for how to obtain it)")]
    ModelMissing {
        /// Path that was tried.
        path: PathBuf,
        /// OS error text.
        reason: String,
    },
    /// The file is a published model that the in-box runtime cannot load as is (IR version or
    /// opset too new, or weights in a separate `.data` file).
    #[error(
        "{path} must be prepared for the in-box Windows ML runtime first ({reason}); run \
         `cargo run -p gaze-landmarks --example prepare_model -- <published.onnx> <out.winml.onnx>`"
    )]
    ModelNeedsPreparation {
        /// Path that was tried.
        path: PathBuf,
        /// What is too new.
        reason: String,
    },
    /// Windows ML rejected the model; `message` is the runtime's own text.
    #[error("Windows ML could not load {path}: {message}")]
    ModelLoad {
        /// Path that was tried.
        path: PathBuf,
        /// Runtime message.
        message: String,
    },
    /// The model loaded but its inputs/outputs are not what this crate decodes.
    #[error("unexpected model signature: {0}")]
    UnexpectedModel(String),
    /// No device of the requested kind could be created, or a session could not be created on it.
    #[error("Windows ML device {device} unavailable: {message}")]
    DeviceUnavailable {
        /// "Cpu" or "DirectX".
        device: &'static str,
        /// Runtime message.
        message: String,
    },
    /// COM / WinRT plumbing failed (should not happen on a supported system).
    #[error("{what} failed: {message}")]
    Platform {
        /// Operation.
        what: &'static str,
        /// Runtime message.
        message: String,
    },
    /// `LearningModelSession::Evaluate` failed or reported failure.
    #[error("model evaluation failed: {0}")]
    Evaluation(String),
    /// The frame passed in is malformed (size mismatch, empty).
    #[error("invalid frame: {0}")]
    InvalidFrame(String),
}

pub(crate) fn platform(what: &'static str) -> impl Fn(windows::core::Error) -> LandmarkError {
    move |e| LandmarkError::Platform { what, message: e.message() }
}
