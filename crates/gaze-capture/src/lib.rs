//! Webcam capture and face detection via Windows APIs.
//!
//! Skeleton: produces [`gaze_types::GrayImage`] frames and [`gaze_types::FaceBox`]
//! detections.

pub use gaze_types::{FaceBox, GrayImage};

// Skeleton placeholder: keeps cargo's `unused_dependencies` lint quiet until real
// code uses these crates. Delete once they are used.
use tracing as _;
use windows as _;

/// Errors produced by gaze-capture.
#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    /// Not implemented yet.
    #[error("not implemented: {0}")]
    Unimplemented(&'static str),
}
