//! Pure-Rust computer vision and calibration math for gaze estimation.
//!
//! Skeleton: consumes [`gaze_types::GrayImage`] / [`gaze_types::FaceBox`] and
//! produces [`gaze_types::GazeEstimate`].

pub use gaze_types::{FaceBox, GazeEstimate, GrayImage};

// Skeleton placeholder: keeps cargo's `unused_dependencies` lint quiet until real
// code uses these crates. Delete once they are used.
use tracing as _;

/// Errors produced by gaze-core.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// Not implemented yet.
    #[error("not implemented: {0}")]
    Unimplemented(&'static str),
}
