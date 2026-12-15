//! gaze-overlay: transparent, click-through, always-on-top gaze heatmap window.
//!
//! Skeleton: only initialises logging for now.

// Skeleton placeholder: keeps cargo's `unused_dependencies` lint quiet until real
// code uses these crates. Delete once they are used.
use gaze_capture as _;
use gaze_core as _;
use gaze_types as _;
use thiserror as _;
use toml as _;
use wgpu as _;
use windows as _;

fn main() {
    tracing_subscriber::fmt().with_target(false).init();
    tracing::info!("gaze-overlay {} starting (skeleton)", env!("CARGO_PKG_VERSION"));
}
