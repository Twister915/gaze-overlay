//! Webcam capture and face detection using only Windows built-in APIs.
//!
//! * **Capture** — Media Foundation `IMFSourceReader` ([`Camera`]): picks a camera, negotiates
//!   the format per [`CapturePreference`] (by default the largest mode up to 1920x1080 that runs
//!   at ≥ 30 fps, else the largest at ≥ 24 fps, else the fastest; at equal size and rate NV12
//!   before YUY2 before MJPG, which the reader's video processing decodes to NV12) and delivers
//!   luminance-only [`GrayImage`] frames ([`Frame`]) with monotonic timestamps. Frames are never
//!   mirrored.
//!   On request ([`CameraRequest::capture_chroma`]) frames also carry the half-resolution colour
//!   planes ([`ChromaPlanes`]).
//! * **Face detection** — `Windows.Media.FaceAnalysis.FaceDetector` ([`FaceFinder`]): returns a
//!   coarse [`FaceBox`] for the user's face in full-resolution pixel coordinates.
//! * **Diagnostics** — [`write_pgm`] and [`capture_diagnostics`] (for a `--camera-test` flag).
//! * **Pure helpers** — pixel conversions ([`convert`]), format ranking ([`rank_formats`]),
//!   downscaling and face selection, all unit-tested without hardware.
//!
//! # Integrator's capture thread
//!
//! ```no_run
//! use std::time::Duration;
//! use gaze_capture::{Camera, CameraRequest, CaptureError, DeviceSelector, FaceFinder};
//!
//! fn capture_thread(stop: std::sync::Arc<std::sync::atomic::AtomicBool>) {
//!     use std::sync::atomic::Ordering;
//!     // Face detection is optional: degrade gracefully if the system lacks it.
//!     let mut faces = FaceFinder::new().ok();
//!     let mut last_detect = std::time::Instant::now() - Duration::from_secs(1);
//!     while !stop.load(Ordering::Relaxed) {
//!         let request = CameraRequest { device: DeviceSelector::First, ..Default::default() };
//!         let camera = match Camera::open(&request) {
//!             Ok(c) => c,
//!             Err(e) if e.is_retryable() => { std::thread::sleep(Duration::from_secs(2)); continue; }
//!             Err(e) => { eprintln!("camera unavailable: {e}"); return; } // e.g. AccessDenied
//!         };
//!         // Optional: hand camera.stop_handle() to the UI thread for instant shutdown.
//!         loop {
//!             if stop.load(Ordering::Relaxed) { return; } // dropping `camera` releases the device
//!             match camera.next_frame(Duration::from_millis(500)) {
//!                 Ok(frame) => {
//!                     let face = if last_detect.elapsed() >= Duration::from_millis(150) {
//!                         last_detect = std::time::Instant::now();
//!                         faces.as_mut().and_then(|f| f.find(&frame.image).ok().flatten())
//!                     } else { None };
//!                     // gaze_core::process(&frame.image, face, frame.timestamp) ...
//!                     let _ = face;
//!                     camera.recycle(frame.image); // optional buffer reuse
//!                 }
//!                 Err(CaptureError::Timeout { .. }) => continue, // slow frame; reopen if it persists
//!                 Err(e) if e.is_retryable() => break, // device lost / in use: reopen after a pause
//!                 Err(_) => return,
//!             }
//!         }
//!         std::thread::sleep(Duration::from_secs(2));
//!     }
//! }
//! ```
//!
//! # Threads and COM
//!
//! * [`Camera`] is `Send + Sync`. It owns a private thread ("gaze-capture") that initialises COM
//!   (MTA) and Media Foundation for itself and owns every MF object, so the caller's COM state does
//!   not matter. Frames are handed over through a one-slot, latest-frame-wins mailbox: stale frames
//!   are overwritten (counted in [`Frame::dropped`]), never queued.
//! * Dropping a [`Camera`] stops that thread and waits up to 3 s for it to shut the media source
//!   down (camera light off). The thread only notices the request between `ReadSample` calls, i.e.
//!   within one frame interval in practice. [`StopHandle`] wakes a thread blocked in
//!   [`Camera::next_frame`] immediately.
//! * [`FaceFinder`] is `Send`; it holds a `CoIncrementMTAUsage` cookie so it works from threads that
//!   never initialised COM (implicit MTA) as well as from STA threads (the WinRT objects are agile).
//! * [`list_cameras`] initialises COM as MTA on the calling thread for the duration of the call
//!   (balanced); if the thread is already an STA (`RPC_E_CHANGED_MODE`) it uses that apartment as
//!   is, which is fine for synchronous enumeration.
//!
//! # Clock
//!
//! [`Frame::timestamp`] and all other `f64` times are seconds since [`clock_epoch`], a
//! process-wide `Instant` (QueryPerformanceCounter on Windows). Convert your own instants with
//! [`seconds_since_epoch`]. [`Frame::captured_at`] is the device sample time mapped onto that
//! clock with a latency-floor estimator (see [`Frame::captured_at`]).

pub use gaze_types::{FaceBox, GrayImage};

mod camera;
mod clock;
mod com;
pub mod convert;
mod device;
mod diag;
mod error;
mod face;
mod format;

pub use camera::{Camera, CameraInfo, CameraRequest, CaptureFormat, Frame, StopHandle};
pub use clock::{clock_epoch, now_seconds, seconds_since_epoch};
pub use convert::{ChromaPlanes, bgr24_to_gray, bgra_to_gray, chroma_size, nv12_to_chroma, nv12_to_gray, uyvy_to_gray, yuy2_to_gray};
pub use device::{CameraDevice, DeviceSelector, list_cameras, select_device};
pub use diag::{
    DiagnosticsOptions, DiagnosticsReport, FaceDetectionStatus, FormatGroup, TimingStats, capture_diagnostics, count_skipped,
    encode_pgm, group_formats, mean_brightness, rate_from_samples, summarize_formats, write_pgm,
};
pub use error::{CAMERA_PRIVACY_SETTING, CaptureError, ConvertError};
pub use face::{
    DetectorInfo, FaceFinder, FaceFinderOptions, downscale, downscale_factor, downscale_into, scale_face_box,
    select_primary_face,
};
pub use format::{CapturePreference, NativeFormat, VideoSubtype, choose_format, output_candidates, rank_formats};
