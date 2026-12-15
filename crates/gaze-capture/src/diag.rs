//! Diagnostics for smoke testing on real hardware: PGM dumps and a camera self-test.
//!
//! Nothing here runs unless called; [`capture_diagnostics`] opens the camera and must only be
//! called on explicit user request (e.g. a `--camera-test` flag).

use std::fmt;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use gaze_types::{FaceBox, GrayImage};

use crate::camera::{Camera, CameraInfo, CameraRequest};
use crate::device::{CameraDevice, list_cameras};
use crate::error::CaptureError;
use crate::face::{DetectorInfo, FaceFinder, FaceFinderOptions};

/// Encodes a gray image as binary PGM (`P5`, maxval 255).
pub fn encode_pgm(image: &GrayImage) -> io::Result<Vec<u8>> {
    let n = image.width as usize * image.height as usize;
    if image.data.len() != n {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("image data has {} bytes, expected {}x{} = {n}", image.data.len(), image.width, image.height),
        ));
    }
    let header = format!("P5\n{} {}\n255\n", image.width, image.height);
    let mut out = Vec::with_capacity(header.len() + n);
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&image.data);
    Ok(out)
}

/// Writes a gray image to `path` as binary PGM (viewable in GIMP, IrfanView, ImageMagick...).
pub fn write_pgm(path: impl AsRef<Path>, image: &GrayImage) -> io::Result<()> {
    let bytes = encode_pgm(image)?;
    let mut f = io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&bytes)?;
    f.flush()
}

/// Options for [`capture_diagnostics`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosticsOptions {
    /// Which camera / format to open.
    pub request: CameraRequest,
    /// Frames to grab (default 60).
    pub frames: u32,
    /// Per-frame wait (default 3 s).
    pub frame_timeout: Duration,
    /// Run face detection on every grabbed frame (default true).
    pub detect_faces: bool,
    /// If set, the first frame is written here as PGM; and the last frame with a face box drawn
    /// is written next to it with a `-face` suffix.
    pub save_frames: Option<PathBuf>,
}

impl Default for DiagnosticsOptions {
    fn default() -> Self {
        Self {
            request: CameraRequest::default(),
            frames: 60,
            frame_timeout: Duration::from_secs(3),
            detect_faces: true,
            save_frames: None,
        }
    }
}

/// Min / mean / max of a set of durations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TimingStats {
    /// Number of samples.
    pub count: u32,
    /// Smallest sample.
    pub min: Duration,
    /// Mean.
    pub mean: Duration,
    /// Largest sample.
    pub max: Duration,
}

impl TimingStats {
    /// Computes stats (all zero for an empty slice).
    pub fn from_samples(samples: &[Duration]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let total: Duration = samples.iter().sum();
        Self {
            count: samples.len() as u32,
            min: samples.iter().copied().min().unwrap_or_default(),
            mean: total / samples.len() as u32,
            max: samples.iter().copied().max().unwrap_or_default(),
        }
    }
}

impl fmt::Display for TimingStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        write!(f, "n={} min {:.1} ms / mean {:.1} ms / max {:.1} ms", self.count, ms(self.min), ms(self.mean), ms(self.max))
    }
}

/// Face detector state in a diagnostics run.
#[derive(Debug, Clone, PartialEq)]
pub enum FaceDetectionStatus {
    /// Not requested.
    Skipped,
    /// Created successfully.
    Available(DetectorInfo),
    /// Not available (unsupported or failed to create); capture still ran.
    Unavailable(String),
}

/// Result of [`capture_diagnostics`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosticsReport {
    /// Every camera Windows reported.
    pub devices: Vec<CameraDevice>,
    /// The camera opened and its negotiated format.
    pub camera: CameraInfo,
    /// Time for `Camera::open` (activation + configuration + first frame).
    pub open_time: Duration,
    /// Frames received.
    pub frames_received: u32,
    /// Frames delivered by the camera but dropped by the latest-frame mailbox while we were busy.
    pub frames_dropped: u64,
    /// Device frame rate from sequence numbers and timestamps (includes dropped frames).
    pub measured_fps: f64,
    /// Mean luminance over all received frames (0-255).
    pub mean_brightness: f64,
    /// Darkest / brightest per-frame mean.
    pub brightness_range: (f64, f64),
    /// `true` if frame timestamps were strictly increasing.
    pub timestamps_monotonic: bool,
    /// Mean |timestamp − arrival| in ms: how much jitter correction the device clock provided.
    pub mean_backdate_ms: f64,
    /// Interval between consecutive frames returned to us.
    pub frame_interval: TimingStats,
    /// Face detector state.
    pub face_detection: FaceDetectionStatus,
    /// Frames on which detection ran.
    pub frames_checked_for_face: u32,
    /// Frames on which a face was found.
    pub frames_with_face: u32,
    /// Last face found (full-resolution pixels).
    pub last_face: Option<FaceBox>,
    /// Detection time per frame (downscale + copy + detect).
    pub detection_time: TimingStats,
    /// Errors from individual detections (first few).
    pub detection_errors: Vec<String>,
    /// Files written, if any.
    pub saved_files: Vec<PathBuf>,
}

impl fmt::Display for DiagnosticsReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Cameras found: {}", self.devices.len())?;
        for d in &self.devices {
            writeln!(f, "  {d}{}  [{}]", if d.looks_virtual() { " (virtual?)" } else { "" }, d.symbolic_link)?;
        }
        writeln!(f, "Opened: {} in {:.0} ms", self.camera.device, self.open_time.as_secs_f64() * 1e3)?;
        writeln!(
            f,
            "Format: {}{}",
            self.camera.format,
            if self.camera.used_current_format { " (kept the camera's current format; preferred one unavailable)" } else { "" }
        )?;
        writeln!(f, "Native formats offered: {}", self.camera.native_formats.len())?;
        for n in &self.camera.native_formats {
            writeln!(f, "  {n}")?;
        }
        writeln!(
            f,
            "Frames: {} received, {} dropped by mailbox, measured {:.2} fps, interval {}",
            self.frames_received, self.frames_dropped, self.measured_fps, self.frame_interval
        )?;
        writeln!(
            f,
            "Brightness: mean {:.1} (per-frame {:.1}..{:.1})",
            self.mean_brightness, self.brightness_range.0, self.brightness_range.1
        )?;
        writeln!(
            f,
            "Timestamps: {} , mean back-dating vs arrival {:.2} ms",
            if self.timestamps_monotonic { "monotonic" } else { "NOT monotonic" },
            self.mean_backdate_ms
        )?;
        match &self.face_detection {
            FaceDetectionStatus::Skipped => writeln!(f, "Face detection: skipped")?,
            FaceDetectionStatus::Unavailable(e) => writeln!(f, "Face detection: unavailable: {e}")?,
            FaceDetectionStatus::Available(info) => {
                writeln!(f, "Face detection: {info:?}")?;
                writeln!(
                    f,
                    "  face on {}/{} frames, last {:?}, time {}",
                    self.frames_with_face, self.frames_checked_for_face, self.last_face, self.detection_time
                )?;
                for e in &self.detection_errors {
                    writeln!(f, "  error: {e}")?;
                }
            }
        }
        for p in &self.saved_files {
            writeln!(f, "Saved {}", p.display())?;
        }
        Ok(())
    }
}

/// Mean of a gray image's pixels (0 for an empty image).
pub fn mean_brightness(image: &GrayImage) -> f64 {
    if image.data.is_empty() {
        return 0.0;
    }
    image.data.iter().map(|&v| v as u64).sum::<u64>() as f64 / image.data.len() as f64
}

/// Draws a 1-px rectangle outline (value 255) into a copy of `image`.
fn with_box(image: &GrayImage, b: &FaceBox) -> GrayImage {
    let mut out = image.clone();
    let (w, h) = (image.width as i64, image.height as i64);
    if w == 0 || h == 0 {
        return out;
    }
    let x0 = (b.x.floor() as i64).clamp(0, w - 1);
    let y0 = (b.y.floor() as i64).clamp(0, h - 1);
    let x1 = ((b.x + b.w).ceil() as i64 - 1).clamp(0, w - 1);
    let y1 = ((b.y + b.h).ceil() as i64 - 1).clamp(0, h - 1);
    let mut put = |x: i64, y: i64| out.data[(y * w + x) as usize] = 255;
    for x in x0..=x1 {
        put(x, y0);
        put(x, y1);
    }
    for y in y0..=y1 {
        put(x0, y);
        put(x1, y);
    }
    out
}

fn sibling_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "frame".into());
    path.with_file_name(format!("{stem}{suffix}.pgm"))
}

/// Opens the camera, grabs `options.frames` frames, optionally runs face detection on each and
/// returns a summary. **Uses the real camera** — only call on explicit user request.
///
/// Face-detector problems are reported in the summary rather than failing the run; camera
/// problems fail it with the usual [`CaptureError`].
pub fn capture_diagnostics(options: &DiagnosticsOptions) -> Result<DiagnosticsReport, CaptureError> {
    let devices = list_cameras()?;
    let t_open = Instant::now();
    let camera = Camera::open(&options.request)?;
    let open_time = t_open.elapsed();

    let (mut finder, face_detection) = if options.detect_faces {
        match FaceFinder::with_options(FaceFinderOptions::default()) {
            Ok(f) => {
                let info = f.detector_info().clone();
                (Some(f), FaceDetectionStatus::Available(info))
            }
            Err(e) => (None, FaceDetectionStatus::Unavailable(e.to_string())),
        }
    } else {
        (None, FaceDetectionStatus::Skipped)
    };

    let mut saved_files = Vec::new();
    let mut frame_means = Vec::new();
    let mut intervals = Vec::new();
    let mut detect_times = Vec::new();
    let mut detection_errors = Vec::new();
    let (mut frames_checked, mut frames_with_face) = (0u32, 0u32);
    let mut last_face = None;
    let mut last_face_frame: Option<GrayImage> = None;
    let mut dropped = 0u64;
    let mut monotonic = true;
    let mut backdate_ms = Vec::new();
    let mut first: Option<(u64, f64)> = None;
    let mut last: Option<(u64, f64)> = None;
    let mut prev_arrival: Option<Instant> = None;

    for i in 0..options.frames {
        let frame = camera.next_frame(options.frame_timeout)?;
        dropped += frame.dropped;
        if let Some((_, t)) = last
            && frame.timestamp <= t
        {
            monotonic = false;
        }
        first.get_or_insert((frame.sequence, frame.timestamp));
        last = Some((frame.sequence, frame.timestamp));
        if let Some(p) = prev_arrival {
            intervals.push(frame.arrived_at.duration_since(p));
        }
        prev_arrival = Some(frame.arrived_at);
        backdate_ms.push(frame.arrived_at.duration_since(frame.captured_at).as_secs_f64() * 1e3);
        frame_means.push(mean_brightness(&frame.image));

        if i == 0
            && let Some(path) = &options.save_frames
        {
            write_pgm(path, &frame.image).map_err(|e| CaptureError::Internal(format!("writing {}: {e}", path.display())))?;
            saved_files.push(path.clone());
        }

        if let Some(finder) = finder.as_mut() {
            let t = Instant::now();
            let result = finder.find(&frame.image);
            detect_times.push(t.elapsed());
            frames_checked += 1;
            match result {
                Ok(Some(b)) => {
                    frames_with_face += 1;
                    last_face = Some(b);
                    last_face_frame = Some(frame.image.clone());
                }
                Ok(None) => {}
                Err(e) => {
                    if detection_errors.len() < 5 {
                        detection_errors.push(e.to_string());
                    }
                }
            }
        }
        camera.recycle(frame.image);
    }

    if let (Some(path), Some(img), Some(b)) = (&options.save_frames, &last_face_frame, &last_face) {
        let p = sibling_with_suffix(path, "-face");
        write_pgm(&p, &with_box(img, b)).map_err(|e| CaptureError::Internal(format!("writing {}: {e}", p.display())))?;
        saved_files.push(p);
    }

    let measured_fps = match (first, last) {
        (Some((s0, t0)), Some((s1, t1))) if t1 > t0 && s1 > s0 => (s1 - s0) as f64 / (t1 - t0),
        _ => 0.0,
    };
    let n = frame_means.len().max(1) as f64;
    let report = DiagnosticsReport {
        devices,
        camera: camera.info().clone(),
        open_time,
        frames_received: frame_means.len() as u32,
        frames_dropped: dropped,
        measured_fps,
        mean_brightness: frame_means.iter().sum::<f64>() / n,
        brightness_range: (
            frame_means.iter().copied().fold(f64::INFINITY, f64::min).min(255.0),
            frame_means.iter().copied().fold(0.0, f64::max),
        ),
        timestamps_monotonic: monotonic,
        mean_backdate_ms: backdate_ms.iter().sum::<f64>() / backdate_ms.len().max(1) as f64,
        frame_interval: TimingStats::from_samples(&intervals),
        face_detection,
        frames_checked_for_face: frames_checked,
        frames_with_face,
        last_face,
        detection_time: TimingStats::from_samples(&detect_times),
        detection_errors,
        saved_files,
    };
    drop(camera);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pgm_encoding() {
        let img = GrayImage::from_raw(3, 2, vec![0, 1, 2, 253, 254, 255]).unwrap();
        let bytes = encode_pgm(&img).unwrap();
        assert_eq!(&bytes[..11], b"P5\n3 2\n255\n");
        assert_eq!(&bytes[11..], &[0, 1, 2, 253, 254, 255]);
        let bad = GrayImage { width: 3, height: 2, data: vec![0; 5] };
        assert_eq!(encode_pgm(&bad).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn pgm_file_round_trip() {
        let dir = std::env::temp_dir().join(format!("gaze-capture-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.pgm");
        let img = GrayImage::from_raw(2, 2, vec![10, 20, 30, 40]).unwrap();
        write_pgm(&path, &img).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes, b"P5\n2 2\n255\n\x0a\x14\x1e\x28");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(sibling_with_suffix(Path::new("a/b/frame.pgm"), "-face"), Path::new("a/b/frame-face.pgm"));
    }

    #[test]
    fn stats_and_brightness() {
        let s = TimingStats::from_samples(&[Duration::from_millis(10), Duration::from_millis(30)]);
        assert_eq!((s.count, s.min, s.mean, s.max), (2, Duration::from_millis(10), Duration::from_millis(20), Duration::from_millis(30)));
        assert_eq!(TimingStats::from_samples(&[]), TimingStats::default());
        assert_eq!(mean_brightness(&GrayImage::from_raw(2, 1, vec![0, 255]).unwrap()), 127.5);
        assert_eq!(mean_brightness(&GrayImage::default()), 0.0);
    }

    #[test]
    fn box_overlay_stays_in_bounds() {
        let img = GrayImage::new(10, 8);
        let out = with_box(&img, &FaceBox { x: -5.0, y: 2.0, w: 100.0, h: 3.0 });
        assert_eq!(out.get(0, 2), Some(255));
        assert_eq!(out.get(9, 4), Some(255));
        assert_eq!(out.get(5, 3), Some(0));
        let out = with_box(&img, &FaceBox { x: f32::NAN, y: 0.0, w: 1.0, h: 1.0 });
        assert_eq!(out.data.len(), 80);
    }
}
