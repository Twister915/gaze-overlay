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
use crate::format::{NativeFormat, VideoSubtype};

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
    /// Minimum frames in the measurement window (default 60): the window is extended past
    /// `measure_for` until this many arrived, up to 4x `measure_for`.
    pub frames: u32,
    /// Per-frame wait (default 3 s).
    pub frame_timeout: Duration,
    /// Run face detection (default true), at most once per `detect_interval`.
    pub detect_faces: bool,
    /// Minimum time between face detections (default 100 ms). Detecting on every frame makes
    /// the test itself the bottleneck, which the app never does (it detects a few times a second).
    pub detect_interval: Duration,
    /// Time after opening that is excluded from the frame-rate measurement (default 1.5 s):
    /// webcams often start slower while auto-exposure settles. Reported separately.
    pub warmup: Duration,
    /// Length of the frame-rate measurement window after the warm-up (default 3 s).
    pub measure_for: Duration,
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
            detect_interval: Duration::from_millis(100),
            warmup: Duration::from_millis(1500),
            measure_for: Duration::from_secs(3),
            save_frames: None,
        }
    }
}

/// Frames per second from `(sequence, seconds)` samples: sequence span over time span, so
/// frames the consumer skipped still count. 0 when there is no usable span.
pub fn rate_from_samples(samples: &[(u64, f64)]) -> f64 {
    match (samples.first(), samples.last()) {
        (Some(&(s0, t0)), Some(&(s1, t1))) if t1 > t0 && s1 > s0 => (s1 - s0) as f64 / (t1 - t0),
        _ => 0.0,
    }
}

/// Number of frames the camera skipped, judged by device timestamps of consecutive delivered
/// frames (`(sequence, seconds)`): an interval of about `k` typical intervals between
/// consecutive sequence numbers means `k - 1` frames missing before they reached us.
pub fn count_skipped(samples: &[(u64, f64)]) -> u32 {
    let mut per_frame: Vec<f64> = samples
        .windows(2)
        .filter(|w| w[1].0 > w[0].0 && w[1].1 > w[0].1)
        .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0) as f64)
        .collect();
    if per_frame.is_empty() {
        return 0;
    }
    per_frame.sort_by(f64::total_cmp);
    let typical = per_frame[per_frame.len() / 2];
    samples
        .windows(2)
        .filter(|w| w[1].0 == w[0].0 + 1 && w[1].1 > w[0].1)
        .map(|w| ((w[1].1 - w[0].1) / typical).round() as i64 - 1)
        .filter(|&k| k > 0)
        .map(|k| k.min(i64::from(u32::MAX)) as u32)
        .fold(0u32, u32::saturating_add)
}

/// Native formats of one pixel format and size, with the frame-rate range offered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FormatGroup {
    /// Pixel format.
    pub subtype: VideoSubtype,
    /// Frame width.
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// Lowest nominal fps offered (0 if unknown).
    pub min_fps: f64,
    /// Highest nominal fps offered.
    pub max_fps: f64,
    /// Native media types merged into this group (cameras list many near-duplicates).
    pub entries: u32,
}

/// Groups native formats by pixel format and size: pixel formats in the order the camera lists
/// them, sizes largest first.
pub fn group_formats(formats: &[NativeFormat]) -> Vec<FormatGroup> {
    let mut order: Vec<VideoSubtype> = Vec::new();
    let mut groups: Vec<FormatGroup> = Vec::new();
    for n in formats {
        if !order.contains(&n.subtype) {
            order.push(n.subtype);
        }
        let fps = n.fps();
        match groups.iter_mut().find(|g| g.subtype == n.subtype && g.width == n.width && g.height == n.height) {
            Some(g) => {
                g.min_fps = g.min_fps.min(fps);
                g.max_fps = g.max_fps.max(fps);
                g.entries += 1;
            }
            None => groups.push(FormatGroup { subtype: n.subtype, width: n.width, height: n.height, min_fps: fps, max_fps: fps, entries: 1 }),
        }
    }
    let rank = |s: VideoSubtype| order.iter().position(|&o| o == s).unwrap_or(usize::MAX);
    groups.sort_by(|a, b| {
        rank(a.subtype)
            .cmp(&rank(b.subtype))
            .then((u64::from(b.width) * u64::from(b.height)).cmp(&(u64::from(a.width) * u64::from(a.height))))
            .then(b.width.cmp(&a.width))
    });
    groups
}

/// Sizes shown per pixel format in the summary before "+N more".
const SIZES_PER_LINE: usize = 6;

/// A few lines summarising the native formats: one line per pixel format with its largest sizes
/// and their frame-rate ranges.
pub fn summarize_formats(formats: &[NativeFormat]) -> Vec<String> {
    let groups = group_formats(formats);
    let mut lines = Vec::new();
    let mut i = 0;
    while i < groups.len() {
        let subtype = groups[i].subtype;
        let same: Vec<&FormatGroup> = groups[i..].iter().take_while(|g| g.subtype == subtype).collect();
        i += same.len();
        let fps = |g: &FormatGroup| {
            let r = |v: f64| if (v - v.round()).abs() < 0.005 { format!("{v:.0}") } else { format!("{v:.2}") };
            if (g.max_fps - g.min_fps).abs() < 0.005 { r(g.max_fps) } else { format!("{}-{}", r(g.min_fps), r(g.max_fps)) }
        };
        let shown: Vec<String> = same.iter().take(SIZES_PER_LINE).map(|g| format!("{}x{} @ {}", g.width, g.height, fps(g))).collect();
        let more = same.len().saturating_sub(SIZES_PER_LINE);
        lines.push(format!(
            "{subtype} ({} size{}): {}{}",
            same.len(),
            if same.len() == 1 { "" } else { "s" },
            shown.join(", "),
            if more > 0 { format!(", +{more} smaller") } else { String::new() }
        ));
    }
    lines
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
    /// Device frame rate over the measurement window (after the warm-up), from sequence numbers
    /// and device timestamps, so frames the mailbox dropped still count.
    pub measured_fps: f64,
    /// The same rate from arrival times at the capture thread (should agree with
    /// `measured_fps`; a big difference points at timestamp trouble).
    pub arrival_fps: f64,
    /// Device frame rate during the warm-up (0 if too few frames).
    pub startup_fps: f64,
    /// Frames the camera skipped inside the measurement window (gaps in device time).
    pub frames_skipped: u32,
    /// Frames delivered in the measurement window (counted by sequence number).
    pub frames_measured: u64,
    /// Length of the measurement window actually used.
    pub measured_over: Duration,
    /// Warm-up excluded from the measurement.
    pub warmup: Duration,
    /// Mean luminance over all received frames (0-255).
    pub mean_brightness: f64,
    /// Darkest / brightest per-frame mean.
    pub brightness_range: (f64, f64),
    /// `true` if frame timestamps were strictly increasing.
    pub timestamps_monotonic: bool,
    /// Mean |timestamp − arrival| in ms: how much jitter correction the device clock provided.
    pub mean_backdate_ms: f64,
    /// Interval between consecutive frames this test consumed (its own loop rate, including
    /// face detection time; not the camera's rate).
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
        // The answers first; details after.
        writeln!(f, "Camera:      {} (opened in {:.0} ms)", self.camera.device, self.open_time.as_secs_f64() * 1e3)?;
        writeln!(
            f,
            "Format:      {}{}",
            self.camera.format,
            if self.camera.used_current_format { " (kept the camera's current format; preferred one unavailable)" } else { "" }
        )?;
        writeln!(
            f,
            "Frame rate:  {:.1} fps over {:.1} s after a {:.1} s warm-up ({} frames, {} skipped by the camera)",
            self.measured_fps,
            self.measured_over.as_secs_f64(),
            self.warmup.as_secs_f64(),
            self.frames_measured,
            self.frames_skipped
        )?;
        writeln!(f, "             start-up {:.1} fps; by arrival time {:.1} fps", self.startup_fps, self.arrival_fps)?;
        match &self.face_detection {
            FaceDetectionStatus::Skipped => writeln!(f, "Face:        detection skipped")?,
            FaceDetectionStatus::Unavailable(e) => writeln!(f, "Face:        detection unavailable: {e}")?,
            FaceDetectionStatus::Available(_) => {
                let pct = if self.frames_checked_for_face == 0 {
                    0.0
                } else {
                    100.0 * f64::from(self.frames_with_face) / f64::from(self.frames_checked_for_face)
                };
                writeln!(
                    f,
                    "Face:        found on {}/{} checked frames ({pct:.0}%), detection mean {:.1} ms",
                    self.frames_with_face,
                    self.frames_checked_for_face,
                    self.detection_time.mean.as_secs_f64() * 1e3
                )?;
            }
        }
        writeln!(
            f,
            "Brightness:  mean {:.1} (per-frame {:.1}..{:.1})",
            self.mean_brightness, self.brightness_range.0, self.brightness_range.1
        )?;
        writeln!(f)?;
        writeln!(f, "Details")?;
        writeln!(
            f,
            "  Frames: {} received by this test, {} dropped by the mailbox while it was busy; its loop interval {}",
            self.frames_received, self.frames_dropped, self.frame_interval
        )?;
        writeln!(
            f,
            "  Timestamps: {}, mean back-dating vs arrival {:.2} ms",
            if self.timestamps_monotonic { "monotonic" } else { "NOT monotonic" },
            self.mean_backdate_ms
        )?;
        if let FaceDetectionStatus::Available(info) = &self.face_detection {
            writeln!(f, "  Face detector: {info:?}")?;
            writeln!(f, "  Last face: {:?}; detection time {}", self.last_face, self.detection_time)?;
            for e in &self.detection_errors {
                writeln!(f, "  Detection error: {e}")?;
            }
        }
        writeln!(f, "  Cameras found: {}", self.devices.len())?;
        for d in &self.devices {
            writeln!(f, "    {d}{}  [{}]", if d.looks_virtual() { " (virtual?)" } else { "" }, d.symbolic_link)?;
        }
        let groups = group_formats(&self.camera.native_formats);
        writeln!(
            f,
            "  Native formats: {} entries, {} distinct format/size pairs",
            self.camera.native_formats.len(),
            groups.len()
        )?;
        for line in summarize_formats(&self.camera.native_formats) {
            writeln!(f, "    {line}")?;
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

/// Opens the camera, lets it warm up for `options.warmup`, measures its frame rate for
/// `options.measure_for` (at least `options.frames` frames), optionally runs face detection every
/// `options.detect_interval` and returns a summary. **Uses the real camera** — only call on
/// explicit user request.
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
    let mut last_ts: Option<f64> = None;
    let mut prev_arrival: Option<Instant> = None;
    let mut last_detect: Option<Instant> = None;
    // (sequence, device seconds) and (sequence, arrival seconds) in / before the window.
    let (mut startup, mut window, mut window_arrival) = (Vec::new(), Vec::new(), Vec::new());
    // The warm-up starts when the stream does (the open returns with its first frame).
    let measure_start = t_open + open_time + options.warmup;
    let measure_end = measure_start + options.measure_for;
    let hard_end = measure_start + options.measure_for * 4;

    for i in 0u64.. {
        let frame = camera.next_frame(options.frame_timeout)?;
        dropped += frame.dropped;
        if last_ts.is_some_and(|t| frame.timestamp <= t) {
            monotonic = false;
        }
        last_ts = Some(frame.timestamp);
        if let Some(p) = prev_arrival {
            intervals.push(frame.arrived_at.duration_since(p));
        }
        prev_arrival = Some(frame.arrived_at);
        backdate_ms.push(frame.arrived_at.duration_since(frame.captured_at).as_secs_f64() * 1e3);
        frame_means.push(mean_brightness(&frame.image));
        // Device time where the driver gives one, else the mapped capture time.
        let device_s = frame.device_time_hns.map_or(frame.timestamp, |h| h as f64 * 1e-7);
        let arrival_s = frame.arrived_at.duration_since(t_open).as_secs_f64();
        if frame.arrived_at < measure_start {
            startup.push((frame.sequence, device_s));
        } else {
            window.push((frame.sequence, device_s));
            window_arrival.push((frame.sequence, arrival_s));
        }

        if i == 0
            && let Some(path) = &options.save_frames
        {
            write_pgm(path, &frame.image).map_err(|e| CaptureError::Internal(format!("writing {}: {e}", path.display())))?;
            saved_files.push(path.clone());
        }

        let detect_due = last_detect.is_none_or(|t| t.elapsed() >= options.detect_interval);
        if let Some(finder) = finder.as_mut().filter(|_| detect_due) {
            last_detect = Some(Instant::now());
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

        let now = Instant::now();
        let measured = window.last().zip(window.first()).map_or(0, |(l, f)| l.0 - f.0 + 1);
        if now >= hard_end || (now >= measure_end && measured >= u64::from(options.frames)) {
            break;
        }
    }

    if let (Some(path), Some(img), Some(b)) = (&options.save_frames, &last_face_frame, &last_face) {
        let p = sibling_with_suffix(path, "-face");
        write_pgm(&p, &with_box(img, b)).map_err(|e| CaptureError::Internal(format!("writing {}: {e}", p.display())))?;
        saved_files.push(p);
    }

    let span = |w: &[(u64, f64)]| w.first().zip(w.last()).map_or(0.0, |(f, l)| (l.1 - f.1).max(0.0));
    let n = frame_means.len().max(1) as f64;
    let report = DiagnosticsReport {
        devices,
        camera: camera.info().clone(),
        open_time,
        frames_received: frame_means.len() as u32,
        frames_dropped: dropped,
        measured_fps: rate_from_samples(&window),
        arrival_fps: rate_from_samples(&window_arrival),
        startup_fps: rate_from_samples(&startup),
        frames_skipped: count_skipped(&window),
        frames_measured: window.last().zip(window.first()).map_or(0, |(l, f)| l.0 - f.0 + 1),
        measured_over: Duration::from_secs_f64(span(&window_arrival)),
        warmup: options.warmup,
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
    fn frame_rate_counts_frames_the_consumer_missed() {
        // 30 fps device clock; the consumer only saw every third frame.
        let s: Vec<(u64, f64)> = (0..10).map(|i| (3 * i, 3.0 * i as f64 / 30.0)).collect();
        assert!((rate_from_samples(&s) - 30.0).abs() < 1e-9);
        assert_eq!(count_skipped(&s), 0, "mailbox drops are not camera skips");
        assert_eq!(rate_from_samples(&s[..1]), 0.0);
        assert_eq!(rate_from_samples(&[]), 0.0);
        // Consecutive sequence numbers, but two device intervals are 2x and 3x long: the camera
        // skipped 1 + 2 frames.
        let mut t = 0.0;
        let s: Vec<(u64, f64)> = (0..20u64)
            .map(|i| {
                t += match i {
                    5 => 2.0,
                    12 => 3.0,
                    _ => 1.0,
                } / 30.0;
                (i, t)
            })
            .collect();
        assert_eq!(count_skipped(&s), 3);
        assert!((rate_from_samples(&s) - 19.0 / (s[19].1 - s[0].1)).abs() < 1e-9);
        // Garbage does not panic.
        assert_eq!(count_skipped(&[(5, 1.0), (4, 0.0), (5, f64::NAN)]), 0);
    }

    fn native(subtype: VideoSubtype, width: u32, height: u32, fps: u32) -> NativeFormat {
        NativeFormat { index: 0, subtype, width, height, fps_num: fps, fps_den: 1 }
    }

    #[test]
    fn native_formats_are_summarised() {
        let mut list = Vec::new();
        // A camera listing every size at several rates, twice (like many UVC drivers do).
        for _ in 0..2 {
            for (w, h) in [(640, 480), (1920, 1080), (1280, 720), (320, 240), (800, 600), (960, 540), (424, 240), (160, 120)] {
                for fps in [5, 10, 15, 30] {
                    list.push(native(VideoSubtype::Mjpg, w, h, fps));
                }
                list.push(native(VideoSubtype::Yuy2, w, h, 5));
            }
        }
        list.push(NativeFormat { index: 0, subtype: VideoSubtype::Yuy2, width: 640, height: 480, fps_num: 30000, fps_den: 1001 });
        let groups = group_formats(&list);
        assert_eq!(groups.len(), 16);
        assert_eq!((groups[0].subtype, groups[0].width, groups[0].min_fps, groups[0].max_fps, groups[0].entries), (VideoSubtype::Mjpg, 1920, 5.0, 30.0, 8));
        let lines = summarize_formats(&list);
        assert_eq!(lines.len(), 2, "{lines:#?}");
        assert_eq!(
            lines[0],
            "MJPG (8 sizes): 1920x1080 @ 5-30, 1280x720 @ 5-30, 960x540 @ 5-30, 800x600 @ 5-30, 640x480 @ 5-30, 424x240 @ 5-30, +2 smaller"
        );
        assert!(lines[1].starts_with("YUY2 (8 sizes): 1920x1080 @ 5, "), "{}", lines[1]);
        assert!(lines[1].contains("640x480 @ 5-29.97"), "{}", lines[1]);
        assert!(summarize_formats(&[]).is_empty());
    }

    #[test]
    fn report_puts_the_answers_first() {
        use crate::camera::CaptureFormat;
        let natives: Vec<NativeFormat> = (0..574).map(|i| native(VideoSubtype::Mjpg, 160 + 16 * (i % 40), 120, 5 + i % 26)).collect();
        let report = DiagnosticsReport {
            devices: vec![CameraDevice { index: 0, name: "Cam".into(), symbolic_link: "\\\\?\\usb".into() }],
            camera: CameraInfo {
                device: CameraDevice { index: 0, name: "Cam".into(), symbolic_link: String::new() },
                format: CaptureFormat { width: 1280, height: 720, fps_num: 30, fps_den: 1, native_subtype: VideoSubtype::Mjpg, output_subtype: VideoSubtype::Nv12 },
                native_formats: natives,
                used_current_format: false,
            },
            open_time: Duration::from_millis(800),
            frames_received: 120,
            frames_dropped: 3,
            measured_fps: 29.97,
            arrival_fps: 30.01,
            startup_fps: 15.2,
            frames_skipped: 0,
            frames_measured: 90,
            measured_over: Duration::from_secs(3),
            warmup: Duration::from_millis(1500),
            mean_brightness: 100.0,
            brightness_range: (90.0, 110.0),
            timestamps_monotonic: true,
            mean_backdate_ms: 30.0,
            frame_interval: TimingStats::default(),
            face_detection: FaceDetectionStatus::Available(DetectorInfo {
                pixel_format: "Gray8",
                supported_formats: vec![],
                default_min_face: (0, 0),
                default_max_face: (0, 0),
            }),
            frames_checked_for_face: 40,
            frames_with_face: 30,
            last_face: None,
            detection_time: TimingStats::default(),
            detection_errors: vec![],
            saved_files: vec![],
        };
        let text = report.to_string();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines.len() < 25, "{text}");
        assert!(lines[0].starts_with("Camera:"), "{text}");
        assert!(lines[1].starts_with("Format:"), "{text}");
        assert!(lines[2].contains("30.0 fps over 3.0 s after a 1.5 s warm-up"), "{text}");
        assert!(lines[3].contains("start-up 15.2 fps"), "{text}");
        assert!(lines[4].contains("30/40 checked frames (75%)"), "{text}");
        assert!(text.contains("Native formats: 574 entries, 40 distinct"), "{text}");
        assert!(text.is_ascii(), "plain ASCII so any console shows it");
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
