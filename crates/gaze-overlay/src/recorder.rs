//! Session recording for offline diagnosis (`--record <DIR>` / `[debug] record_dir`).
//!
//! Each calibration starts a session folder `<DIR>\gaze-<UTC date>-<time>\` holding
//!
//! * `frames.csv` — one row per camera frame from the start of the calibration until
//!   `record_seconds_after` after it ended (header row names every column, see [`CSV_COLUMNS`]);
//! * `frame-<sequence>.pgm` — every Nth full-resolution camera frame (the CSV's `frame_file`
//!   column links rows to images);
//! * `session.txt` — camera, monitor and tracking settings.
//!
//! Disk use is bounded: the whole `<DIR>` is capped at `record_max_mb`. Images stop first; the
//! CSV stops at the cap as well. A session never starts when `<DIR>` is already full.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use gaze_core::{Quality, TrackingState};
use gaze_types::{FaceBox, GazeEstimate, GrayImage};

use crate::engine::EngineKind;

/// Feature values recorded per frame (subset of [`gaze_core::Features`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FeatureRow {
    /// Mean iris offset (face units).
    pub eye_offset: [f32; 2],
    /// Head-compensated offset (the regression's main input).
    pub gaze_offset: [f32; 2],
    /// Anchor displacement since the reference.
    pub head_position: [f32; 2],
    /// ln(scale / reference scale).
    pub log_scale: f32,
    /// Roll relative to the reference (rad).
    pub roll: f32,
    /// Nose parallax.
    pub parallax: [f32; 2],
}

/// The landmark tracker's measurement recorded per frame. Eye index 0 is the image-left eye
/// (the subject's right), as in the classical `_l` / `_r` columns.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LandmarkRow {
    /// Model face-presence score.
    pub presence: f32,
    /// Iris offset per eye `[along, across]` in the eye's corner frame, eye widths.
    pub iris: [[f32; 2]; 2],
    /// Per-eye confidence (iris fit × openness ramp; 0 when the eye is dropped).
    pub iris_confidence: [f32; 2],
    /// Lid gap / eye width per eye (absolute, not relative to the open-eye baseline).
    pub openness: [f32; 2],
    /// Head yaw, pitch, roll, radians.
    pub pose: [f32; 3],
    /// Outer eye-corner distance, pixels.
    pub eye_span: f32,
    /// Eye-corner centroid, frame widths / heights.
    pub head_position: [f32; 2],
}

/// Everything recorded about one frame.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameRecord {
    /// The tracker that produced it (its classical-only columns are empty for the landmark one).
    pub engine: EngineKind,
    /// Capture time, shell clock (s).
    pub t: f64,
    /// Camera frame sequence number.
    pub sequence: u64,
    /// A calibration run is in progress.
    pub calibrating: bool,
    /// Open collect window: target index and position.
    pub target: Option<(usize, [f32; 2])>,
    /// Tracker state.
    pub state: TrackingState,
    /// OS face box passed to the tracker this frame.
    pub face: Option<FaceBox>,
    /// Tracker quality numbers.
    pub quality: Quality,
    /// Classical features, when the frame produced an observation.
    pub features: Option<FeatureRow>,
    /// Landmark measurement, when the landmark tracker produced one.
    pub landmarks: Option<LandmarkRow>,
    /// Calibrated, unfiltered gaze.
    pub raw_gaze: Option<[f32; 2]>,
    /// The estimate sent to the heatmap (after the confidence gate and covariance scale).
    pub estimate: Option<GazeEstimate>,
}

/// CSV column names, in order.
pub const CSV_COLUMNS: &[&str] = &[
    "t",
    "sequence",
    "calibrating",
    "target_index",
    "target_x",
    "target_y",
    "state",
    "face_x",
    "face_y",
    "face_w",
    "face_h",
    "anchor_ncc",
    "nose_ncc",
    "eye_quality_l",
    "eye_quality_r",
    "eye_open_l",
    "eye_open_r",
    "eye_valid_l",
    "eye_valid_r",
    "eye_disagreement",
    "blink",
    "confidence",
    "eye_offset_x",
    "eye_offset_y",
    "gaze_offset_x",
    "gaze_offset_y",
    "head_x",
    "head_y",
    "log_scale",
    "roll",
    "parallax_x",
    "parallax_y",
    "raw_gaze_x",
    "raw_gaze_y",
    "est_x",
    "est_y",
    "est_cov_xx",
    "est_cov_xy",
    "est_cov_yy",
    "est_confidence",
    "frame_file",
    // Added with the landmark tracker (after frame_file, so earlier columns keep their place).
    "engine",
    "lm_presence",
    "lm_iris_h_l",
    "lm_iris_v_l",
    "lm_iris_h_r",
    "lm_iris_v_r",
    "lm_iris_conf_l",
    "lm_iris_conf_r",
    "lm_open_l",
    "lm_open_r",
    "lm_yaw",
    "lm_pitch",
    "lm_roll",
    "lm_eye_span",
    "lm_head_x",
    "lm_head_y",
];

/// The header line (with newline).
pub fn csv_header() -> String {
    let mut s = CSV_COLUMNS.join(",");
    s.push('\n');
    s
}

fn state_name(s: TrackingState) -> &'static str {
    match s {
        TrackingState::NoFace => "no_face",
        TrackingState::Tracking => "tracking",
        TrackingState::Coasting => "coasting",
        TrackingState::ReferenceNotFound => "reference_not_found",
    }
}

/// One data line (with newline). Missing values are empty fields.
pub fn csv_row(r: &FrameRecord, frame_file: &str) -> String {
    fn num(s: &mut String, v: Option<f64>) {
        if let Some(v) = v
            && v.is_finite()
        {
            let _ = write!(s, "{v:.5}");
        }
        s.push(',');
    }
    let mut s = String::with_capacity(320);
    let opt = |v: Option<f32>| v.map(f64::from);
    num(&mut s, Some(r.t));
    num(&mut s, Some(r.sequence as f64));
    num(&mut s, Some(f64::from(u8::from(r.calibrating))));
    num(&mut s, r.target.map(|(i, _)| i as f64));
    num(&mut s, opt(r.target.map(|(_, p)| p[0])));
    num(&mut s, opt(r.target.map(|(_, p)| p[1])));
    s.push_str(state_name(r.state));
    s.push(',');
    let mut f = |v: Option<f64>| num(&mut s, v);
    let q = &r.quality;
    for v in [r.face.map(|b| b.x), r.face.map(|b| b.y), r.face.map(|b| b.w), r.face.map(|b| b.h)] {
        f(opt(v));
    }
    // Classical-only quality numbers: empty for the landmark tracker.
    let classical = r.engine == EngineKind::Classical;
    for v in [q.anchor_ncc, q.nose_ncc, q.eye_quality[0], q.eye_quality[1]] {
        f(opt(classical.then_some(v)));
    }
    for v in [q.eye_openness[0], q.eye_openness[1]] {
        f(opt(Some(v)));
    }
    f(Some(f64::from(u8::from(q.eye_valid[0]))));
    f(Some(f64::from(u8::from(q.eye_valid[1]))));
    f(opt(Some(q.eye_disagreement)));
    f(Some(f64::from(u8::from(q.blink))));
    f(opt(Some(q.confidence)));
    let ft = r.features.as_ref();
    for v in [
        ft.map(|x| x.eye_offset[0]),
        ft.map(|x| x.eye_offset[1]),
        ft.map(|x| x.gaze_offset[0]),
        ft.map(|x| x.gaze_offset[1]),
        ft.map(|x| x.head_position[0]),
        ft.map(|x| x.head_position[1]),
        ft.map(|x| x.log_scale),
        ft.map(|x| x.roll),
        ft.map(|x| x.parallax[0]),
        ft.map(|x| x.parallax[1]),
        r.raw_gaze.map(|g| g[0]),
        r.raw_gaze.map(|g| g[1]),
    ] {
        f(opt(v));
    }
    let e = r.estimate.as_ref();
    for v in [
        e.map(|e| e.pos[0]),
        e.map(|e| e.pos[1]),
        e.map(|e| e.cov[0][0]),
        e.map(|e| e.cov[0][1]),
        e.map(|e| e.cov[1][1]),
        e.map(|e| e.confidence),
    ] {
        f(opt(v));
    }
    s.push_str(frame_file);
    s.push(',');
    s.push_str(r.engine.label());
    s.push(',');
    let l = r.landmarks.as_ref();
    for v in [
        l.map(|l| l.presence),
        l.map(|l| l.iris[0][0]),
        l.map(|l| l.iris[0][1]),
        l.map(|l| l.iris[1][0]),
        l.map(|l| l.iris[1][1]),
        l.map(|l| l.iris_confidence[0]),
        l.map(|l| l.iris_confidence[1]),
        l.map(|l| l.openness[0]),
        l.map(|l| l.openness[1]),
        l.map(|l| l.pose[0]),
        l.map(|l| l.pose[1]),
        l.map(|l| l.pose[2]),
        l.map(|l| l.eye_span),
        l.map(|l| l.head_position[0]),
        l.map(|l| l.head_position[1]),
    ] {
        num(&mut s, opt(v));
    }
    // `num` ends every field with a comma; the line ends without one.
    s.pop();
    s.push('\n');
    s
}

/// `YYYYMMDD-HHMMSS` (UTC) for a Unix time.
pub fn utc_stamp(unix_seconds: u64) -> String {
    let days = (unix_seconds / 86_400) as i64;
    let secs = unix_seconds % 86_400;
    // Howard Hinnant's civil-from-days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}-{:02}{:02}{:02}", secs / 3600, (secs / 60) % 60, secs % 60)
}

/// Bytes used by files in `dir` and its direct subfolders.
fn folder_size(dir: &Path) -> u64 {
    let mut total = 0;
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    for e in rd.flatten() {
        let Ok(md) = e.metadata() else { continue };
        if md.is_dir() {
            if let Ok(sub) = std::fs::read_dir(e.path()) {
                total += sub.flatten().filter_map(|f| f.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum::<u64>();
            }
        } else {
            total += md.len();
        }
    }
    total
}

/// Recording settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RecorderConfig {
    /// Root folder.
    pub dir: PathBuf,
    /// Save every Nth frame as PGM.
    pub frame_every: u32,
    /// Cap on the root folder, bytes.
    pub max_bytes: u64,
    /// Seconds to keep recording after a calibration ends.
    pub seconds_after: f64,
}

struct Session {
    dir: PathBuf,
    csv: BufWriter<File>,
    budget: u64,
    used: u64,
    rows: u64,
    images: bool,
    until: Option<f64>,
}

/// Records sessions; all methods are cheap no-ops while not recording.
pub struct Recorder {
    cfg: RecorderConfig,
    session: Option<Session>,
}

impl Recorder {
    /// A recorder writing under `cfg.dir`.
    pub fn new(cfg: RecorderConfig) -> Self {
        Self { cfg, session: None }
    }

    /// True while a session is open.
    pub fn is_recording(&self) -> bool {
        self.session.is_some()
    }

    /// Folder of the open session.
    pub fn session_dir(&self) -> Option<&Path> {
        self.session.as_ref().map(|s| s.dir.as_path())
    }

    /// Starts a new session (closing any open one). `description` goes to `session.txt`.
    pub fn start(&mut self, description: &str) {
        self.stop();
        let used = folder_size(&self.cfg.dir);
        // Room for at least the header, the description and a few rows.
        let needed = (csv_header().len() + description.len() + 1024) as u64;
        if used + needed > self.cfg.max_bytes {
            tracing::warn!("recording folder {} is full ({} MB); not recording", self.cfg.dir.display(), used >> 20);
            return;
        }
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let mut dir = self.cfg.dir.join(format!("gaze-{}", utc_stamp(stamp)));
        let mut n = 2;
        while dir.exists() {
            dir = self.cfg.dir.join(format!("gaze-{}-{n}", utc_stamp(stamp)));
            n += 1;
        }
        let opened = (|| -> std::io::Result<BufWriter<File>> {
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("session.txt"), description)?;
            let mut csv = BufWriter::new(File::create(dir.join("frames.csv"))?);
            csv.write_all(csv_header().as_bytes())?;
            Ok(csv)
        })();
        match opened {
            Ok(csv) => {
                tracing::info!("recording to {}", dir.display());
                let used_here = csv_header().len() as u64 + description.len() as u64;
                self.session = Some(Session {
                    dir,
                    csv,
                    budget: self.cfg.max_bytes - used,
                    used: used_here,
                    rows: 0,
                    images: true,
                    until: None,
                });
            }
            Err(e) => tracing::warn!("cannot record to {}: {e}", dir.display()),
        }
    }

    /// The calibration ended at `now`: keep recording for `seconds_after`, then stop.
    pub fn calibration_ended(&mut self, now: f64) {
        if let Some(s) = &mut self.session {
            s.until = Some(now + self.cfg.seconds_after);
        }
    }

    /// Closes the session.
    pub fn stop(&mut self) {
        if let Some(mut s) = self.session.take() {
            let _ = s.csv.flush();
            tracing::info!("recording finished: {} frames, {:.1} MB in {}", s.rows, s.used as f64 / 1e6, s.dir.display());
        }
    }

    /// Records one frame (and maybe its image).
    pub fn record(&mut self, r: &FrameRecord, image: &GrayImage) {
        let Some(s) = &mut self.session else { return };
        if s.until.is_some_and(|u| r.t >= u) {
            self.stop();
            return;
        }
        let mut file = String::new();
        let image_bytes = 20 + u64::from(image.width) * u64::from(image.height);
        if s.images && self.cfg.frame_every > 0 && s.rows.is_multiple_of(u64::from(self.cfg.frame_every)) {
            // Keep ~5% of the budget for the CSV once images stop.
            if s.used + image_bytes > s.budget - s.budget / 20 {
                tracing::warn!("recording: size cap reached, no more images");
                s.images = false;
            } else {
                let name = format!("frame-{:06}.pgm", r.sequence);
                match gaze_capture::write_pgm(s.dir.join(&name), image) {
                    Ok(()) => {
                        s.used += image_bytes;
                        file = name;
                    }
                    Err(e) => {
                        tracing::warn!("recording: cannot write an image ({e}); images off");
                        s.images = false;
                    }
                }
            }
        }
        let line = csv_row(r, &file);
        if s.used + line.len() as u64 > s.budget {
            tracing::warn!("recording: size cap reached; stopping");
            self.stop();
            return;
        }
        if let Err(e) = s.csv.write_all(line.as_bytes()) {
            tracing::warn!("recording: write failed ({e}); stopping");
            self.stop();
            return;
        }
        s.used += line.len() as u64;
        s.rows += 1;
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> FrameRecord {
        FrameRecord {
            t: 12.5,
            sequence: 42,
            calibrating: true,
            target: Some((3, [0.1, 0.9])),
            state: TrackingState::Tracking,
            face: Some(FaceBox { x: 10.0, y: 20.0, w: 100.0, h: 120.0 }),
            quality: Quality { anchor_ncc: 0.9, confidence: 0.75, eye_valid: [true, false], ..Quality::default() },
            features: Some(FeatureRow { eye_offset: [0.01, -0.02], gaze_offset: [0.011, -0.021], ..FeatureRow::default() }),
            raw_gaze: Some([0.2, 0.8]),
            estimate: None,
            ..FrameRecord::default()
        }
    }

    #[test]
    fn csv_rows_match_the_header() {
        let header = csv_header();
        assert!(header.starts_with("t,sequence,calibrating,target_index"));
        assert!(header.contains(",frame_file,engine,lm_presence,") && header.ends_with(",lm_head_y\n"));
        let cols = header.trim_end().split(',').count();
        assert_eq!(cols, CSV_COLUMNS.len());
        let row = csv_row(&record(), "frame-000042.pgm");
        let fields: Vec<&str> = row.trim_end().split(',').collect();
        assert_eq!(fields.len(), cols, "{row}");
        let get = |name: &str| fields[CSV_COLUMNS.iter().position(|c| *c == name).unwrap()];
        assert_eq!(get("t"), "12.50000");
        assert_eq!(get("sequence"), "42.00000");
        assert_eq!(get("target_index"), "3.00000");
        assert_eq!(get("target_y"), "0.90000");
        assert_eq!(get("state"), "tracking");
        assert_eq!(get("face_w"), "100.00000");
        assert_eq!(get("eye_valid_l"), "1.00000");
        assert_eq!(get("eye_valid_r"), "0.00000");
        assert_eq!(get("gaze_offset_y"), "-0.02100");
        assert_eq!(get("raw_gaze_x"), "0.20000");
        assert_eq!(get("est_x"), "");
        assert_eq!(get("frame_file"), "frame-000042.pgm");
        assert_eq!((get("engine"), get("anchor_ncc"), get("lm_presence"), get("lm_head_y")), ("classical", "0.90000", "", ""));
        // A frame with nothing: same column count, empty optional fields.
        let empty = csv_row(&FrameRecord::default(), "");
        assert_eq!(empty.trim_end_matches('\n').split(',').count(), cols);
        assert!(empty.contains(",no_face,"));
    }

    /// The landmark tracker's rows: its own columns filled, the classical-only ones empty, the
    /// engine-neutral ones (openness, validity, blink, confidence, gaze) as before.
    #[test]
    fn landmark_rows_fill_their_own_columns() {
        let r = FrameRecord {
            engine: EngineKind::Landmarks,
            features: None,
            landmarks: Some(LandmarkRow {
                presence: 0.97,
                iris: [[0.01, -0.02], [0.03, -0.04]],
                iris_confidence: [0.8, 0.7],
                openness: [0.3, 0.29],
                pose: [0.1, -0.2, 0.05],
                eye_span: 180.0,
                head_position: [0.48, 0.41],
            }),
            ..record()
        };
        let row = csv_row(&r, "");
        let fields: Vec<&str> = row.trim_end().split(',').collect();
        assert_eq!(fields.len(), CSV_COLUMNS.len(), "{row}");
        let get = |name: &str| fields[CSV_COLUMNS.iter().position(|c| *c == name).unwrap()];
        assert_eq!(get("engine"), "landmarks");
        for (col, want) in [
            ("lm_presence", "0.97000"),
            ("lm_iris_h_l", "0.01000"),
            ("lm_iris_v_r", "-0.04000"),
            ("lm_iris_conf_r", "0.70000"),
            ("lm_open_l", "0.30000"),
            ("lm_yaw", "0.10000"),
            ("lm_roll", "0.05000"),
            ("lm_eye_span", "180.00000"),
            ("lm_head_y", "0.41000"),
        ] {
            assert!(get(col).starts_with(&want[..6]), "{col}: {} vs {want}", get(col));
        }
        for col in ["anchor_ncc", "nose_ncc", "eye_quality_l", "eye_quality_r", "eye_offset_x", "parallax_y"] {
            assert_eq!(get(col), "", "{col} is classical-only");
        }
        assert_eq!((get("eye_valid_l"), get("confidence"), get("raw_gaze_x")), ("1.00000", "0.75000", "0.20000"));
    }

    #[test]
    fn utc_stamps() {
        assert_eq!(utc_stamp(0), "19700101-000000");
        assert_eq!(utc_stamp(951_782_400), "20000229-000000");
        assert_eq!(utc_stamp(1_797_249_845), "20261214-120405");
    }

    #[test]
    fn records_bounded_sessions() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-rec-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut rec = Recorder::new(RecorderConfig { dir: dir.clone(), frame_every: 2, max_bytes: 4000, seconds_after: 1.0 });
        rec.start("test session");
        let session = rec.session_dir().unwrap().to_path_buf();
        let img = GrayImage { width: 20, height: 10, data: vec![7; 200] };
        let mut r = record();
        for k in 0..6 {
            r.sequence = k;
            r.t = 0.1 * k as f64;
            rec.record(&r, &img);
        }
        rec.calibration_ended(0.6);
        for k in 6..40 {
            r.sequence = k;
            r.t = 0.1 * k as f64;
            rec.record(&r, &img);
        }
        // Stopped by the 1 s after-window (t >= 1.6) or the size cap, whichever came first.
        assert!(!rec.is_recording());
        let csv = std::fs::read_to_string(session.join("frames.csv")).unwrap();
        let lines: Vec<&str> = csv.lines().collect();
        assert!(lines.len() >= 2 && lines.len() <= 17, "{} lines", lines.len());
        let file_col = CSV_COLUMNS.iter().position(|c| *c == "frame_file").unwrap();
        assert_eq!(lines[1].split(',').nth(file_col), Some("frame-000000.pgm"));
        assert!(session.join("frame-000000.pgm").exists());
        assert!(!session.join("frame-000001.pgm").exists());
        assert!(folder_size(&dir) <= 4000, "{}", folder_size(&dir));
        // The folder is now (nearly) full: a later session is refused or capped.
        rec.start("second");
        for k in 0..100 {
            r.sequence = k;
            rec.record(&r, &img);
        }
        rec.stop();
        assert!(folder_size(&dir) <= 4000, "{}", folder_size(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
