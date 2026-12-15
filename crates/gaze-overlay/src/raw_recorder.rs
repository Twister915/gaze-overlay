//! Raw recording for offline work on the tracker (`--record-raw <DIR>` /
//! `[debug] record_raw_dir`): during a calibration run **every** camera frame is saved, luma and
//! chroma, with a CSV row saying what the screen showed when it was captured.
//!
//! Each run gets a folder `<DIR>\gaze-raw-<UTC date>-<time>\` holding
//!
//! * `frame-<sequence>.pgm` — the full-resolution gray (luma, Y) image, binary PGM;
//! * `frame-<sequence>.u.pgm`, `frame-<sequence>.v.pgm` — the colour planes (Cb, Cr) at half
//!   width and height (4:2:0), raw camera code values, same PGM format; absent when the camera
//!   format has no chroma;
//! * `frames.csv` — one row per frame saved (header names every column, see
//!   [`raw_csv_columns`]): the calibration phase and dot, timestamps, drop counters, the face
//!   box when the detector ran, and the tracker's columns of the normal recording;
//! * `metadata.txt` — camera, capture format, frame and monitor size, the file layout, the dot
//!   order and timings, the timeline of calibration phases, and final counts. Written when the
//!   run starts and rewritten when it ends.
//!
//! The camera thread never waits for the disk: frames go to a writer thread through a queue
//! bounded in frames and in bytes ([`RawConfig::queue_frames`], [`RawConfig::queue_bytes`]:
//! about 1 s of 1080p); when it is full the frame is dropped and counted (the
//! next saved row's `writer_dropped`, and the total in `metadata.txt`). Each run is capped at
//! [`RawConfig::max_bytes`]; at the cap the writer stops saving frames, logs it, and still
//! finishes the CSV and metadata.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gaze_capture::ChromaPlanes;
use gaze_types::GrayImage;

use crate::backend::CalibrationStage;
use crate::recorder::{CSV_COLUMNS, FrameRecord, csv_row, utc_stamp};

/// Default writer queue length limit, frames.
pub const DEFAULT_QUEUE_FRAMES: usize = 48;
/// Default writer queue memory limit: about 1 s of 1080p video with chroma (3.1 MB a frame),
/// 1.5 s at 720p.
pub const DEFAULT_QUEUE_BYTES: u64 = 96 << 20;

/// Raw-recording settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RawConfig {
    /// Root folder; each run gets a subfolder.
    pub dir: PathBuf,
    /// Cap per run, bytes (images, CSV; the small metadata file may go a little over).
    pub max_bytes: u64,
    /// Frames the writer queue holds before new ones are dropped.
    pub queue_frames: usize,
    /// Image bytes the writer queue holds before new frames are dropped (a frame is always
    /// taken into an empty queue).
    pub queue_bytes: u64,
}

impl RawConfig {
    /// Default queue limits for `dir` and a per-run cap of `max_bytes`.
    pub fn new(dir: PathBuf, max_bytes: u64) -> Self {
        Self { dir, max_bytes, queue_frames: DEFAULT_QUEUE_FRAMES, queue_bytes: DEFAULT_QUEUE_BYTES }
    }
}

/// Memory a queued frame holds (its pixel buffers).
fn frame_bytes(f: &RawFrame) -> u64 {
    let chroma = f.chroma.as_ref().map_or(0, |c| c.u.data.len() + c.v.data.len());
    (f.image.data.len() + chroma) as u64
}

/// One camera frame to save.
#[derive(Debug, Clone, PartialEq)]
pub struct RawFrame {
    /// The tracker's view of the frame (its `t` and `sequence` are the frame's).
    pub record: FrameRecord,
    /// Arrival time at the capture thread, shell clock (s).
    pub arrival_t: f64,
    /// Device timestamp (100 ns units, the camera's own clock), when the driver gave one.
    pub device_time_hns: Option<i64>,
    /// Frames the camera mailbox dropped just before this one (the tracker was busy).
    pub camera_dropped: u64,
    /// Face detection ran on this frame (`record.face` is its result; `None` = no face found).
    pub face_checked: bool,
    /// Luma.
    pub image: GrayImage,
    /// Chroma planes, when the capture delivers them.
    pub chroma: Option<ChromaPlanes>,
}

/// Columns of `frames.csv`: these, then the normal recording's [`CSV_COLUMNS`] (`t` …
/// `frame_file`, `engine`, `lm_*`), then `u_file`, `v_file`.
pub const RAW_PREFIX_COLUMNS: &[&str] =
    &["phase", "dot_index", "dot_x", "dot_y", "arrival_t", "device_time_hns", "camera_dropped", "writer_dropped", "face_checked"];

/// Trailing columns of `frames.csv`.
pub const RAW_SUFFIX_COLUMNS: &[&str] = &["u_file", "v_file"];

/// Every column of `frames.csv`, in order.
pub fn raw_csv_columns() -> Vec<&'static str> {
    RAW_PREFIX_COLUMNS.iter().chain(CSV_COLUMNS).chain(RAW_SUFFIX_COLUMNS).copied().collect()
}

/// The header line (with newline).
pub fn raw_csv_header() -> String {
    let mut s = raw_csv_columns().join(",");
    s.push('\n');
    s
}

/// What the screen showed from time `t` on.
#[derive(Debug, Clone, PartialEq)]
pub struct StageMark {
    /// Shell-clock time the stage started.
    pub t: f64,
    /// [`CalibrationStage::label`].
    pub label: &'static str,
    /// The dot shown, if any.
    pub target: Option<(usize, [f32; 2])>,
}

/// The stage showing at time `t`: the last one that started at or before `t` (the first one
/// for frames captured before any stage was reported).
pub fn stage_at(timeline: &[StageMark], t: f64) -> Option<&StageMark> {
    timeline.iter().rev().find(|m| m.t <= t).or(timeline.first())
}

/// One `frames.csv` line (with newline).
pub fn raw_csv_row(frame: &RawFrame, stage: Option<&StageMark>, writer_dropped: u64, files: [&str; 3]) -> String {
    let mut s = String::with_capacity(400);
    s.push_str(stage.map_or("", |m| m.label));
    s.push(',');
    if let Some((i, p)) = stage.and_then(|m| m.target) {
        let _ = write!(s, "{i},{:.5},{:.5},", p[0], p[1]);
    } else {
        s.push_str(",,,");
    }
    let _ = write!(s, "{:.5},", frame.arrival_t);
    if let Some(d) = frame.device_time_hns {
        let _ = write!(s, "{d}");
    }
    let _ = write!(s, ",{},{writer_dropped},{},", frame.camera_dropped, u8::from(frame.face_checked));
    // The normal recording's columns, ending with the landmark ones (newline replaced).
    let row = csv_row(&frame.record, files[0]);
    s.push_str(row.trim_end_matches('\n'));
    let _ = writeln!(s, ",{},{}", files[1], files[2]);
    s
}

/// The PGM file size of an image.
fn pgm_bytes(img: &GrayImage) -> u64 {
    format!("P5\n{} {}\n255\n", img.width, img.height).len() as u64 + u64::from(img.width) * u64::from(img.height)
}

/// What a finished run wrote (returned by the writer thread; also logged).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RawSummary {
    /// The run's folder.
    pub dir: PathBuf,
    /// Frames saved (rows in `frames.csv`).
    pub frames_written: u64,
    /// Frames dropped because the writer queue was full.
    pub frames_dropped: u64,
    /// Frames not saved because the size cap was reached.
    pub frames_after_cap: u64,
    /// Bytes written (images and CSV).
    pub bytes: u64,
    /// The size cap stopped the recording.
    pub cap_reached: bool,
    /// Why the run ended.
    pub stop_reason: String,
}

/// Shared between the producer and the writer; read by the writer when the queue closes.
#[derive(Debug, Default)]
struct Shared {
    timeline: Vec<StageMark>,
    plan: Option<String>,
    stop_reason: String,
}

/// Lock-free counters shared by the producer and the writer (the capture side never waits on
/// the writer's lock to drop a frame).
#[derive(Debug, Default)]
struct Counters {
    /// The size cap was reached (or the disk failed): no more frames are wanted.
    full: AtomicBool,
    /// Pixel bytes queued and not yet written.
    queued_bytes: AtomicU64,
    /// Frames dropped because the queue was full.
    dropped: AtomicU64,
}

struct Job {
    frame: RawFrame,
    bytes: u64,
    writer_dropped: u64,
}

struct Producer {
    tx: SyncSender<Job>,
    dir: PathBuf,
    shared: Arc<Mutex<Shared>>,
    counters: Arc<Counters>,
    dropped_since_row: u64,
}

/// Records raw calibration runs. All methods return quickly; the disk work happens on a writer
/// thread per run.
pub struct RawRecorder {
    cfg: RawConfig,
    session: Option<Producer>,
    writers: Vec<JoinHandle<RawSummary>>,
    /// Summaries of writers that already finished (the last few), for [`RawRecorder::finish`].
    done: Vec<RawSummary>,
}

/// Finished-writer summaries kept for [`RawRecorder::finish`].
const KEEP_SUMMARIES: usize = 8;

fn lock(s: &Mutex<Shared>) -> std::sync::MutexGuard<'_, Shared> {
    s.lock().unwrap_or_else(PoisonError::into_inner)
}

impl RawRecorder {
    /// A recorder writing under `cfg.dir`.
    pub fn new(cfg: RawConfig) -> Self {
        Self { cfg, session: None, writers: Vec::new(), done: Vec::new() }
    }

    /// Joins writers that have finished (never waits), keeping their summaries.
    fn reap(&mut self) {
        let (finished, busy): (Vec<_>, Vec<_>) = std::mem::take(&mut self.writers).into_iter().partition(|h| h.is_finished());
        self.writers = busy;
        self.done.extend(finished.into_iter().filter_map(|h| h.join().ok()));
        let excess = self.done.len().saturating_sub(KEEP_SUMMARIES);
        self.done.drain(..excess);
    }

    /// The root folder.
    pub fn root(&self) -> &Path {
        &self.cfg.dir
    }

    /// True while a run is being recorded.
    pub fn is_recording(&self) -> bool {
        self.session.is_some()
    }

    /// Folder of the run being recorded.
    pub fn session_dir(&self) -> Option<&Path> {
        self.session.as_ref().map(|s| s.dir.as_path())
    }

    /// True while frames are wanted (recording and the size cap not reached). Check before
    /// building a [`RawFrame`].
    pub fn wants_frames(&self) -> bool {
        self.session.as_ref().is_some_and(|s| !s.counters.full.load(Ordering::Acquire))
    }

    /// Starts recording a run (ending any open one). `header` describes the camera and the
    /// setup; it opens `metadata.txt`. Returns the run's folder.
    pub fn start(&mut self, header: &str) -> Option<PathBuf> {
        self.stop("a new calibration started");
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let mut dir = self.cfg.dir.join(format!("gaze-raw-{}", utc_stamp(stamp)));
        let mut n = 2;
        while dir.exists() {
            dir = self.cfg.dir.join(format!("gaze-raw-{}-{n}", utc_stamp(stamp)));
            n += 1;
        }
        let opened = (|| -> std::io::Result<BufWriter<File>> {
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("metadata.txt"), format!("{header}\n{}\nstatus: recording in progress\n", layout_text(self.cfg.max_bytes)))?;
            let mut csv = BufWriter::new(File::create(dir.join("frames.csv"))?);
            csv.write_all(raw_csv_header().as_bytes())?;
            Ok(csv)
        })();
        let csv = match opened {
            Ok(csv) => csv,
            Err(e) => {
                tracing::warn!("raw recording: cannot write to {}: {e}; not recording this run", dir.display());
                return None;
            }
        };
        let (tx, rx) = mpsc::sync_channel::<Job>(self.cfg.queue_frames.max(1));
        let shared = Arc::new(Mutex::new(Shared::default()));
        let counters = Arc::new(Counters::default());
        let writer = Writer {
            dir: dir.clone(),
            csv,
            header: header.to_string(),
            max_bytes: self.cfg.max_bytes,
            used: raw_csv_header().len() as u64,
            shared: Arc::clone(&shared),
            counters: Arc::clone(&counters),
            summary: RawSummary { dir: dir.clone(), ..RawSummary::default() },
        };
        let spawned = std::thread::Builder::new().name("gaze-raw-writer".into()).spawn(move || writer.run(rx));
        match spawned {
            Ok(h) => self.writers.push(h),
            Err(e) => {
                tracing::warn!("raw recording: cannot start the writer thread ({e}); not recording this run");
                return None;
            }
        }
        tracing::info!("raw recording: saving every camera frame of this calibration to {}", dir.display());
        self.session = Some(Producer { tx, dir: dir.clone(), shared, counters, dropped_since_row: 0 });
        Some(dir)
    }

    /// The calibration screen changed at shell time `t`. Frames are labelled by their capture
    /// time when the writer saves them, so a report arriving a little after frames of the new
    /// stage were queued still labels them.
    pub fn stage(&mut self, t: f64, stage: &CalibrationStage) {
        let Some(s) = &mut self.session else { return };
        let mark = StageMark { t, label: stage.label(), target: stage.target() };
        let mut sh = lock(&s.shared);
        // Keep the timeline ordered even if a report arrives out of order.
        let at = sh.timeline.partition_point(|m| m.t <= t);
        sh.timeline.insert(at, mark);
        if let CalibrationStage::Intro { targets, intro_seconds, travel_seconds, collect_seconds, reference_timeout_seconds } = stage {
            let mut plan = format!(
                "dots: {} (normalized x, y; first = screen centre)\nintro {intro_seconds:.2} s, travel/settle {travel_seconds:.2} s, collect {collect_seconds:.2} s per dot, head-reference wait at the first dot up to {reference_timeout_seconds:.1} s\n",
                targets.len()
            );
            for (i, p) in targets.iter().enumerate() {
                let _ = writeln!(plan, "  dot {i}: {:.4}, {:.4}", p[0], p[1]);
            }
            sh.plan = Some(plan);
        }
    }

    /// Queues a frame. Never blocks or waits on the writer: when it is behind (queue
    /// at [`RawConfig::queue_frames`] or [`RawConfig::queue_bytes`]) the frame is dropped and
    /// counted. Returns the frame when it was not taken (not recording, cap reached, queue full)
    /// so the caller can reuse its buffers.
    pub fn record(&mut self, frame: RawFrame) -> Option<RawFrame> {
        let Some(s) = &mut self.session else { return Some(frame) };
        let c = &s.counters;
        if c.full.load(Ordering::Acquire) {
            return Some(frame);
        }
        let bytes = frame_bytes(&frame);
        let queued = c.queued_bytes.load(Ordering::Acquire);
        let fits = queued == 0 || queued.saturating_add(bytes) <= self.cfg.queue_bytes;
        let refused = if fits {
            // Counted before sending, so the writer's subtraction never goes below zero.
            c.queued_bytes.fetch_add(bytes, Ordering::AcqRel);
            match s.tx.try_send(Job { frame, bytes, writer_dropped: s.dropped_since_row }) {
                Ok(()) => {
                    s.dropped_since_row = 0;
                    return None;
                }
                Err(TrySendError::Full(job) | TrySendError::Disconnected(job)) => {
                    c.queued_bytes.fetch_sub(bytes, Ordering::AcqRel);
                    job.frame
                }
            }
        } else {
            frame
        };
        s.dropped_since_row += 1;
        let total = c.dropped.fetch_add(1, Ordering::AcqRel) + 1;
        if total == 1 || total.is_multiple_of(30) {
            tracing::warn!("raw recording: the disk is not keeping up; {total} frames dropped so far");
        }
        Some(refused)
    }

    /// Ends the run being recorded (if any). The writer finishes the queued frames and the
    /// files on its own thread and logs the folder when done.
    pub fn stop(&mut self, reason: &str) {
        if let Some(s) = self.session.take() {
            lock(&s.shared).stop_reason = reason.to_string();
            drop(s.tx); // the writer drains the queue, then finishes
        }
        self.reap();
    }

    /// Stops and waits up to `timeout` for the writer threads to finish; returns what the
    /// recent runs wrote (oldest first; the last few runs). Writers still busy after the
    /// timeout are left to finish on their own.
    pub fn finish(&mut self, reason: &str, timeout: Duration) -> Vec<RawSummary> {
        self.stop(reason);
        let deadline = Instant::now() + timeout;
        while self.writers.iter().any(|h| !h.is_finished()) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.reap();
        if !self.writers.is_empty() {
            tracing::warn!("raw recording: {} writer(s) still saving; they finish in the background", self.writers.len());
        }
        std::mem::take(&mut self.done)
    }
}

impl Drop for RawRecorder {
    fn drop(&mut self) {
        // Detach rather than block: whoever owns the recorder must not stall on the disk.
        self.stop("shutting down");
    }
}

/// The fixed part of `metadata.txt` describing the files.
fn layout_text(max_bytes: u64) -> String {
    format!(
        "files:
  frame-<sequence>.pgm    luma (Y), full resolution, binary PGM (P5, maxval 255), not mirrored
  frame-<sequence>.u.pgm  chroma Cb (U), ceil(width/2) x ceil(height/2), raw camera code values
                          (usually 16..240, 128 = no colour); sample (x, y) covers luma pixels
                          (2x..2x+1, 2y..2y+1); NV12 de-interleaved, YUY2 vertically averaged
  frame-<sequence>.v.pgm  chroma Cr (V), same layout; both absent when the capture had no chroma
  frames.csv              one row per saved frame; columns: {}
    phase/dot_*: what the calibration screen showed when the frame was captured (intro, travel =
      dot moving/settling, wait_reference = first dot waiting for the head reference, collect,
      posture = the head-movement step at the end of a run (the user looks at the dot in dot_*
      and moves the head; dot_index is one past the last calibration dot), touchup = a quick
      re-centre's dot collecting, computing); t = capture time and arrival_t = arrival time,
      seconds on the overlay's clock;
      device_time_hns = camera clock, 100 ns; camera_dropped = frames the camera mailbox dropped
      before this one (tracker busy); writer_dropped = frames dropped before this row because
      the disk queue was full; face_checked = 1 when face detection ran (face_* = its box, empty
      when it found none); target_* = the collect window the tracker was in; the rest as in the
      normal --record CSV.
size cap: {} MB per run",
        raw_csv_columns().join(","),
        max_bytes >> 20
    )
}

struct Writer {
    dir: PathBuf,
    csv: BufWriter<File>,
    header: String,
    max_bytes: u64,
    used: u64,
    shared: Arc<Mutex<Shared>>,
    counters: Arc<Counters>,
    summary: RawSummary,
}

impl Writer {
    fn run(mut self, rx: mpsc::Receiver<Job>) -> RawSummary {
        while let Ok(job) = rx.recv() {
            let queued = job.bytes;
            if self.counters.full.load(Ordering::Acquire) {
                self.summary.frames_after_cap += 1;
            } else {
                self.write(job);
            }
            // The frame's buffers are freed: room in the queue again.
            self.counters.queued_bytes.fetch_sub(queued, Ordering::AcqRel);
        }
        self.finish();
        self.summary
    }

    fn stop_saving(&mut self, why: String) {
        tracing::warn!("raw recording: {why}; no more frames are saved to {}", self.dir.display());
        self.counters.full.store(true, Ordering::Release);
    }

    fn write(&mut self, job: Job) {
        let f = &job.frame;
        let seq = f.record.sequence;
        let mut bytes = pgm_bytes(&f.image);
        if let Some(c) = &f.chroma {
            bytes += pgm_bytes(&c.u) + pgm_bytes(&c.v);
        }
        if self.used + bytes + 512 > self.max_bytes {
            self.summary.cap_reached = true;
            self.summary.frames_after_cap += 1;
            self.stop_saving(format!("size cap of {} MB reached after {} frames", self.max_bytes >> 20, self.summary.frames_written));
            return;
        }
        let luma = format!("frame-{seq:06}.pgm");
        let (u, v) = (format!("frame-{seq:06}.u.pgm"), format!("frame-{seq:06}.v.pgm"));
        let written = (|| -> std::io::Result<bool> {
            gaze_capture::write_pgm(self.dir.join(&luma), &f.image)?;
            if let Some(c) = &f.chroma {
                gaze_capture::write_pgm(self.dir.join(&u), &c.u)?;
                gaze_capture::write_pgm(self.dir.join(&v), &c.v)?;
                return Ok(true);
            }
            Ok(false)
        })();
        let has_chroma = match written {
            Ok(c) => c,
            Err(e) => {
                self.stop_saving(format!("cannot write frame {seq} ({e})"));
                return;
            }
        };
        let files = if has_chroma { [luma.as_str(), u.as_str(), v.as_str()] } else { [luma.as_str(), "", ""] };
        let stage = stage_at(&lock(&self.shared).timeline, f.record.t).cloned();
        let row = raw_csv_row(f, stage.as_ref(), job.writer_dropped, files);
        if let Err(e) = self.csv.write_all(row.as_bytes()) {
            self.stop_saving(format!("cannot write frames.csv ({e})"));
            return;
        }
        self.used += bytes + row.len() as u64;
        self.summary.frames_written += 1;
    }

    fn finish(&mut self) {
        if let Err(e) = self.csv.flush() {
            tracing::warn!("raw recording: cannot finish frames.csv ({e})");
        }
        let sh = lock(&self.shared);
        self.summary.frames_dropped = self.counters.dropped.load(Ordering::Acquire);
        self.summary.stop_reason.clone_from(&sh.stop_reason);
        self.summary.bytes = self.used;
        let mut text = format!("{}\n{}\n", self.header, layout_text(self.max_bytes));
        match &sh.plan {
            Some(p) => text.push_str(p),
            None => text.push_str("dots: not reported\n"),
        }
        text.push_str("timeline (shell clock s, phase, dot):\n");
        for m in &sh.timeline {
            match m.target {
                Some((i, p)) => {
                    let _ = writeln!(text, "  {:.3} {} dot {i} at {:.4}, {:.4}", m.t, m.label, p[0], p[1]);
                }
                None => {
                    let _ = writeln!(text, "  {:.3} {}", m.t, m.label);
                }
            }
        }
        let s = &self.summary;
        let _ = write!(
            text,
            "result:\n  frames saved: {}\n  frames dropped (disk queue full): {}\n  frames not saved after the size cap: {}\n  size cap reached: {}\n  bytes: {}\n  ended: {}\n",
            s.frames_written,
            s.frames_dropped,
            s.frames_after_cap,
            if s.cap_reached { "yes" } else { "no" },
            s.bytes,
            if s.stop_reason.is_empty() { "unknown" } else { &s.stop_reason }
        );
        drop(sh);
        if let Err(e) = std::fs::write(self.dir.join("metadata.txt"), text) {
            tracing::warn!("raw recording: cannot write metadata.txt ({e})");
        }
        tracing::info!(
            "raw recording finished: {} frames ({:.0} MB), {} dropped, {} after the size cap; folder {}",
            s.frames_written,
            s.bytes as f64 / 1e6,
            s.frames_dropped,
            s.frames_after_cap,
            self.dir.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaze_core::TrackingState;
    use gaze_types::FaceBox;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gaze-overlay-raw-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn frame(seq: u64, t: f64, chroma: bool) -> RawFrame {
        let image = GrayImage { width: 8, height: 6, data: (0..48).map(|i| (i * 5 + seq as usize) as u8).collect() };
        let plane = |base: u8| GrayImage { width: 4, height: 3, data: (0..12).map(|i| base + i).collect() };
        RawFrame {
            record: FrameRecord { t, sequence: seq, state: TrackingState::Tracking, ..FrameRecord::default() },
            arrival_t: t + 0.03,
            device_time_hns: Some(1_000_000 + seq as i64 * 333_333),
            camera_dropped: 0,
            face_checked: seq.is_multiple_of(5),
            image,
            chroma: chroma.then(|| ChromaPlanes { u: plane(100), v: plane(150) }),
        }
    }

    fn read_rows(dir: &Path) -> (Vec<&'static str>, Vec<Vec<String>>) {
        let csv = std::fs::read_to_string(dir.join("frames.csv")).unwrap();
        let mut lines = csv.lines();
        let header: Vec<String> = lines.next().unwrap().split(',').map(str::to_string).collect();
        let cols = raw_csv_columns();
        assert_eq!(header, cols.iter().map(|c| c.to_string()).collect::<Vec<_>>());
        let rows: Vec<Vec<String>> = lines.map(|l| l.split(',').map(str::to_string).collect()).collect();
        for r in &rows {
            assert_eq!(r.len(), cols.len(), "{r:?}");
        }
        (cols, rows)
    }

    fn col<'a>(cols: &[&str], row: &'a [String], name: &str) -> &'a str {
        &row[cols.iter().position(|c| *c == name).unwrap_or_else(|| panic!("no column {name}"))]
    }

    #[test]
    fn writes_every_frame_in_order_with_labels_and_chroma() {
        let root = temp_dir("order");
        let mut rec = RawRecorder::new(RawConfig { queue_frames: 1000, ..RawConfig::new(root.clone(), 10 << 20) });
        let dir = rec.start("camera: Synthetic Cam (8x6)").expect("started");
        assert!(rec.is_recording() && rec.wants_frames());
        rec.stage(0.0, &CalibrationStage::Intro {
            targets: vec![[0.5, 0.5], [0.1, 0.1]],
            intro_seconds: 1.0,
            travel_seconds: 0.5,
            collect_seconds: 1.0,
            reference_timeout_seconds: 10.0,
        });
        // Out of order on purpose: the timeline is kept sorted.
        rec.stage(1.5, &CalibrationStage::WaitReference { index: 0, pos: [0.5, 0.5] });
        rec.stage(1.0, &CalibrationStage::Travel { index: 0, pos: [0.5, 0.5] });
        rec.stage(1.7, &CalibrationStage::Collect { index: 0, pos: [0.5, 0.5] });
        for seq in 0..60u64 {
            assert!(rec.record(frame(seq, seq as f64 / 30.0, seq != 7)).is_none(), "queued");
        }
        let summary = rec.finish("calibration finished", Duration::from_secs(10)).pop().expect("writer done");
        assert_eq!((summary.frames_written, summary.frames_dropped, summary.frames_after_cap), (60, 0, 0));
        assert!(!summary.cap_reached && summary.stop_reason == "calibration finished");
        assert_eq!(summary.dir, dir);

        let (cols, rows) = read_rows(&dir);
        assert_eq!(rows.len(), 60);
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(col(&cols, r, "sequence"), format!("{i}.00000"), "rows in capture order");
        }
        let r = &rows[3]; // t = 0.1: intro
        assert_eq!((col(&cols, r, "phase"), col(&cols, r, "dot_index")), ("intro", ""));
        assert_eq!(col(&cols, r, "frame_file"), "frame-000003.pgm");
        assert_eq!((col(&cols, r, "u_file"), col(&cols, r, "v_file")), ("frame-000003.u.pgm", "frame-000003.v.pgm"));
        assert_eq!(col(&cols, r, "device_time_hns"), "1999999");
        assert_eq!(col(&cols, r, "arrival_t"), "0.13000");
        let r = &rows[40]; // t = 1.33: travel to dot 0
        assert_eq!((col(&cols, r, "phase"), col(&cols, r, "dot_index"), col(&cols, r, "dot_x")), ("travel", "0", "0.50000"));
        assert_eq!(col(&cols, &rows[50], "phase"), "wait_reference");
        assert_eq!(col(&cols, &rows[52], "phase"), "collect", "t = 1.733 is after the collect stage began");
        assert_eq!(col(&cols, &rows[10], "face_checked"), "1");
        assert_eq!(col(&cols, &rows[11], "face_checked"), "0");
        // Frame 7 had no chroma: no colour files, empty columns.
        assert_eq!((col(&cols, &rows[7], "u_file"), col(&cols, &rows[7], "v_file")), ("", ""));
        assert!(!dir.join("frame-000007.u.pgm").exists());

        // The images are the frames' bytes.
        let luma = std::fs::read(dir.join("frame-000003.pgm")).unwrap();
        assert_eq!(&luma[..11], b"P5\n8 6\n255\n");
        assert_eq!(&luma[11..], &frame(3, 0.0, true).image.data[..]);
        let u = std::fs::read(dir.join("frame-000003.u.pgm")).unwrap();
        assert_eq!(&u[..11], b"P5\n4 3\n255\n");
        assert_eq!(u[11], 100);
        assert_eq!(std::fs::read(dir.join("frame-000003.v.pgm")).unwrap()[11], 150);

        let meta = std::fs::read_to_string(dir.join("metadata.txt")).unwrap();
        for needle in [
            "camera: Synthetic Cam (8x6)",
            "frame-<sequence>.u.pgm",
            "dots: 2",
            "dot 1: 0.1000, 0.1000",
            "wait_reference dot 0",
            "frames saved: 60",
            "frames dropped (disk queue full): 0",
            "ended: calibration finished",
        ] {
            assert!(meta.contains(needle), "metadata lacks {needle:?}:\n{meta}");
        }
        assert!(meta.is_ascii());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_full_queue_drops_frames_without_blocking_and_counts_them() {
        let root = temp_dir("drops");
        let mut rec = RawRecorder::new(RawConfig { queue_frames: 2, ..RawConfig::new(root.clone(), 100 << 20) });
        let dir = rec.start("drops").unwrap();
        // Offer frames far faster than three files per frame can be written.
        let started = Instant::now();
        let mut returned = 0u64;
        for seq in 0..3000u64 {
            if let Some(f) = rec.record(frame(seq, seq as f64 * 1e-3, true)) {
                assert_eq!(f.record.sequence, seq, "the caller gets its own frame back");
                returned += 1;
            }
        }
        assert!(started.elapsed() < Duration::from_secs(5), "never waits for the disk");
        let s = rec.finish("done", Duration::from_secs(30)).pop().unwrap();
        assert_eq!(s.frames_dropped, returned);
        assert_eq!(s.frames_written + s.frames_dropped, 3000);
        assert!(s.frames_dropped > 0, "a 2-frame queue cannot keep up with 3000 instant frames");
        // The rows carry the drops before them; together they account for every frame.
        let (cols, rows) = read_rows(&dir);
        assert_eq!(rows.len() as u64, s.frames_written);
        let in_rows: u64 = rows.iter().map(|r| col(&cols, r, "writer_dropped").parse::<u64>().unwrap()).sum();
        let seqs: Vec<u64> = rows.iter().map(|r| col(&cols, r, "sequence").parse::<f64>().unwrap() as u64).collect();
        assert!(seqs.windows(2).all(|w| w[0] < w[1]), "still in order");
        // Drops after the last saved row are only in the total.
        let trailing = 2999 - seqs.last().unwrap();
        assert_eq!(in_rows + trailing, s.frames_dropped);
        for (w, r) in seqs.windows(2).zip(&rows[1..]) {
            assert_eq!(w[1] - w[0] - 1, col(&cols, r, "writer_dropped").parse::<u64>().unwrap());
        }
        let meta = std::fs::read_to_string(dir.join("metadata.txt")).unwrap();
        assert!(meta.contains(&format!("frames dropped (disk queue full): {}", s.frames_dropped)), "{meta}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// At 1080p a frame with chroma holds 3.1 MB: the queue is bounded by bytes too, so a slow
    /// disk costs at most `queue_bytes` of memory, and frames beyond it are dropped and
    /// counted, never waited for.
    #[test]
    fn the_queue_is_bounded_by_bytes() {
        // The defaults hold about a second of 1080p with chroma.
        let per_frame = 1920 * 1080 + 2 * 960 * 540;
        assert_eq!(per_frame, 3_110_400);
        let frames = DEFAULT_QUEUE_BYTES / per_frame;
        assert!((25..=40).contains(&frames), "{frames}");
        const _: () = assert!(DEFAULT_QUEUE_BYTES < 128 << 20);

        let root = temp_dir("bytes");
        // Each test frame holds 48 + 2 * 12 = 72 bytes: a 200-byte queue takes two, and a
        // frame larger than the whole budget is still taken into an empty queue.
        let mut rec = RawRecorder::new(RawConfig { queue_frames: 1000, queue_bytes: 200, ..RawConfig::new(root.clone(), 100 << 20) });
        assert_eq!(frame_bytes(&frame(0, 0.0, true)), 72);
        rec.start("bytes").unwrap();
        let started = Instant::now();
        let mut refused = 0u64;
        for seq in 0..3000u64 {
            if rec.record(frame(seq, seq as f64 * 1e-3, true)).is_some() {
                refused += 1;
            }
            let queued = rec.session.as_ref().unwrap().counters.queued_bytes.load(Ordering::Acquire);
            assert!(queued <= 200, "{queued} bytes queued");
        }
        assert!(started.elapsed() < Duration::from_secs(5), "never waits for the disk");
        let s = rec.finish("done", Duration::from_secs(30)).pop().unwrap();
        assert!(refused > 0 && s.frames_dropped == refused, "{s:?} {refused}");
        assert_eq!(s.frames_written + s.frames_dropped, 3000);
        let _ = std::fs::remove_dir_all(&root);

        let root = temp_dir("bytes-big");
        let mut rec = RawRecorder::new(RawConfig { queue_bytes: 10, ..RawConfig::new(root.clone(), 100 << 20) });
        rec.start("big").unwrap();
        assert!(rec.record(frame(0, 0.0, true)).is_none(), "an empty queue takes any frame");
        let s = rec.finish("done", Duration::from_secs(10)).pop().unwrap();
        assert_eq!(s.frames_written, 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_size_cap_stops_cleanly() {
        let root = temp_dir("cap");
        // Each frame is 3 PGMs of ~70 bytes plus a ~400-byte row: a 4 KB cap holds a few.
        let mut rec = RawRecorder::new(RawConfig { queue_frames: 1000, ..RawConfig::new(root.clone(), 4096) });
        let dir = rec.start("cap").unwrap();
        let mut refused = 0;
        for seq in 0..100u64 {
            if rec.record(frame(seq, seq as f64 / 30.0, true)).is_some() {
                refused += 1;
            }
            if !rec.wants_frames() {
                // The caller stops building frames once the cap is hit.
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let s = rec.finish("done", Duration::from_secs(10)).pop().unwrap();
        assert!(s.cap_reached);
        assert!(s.frames_written > 0 && s.frames_written < 20, "{s:?}");
        assert_eq!(s.frames_written + s.frames_after_cap + refused, 100, "{s:?}");
        assert!(s.bytes <= 4096, "{s:?}");
        let (_, rows) = read_rows(&dir);
        assert_eq!(rows.len() as u64, s.frames_written);
        let images = std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".pgm")).count();
        assert_eq!(images as u64, 3 * s.frames_written);
        let meta = std::fs::read_to_string(dir.join("metadata.txt")).unwrap();
        assert!(meta.contains("size cap reached: yes"), "{meta}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rows_have_the_face_box_and_tracker_columns() {
        let mut f = frame(42, 2.0, true);
        f.record.face = Some(FaceBox { x: 10.0, y: 20.0, w: 30.0, h: 40.0 });
        f.record.target = Some((3, [0.1, 0.9]));
        f.record.calibrating = true;
        f.camera_dropped = 2;
        let stage = StageMark { t: 1.5, label: "collect", target: Some((3, [0.1, 0.9])) };
        let row = raw_csv_row(&f, Some(&stage), 5, ["a.pgm", "a.u.pgm", "a.v.pgm"]);
        assert!(row.ends_with('\n') && row.is_ascii());
        let cols = raw_csv_columns();
        let r: Vec<String> = row.trim_end().split(',').map(str::to_string).collect();
        assert_eq!(r.len(), cols.len());
        for (name, want) in [
            ("phase", "collect"),
            ("dot_index", "3"),
            ("dot_y", "0.90000"),
            ("camera_dropped", "2"),
            ("writer_dropped", "5"),
            ("face_checked", "0"),
            ("face_w", "30.00000"),
            ("target_index", "3.00000"),
            ("state", "tracking"),
            ("frame_file", "a.pgm"),
            ("v_file", "a.v.pgm"),
        ] {
            assert_eq!(col(&cols, &r, name), want, "{name}");
        }
        // The head-movement step and the quick re-centre's dots: their own labels, the dot
        // (the fixation target) in the dot columns.
        for (stage, label) in [
            (CalibrationStage::Posture { index: 13, pos: [0.5, 0.5] }, "posture"),
            (CalibrationStage::TouchUp { index: 1, pos: [0.2, 0.2] }, "touchup"),
        ] {
            let mark = StageMark { t: 1.0, label: stage.label(), target: stage.target() };
            let row = raw_csv_row(&f, Some(&mark), 0, ["", "", ""]);
            let r: Vec<String> = row.trim_end().split(',').map(str::to_string).collect();
            let (index, pos) = stage.target().expect("a dot");
            assert_eq!(col(&cols, &r, "phase"), label);
            assert_eq!(col(&cols, &r, "dot_index"), index.to_string());
            assert_eq!((col(&cols, &r, "dot_x"), col(&cols, &r, "dot_y")), (format!("{:.5}", pos[0]).as_str(), format!("{:.5}", pos[1]).as_str()));
        }
        assert!(layout_text(1 << 20).contains("posture = the head-movement step") && layout_text(1 << 20).contains("touchup = a quick"));
        // No stage yet: empty phase columns, same width.
        let row = raw_csv_row(&f, None, 0, ["", "", ""]);
        assert_eq!(row.trim_end().split(',').count(), cols.len());
        // Stage lookup.
        let tl = [
            StageMark { t: 1.0, label: "intro", target: None },
            StageMark { t: 2.0, label: "travel", target: Some((0, [0.5, 0.5])) },
        ];
        assert_eq!(stage_at(&tl, 0.5).unwrap().label, "intro", "before the first stage: the first");
        assert_eq!(stage_at(&tl, 1.99).unwrap().label, "intro");
        assert_eq!(stage_at(&tl, 2.0).unwrap().label, "travel");
        assert!(stage_at(&[], 1.0).is_none());
    }

    #[test]
    fn idle_recorder_hands_frames_back() {
        let mut rec = RawRecorder::new(RawConfig { queue_frames: 4, ..RawConfig::new(temp_dir("idle"), 1 << 20) });
        assert!(!rec.wants_frames());
        assert!(rec.record(frame(1, 0.0, false)).is_some());
        rec.stage(0.0, &CalibrationStage::Computing);
        rec.stop("nothing");
        assert!(rec.finish("nothing", Duration::from_millis(10)).is_empty());
    }
}
