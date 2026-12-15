//! The camera pipeline's pure core: frames in, events out. No threads, no camera, no clock of
//! its own (every call takes the time), so the whole calibration protocol is unit-tested on
//! synthetic video (see `pipeline_tests.rs`). [`crate::camera_backend`] wraps it in a thread.
//!
//! It owns the [`GazeTracker`], the [`CalibrationBuilder`] of a running calibration and the
//! decisions about the saved calibration (which one is active, when a saved one applies, what
//! to restore after a cancelled or failed run).
//!
//! # Calibration protocol
//!
//! * `begin_calibration` starts a fresh head-reference capture. It is restarted when the first
//!   (centre) dot has settled, at `begin_target(0)`, because during the intro card the user is
//!   reading, not fixating; the reference is what every feature is measured against.
//! * Samples are collected only between `begin_target(i)` and `end_target(i)`.
//! * No head reference by `end_target(0)` → an early failure ([`messages::no_eyes`]).
//! * `finish_calibration` fits; on success the calibration is returned with the bytes to save
//!   but is *not* active yet: `commit_calibration` activates it once the shell has accepted the
//!   result, `cancel_calibration` throws it away (the shell gave up waiting, so its card said the
//!   run failed). On failure (and on cancel) the previous calibration is restored.
//! * The result card's error is the nested leave-one-target-out estimate when it is affordable
//!   ([`CalibrationBuilder::nested_loto_error`]); the fit's own held-out error is optimistic
//!   because the model was selected on it.

use std::time::Instant;

use gaze_capture::{downscale, downscale_factor};
use gaze_core::{
    Calibration, CalibrationBuilder, CalibrationConfig, FrameOutput, GazeTracker, RotRect, TemporalConfig, TrackerConfig,
    TrackingState,
};
use gaze_types::{FaceBox, GazeEstimate, GrayImage};

use crate::backend::{BackendStatus, CalibrationGrade, CalibrationSummary, MarkerColor, PreviewFrame, PreviewMarker};
use crate::config::Config;
use crate::messages;
use crate::recorder::{FeatureRow, FrameRecord};
use crate::saved::{self, CalibrationContext};
use crate::status::raw_status;

/// Pipeline settings (from `[tracking]` and friends).
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineConfig {
    /// gaze-core tracker settings.
    pub tracker: TrackerConfig,
    /// gaze-core calibration fit settings.
    pub calibration: CalibrationConfig,
    /// Estimates below this confidence are dropped.
    pub min_confidence: f32,
    /// Multiplier on every estimate's covariance.
    pub covariance_scale: f32,
    /// Seconds between face detections while tracking.
    pub face_interval: f64,
    /// Seconds between preview frames (≤ 10 Hz).
    pub preview_interval: f64,
    /// Preview image bound (it is downscaled by an integer factor to fit).
    pub preview_max: [u32; 2],
    /// Hotkey text for "shows the camera" in the no-eyes message.
    pub preview_key: String,
    /// End a run early ([`messages::no_eyes`]) when the first dot closes without a head
    /// reference. Off for raw recording, where every dot is shown regardless.
    pub abort_without_eyes: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self::from_config(&Config::default())
    }
}

impl PipelineConfig {
    /// From the loaded config.
    pub fn from_config(cfg: &Config) -> Self {
        let t = &cfg.tracking;
        let mut tracker = TrackerConfig { temporal: TemporalConfig::with_smoothing(t.smoothing), ..TrackerConfig::default() };
        tracker.lost_ncc = t.anchor_lost_ncc;
        tracker.good_ncc = t.anchor_good_ncc;
        tracker.min_eye_quality = t.min_eye_quality;
        tracker.blink_ratio = t.blink_ratio;
        tracker.reference_frames = t.reference_frames;
        tracker.max_coast_seconds = t.max_coast_seconds;
        tracker.face_box.eye_y = t.face_box_eye_y;
        tracker.face_box.eye_dx = t.face_box_eye_dx;
        // `use_parallax = false` also switches the term of an already saved calibration off.
        // Set through the config (not `set_parallax`) because the tracker is rebuilt from it
        // after every calibration run.
        tracker.parallax_gain = if t.use_parallax { t.parallax_gain } else { 0.0 };
        tracker.max_parallax_shift = t.max_parallax_shift;
        let calibration = CalibrationConfig {
            min_confidence: t.calibration_min_confidence,
            max_mean_error: t.calibration_max_error,
            // Never require more dots than are shown.
            min_targets: (t.calibration_min_points.min(cfg.calibration.points)).max(3) as usize,
            use_parallax: t.use_parallax,
            ..CalibrationConfig::default()
        };
        Self {
            tracker,
            calibration,
            min_confidence: t.min_confidence,
            covariance_scale: t.covariance_scale,
            face_interval: 1.0 / f64::from(t.face_detect_hz.max(0.1)),
            preview_interval: 0.1,
            // The panel is up to a quarter of a 4K screen tall; 640x480 keeps it sharp there
            // without shipping full frames to the UI thread.
            preview_max: [640, 480],
            preview_key: cfg.hotkeys.toggle_preview.to_string(),
            abort_without_eyes: true,
        }
    }
}

/// What one frame produced.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameEvents {
    /// Gaze for the heatmap (confidence-gated, covariance-scaled); `None` while calibrating.
    pub estimate: Option<GazeEstimate>,
    /// Raw (not yet debounced) status.
    pub status: BackendStatus,
    /// Preview frame, when enabled and due.
    pub preview: Option<PreviewFrame>,
    /// Row for the session recorder.
    pub record: FrameRecord,
}

/// A calibration with the context it is valid for.
#[derive(Debug, Clone, PartialEq)]
struct Saved {
    ctx: CalibrationContext,
    cal: Calibration,
}

#[derive(Debug)]
struct Session {
    builder: Option<CalibrationBuilder>,
    /// The reference capture for this run has been (re)started at the first dot.
    capture_started: bool,
    target: Option<(usize, [f32; 2])>,
    shown: usize,
    failure: Option<String>,
}

/// Result of a successful calibration: the summary for the user and the file to save.
#[derive(Debug, Clone, PartialEq)]
pub struct Fitted {
    /// For the result card (its error is `nested_error` when available, else `loto_error`).
    pub summary: CalibrationSummary,
    /// Complete `calibration.bin` contents (header + gaze-core blob).
    pub file: Vec<u8>,
    /// What it was fitted for.
    pub context: CalibrationContext,
    /// The fit's own held-out (LOTO) mean error; optimistic, the model was selected on it.
    pub loto_error: f32,
    /// Nested leave-one-target-out error, when it was computed (see [`NESTED_BUDGET_SECONDS`]).
    pub nested_error: Option<f32>,
}

/// Longest the nested error estimate may be expected to take on the worker thread (it is about
/// one fit per usable dot, estimated from the time the fit itself took). Beyond this it is
/// skipped and the fit's own error is shown: the shell is waiting with a timeout
/// (`[calibration] compute_timeout_seconds`, 20 s by default) and frames are not processed
/// meanwhile.
pub const NESTED_BUDGET_SECONDS: f64 = 2.0;

/// See the module docs.
pub struct Pipeline {
    cfg: PipelineConfig,
    tracker: GazeTracker,
    camera: String,
    frame_size: Option<[u32; 2]>,
    monitor_size: [u32; 2],
    /// The most recent calibration (loaded or committed) and whether it is installed.
    saved: Option<Saved>,
    active: bool,
    /// Fitted by `finish_calibration`, waiting for `commit_calibration` or `cancel_calibration`.
    unconfirmed: Option<Saved>,
    mismatch_logged: Option<CalibrationContext>,
    session: Option<Session>,
    last_face_check: Option<f64>,
    face_due: bool,
    last_state: TrackingState,
    last_face: Option<(FaceBox, f64)>,
    preview_enabled: bool,
    last_preview: Option<f64>,
    preview_note: Option<String>,
    capture_info: Option<String>,
}

impl Pipeline {
    /// New pipeline for a monitor of `monitor_size` physical pixels.
    pub fn new(cfg: PipelineConfig, monitor_size: [u32; 2]) -> Self {
        Self {
            tracker: GazeTracker::new(cfg.tracker.clone()),
            cfg,
            camera: String::new(),
            frame_size: None,
            monitor_size,
            saved: None,
            active: false,
            unconfirmed: None,
            mismatch_logged: None,
            session: None,
            last_face_check: None,
            face_due: true,
            last_state: TrackingState::NoFace,
            last_face: None,
            preview_enabled: false,
            last_preview: None,
            preview_note: None,
            capture_info: None,
        }
    }

    /// Settings in use.
    pub fn config(&self) -> &PipelineConfig {
        &self.cfg
    }

    /// The camera (re)opened: its name, and tracking restarts from the next face box.
    pub fn set_camera(&mut self, name: &str) {
        self.tracker.reset();
        self.face_due = true;
        self.last_state = TrackingState::NoFace;
        self.last_face = None;
        if self.camera != name {
            self.camera = name.to_string();
            self.frame_size = None;
            self.sync_calibration();
        }
    }

    /// The overlay monitor's size changed.
    pub fn set_monitor(&mut self, monitor_size: [u32; 2]) {
        if self.monitor_size != monitor_size {
            self.monitor_size = monitor_size;
            self.sync_calibration();
        }
    }

    /// Context a calibration fitted now would be saved with (`None` before the first frame).
    pub fn context(&self) -> Option<CalibrationContext> {
        Some(CalibrationContext { camera: self.camera.clone(), frame_size: self.frame_size?, monitor_size: self.monitor_size })
    }

    /// Loads a saved `calibration.bin`. It becomes active once (and while) the camera name,
    /// frame size and monitor size match its header.
    pub fn load_saved(&mut self, bytes: &[u8]) -> Result<CalibrationContext, String> {
        let (ctx, blob) = saved::decode(bytes).map_err(|e| e.to_string())?;
        let cal = Calibration::from_bytes(blob).map_err(|e| e.to_string())?;
        if cal.reference().frame_size != ctx.frame_size {
            return Err(format!("calibration was fitted on {:?} frames but the header says {:?}", cal.reference().frame_size, ctx.frame_size));
        }
        self.saved = Some(Saved { ctx: ctx.clone(), cal });
        self.active = false;
        self.sync_calibration();
        Ok(ctx)
    }

    /// True when a calibration is installed in the tracker.
    pub fn is_calibrated(&self) -> bool {
        self.active
    }

    /// The calibration installed in the tracker (tests).
    #[cfg(test)]
    pub(crate) fn installed_calibration(&self) -> Option<&Calibration> {
        self.tracker.calibration()
    }

    /// True while a calibration run is in progress.
    pub fn is_calibrating(&self) -> bool {
        self.session.is_some()
    }

    /// True while the tracker follows the face (so a guessed face box is not needed).
    pub fn is_tracking(&self) -> bool {
        self.last_state == TrackingState::Tracking
    }

    /// Installs or removes the saved calibration according to the current context.
    fn sync_calibration(&mut self) {
        if self.session.is_some() {
            return; // decided when the run ends
        }
        let ctx = self.context();
        let wanted = match (&self.saved, &ctx) {
            (Some(s), Some(c)) => s.ctx == *c,
            _ => false,
        };
        if wanted && !self.active {
            if let Some(s) = &self.saved {
                tracing::info!("using the saved calibration ({})", s.ctx);
                self.tracker.set_calibration(s.cal.clone());
            }
            self.active = true;
            self.mismatch_logged = None;
        } else if !wanted && self.active {
            self.tracker.clear_calibration();
            self.active = false;
        }
        if !wanted
            && let (Some(s), Some(c)) = (&self.saved, &ctx)
            && self.mismatch_logged.as_ref() != Some(c)
        {
            tracing::warn!("saved calibration is for {} but this is {}; not used - please recalibrate", s.ctx, c);
            self.mismatch_logged = Some(c.clone());
        }
    }

    /// Whether to run face detection on the frame at `t`. Due at the configured rate, and at
    /// once after tracking was lost. Returning `true` books the slot.
    pub fn needs_face(&mut self, t: f64) -> bool {
        let due = self.face_due || self.last_face_check.is_none_or(|l| t - l >= self.cfg.face_interval || t < l);
        if due {
            self.face_due = false;
            self.last_face_check = Some(t);
        }
        due
    }

    /// Preview on/off.
    pub fn set_preview_enabled(&mut self, on: bool) {
        self.preview_enabled = on;
        self.last_preview = None;
    }

    /// Extra text for the preview readout (e.g. "face detection unavailable").
    pub fn set_preview_note(&mut self, note: Option<String>) {
        self.preview_note = note;
    }

    /// Capture size and measured frame rate, first in the preview readout (e.g.
    /// "1920x1080 30 fps").
    pub fn set_capture_info(&mut self, info: Option<String>) {
        self.capture_info = info;
    }

    /// Processes one frame captured at `t` (shell clock). `face` is the OS face box if
    /// detection ran on this frame.
    pub fn process(&mut self, frame: &GrayImage, face: Option<FaceBox>, t: f64) -> FrameEvents {
        let size = [frame.width, frame.height];
        if self.frame_size != Some(size) {
            if self.frame_size.is_some() {
                tracing::info!("camera frame size changed to {}x{}", size[0], size[1]);
            }
            self.frame_size = Some(size);
            self.sync_calibration();
        }
        if let Some(b) = face {
            self.last_face = Some((b, t));
        }
        let out = self.tracker.process(frame, face, t);
        if out.state != TrackingState::Tracking && self.last_state == TrackingState::Tracking {
            self.face_due = true;
        }
        self.last_state = out.state;

        if let Some(s) = &mut self.session {
            if let Some(r) = &out.new_reference
                && s.capture_started
                && s.builder.is_none()
            {
                tracing::info!("calibration: head reference captured");
                s.builder = Some(CalibrationBuilder::new(r.clone(), self.cfg.calibration.clone()));
            }
            if let (Some((_, pos)), Some(b), Some(obs)) = (s.target, s.builder.as_mut(), out.observation.as_ref()) {
                // Frames still measured against the previous reference are skipped.
                let _ = b.add_sample(pos, obs);
            }
        }

        let estimate = if self.session.is_none() {
            out.gaze.filter(|g| g.confidence >= self.cfg.min_confidence && g.pos.iter().all(|v| v.is_finite())).map(|mut g| {
                let k = self.cfg.covariance_scale;
                g.cov = g.cov.map(|r| r.map(|v| v * k));
                g
            })
        } else {
            None
        };
        let status = raw_status(out.state, self.active || self.session.is_some());
        let preview = self.make_preview(frame, &out, t);
        let record = FrameRecord {
            t,
            sequence: 0,
            calibrating: self.session.is_some(),
            target: self.session.as_ref().and_then(|s| s.target),
            state: out.state,
            face,
            quality: out.quality,
            features: out.observation.as_ref().map(|o| FeatureRow {
                eye_offset: o.features.eye_offset,
                gaze_offset: o.features.gaze_offset,
                head_position: o.features.head_position,
                log_scale: o.features.log_scale,
                roll: o.features.roll,
                parallax: o.features.parallax,
            }),
            raw_gaze: out.debug.raw_gaze,
            estimate,
        };
        FrameEvents { estimate, status, preview, record }
    }

    fn make_preview(&mut self, frame: &GrayImage, out: &FrameOutput, t: f64) -> Option<PreviewFrame> {
        if !self.preview_enabled || frame.is_empty() {
            return None;
        }
        if self.last_preview.is_some_and(|l| t >= l && t - l < self.cfg.preview_interval) {
            return None;
        }
        self.last_preview = Some(t);
        let [mw, mh] = self.cfg.preview_max;
        let k = downscale_factor(frame.width, frame.height, mw, mh);
        let image = if k <= 1 { frame.clone() } else { downscale(frame, k).ok()? };
        let s = 1.0 / k as f32;
        let mut markers = Vec::new();
        let rect = |r: FaceBox, color| PreviewMarker::Rect { rect: FaceBox { x: r.x * s, y: r.y * s, w: r.w * s, h: r.h * s }, color };
        // The OS face box arrives only on detection frames: keep showing the last one briefly.
        if let Some((b, at)) = self.last_face
            && t - at < 0.5
        {
            markers.push(rect(b, MarkerColor::Green));
        }
        let d = &out.debug;
        for (i, roi) in d.eye_rois.iter().enumerate() {
            if let Some(r) = roi {
                let color = if out.quality.eye_valid[i] { MarkerColor::Yellow } else { MarkerColor::Red };
                markers.push(rect(rot_rect_bounds(r), color));
            }
        }
        for r in [d.anchor, d.nose_anchor].into_iter().flatten() {
            markers.push(rect(rot_rect_bounds(&r), MarkerColor::White));
        }
        for p in d.pupils.into_iter().flatten() {
            markers.push(PreviewMarker::Point { pos: [p[0] * s, p[1] * s], color: MarkerColor::Cyan });
        }
        let q = &out.quality;
        let mut info = if matches!(out.state, TrackingState::NoFace) {
            "looking for a face".to_string()
        } else {
            format!(
                "anchor {:.2} · eyes {:.2}/{:.2} · conf {:.2}{}",
                q.anchor_ncc,
                q.eye_quality[0],
                q.eye_quality[1],
                q.confidence,
                if q.blink { " · blink" } else { "" }
            )
        };
        if let Some(n) = &self.preview_note {
            info = format!("{n} · {info}");
        }
        if let Some(c) = &self.capture_info {
            info = format!("{c} · {info}");
        }
        Some(PreviewFrame { image, markers, info })
    }

    // ---- calibration -------------------------------------------------------------------

    /// Starts a calibration run (cancelling one in progress or an uncommitted fit).
    pub fn begin_calibration(&mut self) {
        if self.session.is_some() || self.unconfirmed.is_some() {
            self.cancel_calibration();
        }
        self.tracker.begin_reference_capture();
        self.active = false;
        self.session = Some(Session { builder: None, capture_started: false, target: None, shown: 0, failure: None });
    }

    /// The first dot has settled: (re)start the head-reference capture now, while the user
    /// fixates it. The shell then waits for [`Self::has_reference`] before collecting. Without
    /// this call the capture restarts at `begin_target(0)` instead.
    pub fn begin_reference(&mut self) {
        let Some(s) = &mut self.session else { return };
        self.tracker.begin_reference_capture();
        s.capture_started = true;
        s.builder = None;
        tracing::info!("calibration: capturing the head reference at the first dot");
    }

    /// True once the running calibration has its head reference (from [`Self::begin_reference`]
    /// or the first dot).
    pub fn has_reference(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.capture_started && s.builder.is_some())
    }

    /// Dot `index` at `pos` has settled: collect until `end_target`.
    pub fn begin_target(&mut self, index: usize, pos: [f32; 2]) {
        let Some(s) = &mut self.session else { return };
        if !s.capture_started {
            // Capture the reference while the user fixates the first (centre) dot.
            self.tracker.begin_reference_capture();
            s.capture_started = true;
            s.builder = None;
        }
        s.target = Some((index, pos));
        s.shown = s.shown.max(index + 1);
    }

    /// Dot `index` is done. Returns an early failure message if the run cannot succeed.
    pub fn end_target(&mut self, index: usize) -> Option<String> {
        let s = self.session.as_mut()?;
        if s.target.is_some_and(|(i, _)| i == index) {
            s.target = None;
        }
        if s.failure.is_none() && s.capture_started && s.builder.is_none() {
            tracing::warn!("calibration: no head reference by the end of dot {index}");
            if !self.cfg.abort_without_eyes {
                return None; // keep showing dots; the fit fails at the end if it never comes
            }
            let msg = messages::no_eyes(&self.cfg.preview_key);
            s.failure = Some(msg.clone());
            return Some(msg);
        }
        None
    }

    /// Fits the calibration. On success it is returned with the file to save and waits for
    /// [`Self::commit_calibration`] (or [`Self::cancel_calibration`]); meanwhile no calibration is
    /// active. On failure the previous calibration is restored and the user-facing reason
    /// returned.
    pub fn finish_calibration(&mut self) -> Result<Fitted, String> {
        let Some(s) = self.session.take() else { return Err("No calibration is running.".to_string()) };
        let shown = s.shown;
        let result = match (s.failure, s.builder) {
            (Some(f), _) => Err(f),
            (None, None) => Err(messages::no_eyes(&self.cfg.preview_key)),
            (None, Some(b)) => {
                let started = Instant::now();
                match b.fit() {
                    Ok((cal, report)) => {
                        let fit_seconds = started.elapsed().as_secs_f64();
                        let used = report.targets.iter().filter(|t| t.used).count();
                        let nested = nested_error(&b, fit_seconds, used);
                        tracing::info!(
                            "calibration fitted in {fit_seconds:.2} s: {} model, held-out (LOTO) mean error {:.4} (optimistic), median {:.4}, max {:.4}, nested held-out error {}, {used}/{shown} dots",
                            report.feature_set.name(),
                            report.mean_error,
                            report.median_error,
                            report.max_error,
                            nested.map_or_else(|| "not computed".to_string(), |e| format!("{e:.4}"))
                        );
                        let error = nested.unwrap_or(report.mean_error);
                        let ctx = CalibrationContext {
                            camera: self.camera.clone(),
                            frame_size: cal.reference().frame_size,
                            monitor_size: self.monitor_size,
                        };
                        let file = saved::encode(&ctx, &cal.to_bytes());
                        // Not installed yet: the tracker keeps following the face on the new
                        // reference (the session left no calibration installed), so committing
                        // needs no re-acquisition.
                        self.unconfirmed = Some(Saved { ctx: ctx.clone(), cal });
                        let summary = CalibrationSummary {
                            mean_error: error,
                            grade: CalibrationGrade::from_mean_error(error),
                            points_used: used,
                            points_total: shown.max(used),
                        };
                        return Ok(Fitted { summary, file, context: ctx, loto_error: report.mean_error, nested_error: nested });
                    }
                    Err(e) => {
                        tracing::warn!("calibration fit failed: {e}");
                        Err(messages::calibration_error_text(&e, shown))
                    }
                }
            }
        };
        self.restore_previous();
        result
    }

    /// Activates the calibration of the last successful [`Self::finish_calibration`]. Returns
    /// false (and changes nothing) when there is none.
    pub fn commit_calibration(&mut self) -> bool {
        let Some(s) = self.unconfirmed.take() else { return false };
        if self.active {
            // The old one was re-installed meanwhile (e.g. a context change).
            self.tracker.clear_calibration();
            self.active = false;
        }
        self.saved = Some(s);
        self.mismatch_logged = None;
        self.sync_calibration();
        true
    }

    /// Abandons a run, or a fitted calibration that was not committed, and restores the
    /// previous calibration. No-op when there is neither.
    pub fn cancel_calibration(&mut self) {
        let fitted = self.unconfirmed.take().is_some();
        if self.session.take().is_some() || fitted {
            self.restore_previous();
        }
    }

    /// True while a fitted calibration waits for [`Self::commit_calibration`].
    pub fn has_uncommitted_calibration(&self) -> bool {
        self.unconfirmed.is_some()
    }

    /// gaze-core cannot abort a reference capture in progress (it would complete later and
    /// replace the reference under the restored calibration), so the tracker is rebuilt.
    fn restore_previous(&mut self) {
        self.tracker = GazeTracker::new(self.cfg.tracker.clone());
        self.active = false;
        self.face_due = true;
        self.last_state = TrackingState::NoFace;
        self.sync_calibration();
    }
}

/// [`CalibrationBuilder::nested_loto_error`] when its expected cost (about one fit per usable
/// dot, from the time the fit took) is within [`NESTED_BUDGET_SECONDS`]; `None` otherwise.
fn nested_error(b: &CalibrationBuilder, fit_seconds: f64, used: usize) -> Option<f32> {
    let expected = fit_seconds * used as f64;
    if expected > NESTED_BUDGET_SECONDS {
        tracing::info!("nested calibration error skipped: would take about {expected:.1} s ({fit_seconds:.2} s per fit x {used} dots)");
        return None;
    }
    let started = Instant::now();
    let e = b.nested_loto_error().filter(|e| e.is_finite());
    tracing::info!("nested calibration error computed in {:.2} s", started.elapsed().as_secs_f64());
    e
}

/// Axis-aligned bounds of a rotated rectangle.
pub fn rot_rect_bounds(r: &RotRect) -> FaceBox {
    let (sin, cos) = r.angle.sin_cos();
    let hx = cos.abs() * r.half_size[0] + sin.abs() * r.half_size[1];
    let hy = sin.abs() * r.half_size[0] + cos.abs() * r.half_size[1];
    FaceBox { x: r.center[0] - hx, y: r.center[1] - hy, w: 2.0 * hx, h: 2.0 * hy }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_maps_onto_gaze_core() {
        let mut cfg = Config::default();
        cfg.tracking.smoothing = 0.8;
        cfg.tracking.anchor_lost_ncc = 0.5;
        cfg.tracking.face_box_eye_y = 0.4;
        cfg.tracking.face_detect_hz = 4.0;
        cfg.tracking.calibration_min_points = 9;
        cfg.calibration.points = 5;
        let p = PipelineConfig::from_config(&cfg);
        assert_eq!(p.tracker.lost_ncc, 0.5);
        assert_eq!(p.tracker.face_box.eye_y, 0.4);
        assert_eq!(p.tracker.temporal, TemporalConfig::with_smoothing(0.8));
        assert_eq!(p.face_interval, 0.25);
        assert_eq!(p.calibration.min_targets, 5, "never more than the dots shown");
        assert_eq!(p.preview_key, cfg.hotkeys.toggle_preview.to_string());

        // Head-rotation (parallax) knobs.
        let d = PipelineConfig::from_config(&Config::default());
        assert_eq!((d.tracker.parallax_gain, d.tracker.max_parallax_shift), (1.0, 1.0));
        assert!(d.calibration.use_parallax);
        cfg.tracking.parallax_gain = 0.3;
        cfg.tracking.max_parallax_shift = 0.4;
        let p = PipelineConfig::from_config(&cfg);
        assert_eq!((p.tracker.parallax_gain, p.tracker.max_parallax_shift), (0.3, 0.4));
        assert!(p.calibration.use_parallax);
        cfg.tracking.use_parallax = false;
        let p = PipelineConfig::from_config(&cfg);
        assert!(!p.calibration.use_parallax, "new fits leave head rotation out");
        assert_eq!(p.tracker.parallax_gain, 0.0, "and a saved calibration's term is off");
    }

    #[test]
    fn rotated_rect_bounds() {
        let b = rot_rect_bounds(&RotRect { center: [10.0, 20.0], half_size: [4.0, 2.0], angle: 0.0 });
        assert_eq!((b.x, b.y, b.w, b.h), (6.0, 18.0, 8.0, 4.0));
        let b = rot_rect_bounds(&RotRect { center: [0.0, 0.0], half_size: [4.0, 2.0], angle: std::f32::consts::FRAC_PI_2 });
        assert!((b.w - 4.0).abs() < 1e-4 && (b.h - 8.0).abs() < 1e-4);
    }

    #[test]
    fn face_detection_schedule() {
        let mut p = Pipeline::new(PipelineConfig { face_interval: 0.2, ..PipelineConfig::default() }, [1920, 1080]);
        assert!(p.needs_face(0.0), "first frame");
        assert!(!p.needs_face(0.1));
        assert!(p.needs_face(0.2));
        assert!(!p.needs_face(0.3));
        // Lost tracking makes the next frame due immediately.
        p.last_state = TrackingState::Tracking;
        p.face_due = false;
        let blank = GrayImage::new(64, 48);
        p.process(&blank, None, 0.31);
        assert!(p.needs_face(0.32));
        assert!(!p.needs_face(0.33));
        // A clock step backwards never stalls detection.
        assert!(p.needs_face(0.01));
    }

    #[test]
    fn no_calibration_without_a_run() {
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        assert!(p.finish_calibration().is_err());
        assert!(!p.commit_calibration() && !p.has_uncommitted_calibration());
        assert_eq!(p.end_target(0), None);
        p.cancel_calibration();
        assert!(!p.is_calibrated());
        let ev = p.process(&GrayImage::new(64, 48), None, 0.0);
        assert_eq!(ev.status, BackendStatus::NoFace);
        assert!(ev.estimate.is_none() && ev.preview.is_none());
        assert_eq!(p.context().unwrap().frame_size, [64, 48]);
    }

    #[test]
    fn corrupt_saved_files_are_refused() {
        let mut p = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
        assert!(p.load_saved(b"garbage").is_err());
        let ctx = CalibrationContext { camera: "Cam".into(), frame_size: [640, 480], monitor_size: [1920, 1080] };
        let err = p.load_saved(&saved::encode(&ctx, b"not a gaze-core blob")).unwrap_err();
        assert!(!err.is_empty());
        assert!(!p.is_calibrated());
    }
}
