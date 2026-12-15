//! [`LandmarkGazeTracker`]: landmarks → features, blink detection, calibrated and filtered
//! gaze. The counterpart of gaze-core's `GazeTracker`, with the same lifecycle:
//!
//! * `begin_reference_capture` (at the first calibration dot) → a later frame's output carries
//!   `new_reference`; create a [`LandmarkCalibrationBuilder`] with it;
//! * feed collect-phase `observation`s to the builder, `fit`, `set_calibration`;
//! * afterwards every frame's output carries a filtered [`GazeEstimate`];
//! * `cancel_reference_capture` abandons a calibration session and restores the previous
//!   calibration;
//! * to add a run to earlier ones: keep the builder (or restore it with
//!   `LandmarkCalibrationBuilder::from_bytes`), `begin_reference_capture`, and on
//!   `new_reference` call `builder.begin_run(reference)` instead of creating a new builder.
//!
//! [`LandmarkGazeTracker::process`] attaches the frame's eye patch ([`EyePatch`]) to each
//! observation; with [`GazeEstimator`] alone pass it through [`GazeEstimator::step_with_patch`].
//!
//! All the logic after the model runs lives in [`GazeEstimator`], which works on
//! [`FaceLandmarks`] and needs no model file (tests, offline replays).

use std::path::Path;

use gaze_core::{GazeFilter, TemporalConfig, TrackingState};
use gaze_types::{FaceBox, GazeEstimate};

use crate::appearance::EyePatch;
use crate::calibration::LandmarkCalibration;
use crate::correction::TouchUpBuilder;
use crate::detector::{DetectorOptions, EyeLandmarks, FaceLandmarks, LandmarkDetector};
use crate::error::LandmarkError;
use crate::features::LandmarkFeatures;
use crate::frame::Frame;
use crate::setup::{SetupMatch, SetupMonitor, SetupSignature};

/// Tracker settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandmarkTrackerConfig {
    /// Landmark detector options.
    pub detector: DetectorOptions,
    /// Temporal smoothing (gaze-core's Kalman filter with saccade gate).
    pub temporal: TemporalConfig,
    /// Frames with both eyes valid averaged into a reference (≈0.2 s at 30 fps).
    pub reference_frames: u32,
    /// An eye's iris confidence below this drops the eye (it is imputed from the other).
    pub min_eye_confidence: f32,
    /// Openness below this fraction of the open-eye baseline = eye closed or closing: the eye is
    /// dropped, and both eyes dropped this way is a blink (confidence 0). Deliberately high: a
    /// lowering lid covers the top of the iris and pushes the fitted centre down, and the frames
    /// just before and after a blink are consistent enough with each other for the Kalman
    /// saccade gate to accept them as a real downward saccade.
    pub blink_ratio: f32,
    /// Openness from which the eye counts as fully open (its confidence ramps up from
    /// `blink_ratio` to here).
    pub open_ratio: f32,
    /// Keep predicting (decaying confidence) this long after the last measurement.
    pub max_coast_seconds: f32,
    /// Use the calibration's head-pose terms (false: held at their calibration mean).
    pub head_terms: bool,
    /// Camera set-up signature ([`SetupSignature`]): seconds between the frames sampled into
    /// the live signature and, after the reference capture, into the calibration run's
    /// signature (every reference-capture frame is used). About 0.3 ms per sampled frame plus
    /// one comparison (about 1 ms) per sample while a calibration with a signature is loaded.
    /// 0 or negative: off.
    pub setup_interval_seconds: f32,
}

impl Default for LandmarkTrackerConfig {
    fn default() -> Self {
        Self {
            detector: DetectorOptions::default(),
            temporal: TemporalConfig::default(),
            reference_frames: 6,
            min_eye_confidence: 0.3,
            blink_ratio: 0.75,
            open_ratio: 0.9,
            max_coast_seconds: 0.5,
            head_terms: true,
            setup_interval_seconds: 1.0,
        }
    }
}

/// What a calibration is relative to: frame size and the user's open-eye baseline, captured at
/// the first calibration dot. Features themselves are absolute, so the reference is mostly
/// bookkeeping (and the blink baseline).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandmarkReference {
    /// Content hash (never 0 once computed).
    pub id: u64,
    /// Camera frame size it was captured on.
    pub frame_size: [u32; 2],
    /// Open-eye openness per eye.
    pub openness: [f32; 2],
    /// Outer-corner distance, pixels.
    pub eye_span: f32,
    /// Yaw, pitch, roll, radians.
    pub pose: [f32; 3],
    /// Eye-corner centroid, frame units.
    pub head_position: [f32; 2],
}

impl Default for LandmarkReference {
    /// A plausible reference for tests and placeholders: 1280 x 720, openness 0.28 per eye,
    /// eye span 90 px, head straight at (0.5, 0.45); `id` computed.
    fn default() -> Self {
        let mut r = Self { id: 0, frame_size: [1280, 720], openness: [0.28; 2], eye_span: 90.0, pose: [0.0; 3], head_position: [0.5, 0.45] };
        r.id = r.compute_id();
        r
    }
}

impl LandmarkReference {
    /// FNV-1a of the contents (with `id` excluded), forced non-zero.
    pub fn compute_id(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: &[u8]| {
            for &x in b {
                h = (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(&self.frame_size[0].to_le_bytes());
        eat(&self.frame_size[1].to_le_bytes());
        for v in [self.openness[0], self.openness[1], self.eye_span, self.pose[0], self.pose[1], self.pose[2], self.head_position[0], self.head_position[1]] {
            eat(&v.to_le_bytes());
        }
        h | 1
    }
}

/// Per-frame quality numbers (index 0 = subject's right = image-left eye).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LandmarkQuality {
    /// Model face-presence score.
    pub presence: f32,
    /// Per-eye confidence (iris fit × openness ramp; 0 when the eye is dropped).
    pub eye_confidence: [f32; 2],
    /// Openness relative to the open-eye baseline (≈1 open, → 0 closed).
    pub eye_openness: [f32; 2],
    /// Whether each eye contributed.
    pub eye_valid: [bool; 2],
    /// Disagreement of the two eyes' iris offsets beyond their calibrated difference, eye widths
    /// (0 without a calibration or with one eye).
    pub eye_disagreement: f32,
    /// Both eyes closed.
    pub blink: bool,
    /// Overall 0..=1 confidence (0 on blinks and without a valid eye).
    pub confidence: f32,
}

/// One frame's measurement, for the calibration builder or prediction. `Default` (all zero, no
/// reference, no patch) is for tests: `LandmarkObservation { features, ..Default::default() }`
/// keeps compiling when fields are added.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LandmarkObservation {
    /// Frame timestamp, seconds.
    pub timestamp: f64,
    /// [`LandmarkReference::id`] current when it was taken (0 = none yet).
    pub reference_id: u64,
    /// Features.
    pub features: LandmarkFeatures,
    /// Quality (blink frames are reported with `blink` set and confidence 0).
    pub quality: LandmarkQuality,
    /// Both eyes' appearance patches (see [`EyePatch`]); set by
    /// [`LandmarkGazeTracker::process`], `None` from [`GazeEstimator::step`] or when an eye's
    /// corners are degenerate.
    pub patch: Option<EyePatch>,
}

/// One eye for the camera-preview overlay (frame pixels).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EyeDebug {
    /// Outer corner.
    pub outer: [f32; 2],
    /// Inner corner.
    pub inner: [f32; 2],
    /// Closed lid contour: outer corner, upper lid (7), inner corner, lower lid reversed (7).
    pub contour: [[f32; 2]; 16],
    /// Iris centre.
    pub iris_center: [f32; 2],
    /// Iris radius, pixels.
    pub iris_radius: f32,
    /// Whether the eye was used.
    pub valid: bool,
}

impl EyeDebug {
    fn from_eye(e: &EyeLandmarks, valid: bool) -> Self {
        let mut contour = [[0.0; 2]; 16];
        contour[0] = e.outer_corner;
        contour[1..8].copy_from_slice(&e.upper_lid);
        contour[8] = e.inner_corner;
        for k in 0..7 {
            contour[9 + k] = e.lower_lid[6 - k];
        }
        Self { outer: e.outer_corner, inner: e.inner_corner, contour, iris_center: e.iris_center, iris_radius: e.iris_radius, valid }
    }
}

/// Geometry for the camera-preview overlay, full-frame pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LandmarkDebug {
    /// Face box passed in this frame.
    pub face_box: Option<FaceBox>,
    /// Corners of the model's (rotated) face crop.
    pub roi: Option<[[f32; 2]; 4]>,
    /// Both eyes.
    pub eyes: [EyeDebug; 2],
    /// Nose tip, nose bridge, forehead, chin, right cheek, left cheek.
    pub rigid: [[f32; 2]; 6],
    /// Unfiltered calibrated gaze.
    pub raw_gaze: Option<[f32; 2]>,
}

/// Everything one frame produced.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LandmarkFrameOutput {
    /// Frame timestamp.
    pub timestamp: f64,
    /// `Tracking` with landmarks this frame, `Coasting` shortly after losing them, `NoFace`.
    pub state: TrackingState,
    /// Measurement (also on blinks, flagged); `None` without landmarks or with non-finite
    /// numbers.
    pub observation: Option<LandmarkObservation>,
    /// Calibrated, filtered gaze. On a blink: the held position with confidence 0. `None`
    /// without calibration or after `max_coast_seconds` without measurements.
    pub gaze: Option<GazeEstimate>,
    /// Quality numbers.
    pub quality: LandmarkQuality,
    /// Overlay geometry.
    pub debug: LandmarkDebug,
    /// Set on the frame a requested reference capture completes.
    pub new_reference: Option<LandmarkReference>,
    /// The landmark model failed on this frame (message); treated as no face.
    pub fault: Option<String>,
}

/// Reference-capture frames: openness R, L, eye span, yaw, pitch, roll, head x, head y.
#[derive(Debug, Clone, Default)]
struct Capture {
    frames: Vec<[f32; 8]>,
}

impl Capture {
    /// Per-field median, openness at the upper quartile (a blink during the capture lowers some
    /// frames, never raises them).
    fn summary(&self) -> [f32; 8] {
        std::array::from_fn(|k| {
            let mut v: Vec<f32> = self.frames.iter().map(|f| f[k]).collect();
            v.sort_by(f32::total_cmp);
            let q = if k < 2 { 0.75 } else { 0.5 };
            v.get(((v.len().max(1) - 1) as f32 * q).round() as usize).copied().unwrap_or(f32::NAN)
        })
    }
}

/// Quantile of the openness distribution the open-eye baseline tracks.
const BASELINE_QUANTILE: f32 = 0.6;
/// Baseline step per frame, relative to the baseline.
const BASELINE_RATE: f32 = 0.02;

/// The tracker's logic after the model: features, blink, reference, calibration, filter.
#[derive(Debug, Clone)]
pub struct GazeEstimator {
    config: LandmarkTrackerConfig,
    reference: Option<LandmarkReference>,
    calibration: Option<LandmarkCalibration>,
    filter: GazeFilter,
    capture: Option<Capture>,
    baseline: [Option<f32>; 2],
    last_t: Option<f64>,
    /// (time, confidence, bias covariance) of the last measurement that updated the filter.
    last_meas: Option<(f64, f32, [[f64; 2]; 2])>,
    last_face_t: Option<f64>,
    /// What `begin_reference_capture` replaced (calibration, reference, blink baseline), for
    /// `cancel_reference_capture`; dropped when a calibration is installed or cleared.
    stashed: Option<Stash>,
}

#[derive(Debug, Clone)]
struct Stash {
    calibration: Option<LandmarkCalibration>,
    reference: Option<LandmarkReference>,
    baseline: [Option<f32>; 2],
}

fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Final estimate; `None` unless everything is finite and the covariance positive definite.
fn estimate(x: [f64; 2], p: [[f64; 2]; 2], bias: [[f64; 2]; 2], confidence: f32, t: f64) -> Option<GazeEstimate> {
    let c = |i: usize, j: usize| (p[i][j] + bias[i][j]) as f32;
    let off = 0.5 * (c(0, 1) + c(1, 0));
    let cov = [[c(0, 0), off], [off, c(1, 1)]];
    let ok = x.iter().all(|v| v.is_finite())
        && cov.iter().flatten().all(|v| v.is_finite())
        && cov[0][0] > 0.0
        && cov[1][1] > 0.0
        && cov[0][0] * cov[1][1] - off * off > 0.0
        && confidence.is_finite()
        && t.is_finite();
    ok.then(|| GazeEstimate { pos: [x[0].clamp(-0.5, 1.5) as f32, x[1].clamp(-0.5, 1.5) as f32], cov, confidence: confidence.clamp(0.0, 1.0), timestamp: t })
}

impl GazeEstimator {
    /// New estimator with nothing loaded.
    pub fn new(config: LandmarkTrackerConfig) -> Self {
        Self {
            filter: GazeFilter::new(config.temporal),
            config,
            reference: None,
            calibration: None,
            capture: None,
            baseline: [None; 2],
            last_t: None,
            last_meas: None,
            last_face_t: None,
            stashed: None,
        }
    }

    /// Settings.
    pub fn config(&self) -> &LandmarkTrackerConfig {
        &self.config
    }

    /// Changes the temporal smoothing.
    pub fn set_temporal(&mut self, temporal: TemporalConfig) {
        self.config.temporal = temporal;
        self.filter.set_config(temporal);
    }

    /// Switches the calibration's head-pose terms on or off at run time.
    pub fn set_head_terms(&mut self, on: bool) {
        self.config.head_terms = on;
    }

    /// Current reference.
    pub fn reference(&self) -> Option<&LandmarkReference> {
        self.reference.as_ref()
    }

    /// Loaded calibration.
    pub fn calibration(&self) -> Option<&LandmarkCalibration> {
        self.calibration.as_ref()
    }

    /// A touch-up builder for the loaded calibration that predicts exactly as this estimator
    /// does (same head-terms setting); `None` without a calibration.
    pub fn touch_up_builder(&self) -> Option<TouchUpBuilder> {
        self.calibration.as_ref().map(|c| TouchUpBuilder::new(c).with_head_terms(self.config.head_terms))
    }

    /// Installs a calibration (its reference becomes the current one). During a reference
    /// capture the capture keeps running: when it completes it replaces the reference and the
    /// open-eye baseline under the installed calibration (cancel or complete a capture before
    /// installing).
    pub fn set_calibration(&mut self, calibration: LandmarkCalibration) {
        if self.reference.is_none_or(|r| r.id != calibration.reference.id) {
            self.reference = Some(calibration.reference);
            self.filter.reset();
            self.last_meas = None;
        }
        self.calibration = Some(calibration);
        self.stashed = None;
    }

    /// Removes the calibration (the reference stays).
    pub fn clear_calibration(&mut self) {
        self.calibration = None;
        self.stashed = None;
        self.filter.reset();
        self.last_meas = None;
    }

    /// Starts a reference capture over the next `reference_frames` frames with both eyes valid;
    /// sets the loaded calibration aside (it belongs to the old reference) until a new one is
    /// installed, or [`Self::cancel_reference_capture`] restores it.
    pub fn begin_reference_capture(&mut self) {
        let stash = self.stashed.take().unwrap_or(Stash { calibration: self.calibration.clone(), reference: self.reference, baseline: self.baseline });
        self.clear_calibration();
        self.stashed = Some(stash);
        self.capture = Some(Capture::default());
    }

    /// Abandons a calibration session started with [`Self::begin_reference_capture`]: stops a
    /// capture still in progress and restores the calibration, reference and open-eye baseline
    /// that were active before it (also after the capture completed, as long as no calibration
    /// was installed or cleared since). Returns whether anything was restored or stopped. The
    /// model stays loaded; the temporal filter restarts.
    pub fn cancel_reference_capture(&mut self) -> bool {
        let was_capturing = self.capture.take().is_some();
        let Some(s) = self.stashed.take() else { return was_capturing };
        self.reference = s.reference;
        self.baseline = s.baseline;
        self.filter.reset();
        self.last_meas = None;
        self.calibration = s.calibration;
        true
    }

    /// True while a reference capture is in progress.
    pub fn is_capturing_reference(&self) -> bool {
        self.capture.is_some()
    }

    /// Forgets the temporal state (keeps reference, calibration and the blink baseline).
    pub fn reset(&mut self) {
        self.filter.reset();
        self.last_meas = None;
        self.last_t = None;
        self.last_face_t = None;
    }

    /// Processes one frame's landmarks (`None` = no face found). `frame_size` is the camera
    /// frame's size in pixels, `face` the OS box passed with this frame (debug only), `t`
    /// monotonic seconds.
    pub fn step(&mut self, landmarks: Option<&FaceLandmarks>, frame_size: [u32; 2], face: Option<FaceBox>, t: f64) -> LandmarkFrameOutput {
        self.step_with_patch(landmarks, None, frame_size, face, t)
    }

    /// [`Self::step`] with the frame's eye patch (needed by calibrations with appearance inputs;
    /// [`EyePatch::extract`] computes it from the frame and the landmarks).
    pub fn step_with_patch(&mut self, landmarks: Option<&FaceLandmarks>, patch: Option<EyePatch>, frame_size: [u32; 2], face: Option<FaceBox>, t: f64) -> LandmarkFrameOutput {
        let mut out = LandmarkFrameOutput { timestamp: t, ..LandmarkFrameOutput::default() };
        out.debug.face_box = face.filter(|b| [b.x, b.y, b.w, b.h].iter().all(|v| v.is_finite()));
        let t_ok = t.is_finite();
        if !t_ok || self.last_t.is_some_and(|t0| t < t0) {
            self.filter.reset();
            self.last_meas = None;
            self.last_face_t = None;
        }
        if t_ok {
            self.last_t = Some(t);
        }
        let landmarks = landmarks.filter(|l| l.presence.is_finite());
        let Some(l) = landmarks else {
            out.state = if self.last_face_t.is_some_and(|t0| t_ok && t - t0 <= f64::from(self.config.max_coast_seconds)) {
                TrackingState::Coasting
            } else {
                TrackingState::NoFace
            };
            self.coast(t, &mut out, None);
            return out;
        };
        out.state = TrackingState::Tracking;
        if t_ok {
            self.last_face_t = Some(t);
        }
        let mut f = LandmarkFeatures::from_landmarks(l, frame_size);
        let q = self.assess(&mut f, l.presence);
        out.quality = q;
        out.debug.roi = l.roi.is_valid().then(|| [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(u, v)| l.roi.crop_to_image(u, v)));
        out.debug.eyes = [EyeDebug::from_eye(&l.right_eye, q.eye_valid[0]), EyeDebug::from_eye(&l.left_eye, q.eye_valid[1])];
        let r = &l.rigid;
        out.debug.rigid = [r.nose_tip, r.nose_bridge, r.forehead, r.chin, r.right_cheek, r.left_cheek].map(|p| [p[0], p[1]]);

        let head_ok = [f.yaw, f.pitch, f.roll, f.head_position[0], f.head_position[1], f.log_scale].iter().all(|v| v.is_finite());
        if !head_ok {
            out.quality.confidence = 0.0;
            self.coast(t, &mut out, None);
            return out;
        }
        // Reference capture: frames with both irises found (not eye_valid, which depends on
        // the openness baseline this capture establishes).
        let min_c = self.config.min_eye_confidence;
        if let Some(c) = self.capture.as_mut()
            && l.right_eye.iris_confidence >= min_c
            && l.left_eye.iris_confidence >= min_c
        {
            let v = [f.eyes[0].openness, f.eyes[1].openness, l.pose.eye_span, f.yaw, f.pitch, f.roll, f.head_position[0], f.head_position[1]];
            if v.iter().all(|x| x.is_finite()) && v[0] > 0.0 && v[1] > 0.0 {
                c.frames.push(v);
            }
            if c.frames.len() >= self.config.reference_frames.max(1) as usize {
                let m = c.summary();
                let mut r = LandmarkReference { id: 0, frame_size, openness: [m[0], m[1]], eye_span: m[2], pose: [m[3], m[4], m[5]], head_position: [m[6], m[7]] };
                r.id = r.compute_id();
                self.reference = Some(r);
                self.baseline = [Some(m[0]), Some(m[1])];
                self.capture = None;
                out.new_reference = Some(r);
            }
        }
        let obs = LandmarkObservation { timestamp: t, reference_id: self.reference.map_or(0, |r| r.id), features: f, quality: out.quality, patch };
        out.observation = Some(obs);
        if q.blink {
            self.coast(t, &mut out, Some(0.0));
            return out;
        }
        self.update_gaze(t, &obs, &mut out);
        out
    }

    /// Eye validity, openness, blink and confidence; marks `f.eyes[*].valid` / `confidence`.
    fn assess(&mut self, f: &mut LandmarkFeatures, presence: f32) -> LandmarkQuality {
        let cfg = self.config;
        let mut q = LandmarkQuality { presence, ..LandmarkQuality::default() };
        let mut closed = [false; 2];
        for k in 0..2 {
            let e = &mut f.eyes[k];
            let finite = e.is_finite() && e.width > 2.0;
            let open = if finite { e.openness } else { 0.0 };
            // Open-eye baseline: set by the reference capture (or, for a calibration installed
            // without one, from its reference; else the first frame), then tracking a quantile
            // of the openness (stochastic quantile estimate): it follows slow changes in either
            // direction, while a blink's few frames move it by about 1 %.
            let seed = self.reference.map(|r| r.openness[k]).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(open.max(0.05));
            let base = *self.baseline[k].get_or_insert(seed);
            if finite && open > 0.0 {
                let up = if open >= base { BASELINE_QUANTILE } else { BASELINE_QUANTILE - 1.0 };
                self.baseline[k] = Some((base * (1.0 + BASELINE_RATE * up)).max(0.01));
            }
            let rel = if base > 0.0 { open / base } else { 0.0 };
            q.eye_openness[k] = rel;
            closed[k] = !finite || rel < cfg.blink_ratio || (rel < cfg.open_ratio && e.confidence < 0.15);
            let ramp = smoothstep((rel - cfg.blink_ratio) / (cfg.open_ratio - cfg.blink_ratio).max(1e-3));
            let c = if finite { e.confidence.clamp(0.0, 1.0) * ramp } else { 0.0 };
            e.valid = !closed[k] && finite && e.confidence >= cfg.min_eye_confidence;
            e.confidence = if e.valid { c } else { 0.0 };
            q.eye_valid[k] = e.valid;
            q.eye_confidence[k] = e.confidence;
        }
        q.blink = (closed[0] && closed[1]) || (closed[0] && !q.eye_valid[1]) || (closed[1] && !q.eye_valid[0]);
        if q.blink || !(q.eye_valid[0] || q.eye_valid[1]) {
            f.eyes.iter_mut().for_each(|e| e.valid = false);
            q.eye_valid = [false; 2];
            q.confidence = 0.0;
            return q;
        }
        let both = q.eye_valid[0] && q.eye_valid[1];
        let mut agree = 1.0;
        if both && let Some(cal) = &self.calibration {
            let d = cal.eye_difference();
            let dh = f64::from(f.eyes[1].iris[0] - f.eyes[0].iris[0]) - d[0];
            let dv = f64::from(f.eyes[1].iris[1] - f.eyes[0].iris[1]) - d[1];
            q.eye_disagreement = dh.hypot(dv) as f32;
            agree = (-0.5 * (q.eye_disagreement / 0.05).powi(2)).exp().max(0.3);
        }
        let n = if both { 2.0 } else { 1.0 };
        let mean_c = (q.eye_confidence[0] + q.eye_confidence[1]) / n;
        let presence_f = smoothstep((presence - 0.5) / 0.4);
        q.confidence = (mean_c * agree * presence_f * if both { 1.0 } else { 0.7 }).clamp(0.0, 1.0);
        q
    }

    fn update_gaze(&mut self, t: f64, obs: &LandmarkObservation, out: &mut LandmarkFrameOutput) {
        let Some(cal) = self.calibration.as_ref() else { return };
        let q = &obs.quality;
        if q.confidence > 0.05
            && t.is_finite()
            && let Some(pred) = cal.predict_with_patch(&obs.features, obs.patch.as_ref(), self.config.head_terms)
        {
            let single = !(q.eye_valid[0] && q.eye_valid[1]);
            let k = 1.0 / f64::from(q.confidence.max(0.05)) * if single { 2.0 } else { 1.0 };
            let r = pred.cov_noise.map(|row| row.map(|v| v * k));
            self.filter.update(t, pred.pos, r);
            out.debug.raw_gaze = Some([pred.pos[0] as f32, pred.pos[1] as f32]);
            let conf = (q.confidence / (1.0 + 0.5 * (pred.extrapolation as f32 - 1.0))).clamp(0.0, 1.0);
            self.last_meas = Some((t, conf, pred.cov_bias));
            if let Some((x, p)) = self.filter.estimate() {
                out.gaze = estimate(x, p, pred.cov_bias, conf, t);
            }
            return;
        }
        self.coast(t, out, None);
    }

    /// No usable measurement: predict from the filter for up to `max_coast_seconds`, with a
    /// decaying confidence (or `force` it, e.g. 0 on blinks).
    fn coast(&mut self, t: f64, out: &mut LandmarkFrameOutput, force: Option<f32>) {
        if self.calibration.is_none() || !t.is_finite() {
            return;
        }
        if let Some((t0, c0, bias)) = self.last_meas
            && t - t0 <= f64::from(self.config.max_coast_seconds)
            && let Some((x, p)) = self.filter.predict(t)
        {
            let age = (t - t0).max(0.0) as f32;
            let conf = force.unwrap_or_else(|| (c0 * (-age / 0.2).exp()).clamp(0.0, 1.0));
            out.gaze = estimate(x, p, bias, conf, t);
        }
    }
}

/// Landmark-based gaze tracker: owns the [`LandmarkDetector`] and a [`GazeEstimator`].
///
/// `Send` (move it to the camera worker thread); use from one thread at a time.
#[derive(Debug)]
pub struct LandmarkGazeTracker {
    detector: LandmarkDetector,
    estimator: GazeEstimator,
    faults: u32,
    setup: SetupMonitor,
}

impl LandmarkGazeTracker {
    /// Loads the model (see [`LandmarkDetector::with_options`]) and creates the tracker.
    pub fn new(model_path: &Path, config: LandmarkTrackerConfig) -> Result<Self, LandmarkError> {
        Ok(Self::from_detector(LandmarkDetector::with_options(model_path, config.detector)?, config))
    }

    /// Wraps an existing detector.
    pub fn from_detector(detector: LandmarkDetector, config: LandmarkTrackerConfig) -> Self {
        Self { detector, estimator: GazeEstimator::new(config), faults: 0, setup: SetupMonitor::default() }
    }

    /// Camera set-up signature of the current (or last) calibration run: every reference-capture
    /// frame, then one frame per [`LandmarkTrackerConfig::setup_interval_seconds`] until the
    /// session ends ([`Self::set_calibration`]; [`Self::cancel_reference_capture`] drops it).
    /// Store it with the run ([`crate::LandmarkCalibrationBuilder::set_run_setup`]) before
    /// fitting; `None` before the first reference capture.
    pub fn run_setup_signature(&self) -> Option<SetupSignature> {
        self.setup.run_signature()
    }

    /// Rolling signature of the camera set-up as it is now (one frame per interval, roughly the
    /// last ten samples; `None` until three frames with a face were sampled). Compare it with a
    /// saved calibration's or builder's before reusing them
    /// ([`crate::LandmarkCalibrationBuilder::setup_match`]).
    pub fn live_setup_signature(&self) -> Option<SetupSignature> {
        self.setup.live_signature()
    }

    /// The live signature against the loaded calibration's
    /// ([`LandmarkCalibration::setup_signature`]), refreshed with every sampled frame (about
    /// once a second): `Different` means the camera was moved since the calibration. `None`
    /// without a calibration signature or before the live signature exists.
    pub fn setup_check(&self) -> Option<SetupMatch> {
        self.setup.check()
    }

    /// The detector (device, timing).
    pub fn detector(&self) -> &LandmarkDetector {
        &self.detector
    }

    /// The post-model logic.
    pub fn estimator(&self) -> &GazeEstimator {
        &self.estimator
    }

    /// Settings.
    pub fn config(&self) -> &LandmarkTrackerConfig {
        self.estimator.config()
    }

    /// Changes the temporal smoothing.
    pub fn set_temporal(&mut self, temporal: TemporalConfig) {
        self.estimator.set_temporal(temporal);
    }

    /// Switches the head-pose terms on or off at run time.
    pub fn set_head_terms(&mut self, on: bool) {
        self.estimator.set_head_terms(on);
    }

    /// Current reference.
    pub fn reference(&self) -> Option<&LandmarkReference> {
        self.estimator.reference()
    }

    /// Loaded calibration.
    pub fn calibration(&self) -> Option<&LandmarkCalibration> {
        self.estimator.calibration()
    }

    /// A touch-up builder for the loaded calibration that predicts exactly as the tracker does,
    /// including [`LandmarkTrackerConfig::head_terms`] (see [`GazeEstimator::touch_up_builder`]).
    /// Use it instead of `TouchUpBuilder::new(tracker.calibration())`, which assumes head terms
    /// on. `None` without a calibration.
    pub fn touch_up_builder(&self) -> Option<TouchUpBuilder> {
        self.estimator.touch_up_builder()
    }

    /// Installs a calibration. One without a set-up signature that was fitted on this session's
    /// reference gets the session's run signature ([`Self::run_setup_signature`]); the run
    /// signature stops growing. A reference capture in progress is not stopped (see
    /// [`GazeEstimator::set_calibration`]).
    pub fn set_calibration(&mut self, mut calibration: LandmarkCalibration) {
        if calibration.setup_signature().is_none() && self.estimator.reference().is_some_and(|r| r.id == calibration.reference().id) {
            calibration.set_setup_signature(self.setup.run_signature());
        }
        self.setup.end_run(true);
        self.setup.calibration_changed();
        self.estimator.set_calibration(calibration);
    }

    /// Removes the calibration.
    pub fn clear_calibration(&mut self) {
        self.setup.calibration_changed();
        self.estimator.clear_calibration();
    }

    /// Starts a reference capture (see [`GazeEstimator::begin_reference_capture`]) and a new
    /// run signature.
    pub fn begin_reference_capture(&mut self) {
        self.setup.begin_run();
        self.setup.calibration_changed();
        self.estimator.begin_reference_capture();
    }

    /// Abandons a calibration session without reloading the model (see
    /// [`GazeEstimator::cancel_reference_capture`]): the previous calibration stays usable.
    pub fn cancel_reference_capture(&mut self) -> bool {
        self.setup.end_run(false);
        self.setup.calibration_changed();
        self.estimator.cancel_reference_capture()
    }

    /// True while a reference capture is in progress.
    pub fn is_capturing_reference(&self) -> bool {
        self.estimator.is_capturing_reference()
    }

    /// Forgets tracking state (the next frame needs a face box).
    pub fn reset(&mut self) {
        self.detector.reset();
        self.estimator.reset();
    }

    /// Consecutive frames on which the model failed to run (inference error, reported in
    /// [`LandmarkFrameOutput::fault`]); reset to 0 by the next successful frame, including one
    /// without a face. An app may fall back to another tracker when this keeps growing.
    pub fn consecutive_faults(&self) -> u32 {
        self.faults
    }

    /// Processes one frame (gray or RGB). `face` is the OS face box when detection ran on this
    /// frame; `t` monotonic seconds.
    pub fn process<'a>(&mut self, frame: impl Into<Frame<'a>>, face: Option<FaceBox>, t: f64) -> LandmarkFrameOutput {
        let frame = frame.into();
        let size = [frame.width(), frame.height()];
        match self.detector.detect(frame, face) {
            Ok(l) => {
                self.faults = 0;
                let patch = l.and_then(|l| EyePatch::extract(&frame, &l.right_eye, &l.left_eye));
                if let Some(l) = l {
                    let interval = self.estimator.config().setup_interval_seconds;
                    let capturing = self.estimator.is_capturing_reference();
                    let against = self.estimator.calibration().and_then(LandmarkCalibration::setup_signature);
                    self.setup.frame(&frame, l, t, interval, capturing, against);
                }
                self.estimator.step_with_patch(l, patch, size, face, t)
            }
            Err(e) => {
                self.faults = self.faults.saturating_add(1);
                let mut out = self.estimator.step(None, size, face, t);
                out.fault = Some(e.to_string());
                out
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::tests::{DOTS, Rng};
    use crate::calibration::{LandmarkCalibrationBuilder, LandmarkCalibrationConfig};
    use crate::detector::{EyeLandmarks, FaceLandmarks};
    use crate::geometry::RotatedRect;

    /// Synthetic landmarks for gaze at `t` with eye `openness` (fraction of 0.28).
    fn face(t: [f32; 2], open: f32, rng: &mut Rng) -> FaceLandmarks {
        let eye = |cx: f32, dh: f32, rng: &mut Rng| {
            let w = 40.0;
            let (ox, ix) = (cx - w / 2.0, cx + w / 2.0);
            let y = 300.0;
            let h = 0.28 * open * w / 2.0;
            let mut e = EyeLandmarks {
                outer_corner: [ox, y],
                inner_corner: [ix, y],
                upper_lid: std::array::from_fn(|k| [ox + 5.0 * (k as f32 + 1.0), y - h]),
                lower_lid: std::array::from_fn(|k| [ox + 5.0 * (k as f32 + 1.0), y + h]),
                iris_radius: 8.0,
                iris_confidence: 0.9,
                iris_visible: 0.8,
                ..Default::default()
            };
            let hh = 0.26 - 0.28 * t[0] + dh + 0.003 * rng.normal() as f32;
            let vv = -0.09 + 0.12 * t[1] + 0.003 * rng.normal() as f32;
            e.iris_center = [cx + hh * w, y + vv * w];
            e.openness = 2.0 * h / w;
            e
        };
        FaceLandmarks {
            presence: 1.0,
            roi: RotatedRect { cx: 640.0, cy: 330.0, size: 300.0, angle: 0.0 },
            right_eye: eye(600.0, 0.015, rng),
            left_eye: eye(690.0, -0.015, rng),
            pose: crate::HeadPose { yaw: 0.0, pitch: 0.25, roll: 0.0, eye_span: 130.0 },
            ..FaceLandmarks::default()
        }
    }

    fn calibrated() -> GazeEstimator {
        let mut g = GazeEstimator::new(LandmarkTrackerConfig::default());
        let mut rng = Rng(3);
        g.begin_reference_capture();
        let mut builder = None;
        let mut t = 0.0;
        for _ in 0..10 {
            t += 1.0 / 30.0;
            let out = g.step(Some(&face([0.5, 0.5], 1.0, &mut rng)), [1280, 720], None, t);
            if let Some(r) = out.new_reference {
                builder = Some(LandmarkCalibrationBuilder::new(r, LandmarkCalibrationConfig::default()));
            }
        }
        let mut b = builder.expect("reference captured");
        assert!(!g.is_capturing_reference());
        for d in DOTS {
            for _ in 0..8 {
                t += 1.0 / 30.0;
                let out = g.step(Some(&face(d, 1.0, &mut rng)), [1280, 720], None, t);
                b.add_sample(d, &out.observation.unwrap()).unwrap();
            }
        }
        let (cal, _) = b.fit().unwrap();
        g.set_calibration(cal);
        g
    }

    #[test]
    fn touch_up_predicts_with_the_trackers_head_terms() {
        let mut g = calibrated();
        let mut rng = Rng(12);
        let mut obs = g.step(Some(&face([0.3, 0.6], 1.0, &mut rng)), [1280, 720], None, 50.0).observation.unwrap();
        // A head turned away from the calibration pose: the head terms matter.
        obs.features.yaw += 0.25;
        obs.features.pitch -= 0.15;
        obs.features.head_position[0] += 0.08;
        let cal = g.calibration().cloned().unwrap();
        let with = |on: bool| cal.predict_with_patch(&obs.features, obs.patch.as_ref(), on).unwrap().pos;
        assert!((with(true)[0] - with(false)[0]).abs() + (with(true)[1] - with(false)[1]).abs() > 1e-3, "{:?} {:?}", with(true), with(false));
        for on in [false, true] {
            g.set_head_terms(on);
            let mut b = g.touch_up_builder().expect("calibrated");
            assert_eq!(b.head_terms(), on);
            for _ in 0..5 {
                assert!(b.add_sample([0.3, 0.6], &obs));
            }
            assert_eq!(b.pairs(), vec![(with(on), [0.3f32.into(), 0.6f32.into()])], "head terms {on}");
        }
        // Switching the setting drops frames predicted under the other one.
        let mut b = TouchUpBuilder::new(&cal);
        assert!(b.head_terms());
        b.add_sample([0.3, 0.6], &obs);
        assert_eq!(b.with_head_terms(false).samples_for([0.3, 0.6]), 0);
    }

    #[test]
    fn cancelled_reference_capture_restores_the_calibration() {
        let mut g = calibrated();
        let cal = g.calibration().cloned().unwrap();
        let reference = *g.reference().unwrap();
        let mut rng = Rng(8);
        // Cancel while capturing.
        g.begin_reference_capture();
        assert!(g.calibration().is_none() && g.is_capturing_reference());
        let out = g.step(Some(&face([0.5, 0.5], 1.0, &mut rng)), [1280, 720], None, 30.0);
        assert!(out.gaze.is_none());
        assert!(g.cancel_reference_capture());
        assert!(!g.is_capturing_reference());
        assert_eq!(g.calibration(), Some(&cal));
        assert_eq!(g.reference(), Some(&reference));
        let mut last = None;
        for k in 0..10 {
            last = g.step(Some(&face([0.3, 0.7], 1.0, &mut rng)), [1280, 720], None, 31.0 + f64::from(k) / 30.0).gaze;
        }
        assert!(last.is_some_and(|e| (e.pos[0] - 0.3).abs() < 0.06), "{last:?}");
        // Cancel after the capture completed (calibration session abandoned before fitting).
        g.begin_reference_capture();
        let mut t = 40.0;
        while g.is_capturing_reference() {
            t += 1.0 / 30.0;
            g.step(Some(&face([0.5, 0.5], 0.9, &mut rng)), [1280, 720], None, t);
        }
        assert!(g.reference().unwrap().id != reference.id);
        assert!(g.cancel_reference_capture());
        assert_eq!(g.reference(), Some(&reference));
        assert_eq!(g.calibration(), Some(&cal));
        // Nothing to cancel.
        assert!(!g.cancel_reference_capture());
        // A newly installed calibration is not undone by a later cancel.
        g.begin_reference_capture();
        g.set_calibration(cal.clone());
        g.cancel_reference_capture();
        assert!(!g.is_capturing_reference());
        assert_eq!(g.calibration(), Some(&cal));
    }
    #[test]
    fn lifecycle_reference_calibration_and_gaze() {
        let mut g = calibrated();
        let mut rng = Rng(4);
        let mut last = None;
        for k in 0..30 {
            let out = g.step(Some(&face([0.3, 0.7], 1.0, &mut rng)), [1280, 720], None, 10.0 + f64::from(k) / 30.0);
            assert_eq!(out.state, TrackingState::Tracking);
            last = out.gaze;
        }
        let e = last.unwrap();
        assert!((e.pos[0] - 0.3).abs() < 0.05 && (e.pos[1] - 0.7).abs() < 0.05, "{e:?}");
        assert!(e.confidence > 0.5 && e.cov[0][0] > 0.0 && e.cov[1][1] > 0.0);
        // Lost face: coasting, then nothing.
        let out = g.step(None, [1280, 720], None, 11.1);
        assert_eq!(out.state, TrackingState::Coasting);
        assert!(out.gaze.is_some_and(|g| g.confidence < e.confidence));
        let out = g.step(None, [1280, 720], None, 12.0);
        assert_eq!(out.state, TrackingState::NoFace);
        assert!(out.gaze.is_none());
    }

    #[test]
    fn blink_gives_zero_confidence_not_a_downward_jump() {
        let mut g = calibrated();
        let mut rng = Rng(5);
        let mut t = 20.0;
        let mut before = None;
        for _ in 0..20 {
            t += 1.0 / 30.0;
            before = g.step(Some(&face([0.5, 0.3], 1.0, &mut rng)), [1280, 720], None, t).gaze;
        }
        let before = before.unwrap();
        // Lids close over ~4 frames, stay shut 3, reopen. While the lid is lowered the iris
        // centre (fitted in the remaining opening) moves down - the classic false "look down".
        for open in [0.75, 0.5, 0.25, 0.1, 0.1, 0.1, 0.4, 0.7] {
            t += 1.0 / 30.0;
            let mut l = face([0.5, 0.3], open, &mut rng);
            for e in [&mut l.right_eye, &mut l.left_eye] {
                e.iris_center[1] += (1.0 - open) * 6.0;
                e.iris_confidence *= open;
            }
            let out = g.step(Some(&l), [1280, 720], None, t);
            if open <= 0.5 {
                assert!(out.quality.blink || out.quality.confidence == 0.0, "open {open}: {:?}", out.quality);
                let gz = out.gaze.unwrap();
                assert_eq!(gz.confidence, 0.0);
            }
            if let Some(gz) = out.gaze {
                assert!(gz.pos[1] - before.pos[1] < 0.05, "open {open}: jumped from {:?} to {:?}", before.pos, gz.pos);
            }
        }
    }

    #[test]
    fn non_finite_inputs_never_give_a_non_finite_estimate() {
        let mut g = calibrated();
        let mut rng = Rng(6);
        let mut t = 30.0;
        for k in 0..40 {
            t += 1.0 / 30.0;
            let mut l = face([0.5, 0.5], 1.0, &mut rng);
            let bad = [f32::NAN, f32::INFINITY, -1e30, 1e30][k % 4];
            match k % 5 {
                0 => l.right_eye.iris_center[0] = bad,
                1 => l.pose.yaw = bad,
                2 => l.left_eye.inner_corner = [bad, bad],
                3 => l.pose.eye_span = bad,
                _ => l.presence = bad,
            }
            let tt = if k == 17 { f64::NAN } else { t };
            let out = g.step(Some(&l), [1280, 720], None, tt);
            if let Some(e) = out.gaze {
                assert!(e.pos.iter().chain(e.cov.iter().flatten()).all(|v| v.is_finite()) && e.confidence.is_finite(), "{k}: {e:?}");
            }
            if let Some(o) = out.observation {
                assert!(o.quality.confidence.is_finite());
            }
        }
    }

    #[test]
    fn loaded_calibration_seeds_the_blink_baseline() {
        // A calibration loaded at start-up (no reference capture in this session): the open-eye
        // baseline comes from its reference, so a first frame taken mid-blink reads as closed
        // instead of becoming the baseline (which would hide blinks for seconds).
        let cal = calibrated().calibration().cloned().unwrap();
        let mut g = GazeEstimator::new(LandmarkTrackerConfig::default());
        g.set_calibration(cal);
        let mut rng = Rng(9);
        let out = g.step(Some(&face([0.5, 0.5], 0.5, &mut rng)), [1280, 720], None, 1.0);
        assert!(out.quality.blink && out.quality.confidence == 0.0, "{:?}", out.quality);
        let out = g.step(Some(&face([0.5, 0.5], 1.0, &mut rng)), [1280, 720], None, 1.0 + 1.0 / 30.0);
        assert!(!out.quality.blink && out.quality.eye_openness.iter().all(|&o| (o - 1.0).abs() < 0.1), "{:?}", out.quality);
    }

    #[test]
    fn reference_id_is_stable_and_nonzero() {
        let r = LandmarkReference { id: 0, frame_size: [640, 480], openness: [0.3, 0.3], eye_span: 80.0, pose: [0.0; 3], head_position: [0.5, 0.5] };
        assert_eq!(r.compute_id(), r.compute_id());
        assert_ne!(r.compute_id(), 0);
        let mut r2 = r;
        r2.eye_span = 81.0;
        assert_ne!(r.compute_id(), r2.compute_id());
    }

    #[test]
    fn tracker_types_are_send() {
        fn assert_send<T: Send>() {}
        assert_send::<LandmarkGazeTracker>();
        assert_send::<GazeEstimator>();
    }
}
