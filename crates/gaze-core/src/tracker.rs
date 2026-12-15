//! The per-frame faÃ§ade: [`GazeTracker`].

use crate::anchor::{refine, search_wide, track_local, Pose, Template, TemplateAccumulator, TrackResult};
use crate::calibration::Calibration;
use crate::features::{
    compensate_head, to_head, to_image, wrap_angle, Features, HeadReference, APPEARANCE_HALF, APPEARANCE_PER_EYE,
    APPEARANCE_SIZE, BRIDGE_TEMPLATE, EYE_ROI_HALF, NOSE_TEMPLATE,
};
use crate::filter::{GazeFilter, TemporalConfig};
use crate::imgproc::{normalize_unit, resample, supersample_for, Grid};
use crate::pupil::{locate_pupil, PupilResult, RotRect, IRIS_RADIUS_UNITS};
use gaze_types::{FaceBox, GazeEstimate, GrayImage};

/// Where the eyes sit inside the OS face detector's box. Only used to (re)acquire
/// when nothing is being tracked; it needs to be roughly right, not exact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceBoxGeometry {
    /// Eye line height as a fraction of the box height from its top.
    pub eye_y: f32,
    /// Horizontal distance of each eye from the box centre, fraction of box width.
    pub eye_dx: f32,
    /// Eye search ROI half extents, fractions of box width.
    pub roi_half: [f32; 2],
    /// Expected inter-pupillary distance as a fraction of box width.
    pub ipd_ratio: f32,
}

impl Default for FaceBoxGeometry {
    fn default() -> Self {
        Self {
            eye_y: 0.36,
            eye_dx: 0.25,
            roi_half: [0.17, 0.12],
            ipd_ratio: 0.5,
        }
    }
}

/// Tracker configuration. `Default` is a sensible starting point.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackerConfig {
    /// Face-box geometry used for (re)acquisition.
    pub face_box: FaceBoxGeometry,
    /// Temporal smoothing of the calibrated gaze.
    pub temporal: TemporalConfig,
    /// Anchor NCC below which the anchor is considered lost.
    pub lost_ncc: f32,
    /// Anchor NCC at and above which the anchor counts as fully reliable.
    pub good_ncc: f32,
    /// Per-frame local anchor search radius, face units (≈ how far the head may move
    /// between frames before a wider re-search is needed).
    pub search_radius: f32,
    /// Frames the tracker keeps trying to re-find a lost anchor near its last position
    /// before giving up and waiting for a face box.
    pub max_lost_frames: u32,
    /// Seconds a gaze estimate is extrapolated (with decaying confidence) when no
    /// measurement is available (blink, lost anchor) before `gaze` becomes `None`.
    pub max_coast_seconds: f32,
    /// Frames averaged into the anchor templates at reference capture.
    pub reference_frames: u32,
    /// An eye whose openness falls below this fraction of the user's baseline is
    /// treated as closed.
    pub blink_ratio: f32,
    /// Minimum pupil localisation quality for an eye to be used.
    pub min_eye_quality: f32,
    /// Compute appearance (eye patch) features. Cheap; disable only to save a little
    /// time if calibrations never select appearance models.
    pub appearance: bool,
    /// Scale of the head-rotation (nose-parallax) term of the calibrated mapping at
    /// run time: 1 = as fitted, 0 = off (the parallax inputs are treated as being at
    /// their calibration mean). That term's coefficient is ≈10-20 screen widths per
    /// face unit, so nose-anchor error is amplified accordingly: 0.5 px of nose
    /// jitter at a 63 px face unit (640x480, 55 cm) moves the gaze by ≈0.1-0.15 of the
    /// screen. Lower it during live tuning if the gaze jitters while the eyes are
    /// still. (Turning it off leaves head rotation uncompensated; recalibrating with
    /// [`crate::CalibrationConfig::use_parallax`] off refits the rest without it.)
    pub parallax_gain: f32,
    /// Largest shift, normalized screen units per axis, the head-rotation term may
    /// apply to the gaze (after `parallax_gain`). Bounds the damage of a mis-tracked
    /// nose; legitimate head turns towards a screen corner need up to ≈0.5.
    pub max_parallax_shift: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            face_box: FaceBoxGeometry::default(),
            temporal: TemporalConfig::default(),
            lost_ncc: 0.55,
            good_ncc: 0.85,
            search_radius: 0.12,
            max_lost_frames: 8,
            max_coast_seconds: 0.5,
            reference_frames: 12,
            blink_ratio: 0.55,
            min_eye_quality: 0.25,
            appearance: true,
            parallax_gain: 1.0,
            max_parallax_shift: 1.0,
        }
    }
}

/// Coarse tracking state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackingState {
    /// No face: nothing tracked and no face box to start from.
    #[default]
    NoFace,
    /// Anchor tracked this frame.
    Tracking,
    /// Anchor lost this frame; still searching near the last position.
    Coasting,
    /// A calibrated head reference is loaded but its anchor template cannot be found
    /// in the face the detector reports (different person, glasses on/off, very
    /// different lighting). Recalibration is advised.
    ReferenceNotFound,
}

/// Per-frame quality numbers.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Quality {
    /// Bridge anchor NCC (0 when not tracked).
    pub anchor_ncc: f32,
    /// Nose anchor NCC (0 when not tracked or no nose template).
    pub nose_ncc: f32,
    /// Pupil localisation quality per eye (index 0 = image-left eye).
    pub eye_quality: [f32; 2],
    /// Eye openness relative to the user's open-eye baseline (≈1 open, → 0 closed).
    pub eye_openness: [f32; 2],
    /// Whether each eye contributed to the features.
    pub eye_valid: [bool; 2],
    /// Distance between the two eyes' gaze offsets, face units (both valid only).
    pub eye_disagreement: f32,
    /// Both eyes closed.
    pub blink: bool,
    /// Overall 0..=1 measurement confidence for this frame.
    pub confidence: f32,
}

/// One frame's features, ready for calibration or prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    /// Frame timestamp, seconds.
    pub timestamp: f64,
    /// [`HeadReference::id`] the features are relative to.
    pub reference_id: u64,
    /// Feature vector.
    pub features: Features,
    /// Quality numbers.
    pub quality: Quality,
}

/// Geometry for a camera-preview overlay (frame pixel coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FrameDebug {
    /// Face box passed in this frame.
    pub face_box: Option<FaceBox>,
    /// Eye search ROIs (index 0 = image-left eye).
    pub eye_rois: [Option<RotRect>; 2],
    /// Iris centres found.
    pub pupils: [Option<[f32; 2]>; 2],
    /// Fitted iris radii, px (0 if none).
    pub iris_radius_px: [f32; 2],
    /// Bridge anchor template footprint.
    pub anchor: Option<RotRect>,
    /// Nose anchor template footprint.
    pub nose_anchor: Option<RotRect>,
    /// Face unit (iris distance) in px.
    pub face_unit_px: f32,
    /// Head roll, radians.
    pub roll: f32,
    /// Unfiltered calibrated gaze (normalized screen coordinates).
    pub raw_gaze: Option<[f32; 2]>,
}

/// Everything [`GazeTracker::process`] produces for one frame.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameOutput {
    /// Frame timestamp, seconds.
    pub timestamp: f64,
    /// Tracking state.
    pub state: TrackingState,
    /// Features for calibration / prediction; `None` when no usable measurement
    /// (no face, anchor lost, blink, no valid eye).
    pub observation: Option<Observation>,
    /// Calibrated, filtered gaze; `None` without a calibration or after
    /// `max_coast_seconds` without measurements.
    pub gaze: Option<GazeEstimate>,
    /// Quality numbers (also when `observation` is `None`).
    pub quality: Quality,
    /// Overlay geometry.
    pub debug: FrameDebug,
    /// Set on the frame a requested head-reference capture completes.
    pub new_reference: Option<HeadReference>,
}

#[derive(Debug, Clone)]
struct Track {
    /// Bridge anchor pose; `unit` is the template scale (px per reference unit).
    pose: Pose,
    velocity: [f32; 2],
    /// Smoothed face unit (iris-centre distance), px.
    unit: f32,
    lost: u32,
    box_mismatch: u32,
    relocate: bool,
    last_eye_offset: Option<[f32; 2]>,
    last_parallax: [f32; 2],
    /// Slow average of the anchor NCC on this track (0 = unknown).
    ncc_typical: f32,
}

impl Track {
    fn new(pose: Pose) -> Self {
        Self {
            pose,
            velocity: [0.0; 2],
            unit: pose.unit,
            lost: 0,
            box_mismatch: 0,
            relocate: false,
            last_eye_offset: None,
            last_parallax: [0.0; 2],
            ncc_typical: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct Capture {
    provisional: bool,
    bridge: TemplateAccumulator,
    nose: TemplateAccumulator,
    /// New anchor centre relative to the tracked pose (tracked head frame, units);
    /// fixed by the first capture frame.
    anchor_off: Option<[f32; 2]>,
    eye_sum: [[f64; 2]; 2],
    anchor_sum: [f64; 2],
    unit_sum: f64,
    roll_sum: f64,
    box_off_sum: [f64; 2],
    box_ratio_sum: f64,
    box_n: u32,
    n: u32,
    last_pose: Pose,
}

impl Capture {
    fn new(provisional: bool) -> Self {
        let (bw, bh) = BRIDGE_TEMPLATE.size;
        let (nw, nh) = NOSE_TEMPLATE.size;
        Self {
            provisional,
            bridge: TemplateAccumulator::new(bw, bh, BRIDGE_TEMPLATE.spacing),
            nose: TemplateAccumulator::new(nw, nh, NOSE_TEMPLATE.spacing),
            anchor_off: None,
            eye_sum: [[0.0; 2]; 2],
            anchor_sum: [0.0; 2],
            unit_sum: 0.0,
            roll_sum: 0.0,
            box_off_sum: [0.0; 2],
            box_ratio_sum: 0.0,
            box_n: 0,
            n: 0,
            last_pose: Pose::default(),
        }
    }
}

fn nose_rel() -> [f32; 2] {
    [
        NOSE_TEMPLATE.offset[0] - BRIDGE_TEMPLATE.offset[0],
        NOSE_TEMPLATE.offset[1] - BRIDGE_TEMPLATE.offset[1],
    ]
}

#[inline]
fn add_scaled(a: [f32; 2], v: [f32; 2], s: f32) -> [f32; 2] {
    [a[0] + v[0] * s, a[1] + v[1] * s]
}

#[inline]
fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn footprint(t: &Template, pose: &Pose) -> RotRect {
    RotRect {
        center: pose.center,
        half_size: [
            0.5 * t.width as f32 * t.spacing * pose.unit,
            0.5 * t.height as f32 * t.spacing * pose.unit,
        ],
        angle: pose.roll,
    }
}

/// Whether a face box's relation to the anchor (`off` = anchor minus box centre in
/// box widths, `ratio` = face unit / box width) is plausible given the expected ratio.
fn box_relation_plausible(off: [f32; 2], ratio: f32, expected_ratio: f32) -> bool {
    ratio > 0.5 * expected_ratio && ratio < 2.0 * expected_ratio && off[0].abs() < 0.75 && off[1].abs() < 0.75
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Webcam gaze tracker. Feed it every frame from one thread with
/// [`GazeTracker::process`].
///
/// Lifecycle:
/// 1. Without anything loaded it acquires the face from the first face box, creates a
///    *provisional* head reference and tracks (observations and debug geometry work,
///    no gaze).
/// 2. Calibration: show the centre target, call
///    [`GazeTracker::begin_reference_capture`]; after `reference_frames` good frames
///    a frame's [`FrameOutput::new_reference`] carries the reference. Create a
///    [`crate::CalibrationBuilder`] with it and feed it observations per target.
/// 3. [`GazeTracker::set_calibration`] with the fitted (or loaded) calibration; from
///    then on frames carry a [`GazeEstimate`].
#[derive(Debug, Clone)]
pub struct GazeTracker {
    config: TrackerConfig,
    reference: Option<HeadReference>,
    calibration: Option<Calibration>,
    track: Option<Track>,
    filter: GazeFilter,
    capture: Option<Capture>,
    open_baseline: [f32; 2],
    box_rel: Option<([f32; 2], f32)>,
    last_t: Option<f64>,
    last_meas: Option<(f64, f32, [[f64; 2]; 2])>,
    acquire_failures: u32,
}

impl Default for GazeTracker {
    fn default() -> Self {
        Self::new(TrackerConfig::default())
    }
}

impl GazeTracker {
    /// New tracker with nothing loaded.
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            filter: GazeFilter::new(config.temporal),
            config,
            reference: None,
            calibration: None,
            track: None,
            capture: None,
            open_baseline: [0.0; 2],
            box_rel: None,
            last_t: None,
            last_meas: None,
            acquire_failures: 0,
        }
    }

    /// Current configuration.
    pub fn config(&self) -> &TrackerConfig {
        &self.config
    }

    /// Changes the temporal smoothing (takes effect immediately).
    pub fn set_temporal(&mut self, temporal: TemporalConfig) {
        self.config.temporal = temporal;
        self.filter.set_config(temporal);
    }

    /// Changes the run-time head-rotation (parallax) term controls, see
    /// [`TrackerConfig::parallax_gain`] and [`TrackerConfig::max_parallax_shift`]
    /// (takes effect on the next frame).
    pub fn set_parallax(&mut self, gain: f32, max_shift: f32) {
        self.config.parallax_gain = gain;
        self.config.max_parallax_shift = max_shift;
    }

    /// The head reference in use, if any.
    pub fn reference(&self) -> Option<&HeadReference> {
        self.reference.as_ref()
    }

    /// The loaded calibration, if any.
    pub fn calibration(&self) -> Option<&Calibration> {
        self.calibration.as_ref()
    }

    /// Loads a calibration (fitted now or restored from disk). Its head reference
    /// replaces the current one; the anchor is re-located on the next frame.
    pub fn set_calibration(&mut self, calibration: Calibration) {
        self.install_reference(calibration.reference.clone());
        self.calibration = Some(calibration);
    }

    /// Removes the calibration (the head reference stays).
    pub fn clear_calibration(&mut self) {
        self.calibration = None;
        self.filter.reset();
        self.last_meas = None;
    }

    /// Starts capturing a new head reference over the next
    /// [`TrackerConfig::reference_frames`] frames in which both eyes are tracked.
    /// The user must keep looking at one point (the centre target) meanwhile. Any
    /// loaded calibration is dropped (it belongs to the old reference).
    pub fn begin_reference_capture(&mut self) {
        self.clear_calibration();
        self.capture = Some(Capture::new(false));
    }

    /// `true` while a requested reference capture is in progress.
    pub fn is_capturing_reference(&self) -> bool {
        self.capture.as_ref().is_some_and(|c| !c.provisional)
    }

    /// Forgets all tracking state (keeps reference and calibration).
    pub fn reset(&mut self) {
        self.track = None;
        self.filter.reset();
        self.last_meas = None;
        self.last_t = None;
        if self.capture.as_ref().is_some_and(|c| c.provisional) {
            self.capture = None;
        }
    }

    fn install_reference(&mut self, r: HeadReference) {
        if self.reference.as_ref().is_some_and(|cur| cur.id == r.id) {
            // Same reference (e.g. the calibration just fitted on it): keep tracking.
            return;
        }
        self.reference = Some(r);
        self.filter.reset();
        self.last_meas = None;
        self.acquire_failures = 0;
        if let Some(t) = self.track.as_mut() {
            t.relocate = true;
            t.last_eye_offset = None;
            t.ncc_typical = 0.0;
        }
    }

    /// Processes one frame. `face` is the OS face detector's box when it produced one
    /// for this frame (it may be `None` on most frames); `timestamp` is monotonic
    /// seconds.
    pub fn process(&mut self, frame: &GrayImage, face: Option<FaceBox>, timestamp: f64) -> FrameOutput {
        let mut out = FrameOutput {
            timestamp,
            ..FrameOutput::default()
        };
        // A box with non-finite or degenerate geometry is no box (dividing by its
        // width would otherwise poison the face-box relation used for re-acquisition).
        let face = face.filter(|b| [b.x, b.y, b.w, b.h].iter().all(|v| v.is_finite()) && b.w >= 1.0 && b.h >= 1.0);
        out.debug.face_box = face;
        // Time: a non-finite timestamp produces no gaze; one that goes backwards (clock
        // reset, camera reopened) starts the temporal state afresh — otherwise the
        // coasting confidence `exp(-age / 0.2)` grows without bound for negative ages.
        let t_ok = timestamp.is_finite();
        if !t_ok || self.last_t.is_some_and(|t0| timestamp < t0) {
            self.filter.reset();
            self.last_meas = None;
        }
        let dt = match self.last_t {
            Some(t0) if t_ok && timestamp > t0 => ((timestamp - t0) as f32).clamp(1e-3, 1.0),
            _ => 1.0 / 30.0,
        };
        if t_ok {
            self.last_t = Some(timestamp);
        }
        let valid_frame = !frame.is_empty() && frame.data.len() == frame.width as usize * frame.height as usize;

        let anchor = if valid_frame { self.locate_anchor(frame, face, dt) } else { None };
        out.state = match (&anchor, &self.track) {
            (Some(_), _) => TrackingState::Tracking,
            (None, Some(_)) => TrackingState::Coasting,
            (None, None) => {
                if self.reference.as_ref().is_some_and(|r| !r.provisional) && self.acquire_failures > 30 {
                    TrackingState::ReferenceNotFound
                } else {
                    TrackingState::NoFace
                }
            }
        };
        if let Some(a) = anchor {
            self.measure(frame, face, a, &mut out);
        }
        if t_ok {
            self.update_gaze(timestamp, &mut out);
        }
        out
    }

    /// Finds the bridge anchor: local tracking, then a wider local search, then
    /// acquisition from the face box.
    fn locate_anchor(&mut self, frame: &GrayImage, face: Option<FaceBox>, dt: f32) -> Option<TrackResult> {
        let cfg = &self.config;
        if let (Some(reference), Some(track)) = (self.reference.as_ref(), self.track.as_mut()) {
            let pred = Pose {
                center: add_scaled(track.pose.center, track.velocity, dt),
                ..track.pose
            };
            let radius = (cfg.search_radius / reference.bridge.spacing).ceil() as usize;
            let mut res = if track.relocate {
                None
            } else {
                track_local(frame, &reference.bridge, &pred, radius, &[0.97, 1.0, 1.03])
                    .filter(|r| r.ncc >= cfg.lost_ncc)
            };
            // A match clearly worse than this track's usual NCC may be a partial match
            // after a fast head movement (the bridge is self-similar along the nose):
            // look wider and keep the better one.
            let suspicious = res.is_some_and(|r| track.ncc_typical > 0.0 && r.ncc < track.ncc_typical - 0.06);
            if res.is_none() || suspicious {
                let units = [0.93, 1.0, 1.07].map(|f| pred.unit * f);
                let wide = if track.relocate { 0.5 } else { 0.4 } * pred.unit;
                let w = search_wide(frame, &reference.bridge, pred.center, wide, &units, pred.roll)
                    .filter(|r| r.ncc >= cfg.lost_ncc);
                if let Some(w) = w
                    && res.is_none_or(|r| w.ncc > r.ncc + 0.01)
                {
                    res = Some(w);
                }
            }
            if let Some(r) = res {
                track.ncc_typical = if track.ncc_typical > 0.0 {
                    track.ncc_typical + 0.05 * (r.ncc - track.ncc_typical)
                } else {
                    r.ncc
                };
            }
            if let (Some(r), Some(b)) = (res.as_ref(), face) {
                let m = 0.3 * b.w;
                let [x, y] = r.pose.center;
                let inside = x > b.x - m && x < b.x + b.w + m && y > b.y - m && y < b.y + b.h + m;
                track.box_mismatch = if inside { 0 } else { track.box_mismatch + 1 };
                if track.box_mismatch >= 3 {
                    tracing::debug!("anchor disagrees with face box; re-acquiring");
                    res = None;
                    track.lost = u32::MAX - 1;
                }
            }
            match res {
                Some(r) => {
                    let v = sub(r.pose.center, track.pose.center).map(|d| d / dt);
                    let vmax = 3.0 * r.pose.unit;
                    track.velocity = [
                        (0.5 * track.velocity[0] + 0.5 * v[0]).clamp(-vmax, vmax),
                        (0.5 * track.velocity[1] + 0.5 * v[1]).clamp(-vmax, vmax),
                    ];
                    if track.relocate {
                        track.unit = r.pose.unit;
                    }
                    track.pose = r.pose;
                    track.lost = 0;
                    track.relocate = false;
                    self.acquire_failures = 0;
                    return Some(r);
                }
                None => {
                    track.velocity = [0.0; 2];
                    track.lost = track.lost.saturating_add(1);
                    if track.lost > cfg.max_lost_frames {
                        tracing::debug!("anchor lost");
                        self.track = None;
                    } else if face.is_none() {
                        return None;
                    }
                }
            }
        }
        let b = face?;
        if !(b.w > 8.0 && b.h > 8.0) {
            return None;
        }
        let res = if self.reference.is_some() {
            self.acquire_with_reference(frame, &b)
        } else {
            self.acquire_provisional(frame, &b)
        };
        match &res {
            Some(_) => self.acquire_failures = 0,
            None => {
                self.acquire_failures += 1;
                // A provisional reference that no longer matches is just replaced.
                if self.acquire_failures > 15 && self.reference.as_ref().is_some_and(|r| r.provisional) {
                    self.reference = None;
                    self.acquire_failures = 0;
                }
            }
        }
        res
    }

    fn acquire_with_reference(&mut self, frame: &GrayImage, b: &FaceBox) -> Option<TrackResult> {
        let reference = self.reference.as_ref()?;
        let (off, ratio) = self.box_rel.unwrap_or((reference.box_offset, reference.box_unit_ratio));
        let center = [
            b.x + 0.5 * b.w + off[0] * b.w,
            b.y + 0.5 * b.h + off[1] * b.w,
        ];
        let unit = ratio * b.w;
        let units = [0.85, 0.92, 1.0, 1.08, 1.17].map(|f| unit * f);
        let r = search_wide(frame, &reference.bridge, center, 0.25 * b.w, &units, 0.0)
            .filter(|r| r.ncc >= self.config.lost_ncc)?;
        tracing::debug!(ncc = r.ncc, "anchor acquired from face box");
        self.track = Some(Track::new(r.pose));
        Some(r)
    }

    /// No reference yet: find the pupils from the face box and capture a provisional
    /// reference at whatever the gaze is (preview only), then refine it over the next
    /// frames.
    fn acquire_provisional(&mut self, frame: &GrayImage, b: &FaceBox) -> Option<TrackResult> {
        let g = self.config.face_box;
        let ey = b.y + g.eye_y * b.h;
        let r_px = IRIS_RADIUS_UNITS * g.ipd_ratio * b.w;
        let mut pupils = [None; 2];
        for (e, sx) in [-1.0f32, 1.0].into_iter().enumerate() {
            let roi = RotRect {
                center: [b.x + b.w * (0.5 + sx * g.eye_dx), ey],
                half_size: [g.roi_half[0] * b.w, g.roi_half[1] * b.w],
                angle: 0.0,
            };
            pupils[e] = locate_pupil(frame, &roi, r_px)
                .filter(|p| p.refined && p.quality >= self.config.min_eye_quality);
        }
        let (l, r) = (pupils[0]?, pupils[1]?);
        let d = sub(r.center, l.center);
        let unit = d[0].hypot(d[1]);
        let roll = d[1].atan2(d[0]);
        if !(0.3 * b.w..=0.75 * b.w).contains(&unit) || roll.abs() > 0.5 {
            return None;
        }
        let mid = [0.5 * (l.center[0] + r.center[0]), 0.5 * (l.center[1] + r.center[1])];
        let anchor = add_scaled(mid, to_image(BRIDGE_TEMPLATE.offset, roll), unit);
        let pose = Pose {
            center: anchor,
            unit,
            roll,
        };
        let (bw, bh) = BRIDGE_TEMPLATE.size;
        let bridge = Template::capture(frame, &pose, bw, bh, BRIDGE_TEMPLATE.spacing)?;
        let nose_pose = Pose {
            center: add_scaled(anchor, to_image(nose_rel(), roll), unit),
            ..pose
        };
        let (nw, nh) = NOSE_TEMPLATE.size;
        let nose = Template::capture(frame, &nose_pose, nw, nh, NOSE_TEMPLATE.spacing);
        let w = frame.width as f32;
        let bc = b.center();
        let mut reference = HeadReference {
            id: 0,
            frame_size: [frame.width, frame.height],
            bridge,
            nose,
            anchor_pos: [anchor[0] / w, anchor[1] / w],
            unit: unit / w,
            roll,
            eye_offsets: [
                to_head(sub(l.center, anchor), roll).map(|v| v / unit),
                to_head(sub(r.center, anchor), roll).map(|v| v / unit),
            ],
            nose_offset: nose_rel(),
            box_offset: [(anchor[0] - bc[0]) / b.w, (anchor[1] - bc[1]) / b.w],
            box_unit_ratio: unit / b.w,
            provisional: true,
        };
        reference.id = reference.compute_id();
        tracing::debug!("provisional head reference created");
        self.reference = Some(reference);
        self.filter.reset();
        let mut track = Track::new(pose);
        track.unit = unit;
        self.track = Some(track);
        if self.capture.is_none() {
            self.capture = Some(Capture::new(true));
        }
        Some(TrackResult { pose, ncc: 1.0 })
    }

    /// Pupils, roll, nose, features, quality, reference capture.
    fn measure(&mut self, frame: &GrayImage, face: Option<FaceBox>, anchor: TrackResult, out: &mut FrameOutput) {
        let cfg = self.config.clone();
        let Some(reference) = self.reference.clone() else {
            return;
        };
        let Some(track) = self.track.as_mut() else {
            return;
        };
        let w = frame.width as f32;
        let mut roll = track.pose.roll;
        let unit = track.unit;

        // Pupils.
        let mut pupils: [Option<PupilResult>; 2] = [None; 2];
        let mut rel_open = [0.0f32; 2];
        let mut valid = [false; 2];
        for e in 0..2 {
            let c = add_scaled(track.pose.center, to_image(reference.eye_offsets[e], roll), unit);
            let roi = RotRect {
                center: c,
                half_size: [EYE_ROI_HALF[0] * unit, EYE_ROI_HALF[1] * unit],
                angle: roll,
            };
            out.debug.eye_rois[e] = Some(roi);
            let p = locate_pupil(frame, &roi, IRIS_RADIUS_UNITS * unit);
            if let Some(p) = p {
                if p.refined && p.quality >= 0.5 {
                    let b = &mut self.open_baseline[e];
                    *b = if *b <= 0.0 { p.openness } else { 0.97 * *b + 0.03 * p.openness };
                }
                rel_open[e] = if self.open_baseline[e] > 0.0 {
                    (p.openness / self.open_baseline[e]).max(0.0)
                } else {
                    1.0
                };
                valid[e] = p.refined && p.quality >= cfg.min_eye_quality && rel_open[e] >= cfg.blink_ratio;
                out.debug.pupils[e] = Some(p.center);
                out.debug.iris_radius_px[e] = p.radius;
                out.quality.eye_quality[e] = p.quality;
            }
            pupils[e] = p;
        }
        out.quality.eye_openness = rel_open;
        let blink = rel_open[0] < cfg.blink_ratio && rel_open[1] < cfg.blink_ratio;

        // Roll and face unit from the pupils.
        if valid[0] && valid[1] {
            let (l, r) = (pupils[0].unwrap().center, pupils[1].unwrap().center);
            let d = sub(r, l);
            let eo = sub(reference.eye_offsets[1], reference.eye_offsets[0]);
            let meas = d[1].atan2(d[0]) - eo[1].atan2(eo[0]);
            roll += 0.3 * wrap_angle(meas - roll);
            let dist = d[0].hypot(d[1]) / eo[0].hypot(eo[1]).max(0.5);
            track.unit += 0.2 * (dist - track.unit);
            if (roll - track.pose.roll).abs() > 0.03 {
                let p = Pose { roll, ..track.pose };
                let r = refine(frame, &reference.bridge, &p, 4);
                if r.ncc >= anchor.ncc - 0.02 {
                    track.pose = r.pose;
                }
            }
            track.pose.roll = roll;
        }
        let unit = track.unit;
        let c = track.pose.center;
        out.quality.anchor_ncc = anchor.ncc;
        out.debug.anchor = Some(footprint(&reference.bridge, &track.pose));
        out.debug.face_unit_px = unit;
        out.debug.roll = roll;

        // Nose anchor → parallax.
        let mut parallax = track.last_parallax;
        if let Some(nose) = &reference.nose {
            let pred = Pose {
                center: add_scaled(c, to_image(reference.nose_offset, roll), track.pose.unit),
                ..track.pose
            };
            if let Some(r) = track_local(frame, nose, &pred, 5, &[1.0]).filter(|r| r.ncc >= cfg.lost_ncc) {
                out.quality.nose_ncc = r.ncc;
                out.debug.nose_anchor = Some(footprint(nose, &r.pose));
                let o = to_head(sub(r.pose.center, c), roll).map(|v| v / unit);
                parallax = sub(o, reference.nose_offset);
                track.last_parallax = parallax;
            }
        }

        // Eye offsets, disagreement, eye selection.
        let mut offs: [Option<[f32; 2]>; 2] = [None; 2];
        for e in 0..2 {
            if valid[e] {
                let o = to_head(sub(pupils[e].unwrap().center, c), roll).map(|v| v / unit);
                offs[e] = Some(sub(o, reference.eye_offsets[e]));
            }
        }
        let mut agree = 1.0;
        if let (Some(a), Some(b)) = (offs[0], offs[1]) {
            let d = (a[0] - b[0]).hypot(a[1] - b[1]);
            out.quality.eye_disagreement = d;
            if d > 0.05 {
                // One eye is wrong; keep the one consistent with the recent past (or
                // the better-localised one).
                let drop = match track.last_eye_offset {
                    Some(l) => {
                        let da = (a[0] - l[0]).hypot(a[1] - l[1]);
                        let db = (b[0] - l[0]).hypot(b[1] - l[1]);
                        usize::from(da < db)
                    }
                    None => usize::from(pupils[0].unwrap().quality >= pupils[1].unwrap().quality),
                };
                offs[drop] = None;
                valid[drop] = false;
            } else {
                agree = (-0.5 * (d / 0.03).powi(2)).exp().max(0.3);
            }
        }
        out.quality.eye_valid = valid;
        let q = |e: usize| pupils[e].map_or(0.0, |p| p.quality);
        let eye_factor = match (valid[0], valid[1]) {
            (true, true) => 0.5 * (q(0) + q(1)),
            (true, false) => 0.6 * q(0),
            (false, true) => 0.6 * q(1),
            (false, false) => 0.0,
        };
        let anchor_factor = smoothstep(cfg.lost_ncc, cfg.good_ncc, anchor.ncc);
        let raw_conf = anchor_factor * eye_factor * agree;
        // NaN when e.g. `lost_ncc == good_ncc` is configured.
        let confidence = if blink || !raw_conf.is_finite() { 0.0 } else { raw_conf.clamp(0.0, 1.0) };
        out.quality.blink = blink;
        out.quality.confidence = confidence;

        // Online face-box relation for re-acquisition.
        if let Some(b) = face
            && anchor.ncc >= cfg.good_ncc
        {
            let bc = b.center();
            let off = [(c[0] - bc[0]) / b.w, (c[1] - bc[1]) / b.w];
            let ratio = track.pose.unit / b.w;
            // A box for another face or an absurd size would drag the relation away.
            if box_relation_plausible(off, ratio, reference.box_unit_ratio) {
                self.box_rel = Some(match self.box_rel {
                    Some((o, r)) => (
                        [o[0] + 0.2 * (off[0] - o[0]), o[1] + 0.2 * (off[1] - o[1])],
                        r + 0.2 * (ratio - r),
                    ),
                    None => (off, ratio),
                });
            }
        }

        let usable = !blink && (valid[0] || valid[1]);
        if usable {
            let n = (valid[0] as u8 + valid[1] as u8) as f32;
            let mean = offs
                .iter()
                .flatten()
                .fold([0.0f32; 2], |acc, o| [acc[0] + o[0] / n, acc[1] + o[1] / n]);
            track.last_eye_offset = Some(mean);
            let appearance = if cfg.appearance {
                appearance(frame, &reference, &track.pose, roll, unit)
            } else {
                Vec::new()
            };
            let head_position = [
                (c[0] / w - reference.anchor_pos[0]) / reference.unit,
                (c[1] / w - reference.anchor_pos[1]) / reference.unit,
            ];
            let log_scale = ((unit / w) / reference.unit).ln();
            let features = Features {
                eye_offset: mean,
                eye_offsets: offs,
                gaze_offset: compensate_head(mean, to_head(head_position, roll), log_scale, reference.unit),
                head_position,
                log_scale,
                roll: wrap_angle(roll - reference.roll),
                parallax,
                appearance,
            };
            let finite = features
                .gaze_offset
                .iter()
                .chain(&features.head_position)
                .chain(&features.parallax)
                .chain(&[features.log_scale, features.roll])
                .chain(&features.appearance)
                .all(|v| v.is_finite());
            if finite {
                out.observation = Some(Observation {
                    timestamp: out.timestamp,
                    reference_id: reference.id,
                    features,
                    quality: out.quality,
                });
            }
        }

        // Reference capture.
        if valid[0] && valid[1] && !blink && anchor.ncc >= cfg.lost_ncc {
            let (l, r) = (pupils[0].unwrap().center, pupils[1].unwrap().center);
            let pose = track.pose;
            if let Some((newref, new_pose)) = self.capture_step(frame, face, &pose, unit, [l, r]) {
                out.new_reference = (!newref.provisional).then(|| newref.clone());
                tracing::info!(provisional = newref.provisional, "head reference captured");
                self.install_reference(newref);
                if let Some(t) = self.track.as_mut() {
                    // The new anchor sits where the capture sampled it this frame.
                    t.pose = new_pose;
                    t.unit = unit;
                    t.relocate = false;
                    t.last_parallax = [0.0; 2];
                }
            }
        }
    }

    /// Adds one frame to the reference capture; returns the finished reference and
    /// the new anchor's pose in this frame.
    fn capture_step(
        &mut self,
        frame: &GrayImage,
        face: Option<FaceBox>,
        pose: &Pose,
        unit: f32,
        pupils: [[f32; 2]; 2],
    ) -> Option<(HeadReference, Pose)> {
        let target_frames = self.config.reference_frames.max(1);
        let cap = self.capture.as_mut()?;
        let roll = pose.roll;
        let w = frame.width as f32;
        let off = *cap.anchor_off.get_or_insert_with(|| {
            let mid = [0.5 * (pupils[0][0] + pupils[1][0]), 0.5 * (pupils[0][1] + pupils[1][1])];
            let anchor = add_scaled(mid, to_image(BRIDGE_TEMPLATE.offset, roll), unit);
            to_head(sub(anchor, pose.center), roll).map(|v| v / pose.unit)
        });
        let anchor = add_scaled(pose.center, to_image(off, roll), pose.unit);
        let apose = Pose {
            center: anchor,
            unit,
            roll,
        };
        cap.bridge.add(frame, &apose);
        let npose = Pose {
            center: add_scaled(anchor, to_image(nose_rel(), roll), unit),
            ..apose
        };
        cap.nose.add(frame, &npose);
        for e in 0..2 {
            let o = to_head(sub(pupils[e], anchor), roll);
            cap.eye_sum[e][0] += f64::from(o[0] / unit);
            cap.eye_sum[e][1] += f64::from(o[1] / unit);
        }
        cap.anchor_sum[0] += f64::from(anchor[0] / w);
        cap.anchor_sum[1] += f64::from(anchor[1] / w);
        cap.unit_sum += f64::from(unit / w);
        cap.roll_sum += f64::from(roll);
        if let Some(b) = face {
            let bc = b.center();
            let off = [(anchor[0] - bc[0]) / b.w, (anchor[1] - bc[1]) / b.w];
            let ratio = unit / b.w;
            if box_relation_plausible(off, ratio, self.config.face_box.ipd_ratio) {
                cap.box_off_sum[0] += f64::from(off[0]);
                cap.box_off_sum[1] += f64::from(off[1]);
                cap.box_ratio_sum += f64::from(ratio);
                cap.box_n += 1;
            }
        }
        cap.n += 1;
        cap.last_pose = apose;
        if cap.n < target_frames {
            return None;
        }
        let cap = self.capture.take()?;
        let n = f64::from(cap.n);
        let bridge = cap.bridge.finish()?;
        let nose = cap.nose.finish();
        let (box_offset, box_unit_ratio) = if cap.box_n > 0 {
            let k = f64::from(cap.box_n);
            (
                [(cap.box_off_sum[0] / k) as f32, (cap.box_off_sum[1] / k) as f32],
                (cap.box_ratio_sum / k) as f32,
            )
        } else {
            let prev = self.reference.as_ref();
            (
                prev.map_or([0.0, -0.1], |r| r.box_offset),
                prev.map_or(self.config.face_box.ipd_ratio, |r| r.box_unit_ratio),
            )
        };
        let mut reference = HeadReference {
            id: 0,
            frame_size: [frame.width, frame.height],
            bridge,
            nose,
            anchor_pos: [(cap.anchor_sum[0] / n) as f32, (cap.anchor_sum[1] / n) as f32],
            unit: (cap.unit_sum / n) as f32,
            roll: (cap.roll_sum / n) as f32,
            eye_offsets: [
                [(cap.eye_sum[0][0] / n) as f32, (cap.eye_sum[0][1] / n) as f32],
                [(cap.eye_sum[1][0] / n) as f32, (cap.eye_sum[1][1] / n) as f32],
            ],
            nose_offset: nose_rel(),
            box_offset,
            box_unit_ratio,
            provisional: cap.provisional,
        };
        reference.id = reference.compute_id();
        Some((reference, cap.last_pose))
    }

    fn update_gaze(&mut self, t: f64, out: &mut FrameOutput) {
        let Some(cal) = self.calibration.as_ref() else {
            return;
        };
        if let Some(obs) = out.observation.as_ref()
            && obs.reference_id == cal.reference.id
            && obs.quality.confidence > 0.05
        {
            let pred = cal.predict_adjusted(&obs.features, self.config.parallax_gain, self.config.max_parallax_shift);
            let finite = pred.pos.iter().chain(pred.cov_noise.iter().flatten()).chain(pred.cov_bias.iter().flatten()).all(|v| v.is_finite());
            if finite {
                let single = !(obs.quality.eye_valid[0] && obs.quality.eye_valid[1]);
                let k = 1.0 / f64::from(obs.quality.confidence.max(0.05)) * if single { 2.0 } else { 1.0 };
                let r = pred.cov_noise.map(|row| row.map(|v| v * k));
                self.filter.update(t, pred.pos, r);
                out.debug.raw_gaze = Some([pred.pos[0] as f32, pred.pos[1] as f32]);
                let conf = (obs.quality.confidence / (1.0 + 0.5 * (pred.extrapolation as f32 - 1.0))).clamp(0.0, 1.0);
                self.last_meas = Some((t, conf, pred.cov_bias));
                if let Some((x, p)) = self.filter.estimate() {
                    out.gaze = estimate(x, p, pred.cov_bias, conf, t);
                }
                return;
            }
        }
        if let Some((t0, c0, bias)) = self.last_meas
            && t - t0 <= f64::from(self.config.max_coast_seconds)
            && let Some((x, p)) = self.filter.predict(t)
        {
            let age = (t - t0).max(0.0) as f32;
            let conf = (c0 * (-age / 0.2).exp()).clamp(0.0, 1.0);
            out.gaze = estimate(x, p, bias, conf, t);
        }
    }
}

/// Final gaze estimate; `None` unless every number is finite and the covariance is
/// positive definite (nothing non-finite may reach the renderer).
fn estimate(x: [f64; 2], p: [[f64; 2]; 2], bias: [[f64; 2]; 2], confidence: f32, t: f64) -> Option<GazeEstimate> {
    let c = |i: usize, j: usize| (p[i][j] + bias[i][j]) as f32;
    let cov = [[c(0, 0), 0.5 * (c(0, 1) + c(1, 0))], [0.5 * (c(0, 1) + c(1, 0)), c(1, 1)]];
    let ok = x.iter().all(|v| v.is_finite())
        && cov.iter().flatten().all(|v| v.is_finite())
        && cov[0][0] > 0.0
        && cov[1][1] > 0.0
        && cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0] > 0.0
        && confidence.is_finite()
        && t.is_finite();
    ok.then(|| GazeEstimate {
        pos: [x[0].clamp(-0.5, 1.5) as f32, x[1].clamp(-0.5, 1.5) as f32],
        cov,
        confidence: confidence.clamp(0.0, 1.0),
        timestamp: t,
    })
}

/// WebGazer-style appearance: each eye patch around its reference position, resampled
/// in the head frame to 10x6 and normalised to zero mean / unit variance.
fn appearance(frame: &GrayImage, reference: &HeadReference, pose: &Pose, roll: f32, unit: f32) -> Vec<f32> {
    let (aw, ah) = APPEARANCE_SIZE;
    let spacing = 2.0 * APPEARANCE_HALF[0] / aw as f32 * unit;
    let mut out = Vec::with_capacity(2 * APPEARANCE_PER_EYE);
    for e in 0..2 {
        let c = add_scaled(pose.center, to_image(reference.eye_offsets[e], roll), unit);
        let grid = Grid::centered(c, spacing, roll, aw, ah);
        let mut p = resample(frame, &grid, supersample_for(spacing));
        normalize_unit(&mut p.data);
        let s = (APPEARANCE_PER_EYE as f32).sqrt();
        out.extend(p.data.iter().map(|v| v * s));
    }
    out
}
