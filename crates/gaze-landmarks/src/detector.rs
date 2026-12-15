//! [`LandmarkDetector`]: crop → Windows ML → mesh → eyes, iris, head pose.

use std::path::Path;
use std::time::{Duration, Instant};

use gaze_types::FaceBox;

use crate::error::LandmarkError;
use crate::frame::{Frame, sample_crop_nchw_with_taps};
use crate::geometry::{RotatedRect, rect_from_face_box, rect_from_points};
use crate::iris::{EyeOutline, IrisFinder};
use crate::mesh::{
    CHIN, EyeIndices, FOREHEAD, HeadPose, LEFT_CHEEK, LEFT_EYE, MESH_POINTS, NOSE_BRIDGE, NOSE_TIP, RIGHT_CHEEK, RIGHT_EYE,
    decode_mesh, head_pose,
};
use crate::winml::{ActiveDevice, DevicePreference, Session};

/// Model input side (pixels).
pub const INPUT_SIZE: usize = 192;
const INPUT_NAME: &str = "image";
const INPUT_SHAPE: [i64; 4] = [1, 3, INPUT_SIZE as i64, INPUT_SIZE as i64];
const OUT_SCORES: (&str, &[i64]) = ("scores", &[1]);
const OUT_LANDMARKS: (&str, &[i64]) = ("landmarks", &[1, MESH_POINTS as i64, 3]);

/// Tuning for [`LandmarkDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectorOptions {
    /// Device choice (default [`DevicePreference::Auto`] = CPU first).
    pub device: DevicePreference,
    /// ONNX Runtime intra-op threads for the CPU device (0 = runtime default). Default 1:
    /// the model is small and a single non-spinning thread leaves the game's cores alone.
    pub cpu_threads: u32,
    /// Face-presence score (sigmoid output of the model) below which the result is discarded
    /// and tracking is dropped. Default 0.5.
    pub presence_threshold: f32,
    /// Crop the next frame from the previous frame's landmarks (MediaPipe's tracking mode)
    /// instead of from the detector box. Default `true`.
    pub tracking: bool,
    /// When a face is (re)acquired from a detector box, run the model a second time on the crop
    /// derived from the first pass's landmarks, so the very first result already sees the crop
    /// the model was trained on (costs one extra inference per acquisition). Default `true`.
    pub refine_on_acquire: bool,
    /// Landmarks bounding box → crop scale (MediaPipe: 1.5).
    pub roi_scale: f32,
    /// Windows face box → crop: side = `face_box_scale * max(w, h)`.
    pub face_box_scale: f32,
    /// Windows face box → crop: centre shifted down by this fraction of the box height.
    pub face_box_center_dy: f32,
    /// While tracking, a detector box whose centre is farther than this fraction of the crop
    /// size from the crop centre means tracking has latched onto the wrong thing: re-acquire.
    pub max_box_disagreement: f32,
    /// Fit the iris inside each eye outline. Default `true`.
    pub iris: bool,
    /// Most bilinear taps per axis when area-filtering the 192 x 192 crop (see
    /// [`crate::sample_crop_nchw_with_taps`]). The crop costs `taps²` samples per pixel: a 1080p
    /// face crop wants 4, a close-up 8. Default 3, which costs 1080p about what 720p costs with
    /// landmark and gaze accuracy unchanged on the dense recordings.
    pub max_crop_taps: u32,
}

impl Default for DetectorOptions {
    fn default() -> Self {
        Self {
            device: DevicePreference::Auto,
            cpu_threads: 1,
            presence_threshold: 0.5,
            tracking: true,
            refine_on_acquire: true,
            roi_scale: 1.5,
            // Measured on the recorded sessions: the landmark-derived crop is 1.17-1.18 x the
            // Windows box's long side and centred 0.064-0.075 box heights below its centre.
            face_box_scale: 1.18,
            face_box_center_dy: 0.07,
            max_box_disagreement: 0.35,
            iris: true,
            max_crop_taps: 3,
        }
    }
}

/// One eye, image index coordinates (see the crate docs for conventions).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EyeLandmarks {
    /// Outer (temporal) corner.
    pub outer_corner: [f32; 2],
    /// Inner (nasal) corner.
    pub inner_corner: [f32; 2],
    /// Upper lid margin, outer to inner (7 points).
    pub upper_lid: [[f32; 2]; 7],
    /// Lower lid margin, outer to inner (7 points).
    pub lower_lid: [[f32; 2]; 7],
    /// Iris centre (fitted inside the lid outline; see [`crate::iris`]).
    pub iris_center: [f32; 2],
    /// Iris radius, pixels.
    pub iris_radius: f32,
    /// 0..=1 quality of the iris fit: iris/sclera contrast × visible part of the disc ×
    /// foreshortening (falls to 0 for the far eye of a strongly turned head); 0 when the eye is
    /// closed. Weight or drop the eye below ~0.3.
    pub iris_confidence: f32,
    /// Fraction of the fitted iris disc inside the lid opening (0..=1; 0 when the eye is closed
    /// or no iris fit ran).
    pub iris_visible: f32,
    /// Mean lid gap at the three central lid points divided by the eye width.
    pub openness: f32,
}

impl EyeLandmarks {
    /// Corner-to-corner distance in pixels.
    pub fn width(&self) -> f32 {
        let d = [self.inner_corner[0] - self.outer_corner[0], self.inner_corner[1] - self.outer_corner[1]];
        d[0].hypot(d[1])
    }

    /// Iris centre relative to the midpoint of the corners, in eye widths, in the frame of the
    /// corner line: `[along, across]` where `along` points towards image right along the corner
    /// line and `across` points towards image down perpendicular to it. Head roll, scale and
    /// translation cancel out; this is the primary gaze feature.
    pub fn iris_offset(&self) -> [f32; 2] {
        let mut a = [self.inner_corner[0] - self.outer_corner[0], self.inner_corner[1] - self.outer_corner[1]];
        if a[0] < 0.0 {
            a = [-a[0], -a[1]];
        }
        let w = a[0].hypot(a[1]).max(1e-6);
        let a = [a[0] / w, a[1] / w];
        let n = [-a[1], a[0]];
        let m = [
            (self.inner_corner[0] + self.outer_corner[0]) * 0.5,
            (self.inner_corner[1] + self.outer_corner[1]) * 0.5,
        ];
        let d = [self.iris_center[0] - m[0], self.iris_center[1] - m[1]];
        [(d[0] * a[0] + d[1] * a[1]) / w, (d[0] * n[0] + d[1] * n[1]) / w]
    }
}

/// Rigid (expression-insensitive) points for head pose, image index coordinates; the third
/// component is the model's relative depth in pixels (smaller = closer to the camera).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RigidPoints {
    /// Nose tip.
    pub nose_tip: [f32; 3],
    /// Nose bridge between the eyes.
    pub nose_bridge: [f32; 3],
    /// Forehead centre (top of the face oval).
    pub forehead: [f32; 3],
    /// Chin.
    pub chin: [f32; 3],
    /// Subject's right face edge.
    pub right_cheek: [f32; 3],
    /// Subject's left face edge.
    pub left_cheek: [f32; 3],
}

/// How the crop for a result was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CropSource {
    /// From the previous frame's landmarks (tracking).
    #[default]
    Tracking,
    /// From the face detector box (acquisition), refined once if `refine_on_acquire`.
    FaceBox,
}

/// Wall-clock cost of the last [`LandmarkDetector::detect`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StageTimes {
    /// Cropping and normalising into the input tensor (all passes).
    pub crop: Duration,
    /// `LearningModelSession::Evaluate` plus reading the outputs (all passes).
    pub inference: Duration,
    /// Mesh decoding, iris fitting, head pose.
    pub post: Duration,
    /// Model passes run (0 = nothing to crop from, 1 normally, 2-3 on acquisition / recovery).
    pub passes: u32,
}

/// Landmarks for one face, full-frame image index coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceLandmarks {
    /// Face-presence score from the model, 0..=1.
    pub presence: f32,
    /// The crop the landmarks were computed on.
    pub roi: RotatedRect,
    /// How that crop was chosen.
    pub source: CropSource,
    /// Subject's right eye (image left).
    pub right_eye: EyeLandmarks,
    /// Subject's left eye (image right).
    pub left_eye: EyeLandmarks,
    /// Rigid points for head pose.
    pub rigid: RigidPoints,
    /// Head pose derived from the mesh.
    pub pose: HeadPose,
    /// All 468 mesh points `[x, y, z]` (z: relative depth in pixels).
    pub mesh: [[f32; 3]; MESH_POINTS],
}

impl Default for FaceLandmarks {
    fn default() -> Self {
        Self {
            presence: 0.0,
            roi: RotatedRect { cx: 0.0, cy: 0.0, size: 0.0, angle: 0.0 },
            source: CropSource::default(),
            right_eye: EyeLandmarks::default(),
            left_eye: EyeLandmarks::default(),
            rigid: RigidPoints::default(),
            pose: HeadPose::default(),
            mesh: [[0.0; 3]; MESH_POINTS],
        }
    }
}

/// Face-mesh landmark detector on the in-box Windows ML runtime.
///
/// Create once ([`LandmarkDetector::new`]); call [`LandmarkDetector::detect`] per frame from one
/// worker thread. Steady-state calls allocate nothing on the Rust side (the crop is written
/// straight into the bound input tensor, outputs are read in place from pre-bound tensors);
/// Windows ML itself creates a small evaluation-result object and a memory-buffer reference per
/// call, which the API does not let us avoid.
///
/// Thread safety: `LandmarkDetector` is `Send` and `Sync` (all Windows ML objects are agile and
/// the detector holds a `CoIncrementMTAUsage` cookie, so any thread works, whatever its COM
/// apartment); every method that runs the model takes `&mut self`, so use it from one thread at
/// a time.
pub struct LandmarkDetector {
    session: Session,
    options: DetectorOptions,
    result: Box<FaceLandmarks>,
    track: Option<RotatedRect>,
    last_presence: f32,
    iris: IrisFinder,
    timing: StageTimes,
}

impl std::fmt::Debug for LandmarkDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LandmarkDetector")
            .field("device", &self.session.device())
            .field("options", &self.options)
            .field("tracking", &self.track.is_some())
            .finish_non_exhaustive()
    }
}

impl LandmarkDetector {
    /// Loads the prepared model (`*.winml.onnx`, see `models/README.md`) on the preferred device
    /// with default options.
    pub fn new(model_path: &Path, device: DevicePreference) -> Result<Self, LandmarkError> {
        Self::with_options(model_path, DetectorOptions { device, ..DetectorOptions::default() })
    }

    /// Loads the model with explicit options.
    pub fn with_options(model_path: &Path, options: DetectorOptions) -> Result<Self, LandmarkError> {
        let session = Session::open(
            model_path,
            options.device,
            options.cpu_threads,
            (INPUT_NAME, &INPUT_SHAPE),
            &[OUT_SCORES, OUT_LANDMARKS],
        )?;
        Ok(Self {
            session,
            options,
            result: Box::default(),
            track: None,
            last_presence: 0.0,
            iris: IrisFinder::new(),
            timing: StageTimes::default(),
        })
    }

    /// The device the session runs on.
    pub fn device(&self) -> ActiveDevice {
        self.session.device()
    }

    /// Options in use.
    pub fn options(&self) -> &DetectorOptions {
        &self.options
    }

    /// Forgets the tracked face; the next call crops from the face box.
    pub fn reset(&mut self) {
        self.track = None;
    }

    /// `true` while the next frame will be cropped from the previous landmarks.
    pub fn is_tracking(&self) -> bool {
        self.track.is_some()
    }

    /// Presence score of the last model pass (also when it was below the threshold).
    pub fn last_presence(&self) -> f32 {
        self.last_presence
    }

    /// Timing of the last [`Self::detect`] call.
    pub fn last_timing(&self) -> StageTimes {
        self.timing
    }

    /// Runs the model on one frame.
    ///
    /// `face` is the latest Windows face-detector box (it may be from an earlier frame, or
    /// `None`): it is used to acquire the face and as a fallback when tracking loses it. While
    /// tracking, the crop comes from the previous landmarks and the box is only used as a sanity
    /// check. Returns `Ok(None)` when there is nothing to crop from or the model reports no face.
    pub fn detect<'a>(&mut self, frame: impl Into<Frame<'a>>, face: Option<FaceBox>) -> Result<Option<&FaceLandmarks>, LandmarkError> {
        let frame = frame.into();
        frame.validate().map_err(LandmarkError::InvalidFrame)?;
        self.timing = StageTimes::default();
        let face = face.filter(|b| [b.x, b.y, b.w, b.h].iter().all(|v| v.is_finite()) && b.w > 4.0 && b.h > 4.0);
        let box_rect = face.map(|b| rect_from_face_box(&b, self.options.face_box_scale, self.options.face_box_center_dy));

        // Drop a track the detector box clearly disagrees with.
        if let (Some(t), Some(b)) = (self.track, box_rect) {
            let d = (t.cx - b.cx).hypot(t.cy - b.cy);
            if d > self.options.max_box_disagreement * t.size {
                self.track = None;
            }
        }

        let mut source = CropSource::Tracking;
        let mut rect = match (self.options.tracking.then_some(self.track).flatten(), box_rect) {
            (Some(t), _) => t,
            (None, Some(b)) => {
                source = CropSource::FaceBox;
                b
            }
            (None, None) => return Ok(None),
        };
        let mut ok = self.run(&frame, &rect)?;
        if !ok && source == CropSource::Tracking {
            self.track = None;
            if let Some(b) = box_rect {
                source = CropSource::FaceBox;
                rect = b;
                ok = self.run(&frame, &rect)?;
            }
        }
        if ok
            && source == CropSource::FaceBox
            && self.options.refine_on_acquire
            && let Some(r) = self.roi_from_mesh()
        {
            if self.run(&frame, &r)? {
                rect = r;
            } else {
                // Refined crop lost the face: go back to the first-pass result.
                ok = self.run(&frame, &rect)?;
            }
        }
        if !ok {
            self.track = None;
            return Ok(None);
        }

        let t = Instant::now();
        self.result.presence = self.last_presence;
        self.result.roi = rect;
        self.result.source = source;
        self.finish(&frame);
        self.track = if self.options.tracking { self.roi_from_mesh() } else { None };
        self.timing.post += t.elapsed();
        Ok(Some(&self.result))
    }

    /// One model pass on `rect`; decodes the mesh into `self.result.mesh`. Returns whether the
    /// face is present.
    fn run(&mut self, frame: &Frame<'_>, rect: &RotatedRect) -> Result<bool, LandmarkError> {
        if !rect.is_valid() {
            return Ok(false);
        }
        let t0 = Instant::now();
        let taps = self.options.max_crop_taps.max(1) as usize;
        self.session.write_input(|buf| sample_crop_nchw_with_taps(frame, rect, INPUT_SIZE, taps, buf))?;
        let t1 = Instant::now();
        self.session.evaluate()?;
        let presence = self.session.read_output(0, |s| s[0])?;
        let mesh = &mut self.result.mesh;
        let decoded = self.session.read_output(1, |s| decode_mesh(s, rect, mesh))?;
        let t2 = Instant::now();
        self.timing.crop += t1 - t0;
        self.timing.inference += t2 - t1;
        self.timing.passes += 1;
        self.last_presence = if presence.is_finite() { presence } else { 0.0 };
        Ok(decoded && self.last_presence >= self.options.presence_threshold)
    }

    fn roi_from_mesh(&self) -> Option<RotatedRect> {
        let m = &self.result.mesh;
        let p = |i: usize| [m[i][0], m[i][1]];
        rect_from_points(m.iter().map(|q| [q[0], q[1]]), p(RIGHT_EYE.outer), p(LEFT_EYE.outer), self.options.roi_scale)
    }

    /// Fills the eye, rigid-point and pose fields from the decoded mesh.
    fn finish(&mut self, frame: &Frame<'_>) {
        let pose = head_pose(&self.result.mesh);
        let across = [pose.roll.cos(), pose.roll.sin()];
        let mut right = self.eye(frame, &RIGHT_EYE, across);
        let mut left = self.eye(frame, &LEFT_EYE, across);
        // With the head turned, the far eye is foreshortened, partly hidden by the nose, and its
        // outline is the least reliable part of the mesh: scale its confidence down from a width
        // ratio of 0.8 (full) to 0.5 (zero).
        let wmax = right.width().max(left.width()).max(1e-3);
        for e in [&mut right, &mut left] {
            e.iris_confidence *= ((e.width() / wmax - 0.5) / 0.3).clamp(0.0, 1.0);
        }
        let m = &self.result.mesh;
        self.result.rigid = RigidPoints {
            nose_tip: m[NOSE_TIP],
            nose_bridge: m[NOSE_BRIDGE],
            forehead: m[FOREHEAD],
            chin: m[CHIN],
            right_cheek: m[RIGHT_CHEEK],
            left_cheek: m[LEFT_CHEEK],
        };
        self.result.pose = pose;
        self.result.right_eye = right;
        self.result.left_eye = left;
    }

    fn eye(&mut self, frame: &Frame<'_>, idx: &EyeIndices, across: [f32; 2]) -> EyeLandmarks {
        let m = &self.result.mesh;
        let p = |i: usize| [m[i][0], m[i][1]];
        let mut e = EyeLandmarks {
            outer_corner: p(idx.outer),
            inner_corner: p(idx.inner),
            upper_lid: idx.upper.map(p),
            lower_lid: idx.lower.map(p),
            ..EyeLandmarks::default()
        };
        let w = e.width().max(1e-3);
        e.openness = (2..5)
            .map(|k| (e.upper_lid[k][0] - e.lower_lid[k][0]).hypot(e.upper_lid[k][1] - e.lower_lid[k][1]))
            .sum::<f32>()
            / (3.0 * w);
        // Default iris: centre of the opening.
        let c = (0..7).fold([0.0f32; 2], |a, k| {
            [a[0] + (e.upper_lid[k][0] + e.lower_lid[k][0]) / 14.0, a[1] + (e.upper_lid[k][1] + e.lower_lid[k][1]) / 14.0]
        });
        e.iris_center = c;
        e.iris_radius = 0.21 * w;
        if self.options.iris {
            let outline = EyeOutline {
                outer: e.outer_corner,
                inner: e.inner_corner,
                upper: &e.upper_lid,
                lower: &e.lower_lid,
                across,
            };
            if let Some(fit) = self.iris.find(frame, &outline) {
                e.iris_center = fit.center;
                e.iris_radius = fit.radius;
                e.iris_confidence = fit.confidence;
                e.iris_visible = fit.visible;
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iris_offset_frame() {
        let mut e = EyeLandmarks { outer_corner: [0.0, 0.0], inner_corner: [40.0, 0.0], iris_center: [24.0, 4.0], ..Default::default() };
        assert_eq!(e.iris_offset(), [0.1, 0.1]);
        // Same eye with the corners swapped (left eye) gives the same image-frame offset.
        std::mem::swap(&mut e.outer_corner, &mut e.inner_corner);
        assert_eq!(e.iris_offset(), [0.1, 0.1]);
        // Rolled 90 degrees clockwise (corner line pointing down): along = image down.
        let e = EyeLandmarks { outer_corner: [0.0, 0.0], inner_corner: [0.0, 40.0], iris_center: [0.0, 24.0], ..Default::default() };
        let o = e.iris_offset();
        assert!((o[0] - 0.1).abs() < 1e-6 && o[1].abs() < 1e-6, "{o:?}");
        assert_eq!(e.width(), 40.0);
    }

    #[test]
    fn detector_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LandmarkDetector>();
    }
}
