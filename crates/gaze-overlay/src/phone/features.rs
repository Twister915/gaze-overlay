//! What the iPhone calibration uses from a FRAME: the eyes' gaze direction, the look-at
//! direction and the head pose in the phone's camera space, and the eye blendshapes.
//!
//! Everything is a component of a vector, never an angle: if the phone reports its camera
//! space with other signs than the specification assumes (for example the face at negative z,
//! section 15.6 of `docs/phone-protocol.md`), a component only changes sign, which a linear
//! calibration absorbs exactly. An angle such as `atan2(x, z)` would jump by a full turn
//! instead.

use gaze_phone::body::{BLENDSHAPE_NAMES, Face, Frame};
use gaze_phone::geometry::{self, Mat4};

/// The eye blendshapes used as inputs, in this order.
pub const EYE_SHAPES: [&str; 8] = [
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
];

/// A sample whose larger eye-blink coefficient is above this is a blink.
pub const BLINK_LIMIT: f32 = 0.5;

/// One FRAME's measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhoneSample {
    /// Capture time on the app's clock (seconds).
    pub t: f64,
    /// Mean of the two eyes' gaze directions (their +z axes), camera space, unit length.
    pub eye_dir: [f32; 3],
    /// From the point between the eyes towards `lookAtPoint`, camera space, unit length.
    pub look_dir: [f32; 3],
    /// Face anchor position, camera space, metres.
    pub head_pos: [f32; 3],
    /// Face anchor +z axis (out of the face), camera space.
    pub head_fwd: [f32; 3],
    /// [`EYE_SHAPES`] coefficients.
    pub eye_shapes: [f32; 8],
    /// The larger of `eyeBlinkLeft` and `eyeBlinkRight`.
    pub blink: f32,
    /// `ARFaceAnchor.isTracked`.
    pub tracked: bool,
    /// Gravity in camera space (g), when the phone sent it.
    pub gravity: Option<[f32; 3]>,
}

fn norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn unit(v: [f32; 3]) -> Option<[f32; 3]> {
    let n = norm(v);
    (n.is_finite() && n > 1e-6).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

fn axis_z(m: &Mat4) -> [f32; 3] {
    geometry::transform_direction(m, [0.0, 0.0, 1.0])
}

fn shape(face: &Face, name: &str) -> f32 {
    BLENDSHAPE_NAMES.iter().position(|n| *n == name).map_or(0.0, |i| face.blendshapes[i])
}

impl PhoneSample {
    /// The sample of a FRAME captured at `t`; `None` without a face or with numbers that make
    /// no sense (zero-length axes).
    pub fn from_frame(frame: &Frame, t: f64) -> Option<Self> {
        let face = frame.face.as_ref()?;
        let left = face.left_eye_in_camera();
        let right = face.right_eye_in_camera();
        let (l, r) = (unit(axis_z(&left))?, unit(axis_z(&right))?);
        let eye_dir = unit([l[0] + r[0], l[1] + r[1], l[2] + r[2]])?;
        let (lc, rc) = (geometry::translation(&left), geometry::translation(&right));
        let mid = [(lc[0] + rc[0]) / 2.0, (lc[1] + rc[1]) / 2.0, (lc[2] + rc[2]) / 2.0];
        let look = face.look_at_in_camera();
        let look_dir = unit([look[0] - mid[0], look[1] - mid[1], look[2] - mid[2]])?;
        let mut eye_shapes = [0.0; 8];
        for (v, name) in eye_shapes.iter_mut().zip(EYE_SHAPES) {
            *v = shape(face, name);
        }
        let s = Self {
            t,
            eye_dir,
            look_dir,
            head_pos: geometry::translation(&face.pose),
            head_fwd: unit(axis_z(&face.pose))?,
            eye_shapes,
            blink: shape(face, "eyeBlinkLeft").max(shape(face, "eyeBlinkRight")),
            tracked: frame.state.face_tracked,
            gravity: frame.gravity,
        };
        s.finite().then_some(s)
    }

    fn finite(&self) -> bool {
        self.eye_dir
            .iter()
            .chain(&self.look_dir)
            .chain(&self.head_pos)
            .chain(&self.head_fwd)
            .chain(&self.eye_shapes)
            .chain(std::iter::once(&self.blink))
            .all(|v| v.is_finite())
    }

    /// Fit for gaze: tracked, eyes open, distance plausible (any sign of z).
    pub fn usable(&self) -> bool {
        let d = norm(self.head_pos);
        self.tracked && self.blink < BLINK_LIMIT && (0.1..=2.0).contains(&d)
    }
}

/// The inputs a calibration may use, simplest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureSet {
    /// The eyes' gaze direction.
    Eyes,
    /// Gaze direction and head pose (position and facing).
    EyesHead,
    /// Look-at direction and head pose.
    LookHead,
    /// Gaze direction, head pose and the eye blendshapes.
    EyesHeadShapes,
    /// Everything.
    All,
}

impl FeatureSet {
    /// Every set, simplest first (the selection's order of preference).
    pub const ALL: [FeatureSet; 5] = [Self::Eyes, Self::EyesHead, Self::LookHead, Self::EyesHeadShapes, Self::All];

    /// For the log.
    pub fn name(self) -> &'static str {
        match self {
            Self::Eyes => "eyes",
            Self::EyesHead => "eyes+head",
            Self::LookHead => "look-at+head",
            Self::EyesHeadShapes => "eyes+head+blendshapes",
            Self::All => "all",
        }
    }

    /// File code.
    pub fn code(self) -> u8 {
        match self {
            Self::Eyes => 1,
            Self::EyesHead => 2,
            Self::LookHead => 3,
            Self::EyesHeadShapes => 4,
            Self::All => 5,
        }
    }

    /// From a file code.
    pub fn from_code(c: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.code() == c)
    }

    /// Number of inputs.
    pub fn dim(self) -> usize {
        match self {
            Self::Eyes => 3,
            Self::EyesHead | Self::LookHead => 9,
            Self::EyesHeadShapes => 17,
            Self::All => 20,
        }
    }

    /// Appends the inputs of `s`.
    pub fn write(self, s: &PhoneSample, out: &mut Vec<f64>) {
        let mut put = |v: &[f32]| out.extend(v.iter().map(|x| f64::from(*x)));
        match self {
            Self::Eyes => put(&s.eye_dir),
            Self::EyesHead => {
                put(&s.eye_dir);
                put(&s.head_pos);
                put(&s.head_fwd);
            }
            Self::LookHead => {
                put(&s.look_dir);
                put(&s.head_pos);
                put(&s.head_fwd);
            }
            Self::EyesHeadShapes => {
                put(&s.eye_dir);
                put(&s.head_pos);
                put(&s.head_fwd);
                put(&s.eye_shapes);
            }
            Self::All => {
                put(&s.eye_dir);
                put(&s.look_dir);
                put(&s.head_pos);
                put(&s.head_fwd);
                put(&s.eye_shapes);
            }
        }
    }

    /// Smallest standardisation scale per input (directions and blendshapes 1e-3, metres
    /// 1 mm), so that an input that barely varies is not blown up.
    pub fn floors(self) -> Vec<f64> {
        vec![1e-3; self.dim()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaze_phone::body::{CameraTracking, FrameState, PhoneClock, TrackingReason};
    use gaze_phone::sim::{Gaze, ZSign, sim_camera, synthetic_face};

    pub(crate) fn frame(face: Option<Face>) -> Frame {
        Frame {
            clock: PhoneClock { send_ns: 1, echo_pc_ns: 0, echo_hold_ns: 0 },
            state: FrameState { capture_ns: 1, face_tracked: face.is_some(), camera_tracking: CameraTracking::NORMAL, tracking_reason: TrackingReason::NONE },
            face,
            camera: sim_camera(),
            light: None,
            gravity: Some([0.0, -1.0, 0.0]),
        }
    }

    #[test]
    fn samples_from_both_signs_differ_only_by_signs() {
        let g = Gaze { head: [0.01, 0.12, 0.55], yaw: 0.05, pitch: 0.1, target: [0.1, 0.2, 0.0], blink: 0.0 };
        let p = PhoneSample::from_frame(&frame(Some(synthetic_face(&g, ZSign::Positive))), 1.0).unwrap();
        let n = PhoneSample::from_frame(&frame(Some(synthetic_face(&g, ZSign::Negative))), 1.0).unwrap();
        assert!(p.usable() && n.usable(), "a face at negative z is not rejected");
        for (a, b) in [(p.eye_dir, n.eye_dir), (p.look_dir, n.look_dir), (p.head_pos, n.head_pos), (p.head_fwd, n.head_fwd)] {
            assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] + b[1]).abs() < 1e-5 && (a[2] + b[2]).abs() < 1e-5, "{a:?} {b:?}");
        }
        assert_eq!(p.eye_shapes, n.eye_shapes);
        // Gaze roughly towards the target.
        let want = {
            let d = [g.target[0] - g.head[0], g.target[1] - g.head[1], g.target[2] - g.head[2]];
            let l = norm(d);
            [d[0] / l, d[1] / l, d[2] / l]
        };
        assert!(p.eye_dir.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.08), "{:?} {want:?}", p.eye_dir);
        // No face, a blink: not usable.
        assert!(PhoneSample::from_frame(&frame(None), 1.0).is_none());
        let b = PhoneSample::from_frame(&frame(Some(synthetic_face(&Gaze { blink: 0.9, ..g }, ZSign::Positive))), 1.0).unwrap();
        assert!(!b.usable());
    }
}
