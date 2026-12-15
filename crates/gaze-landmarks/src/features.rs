//! Gaze features from one frame's landmarks, and the feature sets a calibration chooses from.
//!
//! Eye features are measured in each eye's own corner frame (see
//! [`EyeLandmarks::iris_offset`]): `along` = towards image right on the corner line, `across` =
//! perpendicular, towards image down; lengths in eye widths (corner to corner). Head roll, scale
//! and translation cancel out of them. Index 0 is the subject's right eye, which is the
//! image-left eye in an unmirrored webcam frame (gaze-core uses the same image-left-first order).

use crate::detector::{EyeLandmarks, FaceLandmarks};

/// Per-eye values that take part in eye imputation: iris along, iris across, openness, upper
/// lid, lower lid, iris visible fraction.
pub(crate) const EYE_VALUES: usize = 6;

/// One eye's features.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EyeFeatures {
    /// Iris centre relative to the corner midpoint `[along, across]`, eye widths.
    pub iris: [f32; 2],
    /// Lid gap at the centre of the eye / eye width.
    pub openness: f32,
    /// Centre of the upper lid margin (mesh points), `across` offset from the corner midpoint,
    /// eye widths (negative = above the corner line). The upper lid follows vertical gaze.
    pub upper_lid: f32,
    /// Centre of the lower lid margin, same convention.
    pub lower_lid: f32,
    /// Fraction of the fitted iris disc inside the lid opening.
    pub iris_visible: f32,
    /// Corner-to-corner width, pixels.
    pub width: f32,
    /// Angle of the corner line (outer to inner, oriented towards image right) in the image,
    /// radians, image y down. Rotates the [along, across] offsets into the image frame.
    pub tilt: f32,
    /// 0..=1 measurement confidence of this eye (iris fit × openness, set by the tracker).
    pub confidence: f32,
    /// Whether this eye is used (confident, open, finite). An invalid eye is imputed from the
    /// other one with the calibration's mean left-right difference.
    pub valid: bool,
}

impl EyeFeatures {
    /// Features of one eye; `valid` is false and `confidence` is the raw iris-fit confidence
    /// until the tracker decides.
    pub fn from_eye(e: &EyeLandmarks) -> Self {
        let mut a = [e.inner_corner[0] - e.outer_corner[0], e.inner_corner[1] - e.outer_corner[1]];
        if a[0] < 0.0 {
            a = [-a[0], -a[1]];
        }
        let w = a[0].hypot(a[1]);
        let ws = w.max(1e-6);
        let n = [-a[1] / ws, a[0] / ws];
        let m = [(e.inner_corner[0] + e.outer_corner[0]) * 0.5, (e.inner_corner[1] + e.outer_corner[1]) * 0.5];
        let across = |pts: &[[f32; 2]; 7]| {
            let c = (2..5).fold([0.0f32; 2], |s, k| [s[0] + pts[k][0] / 3.0, s[1] + pts[k][1] / 3.0]);
            ((c[0] - m[0]) * n[0] + (c[1] - m[1]) * n[1]) / ws
        };
        Self {
            iris: e.iris_offset(),
            openness: e.openness,
            upper_lid: across(&e.upper_lid),
            lower_lid: across(&e.lower_lid),
            iris_visible: e.iris_visible,
            width: w,
            tilt: a[1].atan2(a[0]),
            confidence: e.iris_confidence,
            valid: false,
        }
    }

    pub(crate) fn values(&self) -> [f64; EYE_VALUES] {
        [
            f64::from(self.iris[0]),
            f64::from(self.iris[1]),
            f64::from(self.openness),
            f64::from(self.upper_lid),
            f64::from(self.lower_lid),
            f64::from(self.iris_visible),
        ]
    }

    /// All numbers finite.
    pub fn is_finite(&self) -> bool {
        self.values().iter().all(|v| v.is_finite()) && self.width.is_finite() && self.tilt.is_finite() && self.confidence.is_finite()
    }
}

/// Everything one frame offers to the gaze mapping.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LandmarkFeatures {
    /// `[subject's right (image left), subject's left (image right)]`.
    pub eyes: [EyeFeatures; 2],
    /// Head yaw, radians (see [`crate::HeadPose::yaw`]; positive = turned to the subject's left).
    pub yaw: f32,
    /// Head pitch, radians (see [`crate::HeadPose::pitch`]; positive = nodded down).
    pub pitch: f32,
    /// Head roll, radians.
    pub roll: f32,
    /// Centroid of the four eye corners, in frame widths / heights.
    pub head_position: [f32; 2],
    /// `ln(outer-corner distance / frame width)`: grows as the head comes closer.
    pub log_scale: f32,
}

impl LandmarkFeatures {
    /// Features of one detection in a frame of `frame_size` pixels. Eye validity and confidence
    /// are left to the tracker.
    pub fn from_landmarks(l: &FaceLandmarks, frame_size: [u32; 2]) -> Self {
        let (fw, fh) = (frame_size[0].max(1) as f32, frame_size[1].max(1) as f32);
        let corners = [l.right_eye.outer_corner, l.right_eye.inner_corner, l.left_eye.outer_corner, l.left_eye.inner_corner];
        let c = corners.iter().fold([0.0f32; 2], |s, p| [s[0] + p[0] / 4.0, s[1] + p[1] / 4.0]);
        Self {
            eyes: [EyeFeatures::from_eye(&l.right_eye), EyeFeatures::from_eye(&l.left_eye)],
            yaw: l.pose.yaw,
            pitch: l.pose.pitch,
            roll: l.pose.roll,
            head_position: [c[0] / fw, c[1] / fh],
            log_scale: (l.pose.eye_span.max(1e-3) / fw).ln(),
        }
    }

    /// All numbers finite (both eyes, valid or not, and the head terms).
    pub fn is_finite(&self) -> bool {
        self.eyes.iter().all(EyeFeatures::is_finite)
            && [self.yaw, self.pitch, self.roll, self.head_position[0], self.head_position[1], self.log_scale].iter().all(|v| v.is_finite())
    }

    /// Per-eye values with an invalid eye imputed from the valid one (`diff` = mean left − right).
    /// `None` when neither eye is valid or a used value is not finite.
    pub(crate) fn eye_values(&self, diff: &[f64; EYE_VALUES]) -> Option<[[f64; EYE_VALUES]; 2]> {
        let [r, l] = &self.eyes;
        let (rv, lv) = (r.values(), l.values());
        let out = match (r.valid, l.valid) {
            (true, true) => [rv, lv],
            (true, false) => [rv, std::array::from_fn(|k| rv[k] + diff[k])],
            (false, true) => [std::array::from_fn(|k| lv[k] - diff[k]), lv],
            (false, false) => return None,
        };
        out.iter().flatten().all(|v| v.is_finite()).then_some(out)
    }

    /// Eye-in-head rotation in the image frame, radians [towards image right, towards image
    /// down]: each eye's iris offset rotated by its corner-line tilt (which carries the head
    /// roll), scaled by [EYE_GAIN], centred on the two-eye mean with diff and averaged with
    /// the eyes' confidences as weights (a lost eye then neither shifts nor dilutes the value).
    pub(crate) fn eye_angles(&self, e: &[[f64; EYE_VALUES]; 2], diff: &[f64; EYE_VALUES]) -> [f64; 2] {
        let w = self.eyes.map(|x| if x.valid { f64::from(x.confidence).max(0.05) } else { 0.0 });
        let w = if w[0] + w[1] > 0.0 { w } else { [1.0, 1.0] };
        let mut out = [0.0; 2];
        for k in 0..2 {
            let s = if k == 0 { 0.5 } else { -0.5 };
            let (h, v) = (e[k][0] + s * diff[0], e[k][1] + s * diff[1]);
            let tilt = if self.eyes[k].valid || !self.eyes[1 - k].valid { self.eyes[k].tilt } else { self.eyes[1 - k].tilt };
            let (sn, cs) = f64::from(tilt).sin_cos();
            out[0] += w[k] * EYE_GAIN * (h * cs - v * sn);
            out[1] += w[k] * EYE_GAIN * (h * sn + v * cs);
        }
        [out[0] / (w[0] + w[1]), out[1] / (w[0] + w[1])]
    }
}

/// Eye rotation per eye width of iris displacement, radians: an eyeball of 12 mm radius in an
/// eye opening of about 30 mm moves the iris 0.4 widths per radian.
pub(crate) const EYE_GAIN: f64 = 2.5;
/// Camera angle per frame width / height of head translation, radians, for a C920-class camera
/// (horizontal field of view about 70 degrees at 16:9): a head shift seen under an angle moves
/// the gaze point by the same angle at the viewing distance.
pub(crate) const POSITION_GAIN: [f64; 2] = [1.41, 0.79];

/// One regression input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Input {
    /// Iris `along`, mean of both eyes.
    HMean,
    /// Iris `across`, mean of both eyes.
    VMean,
    /// Iris `along`, right eye.
    HRight,
    /// Iris `across`, right eye.
    VRight,
    /// Iris `along`, left eye.
    HLeft,
    /// Iris `across`, left eye.
    VLeft,
    /// Openness, mean of both eyes.
    Openness,
    /// Upper lid position, mean of both eyes.
    UpperLid,
    /// Lower lid position, mean of both eyes.
    LowerLid,
    /// Iris visible fraction, mean of both eyes.
    IrisVisible,
    /// Head yaw.
    Yaw,
    /// Head pitch.
    Pitch,
    /// Head position x (frame widths).
    HeadX,
    /// Head position y (frame heights).
    HeadY,
    /// Head scale (log).
    LogScale,
    /// Gaze direction to image right (= screen left), radians: the sum of head yaw,
    /// eye-in-head rotation and the angle of the head position from the camera axis. Physical composition with fixed
    /// gains: calibration fits only its scale (≈ −viewing distance / screen width) and offset.
    AngleX,
    /// Gaze direction downwards, radians: head pitch + eye rotation + vertical head position.
    AngleY,
    /// Eye-in-head rotation to image right, radians (with [Self::AngleX]: lets the eye gain
    /// differ from the head gain, under a tight prior).
    EyeX,
    /// Eye-in-head rotation downwards, radians.
    EyeY,
    /// Score on principal component `n` of the eye-appearance patches (standardised; fitted on
    /// the calibration's patches, see [`FeatureSet::APPEARANCE`]).
    Appearance(u8),
}

impl Input {
    /// Short name for reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::HMean => "h",
            Self::VMean => "v",
            Self::HRight => "h_right",
            Self::VRight => "v_right",
            Self::HLeft => "h_left",
            Self::VLeft => "v_left",
            Self::Openness => "openness",
            Self::UpperLid => "upper_lid",
            Self::LowerLid => "lower_lid",
            Self::IrisVisible => "iris_visible",
            Self::Yaw => "yaw",
            Self::Pitch => "pitch",
            Self::HeadX => "head_x",
            Self::HeadY => "head_y",
            Self::LogScale => "log_scale",
            Self::AngleX => "angle_x",
            Self::AngleY => "angle_y",
            Self::EyeX => "eye_x",
            Self::EyeY => "eye_y",
            Self::Appearance(_) => "appearance",
        }
    }

    /// Head-pose input (prior-constrained, needs cross-validation to justify it).
    pub fn is_head(self) -> bool {
        matches!(self, Self::Yaw | Self::Pitch | Self::HeadX | Self::HeadY | Self::LogScale)
    }

    /// Input of the geometric model (prior-constrained like the head terms, but not subject to
    /// the head margin: it is the eye model, with the head composed in physically).
    pub fn is_geometric(self) -> bool {
        matches!(self, Self::AngleX | Self::AngleY | Self::EyeX | Self::EyeY)
    }

    /// Floor of the standardisation scale (a feature that hardly varied during calibration must
    /// not be blown up into a huge standardised coefficient).
    pub(crate) fn floor(self) -> f64 {
        match self {
            Self::HMean | Self::VMean | Self::HRight | Self::VRight | Self::HLeft | Self::VLeft => 0.005,
            Self::Openness | Self::UpperLid | Self::LowerLid => 0.003,
            Self::IrisVisible => 0.02,
            Self::Yaw | Self::Pitch => 0.01,
            Self::HeadX | Self::HeadY => 0.003,
            Self::LogScale => 0.005,
            Self::AngleX | Self::AngleY | Self::EyeX | Self::EyeY => 0.01,
            Self::Appearance(_) => 0.05,
        }
    }

    /// Floor of the extrapolation detector's scale: the ordinary frame-to-frame and sitting
    /// variation of this input (eye widths, radians, frame units), so that a head that held very
    /// still during calibration does not turn every later movement into 'extrapolation'. Set
    /// from the dense recordings of 2026-12-15: within-run spreads of about 0.03-0.1 eye
    /// widths, 5-15 degrees and 0.01-0.05 frame units, and 0.1-0.2 between sittings.
    pub(crate) fn domain_floor(self) -> f64 {
        match self {
            Self::HMean | Self::VMean | Self::HRight | Self::VRight | Self::HLeft | Self::VLeft => 0.02,
            Self::Openness | Self::UpperLid | Self::LowerLid => 0.02,
            Self::IrisVisible => 0.05,
            Self::Yaw | Self::Pitch | Self::AngleX | Self::AngleY | Self::EyeX | Self::EyeY => 0.08,
            Self::HeadX | Self::HeadY => 0.05,
            Self::LogScale => 0.1,
            Self::Appearance(_) => 1.0,
        }
    }

    /// Prior SD of the raw coefficient `[screen x, screen y]` per unit of this input (infinite =
    /// none). Head terms are set at physically plausible scale: with the eyes fixed in the head,
    /// a yaw of 1 rad moves gaze by about D/W ≈ 1 screen width (D viewing distance, W screen
    /// width), a pitch of 1 rad by D/H ≈ 1.8 screen heights; a head shift of one frame width
    /// moves it by about (frame width / focal length)·D/W ≈ 1.4 screen widths for a C920. The SDs
    /// allow roughly 1.5x those magnitudes on the direct axis and a third of it across.
    pub(crate) fn prior_sd(self) -> [f64; 2] {
        match self {
            Self::Yaw => [1.5, 0.5],
            Self::Pitch => [0.6, 2.5],
            Self::HeadX => [2.0, 0.6],
            Self::HeadY => [0.6, 2.0],
            Self::LogScale => [0.3, 0.3],
            // Direct scale ≈ D/W ≈ 1 and D/H ≈ 1.8; across, a third.
            Self::AngleX => [3.0, 0.6],
            Self::AngleY => [0.6, 5.0],
            // Eye gain deviating from the head gain by up to about half.
            Self::EyeX => [0.5, 0.3],
            Self::EyeY => [0.3, 0.9],
            _ => [f64::INFINITY; 2],
        }
    }

    /// Physically expected sign of the raw coefficient `[x, y]` (0 = no expectation).
    /// Unmirrored camera above the screen: turning the head to the subject's left (positive
    /// yaw) or moving it to image right moves gaze to screen left (negative x); nodding down
    /// (positive pitch) or moving down in the image moves gaze down (positive y). The yaw sign
    /// was checked on recorded frames; the pitch sign follows from the mesh's depth convention.
    pub(crate) fn expected_sign(self) -> [i8; 2] {
        match self {
            Self::Yaw | Self::HeadX | Self::AngleX => [-1, 0],
            Self::Pitch | Self::HeadY | Self::AngleY => [0, 1],
            _ => [0, 0],
        }
    }

    fn value(self, f: &LandmarkFeatures, e: &[[f64; EYE_VALUES]; 2], diff: &[f64; EYE_VALUES]) -> f64 {
        let mean = |k: usize| 0.5 * (e[0][k] + e[1][k]);
        match self {
            Self::HMean => mean(0),
            Self::VMean => mean(1),
            Self::HRight => e[0][0],
            Self::VRight => e[0][1],
            Self::HLeft => e[1][0],
            Self::VLeft => e[1][1],
            Self::Openness => mean(2),
            Self::UpperLid => mean(3),
            Self::LowerLid => mean(4),
            Self::IrisVisible => mean(5),
            Self::Yaw => f64::from(f.yaw),
            Self::Pitch => f64::from(f.pitch),
            Self::HeadX => f64::from(f.head_position[0]),
            Self::HeadY => f64::from(f.head_position[1]),
            Self::LogScale => f64::from(f.log_scale),
            Self::AngleX => f64::from(f.yaw) + f.eye_angles(e, diff)[0] + POSITION_GAIN[0] * (f64::from(f.head_position[0]) - 0.5),
            Self::AngleY => f64::from(f.pitch) + f.eye_angles(e, diff)[1] + POSITION_GAIN[1] * (f64::from(f.head_position[1]) - 0.5),
            Self::EyeX => f.eye_angles(e, diff)[0],
            Self::EyeY => f.eye_angles(e, diff)[1],
            // Not a function of the features: appended by the calibration.
            Self::Appearance(_) => f64::NAN,
        }
    }
}

/// A set of regression inputs: exactly one eye group plus optional extra cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FeatureSet(u16);

impl FeatureSet {
    /// Iris `along` and `across`, averaged over both eyes (2 inputs).
    pub const EYES: Self = Self(1);
    /// Iris `along` and `across` of each eye (4 inputs).
    pub const EYES_SPLIT: Self = Self(1 << 1);
    /// Iris `along` only, averaged (1 input): vertical gaze must come from the lid cues.
    pub const EYES_H: Self = Self(1 << 2);
    /// Mean openness.
    pub const OPENNESS: Self = Self(1 << 3);
    /// Mean upper-lid position.
    pub const UPPER_LID: Self = Self(1 << 4);
    /// Mean lower-lid position.
    pub const LOWER_LID: Self = Self(1 << 5);
    /// Mean iris visible fraction.
    pub const IRIS_VISIBLE: Self = Self(1 << 6);
    /// Head yaw and pitch (prior-constrained).
    pub const HEAD_ROTATION: Self = Self(1 << 7);
    /// Head position x, y and log scale (prior-constrained).
    pub const HEAD_POSITION: Self = Self(1 << 8);
    /// Geometric eye group: gaze angles composed of head rotation, eye-in-head rotation and
    /// head position with fixed physical gains ([Input::AngleX], [Input::AngleY]).
    pub const GEOMETRIC: Self = Self(1 << 9);
    /// With [Self::GEOMETRIC]: eye-rotation deviation terms ([Input::EyeX], [Input::EyeY]).
    pub const EYE_GAIN: Self = Self(1 << 10);
    /// Eye appearance: the leading [`crate::APPEARANCE_COMPONENTS`] principal components of
    /// both eyes' normalised patches ([`crate::EyePatch`]), basis fitted on the calibration
    /// frames. Needs observations with a patch ([`crate::LandmarkGazeTracker::process`] adds it).
    pub const APPEARANCE: Self = Self(1 << 11);

    const EYE_GROUPS: u16 = 0b111 | (1 << 9);
    const ALL: u16 = (1 << 12) - 1;

    /// Inputs of the extrapolation detector: always the eyes and every head term, whatever the
    /// model uses, so that a head that moves away from the calibrated poses widens the error
    /// ellipse even when the mapping ignores head pose.
    pub(crate) const DOMAIN: Self = Self(Self::EYES.0 | Self::OPENNESS.0 | Self::HEAD_ROTATION.0 | Self::HEAD_POSITION.0);

    /// Raw bits (for serialisation).
    pub fn bits(self) -> u16 {
        self.0
    }

    /// From raw bits: `None` unless exactly one eye group is set and no unknown bit.
    pub fn from_bits(bits: u16) -> Option<Self> {
        let gain_ok = bits & Self::EYE_GAIN.0 == 0 || bits & Self::GEOMETRIC.0 != 0;
        (bits & !Self::ALL == 0 && (bits & Self::EYE_GROUPS).count_ones() == 1 && gain_ok).then_some(Self(bits))
    }

    /// Whether every bit of `other` is set.
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether this is a geometric model.
    pub fn is_geometric(self) -> bool {
        self.contains(Self::GEOMETRIC)
    }

    /// Whether any head term is included.
    pub fn has_head(self) -> bool {
        self.contains(Self::HEAD_ROTATION) || self.contains(Self::HEAD_POSITION)
    }

    /// The same set without head terms.
    pub fn without_head(self) -> Self {
        Self(self.0 & !(Self::HEAD_ROTATION.0 | Self::HEAD_POSITION.0))
    }

    /// Inputs in a fixed order.
    pub fn inputs(self) -> Vec<Input> {
        let mut v = Vec::new();
        if self.contains(Self::EYES) {
            v.extend([Input::HMean, Input::VMean]);
        }
        if self.contains(Self::EYES_SPLIT) {
            v.extend([Input::HRight, Input::VRight, Input::HLeft, Input::VLeft]);
        }
        if self.contains(Self::EYES_H) {
            v.push(Input::HMean);
        }
        if self.contains(Self::GEOMETRIC) {
            v.extend([Input::AngleX, Input::AngleY]);
        }
        if self.contains(Self::EYE_GAIN) {
            v.extend([Input::EyeX, Input::EyeY]);
        }
        for (bit, input) in [
            (Self::OPENNESS, Input::Openness),
            (Self::UPPER_LID, Input::UpperLid),
            (Self::LOWER_LID, Input::LowerLid),
            (Self::IRIS_VISIBLE, Input::IrisVisible),
        ] {
            if self.contains(bit) {
                v.push(input);
            }
        }
        if self.contains(Self::HEAD_ROTATION) {
            v.extend([Input::Yaw, Input::Pitch]);
        }
        if self.contains(Self::HEAD_POSITION) {
            v.extend([Input::HeadX, Input::HeadY, Input::LogScale]);
        }
        if self.contains(Self::APPEARANCE) {
            v.extend((0..crate::appearance::APPEARANCE_COMPONENTS as u8).map(Input::Appearance));
        }
        v
    }

    /// Whether the eye-appearance inputs are included.
    pub fn has_appearance(self) -> bool {
        self.contains(Self::APPEARANCE)
    }

    /// The same set without the appearance inputs.
    pub fn without_appearance(self) -> Self {
        Self(self.0 & !Self::APPEARANCE.0)
    }

    /// Number of inputs.
    pub fn dim(self) -> usize {
        self.inputs().len()
    }

    /// Readable name, e.g. `eyes+openness+head-rotation`.
    pub fn name(self) -> String {
        let parts = [
            (Self::EYES, "eyes"),
            (Self::EYES_SPLIT, "eyes-split"),
            (Self::EYES_H, "eyes-h"),
            (Self::GEOMETRIC, "geometric"),
            (Self::EYE_GAIN, "eye-gain"),
            (Self::OPENNESS, "openness"),
            (Self::UPPER_LID, "upper-lid"),
            (Self::LOWER_LID, "lower-lid"),
            (Self::IRIS_VISIBLE, "iris-visible"),
            (Self::HEAD_ROTATION, "head-rotation"),
            (Self::HEAD_POSITION, "head-position"),
            (Self::APPEARANCE, "appearance"),
        ];
        parts.iter().filter(|(b, _)| self.contains(*b)).map(|(_, n)| *n).collect::<Vec<_>>().join("+")
    }

    /// Default candidates, simplest first (the order is the tie-break: a later set must beat the
    /// earlier ones by the configured tolerance).
    pub fn default_candidates() -> Vec<Self> {
        vec![
            Self::EYES,
            Self::EYES | Self::OPENNESS,
            Self::EYES_SPLIT | Self::OPENNESS,
            Self::EYES | Self::OPENNESS | Self::HEAD_ROTATION,
            Self::EYES_SPLIT | Self::OPENNESS | Self::HEAD_ROTATION,
            Self::EYES_SPLIT | Self::OPENNESS | Self::HEAD_ROTATION | Self::HEAD_POSITION,
        ]
    }

    /// Default ordered preference (see `LandmarkCalibrationConfig::prefer_in_order`): eyes,
    /// openness, head rotation and eye appearance; the same without head rotation when the head
    /// coefficients are not physically plausible; then both without appearance (observations
    /// without patches). The dense recordings showed head rotation generalising across sittings
    /// for a user who turns the head towards the dots, while within-run LOTO often dropped it;
    /// the appearance inputs roughly halved the held-out-run error, mostly vertically.
    pub fn default_preference() -> Vec<Self> {
        let base = Self::EYES | Self::OPENNESS;
        vec![base | Self::HEAD_ROTATION | Self::APPEARANCE, base | Self::APPEARANCE, base | Self::HEAD_ROTATION, base]
    }

    /// Appends this set's inputs for `f` to `out` (eyes imputed with `diff`), except the
    /// appearance inputs, which the caller appends. Returns false (and leaves `out` unchanged)
    /// when no eye is valid or a value is not finite.
    pub(crate) fn build(self, f: &LandmarkFeatures, diff: &[f64; EYE_VALUES], out: &mut Vec<f64>) -> bool {
        let Some(e) = f.eye_values(diff) else { return false };
        let start = out.len();
        for input in self.without_appearance().inputs() {
            let v = input.value(f, &e, diff);
            if !v.is_finite() {
                out.truncate(start);
                return false;
            }
            out.push(v);
        }
        true
    }
}

impl std::ops::BitOr for FeatureSet {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eye(h: f32, v: f32, valid: bool) -> EyeFeatures {
        EyeFeatures { iris: [h, v], openness: 0.3, upper_lid: -0.15, lower_lid: 0.15, iris_visible: 0.8, width: 40.0, tilt: 0.0, confidence: 1.0, valid }
    }

    #[test]
    fn sets_inputs_and_bits() {
        let s = FeatureSet::EYES_SPLIT | FeatureSet::OPENNESS | FeatureSet::HEAD_ROTATION;
        assert_eq!(s.dim(), 7);
        assert_eq!(s.name(), "eyes-split+openness+head-rotation");
        assert!(s.has_head() && !s.without_head().has_head());
        assert_eq!(FeatureSet::from_bits(s.bits()), Some(s));
        assert_eq!(FeatureSet::from_bits(FeatureSet::OPENNESS.bits()), None, "no eye group");
        assert_eq!(FeatureSet::from_bits((FeatureSet::EYES | FeatureSet::EYES_H).bits()), None, "two eye groups");
        assert_eq!(FeatureSet::from_bits(1 << 12 | 1), None, "unknown bit");
        for s in FeatureSet::default_candidates() {
            assert_eq!(FeatureSet::from_bits(s.bits()), Some(s));
        }
        assert_eq!(FeatureSet::DOMAIN.dim(), 8);
        let g = FeatureSet::GEOMETRIC | FeatureSet::EYE_GAIN;
        assert_eq!(FeatureSet::from_bits(g.bits()), Some(g));
        assert_eq!(g.inputs(), vec![Input::AngleX, Input::AngleY, Input::EyeX, Input::EyeY]);
        assert_eq!(FeatureSet::from_bits((FeatureSet::EYES | FeatureSet::EYE_GAIN).bits()), None, "eye gain needs the geometric group");
        assert_eq!(FeatureSet::from_bits((FeatureSet::EYES | FeatureSet::GEOMETRIC).bits()), None, "two eye groups");
    }

    #[test]
    fn geometric_angles_compose_head_eye_and_position() {
        let diff = [0.0; EYE_VALUES];
        let mut f = LandmarkFeatures { eyes: [eye(0.1, 0.0, true), eye(0.1, 0.0, true)], head_position: [0.5, 0.5], ..Default::default() };
        let mut x = Vec::new();
        assert!(FeatureSet::GEOMETRIC.build(&f, &diff, &mut x));
        assert!((x[0] - 0.1 * EYE_GAIN).abs() < 1e-6 && x[1].abs() < 1e-6, "{x:?}");
        // Head yaw, pitch and position add in with their physical gains.
        f.yaw = 0.2;
        f.pitch = -0.1;
        f.head_position = [0.6, 0.4];
        x.clear();
        assert!(FeatureSet::GEOMETRIC.build(&f, &diff, &mut x));
        assert!((x[0] - (0.25 + 0.2 + 0.1 * POSITION_GAIN[0])).abs() < 1e-6, "{x:?}");
        assert!((x[1] - (-0.1 - 0.1 * POSITION_GAIN[1])).abs() < 1e-6, "{x:?}");
        // A tilted eye (head roll) turns its offset into the image frame.
        f = LandmarkFeatures { eyes: [eye(0.1, 0.0, true), eye(0.1, 0.0, true)], head_position: [0.5, 0.5], ..Default::default() };
        f.eyes.iter_mut().for_each(|e| e.tilt = std::f32::consts::FRAC_PI_2);
        x.clear();
        assert!(FeatureSet::GEOMETRIC.build(&f, &diff, &mut x));
        assert!(x[0].abs() < 1e-6 && (x[1] - 0.25).abs() < 1e-6, "{x:?}");
        // Confidence weights: the low-confidence eye hardly counts, a lost one not at all.
        f = LandmarkFeatures { eyes: [eye(0.0, 0.0, true), eye(0.2, 0.0, true)], head_position: [0.5, 0.5], ..Default::default() };
        f.eyes[0].confidence = 1.0;
        f.eyes[1].confidence = 0.05;
        x.clear();
        assert!(FeatureSet::GEOMETRIC.build(&f, &diff, &mut x));
        assert!(x[0] < 0.05 * EYE_GAIN, "{x:?}");
    }

    #[test]
    fn missing_eye_is_imputed_with_the_mean_difference() {
        let diff = [0.04, -0.01, 0.0, 0.0, 0.0, 0.0];
        let mut f = LandmarkFeatures { eyes: [eye(0.10, 0.02, true), eye(0.14, 0.01, true)], ..Default::default() };
        let mut x = Vec::new();
        assert!(FeatureSet::EYES_SPLIT.build(&f, &diff, &mut x));
        assert_eq!(x, vec![f64::from(0.10f32), f64::from(0.02f32), f64::from(0.14f32), f64::from(0.01f32)]);
        // Left eye lost: imputed from the right one.
        f.eyes[1].valid = false;
        f.eyes[1].iris = [f32::NAN, f32::NAN];
        x.clear();
        assert!(FeatureSet::EYES.build(&f, &diff, &mut x));
        assert!((x[0] - (0.10 + 0.02)).abs() < 1e-6 && (x[1] - (0.02 - 0.005)).abs() < 1e-6, "{x:?}");
        // No eye: nothing is appended.
        f.eyes[0].valid = false;
        assert!(!FeatureSet::EYES.build(&f, &diff, &mut x));
        assert_eq!(x.len(), 2);
        // A non-finite head term refuses the head sets only.
        let mut f = LandmarkFeatures { eyes: [eye(0.1, 0.0, true), eye(0.1, 0.0, true)], yaw: f32::NAN, ..Default::default() };
        let mut x = Vec::new();
        assert!(!(FeatureSet::EYES | FeatureSet::HEAD_ROTATION).build(&f, &diff, &mut x) && x.is_empty());
        assert!(FeatureSet::EYES.build(&f, &diff, &mut x));
        assert!(!f.is_finite());
        f.yaw = 0.0;
        assert!(f.is_finite());
    }

    #[test]
    fn lid_offsets_in_the_eye_frame() {
        let mut e = EyeLandmarks { outer_corner: [0.0, 0.0], inner_corner: [40.0, 0.0], iris_center: [20.0, 0.0], ..Default::default() };
        e.upper_lid = std::array::from_fn(|k| [5.0 * k as f32, -6.0]);
        e.lower_lid = std::array::from_fn(|k| [5.0 * k as f32, 4.0]);
        let f = EyeFeatures::from_eye(&e);
        assert!((f.upper_lid + 0.15).abs() < 1e-6 && (f.lower_lid - 0.1).abs() < 1e-6, "{f:?}");
        assert_eq!(f.width, 40.0);
        assert!(!f.valid);
    }
}
