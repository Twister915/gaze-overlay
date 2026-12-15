//! Head reference (the gaze-invariant anchor templates captured at calibration) and
//! the per-frame feature vector the calibration regresses on.
//!
//! **Face units.** Geometry is expressed in face units: 1 unit = the distance between
//! the two iris centres at reference capture (≈ the inter-pupillary distance, ~63 mm).
//! The *head frame* is the image frame rotated by the head roll (measured from the
//! line through the pupils), origin at the bridge anchor.

use crate::anchor::Template;

/// Placement and sampling of an anchor template relative to the pupil midpoint at
/// capture (head frame, face units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemplateGeometry {
    /// Template centre minus pupil midpoint, face units, head frame.
    pub offset: [f32; 2],
    /// Samples (width, height).
    pub size: (usize, usize),
    /// Sample spacing, face units.
    pub spacing: f32,
}

/// Bridge anchor: the region between the eyes from the inner brow ends down the nose
/// bridge (x ±0.25, y -0.35..0.23 units). It contains no iris or eyelid margin, so it
/// does not move with gaze; it does move with brow raises (an expression change).
pub const BRIDGE_TEMPLATE: TemplateGeometry = TemplateGeometry {
    offset: [0.0, -0.06],
    size: (26, 30),
    spacing: 0.02,
};

/// Second anchor on the lower nose (tip and nostrils). The nose tip protrudes ~2-3 cm,
/// so its displacement relative to the bridge anchor (parallax) carries head yaw and
/// pitch.
pub const NOSE_TEMPLATE: TemplateGeometry = TemplateGeometry {
    offset: [0.0, 0.80],
    size: (30, 20),
    spacing: 0.02,
};

/// Half extents of an eye ROI, face units (centred on the reference pupil position).
pub const EYE_ROI_HALF: [f32; 2] = [0.3, 0.19];

/// Appearance patch per eye: samples (width, height).
pub const APPEARANCE_SIZE: (usize, usize) = (10, 6);
/// Appearance patch half extents, face units.
pub const APPEARANCE_HALF: [f32; 2] = [0.22, 0.13];
/// Appearance values per eye.
pub const APPEARANCE_PER_EYE: usize = APPEARANCE_SIZE.0 * APPEARANCE_SIZE.1;
/// Appearance values for both eyes.
pub const APPEARANCE_LEN: usize = 2 * APPEARANCE_PER_EYE;

/// Gaze-invariant head reference: anchor templates plus the geometry measured when
/// they were captured. Stored inside a [`crate::Calibration`] so that later sessions
/// track exactly the same anchor (re-capturing it at an arbitrary gaze would bake that
/// gaze into every feature and break the calibration).
#[derive(Debug, Clone, PartialEq)]
pub struct HeadReference {
    /// Content hash; observations carry it so calibration samples can be matched.
    pub id: u64,
    /// Frame size at capture.
    pub frame_size: [u32; 2],
    /// Bridge anchor template ([`BRIDGE_TEMPLATE`] geometry).
    pub bridge: Template,
    /// Nose anchor template ([`NOSE_TEMPLATE`]); `None` if that region was too flat.
    pub nose: Option<Template>,
    /// Bridge anchor centre at capture divided by the frame width.
    pub anchor_pos: [f32; 2],
    /// Face unit (iris-centre distance, px) at capture divided by the frame width.
    pub unit: f32,
    /// Head roll at capture, radians.
    pub roll: f32,
    /// Iris centre minus bridge anchor centre at capture, head frame, face units.
    /// Index 0 is the eye on the image left.
    pub eye_offsets: [[f32; 2]; 2],
    /// Nose anchor centre minus bridge anchor centre at capture (head frame, units).
    pub nose_offset: [f32; 2],
    /// Bridge anchor centre minus face-box centre at capture, in face-box widths
    /// (image axes). Used to re-acquire from an OS face box.
    pub box_offset: [f32; 2],
    /// Face unit (px) divided by face-box width at capture.
    pub box_unit_ratio: f32,
    /// `true` when captured automatically at an unknown gaze (preview only); `false`
    /// when captured on request (calibration).
    pub provisional: bool,
}

impl HeadReference {
    /// FNV-1a hash over everything except `id` and `provisional`.
    pub fn compute_id(&self) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        let mut eat = |b: &[u8]| {
            for &x in b {
                h ^= u64::from(x);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
        };
        eat(&self.frame_size[0].to_le_bytes());
        eat(&self.frame_size[1].to_le_bytes());
        for t in std::iter::once(&self.bridge).chain(self.nose.as_ref()) {
            eat(&(t.width as u32).to_le_bytes());
            eat(&(t.height as u32).to_le_bytes());
            eat(&t.spacing.to_le_bytes());
            for v in &t.data {
                eat(&v.to_le_bytes());
            }
        }
        let scalars = [
            self.anchor_pos[0],
            self.anchor_pos[1],
            self.unit,
            self.roll,
            self.eye_offsets[0][0],
            self.eye_offsets[0][1],
            self.eye_offsets[1][0],
            self.eye_offsets[1][1],
            self.nose_offset[0],
            self.nose_offset[1],
            self.box_offset[0],
            self.box_offset[1],
            self.box_unit_ratio,
        ];
        for s in scalars {
            eat(&s.to_le_bytes());
        }
        h
    }
}

/// Per-frame features, all relative to the [`HeadReference`] in use.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Features {
    /// Mean (over valid eyes) iris offset from the bridge anchor minus its value at
    /// reference capture; head frame, face units. This is the main gaze signal
    /// (≈ ±0.08 units across a typical monitor).
    pub eye_offset: [f32; 2],
    /// Per-eye offsets (same definition), `None` for an eye that was not usable.
    pub eye_offsets: [Option<[f32; 2]>; 2],
    /// `eye_offset` with the first-order effect of head translation and distance
    /// removed (see [`compensate_head`]); the regression's primary input.
    pub gaze_offset: [f32; 2],
    /// Bridge anchor displacement in the frame since reference capture, in face units
    /// at reference scale (image axes).
    pub head_position: [f32; 2],
    /// ln(current face scale / reference face scale); positive = closer.
    pub log_scale: f32,
    /// Head roll relative to the reference, radians.
    pub roll: f32,
    /// Nose anchor offset from the bridge anchor minus its reference value (head
    /// frame, face units); carries yaw/pitch. Zero when no nose template exists.
    pub parallax: [f32; 2],
    /// Intensity-normalised eye patches in the head frame ([`APPEARANCE_LEN`] values,
    /// left eye first, row-major [`APPEARANCE_SIZE`]), each eye zero-mean with unit
    /// variance.
    pub appearance: Vec<f32>,
}

/// Which features the calibrated regression uses. Chosen by cross-validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FeatureSet {
    /// Mean eye offset only (assumes a still head).
    Eyes = 0,
    /// Eye offset + head position, scale, roll and nose parallax.
    EyesHead = 1,
    /// [`FeatureSet::EyesHead`] + quadratic eye-offset terms.
    EyesHeadQuadratic = 2,
    /// [`FeatureSet::EyesHead`] + appearance patches (WebGazer-style).
    EyesHeadAppearance = 3,
}

impl FeatureSet {
    /// All sets, simplest first.
    pub const ALL: [FeatureSet; 4] = [
        FeatureSet::Eyes,
        FeatureSet::EyesHead,
        FeatureSet::EyesHeadQuadratic,
        FeatureSet::EyesHeadAppearance,
    ];

    /// Number of regression inputs (excluding the intercept).
    pub fn dim(self) -> usize {
        match self {
            FeatureSet::Eyes => 2,
            FeatureSet::EyesHead => 8,
            FeatureSet::EyesHeadQuadratic => 11,
            FeatureSet::EyesHeadAppearance => 8 + APPEARANCE_LEN,
        }
    }

    /// Short human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            FeatureSet::Eyes => "eyes",
            FeatureSet::EyesHead => "eyes+head",
            FeatureSet::EyesHeadQuadratic => "eyes+head+quadratic",
            FeatureSet::EyesHeadAppearance => "eyes+head+appearance",
        }
    }

    /// Names of the regression inputs, in order (appearance inputs as one entry each,
    /// `app0`, `app1`, ...).
    pub fn input_names(self) -> Vec<String> {
        let mut v: Vec<String> = ["gaze_x", "gaze_y"].map(String::from).to_vec();
        if self == FeatureSet::Eyes {
            return v;
        }
        v.extend(["head_x", "head_y", "log_scale", "roll", "parallax_x", "parallax_y"].map(String::from));
        match self {
            FeatureSet::EyesHeadQuadratic => v.extend(["gaze_x^2", "gaze_y^2", "gaze_x*gaze_y"].map(String::from)),
            FeatureSet::EyesHeadAppearance => v.extend((0..APPEARANCE_LEN).map(|i| format!("app{i}"))),
            _ => {}
        }
        v
    }

    pub(crate) fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(usize::from(v)).copied()
    }

    /// Appends this set's raw inputs for `f` to `out`.
    pub(crate) fn build(self, f: &Features, out: &mut Vec<f64>) {
        let e = [f64::from(f.gaze_offset[0]), f64::from(f.gaze_offset[1])];
        out.extend_from_slice(&e);
        if self == FeatureSet::Eyes {
            return;
        }
        out.extend(
            [
                f.head_position[0],
                f.head_position[1],
                f.log_scale,
                f.roll,
                f.parallax[0],
                f.parallax[1],
            ]
            .map(f64::from),
        );
        match self {
            FeatureSet::EyesHeadQuadratic => out.extend([e[0] * e[0], e[1] * e[1], e[0] * e[1]]),
            FeatureSet::EyesHeadAppearance => {
                let n = f.appearance.len().min(APPEARANCE_LEN);
                out.extend(f.appearance[..n].iter().map(|&v| f64::from(v)));
                out.extend(std::iter::repeat_n(0.0, APPEARANCE_LEN - n));
            }
            _ => {}
        }
    }

    /// Ridge penalty multipliers per input, for the screen-x and screen-y regressions.
    ///
    /// Head-pose inputs only physically affect "their" axis (horizontal head position
    /// and yaw parallax move the gaze point horizontally; vertical position, pitch
    /// parallax and distance vertically). During a calibration the head drifts slowly
    /// and turns with the gaze, so cross-axis coefficients are easily fitted to
    /// coincidences of the target order and then extrapolate badly when the head moves
    /// later. They are therefore penalised [`CROSS_AXIS_PENALTY`] times harder; roll
    /// (no first-order effect once offsets are in the head frame) gets
    /// [`ROLL_PENALTY`].
    pub(crate) fn penalties(self) -> [Vec<f64>; 2] {
        let n = self.dim();
        let mut px = vec![1.0; n];
        let mut py = vec![1.0; n];
        if self != FeatureSet::Eyes {
            // head_x, head_y, log_scale, roll, parallax_x, parallax_y at 2..8.
            let h = CROSS_AXIS_PENALTY;
            let r = ROLL_PENALTY;
            let t = TRANSLATION_PENALTY;
            px[2..8].copy_from_slice(&[t, h, h, r, 1.0, h]);
            py[2..8].copy_from_slice(&[h, t, 1.0, r, h, 1.0]);
        }
        [px, py]
    }

    /// Prior standard deviations of the *raw* regression coefficients (normalized
    /// screen units per feature unit) for the screen-x and screen-y regressions;
    /// infinite = no prior. Unlike [`FeatureSet::penalties`] these do not scale with
    /// the cross-validated ridge strength, so they still hold when cross-validation
    /// picks a tiny lambda.
    ///
    /// Why: during a ~15 s calibration the head's position, distance and roll drift
    /// slowly and in step with the (fixed) target order, so leave-one-target-out
    /// cross-validation cannot tell a coincidental head/target correlation from a real
    /// effect; it then picks a tiny lambda and fits coefficients of 5-30 screen units
    /// per unit of `log_scale`/`roll`/`head_y`, which turn a 3 cm lean into an error of
    /// half the screen. Physically these inputs matter little once translation and
    /// distance are compensated in [`Features::gaze_offset`] (moving 3 cm closer
    /// shifts the screen-centre gaze by ≈0.03 in y; head roll ≈0.3 per radian in x).
    /// The priors below allow several times those magnitudes. The parallax inputs
    /// carry yaw/pitch with a genuinely large coefficient (≈ eye-to-anchor depth /
    /// nose-to-bridge depth ≈ 10-20) and get no prior (but see
    /// [`crate::CalibrationConfig::use_parallax`]).
    pub(crate) fn prior_sd(self) -> [Vec<f64>; 2] {
        let n = self.dim();
        let mut px = vec![f64::INFINITY; n];
        let mut py = vec![f64::INFINITY; n];
        if self != FeatureSet::Eyes {
            let inf = f64::INFINITY;
            // head_x, head_y, log_scale, roll, parallax_x, parallax_y at 2..8.
            px[2..8].copy_from_slice(&[0.3, 0.1, 0.3, 0.5, inf, inf]);
            py[2..8].copy_from_slice(&[0.1, 0.3, 1.0, 0.3, inf, inf]);
        }
        [px, py]
    }

    /// Indices of the parallax inputs (absent in [`FeatureSet::Eyes`]).
    pub(crate) fn parallax_inputs(self) -> Option<[usize; 2]> {
        (self != FeatureSet::Eyes).then_some([6, 7])
    }

    /// Lower bounds for the per-feature standardisation scale (raw units). A feature
    /// that barely varied during calibration is not blown up by a tiny standard
    /// deviation; the ridge penalty then effectively ignores it.
    pub(crate) fn std_floors(self) -> Vec<f64> {
        let mut v = vec![0.004, 0.004];
        if self == FeatureSet::Eyes {
            return v;
        }
        v.extend([0.03, 0.03, 0.01, 0.01, 0.004, 0.004]);
        match self {
            FeatureSet::EyesHeadQuadratic => v.extend([5e-5, 5e-5, 5e-5]),
            FeatureSet::EyesHeadAppearance => v.extend(std::iter::repeat_n(0.05, APPEARANCE_LEN)),
            _ => {}
        }
        v
    }
}

/// Cross-axis head-input ridge penalty multiplier (see [`FeatureSet::penalties`]).
pub const CROSS_AXIS_PENALTY: f64 = 100.0;
/// Roll ridge penalty multiplier.
pub const ROLL_PENALTY: f64 = 10.0;
/// In-axis head-position penalty multiplier. Translation is already compensated
/// physically in [`Features::gaze_offset`]; during calibration the anchor position
/// varies mostly through head *rotation* (the head turns with the gaze), so a free
/// coefficient learns "rotation" and misfires when the head later translates.
pub const TRANSLATION_PENALTY: f64 = 30.0;

/// Distance from the eyeball's rotation centre to the iris (limbus) centre in face
/// units (≈ 10.5 mm / 63 mm IPD). Anatomical average.
pub const EYE_ROTATION_RADIUS_UNITS: f32 = 0.17;

/// Assumed camera focal length as a fraction of the frame width (≈ 67° horizontal
/// field of view; typical webcams are 0.6–0.9). Only used for the small head
/// translation compensation, so a 25% error leaves a ~25% residual of an already
/// small effect, which the calibration regression can absorb.
pub const ASSUMED_FOCAL_RATIO: f32 = 0.75;

/// First-order physical head compensation of the eye offset.
///
/// When the head translates by `Δ` face units (parallel to the screen) while the eyes
/// stay on one screen point, the eyes rotate by `Δ / q` radians, `q` being the
/// viewing distance in face units, so the iris offset changes by
/// `-EYE_ROTATION_RADIUS_UNITS · Δ / q`; adding it back makes the result depend on
/// the screen point only. Moving closer (`log_scale > 0`) shrinks `q`, so the same
/// screen displacement needs a larger rotation; multiplying by `q / q_ref` undoes it.
/// Rotation (yaw/pitch) is not compensated here: its scale depends on facial depth,
/// which varies between people, and is left to the regression's parallax inputs.
pub fn compensate_head(eye_offset: [f32; 2], head_position_head_frame: [f32; 2], log_scale: f32, reference_unit: f32) -> [f32; 2] {
    let q_ref = ASSUMED_FOCAL_RATIO / reference_unit.max(1e-4);
    let s = (-log_scale).exp();
    let q = q_ref * s;
    let k = EYE_ROTATION_RADIUS_UNITS / q;
    [
        (eye_offset[0] + k * head_position_head_frame[0]) * s,
        (eye_offset[1] + k * head_position_head_frame[1]) * s,
    ]
}

/// Rotates `v` by `-angle` (image frame → head frame).
#[inline]
pub(crate) fn to_head(v: [f32; 2], angle: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    [c * v[0] + s * v[1], -s * v[0] + c * v[1]]
}

/// Rotates `v` by `angle` (head frame → image frame).
#[inline]
pub(crate) fn to_image(v: [f32; 2], angle: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/// Wraps an angle difference into (-π, π].
#[inline]
pub(crate) fn wrap_angle(a: f32) -> f32 {
    let t = std::f32::consts::TAU;
    a - t * ((a + std::f32::consts::PI) / t).floor()
}
