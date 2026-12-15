//! Touch-up: a low-dimensional correction of a fitted [`LandmarkCalibration`] from a few dots
//! looked at after the user (or the camera) moved, without discarding the pooled samples.
//!
//! The app shows 1-5 dots for about a second each; [`TouchUpBuilder`] collects the frames,
//! predicts them with the calibration *without* any earlier correction, takes the median
//! prediction per dot and fits a [`GazeCorrection`]: an offset (1 dot and up), an offset with a
//! gain per axis (3 dots and up) or an affine map (3 dots and up), the gains shrunk towards 1 so
//! that three nearly collinear dots cannot produce a wild map. Install it with
//! [`LandmarkCalibration::set_correction`]; it is applied to every prediction (positions and
//! covariances) and saved with the calibration (format version 4).
//!
//! Which kind to use was measured on the dense recordings of 2026-12-15 (fit on other runs,
//! correct with the first N dots of the held-out run, score the remaining dots): see
//! [`CorrectionKind::recommended`].

use crate::calibration::{CalibrationDecodeError, LandmarkCalibration, crc32};
use crate::gaze::LandmarkObservation;

/// Prior SD of the gains of [`CorrectionKind::Scale`] / [`CorrectionKind::Affine`] around the
/// identity, and the per-dot residual SD it is weighed against (normalized screen units).
const GAIN_PRIOR_SD: f64 = 0.15;
const DOT_RESIDUAL_SD: f64 = 0.03;

/// Shape of a [`GazeCorrection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorrectionKind {
    /// Shift only (2 parameters; 1 dot is enough).
    Offset,
    /// Shift and a gain per axis (4 parameters, gains shrunk towards 1; needs 2 dots that differ
    /// on both axes to move the gains).
    Scale,
    /// Full affine map (6 parameters, shrunk towards the identity).
    Affine,
}

impl CorrectionKind {
    /// The kind measured to work best for `dots` touch-up dots: [`Self::Offset`] below 3, else
    /// [`Self::Scale`]. On the 2026-12-15 recordings (remaining dots of the held-out run, raw
    /// per-frame error), after a camera move: none 0.418, 1-dot offset 0.254, 3-dot scale 0.264
    /// (affine 0.267, offset 0.272), 5-dot scale 0.239 (affine 0.245, offset 0.257); on the same
    /// camera the touch-up barely matters (0.148 uncorrected, 0.138-0.157 corrected) and a
    /// 5-dot affine map overfits (0.157).
    pub fn recommended(dots: usize) -> Self {
        if dots < 3 { Self::Offset } else { Self::Scale }
    }

    fn code(self) -> u8 {
        match self {
            Self::Offset => 1,
            Self::Scale => 2,
            Self::Affine => 3,
        }
    }

    fn from_code(c: u8) -> Option<Self> {
        match c {
            1 => Some(Self::Offset),
            2 => Some(Self::Scale),
            3 => Some(Self::Affine),
            _ => None,
        }
    }
}

/// Affine correction of predicted screen positions: `corrected[o] = m[o][0] + m[o][1]·x +
/// m[o][2]·y` (normalized screen units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GazeCorrection {
    /// Rows for screen x and y: `[offset, gain on x, gain on y]`.
    pub matrix: [[f64; 3]; 2],
    /// Shape it was fitted as.
    pub kind: CorrectionKind,
    /// Dots it was fitted on.
    pub dots: u32,
}

impl Default for GazeCorrection {
    fn default() -> Self {
        Self::identity()
    }
}

/// File magic of [`GazeCorrection::to_bytes`].
pub const CORRECTION_MAGIC: &[u8; 8] = b"GZLMKCOR";
/// Format version of [`GazeCorrection::to_bytes`].
pub const CORRECTION_FORMAT_VERSION: u32 = 1;
/// Size of the embedded payload (kind, dots, matrix).
pub(crate) const CORRECTION_PAYLOAD_LEN: usize = 1 + 4 + 6 * 8;

/// Every entry finite and below 10 in magnitude: gains far from 1 or offsets beyond the screen
/// are not a touch-up. The decoder refuses anything else, so the fit never produces it (the
/// decoder stays this lenient so that existing files keep loading).
fn plausible_matrix(m: &[[f64; 3]; 2]) -> bool {
    m.iter().flatten().all(|v| v.is_finite() && v.abs() < 10.0)
}

/// Band of a fitted touch-up's per-axis gains (diagonal of the linear part).
const GAIN_BAND: [f64; 2] = [0.5, 2.0];
/// Largest cross gain (x on y, y on x) of a fitted touch-up.
const MAX_CROSS_GAIN: f64 = 0.5;
/// Largest shift of the screen centre by a fitted touch-up, per axis (normalized units).
const MAX_CENTRE_SHIFT: f64 = 0.5;

/// What [`GazeCorrection::fit`] accepts: a map the decoder accepts, orientation kept, per-axis
/// gains within [`GAIN_BAND`] - also along any other direction (the singular values of the
/// linear part: dots along a diagonal give an affine map with ordinary-looking entries that
/// shrinks that diagonal) - cross gains within [`MAX_CROSS_GAIN`], and the screen centre moved
/// by at most [`MAX_CENTRE_SHIFT`] per axis. Beyond that the few dots say the calibration
/// itself is broken (or the dots were not looked at), and a touch-up would hide it while
/// making the estimate, or its error ellipse, wrong by a large factor.
fn plausible_touch_up(c: &GazeCorrection) -> bool {
    let a = c.linear();
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    // Singular values of a 2 x 2: s1² + s2² = sum of squares, s1 s2 = |det|.
    let sq = a.iter().flatten().map(|v| v * v).sum::<f64>();
    let gap = (sq * sq - 4.0 * det * det).max(0.0).sqrt();
    let singular = [((sq + gap) / 2.0).sqrt(), ((sq - gap) / 2.0).max(0.0).sqrt()];
    let in_band = |g: &f64| (GAIN_BAND[0]..=GAIN_BAND[1]).contains(g);
    let centre = c.apply([0.5, 0.5]);
    plausible_matrix(&c.matrix)
        && det > 0.0
        && [a[0][0], a[1][1]].iter().all(in_band)
        && singular.iter().all(in_band)
        && a[0][1].abs() <= MAX_CROSS_GAIN
        && a[1][0].abs() <= MAX_CROSS_GAIN
        && centre.iter().all(|v| (v - 0.5).abs() <= MAX_CENTRE_SHIFT)
}

impl GazeCorrection {
    /// No change.
    pub fn identity() -> Self {
        Self { matrix: [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], kind: CorrectionKind::Offset, dots: 0 }
    }

    /// A pure shift.
    pub fn offset(dx: f64, dy: f64) -> Self {
        Self { matrix: [[dx, 1.0, 0.0], [dy, 0.0, 1.0]], kind: CorrectionKind::Offset, dots: 0 }
    }

    /// Corrected position.
    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let m = &self.matrix;
        [m[0][0] + m[0][1] * p[0] + m[0][2] * p[1], m[1][0] + m[1][1] * p[0] + m[1][2] * p[1]]
    }

    /// Linear part (Jacobian), for transforming covariances: `A Σ Aᵀ`.
    pub fn linear(&self) -> [[f64; 2]; 2] {
        let m = &self.matrix;
        [[m[0][1], m[0][2]], [m[1][1], m[1][2]]]
    }

    /// `A Σ Aᵀ`.
    pub fn transform_cov(&self, c: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
        let a = self.linear();
        let mut ac = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                ac[i][j] = a[i][0] * c[0][j] + a[i][1] * c[1][j];
            }
        }
        let mut out = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                out[i][j] = ac[i][0] * a[j][0] + ac[i][1] * a[j][1];
            }
        }
        out
    }

    /// Fits a correction from `(predicted, target)` pairs, one per dot (e.g. the median
    /// prediction of each touch-up dot). `None` without pairs, with non-finite numbers, or when
    /// the map is not a plausible touch-up: a per-axis gain (or the gain along any direction,
    /// i.e. a singular value of the linear part) outside 0.5..=2, a cross gain beyond
    /// 0.5, the screen centre moved by more than half the screen on an axis, a flipped axis, or
    /// an entry of 10 or more (which [`LandmarkCalibration::from_bytes`] refuses). Such fits
    /// are refused, not clamped; [`TouchUpBuilder::fit`] reports them as
    /// [`TouchUpError::Degenerate`].
    /// Gains are shrunk towards the identity (prior SD 0.15 against a per-dot residual of 0.03),
    /// so [`CorrectionKind::Scale`] / [`CorrectionKind::Affine`] degrade gracefully to an offset
    /// when the dots do not span the screen.
    pub fn fit(kind: CorrectionKind, pairs: &[([f64; 2], [f64; 2])]) -> Option<Self> {
        if pairs.is_empty() || !pairs.iter().all(|(p, t)| p.iter().chain(t).all(|v| v.is_finite())) {
            return None;
        }
        let n = pairs.len() as f64;
        let pm = [pairs.iter().map(|p| p.0[0]).sum::<f64>() / n, pairs.iter().map(|p| p.0[1]).sum::<f64>() / n];
        let tm = [pairs.iter().map(|p| p.1[0]).sum::<f64>() / n, pairs.iter().map(|p| p.1[1]).sum::<f64>() / n];
        let lam = (DOT_RESIDUAL_SD / GAIN_PRIOR_SD).powi(2);
        let mut matrix = [[0.0; 3]; 2];
        for o in 0..2 {
            let e = [f64::from(u8::from(o == 0)), f64::from(u8::from(o == 1))];
            let b: [f64; 2] = match kind {
                CorrectionKind::Offset => e,
                CorrectionKind::Scale => {
                    let sxy: f64 = pairs.iter().map(|p| (p.0[o] - pm[o]) * (p.1[o] - tm[o])).sum();
                    let sxx: f64 = pairs.iter().map(|p| (p.0[o] - pm[o]).powi(2)).sum();
                    let g = (sxy + lam) / (sxx + lam);
                    [g * e[0], g * e[1]]
                }
                CorrectionKind::Affine => {
                    let mut s = [[lam, 0.0], [0.0, lam]];
                    let mut r = [lam * e[0], lam * e[1]];
                    for p in pairs {
                        let d = [p.0[0] - pm[0], p.0[1] - pm[1]];
                        for i in 0..2 {
                            for j in 0..2 {
                                s[i][j] += d[i] * d[j];
                            }
                            r[i] += d[i] * (p.1[o] - tm[o]);
                        }
                    }
                    let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
                    [(s[1][1] * r[0] - s[0][1] * r[1]) / det, (s[0][0] * r[1] - s[1][0] * r[0]) / det]
                }
            };
            matrix[o] = [tm[o] - b[0] * pm[0] - b[1] * pm[1], b[0], b[1]];
        }
        let c = Self { matrix, kind, dots: pairs.len() as u32 };
        // Refused rather than clamped: a clamped gain no longer fits the dots (its offset was
        // fitted for the other gain), so it would be a silent half-correction; a refusal tells
        // the app to recalibrate instead.
        plausible_touch_up(&c).then_some(c)
    }

    pub(crate) fn put(&self, o: &mut Vec<u8>) {
        o.push(self.kind.code());
        o.extend_from_slice(&self.dots.to_le_bytes());
        for v in self.matrix.iter().flatten() {
            o.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub(crate) fn read(b: &[u8]) -> Result<Self, CalibrationDecodeError> {
        if b.len() != CORRECTION_PAYLOAD_LEN {
            return Err(CalibrationDecodeError::Truncated);
        }
        let kind = CorrectionKind::from_code(b[0]).ok_or(CalibrationDecodeError::Invalid("correction kind"))?;
        let dots = u32::from_le_bytes(b[1..5].try_into().expect("4 bytes"));
        let mut matrix = [[0.0; 3]; 2];
        for (k, c) in b[5..].as_chunks::<8>().0.iter().enumerate() {
            matrix[k / 3][k % 3] = f64::from_le_bytes(*c);
        }
        plausible_matrix(&matrix).then_some(Self { matrix, kind, dots }).ok_or(CalibrationDecodeError::Invalid("correction matrix"))
    }

    /// Versioned little-endian encoding with a CRC-32 trailer (66 bytes).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(16 + CORRECTION_PAYLOAD_LEN);
        o.extend_from_slice(CORRECTION_MAGIC);
        o.extend_from_slice(&CORRECTION_FORMAT_VERSION.to_le_bytes());
        self.put(&mut o);
        let crc = crc32(&o);
        o.extend_from_slice(&crc.to_le_bytes());
        o
    }

    /// Decodes [`Self::to_bytes`] output.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CalibrationDecodeError> {
        use CalibrationDecodeError::{BadMagic, Checksum, TrailingBytes, Truncated, UnsupportedVersion};
        if bytes.len() < 8 {
            return Err(Truncated);
        }
        if &bytes[..8] != CORRECTION_MAGIC {
            return Err(BadMagic);
        }
        // The version before any length: another version may have another payload length.
        let Some(version) = bytes.get(8..12) else { return Err(Truncated) };
        let version = u32::from_le_bytes(version.try_into().expect("4 bytes"));
        if version != CORRECTION_FORMAT_VERSION {
            return Err(UnsupportedVersion { found: version, supported: CORRECTION_FORMAT_VERSION });
        }
        if bytes.len() < 16 + CORRECTION_PAYLOAD_LEN {
            return Err(Truncated);
        }
        if bytes.len() > 16 + CORRECTION_PAYLOAD_LEN {
            return Err(TrailingBytes(bytes.len() - 16 - CORRECTION_PAYLOAD_LEN));
        }
        let body = &bytes[..bytes.len() - 4];
        if crc32(body) != u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().expect("4 bytes")) {
            return Err(Checksum);
        }
        Self::read(&body[12..])
    }
}

/// One touch-up dot in a [`TouchUpReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchUpDot {
    /// Dot position.
    pub target: [f32; 2],
    /// Frames used.
    pub samples: usize,
    /// Median prediction minus target before the correction.
    pub before: [f32; 2],
    /// The same after it (in-sample: the dots the correction was fitted on).
    pub after: [f32; 2],
}

/// What [`TouchUpBuilder::fit`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct TouchUpReport {
    /// Per dot, in the order first seen.
    pub dots: Vec<TouchUpDot>,
    /// Kind fitted.
    pub kind: CorrectionKind,
    /// Mean distance of the dots' median predictions from their targets before / after
    /// (normalized screen units; after is in-sample and therefore optimistic).
    pub mean_error_before: f32,
    /// See `mean_error_before`.
    pub mean_error_after: f32,
}

/// Errors of [`TouchUpBuilder::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TouchUpError {
    /// No dot has enough usable frames.
    #[error("no touch-up dot has at least {required} usable frames")]
    NoDots {
        /// Required frames per dot.
        required: usize,
    },
    /// The fitted correction was not finite or not a plausible touch-up (see
    /// [`GazeCorrection::fit`]): the calibration needs redoing, not a touch-up.
    #[error("touch-up correction is degenerate")]
    Degenerate,
}

/// Collects touch-up frames and fits a [`GazeCorrection`] for a calibration.
///
/// Feed it the observations of frames in which the user looked at a dot (skip the first ~0.4 s
/// after the dot appears, as the calibration does); blinks and frames below `min_confidence`
/// are ignored. Predictions use the calibration without any correction it already carries, so
/// the result *replaces* that correction (install it with
/// [`LandmarkCalibration::set_correction`]).
///
/// The predictions must be the ones the tracker makes, so the builder has to use the tracker's
/// head-terms setting ([`crate::LandmarkTrackerConfig::head_terms`]), which the calibration
/// does not carry. Create it with [`crate::LandmarkGazeTracker::touch_up_builder`] (or
/// [`crate::GazeEstimator::touch_up_builder`]), which copies the setting; [`Self::new`]
/// assumes head terms on, and [`Self::with_head_terms`] sets it explicitly.
#[derive(Debug, Clone)]
pub struct TouchUpBuilder {
    calibration: LandmarkCalibration,
    dots: Vec<([f32; 2], Vec<[f64; 2]>)>,
    min_confidence: f32,
    min_samples: usize,
    head_terms: bool,
}

impl TouchUpBuilder {
    /// Builder for `calibration` (its correction is ignored), predicting with head terms on;
    /// frames below confidence 0.3 are ignored and a dot needs 5 usable frames. If the tracker
    /// runs with head terms off, use [`Self::with_head_terms`] or the tracker's
    /// `touch_up_builder`.
    pub fn new(calibration: &LandmarkCalibration) -> Self {
        let mut c = calibration.clone();
        c.set_correction(None);
        Self { calibration: c, dots: Vec::new(), min_confidence: 0.3, min_samples: 5, head_terms: true }
    }

    /// Predicts with the calibration's head-pose terms on or off, as the tracker does
    /// ([`crate::LandmarkTrackerConfig::head_terms`]). Call before adding samples (it clears
    /// any collected so far, which were predicted under the other setting).
    pub fn with_head_terms(mut self, on: bool) -> Self {
        if on != self.head_terms {
            self.dots.clear();
        }
        self.head_terms = on;
        self
    }

    /// Whether predictions use the head-pose terms.
    pub fn head_terms(&self) -> bool {
        self.head_terms
    }

    /// Adds one frame taken while the user looked at `target`. Returns whether it was used.
    /// The observation may come from any reference (only the features are used).
    pub fn add_sample(&mut self, target: [f32; 2], obs: &LandmarkObservation) -> bool {
        if obs.quality.blink || obs.quality.confidence < self.min_confidence || !target.iter().all(|v| v.is_finite()) {
            return false;
        }
        let Some(p) = self.calibration.predict_with_patch(&obs.features, obs.patch.as_ref(), self.head_terms) else { return false };
        let i = match self.dots.iter().position(|d| (d.0[0] - target[0]).abs() < 1e-6 && (d.0[1] - target[1]).abs() < 1e-6) {
            Some(i) => i,
            None => {
                self.dots.push((target, Vec::new()));
                self.dots.len() - 1
            }
        };
        self.dots[i].1.push(p.pos);
        true
    }

    /// Dots with enough usable frames so far.
    pub fn dot_count(&self) -> usize {
        self.dots.iter().filter(|d| d.1.len() >= self.min_samples).count()
    }

    /// Usable frames for `target` so far.
    pub fn samples_for(&self, target: [f32; 2]) -> usize {
        self.dots.iter().find(|d| (d.0[0] - target[0]).abs() < 1e-6 && (d.0[1] - target[1]).abs() < 1e-6).map_or(0, |d| d.1.len())
    }

    /// Per dot with enough frames: (median prediction, target).
    pub fn pairs(&self) -> Vec<([f64; 2], [f64; 2])> {
        let med = |v: &[[f64; 2]], a: usize| {
            let mut s: Vec<f64> = v.iter().map(|p| p[a]).collect();
            s.sort_by(f64::total_cmp);
            let n = s.len();
            if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
        };
        self.dots
            .iter()
            .filter(|d| d.1.len() >= self.min_samples)
            .map(|(t, v)| ([med(v, 0), med(v, 1)], [f64::from(t[0]), f64::from(t[1])]))
            .collect()
    }

    /// Fits the correction (`kind` `None` = [`CorrectionKind::recommended`] for the dot count).
    pub fn fit(&self, kind: Option<CorrectionKind>) -> Result<(GazeCorrection, TouchUpReport), TouchUpError> {
        let pairs = self.pairs();
        if pairs.is_empty() {
            return Err(TouchUpError::NoDots { required: self.min_samples });
        }
        let kind = kind.unwrap_or_else(|| CorrectionKind::recommended(pairs.len()));
        let c = GazeCorrection::fit(kind, &pairs).ok_or(TouchUpError::Degenerate)?;
        let used: Vec<&([f32; 2], Vec<[f64; 2]>)> = self.dots.iter().filter(|d| d.1.len() >= self.min_samples).collect();
        let dots: Vec<TouchUpDot> = pairs
            .iter()
            .zip(&used)
            .map(|((p, t), d)| {
                let q = c.apply(*p);
                TouchUpDot { target: d.0, samples: d.1.len(), before: [(p[0] - t[0]) as f32, (p[1] - t[1]) as f32], after: [(q[0] - t[0]) as f32, (q[1] - t[1]) as f32] }
            })
            .collect();
        let n = dots.len() as f32;
        let report = TouchUpReport {
            kind,
            mean_error_before: dots.iter().map(|d| d.before[0].hypot(d.before[1])).sum::<f32>() / n,
            mean_error_after: dots.iter().map(|d| d.after[0].hypot(d.after[1])).sum::<f32>() / n,
            dots,
        };
        Ok((c, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_offsets_and_affine_maps_and_roundtrips() {
        let truth = |p: [f64; 2]| [0.03 + 1.1 * p[0] + 0.05 * p[1], -0.04 + 0.95 * p[1]];
        let pts = [[0.5, 0.5], [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]];
        let pairs: Vec<([f64; 2], [f64; 2])> = pts.iter().map(|&p| (p, truth(p))).collect();
        // One dot: the offset at that dot.
        let c = GazeCorrection::fit(CorrectionKind::Offset, &pairs[..1]).expect("fit");
        let q = c.apply([0.5, 0.5]);
        let t = truth([0.5, 0.5]);
        assert!((q[0] - t[0]).abs() < 1e-12 && (q[1] - t[1]).abs() < 1e-12);
        // Five dots: close to the true map (shrinkage leaves a little).
        let a = GazeCorrection::fit(CorrectionKind::Affine, &pairs).expect("fit");
        for p in [[0.3, 0.7], [0.8, 0.2]] {
            let (q, t) = (a.apply(p), truth(p));
            assert!((q[0] - t[0]).abs() < 0.01 && (q[1] - t[1]).abs() < 0.01, "{q:?} vs {t:?}");
        }
        // Three collinear dots cannot tilt the map much.
        let line: Vec<([f64; 2], [f64; 2])> = [[0.2, 0.5], [0.5, 0.5], [0.8, 0.5]].iter().map(|&p| (p, [p[0], p[1] + 0.02])).collect();
        let l = GazeCorrection::fit(CorrectionKind::Affine, &line).expect("fit");
        assert!((l.matrix[1][2] - 1.0).abs() < 1e-9 && l.matrix[0][2].abs() < 1e-9, "{:?}", l.matrix);
        let q = l.apply([0.5, 0.1]);
        assert!((q[1] - 0.12).abs() < 1e-9);
        // Covariance transform of the identity is the identity.
        let cov = [[0.01, 0.002], [0.002, 0.03]];
        assert_eq!(GazeCorrection::identity().transform_cov(cov), cov);
        // Round trip and corruption.
        let b = a.to_bytes();
        assert_eq!(b.len(), 16 + CORRECTION_PAYLOAD_LEN);
        assert_eq!(GazeCorrection::from_bytes(&b), Ok(a));
        let mut bad = b.clone();
        bad[20] ^= 1;
        assert_eq!(GazeCorrection::from_bytes(&bad), Err(CalibrationDecodeError::Checksum));
        assert_eq!(GazeCorrection::from_bytes(&b[..10]), Err(CalibrationDecodeError::Truncated));
        assert!(GazeCorrection::fit(CorrectionKind::Offset, &[]).is_none());
        assert!(GazeCorrection::fit(CorrectionKind::Affine, &[([f64::NAN, 0.0], [0.0, 0.0])]).is_none());
    }

    #[test]
    fn a_future_version_is_reported_before_its_length() {
        let c = GazeCorrection::fit(CorrectionKind::Offset, &[([0.52, 0.47], [0.5, 0.5])]).unwrap();
        let mut b = c.to_bytes();
        // Version 2 with a longer payload, and one with a shorter payload.
        b[8] = 2;
        for len in [b.len() - 4 + 20, 20] {
            let mut v = b[..12].to_vec();
            v.resize(len, 0);
            let crc = crc32(&v);
            v.extend_from_slice(&crc.to_le_bytes());
            assert_eq!(GazeCorrection::from_bytes(&v), Err(CalibrationDecodeError::UnsupportedVersion { found: 2, supported: 1 }), "length {}", v.len());
        }
        // Too short to hold a version: truncated; wrong magic first.
        assert_eq!(GazeCorrection::from_bytes(&b[..10]), Err(CalibrationDecodeError::Truncated));
        assert_eq!(GazeCorrection::from_bytes(b"GZLMKCAL\x01\0\0\0"), Err(CalibrationDecodeError::BadMagic));
        assert_eq!(GazeCorrection::from_bytes(&c.to_bytes()[..30]), Err(CalibrationDecodeError::Truncated));
    }

    #[test]
    fn implausible_maps_are_refused_by_the_fit_not_by_the_loader() {
        // Predictions running the wrong way along x: the scale fit would flip the axis (a
        // non-invertible or mirrored linear part makes the covariance singular or meaningless).
        let flipped: Vec<([f64; 2], [f64; 2])> = [0.1, 0.5, 0.9].iter().map(|&x| ([x, 0.5], [1.0 - x, 0.5])).collect();
        assert!(GazeCorrection::fit(CorrectionKind::Scale, &flipped).is_none());
        assert!(GazeCorrection::fit(CorrectionKind::Affine, &flipped).is_none());
        // Predictions far off screen: an offset the calibration format refuses to load.
        assert!(GazeCorrection::fit(CorrectionKind::Offset, &[([15.0, 0.5], [0.5, 0.5])]).is_none());
        // Per-axis gains outside 0.5..=2: predictions spread three times too wide, or squeezed
        // to a quarter along x on a 3 x 3 grid (the shrinkage towards 1 cannot pull that gain
        // under 2 with nine dots).
        let wide: Vec<([f64; 2], [f64; 2])> = [0.1, 0.5, 0.9].iter().map(|&v| ([0.5 + 3.0 * (v - 0.5), 0.5 + 3.0 * (v - 0.5)], [v, v])).collect();
        let narrow: Vec<([f64; 2], [f64; 2])> =
            [0.1, 0.5, 0.9].iter().flat_map(|&x| [0.1, 0.5, 0.9].map(|y| ([0.5 + (x - 0.5) / 4.0, y], [x, y]))).collect();
        for pairs in [&wide, &narrow] {
            assert!(GazeCorrection::fit(CorrectionKind::Scale, pairs).is_none());
            assert!(GazeCorrection::fit(CorrectionKind::Affine, pairs).is_none());
            // An offset alone is still a fine touch-up for the same dots' centre.
            assert!(GazeCorrection::fit(CorrectionKind::Offset, &pairs[1..2]).is_some());
        }
        // A strong cross term (x predicted from y) is not a touch-up.
        let sheared: Vec<([f64; 2], [f64; 2])> =
            [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.5, 0.5]].iter().map(|&t| ([t[0] - 0.8 * (t[1] - 0.5), t[1]], t)).collect();
        assert!(GazeCorrection::fit(CorrectionKind::Affine, &sheared).is_none());
        // Offsets beyond half the screen: refused; just under: accepted.
        assert!(GazeCorrection::fit(CorrectionKind::Offset, &[([1.05, 0.5], [0.5, 0.5])]).is_none());
        assert!(GazeCorrection::fit(CorrectionKind::Offset, &[([0.5, -0.05], [0.5, 0.5])]).is_none());
        assert!(GazeCorrection::fit(CorrectionKind::Offset, &[([0.95, 0.1], [0.5, 0.5])]).is_some());
        // The decoder stays lenient: a stored gain of 3 still loads.
        let old = GazeCorrection { matrix: [[-1.0, 3.0, 0.0], [0.0, 0.0, 1.0]], kind: CorrectionKind::Scale, dots: 3 };
        assert_eq!(GazeCorrection::from_bytes(&old.to_bytes()), Ok(old));
        // Whatever the fit accepts, the loader accepts.
        for pairs in [vec![([0.52, 0.47], [0.5, 0.5])], vec![([0.3, 0.2], [0.1, 0.1]), ([0.6, 0.6], [0.5, 0.5]), ([0.95, 0.9], [0.9, 0.9])]] {
            for kind in [CorrectionKind::Offset, CorrectionKind::Scale, CorrectionKind::Affine] {
                let c = GazeCorrection::fit(kind, &pairs).expect("plausible");
                assert_eq!(GazeCorrection::from_bytes(&c.to_bytes()), Ok(c));
            }
        }
    }
}
