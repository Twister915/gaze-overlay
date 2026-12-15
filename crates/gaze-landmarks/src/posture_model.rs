//! How the calibration treats head pose ([`PostureModel`]).
//!
//! The 2026-12-15 study found that with free head terms, head **pitch** stands in for vertical
//! eye rotation: in the calibration dots the head follows the gaze, so the fit cannot tell a
//! nod from a glance, and a later change of pitch without a change of gaze (leaning back,
//! sitting lower) moves the estimate. Yaw did not show this. The models here constrain pitch
//! (or the whole head) physically, at some cost in same-sitting accuracy; any of them can be
//! refitted from the same pooled samples
//! ([`crate::LandmarkCalibrationBuilder::set_posture_model`]).
//!
//! The default is [`PostureModel::STEADY`], chosen by the rule: among the models whose mean
//! leave-one-run-out error over the same-camera groups (three or more runs) is within 0.01 of
//! the best, take the lowest posture-stress score (pose-weighted error on same-dot pairs from
//! different sittings, counter-rotation shift, and leave-one-run-out error weighted by how far
//! the held-out run's pose is from the training runs), and adopt it if that is at most 0.9 of
//! the free model's. On the 16 recordings of 2026-12-15 (no head-movement phase yet) STEADY had
//! same-camera error 0.112 (free 0.112) and stress 0.081 (free 0.093).

use crate::features::{FeatureSet, Input};

/// Raw prior SD that pins a coefficient at its prior mean (input effectively dropped).
const PINNED_SD: f64 = 1e-4;

/// Treatment of the head-pose inputs (see [`PostureModel`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum HeadModel {
    /// Head yaw and pitch free under their physical priors: the model
    /// before 2026-12-15 ([`PostureModel::SHARP`]).
    Free,
    /// As [`Self::Free`] without head pitch (yaw stays).
    NoPitch,
    /// As [`Self::Free`] with the vertical pitch coefficient (screen heights per radian) under
    /// the prior `N(mean, sd²)`: `mean 0` and a small `sd` shrink it towards zero; a positive
    /// mean ties it to the geometric coupling (a nod of 1 rad moves gaze by about D/H ≈ 1.6
    /// screen heights).
    PitchPrior {
        /// Prior mean, screen heights per radian.
        mean: f32,
        /// Prior SD, screen heights per radian (positive).
        sd: f32,
    },
    /// Geometric gains for both axes: each eye group is replaced by the gaze angles composed of
    /// head rotation, eye-in-head rotation and head position with fixed physical gains
    /// ([`FeatureSet::GEOMETRIC`] + [`FeatureSet::EYE_GAIN`]); the free head terms are dropped.
    Geometric,
    /// Geometric vertically, free horizontally: pitch enters only through the composed
    /// vertical gaze angle (its gain tied to the eye rotation's), while the horizontal axis uses
    /// eye rotation and yaw freely as in [`Self::Free`] (free yaw generalised well).
    #[default]
    GeometricVertical,
}

/// How the calibration treats head pose: the head inputs ([`HeadModel`]) and, optionally,
/// eye-appearance inputs with their pitch-predictable part removed.
///
/// Stored in [`crate::LandmarkCalibrationConfig::posture_model`] and saved with the
/// calibration. [`Self::SHARP`] and [`Self::STEADY`] are the two presets an app can offer
/// ("sharper when I sit still" / "steadier when I move").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostureModel {
    /// Head-pose inputs.
    pub head: HeadModel,
    /// Remove from each appearance component the part that head pitch predicts *within* a
    /// fixation (pooled over every (run, dot) and head-movement group of the training data, so
    /// gaze is constant in each): what a pitch change alone does to the eye's image is not read
    /// as gaze. The slopes are fitted with the calibration and saved with it.
    pub appearance_pitch_free: bool,
}

impl Default for PostureModel {
    /// [Self::STEADY].
    fn default() -> Self {
        Self::STEADY
    }
}

impl PostureModel {
    /// "Sharper when I sit still": the free model, the default before 2026-12-15. Its error is
    /// no worse when the user sits as during calibration, but head pitch stands in for vertical
    /// gaze, so leaning or nodding moves the estimate more.
    pub const SHARP: Self = Self { head: HeadModel::Free, appearance_pitch_free: false };
    /// "Steadier when I move" and the default: geometric vertical axis, free horizontal axis
    /// ([`HeadModel::GeometricVertical`]).
    pub const STEADY: Self = Self { head: HeadModel::GeometricVertical, appearance_pitch_free: false };

    /// Readable name for reports.
    pub fn name(&self) -> String {
        let head = match self.head {
            HeadModel::Free => "free head".to_string(),
            HeadModel::NoPitch => "no pitch".to_string(),
            HeadModel::PitchPrior { mean, sd } => format!("pitch prior {mean:+.2} +- {sd:.2}"),
            HeadModel::Geometric => "geometric".to_string(),
            HeadModel::GeometricVertical => "geometric vertical, free yaw".to_string(),
        };
        if self.appearance_pitch_free { format!("{head}, pitch-free appearance") } else { head }
    }

    /// Whether the fields are usable (finite, positive prior SD).
    pub fn is_valid(&self) -> bool {
        match self.head {
            HeadModel::PitchPrior { mean, sd } => mean.is_finite() && sd.is_finite() && sd > 0.0,
            _ => true,
        }
    }

    /// The configured feature sets as this model fits them (deduplicated, order kept).
    pub(crate) fn feature_sets(&self, sets: &[FeatureSet]) -> Vec<FeatureSet> {
        let eyes = FeatureSet::EYES.bits() | FeatureSet::EYES_SPLIT.bits() | FeatureSet::EYES_H.bits();
        let geo = FeatureSet::GEOMETRIC.bits() | FeatureSet::EYE_GAIN.bits();
        let head = FeatureSet::HEAD_ROTATION.bits() | FeatureSet::HEAD_POSITION.bits();
        let mut out: Vec<FeatureSet> = Vec::new();
        for &s in sets {
            let b = s.bits();
            let mapped = match self.head {
                HeadModel::Free | HeadModel::NoPitch | HeadModel::PitchPrior { .. } => Some(s),
                HeadModel::Geometric => {
                    let nb = if b & eyes != 0 { (b & !eyes & !head) | geo } else { b & !head };
                    FeatureSet::from_bits(nb)
                }
                HeadModel::GeometricVertical => {
                    let nb = if b & eyes != 0 { (b & !eyes & !FeatureSet::HEAD_POSITION.bits()) | geo } else { b & !FeatureSet::HEAD_POSITION.bits() };
                    FeatureSet::from_bits(nb)
                }
            };
            if let Some(m) = mapped
                && !out.contains(&m)
            {
                out.push(m);
            }
        }
        out
    }

    /// Prior SD and mean of every input's raw coefficient `[x, y]` under this model.
    pub(crate) fn priors(&self, inputs: &[Input]) -> Priors {
        let pinned = [PINNED_SD; 2];
        let mut sd: Vec<[f64; 2]> = inputs.iter().map(|i| i.prior_sd()).collect();
        let mut mean = vec![[0.0; 2]; inputs.len()];
        for (j, &input) in inputs.iter().enumerate() {
            match (self.head, input) {
                (HeadModel::NoPitch | HeadModel::GeometricVertical, Input::Pitch) => sd[j] = pinned,
                (HeadModel::PitchPrior { mean: m, sd: s }, Input::Pitch) => {
                    sd[j][1] = f64::from(s);
                    mean[j][1] = f64::from(m);
                }
                (HeadModel::GeometricVertical, Input::AngleX) => sd[j] = pinned,
                (HeadModel::GeometricVertical, Input::EyeX) => sd[j] = [f64::INFINITY; 2],
                _ => {}
            }
        }
        Priors { sd, mean }
    }

    /// Encoded size of [`Self::put`].
    pub(crate) const PAYLOAD_LEN: usize = 10;

    pub(crate) fn put(&self, o: &mut Vec<u8>) {
        let (kind, a, b) = match self.head {
            HeadModel::Free => (0u8, 0.0f32, 0.0f32),
            HeadModel::NoPitch => (1, 0.0, 0.0),
            HeadModel::PitchPrior { mean, sd } => (2, mean, sd),
            HeadModel::Geometric => (3, 0.0, 0.0),
            HeadModel::GeometricVertical => (4, 0.0, 0.0),
        };
        o.push(kind);
        o.push(u8::from(self.appearance_pitch_free));
        o.extend_from_slice(&a.to_le_bytes());
        o.extend_from_slice(&b.to_le_bytes());
    }

    pub(crate) fn read(b: &[u8]) -> Option<Self> {
        if b.len() != Self::PAYLOAD_LEN || b[1] > 1 {
            return None;
        }
        let f = |k: usize| f32::from_le_bytes(b[k..k + 4].try_into().expect("4 bytes"));
        let head = match b[0] {
            0 => HeadModel::Free,
            1 => HeadModel::NoPitch,
            2 => HeadModel::PitchPrior { mean: f(2), sd: f(6) },
            3 => HeadModel::Geometric,
            4 => HeadModel::GeometricVertical,
            _ => return None,
        };
        Some(Self { head, appearance_pitch_free: b[1] == 1 }).filter(Self::is_valid)
    }
}

/// Per-input prior of the raw coefficients (see [`crate::ridge::Normal::solve`]).
pub(crate) struct Priors {
    pub sd: Vec<[f64; 2]>,
    pub mean: Vec<[f64; 2]>,
}

/// Within-fixation slopes of the appearance scores on head pitch (see
/// [`PostureModel::appearance_pitch_free`]): `rows` of the row-major design `x` (`p` columns,
/// the last `k` are appearance scores), grouped by `group` (constant gaze within a group),
/// weighted by `w`; ridge `(0.01 rad)²` per unit weight against noise in short fixations.
pub(crate) fn pitch_slopes(x: &[f64], p: usize, k: usize, pitch: &[f64], w: &[f64], group: &[u64], rows: &[usize]) -> Option<Vec<f64>> {
    // Ordered map: the sums below run in a fixed order, so the same samples give the same
    // slopes bit for bit (a HashMap's per-instance random order did not).
    use std::collections::BTreeMap;
    // Per group: Σw, Σw·p, Σw·a, Σw·p², Σw·p·a.
    type Acc = (f64, f64, Vec<f64>, f64, Vec<f64>);
    let mut acc: BTreeMap<u64, Acc> = BTreeMap::new();
    for &i in rows {
        let e = acc.entry(group[i]).or_insert_with(|| (0.0, 0.0, vec![0.0; k], 0.0, vec![0.0; k]));
        let (wi, pi) = (w[i], pitch[i]);
        e.0 += wi;
        e.1 += wi * pi;
        e.3 += wi * pi * pi;
        for j in 0..k {
            let a = x[i * p + p - k + j];
            e.2[j] += wi * a;
            e.4[j] += wi * pi * a;
        }
    }
    let (mut sxx, mut wsum) = (0.0, 0.0);
    let mut sxy = vec![0.0; k];
    for (sw, sp, sa, spp, spa) in acc.values() {
        if *sw <= 0.0 {
            continue;
        }
        wsum += sw;
        sxx += spp - sp * sp / sw;
        for j in 0..k {
            sxy[j] += spa[j] - sp * sa[j] / sw;
        }
    }
    let denom = sxx + wsum * 0.01f64.powi(2);
    let out: Vec<f64> = sxy.iter().map(|v| v / denom).collect();
    (denom > 0.0 && out.iter().all(|v| v.is_finite())).then_some(out)
}

/// Subtracts `slopes[j]·pitch` from the appearance columns of one row (`row.len()` = `p`).
pub(crate) fn remove_pitch(row: &mut [f64], slopes: &[f64], pitch: f64) {
    let off = row.len() - slopes.len();
    for (v, s) in row[off..].iter_mut().zip(slopes) {
        *v -= s * pitch;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_sets_priors_and_roundtrips() {
        let base = FeatureSet::EYES | FeatureSet::OPENNESS;
        let sets = FeatureSet::default_preference();
        assert_eq!(PostureModel::SHARP.feature_sets(&sets), sets);
        let g = PostureModel { head: HeadModel::Geometric, appearance_pitch_free: false }.feature_sets(&sets);
        let geo = FeatureSet::GEOMETRIC | FeatureSet::EYE_GAIN | FeatureSet::OPENNESS;
        assert_eq!(g, vec![geo | FeatureSet::APPEARANCE, geo]);
        let v = PostureModel::STEADY.feature_sets(&[base | FeatureSet::HEAD_ROTATION]);
        assert_eq!(v, vec![geo | FeatureSet::HEAD_ROTATION]);
        let inputs = v[0].inputs();
        let pr = PostureModel::STEADY.priors(&inputs);
        let at = |i: Input| inputs.iter().position(|&x| x == i).unwrap();
        assert!(pr.sd[at(Input::Pitch)][1] < 1e-3 && pr.sd[at(Input::AngleX)][0] < 1e-3);
        assert!(pr.sd[at(Input::EyeX)][0].is_infinite() && pr.sd[at(Input::Yaw)][0] == 1.5);
        let pp = PostureModel { head: HeadModel::PitchPrior { mean: 1.6, sd: 0.2 }, appearance_pitch_free: true };
        let inputs = (base | FeatureSet::HEAD_ROTATION).inputs();
        let j = inputs.iter().position(|&x| x == Input::Pitch).unwrap();
        let pr = pp.priors(&inputs);
        assert!(pr.mean[j][0] == 0.0 && (pr.mean[j][1] - 1.6).abs() < 1e-6);
        assert!((pr.sd[j][1] - 0.2).abs() < 1e-6 && pr.sd[j][0] == 0.6);
        for m in [PostureModel::SHARP, PostureModel::STEADY, pp, PostureModel { head: HeadModel::NoPitch, appearance_pitch_free: false }] {
            let mut o = Vec::new();
            m.put(&mut o);
            assert_eq!(o.len(), PostureModel::PAYLOAD_LEN);
            assert_eq!(PostureModel::read(&o), Some(m));
        }
        assert_eq!(PostureModel::read(&[9, 0, 0, 0, 0, 0, 0, 0, 0, 0]), None);
    }

    #[test]
    fn pitch_slopes_are_within_fixation() {
        // Two fixations at different pitch levels with a gaze-driven score difference between
        // them (not a pitch effect), and inside each a pure pitch effect of slope 2.
        let (p, k) = (3, 2);
        let mut x = Vec::new();
        let (mut pitch, mut w, mut group) = (Vec::new(), Vec::new(), Vec::new());
        for (gi, (p0, gaze)) in [(0.0, 0.0), (0.3, 5.0)].into_iter().enumerate() {
            for s in 0..20 {
                let dp = 0.02 * (f64::from(s) - 9.5) / 10.0;
                x.extend([1.0, gaze + 2.0 * dp, -gaze]);
                pitch.push(p0 + dp);
                w.push(1.0);
                group.push(gi as u64);
            }
        }
        let rows: Vec<usize> = (0..40).collect();
        let s = pitch_slopes(&x, p, k, &pitch, &w, &group, &rows).unwrap();
        // Shrunk a little by the ridge, and the between-fixation gaze difference ignored.
        assert!(s[0] > 0.5 && s[0] < 2.01 && s[1].abs() < 1e-9, "{s:?}");
        let mut row = [1.0, 2.0, 3.0];
        remove_pitch(&mut row, &[1.0, 0.5], 2.0);
        assert_eq!(row, [1.0, 0.0, 2.0]);
    }
}
