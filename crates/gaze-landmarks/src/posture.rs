//! Geometric compensation of the user's posture (head translation and distance) with gains fixed
//! by geometry instead of fitted (the calibration dots hardly move the head independently of
//! the target, so free head-position terms cannot be identified from them).
//!
//! A gaze model maps eye and head *directions* to the screen; the screen point is the head's
//! own position plus distance × direction. When the head moves by `d` cm parallel to the
//! screen, the same direction lands `d` cm further along; when it comes closer, the same
//! direction lands closer to the point in front of the eyes. With the eye span (outer eye
//! corners, about 9 cm) as the ruler, the head's image position gives `d` in cm and its image
//! size the distance ratio; the screen's physical size turns cm into screen units. Training
//! targets are mapped to the calibration's reference posture, predictions back to the current
//! posture:
//!
//! `screen = c + shift + k·(model − c)`, `shift = [−dx/W, +dy/H]`, `k = D/D_ref`
//!
//! with `c` the screen centre (the point in front of the eyes, approximately), `dx` towards
//! image right (the user's left, so the screen point moves left), `dy` down.
//!
//! Off by default and not recommended: on held-out runs it made every group worse (see
//! [`crate::LandmarkCalibrationConfig::posture`]). The fitted eye and appearance terms already
//! absorb most of a real head translation, so adding the full geometric shift over-corrects.

use crate::features::{LandmarkFeatures, POSITION_GAIN};
use crate::gaze::LandmarkReference;

/// Settings of the geometric posture compensation ([`crate::LandmarkCalibrationConfig::posture`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostureCompensation {
    /// Physical screen width and height, cm (the area the normalized coordinates span).
    pub screen_cm: [f32; 2],
    /// Outer eye-corner distance, cm (adults about 8.5-9.5; an interpupillary distance of
    /// 6.3 cm is about 0.7 of it).
    pub eye_span_cm: f32,
    /// Compensate head translation parallel to the screen.
    pub translation: bool,
    /// Compensate the distance to the screen (contraction about the screen centre).
    pub distance: bool,
    /// Add the camera's ray angle to the head yaw / pitch inputs (a head off the camera axis
    /// looks turned by that angle to a face model working on a crop).
    pub ray_angle: bool,
}

impl Default for PostureCompensation {
    /// A 30 inch 16:9 screen (the middle of the 27-32 inch range of a 3840 x 2160 monitor at
    /// 150 % scaling), 9 cm eye span, translation and distance compensated, no ray angle.
    fn default() -> Self {
        Self::for_diagonal(30.0, [16.0, 9.0])
    }
}

impl PostureCompensation {
    /// For a screen of `inches` diagonal and `aspect` (e.g. `[16, 9]`), with the other defaults.
    pub fn for_diagonal(inches: f32, aspect: [f32; 2]) -> Self {
        let d = aspect[0].hypot(aspect[1]).max(1e-3);
        let cm = 2.54 * inches;
        Self { screen_cm: [cm * aspect[0] / d, cm * aspect[1] / d], eye_span_cm: 9.0, translation: true, distance: true, ray_angle: false }
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.screen_cm.iter().chain([&self.eye_span_cm]).all(|v| v.is_finite() && *v > 0.0)
    }
}

/// Compensation with its reference posture (that of the calibration).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PostureFrame {
    pub comp: PostureCompensation,
    /// Reference head position (frame units), `ln(eye span / frame width)` and frame aspect
    /// (height / width).
    pub head: [f32; 2],
    pub log_scale: f32,
    pub aspect: f32,
}

pub(crate) const POSTURE_PAYLOAD_LEN: usize = 1 + 3 * 4 + 4 * 4;

impl PostureFrame {
    pub fn new(comp: PostureCompensation, r: &LandmarkReference) -> Self {
        let fw = r.frame_size[0].max(1) as f32;
        Self { comp, head: r.head_position, log_scale: (r.eye_span.max(1e-3) / fw).ln(), aspect: r.frame_size[1] as f32 / fw }
    }

    /// `(shift, k)` of the frame with features `f` (see the module docs).
    fn map(&self, f: &LandmarkFeatures) -> ([f64; 2], f64) {
        let c = &self.comp;
        let shift = if c.translation {
            let fw_cm = f64::from(c.eye_span_cm) * f64::from(f.yaw).cos().max(0.3) / f64::from(f.log_scale).exp();
            let dx = f64::from(f.head_position[0] - self.head[0]) * fw_cm;
            let dy = f64::from(f.head_position[1] - self.head[1]) * fw_cm * f64::from(self.aspect);
            [-dx / f64::from(c.screen_cm[0]), dy / f64::from(c.screen_cm[1])]
        } else {
            [0.0; 2]
        };
        let k = if c.distance { f64::from(self.log_scale - f.log_scale).exp() } else { 1.0 };
        (shift, k)
    }

    /// Features as the model sees them (ray angle added to yaw / pitch when configured).
    pub fn features(&self, f: &LandmarkFeatures) -> LandmarkFeatures {
        let mut g = *f;
        if self.comp.ray_angle {
            g.yaw += (POSITION_GAIN[0] * f64::from(f.head_position[0] - self.head[0])) as f32;
            g.pitch += (POSITION_GAIN[1] * f64::from(f.head_position[1] - self.head[1])) as f32;
        }
        g
    }

    /// Screen target of a frame → the target in the reference posture.
    pub fn reference_target(&self, f: &LandmarkFeatures, y: [f64; 2]) -> [f64; 2] {
        let (s, k) = self.map(f);
        [0.5 + (y[0] - 0.5 - s[0]) / k, 0.5 + (y[1] - 0.5 - s[1]) / k]
    }

    /// Model output (reference posture) → screen position for the frame; also the gain `k`.
    pub fn screen_point(&self, f: &LandmarkFeatures, p: [f64; 2]) -> ([f64; 2], f64) {
        let (s, k) = self.map(f);
        ([0.5 + s[0] + k * (p[0] - 0.5), 0.5 + s[1] + k * (p[1] - 0.5)], k)
    }

    pub fn put(&self, o: &mut Vec<u8>) {
        let c = &self.comp;
        o.push(u8::from(c.translation) | (u8::from(c.distance) << 1) | (u8::from(c.ray_angle) << 2));
        for v in [c.screen_cm[0], c.screen_cm[1], c.eye_span_cm, self.head[0], self.head[1], self.log_scale, self.aspect] {
            o.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn read(b: &[u8]) -> Option<Self> {
        if b.len() != POSTURE_PAYLOAD_LEN || b[0] > 7 {
            return None;
        }
        let v: Vec<f32> = b[1..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let comp = PostureCompensation { screen_cm: [v[0], v[1]], eye_span_cm: v[2], translation: b[0] & 1 != 0, distance: b[0] & 2 != 0, ray_angle: b[0] & 4 != 0 };
        let p = Self { comp, head: [v[3], v[4]], log_scale: v[5], aspect: v[6] };
        (comp.is_valid() && v.iter().all(|x| x.is_finite()) && p.aspect > 0.0).then_some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_translation_and_distance_map_consistently() {
        let r = LandmarkReference { id: 1, frame_size: [1920, 1080], openness: [0.3; 2], eye_span: 165.0, pose: [0.0; 3], head_position: [0.6, 0.6] };
        let p = PostureFrame::new(PostureCompensation::default(), &r);
        let mut f = LandmarkFeatures { head_position: [0.6, 0.6], log_scale: (165.0f32 / 1920.0).ln(), ..LandmarkFeatures::default() };
        // At the reference posture nothing changes.
        let (s, k) = p.screen_point(&f, [0.3, 0.7]);
        assert!((s[0] - 0.3).abs() < 1e-6 && (s[1] - 0.7).abs() < 1e-6 && (k - 1.0).abs() < 1e-6);
        // 100 px to image right at 165 px per 9 cm = 5.45 cm to the user's left: the screen point
        // moves left by 5.45 / 66.4 of the width.
        f.head_position[0] += 100.0 / 1920.0;
        let (s, _) = p.screen_point(&f, [0.5, 0.5]);
        assert!((s[0] - (0.5 - 100.0 / 165.0 * 9.0 / 66.41)).abs() < 1e-3, "{s:?}");
        // Round trip.
        f.log_scale += 0.1;
        let y = [0.2, 0.9];
        let back = p.screen_point(&f, p.reference_target(&f, y)).0;
        assert!((back[0] - y[0]).abs() < 1e-9 && (back[1] - y[1]).abs() < 1e-9);
        // Closer (larger eye span): contraction about the centre.
        let mut g = LandmarkFeatures { head_position: [0.6, 0.6], log_scale: (165.0f32 / 1920.0).ln() + 0.1, ..LandmarkFeatures::default() };
        let (s, k) = p.screen_point(&g, [0.9, 0.5]);
        assert!(k < 1.0 && s[0] < 0.9 && s[0] > 0.5);
        g.head_position[0] = 0.7;
        assert_eq!(p.features(&g).yaw, 0.0);
        let mut b = Vec::new();
        p.put(&mut b);
        assert_eq!(b.len(), POSTURE_PAYLOAD_LEN);
        assert_eq!(PostureFrame::read(&b), Some(p));
    }
}
