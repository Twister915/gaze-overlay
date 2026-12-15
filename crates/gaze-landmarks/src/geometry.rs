//! Crop geometry: the rotated square the model sees, and its exact inverse.
//!
//! Coordinate convention used throughout this crate: image coordinates are *pixel-index*
//! coordinates, `(0, 0)` is the centre of the top-left pixel and `(w - 1, h - 1)` the centre of
//! the bottom-right one (the OpenCV convention). A `FaceBox` describes pixel *edges* (its left
//! edge `x` is the left edge of pixel column `x`), so its centre in index coordinates is
//! `x + w / 2 - 0.5`.
//!
//! The model's crop is described by normalised coordinates `(u, v)` in `[0, 1]^2` spanning the
//! whole extent of the crop (MediaPipe convention: tensor pixel `i` of `N` is centred on
//! `u = (i + 0.5) / N`, and a landmark output `x / N` is a position in that same extent).

use gaze_types::FaceBox;

/// A square region of the image, rotated by `angle`, that is resampled into the model input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotatedRect {
    /// Centre, image index coordinates.
    pub cx: f32,
    /// Centre, image index coordinates.
    pub cy: f32,
    /// Side length in image pixels.
    pub size: f32,
    /// Direction of the crop's +u axis in the image, radians, measured from image +x towards
    /// image +y (clockwise on screen, since y points down). 0 = upright crop. A head rolled so
    /// that the subject's left eye (image right) is lower than the right eye has a positive angle.
    pub angle: f32,
}

impl RotatedRect {
    /// Unit vectors of the crop's u and v axes in image coordinates.
    #[inline]
    pub fn axes(&self) -> ([f32; 2], [f32; 2]) {
        let (s, c) = self.angle.sin_cos();
        ([c, s], [-s, c])
    }

    /// Normalised crop coordinates to image coordinates.
    #[inline]
    pub fn crop_to_image(&self, u: f32, v: f32) -> [f32; 2] {
        let (eu, ev) = self.axes();
        let a = (u - 0.5) * self.size;
        let b = (v - 0.5) * self.size;
        [self.cx + a * eu[0] + b * ev[0], self.cy + a * eu[1] + b * ev[1]]
    }

    /// Image coordinates to normalised crop coordinates (exact inverse of [`Self::crop_to_image`]).
    #[inline]
    pub fn image_to_crop(&self, x: f32, y: f32) -> [f32; 2] {
        let (eu, ev) = self.axes();
        let dx = x - self.cx;
        let dy = y - self.cy;
        let inv = 1.0 / self.size;
        [0.5 + (dx * eu[0] + dy * eu[1]) * inv, 0.5 + (dx * ev[0] + dy * ev[1]) * inv]
    }

    /// `true` if all fields are finite and the size is positive.
    pub fn is_valid(&self) -> bool {
        [self.cx, self.cy, self.size, self.angle].iter().all(|v| v.is_finite()) && self.size > 1.0
    }
}

/// Initial crop from a Windows `FaceDetector` box (no rotation known yet).
///
/// The Windows detector returns a tight portrait box (about forehead to chin). MediaPipe's
/// landmark model was trained on crops built from its landmarks' bounding box scaled by 1.5;
/// `scale` and `center_dy` (fraction of box height, + = down) map one onto the other. The
/// defaults (see [`crate::DetectorOptions`]) were measured on recorded frames by comparing this
/// crop with the landmark-derived crop of the same frame.
pub fn rect_from_face_box(face: &FaceBox, scale: f32, center_dy: f32) -> RotatedRect {
    RotatedRect {
        cx: face.x + face.w * 0.5 - 0.5,
        cy: face.y + face.h * (0.5 + center_dy) - 0.5,
        size: face.w.max(face.h) * scale,
        angle: 0.0,
    }
}

/// MediaPipe's landmarks-to-ROI rule (`face_landmarks_to_roi`): axis-aligned bounding box of the
/// landmarks, rotation from the eye line (`start` → `end` landmark, target angle 0), then the box
/// is rotated about its centre, made square on its long side and scaled by `scale` (1.5).
pub fn rect_from_points(points: impl Iterator<Item = [f32; 2]> + Clone, start: [f32; 2], end: [f32; 2], scale: f32) -> Option<RotatedRect> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for [x, y] in points {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    if !(x1 > x0 && y1 > y0) {
        return None;
    }
    let angle = (end[1] - start[1]).atan2(end[0] - start[0]);
    let r = RotatedRect {
        cx: (x0 + x1) * 0.5,
        cy: (y0 + y1) * 0.5,
        size: (x1 - x0).max(y1 - y0) * scale,
        angle: if angle.is_finite() { angle } else { 0.0 },
    };
    r.is_valid().then_some(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 2], b: [f32; 2], tol: f32) -> bool {
        (a[0] - b[0]).abs() <= tol && (a[1] - b[1]).abs() <= tol
    }

    #[test]
    fn upright_mapping() {
        let r = RotatedRect { cx: 100.0, cy: 50.0, size: 40.0, angle: 0.0 };
        assert_eq!(r.crop_to_image(0.5, 0.5), [100.0, 50.0]);
        assert_eq!(r.crop_to_image(0.0, 0.0), [80.0, 30.0]);
        assert_eq!(r.crop_to_image(1.0, 1.0), [120.0, 70.0]);
        assert_eq!(r.image_to_crop(120.0, 30.0), [1.0, 0.0]);
    }

    #[test]
    fn rotation_direction_and_inverse() {
        // 90 degrees: crop +u points along image +y (down), crop +v along image -x.
        let r = RotatedRect { cx: 10.0, cy: 20.0, size: 2.0, angle: std::f32::consts::FRAC_PI_2 };
        assert!(close(r.crop_to_image(1.0, 0.5), [10.0, 21.0], 1e-5));
        assert!(close(r.crop_to_image(0.5, 1.0), [9.0, 20.0], 1e-5));
        // Round trip at many angles and points.
        for k in 0..24 {
            let r = RotatedRect { cx: 640.0, cy: 360.0, size: 333.0, angle: k as f32 * 0.29 - 3.0 };
            for &(u, v) in &[(0.0, 0.0), (0.3, 0.9), (1.0, 0.2), (0.5, 0.5), (-0.2, 1.3)] {
                let p = r.crop_to_image(u, v);
                let q = r.image_to_crop(p[0], p[1]);
                assert!(close(q, [u, v], 1e-5), "{k} {u} {v} -> {q:?}");
            }
        }
    }

    #[test]
    fn face_box_centre_uses_index_coordinates() {
        let b = FaceBox { x: 100.0, y: 200.0, w: 200.0, h: 260.0 };
        let r = rect_from_face_box(&b, 1.5, 0.0);
        assert_eq!((r.cx, r.cy, r.size, r.angle), (199.5, 329.5, 390.0, 0.0));
        let r = rect_from_face_box(&b, 1.0, 0.1);
        assert_eq!(r.cy, 200.0 + 260.0 * 0.6 - 0.5);
    }

    #[test]
    fn rect_from_points_matches_mediapipe_rule() {
        let pts = [[10.0, 10.0], [30.0, 10.0], [20.0, 40.0]];
        let r = rect_from_points(pts.iter().copied(), [10.0, 10.0], [30.0, 10.0], 1.5).unwrap();
        assert_eq!((r.cx, r.cy, r.size, r.angle), (20.0, 25.0, 45.0, 0.0));
        // Eye line tilted down to the right: positive angle.
        let r = rect_from_points(pts.iter().copied(), [10.0, 10.0], [30.0, 30.0], 1.5).unwrap();
        assert!((r.angle - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        assert!(rect_from_points([[1.0, 1.0]].iter().copied(), [0.0, 0.0], [1.0, 0.0], 1.5).is_none());
        assert!(rect_from_points([[f32::NAN, 1.0], [3.0, 4.0]].iter().copied(), [0.0, 0.0], [1.0, 0.0], 1.5).is_none());
    }
}
