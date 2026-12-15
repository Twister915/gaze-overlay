//! 4x4 transforms as they travel on the wire: 16 `f32` in column-major order (simd's
//! `columns.0.x, columns.0.y, columns.0.z, columns.0.w, columns.1.x, ...`), acting on column
//! vectors, translation in elements 12, 13, 14.

/// A column-major 4x4 matrix.
pub type Mat4 = [f32; 16];

/// The identity transform.
pub const IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Element at `row`, `col`.
pub fn at(m: &Mat4, row: usize, col: usize) -> f32 {
    m[col * 4 + row]
}

/// `a * b` (apply `b`, then `a`).
pub fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = (0..4).map(|k| at(a, row, k) * at(b, k, col)).sum();
        }
    }
    out
}

/// `m * (p, 1)`, dropping w (affine transforms only).
pub fn transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    let mut out = [0f32; 3];
    for (row, o) in out.iter_mut().enumerate() {
        *o = at(m, row, 0) * p[0] + at(m, row, 1) * p[1] + at(m, row, 2) * p[2] + at(m, row, 3);
    }
    out
}

/// `m * (v, 0)`: a direction, without translation.
pub fn transform_direction(m: &Mat4, v: [f32; 3]) -> [f32; 3] {
    let mut out = [0f32; 3];
    for (row, o) in out.iter_mut().enumerate() {
        *o = at(m, row, 0) * v[0] + at(m, row, 1) * v[1] + at(m, row, 2) * v[2];
    }
    out
}

/// Inverse of a rigid transform (rotation and translation, no scale): `[R t] -> [R^T -R^T t]`.
pub fn rigid_inverse(m: &Mat4) -> Mat4 {
    let mut out = IDENTITY;
    for row in 0..3 {
        for col in 0..3 {
            out[col * 4 + row] = at(m, col, row);
        }
    }
    let t = translation(m);
    for row in 0..3 {
        out[12 + row] = -(0..3).map(|k| at(&out, row, k) * t[k]).sum::<f32>();
    }
    out
}

/// The translation part (elements 12, 13, 14).
pub fn translation(m: &Mat4) -> [f32; 3] {
    [m[12], m[13], m[14]]
}

/// Which way the phone is held, from gravity in ARKit camera space (see the spec, section
/// "Orientation"). `None` when gravity is too weak to tell or no axis dominates clearly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseOrientation {
    /// Upright, front camera at the top.
    Portrait,
    /// Upside down, front camera at the bottom.
    PortraitUpsideDown,
    /// On its side with the front camera on the left (as `UIDeviceOrientation.landscapeLeft`).
    LandscapeCameraLeft,
    /// On its side with the front camera on the right (`UIDeviceOrientation.landscapeRight`).
    LandscapeCameraRight,
    /// Lying flat, screen up.
    FaceUp,
    /// Lying flat, screen down.
    FaceDown,
}

/// Classifies `gravity` (camera space, in g): the axis holding most of it must carry at least
/// 0.8 of its length.
pub fn coarse_orientation(gravity: [f32; 3]) -> Option<CoarseOrientation> {
    let norm = (gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]).sqrt();
    if !norm.is_finite() || norm < 0.5 {
        return None;
    }
    let g = [gravity[0] / norm, gravity[1] / norm, gravity[2] / norm];
    let (axis, value) = g
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(i, v)| (i, *v))?;
    if value.abs() < 0.8 {
        return None;
    }
    Some(match (axis, value > 0.0) {
        (0, true) => CoarseOrientation::Portrait,
        (0, false) => CoarseOrientation::PortraitUpsideDown,
        (1, false) => CoarseOrientation::LandscapeCameraLeft,
        (1, true) => CoarseOrientation::LandscapeCameraRight,
        (2, false) => CoarseOrientation::FaceUp,
        _ => CoarseOrientation::FaceDown,
    })
}

impl CoarseOrientation {
    /// The name used in the spec and the test vectors.
    pub fn name(self) -> &'static str {
        match self {
            Self::Portrait => "portrait",
            Self::PortraitUpsideDown => "portrait_upside_down",
            Self::LandscapeCameraLeft => "landscape_camera_left",
            Self::LandscapeCameraRight => "landscape_camera_right",
            Self::FaceUp => "face_up",
            Self::FaceDown => "face_down",
        }
    }
}

/// Converts Core Motion's `CMDeviceMotion.gravity` (device frame: x to the right and y to
/// the top in portrait, z out of the screen) to ARKit camera space. Reference for the phone
/// implementation and the test vectors: `(-g.y, g.x, g.z)`.
pub fn core_motion_gravity_to_camera(g: [f32; 3]) -> [f32; 3] {
    // Adding 0.0 turns -0.0 into 0.0, so a zero component is never written as "-0".
    [-g[1] + 0.0, g[0] + 0.0, g[2] + 0.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul_and_transform() {
        // Rotation of +90 degrees about z, then translation (1, 2, 3).
        let r: Mat4 = [
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 1.0,
        ];
        assert_eq!(transform_point(&r, [1.0, 0.0, 0.0]), [1.0, 3.0, 3.0]);
        assert_eq!(transform_direction(&r, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        assert_eq!(mul(&IDENTITY, &r), r);
        assert_eq!(mul(&r, &IDENTITY), r);
        let rr = mul(&r, &r);
        assert_eq!(transform_direction(&rr, [1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0]);
        assert_eq!(translation(&rr), [-1.0, 3.0, 6.0]);
        assert_eq!(mul(&rigid_inverse(&r), &r), IDENTITY);
        assert_eq!(mul(&r, &rigid_inverse(&r)), IDENTITY);
    }

    #[test]
    fn orientation_from_core_motion() {
        let cases = [
            ([0.0, -1.0, 0.0], CoarseOrientation::Portrait),
            ([0.0, 1.0, 0.0], CoarseOrientation::PortraitUpsideDown),
            ([-1.0, 0.0, 0.0], CoarseOrientation::LandscapeCameraLeft),
            ([1.0, 0.0, 0.0], CoarseOrientation::LandscapeCameraRight),
            ([0.0, 0.0, -1.0], CoarseOrientation::FaceUp),
            ([0.0, 0.0, 1.0], CoarseOrientation::FaceDown),
        ];
        for (device, expected) in cases {
            assert_eq!(
                coarse_orientation(core_motion_gravity_to_camera(device)),
                Some(expected)
            );
        }
        assert_eq!(coarse_orientation([0.7, 0.7, 0.0]), None);
        assert_eq!(coarse_orientation([0.1, 0.0, 0.0]), None);
        assert_eq!(coarse_orientation([f32::NAN, 0.0, 0.0]), None);
    }
}
