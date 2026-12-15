//! The 468-point MediaPipe face mesh: index tables, output decoding and derived geometry.
//!
//! "Left" and "right" are the *subject's* (MediaPipe's convention): with an unmirrored webcam
//! the subject's right eye appears on the image's left.

use crate::geometry::RotatedRect;

/// Number of mesh points.
pub const MESH_POINTS: usize = 468;

/// Indices of one eye's contour in the mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EyeIndices {
    /// Outer (temporal) corner.
    pub outer: usize,
    /// Inner (nasal) corner.
    pub inner: usize,
    /// Upper lid margin, outer to inner.
    pub upper: [usize; 7],
    /// Lower lid margin, outer to inner.
    pub lower: [usize; 7],
}

/// Subject's right eye (image left).
pub const RIGHT_EYE: EyeIndices = EyeIndices {
    outer: 33,
    inner: 133,
    upper: [246, 161, 160, 159, 158, 157, 173],
    lower: [7, 163, 144, 145, 153, 154, 155],
};

/// Subject's left eye (image right).
pub const LEFT_EYE: EyeIndices = EyeIndices {
    outer: 263,
    inner: 362,
    upper: [466, 388, 387, 386, 385, 384, 398],
    lower: [249, 390, 373, 374, 380, 381, 382],
};

/// Nose tip.
pub const NOSE_TIP: usize = 1;
/// Nose bridge between the eyes (glabella / sellion region).
pub const NOSE_BRIDGE: usize = 168;
/// Top of the face oval (forehead centre).
pub const FOREHEAD: usize = 10;
/// Bottom of the face oval (chin).
pub const CHIN: usize = 152;
/// Subject's right face edge at cheekbone height.
pub const RIGHT_CHEEK: usize = 234;
/// Subject's left face edge at cheekbone height.
pub const LEFT_CHEEK: usize = 454;

/// Face oval, in order (for drawing).
pub const FACE_OVAL: [usize; 36] = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

/// Decodes the model's `landmarks` output (`468 x 3`, normalised to the crop: x, y in `[0, 1]`
/// over the crop extent, z in the same unit as x) into image coordinates. z is converted to
/// image pixels (relative depth; smaller = closer to the camera, origin near the face centre).
pub fn decode_mesh(raw: &[f32], rect: &RotatedRect, out: &mut [[f32; 3]; MESH_POINTS]) -> bool {
    if raw.len() < MESH_POINTS * 3 {
        return false;
    }
    for (o, &[u, v, z]) in out.iter_mut().zip(raw.as_chunks::<3>().0) {
        let [x, y] = rect.crop_to_image(u, v);
        *o = [x, y, z * rect.size];
    }
    out.iter().all(|p| p.iter().all(|v| v.is_finite()))
}

/// Head orientation from the mesh's rigid points (weak perspective: the model's z is used as a
/// depth axis in image-pixel units).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HeadPose {
    /// Rotation about the vertical axis, radians: `asin` of the depth component of the
    /// right-cheek → left-cheek unit vector. Positive when the subject's left cheek is farther
    /// from the camera than the right one, i.e. the subject turns to their left, which in an
    /// unmirrored webcam image points the nose towards image right (checked on recorded frames).
    pub yaw: f32,
    /// Rotation about the horizontal axis, radians: `asin` of the depth component of the
    /// forehead → chin unit vector. Positive when the chin is farther from the camera than the
    /// forehead, assuming the model's z grows away from the camera: the head nodded forward /
    /// down (the forehead tips towards the camera, the chin back towards the neck). Consistent
    /// with the recordings, where the user looking at a screen below the camera reads +12..+24
    /// degrees and leaning back with the head tipped up reads -8 degrees, but not checked
    /// against a measured head motion. The zero point is the model's, so use it relative to
    /// calibration, not absolutely.
    pub pitch: f32,
    /// In-plane rotation, radians: angle of the right → left outer eye corner line from image
    /// +x towards +y.
    pub roll: f32,
    /// Distance between the outer eye corners, image pixels (proportional to 1 / distance).
    pub eye_span: f32,
}

/// Computes [`HeadPose`] from a decoded mesh.
pub fn head_pose(mesh: &[[f32; 3]; MESH_POINTS]) -> HeadPose {
    let sub = |a: usize, b: usize| [mesh[b][0] - mesh[a][0], mesh[b][1] - mesh[a][1], mesh[b][2] - mesh[a][2]];
    let norm = |v: [f32; 3]| {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let x = norm(sub(RIGHT_CHEEK, LEFT_CHEEK));
    // Orthogonalise forehead→chin against x.
    let y0 = sub(FOREHEAD, CHIN);
    let d = y0[0] * x[0] + y0[1] * x[1] + y0[2] * x[2];
    let y = norm([y0[0] - d * x[0], y0[1] - d * x[1], y0[2] - d * x[2]]);
    let e = sub(RIGHT_EYE.outer, LEFT_EYE.outer);
    HeadPose {
        yaw: x[2].clamp(-1.0, 1.0).asin(),
        pitch: y[2].clamp(-1.0, 1.0).asin(),
        roll: e[1].atan2(e[0]),
        eye_span: e[0].hypot(e[1]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_are_distinct_and_in_range() {
        let mut all: Vec<usize> = Vec::new();
        for e in [RIGHT_EYE, LEFT_EYE] {
            all.push(e.outer);
            all.push(e.inner);
            all.extend(e.upper);
            all.extend(e.lower);
        }
        all.extend([NOSE_TIP, NOSE_BRIDGE, FOREHEAD, CHIN, RIGHT_CHEEK, LEFT_CHEEK]);
        let n = all.len();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), n);
        assert!(all.iter().all(|&i| i < MESH_POINTS));
        assert!(FACE_OVAL.iter().all(|&i| i < MESH_POINTS));
        assert!(FACE_OVAL.contains(&FOREHEAD) && FACE_OVAL.contains(&CHIN));
    }

    #[test]
    fn decode_maps_through_rect_including_rotation() {
        let mut raw = vec![0.5f32; MESH_POINTS * 3];
        raw[0] = 1.0; // point 0: u = 1, v = 0.5, z = 0.5
        raw[3 * 7 + 2] = -0.1;
        let rect = RotatedRect { cx: 100.0, cy: 200.0, size: 50.0, angle: std::f32::consts::FRAC_PI_2 };
        let mut out = [[0.0f32; 3]; MESH_POINTS];
        assert!(decode_mesh(&raw, &rect, &mut out));
        assert!((out[0][0] - 100.0).abs() < 1e-4 && (out[0][1] - 225.0).abs() < 1e-4);
        assert_eq!(out[0][2], 25.0);
        assert_eq!(out[7][2], -5.0);
        assert!((out[1][0] - 100.0).abs() < 1e-4 && (out[1][1] - 200.0).abs() < 1e-4);
        assert!(!decode_mesh(&raw[..30], &rect, &mut out));
        raw[5] = f32::NAN;
        assert!(!decode_mesh(&raw, &rect, &mut out));
    }

    #[test]
    fn head_pose_signs() {
        let mut m = [[0.0f32; 3]; MESH_POINTS];
        // Frontal face: cheeks along x, forehead→chin along y, flat depth.
        m[RIGHT_CHEEK] = [-50.0, 0.0, 0.0];
        m[LEFT_CHEEK] = [50.0, 0.0, 0.0];
        m[FOREHEAD] = [0.0, -60.0, 0.0];
        m[CHIN] = [0.0, 60.0, 0.0];
        m[RIGHT_EYE.outer] = [-30.0, -10.0, 0.0];
        m[LEFT_EYE.outer] = [30.0, -10.0, 0.0];
        let p = head_pose(&m);
        assert!(p.yaw.abs() < 1e-6 && p.pitch.abs() < 1e-6 && p.roll.abs() < 1e-6);
        assert_eq!(p.eye_span, 60.0);
        // Left cheek farther away: positive yaw. Chin farther: positive pitch. Left eye lower: positive roll.
        m[LEFT_CHEEK][2] = 20.0;
        m[RIGHT_CHEEK][2] = -20.0;
        m[CHIN][2] = 30.0;
        m[LEFT_EYE.outer][1] = 0.0;
        let p = head_pose(&m);
        assert!(p.yaw > 0.3 && p.pitch > 0.2 && p.roll > 0.1, "{p:?}");
    }
}
