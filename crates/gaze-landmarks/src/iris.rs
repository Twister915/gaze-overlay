//! Iris centre and radius inside the eye opening outlined by the mesh.
//!
//! The 468-point mesh has no iris points, but it outlines the eye opening (corners and both lid
//! margins) accurately, which turns iris finding into a small, well-posed search: resample an
//! eye-aligned patch (eye width = [`PATCH_EYE_WIDTH`] patch pixels), mask it to the lid polygon,
//! and fit a dark disc with bright surroundings and a strong left/right limbus edge. Coarse grid,
//! then a 1-pixel grid, then a parabolic sub-pixel refinement.

use crate::frame::{Frame, sample_patch_luma};

/// Eye width (corner to corner) in patch pixels.
pub const PATCH_EYE_WIDTH: f32 = 40.0;
/// Patch width in pixels (1.6 eye widths).
pub const PATCH_W: usize = 64;
/// Patch height in pixels (1.0 eye width).
pub const PATCH_H: usize = 40;
/// Iris radii tried, as fractions of the eye width (the visible iris is about 0.32-0.50 of the
/// palpebral fissure width in adults).
const RADII: [f32; 11] = [0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26];
/// Fits that update the radius prior: confident and with the iris near the middle of the eye
/// (an iris pressed into a corner is clipped and its radius ambiguous).
const PRIOR_MIN_CONFIDENCE: f32 = 0.35;
const PRIOR_MAX_OFFSET: f32 = 0.12;

/// Result of [`IrisFinder::find`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IrisFit {
    /// Centre, image index coordinates.
    pub center: [f32; 2],
    /// Radius, image pixels.
    pub radius: f32,
    /// 0..=1: relative iris/surround contrast (full at 0.3) times the visible part of the disc
    /// (zero at 35 %, full from 65 %); 0 when the eye is (nearly) closed.
    pub confidence: f32,
    /// Fraction of the fitted disc inside the lid opening (0..=1; the lids cover more of the
    /// iris when looking down). 0 when the eye is (nearly) closed.
    pub visible: f32,
}

/// Reusable buffers for iris fitting (no allocation per call), plus a learned iris-radius prior.
///
/// The radius (as a fraction of eye width) is a property of the person, so it is learned from
/// confident fits with the iris near the eye's middle (exponential average) and then only radii
/// within ±0.02 of it are tried. That removes the radius/centre ambiguity when the iris is
/// pressed into a corner and only one limbus edge is visible.
#[derive(Debug, Clone)]
pub struct IrisFinder {
    patch: Vec<f32>,
    mask: Vec<bool>,
    offsets: Vec<Vec<(i32, i32, u8)>>,
    prior: Option<(f32, u32)>,
}

impl Default for IrisFinder {
    fn default() -> Self {
        Self::new()
    }
}

/// Geometry of one eye in image coordinates.
#[derive(Debug, Clone, Copy)]
pub struct EyeOutline<'a> {
    /// Outer corner.
    pub outer: [f32; 2],
    /// Inner corner.
    pub inner: [f32; 2],
    /// Upper lid, outer to inner.
    pub upper: &'a [[f32; 2]],
    /// Lower lid, outer to inner.
    pub lower: &'a [[f32; 2]],
    /// Direction of image-left → image-right along the face (unit vector), i.e. the head roll.
    pub across: [f32; 2],
}

impl IrisFinder {
    /// Creates the finder and precomputes the disc / ring / edge offsets for each radius.
    pub fn new() -> Self {
        let offsets = RADII
            .iter()
            .map(|&f| {
                let r = f * PATCH_EYE_WIDTH;
                let outer = r + 4.0;
                let lim = outer.ceil() as i32;
                let mut v = Vec::new();
                for dy in -lim..=lim {
                    for dx in -lim..=lim {
                        let d = ((dx * dx + dy * dy) as f32).sqrt();
                        // 0 = disc, 1 = ring (sclera / skin), 2 = limbus band just inside,
                        // 3 = limbus band just outside (left/right arcs only).
                        let horiz = (dx as f32).abs() >= 0.6 * d;
                        if d < r - 1.0 {
                            v.push((dx, dy, 0));
                        } else if d >= r + 1.0 && d < outer {
                            v.push((dx, dy, 1));
                        }
                        if horiz && d >= r - 2.0 && d < r {
                            v.push((dx, dy, 2));
                        } else if horiz && d >= r && d < r + 2.0 {
                            v.push((dx, dy, 3));
                        }
                    }
                }
                v
            })
            .collect();
        Self { patch: vec![0.0; PATCH_W * PATCH_H], mask: vec![false; PATCH_W * PATCH_H], offsets, prior: None }
    }

    /// Learned radius as a fraction of eye width, and how many fits contributed.
    pub fn radius_prior(&self) -> Option<(f32, u32)> {
        self.prior
    }

    /// Forgets the learned radius (new person).
    pub fn reset_prior(&mut self) {
        self.prior = None;
    }

    /// Indices into `RADII` to search: around the prior once it has settled, else every other one.
    fn radius_range(&self) -> (usize, usize, usize) {
        match self.prior {
            Some((p, n)) if n >= 5 => {
                let k = RADII.iter().enumerate().min_by(|a, b| (a.1 - p).abs().total_cmp(&(b.1 - p).abs())).map_or(5, |(i, _)| i);
                (k.saturating_sub(2), (k + 2).min(RADII.len() - 1), 1)
            }
            _ => (0, RADII.len() - 1, 2),
        }
    }

    /// Fits the iris of one eye. Returns `None` if the outline is degenerate.
    pub fn find(&mut self, frame: &Frame<'_>, eye: &EyeOutline<'_>) -> Option<IrisFit> {
        let ex = eye.across;
        let ey = [-ex[1], ex[0]];
        let d = [eye.inner[0] - eye.outer[0], eye.inner[1] - eye.outer[1]];
        let width = (d[0] * ex[0] + d[1] * ex[1]).abs();
        if !(width.is_finite() && width > 4.0) {
            return None;
        }
        // Centre: mean of the outline.
        let pts = || [eye.outer, eye.inner].into_iter().chain(eye.upper.iter().copied()).chain(eye.lower.iter().copied());
        let n = pts().count() as f32;
        let c = pts().fold([0.0f32; 2], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
        let s = width / PATCH_EYE_WIDTH;
        let du = [ex[0] * s, ex[1] * s];
        let dv = [ey[0] * s, ey[1] * s];
        let hx = (PATCH_W as f32 - 1.0) * 0.5;
        let hy = (PATCH_H as f32 - 1.0) * 0.5;
        let origin = [c[0] - hx * du[0] - hy * dv[0], c[1] - hx * du[1] - hy * dv[1]];
        sample_patch_luma(frame, origin, du, dv, PATCH_W, PATCH_H, &mut self.patch);

        // Outline in patch coordinates: outer, upper..., inner, lower reversed.
        let to_patch = |p: [f32; 2]| {
            let q = [p[0] - origin[0], p[1] - origin[1]];
            [(q[0] * ex[0] + q[1] * ex[1]) / s, (q[0] * ey[0] + q[1] * ey[1]) / s]
        };
        let mut poly = [[0.0f32; 2]; 32];
        let mut np = 0;
        for p in std::iter::once(eye.outer)
            .chain(eye.upper.iter().copied())
            .chain(std::iter::once(eye.inner))
            .chain(eye.lower.iter().rev().copied())
        {
            if np < poly.len() {
                poly[np] = to_patch(p);
                np += 1;
            }
        }
        let poly = &poly[..np];
        let (mut y0, mut y1, mut x0, mut x1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for p in poly {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
        let mut inside = 0usize;
        let (mut sum, mut sum2) = (0.0f64, 0.0f64);
        for j in 0..PATCH_H {
            for i in 0..PATCH_W {
                let m = point_in_polygon([i as f32, j as f32], poly);
                self.mask[j * PATCH_W + i] = m;
                if m {
                    let v = self.patch[j * PATCH_W + i] as f64;
                    inside += 1;
                    sum += v;
                    sum2 += v * v;
                }
            }
        }
        let opening = (y1 - y0) / PATCH_EYE_WIDTH;
        if inside < 30 || opening < 0.12 {
            // Closed or nearly closed eye: report the opening centre with zero confidence.
            let cc = [c[0], c[1]];
            return Some(IrisFit { center: cc, radius: self.prior.map_or(0.21, |p| p.0) * width, confidence: 0.0, visible: 0.0 });
        }
        let mean = sum / inside as f64;
        let spread = ((sum2 / inside as f64 - mean * mean).max(0.0)).sqrt() as f32;

        // Candidate centres: inside the polygon's bounding box (vertically the iris centre may sit
        // above the opening when the upper lid covers it, so allow a little room).
        let cx_range = (x0.ceil() as i32 + 2, x1.floor() as i32 - 2);
        let cy_range = ((y0 - 4.0).floor() as i32, (y1 + 2.0).ceil() as i32);
        if cx_range.0 > cx_range.1 {
            return None;
        }
        // Only centres in the patch (one row of vertical tolerance) can score (see
        // `Self::stats`): clamp the coarse grid to them, keeping its parity so the same
        // candidates are visited, so that a degenerate outline cannot make the search unbounded.
        let clamp = |(a, b): (i32, i32), lo: i32, hi: i32| -> (i32, i32) {
            let a = if a < lo { (i64::from(a) + (i64::from(lo) - i64::from(a) + 1) / 2 * 2) as i32 } else { a };
            (a, b.min(hi))
        };
        let cx_range = clamp(cx_range, 0, PATCH_W as i32 - 1);
        let cy_range = clamp(cy_range, -1, PATCH_H as i32);
        let (rlo, rhi, rstep) = self.radius_range();
        let mut best = (f32::NEG_INFINITY, 0usize, 0i32, 0i32);
        for ri in (rlo..=rhi).step_by(rstep) {
            let mut cy = cy_range.0;
            while cy <= cy_range.1 {
                let mut cx = cx_range.0;
                while cx <= cx_range.1 {
                    let sc = self.score(ri, cx, cy);
                    if sc > best.0 {
                        best = (sc, ri, cx, cy);
                    }
                    cx += 2;
                }
                cy += 2;
            }
        }
        if !best.0.is_finite() {
            return None;
        }
        // Refine on a 1-pixel grid around the coarse optimum, neighbouring radii included.
        let (_, r0, cx0, cy0) = best;
        for ri in r0.saturating_sub(1).max(rlo)..=(r0 + 1).min(rhi) {
            for cy in cy0 - 2..=cy0 + 2 {
                for cx in cx0 - 2..=cx0 + 2 {
                    let sc = self.score(ri, cx, cy);
                    if sc > best.0 {
                        best = (sc, ri, cx, cy);
                    }
                }
            }
        }
        let (sc, ri, cx, cy) = best;
        let sub = |m: f32, z: f32, p: f32| {
            // A rejected neighbour (-inf) gives no curvature information.
            if !(m.is_finite() && p.is_finite()) {
                return 0.0;
            }
            let den = m - 2.0 * z + p;
            if den < -1e-6 { (0.5 * (m - p) / den).clamp(-0.5, 0.5) } else { 0.0 }
        };
        let fx = cx as f32 + sub(self.score(ri, cx - 1, cy), sc, self.score(ri, cx + 1, cy));
        let fy = cy as f32 + sub(self.score(ri, cx, cy - 1), sc, self.score(ri, cx, cy + 1));
        let center = [origin[0] + fx * du[0] + fy * dv[0], origin[1] + fx * du[1] + fy * dv[1]];
        if !(center[0].is_finite() && center[1].is_finite()) {
            return Some(IrisFit { center: c, radius: RADII[ri] * width, confidence: 0.0, visible: 0.0 });
        }
        // Confidence: a dark disc against a brighter surround (relative contrast >= 0.3 is a
        // clear iris/sclera boundary) of which a good part is visible.
        let (confidence, visible) = match self.stats(ri, cx, cy) {
            Some((_, contrast, visible)) if spread > 1.0 => {
                ((contrast / 0.3).clamp(0.0, 1.0) * ((visible - 0.35) / 0.3).clamp(0.0, 1.0), visible)
            }
            Some((_, _, visible)) => (0.0, visible),
            None => (0.0, 0.0),
        };
        // Learn the radius from confident, central fits.
        let along = ((center[0] - c[0]) * ex[0] + (center[1] - c[1]) * ex[1]) / width;
        if confidence >= PRIOR_MIN_CONFIDENCE && along.abs() <= PRIOR_MAX_OFFSET {
            let r = RADII[ri];
            self.prior = Some(match self.prior {
                None => (r, 1),
                Some((p, n)) => {
                    let a = 1.0 / (n + 1).min(20) as f32;
                    (p + a * (r - p), n.saturating_add(1))
                }
            });
        }
        Some(IrisFit { center, radius: RADII[ri] * width, confidence, visible })
    }

    /// Disc/ring contrast plus left/right limbus edge strength; `-inf` for implausible
    /// candidates (see [`Self::stats`]).
    fn score(&self, ri: usize, cx: i32, cy: i32) -> f32 {
        self.stats(ri, cx, cy).map_or(f32::NEG_INFINITY, |s| s.0)
    }

    /// `(score, relative contrast (ring - disc) / ring, visible fraction of the disc)`, or `None`
    /// when the centre is outside the eye opening (one pixel of vertical tolerance), less than
    /// 35 % of the disc is visible, or too little surround / limbus is visible to judge.
    fn stats(&self, ri: usize, cx: i32, cy: i32) -> Option<(f32, f32, f32)> {
        let in_mask = |x: i32, y: i32| {
            x >= 0 && y >= 0 && x < PATCH_W as i32 && y < PATCH_H as i32 && self.mask[y as usize * PATCH_W + x as usize]
        };
        if !(in_mask(cx, cy) || in_mask(cx, cy - 1) || in_mask(cx, cy + 1)) {
            return None;
        }
        let mut s = [0.0f32; 4];
        let mut n = [0u32; 4];
        let mut total_disc = 0u32;
        for &(dx, dy, class) in &self.offsets[ri] {
            if class == 0 {
                total_disc += 1;
            }
            let x = cx + dx;
            let y = cy + dy;
            if x < 0 || y < 0 || x >= PATCH_W as i32 || y >= PATCH_H as i32 {
                continue;
            }
            let idx = y as usize * PATCH_W + x as usize;
            if !self.mask[idx] {
                continue;
            }
            s[class as usize] += self.patch[idx];
            n[class as usize] += 1;
        }
        let visible = n[0] as f32 / total_disc.max(1) as f32;
        if visible < 0.35 || n[0] < 6 || n[1] < 8 || n[2] < 4 || n[3] < 4 {
            return None;
        }
        let m = |k: usize| s[k] / n[k] as f32;
        let contrast = (m(1) - m(0)) / m(1).max(1.0);
        Some(((m(1) - m(0)) + (m(3) - m(2)), contrast, visible))
    }
}

/// Even-odd point-in-polygon test.
pub(crate) fn point_in_polygon(p: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let mut j = poly.len().wrapping_sub(1);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaze_types::GrayImage;

    /// Synthetic eye: skin 150, almond opening with sclera 210, iris disc 60 at `iris`.
    fn synthetic_eye(iris: [f32; 2], r: f32) -> (GrayImage, [[f32; 2]; 7], [[f32; 2]; 7]) {
        let (w, h) = (200u32, 120u32);
        let outer = [60.0f32, 60.0];
        let inner = [140.0f32, 60.0];
        let lid = |t: f32, up: bool| {
            let x = outer[0] + (inner[0] - outer[0]) * t;
            let a = (std::f32::consts::PI * t).sin() * if up { -16.0 } else { 13.0 };
            [x, 60.0 + a]
        };
        let ts = [0.125f32, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];
        let upper = ts.map(|t| lid(t, true));
        let lower = ts.map(|t| lid(t, false));
        let mut poly = vec![outer];
        poly.extend(upper);
        poly.push(inner);
        poly.extend(lower.iter().rev());
        let mut data = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = [x as f32, y as f32];
                let v = if point_in_polygon(p, &poly) {
                    if (p[0] - iris[0]).hypot(p[1] - iris[1]) < r { 60 } else { 210 }
                } else {
                    150
                };
                data[(y * w + x) as usize] = v;
            }
        }
        (GrayImage::from_raw(w, h, data).unwrap(), upper, lower)
    }

    #[test]
    fn polygon_test() {
        let sq = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(point_in_polygon([5.0, 5.0], &sq));
        assert!(!point_in_polygon([15.0, 5.0], &sq));
        assert!(!point_in_polygon([5.0, -1.0], &sq));
    }

    #[test]
    fn finds_synthetic_iris_with_subpixel_accuracy() {
        let mut f = IrisFinder::new();
        // Central fits first: they teach the radius prior, which the extreme (clipped) positions need.
        for &(ix, iy) in &[
            (100.0f32, 60.0f32),
            (97.2, 59.3),
            (102.6, 60.4),
            (99.1, 61.0),
            (101.4, 59.7),
            (88.3, 58.6),
            (113.7, 61.2),
            (79.5, 60.0),
            (121.0, 60.5),
        ] {
            let (img, upper, lower) = synthetic_eye([ix, iy], 16.0);
            let eye = EyeOutline { outer: [60.0, 60.0], inner: [140.0, 60.0], upper: &upper, lower: &lower, across: [1.0, 0.0] };
            let fit = f.find(&Frame::from(&img), &eye).unwrap();
            assert!((fit.center[0] - ix).abs() < 1.0, "x {ix} -> {fit:?}");
            assert!((fit.center[1] - iy).abs() < 1.5, "y {iy} -> {fit:?}");
            assert!((fit.radius - 16.0).abs() <= 2.5, "r -> {fit:?}");
            assert!(fit.confidence > 0.3, "{fit:?}");
        }
        let (p, n) = f.radius_prior().unwrap();
        assert!(n >= 5 && (p - 0.2).abs() < 0.02, "{p} {n}");
        f.reset_prior();
        assert!(f.radius_prior().is_none());
    }

    #[test]
    fn degenerate_outline_cannot_make_the_search_unbounded() {
        // Two lid points absurdly far from the corners (a broken mesh; symmetric, so the outline
        // centre and the eye opening in the patch stay normal): the candidate grid spans the
        // outline's bounding box, but only centres inside the patch can score.
        let mut f = IrisFinder::new();
        let (img, mut upper, mut lower) = synthetic_eye([100.0, 60.0], 16.0);
        upper[3] = [100.0, 60.0 - 2e7];
        lower[3] = [100.0, 60.0 + 2e7];
        let eye = EyeOutline { outer: [60.0, 60.0], inner: [140.0, 60.0], upper: &upper, lower: &lower, across: [1.0, 0.0] };
        let t = std::time::Instant::now();
        let fit = f.find(&Frame::from(&img), &eye);
        assert!(t.elapsed() < std::time::Duration::from_secs(1), "took {:?}", t.elapsed());
        assert!(fit.is_none_or(|r| r.center.iter().all(|v| v.is_finite())), "{fit:?}");
    }

    #[test]
    fn closed_eye_has_zero_confidence() {
        let mut f = IrisFinder::new();
        let img = GrayImage::from_raw(200, 120, vec![128; 200 * 120]).unwrap();
        let flat: [[f32; 2]; 7] = std::array::from_fn(|k| [70.0 + 10.0 * k as f32, 60.0]);
        let eye = EyeOutline { outer: [60.0, 60.0], inner: [140.0, 60.0], upper: &flat, lower: &flat, across: [1.0, 0.0] };
        assert_eq!(f.find(&Frame::from(&img), &eye).unwrap().confidence, 0.0);
        let eye = EyeOutline { inner: [61.0, 60.0], ..eye };
        assert!(f.find(&Frame::from(&img), &eye).is_none());
    }
}
