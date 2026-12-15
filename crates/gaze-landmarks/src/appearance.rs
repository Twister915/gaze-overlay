//! Eye-appearance features: each eye resampled into a canonical patch defined by its two mesh
//! corners, intensity-normalised, for regressions that pick up vertical gaze as a joint change
//! of lid shape, visible sclera, lash shadow and iris truncation.
//!
//! Canonical frame: origin at the corner midpoint, `u` along the corner line (oriented towards
//! image right, so roll and in-plane rotation cancel), `v` perpendicular (image down), unit =
//! corner-to-corner width (scale cancels). The subject's left eye (image right) is mirrored in
//! `u`, so both patches have the outer corner on the left and one model can serve both.

use crate::detector::EyeLandmarks;
use crate::frame::{Frame, sample_patch_luma};

/// Patch geometry and channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchSpec {
    /// Patch width in samples.
    pub width: usize,
    /// Patch height in samples.
    pub height: usize,
    /// Extra width beyond each corner, eye widths.
    pub margin: f32,
    /// Extent above the corner line, eye widths (upper lid, lid crease, brow shadow).
    pub above: f32,
    /// Extent below the corner line, eye widths.
    pub below: f32,
    /// Append the two chroma-difference channels (Cb, Cr) after the luma channel.
    pub chroma: bool,
}

impl PatchSpec {
    /// Luma patch of `width x height` with the default region (0.15 widths beyond each corner,
    /// 0.45 above and 0.33 below the corner line).
    pub const fn luma(width: usize, height: usize) -> Self {
        Self { width, height, margin: 0.15, above: 0.45, below: 0.33, chroma: false }
    }

    /// Values per eye.
    pub fn len(&self) -> usize {
        self.width * self.height * if self.chroma { 3 } else { 1 }
    }

    /// Whether the patch is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Appends the normalised patch of `eye` to `out` (`spec.len()` values). `mirror` flips it
/// left-right (use for the subject's left eye). Luma: a best-fit plane is removed (lighting
/// gradient across the eye) and the rest scaled to unit RMS; chroma channels: mean removed,
/// scaled by the same factor. Returns false (and appends nothing) when the corners are
/// degenerate or a value is not finite.
pub fn eye_patch(frame: &Frame<'_>, eye: &EyeLandmarks, mirror: bool, spec: &PatchSpec, out: &mut Vec<f32>) -> bool {
    let (w, h) = (spec.width, spec.height);
    if w < 2 || h < 2 {
        return false;
    }
    let mut a = [eye.inner_corner[0] - eye.outer_corner[0], eye.inner_corner[1] - eye.outer_corner[1]];
    if a[0] < 0.0 {
        a = [-a[0], -a[1]];
    }
    let width = a[0].hypot(a[1]);
    if !(width.is_finite() && width > 2.0) {
        return false;
    }
    let ua = [a[0] / width, a[1] / width];
    let n = [-ua[1], ua[0]];
    let m = [(eye.inner_corner[0] + eye.outer_corner[0]) * 0.5, (eye.inner_corner[1] + eye.outer_corner[1]) * 0.5];
    let span_u = (1.0 + 2.0 * spec.margin) * width;
    let span_v = (spec.above + spec.below) * width;
    let (su, sv) = (span_u / w as f32, span_v / h as f32);
    let sign = if mirror { -1.0 } else { 1.0 };
    let du = [sign * ua[0] * su, sign * ua[1] * su];
    let dv = [n[0] * sv, n[1] * sv];
    // Centre of sample (0, 0).
    let u0 = sign * (-0.5 * span_u + 0.5 * su);
    let v0 = -spec.above * width + 0.5 * sv;
    let origin = [m[0] + u0 * ua[0] + v0 * n[0], m[1] + u0 * ua[1] + v0 * n[1]];
    let start = out.len();
    out.resize(start + spec.len(), 0.0);
    let luma = &mut out[start..start + w * h];
    sample_patch_luma(frame, origin, du, dv, w, h, luma);
    let scale = normalise_plane(luma, w, h);
    let Some(scale) = scale else {
        out.truncate(start);
        return false;
    };
    if spec.chroma {
        let (cb, cr) = out[start + w * h..].split_at_mut(w * h);
        for j in 0..h {
            for i in 0..w {
                let x = origin[0] + i as f32 * du[0] + j as f32 * dv[0];
                let y = origin[1] + i as f32 * du[1] + j as f32 * dv[1];
                let [r, g, b] = frame.sample(x, y);
                cb[j * w + i] = -0.169 * r - 0.331 * g + 0.5 * b;
                cr[j * w + i] = 0.5 * r - 0.419 * g - 0.081 * b;
            }
        }
        for c in [cb, cr] {
            let mean = c.iter().sum::<f32>() / c.len() as f32;
            c.iter_mut().for_each(|v| *v = (*v - mean) * scale);
        }
    }
    if out[start..].iter().all(|v| v.is_finite()) {
        true
    } else {
        out.truncate(start);
        false
    }
}

/// Removes the least-squares plane `a + b·x + c·y` and scales to unit RMS (floor: 1 grey level).
/// Returns the scale applied, `None` for a non-finite patch.
fn normalise_plane(p: &mut [f32], w: usize, h: usize) -> Option<f32> {
    // Centred coordinates make the normal equations diagonal.
    let (cx, cy) = ((w as f32 - 1.0) * 0.5, (h as f32 - 1.0) * 0.5);
    let (mut s0, mut sx, mut sy, mut xx, mut yy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for j in 0..h {
        for i in 0..w {
            let v = f64::from(p[j * w + i]);
            let (x, y) = (f64::from(i as f32 - cx), f64::from(j as f32 - cy));
            s0 += v;
            sx += v * x;
            sy += v * y;
            xx += x * x;
            yy += y * y;
        }
    }
    let n = (w * h) as f64;
    let (a, b, c) = (s0 / n, sx / xx.max(1e-9), sy / yy.max(1e-9));
    let mut ss = 0.0f64;
    for j in 0..h {
        for i in 0..w {
            let (x, y) = (f64::from(i as f32 - cx), f64::from(j as f32 - cy));
            let r = f64::from(p[j * w + i]) - a - b * x - c * y;
            p[j * w + i] = r as f32;
            ss += r * r;
        }
    }
    let rms = (ss / n).sqrt();
    if !rms.is_finite() {
        return None;
    }
    let scale = (1.0 / rms.max(1.0)) as f32;
    p.iter_mut().for_each(|v| *v *= scale);
    Some(scale)
}

/// The patch the tracker extracts per eye: 20x12 luma (larger patches and chroma channels did
/// not do better on the recordings).
pub const PATCH: PatchSpec = PatchSpec::luma(20, 12);
/// Values per frame: the right eye's patch, then the mirrored left eye's.
pub const PATCH_LEN: usize = 2 * 20 * 12;
/// Principal components of the patch used as regression inputs
/// ([`crate::FeatureSet::APPEARANCE`]).
pub const APPEARANCE_COMPONENTS: usize = 32;

/// Both eyes' normalised appearance patches of one frame (see [`eye_patch`] and [`PATCH`]):
/// right eye, then the mirrored left eye.
#[derive(Clone, Copy, PartialEq)]
pub struct EyePatch(pub [f32; PATCH_LEN]);

impl std::fmt::Debug for EyePatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EyePatch({} values)", PATCH_LEN)
    }
}

impl EyePatch {
    /// Extracts both eyes' patches from `frame`; `None` when either eye fails.
    pub fn extract(frame: &Frame<'_>, right: &EyeLandmarks, left: &EyeLandmarks) -> Option<Self> {
        let mut v = Vec::with_capacity(PATCH_LEN);
        (eye_patch(frame, right, false, &PATCH, &mut v) && eye_patch(frame, left, true, &PATCH, &mut v) && v.len() == PATCH_LEN).then(|| {
            let mut p = [0.0; PATCH_LEN];
            p.copy_from_slice(&v);
            Self(p)
        })
    }
}

/// Weighted first and second moments of a set of patches (sufficient statistics for PCA; they
/// add, so a fold's statistics are the sum over its dots).
#[derive(Debug, Clone)]
pub(crate) struct PatchStats {
    pub(crate) weight: f64,
    pub(crate) sum: Vec<f64>,
    /// Upper triangle used, row-major `PATCH_LEN x PATCH_LEN`.
    pub(crate) cross: Vec<f64>,
}

impl PatchStats {
    pub(crate) fn new() -> Self {
        Self { weight: 0.0, sum: vec![0.0; PATCH_LEN], cross: vec![0.0; PATCH_LEN * PATCH_LEN] }
    }

    pub(crate) fn add(&mut self, p: &EyePatch, w: f64) {
        self.weight += w;
        let x: Vec<f64> = p.0.iter().map(|&v| f64::from(v)).collect();
        for i in 0..PATCH_LEN {
            let wi = w * x[i];
            self.sum[i] += wi;
            let row = &mut self.cross[i * PATCH_LEN..(i + 1) * PATCH_LEN];
            for (c, xj) in row[i..].iter_mut().zip(&x[i..]) {
                *c += wi * xj;
            }
        }
    }

    pub(crate) fn merge(&mut self, o: &Self) {
        self.weight += o.weight;
        self.sum.iter_mut().zip(&o.sum).for_each(|(a, b)| *a += b);
        self.cross.iter_mut().zip(&o.cross).for_each(|(a, b)| *a += b);
    }
}

/// Principal-component basis of calibration patches.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AppearanceBasis {
    /// Mean patch.
    pub(crate) mean: Vec<f32>,
    /// `k` unit axes, row-major `k x PATCH_LEN`.
    pub(crate) axes: Vec<f32>,
    /// Score SD per axis (scores are divided by it).
    pub(crate) sds: Vec<f32>,
}

impl AppearanceBasis {
    /// Number of components.
    pub(crate) fn k(&self) -> usize {
        self.sds.len()
    }

    /// Appends the standardised scores of `patch` (zeros, i.e. the mean appearance, without one).
    pub(crate) fn scores(&self, patch: Option<&EyePatch>, out: &mut Vec<f64>) {
        let Some(patch) = patch else {
            out.extend(std::iter::repeat_n(0.0, self.k()));
            return;
        };
        let d: Vec<f32> = patch.0.iter().zip(&self.mean).map(|(x, m)| x - m).collect();
        for m in 0..self.k() {
            let ax = &self.axes[m * PATCH_LEN..(m + 1) * PATCH_LEN];
            let s: f32 = d.iter().zip(ax).map(|(a, b)| a * b).sum();
            out.push(f64::from(s / self.sds[m]));
        }
    }

    /// Leading `k` components of the weighted covariance in `stats`, by subspace iteration
    /// (`iterations` steps, started from `warm`'s axes when given, else from a fixed pseudo-random
    /// basis) and a Rayleigh-Ritz step. `None` when the spectrum is degenerate.
    pub(crate) fn fit(stats: &PatchStats, k: usize, warm: Option<&Self>, iterations: usize) -> Option<Self> {
        let p = PATCH_LEN;
        if stats.weight.is_nan() || stats.weight <= 0.0 || k == 0 || k > p {
            return None;
        }
        let mean: Vec<f64> = stats.sum.iter().map(|s| s / stats.weight).collect();
        let mut c = vec![0.0f64; p * p];
        for i in 0..p {
            for j in i..p {
                let v = stats.cross[i * p + j] / stats.weight - mean[i] * mean[j];
                c[i * p + j] = v;
                c[j * p + i] = v;
            }
        }
        let kk = (k + 8).min(p);
        // Column-major p x kk block: column m is q[m * p..(m + 1) * p].
        let mut q: Vec<f64> = (0..p * kk).map(|i| (i as f64 * 0.618_033_988_75).fract() - 0.5).collect();
        if let Some(w) = warm.filter(|w| w.k() <= kk && w.mean.len() == p) {
            for m in 0..w.k() {
                for (dst, &src) in q[m * p..(m + 1) * p].iter_mut().zip(&w.axes[m * p..(m + 1) * p]) {
                    *dst = f64::from(src) + 1e-3 * *dst;
                }
            }
        }
        let orth = |q: &mut [f64]| {
            for j in 0..kk {
                for i in 0..j {
                    let d: f64 = (0..p).map(|r| q[i * p + r] * q[j * p + r]).sum();
                    for r in 0..p {
                        q[j * p + r] -= d * q[i * p + r];
                    }
                }
                let nn = q[j * p..(j + 1) * p].iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
                q[j * p..(j + 1) * p].iter_mut().for_each(|v| *v /= nn);
            }
        };
        let mul = |q: &[f64], z: &mut [f64]| {
            for m in 0..kk {
                let col = &q[m * p..(m + 1) * p];
                for r in 0..p {
                    z[m * p + r] = c[r * p..(r + 1) * p].iter().zip(col).map(|(a, b)| a * b).sum();
                }
            }
        };
        orth(&mut q);
        let mut z = vec![0.0f64; p * kk];
        for _ in 0..iterations {
            mul(&q, &mut z);
            std::mem::swap(&mut q, &mut z);
            orth(&mut q);
        }
        mul(&q, &mut z);
        let mut t = vec![0.0f64; kk * kk];
        for i in 0..kk {
            for j in 0..kk {
                t[i * kk + j] = (0..p).map(|r| q[i * p + r] * z[j * p + r]).sum();
            }
        }
        let (vals, vecs) = jacobi(t, kk);
        let mut axes = vec![0.0f32; k * p];
        let mut sds = Vec::with_capacity(k);
        for m in 0..k {
            if vals[m].is_nan() || vals[m] <= 1e-9 {
                return None;
            }
            sds.push(vals[m].sqrt() as f32);
            for r in 0..p {
                axes[m * p + r] = (0..kk).map(|j| q[j * p + r] * vecs[j * kk + m]).sum::<f64>() as f32;
            }
        }
        let basis = Self { mean: mean.iter().map(|&v| v as f32).collect(), axes, sds };
        basis.is_valid().then_some(basis)
    }

    /// Finite, consistent sizes, positive SDs.
    pub(crate) fn is_valid(&self) -> bool {
        let p = self.mean.len();
        p == PATCH_LEN
            && self.k() > 0
            && self.axes.len() == self.k() * p
            && self.mean.iter().chain(&self.axes).all(|v| v.is_finite())
            && self.sds.iter().all(|s| s.is_finite() && *s > 0.0)
    }
}

/// Symmetric eigen-decomposition (cyclic Jacobi): eigenvalues descending, eigenvectors as the
/// columns of the returned row-major matrix.
fn jacobi(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale: f64 = (0..n).map(|i| a[i * n + i].abs()).sum::<f64>().max(1e-300);
    for _ in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off <= 1e-24 * scale * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let vals = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vecs = vec![0.0; n * n];
    for (c, &i) in order.iter().enumerate() {
        for r in 0..n {
            vecs[r * n + c] = v[r * n + i];
        }
    }
    (vals, vecs)
}
#[cfg(test)]
mod tests {
    use super::*;
    use gaze_types::GrayImage;

    fn eye(ox: f32, ix: f32, y: f32) -> EyeLandmarks {
        EyeLandmarks { outer_corner: [ox, y], inner_corner: [ix, y], ..Default::default() }
    }

    #[test]
    fn patch_is_invariant_to_translation_and_normalised() {
        // A dark disc (iris) above-left of the eye centre on a gradient background.
        let draw = |dx: f32, dy: f32| {
            let mut g = GrayImage::new(200, 150);
            for y in 0..150u32 {
                for x in 0..200u32 {
                    let (fx, fy) = (x as f32 - dx, y as f32 - dy);
                    let bg = 120.0 + 0.3 * fx;
                    let d = (fx - 95.0).hypot(fy - 70.0);
                    g.data[(y * 200 + x) as usize] = if d < 8.0 { 30 } else { bg as u8 };
                }
            }
            g
        };
        let spec = PatchSpec::luma(20, 12);
        let (a, b) = (draw(0.0, 0.0), draw(7.0, -4.0));
        let mut pa = Vec::new();
        let mut pb = Vec::new();
        assert!(eye_patch(&Frame::Gray(&a), &eye(80.0, 120.0, 72.0), false, &spec, &mut pa));
        assert!(eye_patch(&Frame::Gray(&b), &eye(87.0, 127.0, 68.0), false, &spec, &mut pb));
        assert_eq!(pa.len(), 240);
        let rms = (pa.iter().map(|v| v * v).sum::<f32>() / 240.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-3, "{rms}");
        let diff = pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(diff < 0.05, "translation changed the patch by {diff}");
        // Mirroring reverses the columns; swapping the corners does not change the frame.
        let mut pm = Vec::new();
        assert!(eye_patch(&Frame::Gray(&a), &eye(80.0, 120.0, 72.0), true, &spec, &mut pm));
        assert!((pm[5 * 20 + 19] - pa[5 * 20]).abs() < 1e-3);
        let mut ps = Vec::new();
        assert!(eye_patch(&Frame::Gray(&a), &eye(120.0, 80.0, 72.0), false, &spec, &mut ps));
        assert_eq!(ps, pa);
        // Degenerate corners: nothing appended.
        assert!(!eye_patch(&Frame::Gray(&a), &eye(80.0, 81.0, 72.0), false, &spec, &mut ps));
        assert_eq!(ps.len(), 240);
    }
}
