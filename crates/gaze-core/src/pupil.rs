//! Iris / pupil centre localisation in an eye ROI.
//!
//! Pipeline (all on an ROI resampled so the expected iris radius is ~9 samples):
//! 1. glint suppression: small bright spots sitting in dark surroundings are replaced
//!    by a grayscale opening of the patch;
//! 2. light Gaussian blur;
//! 3. coarse centre: Timm & Barth (2011) means-of-gradients objective on a 2x
//!    downsampled patch, gradients restricted to a band around the expected iris
//!    radius, weighted by darkness and a broad prior towards the ROI centre;
//! 4. sub-pixel refinement: a fan of 17 rays (±34°) is cast left and 17 right of the
//!    current centre (the limbus there is rarely covered by the lids), each left ray
//!    exactly opposite a right ray. On each ray the dark-to-bright limbus edge is the
//!    strongest positive derivative between 0.55 r and 1.7 r, located to sub-sample
//!    precision by a parabola; an edge followed within ~0.35 r by something dark again
//!    (lid margin, lashes) is dropped. A circle is fitted by robust (MAD-trimmed)
//!    geometric Gauss-Newton; the final fit uses only complete opposite pairs, which
//!    makes the point set symmetric about the centre so a foreshortened (elliptical)
//!    iris does not bias it (radius fixed when one side has fewer than 3 points).
//!    Rays are re-cast from the new centre for up to 8 rounds (damped after round 3)
//!    until the centre moves < 0.01 samples.
//!
//! Residual limitation: when the upper lid or a thin sclera strip sits close to the
//! iris (looking down / far sideways) the centre is biased by ~0.2-0.7 samples in a
//! gaze-dependent, repeatable way; the per-user calibration absorbs most of it.
//!
//! Also computes an "openness" contrast (sclera beside the iris vs. the iris itself)
//! used for blink detection, and a 0..=1 quality.

use crate::imgproc::{
    downsample2, gaussian_blur, gradients, mean_std, opening, parabola_peak, percentile,
    resample, supersample_for, FloatImage, Grid,
};
use gaze_types::GrayImage;

/// Iris radius as a fraction of the inter-pupillary distance (~5.9 mm / 63 mm).
pub const IRIS_RADIUS_UNITS: f32 = 0.093;

/// Fit support (see `fit_quality`) below which the circle fit is retried from other
/// starting points. Real irises locked onto the limbus score 0.8-0.95; the larger
/// lid/corner ring they can lock onto instead scores 0.1-0.45.
const RETRY_BELOW_FIT: f32 = 0.6;
/// How much better a retried fit must be supported to replace the first one.
const RETRY_MARGIN: f32 = 0.15;
/// The retry is only for a first circle of the wrong size (|ln(r / r_expected)| above
/// this; the lid/corner ring measured 1.35-1.45x the iris): a poorly supported circle
/// of the right size is usually a partly covered iris, whose position is best left
/// to the first fit.
const RETRY_RADIUS_OFF: f32 = 0.2;
/// The ROI is resampled so the expected iris radius spans this many samples.
const TARGET_RADIUS_SAMPLES: f32 = 9.0;
/// Upper bound on ROI sample dimensions (cost bound).
const MAX_ROI_SAMPLES: f32 = 96.0;
const RAYS_PER_SIDE: usize = 17;
/// Half-angle of the ray fan on each side, measured from horizontal. Kept small enough
/// that the rays stay clear of the lids when they cover up to ~40% of the iris radius
/// from the top or bottom. Left ray `k` points exactly opposite to right ray `k`.
const RAY_HALF_FAN_DEG: f32 = 34.0;

/// Rotated rectangle in frame pixels (used for eye ROIs in debug output too).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RotRect {
    /// Centre, frame px.
    pub center: [f32; 2],
    /// Half extents along the rectangle's own x / y axes, frame px.
    pub half_size: [f32; 2],
    /// Rotation of the rectangle's x axis, radians (positive turns +x towards +y).
    pub angle: f32,
}

impl RotRect {
    /// Corners in drawing order (top-left, top-right, bottom-right, bottom-left in the
    /// rectangle's own frame).
    pub fn corners(&self) -> [[f32; 2]; 4] {
        let (s, c) = self.angle.sin_cos();
        let [hx, hy] = self.half_size;
        let p = |x: f32, y: f32| {
            [
                self.center[0] + x * c - y * s,
                self.center[1] + x * s + y * c,
            ]
        };
        [p(-hx, -hy), p(hx, -hy), p(hx, hy), p(-hx, hy)]
    }
}

/// Result of [`locate_pupil`], in frame pixels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PupilResult {
    /// Iris centre (sub-pixel), frame px.
    pub center: [f32; 2],
    /// Fitted iris radius, frame px.
    pub radius: f32,
    /// 0..=1 overall localisation quality (edge support, fit residual, radius
    /// plausibility, openness).
    pub quality: f32,
    /// Raw sclera-vs-iris contrast as a fraction of the ROI's intensity range. Open eyes
    /// are typically 0.3..0.7, closed eyes near or below 0.1. Compare against a
    /// per-user baseline for blink detection.
    pub openness: f32,
    /// Number of limbus edge points kept by the robust circle fit.
    pub edge_inliers: u32,
    /// Number of limbus edge points found.
    pub edge_points: u32,
    /// RMS circle-fit residual of the inliers, frame px.
    pub rms: f32,
    /// `true` when the circle fit succeeded (otherwise `center` is the coarse
    /// means-of-gradients estimate and `quality` is low).
    pub refined: bool,
}

/// Locates the iris centre inside `roi` of `frame`. `iris_radius_px` is the expected
/// iris radius (≈ [`IRIS_RADIUS_UNITS`] × inter-pupillary distance). Returns `None` when
/// the ROI is degenerate or featureless.
pub fn locate_pupil(frame: &GrayImage, roi: &RotRect, iris_radius_px: f32) -> Option<PupilResult> {
    if frame.is_empty()
        || iris_radius_px.is_nan()
        || iris_radius_px <= 0.5
        || !roi.center.iter().chain(&roi.half_size).all(|v| v.is_finite())
    {
        return None;
    }
    let max_half = roi.half_size[0].max(roi.half_size[1]);
    let spacing = (iris_radius_px / TARGET_RADIUS_SAMPLES).max(2.0 * max_half / MAX_ROI_SAMPLES);
    let w = ((2.0 * roi.half_size[0] / spacing).round() as usize).max(8);
    let h = ((2.0 * roi.half_size[1] / spacing).round() as usize).max(8);
    let grid = Grid::centered(roi.center, spacing, roi.angle, w, h);
    let patch = resample(frame, &grid, supersample_for(spacing));
    let res = locate_in_patch(&patch, iris_radius_px / spacing)?;
    Some(PupilResult {
        center: grid.to_frame(res.center[0], res.center[1]),
        radius: res.radius * spacing,
        quality: res.quality,
        openness: res.openness,
        edge_inliers: res.inliers,
        edge_points: res.points,
        rms: res.rms * spacing,
        refined: res.refined,
    })
}

/// Patch-level result (sample units).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PatchPupil {
    pub center: [f32; 2],
    pub radius: f32,
    pub quality: f32,
    pub openness: f32,
    pub inliers: u32,
    pub points: u32,
    pub rms: f32,
    pub refined: bool,
}

pub(crate) fn locate_in_patch(patch: &FloatImage, r_exp: f32) -> Option<PatchPupil> {
    let lo = percentile(&patch.data, 5.0);
    let hi = percentile(&patch.data, 95.0);
    let range = hi - lo;
    if range < 8.0 || patch.width < 8 || patch.height < 8 {
        return None;
    }

    // 1. Glint suppression.
    let half = ((0.15 * r_exp).round() as usize).clamp(1, 3);
    let opened = opening(patch, half);
    let mut clean = patch.clone();
    for (v, &o) in clean.data.iter_mut().zip(&opened.data) {
        if *v - o > 0.2 * range && o < lo + 0.5 * range {
            *v = o;
        }
    }
    // 2. Blur.
    let smooth = gaussian_blur(&clean, (0.08 * r_exp).max(0.6));

    // 3. Coarse centre.
    let (c0, _peak_ratio) = timm_coarse(&smooth, r_exp, hi, range)?;

    // 4. Edge rays + robust circle fit, re-cast from the fitted centre until it settles.
    // On real eyes the fit can be bistable: besides the limbus, the lid margins and eye
    // corners form a second, larger ring of dark-to-bright edges around the iris (a
    // shadowed sclera makes the limbus step the weaker one), and which ring the fit
    // converges to depends on where the coarse centre lands (measured: r = 8.0 px,
    // RMS 0.15-0.2 px vs. r = 11 px, RMS 0.3-0.6 px on the same iris for starts 3 px
    // apart). So when the fit from the coarse centre is poorly supported and of the
    // wrong size, the refinement
    // is repeated from two points ±0.45 r beside it, and a clearly better-supported
    // circle replaces it. (Not from the ROI centre: that is where the caller expects
    // the eye, and starting there biases the result towards it.) A well-supported first fit is kept
    // as it is: choosing among starts on every frame let the result hop between
    // nearly equal solutions on lid-covered irises (measured on the synthetic
    // moving-head session: held-out gaze error 0.076 → 0.119).
    let min_step = 0.06 * range;
    let w = patch.width as f32;
    let h = patch.height as f32;
    let plausible = |f: &CircleFit| {
        let ratio = f.radius / r_exp;
        (0.6..1.6).contains(&ratio)
            && f.inliers >= 6
            && f.center[0] > -0.2 * r_exp
            && f.center[0] < w - 1.0 + 0.2 * r_exp
            && f.center[1] > -0.5 * r_exp
            && f.center[1] < h - 1.0 + 0.5 * r_exp
    };
    let mut fit = refine_circle(&smooth, c0, r_exp, min_step).filter(|(f, _)| plausible(f));
    let first_q = fit.as_ref().map_or(0.0, |(f, _)| fit_quality(f, r_exp));
    let off_size = fit.as_ref().is_none_or(|(f, _)| (f.radius / r_exp).ln().abs() > RETRY_RADIUS_OFF);
    if first_q < RETRY_BELOW_FIT && off_size {
        let starts = [[c0[0] - 0.45 * r_exp, c0[1]], [c0[0] + 0.45 * r_exp, c0[1]]];
        let mut best_q = first_q + RETRY_MARGIN;
        for start in starts {
            let Some(cand) = refine_circle(&smooth, start, r_exp, min_step).filter(|(f, _)| plausible(f)) else {
                continue;
            };
            let q = fit_quality(&cand.0, r_exp);
            if q > best_q {
                best_q = q;
                fit = Some(cand);
            }
        }
    }

    let (center, radius, refined) = match &fit {
        Some((f, _)) => (f.center, f.radius, true),
        None => (c0, r_exp, false),
    };
    let bright = percentile(&smooth.data, 90.0);
    let openness = openness(&smooth, center, radius, bright, range);
    let q_open = ((openness - 0.2) / 0.3).clamp(0.0, 1.0);
    let (quality, inliers, points, rms) = match &fit {
        Some((f, n)) => (fit_quality(f, r_exp) * q_open, f.inliers, *n as u32, f.rms),
        None => (0.15 * q_open, 0, 0, 0.0),
    };
    Some(PatchPupil {
        center,
        radius,
        quality,
        openness,
        inliers,
        points,
        rms,
        refined,
    })
}

/// Fit support in 0..=1: edge points kept, RMS residual (sample units), radius against
/// the expected one, and whether the fit used point-symmetric pairs.
fn fit_quality(f: &CircleFit, r_exp: f32) -> f32 {
    let q_n = ((f.inliers as f32 - 4.0) / 12.0).clamp(0.0, 1.0);
    let q_rms = 1.0 / (1.0 + (f.rms / 0.6).powi(2));
    let q_r = 1.0 - ((f.radius / r_exp).ln().abs() - 0.15).clamp(0.0, 0.3) / 0.3;
    let q_shape = match (f.fixed_radius, f.paired) {
        (false, true) => 1.0,
        (false, false) => 0.8,
        (true, _) => 0.6,
    };
    q_n * q_rms * q_r * q_shape
}

/// Rays + robust circle fit from `start`, re-cast from the fitted centre until it
/// settles. Returns the last fit and the number of edge points found for it.
fn refine_circle(img: &FloatImage, start: [f32; 2], r_exp: f32, min_step: f32) -> Option<(CircleFit, usize)> {
    let mut fit = None;
    let mut origin = start;
    for round in 0..8 {
        let pts = ray_edges(img, origin, r_exp, min_step);
        let n_found = pts.iter().filter(|p| p.is_some()).count();
        match robust_circle(&pts, origin, r_exp) {
            Some(f) => {
                let moved = (f.center[0] - origin[0]).hypot(f.center[1] - origin[1]);
                // Damped updates after a few rounds break 2-cycles caused by an edge
                // point flipping in and out of the inlier set.
                origin = if round < 3 {
                    f.center
                } else {
                    [0.5 * (origin[0] + f.center[0]), 0.5 * (origin[1] + f.center[1])]
                };
                fit = Some((f, n_found));
                if moved < 0.01 {
                    break;
                }
            }
            None => break,
        }
    }
    fit
}

/// Coarse means-of-gradients centre on a 2x downsampled patch. Returns the centre in
/// full-resolution patch coordinates and the peak-to-mean ratio of the objective.
fn timm_coarse(img: &FloatImage, r_exp: f32, hi: f32, range: f32) -> Option<([f32; 2], f32)> {
    let half = downsample2(img);
    let (w, h) = (half.width, half.height);
    if w < 5 || h < 5 {
        return None;
    }
    let r2 = 0.5 * r_exp;
    let (gx, gy) = gradients(&half);
    let mags: Vec<f32> = gx.data.iter().zip(&gy.data).map(|(a, b)| a.hypot(*b)).collect();
    let (mm, ms) = mean_std(&mags);
    let thr = (mm + 0.3 * ms).max(1e-3);
    let mut grads: Vec<[f32; 4]> = Vec::with_capacity(mags.len() / 2);
    for y in 0..h {
        for x in 0..w {
            let m = mags[y * w + x];
            if m > thr {
                grads.push([x as f32, y as f32, gx.at(x, y) / m, gy.at(x, y) / m]);
            }
        }
    }
    if grads.len() < 8 {
        return None;
    }
    let dark = gaussian_blur(&half, (0.35 * r2).max(0.8));
    let max_d2 = (1.8 * r2) * (1.8 * r2);
    let cx0 = (w as f32 - 1.0) * 0.5;
    let cy0 = (h as f32 - 1.0) * 0.5;
    let sig2 = 2.0 * (0.45 * w as f32).powi(2);
    let n_inv = 1.0 / grads.len() as f32;
    let mut best = (f32::MIN, 0usize, 0usize);
    let mut obj = vec![0.0f32; w * h];
    let mut total = 0.0;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let (fx, fy) = (x as f32, y as f32);
            let mut s = 0.0;
            for g in &grads {
                let dx = g[0] - fx;
                let dy = g[1] - fy;
                let d2 = dx * dx + dy * dy;
                if !(0.25..=max_d2).contains(&d2) {
                    continue;
                }
                let dot = dx * g[2] + dy * g[3];
                if dot > 0.0 {
                    s += dot * dot / d2;
                }
            }
            let wd = ((hi - dark.at(x, y)) / range).clamp(0.0, 1.2);
            let prior = (-((fx - cx0).powi(2) + (fy - cy0).powi(2)) / sig2).exp();
            let f = s * n_inv * wd * prior;
            obj[y * w + x] = f;
            total += f;
            if f > best.0 {
                best = (f, x, y);
            }
        }
    }
    if best.0 <= 0.0 {
        return None;
    }
    let (_, bx, by) = best;
    // Parabolic sub-sample on the coarse map (just to start the rays closer).
    let ox = parabola_peak(obj[by * w + bx - 1], obj[by * w + bx], obj[by * w + bx + 1]);
    let oy = parabola_peak(obj[(by - 1) * w + bx], obj[by * w + bx], obj[(by + 1) * w + bx]);
    let mean = total / ((w - 2) * (h - 2)) as f32;
    let ratio = if mean > 0.0 { best.0 / mean } else { 0.0 };
    Some((
        [2.0 * (bx as f32 + ox) + 0.5, 2.0 * (by as f32 + oy) + 0.5],
        ratio,
    ))
}

/// Edge points indexed by ray: `0..RAYS_PER_SIDE` are left rays, the rest right rays.
type Edges = Vec<Option<[f32; 2]>>;

/// Index of the ray pointing in the opposite direction.
#[inline]
fn partner(i: usize) -> usize {
    (i + RAYS_PER_SIDE) % (2 * RAYS_PER_SIDE)
}

/// Casts the ray fan from `c` and returns the strongest dark-to-bright edge on each ray
/// (sub-sample), or `None` for rays without a clear edge.
fn ray_edges(img: &FloatImage, c: [f32; 2], r: f32, min_step: f32) -> Edges {
    const STEP: f32 = 0.25;
    const HALF: usize = 2; // derivative taps at ±0.5 sample
    let rho0 = 0.55 * r;
    let rho1 = 1.7 * r;
    let n = ((rho1 - rho0) / STEP) as usize + 1;
    let mut vals = vec![0.0f32; n + 2 * HALF];
    let mut deriv = vec![0.0f32; n];
    let mut out = vec![None; 2 * RAYS_PER_SIDE];
    for side in 0..2usize {
        for k in 0..RAYS_PER_SIDE {
            // Left ray k points exactly opposite to right ray k.
            let a = (-RAY_HALF_FAN_DEG
                + 2.0 * RAY_HALF_FAN_DEG * k as f32 / (RAYS_PER_SIDE - 1) as f32)
                .to_radians();
            let (s, co) = a.sin_cos();
            let dir = if side == 0 { [-co, -s] } else { [co, s] };
            for (t, v) in vals.iter_mut().enumerate() {
                let rho = rho0 + (t as f32 - HALF as f32) * STEP;
                *v = img.sample(c[0] + rho * dir[0], c[1] + rho * dir[1]);
            }
            let mut best = (f32::MIN, 0usize);
            for i in 0..n {
                let d = vals[i + 2 * HALF] - vals[i];
                deriv[i] = d;
                if d > best.0 {
                    best = (d, i);
                }
            }
            let (dmax, i) = best;
            if dmax < min_step || i == 0 || i == n - 1 {
                continue;
            }
            let sub = parabola_peak(deriv[i - 1], deriv[i], deriv[i + 1]);
            let rho = rho0 + (i as f32 + sub) * STEP;
            // Plateau check: a limbus edge is followed by sclera. If the profile falls
            // back below the edge midpoint within ~0.35 r (a lid margin or lashes right
            // behind the edge), the blurred edge position is pulled; drop the ray. The
            // pairing step later drops its opposite ray too, keeping the fit symmetric.
            let at = |r: f32| img.sample(c[0] + r * dir[0], c[1] + r * dir[1]);
            let v_in = at(rho - 1.0);
            let v_out = at(rho + 0.75);
            let mid = 0.5 * (v_in + v_out);
            if [0.15, 0.25, 0.35].iter().any(|&k| at(rho + k * r) < mid) {
                continue;
            }
            out[side * RAYS_PER_SIDE + k] = Some([c[0] + rho * dir[0], c[1] + rho * dir[1]]);
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct CircleFit {
    center: [f32; 2],
    radius: f32,
    inliers: u32,
    rms: f32,
    fixed_radius: bool,
    /// Fitted on point-symmetric pairs only (unbiased for elliptical irises).
    paired: bool,
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn residuals(pts: &Edges, c: [f32; 2], r: f32) -> Vec<f32> {
    pts.iter()
        .map(|e| match e {
            Some(p) => (p[0] - c[0]).hypot(p[1] - c[1]) - r,
            None => f32::INFINITY,
        })
        .collect()
}

/// Robust circle fit to the ray edge points. Outliers (lid edges, lashes, glasses
/// rims, noise) are trimmed by MAD; then, if enough opposite-ray pairs survive, the
/// final fit uses only complete pairs so that the point set stays point-symmetric
/// about the iris centre.
fn robust_circle(pts: &Edges, c0: [f32; 2], r_exp: f32) -> Option<CircleFit> {
    let found = pts.iter().filter(|p| p.is_some()).count();
    if found < 6 {
        return None;
    }
    // Robust start: distances from the coarse centre against their median.
    let dist: Vec<f32> = residuals(pts, c0, 0.0);
    let mut finite: Vec<f32> = dist.iter().copied().filter(|d| d.is_finite()).collect();
    let med = median(&mut finite);
    let mut abs_dev: Vec<f32> = finite.iter().map(|d| (d - med).abs()).collect();
    let mad = median(&mut abs_dev);
    let thr0 = (0.15 * r_exp).max(2.5 * 1.4826 * mad);
    let mut mask: Vec<bool> = dist.iter().map(|d| (d - med).abs() <= thr0).collect();
    let mut c = c0;
    let mut r = if (0.6..1.6).contains(&(med / r_exp)) { med } else { r_exp };
    let mut fixed = false;
    for _ in 0..5 {
        let left = mask[..RAYS_PER_SIDE].iter().filter(|m| **m).count();
        let right = mask[RAYS_PER_SIDE..].iter().filter(|m| **m).count();
        if left + right < 5 {
            return None;
        }
        fixed = left < 3 || right < 3;
        let r_init = if fixed { r_exp } else { r };
        let (nc, nr) = fit_circle(pts, &mask, c, r_init, fixed)?;
        c = nc;
        r = nr;
        let res = residuals(pts, c, r);
        let mut inl: Vec<f32> = res
            .iter()
            .zip(&mask)
            .filter(|(_, m)| **m)
            .map(|(v, _)| v.abs())
            .collect();
        let mad = median(&mut inl);
        let thr = 0.4f32.max(2.5 * 1.4826 * mad);
        let new_mask: Vec<bool> = res.iter().map(|v| v.abs() <= thr).collect();
        if new_mask == mask {
            break;
        }
        mask = new_mask;
    }
    // Keep only complete opposite pairs when there are enough of them.
    let pair_mask: Vec<bool> = (0..mask.len()).map(|i| mask[i] && mask[partner(i)]).collect();
    let pairs = pair_mask[..RAYS_PER_SIDE].iter().filter(|m| **m).count();
    let mut paired = false;
    if !fixed
        && pairs >= 4
        && let Some((nc, nr)) = fit_circle(pts, &pair_mask, c, r, false)
    {
        c = nc;
        r = nr;
        mask = pair_mask;
        paired = true;
    }
    let res = residuals(pts, c, r);
    let mut n = 0u32;
    let mut ss = 0.0;
    for (v, m) in res.iter().zip(&mask) {
        if *m {
            ss += v * v;
            n += 1;
        }
    }
    if n < 5 {
        return None;
    }
    Some(CircleFit {
        center: c,
        radius: r,
        inliers: n,
        rms: (ss / n as f32).sqrt(),
        fixed_radius: fixed,
        paired,
    })
}

/// Geometric least-squares circle fit (Gauss-Newton). With `fixed_radius` only the
/// centre is estimated.
fn fit_circle(
    pts: &Edges,
    mask: &[bool],
    c0: [f32; 2],
    r0: f32,
    fixed_radius: bool,
) -> Option<([f32; 2], f32)> {
    let mut c = [f64::from(c0[0]), f64::from(c0[1])];
    let mut r = f64::from(r0);
    for _ in 0..12 {
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];
        for (e, m) in pts.iter().zip(mask) {
            let (Some(p), true) = (e, *m) else {
                continue;
            };
            let dx = c[0] - f64::from(p[0]);
            let dy = c[1] - f64::from(p[1]);
            let d = dx.hypot(dy);
            if d < 1e-6 {
                continue;
            }
            let res = d - r;
            let j = [dx / d, dy / d, -1.0];
            for p in 0..3 {
                for q in 0..3 {
                    a[p][q] += j[p] * j[q];
                }
                b[p] += j[p] * res;
            }
        }
        if fixed_radius {
            a[2] = [0.0, 0.0, 1.0];
            a[0][2] = 0.0;
            a[1][2] = 0.0;
            b[2] = 0.0;
        }
        let delta = crate::linalg::solve3(a, b)?;
        c[0] -= delta[0];
        c[1] -= delta[1];
        r -= delta[2];
        if !(c[0].is_finite() && c[1].is_finite() && r.is_finite()) || r <= 0.0 {
            return None;
        }
        if delta[0].abs() + delta[1].abs() + delta[2].abs() < 1e-5 {
            break;
        }
    }
    Some(([c[0] as f32, c[1] as f32], r as f32))
}

/// Openness contrast: bright level of the patch (90th percentile: sclera when the eye
/// is open, lid skin when it is closed) minus the *median* inside a disk of 0.6 r at
/// the centre (iris when open; lid skin when closed — the median ignores a lash line
/// crossing the disk), as a fraction of the patch range.
fn openness(img: &FloatImage, c: [f32; 2], r: f32, bright: f32, range: f32) -> f32 {
    let mut v = [0.0f32; 19];
    v[0] = img.sample(c[0], c[1]);
    for k in 0..6 {
        let a = k as f32 * std::f32::consts::FRAC_PI_3;
        v[1 + k] = img.sample(c[0] + 0.3 * r * a.cos(), c[1] + 0.3 * r * a.sin());
    }
    for k in 0..12 {
        let a = k as f32 * std::f32::consts::FRAC_PI_6;
        v[7 + k] = img.sample(c[0] + 0.6 * r * a.cos(), c[1] + 0.6 * r * a.sin());
    }
    let inner = median(&mut v);
    ((bright - inner) / range).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{render_face, FaceParams, RenderOptions, Rng};

    /// Centre errors (ROI samples) over many random synthetic faces, sorted, plus the
    /// number of eyes rejected.
    fn run_case(glasses: bool, noise: f32, seed: u64, n: usize) -> (Vec<f32>, usize) {
        let mut rng = Rng::new(seed);
        let opts = RenderOptions {
            width: 640,
            height: 480,
            noise_sigma: noise,
            ..RenderOptions::default()
        };
        let mut errs = Vec::new();
        let mut failures = 0;
        for _ in 0..n {
            let ipd = rng.range(55.0, 110.0);
            let params = FaceParams {
                center: [rng.range(260.0, 380.0), rng.range(180.0, 260.0)],
                ipd_px: ipd,
                roll: rng.range(-0.12, 0.12),
                yaw: rng.range(-0.15, 0.15),
                pitch: rng.range(-0.1, 0.1),
                // Camera-frame gaze: x across a monitor, y from top (0) to bottom (0.5)
                // of a monitor below the camera.
                gaze: [rng.range(-0.42, 0.42), rng.range(0.0, 0.5)],
                glasses,
                ..FaceParams::default()
            };
            let (img, truth) = render_face(&params, &opts, &mut rng);
            for e in 0..2 {
                // ROI centred near the eye (not on the iris), as in tracking.
                let ec = truth.eye_centers[e];
                let roi = RotRect {
                    center: [ec[0] + rng.range(-0.04, 0.04) * ipd, ec[1] + rng.range(-0.03, 0.03) * ipd],
                    half_size: [0.3 * ipd, 0.19 * ipd],
                    angle: params.roll,
                };
                let r_px = IRIS_RADIUS_UNITS * ipd;
                match locate_pupil(&img, &roi, r_px) {
                    Some(p) if p.refined && p.quality > 0.25 => {
                        let t = truth.iris_centers[e];
                        let spacing = r_px / TARGET_RADIUS_SAMPLES;
                        errs.push((p.center[0] - t[0]).hypot(p.center[1] - t[1]) / spacing);
                    }
                    _ => failures += 1,
                }
            }
        }
        errs.sort_unstable_by(f32::total_cmp);
        (errs, failures)
    }

    fn stats(errs: &[f32]) -> (f32, f32, f32) {
        let mean = errs.iter().sum::<f32>() / errs.len().max(1) as f32;
        let p95 = errs[((errs.len() as f32 * 0.95) as usize).min(errs.len() - 1)];
        (mean, p95, errs[errs.len() - 1])
    }

    /// Absolute error against the true iris-ellipse centre (ROI samples; the ROI is
    /// sampled so the iris radius is 9 samples, i.e. ~0.6 px at 640x480). This
    /// includes systematic, gaze-dependent bias: when looking down the lids leave only
    /// a thin strip of sclera above and below the iris and the blurred lid margin pulls
    /// the limbus edges by ~0.2-0.7 samples. That part is a smooth function of gaze and
    /// is absorbed by the per-user calibration; frame-to-frame noise is checked in
    /// `pupil_centre_repeatability`, the unoccluded case in
    /// `pupil_centre_unoccluded_is_unbiased`.
    #[test]
    fn pupil_centre_subpixel_on_synthetic_eyes() {
        // Noise sigma 4 DN, glint on, lid occlusion that follows the gaze.
        let (errs, fails) = run_case(false, 4.0, 11, 60);
        let (mean, p95, max) = stats(&errs);
        eprintln!("pupil abs error (ROI samples, r=9): mean {mean:.3} p95 {p95:.3} max {max:.3} failures {fails}/120");
        assert!(mean < 0.4, "mean error {mean}");
        assert!(p95 < 0.85, "p95 error {p95}");
        assert!(max < 1.3, "max error {max}");
        assert!(fails <= 3, "failures {fails}");
    }

    #[test]
    fn pupil_centre_with_glasses_and_heavy_noise() {
        let (errs, fails) = run_case(true, 8.0, 12, 40);
        let (mean, p95, max) = stats(&errs);
        eprintln!("pupil abs error with glasses + 8 DN noise: mean {mean:.3} p95 {p95:.3} max {max:.3} failures {fails}/80");
        assert!(mean < 0.45, "mean error {mean}");
        assert!(p95 < 0.95, "p95 error {p95}");
        assert!(fails <= 6, "failures {fails}");
    }

    /// Unoccluded eye looking roughly into the camera: no lid interaction, so the
    /// error is close to pure noise.
    #[test]
    fn pupil_centre_unoccluded_is_unbiased() {
        let opts = RenderOptions {
            noise_sigma: 4.0,
            ..RenderOptions::default()
        };
        let mut rng = Rng::new(31);
        let mut worst = 0.0f32;
        for k in 0..8 {
            let params = FaceParams {
                ipd_px: 70.0 + 4.0 * k as f32,
                gaze: [rng.range(-0.3, 0.3), rng.range(0.0, 0.15)],
                ..FaceParams::default()
            };
            let (img, truth) = render_face(&params, &opts, &mut rng);
            for e in 0..2 {
                let ipd = params.ipd_px;
                let roi = RotRect {
                    center: truth.eye_centers[e],
                    half_size: [0.3 * ipd, 0.19 * ipd],
                    angle: 0.0,
                };
                let r_px = IRIS_RADIUS_UNITS * ipd;
                let p = locate_pupil(&img, &roi, r_px).unwrap();
                let t = truth.iris_centers[e];
                let err = (p.center[0] - t[0]).hypot(p.center[1] - t[1]) / (r_px / TARGET_RADIUS_SAMPLES);
                worst = worst.max(err);
            }
        }
        eprintln!("pupil unoccluded worst error: {worst:.3} samples");
        assert!(worst < 0.35, "worst {worst}");
    }

    /// Frame-to-frame repeatability: the same geometry with independent sensor noise.
    #[test]
    fn pupil_centre_repeatability() {
        let mut rng = Rng::new(41);
        let opts = RenderOptions {
            noise_sigma: 4.0,
            ..RenderOptions::default()
        };
        let mut sds = Vec::new();
        for _ in 0..6 {
            let params = FaceParams {
                ipd_px: rng.range(60.0, 100.0),
                gaze: [rng.range(-0.4, 0.4), rng.range(0.0, 0.5)],
                ..FaceParams::default()
            };
            let ipd = params.ipd_px;
            let r_px = IRIS_RADIUS_UNITS * ipd;
            let sp = r_px / TARGET_RADIUS_SAMPLES;
            let mut pts = Vec::new();
            for _ in 0..12 {
                let (img, truth) = render_face(&params, &opts, &mut rng);
                let roi = RotRect {
                    center: truth.eye_centers[1],
                    half_size: [0.3 * ipd, 0.19 * ipd],
                    angle: 0.0,
                };
                let p = locate_pupil(&img, &roi, r_px).unwrap();
                pts.push([p.center[0] / sp, p.center[1] / sp]);
            }
            let n = pts.len() as f32;
            let m = [
                pts.iter().map(|p| p[0]).sum::<f32>() / n,
                pts.iter().map(|p| p[1]).sum::<f32>() / n,
            ];
            let var = pts
                .iter()
                .map(|p| (p[0] - m[0]).powi(2) + (p[1] - m[1]).powi(2))
                .sum::<f32>()
                / (n - 1.0);
            sds.push(var.sqrt());
        }
        sds.sort_unstable_by(f32::total_cmp);
        let worst = sds[sds.len() - 1];
        let median = 0.5 * (sds[2] + sds[3]);
        eprintln!("pupil repeatability (2-D sd, ROI samples): median {median:.3} worst {worst:.3} all {sds:?}");
        // Typical geometries are ~0.03-0.08 samples. Looking far down to one side puts
        // the lid margin right at the end of the ray fan; rays then flip between
        // accepted and rejected from frame to frame and the sd rises to ~0.4.
        assert!(median < 0.1, "median sd {median}");
        assert!(worst < 0.45, "worst sd {worst}");
    }

    #[test]
    fn closed_eye_has_low_openness() {
        let mut rng = Rng::new(5);
        let opts = RenderOptions::default();
        let mut open_vals = Vec::new();
        let mut closed_vals = Vec::new();
        for k in 0..10 {
            for closed in [false, true] {
                let params = FaceParams {
                    center: [320.0, 240.0],
                    ipd_px: 70.0 + 3.0 * k as f32,
                    gaze: [rng.range(-0.4, 0.4), rng.range(0.0, 0.5)],
                    eye_open: if closed { 0.0 } else { 1.0 },
                    ..FaceParams::default()
                };
                let (img, truth) = render_face(&params, &opts, &mut rng);
                let ipd = params.ipd_px;
                let roi = RotRect {
                    center: truth.eye_centers[0],
                    half_size: [0.3 * ipd, 0.19 * ipd],
                    angle: 0.0,
                };
                let p = locate_pupil(&img, &roi, IRIS_RADIUS_UNITS * ipd);
                let (o, q) = p.map(|p| (p.openness, p.quality)).unwrap_or((0.0, 0.0));
                if closed {
                    closed_vals.push((o, q));
                } else {
                    open_vals.push((o, q));
                }
            }
        }
        let min_open = open_vals.iter().map(|v| v.0).fold(f32::MAX, f32::min);
        let max_closed = closed_vals.iter().map(|v| v.0).fold(f32::MIN, f32::max);
        let max_closed_q = closed_vals.iter().map(|v| v.1).fold(f32::MIN, f32::max);
        eprintln!("openness: open min {min_open:.3}, closed max {max_closed:.3}, closed max quality {max_closed_q:.3}");
        assert!(min_open > 2.0 * max_closed.max(0.05), "open {min_open} closed {max_closed}");
        assert!(max_closed_q < 0.25);
    }
}
