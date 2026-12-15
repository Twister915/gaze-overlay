//! Head anchor: normalised-cross-correlation template tracking with sub-pixel
//! Lucas-Kanade refinement of translation and scale.
//!
//! A [`Template`] is a zero-mean, unit-norm patch sampled on a grid whose spacing is
//! expressed in *face units* (1 unit = inter-pupillary distance at capture). A [`Pose`]
//! places that grid in a frame: centre (px), `unit` (px per face unit, i.e. the face
//! scale) and roll. Tracking therefore survives leaning in/out (scale search + LK scale
//! refinement) and head roll (the grid is rotated by the roll measured from the eyes).

use crate::imgproc::{
    gaussian_blur, gradients, normalize_plane, normalize_unit, parabola_peak, plane_moments, resample,
    supersample_for, FloatImage, Grid, Integral,
};
use gaze_types::GrayImage;

/// Placement of a template in a frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Pose {
    /// Template centre, frame px.
    pub center: [f32; 2],
    /// Frame pixels per face unit (face scale).
    pub unit: f32,
    /// In-plane rotation, radians.
    pub roll: f32,
}

/// Zero-mean, unit-norm template.
#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    /// Samples along x.
    pub width: usize,
    /// Samples along y.
    pub height: usize,
    /// Sample spacing in face units.
    pub spacing: f32,
    /// `width * height` normalised samples (zero mean, unit Euclidean norm).
    pub data: Vec<f32>,
}

/// Result of a tracking step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackResult {
    /// Refined pose.
    pub pose: Pose,
    /// Normalised cross-correlation at the refined pose, -1..=1.
    pub ncc: f32,
}

/// Minimum raw standard deviation (DN) for a patch to be usable as a template.
pub const MIN_TEMPLATE_STD: f32 = 2.5;

/// Matching normalisation. Every patch (and the template) has its least-squares
/// illumination plane `a + b·x + c·y` removed, not just its mean, before the unit-norm
/// scaling: a screen or window lighting one side of the face puts a brightness ramp
/// across the nose bridge that plain zero-mean NCC reads as structure (NCC fell to 0.6
/// and the match shifted by up to 0.5 px under a ±60% side light; with the plane
/// removed: NCC 0.97, shift ≤ 0.1-0.3 px). Templates are still stored zero-mean,
/// unit-norm (the persisted format is unchanged); their plane is removed at match time.
fn normalize_match(data: &mut [f32], w: usize, h: usize) -> f32 {
    normalize_plane(data, w, h)
}

impl Template {
    /// Sampling grid of this template at `pose`.
    pub fn grid(&self, pose: &Pose) -> Grid {
        Grid::centered(
            pose.center,
            pose.unit * self.spacing,
            pose.roll,
            self.width,
            self.height,
        )
    }

    /// Captures a template from `frame` at `pose`. Returns `None` when the patch is too
    /// flat to track (raw standard deviation below [`MIN_TEMPLATE_STD`]).
    pub fn capture(
        frame: &GrayImage,
        pose: &Pose,
        width: usize,
        height: usize,
        spacing: f32,
    ) -> Option<Template> {
        if width < 4 || height < 4 || spacing.is_nan() || spacing <= 0.0 || pose.unit.is_nan() || pose.unit <= 0.0 {
            return None;
        }
        let grid = Grid::centered(pose.center, pose.unit * spacing, pose.roll, width, height);
        let mut patch = resample(frame, &grid, supersample_for(grid.spacing()));
        let std = normalize_unit(&mut patch.data);
        (std >= MIN_TEMPLATE_STD).then_some(Template {
            width,
            height,
            spacing,
            data: patch.data,
        })
    }

    /// Patch at `pose` in the matching domain, normalised like the matcher does
    /// (illumination plane removed, unit norm). Returns it and its residual std.
    fn sample_norm(&self, frame: &GrayImage, pose: &Pose) -> (FloatImage, f32) {
        let grid = self.grid(pose);
        let mut p = resample(frame, &grid, supersample_for(grid.spacing()));
        let s = normalize_match(&mut p.data, self.width, self.height);
        (p, s)
    }

    /// The template as the matcher uses it: with its own illumination plane removed
    /// (a no-op for templates already free of one) and renormalised.
    fn matching_data(&self) -> Vec<f32> {
        let mut d = self.data.clone();
        if normalize_match(&mut d, self.width, self.height) > 0.0 {
            d
        } else {
            self.data.clone()
        }
    }

    /// NCC of this template against `frame` at exactly `pose`.
    pub fn score(&self, frame: &GrayImage, pose: &Pose) -> f32 {
        if !template_ok(self) {
            return -1.0;
        }
        let (p, _) = self.sample_norm(frame, pose);
        p.data.iter().zip(&self.matching_data()).map(|(a, b)| a * b).sum()
    }

    /// 2x2-averaged, renormalised copy (for coarse search).
    fn half(&self) -> Template {
        let w = self.width / 2;
        let h = self.height / 2;
        let mut data = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = |xx: usize, yy: usize| self.data[yy * self.width + xx];
                data[y * w + x] =
                    0.25 * (i(2 * x, 2 * y) + i(2 * x + 1, 2 * y) + i(2 * x, 2 * y + 1) + i(2 * x + 1, 2 * y + 1));
            }
        }
        normalize_unit(&mut data);
        Template {
            width: w,
            height: h,
            spacing: self.spacing * 2.0,
            data,
        }
    }
}

/// Averages aligned patches from several frames into one template. Single-frame
/// templates carry the full sensor noise of that frame, which on a low-texture region
/// like the nose bridge limits sub-pixel precision; averaging N frames divides that
/// noise variance by N.
#[derive(Debug, Clone)]
pub struct TemplateAccumulator {
    width: usize,
    height: usize,
    spacing: f32,
    sum: Vec<f32>,
    count: u32,
}

impl TemplateAccumulator {
    /// Empty accumulator for templates of the given geometry.
    pub fn new(width: usize, height: usize, spacing: f32) -> Self {
        Self {
            width,
            height,
            spacing,
            sum: vec![0.0; width * height],
            count: 0,
        }
    }

    /// Adds the patch of `frame` at `pose` (normalised per frame, so exposure changes
    /// between frames do not matter). Flat patches are ignored.
    pub fn add(&mut self, frame: &GrayImage, pose: &Pose) {
        let grid = Grid::centered(pose.center, pose.unit * self.spacing, pose.roll, self.width, self.height);
        let mut patch = resample(frame, &grid, supersample_for(grid.spacing()));
        let std = normalize_unit(&mut patch.data);
        if std >= MIN_TEMPLATE_STD {
            self.sum.iter_mut().zip(&patch.data).for_each(|(s, v)| *s += v);
            self.count += 1;
        }
    }

    /// Number of frames accumulated.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Normalised mean template, or `None` if nothing usable was added.
    pub fn finish(&self) -> Option<Template> {
        if self.count == 0 {
            return None;
        }
        let mut data = self.sum.clone();
        (normalize_unit(&mut data) > 0.0).then_some(Template {
            width: self.width,
            height: self.height,
            spacing: self.spacing,
            data,
        })
    }
}

/// Dense NCC of a `tw x th` plane-free, unit-norm template `tpl` (see
/// [`Template::matching_data`]) over all placements inside `region`. Each placement's
/// illumination plane is removed in the
/// normaliser (window moments from integral images); the numerator needs no
/// correction because the template is orthogonal to that plane. Returns the map and
/// its width/height.
fn ncc_map(region: &FloatImage, tpl: &[f32], tw: usize, th: usize) -> (Vec<f32>, usize, usize) {
    if region.width < tw || region.height < th || tpl.len() != tw * th {
        return (Vec::new(), 0, 0);
    }
    let mw = region.width - tw + 1;
    let mh = region.height - th + 1;
    let integral = Integral::new(region);
    let n = (tw * th) as f64;
    let (hx, hy, sxx, syy) = plane_moments(tw, th);
    let mut map = vec![-1.0f32; mw * mh];
    for oy in 0..mh {
        for ox in 0..mw {
            let mut num = 0.0f32;
            for j in 0..th {
                let r = &region.data[(oy + j) * region.width + ox..][..tw];
                let t = &tpl[j * tw..][..tw];
                num += r.iter().zip(t).map(|(a, b)| a * b).sum::<f32>();
            }
            let (s, sq, sx, sy) = integral.rect_moments(ox, oy, tw, th);
            // Residual sum of squares after removing the window's plane: the window's
            // centred first moments are Σ(x-cx)v = sx - cx·s (cx = window centre).
            let px = sx - (ox as f64 + hx) * s;
            let py = sy - (oy as f64 + hy) * s;
            let var = sq - s * s / n - px * px / sxx - py * py / syy;
            if var > 1e-6 * n {
                map[oy * mw + ox] = num / var.sqrt() as f32;
            }
        }
    }
    (map, mw, mh)
}

struct MapPeak {
    ncc: f32,
    /// Sub-sample offset of the peak from the region centre, in template samples.
    offset: [f32; 2],
}

fn best_in_map(map: &[f32], mw: usize, mh: usize) -> Option<MapPeak> {
    if map.is_empty() {
        return None;
    }
    let (mut bi, mut bv) = (0usize, f32::MIN);
    for (i, &v) in map.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    let (bx, by) = (bi % mw, bi / mw);
    let sx = if bx > 0 && bx + 1 < mw {
        parabola_peak(map[bi - 1], bv, map[bi + 1])
    } else {
        0.0
    };
    let sy = if by > 0 && by + 1 < mh {
        parabola_peak(map[bi - mw], bv, map[bi + mw])
    } else {
        0.0
    };
    let cx = (mw as f32 - 1.0) * 0.5;
    let cy = (mh as f32 - 1.0) * 0.5;
    Some(MapPeak {
        ncc: bv,
        offset: [bx as f32 + sx - cx, by as f32 + sy - cy],
    })
}

/// Exhaustive NCC search of `tpl` around `pose.center` (±`radius` template samples)
/// at each scale factor in `scales`. Returns the best pose (sub-sample interpolated)
/// and its peak NCC.
fn grid_search(
    frame: &GrayImage,
    tpl: &Template,
    pose: &Pose,
    radius: usize,
    scales: &[f32],
) -> Option<TrackResult> {
    if !template_ok(tpl) {
        return None;
    }
    let td = tpl.matching_data();
    let mut best: Option<(f32, Pose)> = None;
    for &f in scales {
        let unit = pose.unit * f;
        if !pose_ok(&Pose { unit, ..*pose }) {
            continue;
        }
        let spacing = unit * tpl.spacing;
        let grid = Grid::centered(
            pose.center,
            spacing,
            pose.roll,
            tpl.width + 2 * radius,
            tpl.height + 2 * radius,
        );
        let region = resample(frame, &grid, supersample_for(spacing));
        let (map, mw, mh) = ncc_map(&region, &td, tpl.width, tpl.height);
        let Some(pk) = best_in_map(&map, mw, mh) else {
            continue;
        };
        if best.as_ref().is_none_or(|b| pk.ncc > b.0) {
            let (s, c) = pose.roll.sin_cos();
            let (ox, oy) = (pk.offset[0] * spacing, pk.offset[1] * spacing);
            best = Some((
                pk.ncc,
                Pose {
                    center: [pose.center[0] + ox * c - oy * s, pose.center[1] + ox * s + oy * c],
                    unit,
                    roll: pose.roll,
                },
            ));
        }
    }
    best.map(|(ncc, pose)| TrackResult { pose, ncc })
}

/// Largest face unit (px) a pose may have: far beyond any real face, small enough
/// that sampling-grid arithmetic stays finite in `f32`.
const MAX_POSE_UNIT: f32 = 1e5;

/// A pose the sampling and refinement arithmetic can work with (finite centre and
/// roll, face unit in `(0, MAX_POSE_UNIT]`). Anything else (from an absurd face box,
/// say) would end in NaN steps, and `clamp` with NaN bounds panics.
fn pose_ok(p: &Pose) -> bool {
    p.center.iter().all(|v| v.is_finite() && v.abs() < 1e7)
        && p.roll.is_finite()
        && p.unit > 0.0
        && p.unit <= MAX_POSE_UNIT
}

/// Template fields are public: refuse inconsistent ones instead of indexing out of
/// bounds.
fn template_ok(t: &Template) -> bool {
    t.width >= 2 && t.height >= 2 && t.data.len() == t.width * t.height && t.spacing.is_finite() && t.spacing > 0.0
}

/// Gauss-Newton refinement of centre and scale (roll held fixed), maximising the
/// zero-mean normalised match. Returns the refined pose and its NCC.
pub fn refine(frame: &GrayImage, tpl: &Template, start: &Pose, iterations: usize) -> TrackResult {
    let (tw, th) = (tpl.width, tpl.height);
    if !pose_ok(start) || !template_ok(tpl) {
        return TrackResult { pose: *start, ncc: -1.0 };
    }
    let td = tpl.matching_data();
    // Template gradients (sample units) from a lightly blurred copy: residual noise in
    // the template would otherwise inflate J^T J and shrink every step.
    let blurred = gaussian_blur(
        &FloatImage {
            width: tw,
            height: th,
            data: td.clone(),
        },
        0.7,
    );
    let (tgx, tgy) = gradients(&blurred);
    let hx = (tw as f32 - 1.0) * 0.5;
    let hy = (th as f32 - 1.0) * 0.5;
    let mut pose = *start;
    let (mut patch, s0) = tpl.sample_norm(frame, &pose);
    if s0 <= 0.0 {
        return TrackResult { pose, ncc: 0.0 };
    }
    let mut ncc: f32 = patch.data.iter().zip(&td).map(|(a, b)| a * b).sum();
    let (s, c) = pose.roll.sin_cos();
    // Jacobian columns up to the per-pose factors 1/(unit*spacing) (centre) and 1/unit
    // (scale): d(patch)/d(center) = R grad / (unit*spacing), d(patch)/d(unit) =
    // grad·q / unit. The patch is renormalised (illumination plane removed, unit norm)
    // every time, so each column is projected onto the tangent space of that
    // normalisation: remove its components along the plane basis and along the
    // template. Without this, the mean change that scaling causes biases the scale
    // (and through it the centre).
    let n = tw * th;
    let (phx, phy, sxx, syy) = plane_moments(tw, th);
    let mut cols = vec![[0.0f64; 3]; n];
    for y in 0..th {
        for x in 0..tw {
            let i = y * tw + x;
            let (gx, gy) = (f64::from(tgx.data[i]), f64::from(tgy.data[i]));
            let (cf, sf) = (f64::from(c), f64::from(s));
            cols[i] = [
                cf * gx - sf * gy,
                sf * gx + cf * gy,
                gx * f64::from(x as f32 - hx) + gy * f64::from(y as f32 - hy),
            ];
        }
    }
    for p in 0..3 {
        let mean = cols.iter().map(|j| j[p]).sum::<f64>() / n as f64;
        cols.iter_mut().for_each(|j| j[p] -= mean);
        let (mut ax, mut ay) = (0.0, 0.0);
        for (i, j) in cols.iter().enumerate() {
            ax += j[p] * ((i % tw) as f64 - phx);
            ay += j[p] * ((i / tw) as f64 - phy);
        }
        for (i, j) in cols.iter_mut().enumerate() {
            j[p] -= ax / sxx * ((i % tw) as f64 - phx) + ay / syy * ((i / tw) as f64 - phy);
        }
        let along: f64 = cols.iter().zip(&td).map(|(j, t)| j[p] * f64::from(*t)).sum();
        cols.iter_mut().zip(&td).for_each(|(j, t)| j[p] -= along * f64::from(*t));
    }
    let mut damping = 1.0f32;
    for _ in 0..iterations {
        let k = f64::from(pose.unit * tpl.spacing);
        let scale = [1.0 / k, 1.0 / k, 1.0 / f64::from(pose.unit)];
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];
        for (i, col) in cols.iter().enumerate() {
            let j = [col[0] * scale[0], col[1] * scale[1], col[2] * scale[2]];
            let e = f64::from(td[i] - patch.data[i]);
            for p in 0..3 {
                for q in 0..3 {
                    a[p][q] += j[p] * j[q];
                }
                b[p] += j[p] * e;
            }
        }
        let k = k as f32;
        let Some(d) = crate::linalg::solve3(a, b).filter(|d| d.iter().all(|v| v.is_finite())) else {
            break;
        };
        // Limit the step to ~1.5 samples / 5% scale per iteration.
        let lim = 1.5 * f64::from(k);
        let step = [
            damping * d[0].clamp(-lim, lim) as f32,
            damping * d[1].clamp(-lim, lim) as f32,
            damping * (d[2] as f32).clamp(-0.05 * pose.unit, 0.05 * pose.unit),
        ];
        let cand = Pose {
            center: [pose.center[0] + step[0], pose.center[1] + step[1]],
            unit: pose.unit + step[2],
            roll: pose.roll,
        };
        if !pose_ok(&cand) {
            break;
        }
        let (cand_patch, cs) = tpl.sample_norm(frame, &cand);
        if cs <= 0.0 {
            break;
        }
        let cand_ncc: f32 = cand_patch.data.iter().zip(&td).map(|(a, b)| a * b).sum();
        // Near the optimum the NCC surface is flat and noisy, so tolerate tiny drops;
        // back off on real ones.
        if cand_ncc < ncc - 2e-3 {
            damping *= 0.5;
            if damping < 0.2 {
                break;
            }
            continue;
        }
        pose = cand;
        patch = cand_patch;
        ncc = cand_ncc;
        if step[0].abs() + step[1].abs() < 0.003 * k && step[2].abs() < 2e-4 * pose.unit {
            break;
        }
    }
    TrackResult { pose, ncc }
}

/// Local tracking step: NCC grid search (±`radius` samples, scale factors `scales`)
/// around `predicted`, then sub-pixel refinement.
pub fn track_local(
    frame: &GrayImage,
    tpl: &Template,
    predicted: &Pose,
    radius: usize,
    scales: &[f32],
) -> Option<TrackResult> {
    let coarse = grid_search(frame, tpl, predicted, radius, scales)?;
    let fine = refine(frame, tpl, &coarse.pose, 10);
    Some(if fine.ncc >= coarse.ncc - 0.02 { fine } else { coarse })
}

/// Wide search for (re)acquisition: half-resolution NCC over a square of ±`radius_px`
/// around `center` for each candidate face scale in `units`, then a local search and
/// refinement at full resolution.
pub fn search_wide(
    frame: &GrayImage,
    tpl: &Template,
    center: [f32; 2],
    radius_px: f32,
    units: &[f32],
    roll: f32,
) -> Option<TrackResult> {
    if !template_ok(tpl) || !radius_px.is_finite() {
        return None;
    }
    let half = tpl.half();
    let mut best: Option<TrackResult> = None;
    for &unit in units {
        if !pose_ok(&Pose { center, unit, roll }) {
            continue;
        }
        let spacing = unit * half.spacing;
        let r = ((radius_px / spacing).ceil() as usize).clamp(1, 64);
        let pose = Pose { center, unit, roll };
        if let Some(res) = grid_search(frame, &half, &pose, r, &[1.0])
            && best.as_ref().is_none_or(|b| res.ncc > b.ncc)
        {
            best = Some(res);
        }
    }
    let coarse = best?;
    track_local(frame, tpl, &coarse.pose, 3, &[0.97, 1.0, 1.03])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{render_face, FaceParams, RenderOptions, Rng};

    const W: usize = 26;
    const H: usize = 30;
    const SP: f32 = 0.02;

    fn bridge_pose(p: &FaceParams) -> Pose {
        let (s, c) = p.roll.sin_cos();
        let off = [0.0f32, -0.06];
        Pose {
            center: [
                p.center[0] + p.ipd_px * (off[0] * c - off[1] * s),
                p.center[1] + p.ipd_px * (off[0] * s + off[1] * c),
            ],
            unit: p.ipd_px,
            roll: p.roll,
        }
    }

    #[test]
    fn ncc_tracker_subpixel_translation_and_scale() {
        let opts = RenderOptions {
            noise_sigma: 3.0,
            ..RenderOptions::default()
        };
        let mut rng = Rng::new(21);
        let base = FaceParams {
            ipd_px: 64.0,
            ..FaceParams::default()
        };
        // Template averaged over 10 noisy frames, as the tracker does at reference
        // capture (single-frame templates are noise-limited on the smooth bridge).
        let mut acc = TemplateAccumulator::new(W, H, SP);
        for _ in 0..10 {
            let (img0, _) = render_face(&base, &opts, &mut rng);
            acc.add(&img0, &bridge_pose(&base));
        }
        let tpl = acc.finish().expect("texture");
        let mut errs = Vec::new();
        let mut scale_errs = Vec::new();
        for k in 0..24 {
            let dx = rng.range(-6.0, 6.0);
            let dy = rng.range(-6.0, 6.0);
            let sc = if k % 2 == 0 { 1.0 } else { rng.range(0.94, 1.06) };
            let p = FaceParams {
                center: [base.center[0] + dx, base.center[1] + dy],
                ipd_px: base.ipd_px * sc,
                // Gaze changes must not move the anchor.
                gaze: [rng.range(-0.4, 0.4), rng.range(0.0, 0.5)],
                ..base
            };
            let (img, _) = render_face(&p, &opts, &mut rng);
            let truth = bridge_pose(&p);
            let r = track_local(&img, &tpl, &bridge_pose(&base), 6, &[0.96, 1.0, 1.04]).unwrap();
            let e = (r.pose.center[0] - truth.center[0]).hypot(r.pose.center[1] - truth.center[1]);
            errs.push(e);
            scale_errs.push((r.pose.unit / truth.unit - 1.0).abs());
            assert!(r.ncc > 0.8, "ncc {}", r.ncc);
        }
        errs.sort_unstable_by(f32::total_cmp);
        let mean = errs.iter().sum::<f32>() / errs.len() as f32;
        let max = errs[errs.len() - 1];
        let smax = scale_errs.iter().cloned().fold(0.0, f32::max);
        eprintln!("anchor: mean err {mean:.3}px max {max:.3}px, max scale err {:.2}%", smax * 100.0);
        // Position: sub-pixel. Scale from a 0.5 x 0.6 face-unit patch of smooth skin is
        // noise-limited (1% scale = 0.3 px at the patch border), which is why the
        // tracker normalises features by the (much more precise) pupil distance and
        // only uses the anchor scale for sampling the template.
        assert!(mean < 0.12, "mean {mean}");
        assert!(max < 0.3, "max {max}");
        assert!(smax < 0.02, "scale err {smax}");
    }

    /// Regression: an infinite face unit (from an infinite face box) used to turn the
    /// Gauss-Newton step into NaN, and `f64::clamp` with NaN bounds panics.
    #[test]
    fn hostile_poses_do_not_panic() {
        let opts = RenderOptions::default();
        let mut rng = Rng::new(4);
        let base = FaceParams::default();
        let (img, _) = render_face(&base, &opts, &mut rng);
        let tpl = Template::capture(&img, &bridge_pose(&base), W, H, SP).unwrap();
        let (n, i) = (f32::NAN, f32::INFINITY);
        for unit in [n, i, -i, 0.0, -5.0, 1e-30, 1e30, 3e38, 64.0] {
            for center in [[n, 0.0], [i, i], [-i, 5.0], [1e30, 1e30], [320.0, 233.0]] {
                for roll in [n, i, 0.0] {
                    let pose = Pose { center, unit, roll };
                    let r = refine(&img, &tpl, &pose, 10);
                    assert!(r.ncc.is_finite(), "{pose:?}");
                    if let Some(r) = track_local(&img, &tpl, &pose, 3, &[0.97, 1.0, 1.03]) {
                        assert!(r.ncc.is_finite() && r.pose.unit.is_finite(), "{pose:?}");
                    }
                    let _ = search_wide(&img, &tpl, center, 40.0, &[unit, 2.0 * unit], roll);
                    let _ = search_wide(&img, &tpl, center, f32::INFINITY, &[unit], roll);
                }
            }
        }
        // An inconsistent template (public fields) is refused, not indexed out of bounds.
        let bad = Template { data: vec![0.1; 3], ..tpl.clone() };
        assert_eq!(refine(&img, &bad, &bridge_pose(&base), 5).ncc, -1.0);
        assert!(track_local(&img, &bad, &bridge_pose(&base), 3, &[1.0]).is_none());
        assert!(search_wide(&img, &bad, base.center, 30.0, &[64.0], 0.0).is_none());
    }

    /// Multiplies the frame by a horizontal light ramp `1 + s·(x-cx)/unit` (a screen or
    /// window lighting one side of the face), clamped to 0..=255.
    fn relight(img: &GrayImage, s: f32, cx: f32, unit: f32) -> GrayImage {
        let w = img.width as usize;
        let mut out = img.clone();
        for (i, v) in out.data.iter_mut().enumerate() {
            let g = 1.0 + s * ((i % w) as f32 - cx) / unit;
            *v = (f32::from(*v) * g.max(0.0)).round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    /// Illumination robustness: under a strong, changing side-light gradient the
    /// plane-compensated match keeps the anchor (high NCC, sub-pixel position), where
    /// plain zero-mean NCC dropped to 0.6 (480p) and lost the anchor at ±70%.
    #[test]
    fn anchor_survives_changing_light_gradient() {
        let opts = RenderOptions {
            noise_sigma: 3.0,
            ..RenderOptions::default()
        };
        let mut rng = Rng::new(31);
        let base = FaceParams::default();
        let mut acc = TemplateAccumulator::new(W, H, SP);
        for _ in 0..10 {
            let (img0, _) = render_face(&base, &opts, &mut rng);
            acc.add(&img0, &bridge_pose(&base));
        }
        let tpl = acc.finish().unwrap();
        let mut worst_plain = 1.0f32;
        for (k, s) in [-0.7f32, -0.4, 0.0, 0.3, 0.6, 0.7].into_iter().enumerate() {
            let p = FaceParams {
                center: [base.center[0] + 2.5 * k as f32 - 6.0, base.center[1] + 1.5],
                ..base
            };
            let (img, _) = render_face(&p, &opts, &mut rng);
            let img = relight(&img, s, p.center[0], p.ipd_px);
            let truth = bridge_pose(&p);
            // Plain zero-mean NCC at the true pose, for comparison.
            let grid = tpl.grid(&truth);
            let mut raw = resample(&img, &grid, supersample_for(grid.spacing())).data;
            normalize_unit(&mut raw);
            worst_plain = worst_plain.min(raw.iter().zip(&tpl.data).map(|(a, b)| a * b).sum());
            let r = track_local(&img, &tpl, &bridge_pose(&base), 6, &[0.97, 1.0, 1.03]).unwrap();
            let e = (r.pose.center[0] - truth.center[0]).hypot(r.pose.center[1] - truth.center[1]);
            eprintln!("light {s:+.1}: err {e:.3}px ncc {:.3}", r.ncc);
            assert!(r.ncc > 0.9, "light {s}: ncc {}", r.ncc);
            assert!(e < 0.5, "light {s}: err {e}");
            // Wide re-search (the lost-anchor path) works under the same light.
            let units: Vec<f32> = [0.95, 1.0, 1.05].iter().map(|f| f * base.ipd_px).collect();
            let w = search_wide(&img, &tpl, base.center, 40.0, &units, 0.0).unwrap();
            let e = (w.pose.center[0] - truth.center[0]).hypot(w.pose.center[1] - truth.center[1]);
            assert!(e < 0.5 && w.ncc > 0.9, "light {s}: wide err {e} ncc {}", w.ncc);
        }
        eprintln!("plain zero-mean NCC at the truth, worst: {worst_plain:.3}");
        assert!(worst_plain < 0.8, "the test light is not challenging: {worst_plain}");
    }

    /// The dense map's plane correction (integral-image moments) gives the same score
    /// as explicit plane removal of the patch.
    #[test]
    fn ncc_map_matches_explicit_plane_ncc() {
        let mut rng = Rng::new(3);
        let (rw, rh, tw, th) = (17, 13, 7, 6);
        let region = FloatImage {
            width: rw,
            height: rh,
            data: (0..rw * rh).map(|i| rng.normal() + 0.3 * (i % rw) as f32 - 0.2 * (i / rw) as f32).collect(),
        };
        let mut t: Vec<f32> = (0..tw * th).map(|_| rng.normal()).collect();
        normalize_plane(&mut t, tw, th);
        let (map, mw, mh) = ncc_map(&region, &t, tw, th);
        assert_eq!((mw, mh), (rw - tw + 1, rh - th + 1));
        for oy in 0..mh {
            for ox in 0..mw {
                let mut p: Vec<f32> = (0..th).flat_map(|j| (0..tw).map(move |i| (i, j))).map(|(i, j)| region.at(ox + i, oy + j)).collect();
                normalize_plane(&mut p, tw, th);
                let direct: f32 = p.iter().zip(&t).map(|(a, b)| a * b).sum();
                assert!((direct - map[oy * mw + ox]).abs() < 1e-4, "{ox},{oy}: {direct} vs {}", map[oy * mw + ox]);
            }
        }
    }

    #[test]
    fn wide_search_reacquires() {
        let opts = RenderOptions::default();
        let mut rng = Rng::new(4);
        let base = FaceParams::default();
        let (img0, _) = render_face(&base, &opts, &mut rng);
        let tpl = Template::capture(&img0, &bridge_pose(&base), W, H, SP).unwrap();
        let p = FaceParams {
            center: [base.center[0] + 37.0, base.center[1] - 21.0],
            ipd_px: base.ipd_px * 1.08,
            ..base
        };
        let (img, _) = render_face(&p, &opts, &mut rng);
        let truth = bridge_pose(&p);
        let units: Vec<f32> = [0.9, 1.0, 1.1].iter().map(|f| f * base.ipd_px).collect();
        let r = search_wide(&img, &tpl, base.center, 60.0, &units, 0.0).unwrap();
        let e = (r.pose.center[0] - truth.center[0]).hypot(r.pose.center[1] - truth.center[1]);
        assert!(e < 0.5 && r.ncc > 0.85, "err {e} ncc {}", r.ncc);
    }
}
