//! Eye-pair acquisition from an OS face box.
//!
//! The face box says where the face is, not where the eyes are: between people, with head
//! yaw (the box follows the head silhouette, the eyes move with the face) and with hair or
//! headphones the eyes can sit anywhere in a band across the upper face. Picking the
//! darkest blob in a fixed ROI per eye (the first version) lands on hair, a fringe,
//! eyebrows or a headphone cup whenever the real eye is not where the fixed ROI expects
//! it. Instead:
//!
//! 1. **Candidates.** A coarse map over the eye band scores every position for an
//!    iris-like structure: a dark disc of the expected iris radius with brighter
//!    surroundings to the left, to the right and below (sclera, eye corners, lower lid /
//!    cheek). Large dark regions (hair, headphones, beard) and horizontally elongated ones
//!    (eyebrows, a fringe edge, lash lines) fail the "brighter on both sides" test. The
//!    best few local maxima are kept.
//! 2. **Refinement.** Each candidate gets the full iris localisation
//!    ([`crate::pupil::locate_pupil`]) in a small ROI around it, then an *eye-likeness*
//!    score from the refined disc: Weber contrast of the iris against the sides and below.
//! 3. **Pair.** The pair is chosen jointly: similar height allowing for roll, a distance
//!    that is a plausible fraction of the box width, a midpoint near the box's vertical
//!    midline (allowing for moderate yaw), similar fitted radii, and a radius that fits
//!    the distance. The best pair by (candidate scores × geometry prior) wins if it clears
//!    a minimum score.

use crate::imgproc::{percentile, resample, sample_gray, supersample_for, Grid, Integral};
use crate::pupil::{locate_pupil, PupilResult, RotRect, IRIS_RADIUS_UNITS};
use crate::tracker::FaceBoxGeometry;
use gaze_types::{FaceBox, GrayImage};

/// Coarse map sampling: expected iris radius in samples.
const MAP_RADIUS_SAMPLES: f32 = 3.5;
/// Candidates refined per search.
const MAX_CANDIDATES: usize = 10;
/// Minimum normalised coarse contrast for a candidate.
const MIN_BLOB: f32 = 0.06;
/// Largest |pair midpoint − box centre| (fraction of box width): head yaw shifts the eyes
/// sideways inside the detector's box (measured on real boxes: 0.13–0.19 of the width at
/// roughly 35–40° yaw).
pub const MAX_MID_OFFSET: f32 = 0.25;
/// Midpoint offset (fraction of box width) at which the yaw-foreshortened pair distance
/// would vanish; with it, `sqrt(1 - (mid_dx / YAW_MID_SCALE)²)` is the expected pair
/// distance relative to the frontal one (0.78 at the 0.19 offset measured at ~40° yaw).
const YAW_MID_SCALE: f32 = 0.3;
/// Allowed range of (eye distance / box width) / [`FaceBoxGeometry::ipd_ratio`]: people
/// differ, and yaw foreshortens the distance (≈0.8× at 30-35°).
pub const IPD_RANGE: [f32; 2] = [0.66, 1.35];
/// Largest roll of the eye line, radians.
pub const MAX_PAIR_ROLL: f32 = 0.35;
/// Minimum eye-likeness ([`EyeCandidate::eyeness`]) for a candidate to be paired.
pub const MIN_EYENESS: f32 = 0.2;
/// Eye-likeness at the coarse blob position below which a candidate is not refined
/// (and not paired): saves the circle fits on hair, brows and headphones.
const PREFILTER_EYENESS: f32 = 0.05;
/// Minimum pair score for an acquisition.
pub const MIN_PAIR_SCORE: f32 = 0.12;
/// Minimum localisation quality of the better-fitted member of a pair.
pub const MIN_BEST_FIT: f32 = 0.3;

/// One iris candidate of an [`EyePairSearch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeCandidate {
    /// Coarse map position, frame px.
    pub coarse: [f32; 2],
    /// Normalised coarse contrast (iris vs. sides / below), roughly 0..1.
    pub blob: f32,
    /// Refined iris; when the circle fit failed, the coarse position at the expected
    /// radius with `refined == false` and zero quality. `None` only for candidates that
    /// were never evaluated.
    pub pupil: Option<PupilResult>,
    /// 0..=1 eye-likeness of the refined disc (iris darker than both sides and below).
    pub eyeness: f32,
    /// Candidate score used for pairing (0 = unusable).
    pub score: f32,
}

/// The chosen eye pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyePair {
    /// Refined irises, index 0 = image-left eye.
    pub eyes: [PupilResult; 2],
    /// Indices into [`EyePairSearch::candidates`].
    pub candidates: [usize; 2],
    /// Pair score (candidate scores × geometry prior).
    pub score: f32,
    /// Iris-centre distance, px.
    pub ipd_px: f32,
    /// Roll of the eye line, radians.
    pub roll: f32,
}

/// Result of [`find_eye_pair`], with everything a debug overlay may want to draw.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EyePairSearch {
    /// The band iris centres were searched in, frame px.
    pub band: RotRect,
    /// Expected iris radius, px.
    pub expected_radius: f32,
    /// Refined candidates, best coarse contrast first.
    pub candidates: Vec<EyeCandidate>,
    /// The accepted pair, if any.
    pub pair: Option<EyePair>,
}

/// Eye-likeness of an iris disc at `c` with radius `r` (frame px): Weber contrast of the
/// iris (median inside 0.55 r) against the median brightness beside it on the left, on
/// the right (arcs at 1.45-2.1 r within ±25° of horizontal) and below (1.5-2.2 r within
/// ±30° of vertical), mapped to 0..=1. Hair, headphones and eyebrows are not darker than
/// their own surroundings on all three sides; an iris is (sclera or eye corners beside
/// it, the lower lid and cheek below). Returns `(eyeness, weber contrast)`.
pub fn eye_likeness(frame: &GrayImage, c: [f32; 2], r: f32) -> (f32, f32) {
    if !(r.is_finite() && r > 0.5 && c.iter().all(|v| v.is_finite())) {
        return (0.0, 0.0);
    }
    let mut inner = [0.0f32; 13];
    inner[0] = sample_gray(frame, c[0], c[1]);
    for k in 0..12 {
        let a = k as f32 * std::f32::consts::FRAC_PI_6;
        let rho = if k % 2 == 0 { 0.55 * r } else { 0.3 * r };
        inner[1 + k] = sample_gray(frame, c[0] + rho * a.cos(), c[1] + rho * a.sin());
    }
    let iris = median(&mut inner);
    let arc = |centre_deg: f32, half_deg: f32, r0: f32, r1: f32| {
        let mut v = [0.0f32; 15];
        let mut n = 0;
        for i in 0..3 {
            let rho = r * (r0 + (r1 - r0) * i as f32 / 2.0);
            for j in 0..5 {
                let a = (centre_deg - half_deg + 2.0 * half_deg * j as f32 / 4.0).to_radians();
                v[n] = sample_gray(frame, c[0] + rho * a.cos(), c[1] + rho * a.sin());
                n += 1;
            }
        }
        median(&mut v)
    };
    let left = arc(180.0, 25.0, 1.45, 2.1);
    let right = arc(0.0, 25.0, 1.45, 2.1);
    let below = arc(90.0, 30.0, 1.5, 2.2);
    let side = left.min(right).min(below);
    let weber = (side - iris) / side.max(8.0);
    (((weber - 0.06) / 0.24).clamp(0.0, 1.0), weber)
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Searches the eye band of face box `b` for the user's two irises (see the module
/// docs). Always returns the search (for debug overlays); [`EyePairSearch::pair`] is the
/// acquisition result.
pub fn find_eye_pair(frame: &GrayImage, b: &FaceBox, g: &FaceBoxGeometry) -> EyePairSearch {
    let mut out = EyePairSearch::default();
    let finite = [b.x, b.y, b.w, b.h].iter().all(|v| v.is_finite())
        && [g.eye_y, g.eye_dx, g.roi_half[0], g.roi_half[1], g.ipd_ratio].iter().all(|v| v.is_finite());
    if !finite || frame.is_empty() || b.w < 8.0 || b.h < 8.0 || g.ipd_ratio <= 0.0 || b.w > 1e5 || b.h > 1e5 {
        return out;
    }
    let r = IRIS_RADIUS_UNITS * g.ipd_ratio * b.w;
    out.expected_radius = r;
    if r < 1.0 {
        return out;
    }
    // Band of candidate centres (frame px).
    let x0 = b.x + b.w * (0.5 - g.eye_dx - g.roi_half[0]).clamp(0.0, 0.5);
    let x1 = b.x + b.w * (0.5 + g.eye_dx + g.roi_half[0]).clamp(0.5, 1.0);
    let yc = b.y + g.eye_y * b.h;
    let (y0, y1) = (yc - g.roi_half[1] * b.w, yc + g.roi_half[1] * b.w);
    out.band = RotRect {
        center: [0.5 * (x0 + x1), 0.5 * (y0 + y1)],
        half_size: [0.5 * (x1 - x0), 0.5 * (y1 - y0)],
        angle: 0.0,
    };

    // Coarse contrast map on a grid with the expected iris radius ≈ 3.5 samples.
    let s = r / MAP_RADIUS_SAMPLES;
    let rs = MAP_RADIUS_SAMPLES;
    let margin = (2.6 * rs).ceil() as usize;
    let bw = (((x1 - x0) / s).ceil() as usize).max(1);
    let bh = (((y1 - y0) / s).ceil() as usize).max(1);
    if bw > 400 || bh > 400 {
        return out;
    }
    let (gw, gh) = (bw + 2 * margin, bh + 2 * margin);
    let grid = Grid::centered(out.band.center, s, 0.0, gw, gh);
    let region = resample(frame, &grid, supersample_for(s));
    let lo = percentile(&region.data, 5.0);
    let hi = percentile(&region.data, 95.0);
    let range = hi - lo;
    if range < 8.0 {
        return out;
    }
    // The iris is darker than most of the eye band, but the band may be half hair.
    let dark_limit = percentile(&region.data, 70.0);
    let integral = Integral::new(&region);
    let mean = |cx: usize, cy: usize, dx0: i32, dx1: i32, dy0: i32, dy1: i32| -> f32 {
        let xa = (cx as i32 + dx0) as usize;
        let ya = (cy as i32 + dy0) as usize;
        let (w, h) = ((dx1 - dx0 + 1) as usize, (dy1 - dy0 + 1) as usize);
        (integral.rect_moments(xa, ya, w, h).0 / (w * h) as f64) as f32
    };
    let ri = (0.6 * rs).round() as i32;
    let (s0, s1) = ((1.3 * rs).round() as i32, (2.3 * rs).round() as i32);
    let sh = (0.5 * rs).round() as i32;
    let (b0, b1) = ((1.4 * rs).round() as i32, (2.4 * rs).round() as i32);
    debug_assert!(s1 as usize <= margin && b1 as usize <= margin);
    let mut map = vec![0.0f32; gw * gh];
    for cy in margin..margin + bh {
        for cx in margin..margin + bw {
            let iris = mean(cx, cy, -ri, ri, -ri, ri);
            if iris > dark_limit {
                continue;
            }
            let left = mean(cx, cy, -s1, -s0, -sh, sh);
            let right = mean(cx, cy, s0, s1, -sh, sh);
            let below = mean(cx, cy, -ri, ri, b0, b1);
            let side = left.min(right).min(below + 0.1 * range);
            map[cy * gw + cx] = (side - iris) / range;
        }
    }
    // Local maxima, strongest first, at least ~1.8 radii apart.
    let mut peaks: Vec<(f32, usize, usize)> = Vec::new();
    for cy in margin..margin + bh {
        for cx in margin..margin + bw {
            let v = map[cy * gw + cx];
            if v < MIN_BLOB {
                continue;
            }
            let mut is_max = true;
            'n: for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let (x, y) = ((cx as i32 + dx) as usize, (cy as i32 + dy) as usize);
                    if (dx, dy) != (0, 0) && map[y * gw + x] > v {
                        is_max = false;
                        break 'n;
                    }
                }
            }
            if is_max {
                peaks.push((v, cx, cy));
            }
        }
    }
    peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let min_sep2 = (1.8 * rs) * (1.8 * rs);
    let mut kept: Vec<(f32, usize, usize)> = Vec::new();
    for p in peaks {
        if kept.iter().all(|k| ((k.1 as f32 - p.1 as f32).powi(2) + (k.2 as f32 - p.2 as f32).powi(2)) >= min_sep2) {
            kept.push(p);
            if kept.len() == MAX_CANDIDATES {
                break;
            }
        }
    }

    // Refine each candidate.
    for (blob, cx, cy) in kept {
        let coarse = grid.to_frame(cx as f32, cy as f32);
        // The circle fit is the expensive part: skip it for blobs that do not look like
        // an iris between brighter sclera even at the coarse position (hair strands,
        // brow ends, headphone cups score 0 here; an iris whose coarse centre is off by
        // up to half a radius still scores clearly above the cut).
        let (coarse_eyeness, _) = eye_likeness(frame, coarse, r);
        if coarse_eyeness < PREFILTER_EYENESS {
            out.candidates.push(EyeCandidate {
                coarse,
                blob,
                pupil: Some(PupilResult {
                    center: coarse,
                    radius: r,
                    ..PupilResult::default()
                }),
                eyeness: coarse_eyeness,
                score: 0.0,
            });
            continue;
        }
        let roi = RotRect {
            center: coarse,
            half_size: [2.6 * r, 1.8 * r],
            angle: 0.0,
        };
        // The refined iris when the circle fit succeeded near the candidate; otherwise
        // (lids covering much of the iris when looking down, an iris in the eye corner)
        // the coarse position at the expected radius, which can still be paired but
        // scores lower.
        let refined = locate_pupil(frame, &roi, r).filter(|p| {
            p.refined && (p.center[0] - coarse[0]).hypot(p.center[1] - coarse[1]) < 1.6 * r
        });
        let pupil = refined.unwrap_or(PupilResult {
            center: coarse,
            radius: r,
            ..PupilResult::default()
        });
        let (eyeness, _) = eye_likeness(frame, pupil.center, pupil.radius);
        let inside = pupil.center[0] >= x0 - 0.5 * r
            && pupil.center[0] <= x1 + 0.5 * r
            && pupil.center[1] >= y0 - 0.5 * r
            && pupil.center[1] <= y1 + 0.5 * r;
        let fit = refined.map_or(0.0, |p| p.quality.clamp(0.0, 1.0));
        let score = if eyeness >= MIN_EYENESS && inside { eyeness * (0.35 + 0.65 * fit.sqrt()) } else { 0.0 };
        out.candidates.push(EyeCandidate {
            coarse,
            blob,
            pupil: Some(pupil),
            eyeness,
            score,
        });
    }

    // Joint pair selection.
    let bc = b.center();
    let mut best: Option<EyePair> = None;
    for i in 0..out.candidates.len() {
        for j in 0..out.candidates.len() {
            let (ci, cj) = (&out.candidates[i], &out.candidates[j]);
            let (Some(pl), Some(pr)) = (ci.pupil, cj.pupil) else { continue };
            if i == j || ci.score <= 0.0 || cj.score <= 0.0 || pl.center[0] >= pr.center[0] {
                continue;
            }
            let d = [pr.center[0] - pl.center[0], pr.center[1] - pl.center[1]];
            let ipd = d[0].hypot(d[1]);
            let roll = d[1].atan2(d[0]);
            let ipd_rel = ipd / b.w / g.ipd_ratio;
            let mid = [0.5 * (pl.center[0] + pr.center[0]), 0.5 * (pl.center[1] + pr.center[1])];
            let mid_dx = (mid[0] - bc[0]) / b.w;
            let mid_dy = (mid[1] - (b.y + g.eye_y * b.h)) / b.h;
            let r_ratio = pl.radius / pr.radius;
            let r_ipd = 0.5 * (pl.radius + pr.radius) / ipd;
            if roll.abs() > MAX_PAIR_ROLL
                || !(IPD_RANGE[0]..=IPD_RANGE[1]).contains(&ipd_rel)
                || mid_dx.abs() > MAX_MID_OFFSET
                || !(0.6..=1.67).contains(&r_ratio)
                || !(0.06..=0.17).contains(&r_ipd)
            {
                continue;
            }
            // At least one member must be a properly fitted iris: two coarse dark spots
            // (strand tips of a fringe, brow ends) are not enough for an acquisition.
            if pl.quality.max(pr.quality) < MIN_BEST_FIT {
                continue;
            }
            // Soft geometry prior, from real detector boxes: eye line ±0.03 of the height
            // plus the detector's vertical jitter; pair distance ±10% between frames of
            // one person. Yaw couples the other two: the eye midpoint moves towards the
            // far side of the box (measured up to 0.19 of the width at ~40° yaw) while the
            // projected pair distance shrinks (to ~0.8 of the frontal one there), so the
            // distance is compared with what the midpoint offset implies. Without the
            // coupling, the far eye's iris paired with the dark outer corner of the near
            // eye (wider, so closer to the frontal distance) out-scored the true,
            // foreshortened pair on turned heads. The radius ratio is only weakly informative: single-frame fits of a
            // real iris turned to a corner of the eye are off by up to 30%.
            let ipd_expected = (1.0 - (mid_dx / YAW_MID_SCALE).powi(2)).max(0.3).sqrt();
            let prior = (-0.5 * ((ipd_rel - ipd_expected) / 0.2).powi(2)).exp()
                * (-0.5 * (mid_dx / 0.15).powi(2)).exp()
                * (-0.5 * (mid_dy / 0.07).powi(2)).exp()
                * (-0.5 * (roll / 0.2).powi(2)).exp()
                * (-0.5 * (r_ratio.ln() / 0.4).powi(2)).exp();
            // Eyebrows sit above the eyes: a member with a MORE eye-like candidate just
            // below it (0.2-0.6 of the pair distance down, roughly in line) is probably
            // a brow, and the pair a brow pair. (Only more eye-like: below a real eye
            // there is often a weaker dark lower-lid or eye-bag candidate.)
            let brow = |k: usize, p: &PupilResult| {
                let own = out.candidates[k].score;
                out.candidates.iter().enumerate().any(|(m, c)| {
                    let Some(q) = c.pupil else { return false };
                    let (dx, dy) = (q.center[0] - p.center[0], q.center[1] - p.center[1]);
                    m != k && c.score > own && dy > 0.2 * ipd && dy < 0.6 * ipd && dx.abs() < 0.25 * ipd
                })
            };
            let brow_factor = if brow(i, &pl) || brow(j, &pr) { 0.3 } else { 1.0 };
            let score = (ci.score * cj.score).sqrt() * prior * brow_factor;
            if score >= MIN_PAIR_SCORE && best.is_none_or(|bp| score > bp.score) {
                best = Some(EyePair {
                    eyes: [pl, pr],
                    candidates: [i, j],
                    score,
                    ipd_px: ipd,
                    roll,
                });
            }
        }
    }
    out.pair = best;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{render_face, FaceParams, RenderOptions, Rng};

    /// What acquisition did with one rendered face.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Outcome {
        Correct,
        Wrong,
        Missed,
    }

    fn judge(found: Option<[[f32; 2]; 2]>, truth: [[f32; 2]; 2], ipd: f32) -> Outcome {
        match found {
            None => Outcome::Missed,
            Some(p) => {
                let ok = (0..2).all(|e| (p[e][0] - truth[e][0]).hypot(p[e][1] - truth[e][1]) < 0.15 * ipd);
                if ok { Outcome::Correct } else { Outcome::Wrong }
            }
        }
    }

    /// The first acquisition: one fixed ROI per eye at the original geometry, each eye
    /// located independently. Kept as a control to prove the test scenes are hard.
    fn legacy_acquisition(img: &GrayImage, b: &FaceBox) -> Option<[[f32; 2]; 2]> {
        let (eye_y, eye_dx, roi_half, ipd_ratio) = (0.36, 0.25, [0.17, 0.12], 0.5);
        let r_px = IRIS_RADIUS_UNITS * ipd_ratio * b.w;
        let mut out = [[0.0; 2]; 2];
        for (e, sx) in [-1.0f32, 1.0].into_iter().enumerate() {
            let roi = RotRect {
                center: [b.x + b.w * (0.5 + sx * eye_dx), b.y + eye_y * b.h],
                half_size: [roi_half[0] * b.w, roi_half[1] * b.w],
                angle: 0.0,
            };
            out[e] = locate_pupil(img, &roi, r_px).filter(|p| p.refined && p.quality >= 0.25)?.center;
        }
        Some(out)
    }

    /// Random faces with hair, fringe, headphones and beard, head yaw up to ±0.45 rad
    /// (the eyes move off the detector box's centre line), roll, gaze anywhere on a
    /// monitor, jittered detector boxes. Returns (new outcomes, legacy outcomes).
    fn run(seed: u64, n: usize, distractors: bool) -> (Vec<Outcome>, Vec<Outcome>) {
        let mut rng = Rng::new(seed);
        let g = FaceBoxGeometry::default();
        let mut new = Vec::new();
        let mut old = Vec::new();
        for k in 0..n {
            let opts = if k % 3 == 0 {
                RenderOptions { width: 1280, height: 720, noise_sigma: 4.0, ..RenderOptions::default() }
            } else {
                RenderOptions { noise_sigma: 4.0, ..RenderOptions::default() }
            };
            let (w, h) = (opts.width as f32, opts.height as f32);
            let ipd = if k % 3 == 0 { rng.range(70.0, 120.0) } else { rng.range(50.0, 90.0) };
            let mut p = FaceParams {
                center: [rng.range(0.35 * w, 0.65 * w), rng.range(0.4 * h, 0.55 * h)],
                ipd_px: ipd,
                roll: rng.range(-0.12, 0.12),
                yaw: rng.range(-0.45, 0.45),
                pitch: rng.range(-0.15, 0.15),
                gaze: [rng.range(-0.4, 0.4), rng.range(0.0, 0.45)],
                light_gradient: rng.range(-20.0, 20.0),
                ..FaceParams::default()
            };
            if distractors {
                p = p.with_distractors();
            }
            let (img, truth) = render_face(&p, &opts, &mut rng);
            let t = truth.face_box;
            let s = 1.0 + 0.04 * rng.normal();
            let b = FaceBox {
                x: t.x + 0.02 * t.w * rng.normal(),
                y: t.y + 0.02 * t.h * rng.normal(),
                w: t.w * s,
                h: t.h * s,
            };
            let search = find_eye_pair(&img, &b, &g);
            let outcome = judge(search.pair.map(|p| p.eyes.map(|e| e.center)), truth.iris_centers, ipd);
            if outcome != Outcome::Correct && std::env::var_os("GAZE_DEBUG").is_some() {
                eprintln!("case {k}: {outcome:?} yaw {:.2} roll {:.2} ipd {ipd:.0} truth {:?} box {b:?}", p.yaw, p.roll, truth.iris_centers);
                for c in &search.candidates {
                    eprintln!(
                        "   blob {:.2} coarse {:?} -> {:?} eyeness {:.2} score {:.2}",
                        c.blob,
                        c.coarse,
                        c.pupil.map(|p| (p.center, p.radius, p.quality)),
                        c.eyeness,
                        c.score
                    );
                }
                if let Ok(dir) = std::env::var("GAZE_DUMP_DIR") {
                    std::fs::write(format!("{dir}/miss-{seed}-{k}.png"), crate::synth::encode_png(&img)).ok();
                }
            }
            new.push(outcome);
            old.push(judge(legacy_acquisition(&img, &b), truth.iris_centers, ipd));
        }
        (new, old)
    }

    fn count(v: &[Outcome], o: Outcome) -> usize {
        v.iter().filter(|x| **x == o).count()
    }

    /// Regression test for the first live session, where the eye finder put an eye on
    /// the user's headphone/hair: the joint pair search must find both irises on almost
    /// every frame and must (essentially) never return a wrong pair; the original
    /// independent fixed-ROI search must fail on these scenes (else they are too easy to
    /// catch that bug).
    #[test]
    fn pair_found_among_hair_headphones_and_beard() {
        let n = 60;
        let (new, old) = run(17, n, true);
        let (c, w, m) = (count(&new, Outcome::Correct), count(&new, Outcome::Wrong), count(&new, Outcome::Missed));
        let (oc, ow, om) = (count(&old, Outcome::Correct), count(&old, Outcome::Wrong), count(&old, Outcome::Missed));
        eprintln!("pair search with distractors: correct {c}/{n}, wrong {w}, missed {m}; legacy: correct {oc}, wrong {ow}, missed {om}");
        assert!(c * 100 >= 90 * n, "correct {c}/{n}");
        assert!(w <= 1, "wrong pairs {w}/{n}");
        assert!(oc * 100 <= 50 * n, "legacy acquisition succeeded {oc}/{n}: the scenes no longer test the distractors");
    }

    /// The plain cartoon face (no distractors) still works.
    #[test]
    fn pair_found_on_plain_faces() {
        let n = 45;
        let (new, _) = run(18, n, false);
        let (c, w) = (count(&new, Outcome::Correct), count(&new, Outcome::Wrong));
        eprintln!("pair search, plain faces: correct {c}/{n}, wrong {w}");
        assert!(c * 100 >= 93 * n, "correct {c}/{n}");
        assert!(w == 0, "wrong pairs {w}");
    }

    /// No pair in a box with no face in it (textured junk, flat images).
    #[test]
    fn no_pair_without_a_face() {
        let mut rng = Rng::new(3);
        let g = FaceBoxGeometry::default();
        let (w, h) = (640usize, 480usize);
        let junk = GrayImage {
            width: w as u32,
            height: h as u32,
            data: (0..w * h).map(|_| (128.0 + 40.0 * rng.normal()).clamp(0.0, 255.0) as u8).collect(),
        };
        let flat = GrayImage { width: w as u32, height: h as u32, data: vec![90; w * h] };
        let b = FaceBox { x: 250.0, y: 150.0, w: 150.0, h: 200.0 };
        for img in [&junk, &flat] {
            assert!(find_eye_pair(img, &b, &g).pair.is_none());
        }
        // Degenerate boxes / geometry do not panic.
        for b in [
            FaceBox { x: f32::NAN, ..b },
            FaceBox { w: 0.0, ..b },
            FaceBox { w: 1e9, h: 1e9, ..b },
            FaceBox { x: -1e6, ..b },
        ] {
            assert!(find_eye_pair(&junk, &b, &g).pair.is_none());
        }
        let bad = FaceBoxGeometry { ipd_ratio: f32::NAN, ..g };
        assert!(find_eye_pair(&junk, &b, &bad).pair.is_none());
    }
}
