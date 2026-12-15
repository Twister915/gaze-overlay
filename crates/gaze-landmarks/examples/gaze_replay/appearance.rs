//! Eye-appearance study: does a regression on normalised eye patches carry vertical gaze?
//!
//! Samples: collect frames with a dot, a usable observation (no blink, confidence >= 0.3, the
//! builder's own rule) and both eye patches. Inputs per variant: the current features (mean
//! iris along/across, openness, head yaw/pitch; standardised) and/or the leading principal
//! components of the patches (PCA fitted on the training rows only; scores standardised), plus
//! optionally patch components x pitch. Ridge with an unpenalised intercept, every dot weighted
//! equally, the strength chosen by leave-one-dot-out inside the training dots (on the outer
//! fold's PCA basis).
//!
//! Reported: within-run NESTED leave-one-dot-out (outer dot never seen by PCA, scaling or
//! ridge choice), and same-camera cross-run (fit on all of A, predict B), with the fraction of
//! frames inside the 2-sigma ellipse of the fitting run's nested residual covariance. Travel
//! frames are not used for training (their gaze lags the moving dot by an unknown, varying
//! amount); the travel smoothness of the full tracker is reported by the main comparison.

use gaze_landmarks::PatchSpec;

use crate::{CalPass, Phase, Run, short};

/// Patch variants extracted per frame (index = position in `Detected::patches`).
pub const SPECS: [(&str, PatchSpec); 2] = [("20x12", PatchSpec::luma(20, 12)), ("40x24", PatchSpec::luma(40, 24))];

const LAMBDAS: [f64; 10] = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Base {
    None,
    /// Iris along, across, openness.
    Eyes,
    /// ... plus head yaw and pitch.
    EyesHead,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Eyes {
    /// Right patch and mirrored left patch side by side.
    Both,
    /// Mean of the right and mirrored left patch (one model for both eyes).
    Mean,
}

#[derive(Debug, Clone, Copy)]
struct Variant {
    name: &'static str,
    base: Base,
    k: usize,
    eyes: Eyes,
    pitch_interaction: bool,
}

const VARIANTS: [Variant; 9] = [
    Variant { name: "current features (eyes+openness+head rotation)", base: Base::EyesHead, k: 0, eyes: Eyes::Both, pitch_interaction: false },
    Variant { name: "patch PCA 16 only", base: Base::None, k: 16, eyes: Eyes::Both, pitch_interaction: false },
    Variant { name: "eyes+openness + patch 16", base: Base::Eyes, k: 16, eyes: Eyes::Both, pitch_interaction: false },
    Variant { name: "current + patch 8", base: Base::EyesHead, k: 8, eyes: Eyes::Both, pitch_interaction: false },
    Variant { name: "current + patch 16", base: Base::EyesHead, k: 16, eyes: Eyes::Both, pitch_interaction: false },
    Variant { name: "current + patch 32", base: Base::EyesHead, k: 32, eyes: Eyes::Both, pitch_interaction: false },
    Variant { name: "current + mean-eye patch 16", base: Base::EyesHead, k: 16, eyes: Eyes::Mean, pitch_interaction: false },
    Variant { name: "current + patch 16 + 4 x pitch", base: Base::EyesHead, k: 16, eyes: Eyes::Both, pitch_interaction: true },
    Variant { name: "current + mean-eye patch 8", base: Base::EyesHead, k: 8, eyes: Eyes::Mean, pitch_interaction: false },
];

/// One run's samples for one patch spec.
struct Samples {
    dot: Vec<usize>,
    /// Travel frames only: the dot the gaze comes from and the time since the travel began.
    from: Vec<[f64; 2]>,
    trel: Vec<f64>,
    y: Vec<[f64; 2]>,
    base: Vec<[f64; 5]>,
    /// Row-major patches, `p` per row.
    x: Vec<f32>,
    p: usize,
}

fn samples(run: &Run, pass: &CalPass, mi: usize, spec: usize, eyes: Eyes) -> Samples {
    samples_in(run, pass, mi, spec, eyes, Phase::Collect)
}

/// Samples of collect frames (phase Collect) or of travel frames (y = the dot travelled to).
fn samples_in(run: &Run, pass: &CalPass, mi: usize, spec: usize, eyes: Eyes, phase: Phase) -> Samples {
    let det = &run.modes[mi].1;
    let mut s = Samples { dot: Vec::new(), from: Vec::new(), trel: Vec::new(), y: Vec::new(), base: Vec::new(), x: Vec::new(), p: 0 };
    let mut last_collect: Option<[f64; 2]> = None;
    let mut travel_start: Option<f64> = None;
    for (k, f) in run.session.frames.iter().enumerate() {
        if f.phase == Phase::Travel {
            travel_start.get_or_insert(f.t);
        } else {
            travel_start = None;
        }
        if let (Phase::Collect, Some((_, t))) = (f.phase, f.dot) {
            last_collect = Some([f64::from(t[0]), f64::from(t[1])]);
        }
        let Some((d, t)) = f.dot else { continue };
        if f.phase != phase || (phase == Phase::Travel && last_collect.is_none()) {
            continue;
        }
        let Some(obs) = pass.outs[k].observation.as_ref() else { continue };
        if obs.quality.blink || obs.quality.confidence < 0.3 {
            continue;
        }
        let Some(Some(patch)) = det.patches.get(spec).and_then(|p| p.get(k)) else { continue };
        let fe = &obs.features;
        let valid: Vec<_> = fe.eyes.iter().filter(|e| e.valid).collect();
        if valid.is_empty() {
            continue;
        }
        let m = |g: &dyn Fn(&gaze_landmarks::EyeFeatures) -> f32| f64::from(valid.iter().map(|e| g(e)).sum::<f32>() / valid.len() as f32);
        let base = [m(&|e| e.iris[0]), m(&|e| e.iris[1]), m(&|e| e.openness), f64::from(fe.yaw), f64::from(fe.pitch)];
        if !base.iter().all(|v| v.is_finite()) {
            continue;
        }
        let half = patch.len() / 2;
        match eyes {
            Eyes::Both => s.x.extend_from_slice(patch),
            Eyes::Mean => s.x.extend(patch[..half].iter().zip(&patch[half..]).map(|(a, b)| 0.5 * (a + b))),
        }
        s.p = if eyes == Eyes::Both { patch.len() } else { half };
        s.dot.push(d);
        if phase == Phase::Travel {
            s.from.push(last_collect.unwrap_or_default());
            s.trel.push(f.t - travel_start.unwrap_or(f.t));
        }
        s.y.push([f64::from(t[0]), f64::from(t[1])]);
        s.base.push(base);
    }
    s
}

// ---------------------------------------------------------------------------------------------
// Linear algebra (small, dense)
// ---------------------------------------------------------------------------------------------

fn cholesky_solve(a: &mut [f64], n: usize, b: &mut [[f64; 2]]) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d.is_nan() || d <= 1e-12 {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    for o in 0..2 {
        for i in 0..n {
            let mut s = b[i][o];
            for k in 0..i {
                s -= a[i * n + k] * b[k][o];
            }
            b[i][o] = s / a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = b[i][o];
            for k in i + 1..n {
                s -= a[k * n + i] * b[k][o];
            }
            b[i][o] = s / a[i * n + i];
        }
    }
    true
}

/// Eigen-decomposition of a symmetric `n x n` matrix (cyclic Jacobi): eigenvalues descending,
/// eigenvectors as columns of the returned row-major matrix.
fn jacobi(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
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

/// PCA of `rows` of `x` (p columns): mean and up to `k` unit axes (row-major `k x p`) with their
/// training-score SDs. Subspace iteration on the centred Gram matrix of the rows.
fn pca(x: &[f32], p: usize, gram: &[f64], n_all: usize, rows: &[usize], k: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = rows.len();
    let k = k.min(n.saturating_sub(1));
    let mut mean = vec![0.0f64; p];
    for &r in rows {
        for (m, &v) in mean.iter_mut().zip(&x[r * p..(r + 1) * p]) {
            *m += f64::from(v);
        }
    }
    mean.iter_mut().for_each(|m| *m /= n as f64);
    // Centred Gram of the training rows from the full Gram.
    let rmean: Vec<f64> = rows.iter().map(|&i| rows.iter().map(|&l| gram[i * n_all + l]).sum::<f64>() / n as f64).collect();
    let c = rmean.iter().sum::<f64>() / n as f64;
    let mut g = vec![0.0f64; n * n];
    for a in 0..n {
        for b in 0..n {
            g[a * n + b] = gram[rows[a] * n_all + rows[b]] - rmean[a] - rmean[b] + c;
        }
    }
    // Subspace iteration.
    let kk = (k + 8).min(n);
    let mut q: Vec<f64> = (0..n * kk).map(|i| ((i as f64 * 0.618_033_988_75).fract() - 0.5) + if i % (kk + 1) == 0 { 1.0 } else { 0.0 }).collect();
    let orth = |q: &mut Vec<f64>| {
        for j in 0..kk {
            for i in 0..j {
                let d: f64 = (0..n).map(|r| q[r * kk + i] * q[r * kk + j]).sum();
                for r in 0..n {
                    q[r * kk + j] -= d * q[r * kk + i];
                }
            }
            let nn = (0..n).map(|r| q[r * kk + j].powi(2)).sum::<f64>().sqrt().max(1e-300);
            for r in 0..n {
                q[r * kk + j] /= nn;
            }
        }
    };
    orth(&mut q);
    let mut z = vec![0.0f64; n * kk];
    for _ in 0..12 {
        for a in 0..n {
            for j in 0..kk {
                z[a * kk + j] = (0..n).map(|b| g[a * n + b] * q[b * kk + j]).sum();
            }
        }
        std::mem::swap(&mut q, &mut z);
        orth(&mut q);
    }
    // Rayleigh-Ritz.
    let mut t = vec![0.0f64; kk * kk];
    for a in 0..n {
        for j in 0..kk {
            z[a * kk + j] = (0..n).map(|b| g[a * n + b] * q[b * kk + j]).sum();
        }
    }
    for i in 0..kk {
        for j in 0..kk {
            t[i * kk + j] = (0..n).map(|r| q[r * kk + i] * z[r * kk + j]).sum();
        }
    }
    let (vals, vecs) = jacobi(t, kk);
    let mut axes = vec![0.0f64; k * p];
    let mut sds = vec![0.0f64; k];
    for m in 0..k {
        let lam = vals[m].max(1e-12);
        sds[m] = (lam / n as f64).sqrt();
        // u = Q v_m; axis = Σ_i u_i (x_i − mean) / sqrt(lam).
        let u: Vec<f64> = (0..n).map(|r| (0..kk).map(|j| q[r * kk + j] * vecs[j * kk + m]).sum()).collect();
        let ax = &mut axes[m * p..(m + 1) * p];
        for (a, &r) in rows.iter().enumerate() {
            let w = u[a] / lam.sqrt();
            for ((o, &v), mu) in ax.iter_mut().zip(&x[r * p..(r + 1) * p]).zip(&mean) {
                *o += w * (f64::from(v) - mu);
            }
        }
    }
    (mean, axes, sds)
}

fn gram(x: &[f32], p: usize, n: usize, y: &[f32], m: usize) -> Vec<f64> {
    let mut g = vec![0.0f64; n * m];
    for i in 0..n {
        let a = &x[i * p..(i + 1) * p];
        for j in 0..m {
            let b = &y[j * p..(j + 1) * p];
            g[i * m + j] = a.iter().zip(b).map(|(u, v)| f64::from(*u) * f64::from(*v)).sum();
        }
    }
    g
}

// ---------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------

/// Inputs of every row of `s` (and of `other` when given) for a variant, with PCA and scaling
/// fitted on `train` rows of `s`.
fn design(s: &Samples, gram_s: &[f64], train: &[usize], v: &Variant, other: Option<&Samples>) -> (Vec<Vec<f64>>, Option<Vec<Vec<f64>>>) {
    let base_idx: &[usize] = match v.base {
        Base::None => &[],
        Base::Eyes => &[0, 1, 2],
        Base::EyesHead => &[0, 1, 2, 3, 4],
    };
    let n = train.len() as f64;
    let bstat: Vec<(f64, f64)> = base_idx
        .iter()
        .map(|&j| {
            let m = train.iter().map(|&r| s.base[r][j]).sum::<f64>() / n;
            let sd = (train.iter().map(|&r| (s.base[r][j] - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-3);
            (m, sd)
        })
        .collect();
    let pitch = bstat.get(4).copied().unwrap_or((0.0, 1.0));
    let (mean, axes, sds) = if v.k == 0 {
        (Vec::new(), Vec::new(), Vec::new())
    } else if gram_s.is_empty() {
        // Pooled data: PCA on at most ~600 evenly spaced training rows.
        let step = (train.len() / 600).max(1);
        let sub: Vec<usize> = train.iter().copied().step_by(step).collect();
        let mut sx = Vec::with_capacity(sub.len() * s.p);
        for &r in &sub {
            sx.extend_from_slice(&s.x[r * s.p..(r + 1) * s.p]);
        }
        let g = gram(&sx, s.p, sub.len(), &sx, sub.len());
        pca(&sx, s.p, &g, sub.len(), &(0..sub.len()).collect::<Vec<_>>(), v.k)
    } else {
        pca(&s.x, s.p, gram_s, s.dot.len(), train, v.k)
    };
    let k = sds.len();
    let build = |smp: &Samples| -> Vec<Vec<f64>> {
        (0..smp.dot.len())
            .map(|r| {
                let mut z: Vec<f64> = base_idx.iter().zip(&bstat).map(|(&j, (m, sd))| (smp.base[r][j] - m) / sd).collect();
                let xr = &smp.x[r * smp.p..(r + 1) * smp.p];
                let mut scores = Vec::with_capacity(k);
                for m in 0..k {
                    let ax = &axes[m * smp.p..(m + 1) * smp.p];
                    let sc: f64 = xr.iter().zip(ax).zip(&mean).map(|((&x, a), mu)| (f64::from(x) - mu) * a).sum();
                    scores.push(sc / sds[m].max(1e-9));
                }
                z.extend_from_slice(&scores);
                if v.pitch_interaction {
                    let pz = (smp.base[r][4] - pitch.0) / pitch.1;
                    z.extend(scores.iter().take(4).map(|s| s * pz));
                }
                z
            })
            .collect()
    };
    (build(s), other.map(build))
}

struct Fit {
    zmean: Vec<f64>,
    ymean: [f64; 2],
    beta: Vec<[f64; 2]>,
}

impl Fit {
    fn predict(&self, z: &[f64]) -> [f64; 2] {
        let mut o = self.ymean;
        for ((b, v), m) in self.beta.iter().zip(z).zip(&self.zmean) {
            o[0] += b[0] * (v - m);
            o[1] += b[1] * (v - m);
        }
        o
    }
}

/// Ridge on `rows`, each dot weighted equally.
fn ridge(z: &[Vec<f64>], s: &Samples, rows: &[usize], lambda: f64) -> Option<Fit> {
    let p = z.first().map_or(0, Vec::len);
    let mut count = std::collections::HashMap::new();
    for &r in rows {
        *count.entry(s.dot[r]).or_insert(0usize) += 1;
    }
    let w = |r: usize| 1.0 / count[&s.dot[r]] as f64;
    let wsum: f64 = rows.iter().map(|&r| w(r)).sum();
    let mut zmean = vec![0.0; p];
    let mut ymean = [0.0; 2];
    for &r in rows {
        for (m, v) in zmean.iter_mut().zip(&z[r]) {
            *m += w(r) * v / wsum;
        }
        ymean[0] += w(r) * s.y[r][0] / wsum;
        ymean[1] += w(r) * s.y[r][1] / wsum;
    }
    if p == 0 {
        return Some(Fit { zmean, ymean, beta: Vec::new() });
    }
    let mut a = vec![0.0; p * p];
    let mut b = vec![[0.0; 2]; p];
    for &r in rows {
        let wr = w(r);
        let d: Vec<f64> = z[r].iter().zip(&zmean).map(|(v, m)| v - m).collect();
        for i in 0..p {
            for j in 0..=i {
                a[i * p + j] += wr * d[i] * d[j];
            }
            b[i][0] += wr * d[i] * (s.y[r][0] - ymean[0]);
            b[i][1] += wr * d[i] * (s.y[r][1] - ymean[1]);
        }
    }
    for i in 0..p {
        for j in 0..i {
            a[j * p + i] = a[i * p + j];
        }
        a[i * p + i] += lambda * wsum;
    }
    cholesky_solve(&mut a, p, &mut b).then_some(Fit { zmean, ymean, beta: b })
}

fn dots_of(s: &Samples, rows: &[usize]) -> Vec<usize> {
    let mut d: Vec<usize> = rows.iter().map(|&r| s.dot[r]).collect();
    d.sort_unstable();
    d.dedup();
    d
}

/// Ridge strength by leave-one-dot-out over the dots of `rows` (strongest within 5 % of best).
fn choose_lambda(z: &[Vec<f64>], s: &Samples, rows: &[usize]) -> f64 {
    let dots = dots_of(s, rows);
    let mut scores = Vec::new();
    for &lam in &LAMBDAS {
        let mut tot = 0.0;
        let mut ok = true;
        for &d in &dots {
            let train: Vec<usize> = rows.iter().copied().filter(|&r| s.dot[r] != d).collect();
            let held: Vec<usize> = rows.iter().copied().filter(|&r| s.dot[r] == d).collect();
            let Some(f) = ridge(z, s, &train, lam) else {
                ok = false;
                break;
            };
            tot += held.iter().map(|&r| {
                let q = f.predict(&z[r]);
                (q[0] - s.y[r][0]).powi(2) + (q[1] - s.y[r][1]).powi(2)
            }).sum::<f64>()
                / held.len() as f64;
        }
        scores.push(if ok { tot / dots.len() as f64 } else { f64::INFINITY });
    }
    let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
    LAMBDAS.iter().zip(&scores).rev().find(|(_, s)| **s <= best * 1.05).map_or(1.0, |(l, _)| *l)
}

#[derive(Default, Clone, Copy)]
struct Score {
    mean: f64,
    rms: [f64; 2],
    cover: f64,
}

fn score(res: &[[f64; 2]], cov: Option<[[f64; 2]; 2]>) -> Score {
    let n = res.len().max(1) as f64;
    let mean = res.iter().map(|r| r[0].hypot(r[1])).sum::<f64>() / n;
    let rms = [(res.iter().map(|r| r[0] * r[0]).sum::<f64>() / n).sqrt(), (res.iter().map(|r| r[1] * r[1]).sum::<f64>() / n).sqrt()];
    let cover = cov.map_or(f64::NAN, |c| {
        let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
        res.iter().filter(|d| (c[1][1] * d[0] * d[0] - 2.0 * c[0][1] * d[0] * d[1] + c[0][0] * d[1] * d[1]) / det <= 4.0).count() as f64 / n
    });
    Score { mean, rms, cover }
}

fn second_moment(res: &[[f64; 2]]) -> [[f64; 2]; 2] {
    let n = res.len().max(1) as f64;
    let mut c = [[0.0; 2]; 2];
    for r in res {
        for i in 0..2 {
            for j in 0..2 {
                c[i][j] += r[i] * r[j] / n;
            }
        }
    }
    c
}

/// Nested leave-one-dot-out residuals of a variant on one run.
fn nested(s: &Samples, g: &[f64], v: &Variant) -> Vec<[f64; 2]> {
    let all: Vec<usize> = (0..s.dot.len()).collect();
    let mut res = Vec::new();
    for d in dots_of(s, &all) {
        let train: Vec<usize> = all.iter().copied().filter(|&r| s.dot[r] != d).collect();
        let (z, _) = design(s, g, &train, v, None);
        let lam = choose_lambda(&z, s, &train);
        let Some(f) = ridge(&z, s, &train, lam) else { continue };
        for r in all.iter().copied().filter(|&r| s.dot[r] == d) {
            let q = f.predict(&z[r]);
            res.push([q[0] - s.y[r][0], q[1] - s.y[r][1]]);
        }
    }
    res
}

/// Constant-guess leave-one-dot-out residuals (each dot predicted at the mean of the others).
fn constant(s: &Samples) -> Vec<[f64; 2]> {
    let all: Vec<usize> = (0..s.dot.len()).collect();
    let dots = dots_of(s, &all);
    let tgt: Vec<[f64; 2]> = dots.iter().map(|&d| s.y[all.iter().copied().find(|&r| s.dot[r] == d).unwrap_or(0)]).collect();
    let mut res = Vec::new();
    for (i, &d) in dots.iter().enumerate() {
        let n = (dots.len() - 1).max(1) as f64;
        let m = [tgt.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, t)| t[0]).sum::<f64>() / n, tgt.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, t)| t[1]).sum::<f64>() / n];
        for r in all.iter().copied().filter(|&r| s.dot[r] == d) {
            res.push([m[0] - s.y[r][0], m[1] - s.y[r][1]]);
        }
    }
    res
}

/// The study for one colour mode.
pub fn study(runs: &[Run], passes: &[CalPass], mi: usize, groups: &[String]) {
    if runs.iter().any(|r| r.modes[mi].1.patches.is_empty()) {
        return;
    }
    println!("appearance study (rms y is the point; nested = within-run nested LOTO, cross = same-camera fit A -> predict B, cover = inside the 2-sigma ellipse of A's nested residuals):");
    let nr = runs.len();
    let names: Vec<&str> = runs.iter().map(|r| short(&r.session.name)).collect();
    // Constant guess for scale.
    let consts: Vec<Score> = runs.iter().zip(passes).map(|(r, p)| score(&constant(&samples(r, p, mi, 0, Eyes::Both)), None)).collect();
    println!(
        "  constant guess (LOTO): {}",
        consts.iter().zip(&names).map(|(c, n)| format!("{n}: mean {:.3} rms y {:.3}", c.mean, c.rms[1])).collect::<Vec<_>>().join(" | ")
    );
    for (spec_i, (spec_name, spec)) in SPECS.iter().enumerate() {
        let any = runs.iter().any(|r| r.modes[mi].1.patches[spec_i].iter().any(Option::is_some));
        if !any {
            continue;
        }
        println!("  patch {spec_name}{}:", if spec.chroma { " (luma + Cb, Cr)" } else { "" });
        println!("    {:<48} | nested rms y per run (mean err)                        | cross same-camera: mean  rms x  rms y  cover", "variant");
        for v in &VARIANTS {
            if v.k == 0 && spec_i > 0 {
                continue;
            }
            let data: Vec<Samples> = runs.iter().zip(passes).map(|(r, p)| samples(r, p, mi, spec_i, v.eyes)).collect();
            let grams: Vec<Vec<f64>> = data.iter().map(|s| if v.k > 0 { gram(&s.x, s.p, s.dot.len(), &s.x, s.dot.len()) } else { Vec::new() }).collect();
            let mut nested_scores = Vec::new();
            let mut covs = Vec::new();
            for (s, g) in data.iter().zip(&grams) {
                if dots_of(s, &(0..s.dot.len()).collect::<Vec<_>>()).len() < 6 {
                    nested_scores.push(None);
                    covs.push(None);
                    continue;
                }
                let res = nested(s, g, v);
                nested_scores.push(Some(score(&res, None)));
                covs.push(Some(second_moment(&res)));
            }
            let mut cross = Vec::new();
            for a in 0..nr {
                let Some(cov) = covs[a] else { continue };
                for b in 0..nr {
                    if a == b || groups[a] != groups[b] || data[b].dot.is_empty() {
                        continue;
                    }
                    let all: Vec<usize> = (0..data[a].dot.len()).collect();
                    let (za, zb) = design(&data[a], &grams[a], &all, v, Some(&data[b]));
                    let lam = choose_lambda(&za, &data[a], &all);
                    let Some(f) = ridge(&za, &data[a], &all, lam) else { continue };
                    let zb = zb.unwrap_or_default();
                    let res: Vec<[f64; 2]> = zb.iter().zip(&data[b].y).map(|(z, y)| {
                        let q = f.predict(z);
                        [q[0] - y[0], q[1] - y[1]]
                    }).collect();
                    let sc = score(&res, Some(cov));
                    cross.push((a, b, sc));
                }
            }
            let nested_txt: Vec<String> =
                nested_scores.iter().map(|s| s.map_or("   -          ".into(), |s| format!("{:.3} ({:.3})", s.rms[1], s.mean))).collect();
            let cn = cross.len().max(1) as f64;
            println!(
                "    {:<48} | {} | {:.3}  {:.3}  {:.3}  {:.2}",
                v.name,
                nested_txt.join(" "),
                cross.iter().map(|c| c.2.mean).sum::<f64>() / cn,
                cross.iter().map(|c| c.2.rms[0]).sum::<f64>() / cn,
                cross.iter().map(|c| c.2.rms[1]).sum::<f64>() / cn,
                cross.iter().map(|c| c.2.cover).sum::<f64>() / cn
            );
            let pairs: Vec<String> = cross.iter().map(|(a, b, s)| format!("{}->{}: {:.3} y {:.3} cov {:.2}", &names[*a][9..], &names[*b][9..], s.mean, s.rms[1], s.cover)).collect();
            println!("      pairs: {}", pairs.join(" | "));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Pooled runs (same camera position): leave-one-run-out, one-to-each, learning curve
// ---------------------------------------------------------------------------------------------

/// Dot identity by screen position (dot indices differ between runs).
fn pos_id(y: [f64; 2]) -> usize {
    ((y[0] * 100.0).round() as usize) * 1000 + (y[1] * 100.0).round() as usize
}

fn concat(parts: &[&Samples]) -> Samples {
    let mut s = Samples { dot: Vec::new(), from: Vec::new(), trel: Vec::new(), y: Vec::new(), base: Vec::new(), x: Vec::new(), p: parts.iter().map(|p| p.p).max().unwrap_or(0) };
    for p in parts {
        if p.dot.is_empty() {
            continue;
        }
        s.dot.extend(p.y.iter().map(|&y| pos_id(y)));
        s.y.extend_from_slice(&p.y);
        s.base.extend_from_slice(&p.base);
        s.x.extend_from_slice(&p.x);
        s.from.extend_from_slice(&p.from);
        s.trel.extend_from_slice(&p.trel);
    }
    s
}

/// Ridge with the intercept as an unpenalised column, from per-dot sufficient statistics: the
/// strength is chosen by leave-one-dot-out (each dot position held out of every run at once).
/// Returns the coefficients (intercept first) and the held-out residuals at the chosen strength.
/// Coefficients (intercept first) and held-out residuals.
type PooledFit = (Vec<[f64; 2]>, Vec<[f64; 2]>);
/// Per dot: weighted normal matrix, right-hand sides, weight.
type DotStats = (Vec<f64>, Vec<[f64; 2]>, f64);
/// Score, residuals, predictions, training residual second moment.
type TrainTest = (Score, Vec<[f64; 2]>, Vec<[f64; 2]>, [[f64; 2]; 2]);

fn pooled_fit(z: &[Vec<f64>], s: &Samples) -> Option<PooledFit> {
    let q = z.first()?.len() + 1;
    let mut count = std::collections::HashMap::new();
    for &d in &s.dot {
        *count.entry(d).or_insert(0usize) += 1;
    }
    let mut dots: Vec<usize> = count.keys().copied().collect();
    dots.sort_unstable();
    let mut stats: std::collections::HashMap<usize, DotStats> = std::collections::HashMap::new();
    for (r, zr) in z.iter().enumerate() {
        let w = 1.0 / count[&s.dot[r]] as f64;
        let e = stats.entry(s.dot[r]).or_insert_with(|| (vec![0.0; q * q], vec![[0.0; 2]; q], 0.0));
        let aug: Vec<f64> = std::iter::once(1.0).chain(zr.iter().copied()).collect();
        for i in 0..q {
            for j in 0..=i {
                e.0[i * q + j] += w * aug[i] * aug[j];
            }
            e.1[i][0] += w * aug[i] * s.y[r][0];
            e.1[i][1] += w * aug[i] * s.y[r][1];
        }
        e.2 += w;
    }
    let total = stats.values().fold((vec![0.0; q * q], vec![[0.0; 2]; q], 0.0), |mut t, v| {
        t.0.iter_mut().zip(&v.0).for_each(|(a, b)| *a += b);
        t.1.iter_mut().zip(&v.1).for_each(|(a, b)| {
            a[0] += b[0];
            a[1] += b[1];
        });
        t.2 += v.2;
        t
    });
    let solve = |excl: Option<usize>, lam: f64| -> Option<Vec<[f64; 2]>> {
        let (mut a, mut b, mut ws) = total.clone();
        if let Some(d) = excl {
            let e = &stats[&d];
            a.iter_mut().zip(&e.0).for_each(|(x, y)| *x -= y);
            b.iter_mut().zip(&e.1).for_each(|(x, y)| {
                x[0] -= y[0];
                x[1] -= y[1];
            });
            ws -= e.2;
        }
        for i in 0..q {
            for j in 0..i {
                a[j * q + i] = a[i * q + j];
            }
        }
        for i in 1..q {
            a[i * q + i] += lam * ws;
        }
        cholesky_solve(&mut a, q, &mut b).then_some(b)
    };
    let pred = |b: &[[f64; 2]], zr: &[f64]| {
        let mut o = b[0];
        for (bb, v) in b[1..].iter().zip(zr) {
            o[0] += bb[0] * v;
            o[1] += bb[1] * v;
        }
        o
    };
    let mut best: Option<(f64, f64, Vec<[f64; 2]>)> = None;
    let mut scores = Vec::new();
    for &lam in &LAMBDAS {
        let mut res = vec![[0.0; 2]; z.len()];
        let mut tot = 0.0;
        let mut ok = true;
        for &d in &dots {
            let Some(b) = solve(Some(d), lam) else {
                ok = false;
                break;
            };
            let mut sse = 0.0;
            for r in (0..z.len()).filter(|&r| s.dot[r] == d) {
                let p = pred(&b, &z[r]);
                res[r] = [p[0] - s.y[r][0], p[1] - s.y[r][1]];
                sse += res[r][0].powi(2) + res[r][1].powi(2);
            }
            tot += sse / count[&d] as f64;
        }
        let score = if ok { tot / dots.len() as f64 } else { f64::INFINITY };
        scores.push((lam, score, res));
    }
    let min = scores.iter().map(|s| s.1).fold(f64::INFINITY, f64::min);
    for (lam, sc, res) in scores.into_iter().rev() {
        if sc <= min * 1.05 && best.is_none() {
            best = Some((lam, sc, res));
        }
    }
    let (lam, _, res) = best?;
    Some((solve(None, lam)?, res))
}

fn pooled_predict(b: &[[f64; 2]], zr: &[f64]) -> [f64; 2] {
    let mut o = b[0];
    for (bb, v) in b[1..].iter().zip(zr) {
        o[0] += bb[0] * v;
        o[1] += bb[1] * v;
    }
    o
}

/// Fit on `train`, predict `test`: score with the coverage of the training LOTO residual
/// second moment.
fn train_test(train: &Samples, test: &Samples, v: &Variant) -> Option<TrainTest> {
    if train.dot.is_empty() || test.dot.is_empty() {
        return None;
    }
    let all: Vec<usize> = (0..train.dot.len()).collect();
    let (zt, zs) = design(train, &[], &all, v, Some(test));
    let (b, loto) = pooled_fit(&zt, train)?;
    let cov = second_moment(&loto);
    let preds: Vec<[f64; 2]> = zs.unwrap_or_default().iter().map(|z| pooled_predict(&b, z)).collect();
    let res: Vec<[f64; 2]> = preds.iter().zip(&test.y).map(|(p, y)| [p[0] - y[0], p[1] - y[1]]).collect();
    Some((score(&res, Some(cov)), res, preds, cov))
}

const POOLED: [(Variant, usize); 7] = [
    (Variant { name: "current features", base: Base::EyesHead, k: 0, eyes: Eyes::Both, pitch_interaction: false }, 0),
    (Variant { name: "current + patch 16 (20x12)", base: Base::EyesHead, k: 16, eyes: Eyes::Both, pitch_interaction: false }, 0),
    (Variant { name: "current + patch 32 (20x12)", base: Base::EyesHead, k: 32, eyes: Eyes::Both, pitch_interaction: false }, 0),
    (Variant { name: "current + patch 64 (20x12)", base: Base::EyesHead, k: 64, eyes: Eyes::Both, pitch_interaction: false }, 0),
    (Variant { name: "patch 32 only (20x12)", base: Base::None, k: 32, eyes: Eyes::Both, pitch_interaction: false }, 0),
    (Variant { name: "current + mean-eye patch 32 (20x12)", base: Base::EyesHead, k: 32, eyes: Eyes::Mean, pitch_interaction: false }, 0),
    (Variant { name: "current + patch 32 (40x24)", base: Base::EyesHead, k: 32, eyes: Eyes::Both, pitch_interaction: false }, 1),
];

fn avg(v: &[Score]) -> (f64, f64, f64, f64) {
    let n = v.len().max(1) as f64;
    (v.iter().map(|s| s.mean).sum::<f64>() / n, v.iter().map(|s| s.rms[0]).sum::<f64>() / n, v.iter().map(|s| s.rms[1]).sum::<f64>() / n, v.iter().map(|s| s.cover).sum::<f64>() / n)
}

/// Leave-one-run-out, one-to-each and learning curve over runs of one camera group.
pub fn pooled_study(runs: &[Run], passes: &[CalPass], mi: usize, members: &[usize], learning_curve: bool) {
    let nr = members.len();
    if nr < 3 {
        return;
    }
    let names: Vec<&str> = members.iter().map(|&i| &short(&runs[i].session.name)[9..]).collect();
    println!("pooled same-camera study over {nr} runs ({}); errors per frame of the held-out run(s), cover = inside the 2-sigma ellipse of the training LOTO residuals:", names.join(", "));
    for (v, spec) in &POOLED {
        let data: Vec<Samples> = members.iter().map(|&i| samples(&runs[i], &passes[i], mi, *spec, v.eyes)).collect();
        if data.iter().any(|d| d.dot.is_empty()) {
            continue;
        }
        // Leave one run out.
        let mut loro = Vec::new();
        let mut per = Vec::new();
        for h in 0..nr {
            let train = concat(&(0..nr).filter(|&k| k != h).map(|k| &data[k]).collect::<Vec<_>>());
            let test = concat(&[&data[h]]);
            if let Some((sc, ..)) = train_test(&train, &test, v) {
                per.push(format!("{} {:.3}/{:.3}/{:.3} c{:.2}", names[h], sc.mean, sc.rms[0], sc.rms[1], sc.cover));
                loro.push(sc);
            }
        }
        let (m, x, y, cv) = avg(&loro);
        println!("  {:<40} LORO mean {m:.3}  rms x {x:.3}  rms y {y:.3}  cover {cv:.2}   [{}]", v.name, per.join(" | "));
        // One to each other.
        let mut one = Vec::new();
        for a in 0..nr {
            let train = concat(&[&data[a]]);
            for b in (0..nr).filter(|&b| b != a) {
                if let Some((sc, ..)) = train_test(&train, &concat(&[&data[b]]), v) {
                    one.push(sc);
                }
            }
        }
        let (m, x, y, cv) = avg(&one);
        println!("  {:<40} one->each mean {m:.3}  rms x {x:.3}  rms y {y:.3}  cover {cv:.2}", "");
        if learning_curve {
            let mut line = Vec::new();
            let mut sizes: Vec<usize> = [1usize, 2, 3, 4, nr - 1].into_iter().filter(|&n| n < nr).collect();
            sizes.dedup();
            for n in sizes {
                let mut sc = Vec::new();
                for h in 0..nr {
                    let others: Vec<usize> = (0..nr).filter(|&k| k != h).collect();
                    let starts = if n >= others.len() { 1 } else { others.len() };
                    for s0 in 0..starts {
                        let set: Vec<&Samples> = (0..n).map(|j| &data[others[(s0 + j) % others.len()]]).collect();
                        if let Some((s, ..)) = train_test(&concat(&set), &concat(&[&data[h]]), v) {
                            sc.push(s);
                        }
                    }
                }
                let (m, x, y, cv) = avg(&sc);
                line.push(format!("{n} runs: {m:.3} (x {x:.3}, y {y:.3}, c{cv:.2})"));
            }
            println!("  {:<40} learning curve: {}", "", line.join(" | "));
        }
    }
    // Travel-phase check for the first held-out run with current + patch 32.
    let (v, spec) = &POOLED[2];
    let h = 0;
    let data: Vec<Samples> = members.iter().map(|&i| samples(&runs[i], &passes[i], mi, *spec, v.eyes)).collect();
    let train = concat(&(1..nr).map(|k| &data[k]).collect::<Vec<_>>());
    let travel = samples_in(&runs[members[h]], &passes[members[h]], mi, *spec, v.eyes, Phase::Travel);
    let all: Vec<usize> = (0..train.dot.len()).collect();
    let (zt, zs) = design(&train, &[], &all, v, Some(&travel));
    if let Some((b, _)) = pooled_fit(&zt, &train) {
        println!("  travel check on {} ({}; fit on the other runs): prediction along the path from the previous dot (0) to the next (1), by time since the dot started moving:", names[h], v.name);
        let mut bins: Vec<(f64, f64, f64, usize)> = vec![(0.0, 0.0, 0.0, 0); 9];
        for (r, z) in zs.unwrap_or_default().iter().enumerate() {
            let p = pooled_predict(&b, z);
            let (a, t) = (travel.from[r], travel.y[r]);
            let ab = [t[0] - a[0], t[1] - a[1]];
            let l2 = (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-9);
            let ap = [p[0] - a[0], p[1] - a[1]];
            let s = (ap[0] * ab[0] + ap[1] * ab[1]) / l2;
            let perp = (ap[0] * ab[1] - ap[1] * ab[0]).abs() / l2.sqrt();
            let k = ((travel.trel[r] / 0.1) as usize).min(8);
            bins[k].0 += s;
            bins[k].1 += perp;
            bins[k].2 += l2.sqrt();
            bins[k].3 += 1;
        }
        for (k, b) in bins.iter().enumerate().filter(|(_, b)| b.3 > 0) {
            let n = b.3 as f64;
            println!("    t {:.1}-{:.1} s: n {:>3}, along-path position {:.2}, off-path distance {:.3}, path length {:.2}", k as f64 * 0.1, (k + 1) as f64 * 0.1, b.3, b.0 / n, b.1 / n, b.2 / n);
        }
    }
}