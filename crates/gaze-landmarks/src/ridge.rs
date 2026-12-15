//! Minimal weighted ridge regression for the gaze calibration: two outputs (screen x, y),
//! inputs standardised on the training rows (mean / weighted SD with a per-input floor), the
//! intercept unpenalised, a common ridge strength on the standardised coefficients plus optional
//! Gaussian priors on the *raw* coefficients (screen units per feature unit), per input and
//! output. Solved by Cholesky; `p` is at most a dozen.
//!
//! This duplicates the idea (not the code) of gaze-core's `calibration::Normal` / `linalg`; it is
//! a candidate for consolidation once both trackers have settled. Public because the app's
//! iPhone calibration (`gaze-overlay`'s `phone::fit`) uses the same solver.

/// Residual scale (normalized screen units, per unit of target weight) that turns a prior SD on a
/// raw coefficient into a precision comparable with the data term. About the per-dot error of a
/// usable webcam calibration.
pub const PRIOR_RESIDUAL_SD: f64 = 0.08;

/// Standardisation and coefficients for one fitted model (standardised inputs).
#[derive(Debug, Clone, PartialEq)]
pub struct LinearModel {
    /// Training mean of each input.
    pub mean: Vec<f64>,
    /// Training scale (weighted SD, floored) of each input.
    pub scale: Vec<f64>,
    /// Prediction at the training means (screen x, y).
    pub intercept: [f64; 2],
    /// `p` rows of (x, y) coefficients on standardised inputs.
    pub coef: Vec<[f64; 2]>,
}

impl LinearModel {
    /// Number of inputs.
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// Screen position for raw inputs `x`.
    pub fn predict(&self, x: &[f64]) -> [f64; 2] {
        let mut y = self.intercept;
        for (j, &v) in x.iter().enumerate().take(self.dim()) {
            let z = (v - self.mean[j]) / self.scale[j];
            y[0] += self.coef[j][0] * z;
            y[1] += self.coef[j][1] * z;
        }
        y
    }

    /// Coefficient of input `j` in raw units (screen units per feature unit).
    pub fn raw_coef(&self, j: usize) -> [f64; 2] {
        [self.coef[j][0] / self.scale[j], self.coef[j][1] / self.scale[j]]
    }
}

/// Weighted, standardised normal equations of one training subset.
#[derive(Debug, Clone)]
pub struct Normal {
    p: usize,
    /// Weighted mean of each input on the training rows.
    pub mean: Vec<f64>,
    /// Weighted SD of each input (floored).
    pub scale: Vec<f64>,
    ybar: [f64; 2],
    wsum: f64,
    /// `Zᵀ W Z`, row-major.
    a: Vec<f64>,
    /// `Zᵀ W (y - ȳ)`.
    b: Vec<[f64; 2]>,
}

/// Builds the normal equations from rows `rows` of the row-major `n x p` matrix `x`. `None`
/// without rows, with non-positive total weight or non-finite data.
pub fn prepare(x: &[f64], p: usize, y: &[[f64; 2]], w: &[f64], rows: &[usize], floors: &[f64]) -> Option<Normal> {
    let wsum: f64 = rows.iter().map(|&i| w[i]).sum();
    if rows.is_empty() || !(wsum > 0.0 && wsum.is_finite()) {
        return None;
    }
    let mut mean = vec![0.0; p];
    let mut ybar = [0.0; 2];
    for &i in rows {
        for (j, m) in mean.iter_mut().enumerate() {
            *m += w[i] * x[i * p + j];
        }
        ybar[0] += w[i] * y[i][0];
        ybar[1] += w[i] * y[i][1];
    }
    mean.iter_mut().for_each(|m| *m /= wsum);
    ybar = [ybar[0] / wsum, ybar[1] / wsum];
    let mut scale = vec![0.0; p];
    for &i in rows {
        for (j, s) in scale.iter_mut().enumerate() {
            *s += w[i] * (x[i * p + j] - mean[j]).powi(2);
        }
    }
    for (j, s) in scale.iter_mut().enumerate() {
        *s = (*s / wsum).sqrt().max(floors[j]);
    }
    let mut a = vec![0.0; p * p];
    let mut b = vec![[0.0; 2]; p];
    let mut z = vec![0.0; p];
    for &i in rows {
        for j in 0..p {
            z[j] = (x[i * p + j] - mean[j]) / scale[j];
        }
        let dy = [y[i][0] - ybar[0], y[i][1] - ybar[1]];
        for j in 0..p {
            let wz = w[i] * z[j];
            b[j][0] += wz * dy[0];
            b[j][1] += wz * dy[1];
            for k in j..p {
                a[j * p + k] += wz * z[k];
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            a[j * p + k] = a[k * p + j];
        }
    }
    let finite = a.iter().chain(&mean).chain(&scale).all(|v| v.is_finite()) && b.iter().flatten().all(|v| v.is_finite());
    finite.then_some(Normal { p, mean, scale, ybar, wsum, a, b })
}

impl Normal {
    /// Ridge solution: `(A + λ·Σw·I + diag(prior precision)) β = b` for each output, where the
    /// prior precision of input `j` for output `o` comes from `prior_sd[j][o]` (raw units; infinite
    /// or non-positive = no prior).
    #[cfg(test)]
    pub fn solve(&self, lambda: f64, prior_sd: &[[f64; 2]]) -> Option<LinearModel> {
        self.solve_centred(lambda, prior_sd, &[])
    }

    /// [`Self::solve`] with prior means `prior_mean[j][o]` (raw units; missing = 0) for the
    /// inputs that have a prior.
    pub fn solve_centred(&self, lambda: f64, prior_sd: &[[f64; 2]], prior_mean: &[[f64; 2]]) -> Option<LinearModel> {
        let p = self.p;
        let mut coef = vec![[0.0; 2]; p];
        for o in 0..2 {
            let mut m = self.a.clone();
            let mut c: Vec<f64> = self.b.iter().map(|v| v[o]).collect();
            for j in 0..p {
                let sd = prior_sd.get(j).map_or(f64::INFINITY, |s| s[o]);
                let prior = if sd.is_finite() && sd > 0.0 { (PRIOR_RESIDUAL_SD / (sd * self.scale[j])).powi(2) } else { 0.0 };
                m[j * p + j] += lambda * self.wsum + prior + 1e-12;
                // The prior on the standardised coefficient is centred at mean·scale.
                c[j] += prior * prior_mean.get(j).map_or(0.0, |v| v[o]) * self.scale[j];
            }
            if !cholesky(&mut m, p) {
                return None;
            }
            chol_solve(&m, p, &mut c);
            for j in 0..p {
                coef[j][o] = c[j];
            }
        }
        coef.iter().flatten().all(|v| v.is_finite()).then(|| LinearModel {
            mean: self.mean.clone(),
            scale: self.scale.clone(),
            intercept: self.ybar,
            coef,
        })
    }

    /// `(A + λ·Σw·I)⁻¹` (row-major), the leverage matrix of the standardised inputs.
    pub fn regularised_inverse(&self, lambda: f64) -> Option<Vec<f64>> {
        let p = self.p;
        let mut m = self.a.clone();
        for j in 0..p {
            m[j * p + j] += lambda * self.wsum + 1e-12;
        }
        cholesky(&mut m, p).then(|| chol_inverse(&m, p))
    }
}

/// In-place lower Cholesky factor of the symmetric `p x p` matrix `m`; false unless positive
/// definite.
pub fn cholesky(m: &mut [f64], p: usize) -> bool {
    for j in 0..p {
        let mut d = m[j * p + j];
        for k in 0..j {
            d -= m[j * p + k] * m[j * p + k];
        }
        if !(d > 0.0 && d.is_finite()) {
            return false;
        }
        let d = d.sqrt();
        m[j * p + j] = d;
        for i in j + 1..p {
            let mut s = m[i * p + j];
            for k in 0..j {
                s -= m[i * p + k] * m[j * p + k];
            }
            m[i * p + j] = s / d;
        }
    }
    for i in 0..p {
        for j in i + 1..p {
            m[i * p + j] = 0.0;
        }
    }
    true
}

/// Solves `L Lᵀ x = b` in place.
pub fn chol_solve(l: &[f64], p: usize, b: &mut [f64]) {
    for i in 0..p {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * p + k] * b[k];
        }
        b[i] = s / l[i * p + i];
    }
    for i in (0..p).rev() {
        let mut s = b[i];
        for k in i + 1..p {
            s -= l[k * p + i] * b[k];
        }
        b[i] = s / l[i * p + i];
    }
}

/// `(L Lᵀ)⁻¹`, row-major.
pub fn chol_inverse(l: &[f64], p: usize) -> Vec<f64> {
    let mut inv = vec![0.0; p * p];
    let mut e = vec![0.0; p];
    for c in 0..p {
        e.iter_mut().for_each(|v| *v = 0.0);
        e[c] = 1.0;
        chol_solve(l, p, &mut e);
        for r in 0..p {
            inv[r * p + c] = e[r];
        }
    }
    inv
}

/// `zᵀ M z` for row-major `M`.
pub fn quad_form(m: &[f64], z: &[f64]) -> f64 {
    let p = z.len();
    let mut s = 0.0;
    for i in 0..p {
        for j in 0..p {
            s += z[i] * m[i * p + j] * z[j];
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random numbers in [-1, 1).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn recovers_known_coefficients() {
        // y = [0.5 + 2 x0 - 1 x1 + 0.25 x2, -0.3 + 0.5 x0 + 3 x2], exact.
        let (n, p) = (40, 3);
        let mut seed = 7;
        let x: Vec<f64> = (0..n * p).map(|_| lcg(&mut seed) * 3.0).collect();
        let y: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let r = &x[i * p..i * p + p];
                [0.5 + 2.0 * r[0] - r[1] + 0.25 * r[2], -0.3 + 0.5 * r[0] + 3.0 * r[2]]
            })
            .collect();
        let w = vec![1.0; n];
        let rows: Vec<usize> = (0..n).collect();
        let ne = prepare(&x, p, &y, &w, &rows, &[1e-9; 3]).unwrap();
        let m = ne.solve(0.0, &[]).unwrap();
        let want = [[2.0, 0.5], [-1.0, 0.0], [0.25, 3.0]];
        for (j, w) in want.iter().enumerate() {
            let c = m.raw_coef(j);
            assert!((c[0] - w[0]).abs() < 1e-6 && (c[1] - w[1]).abs() < 1e-6, "{j}: {c:?}");
        }
        let pr = m.predict(&[1.0, 2.0, -1.0]);
        assert!((pr[0] - (0.5 + 2.0 - 2.0 - 0.25)).abs() < 1e-6 && (pr[1] - (-0.3 + 0.5 - 3.0)).abs() < 1e-6, "{pr:?}");

        // Ridge shrinks the coefficients but never the intercept: at the input mean the
        // prediction is the (weighted) output mean whatever lambda is.
        let strong = ne.solve(100.0, &[]).unwrap();
        let norm = |m: &LinearModel| m.coef.iter().map(|c| c[0].abs() + c[1].abs()).sum::<f64>();
        assert!(norm(&strong) < 0.05 * norm(&m));
        let at_mean = strong.predict(&ne.mean);
        let ybar = [y.iter().map(|v| v[0]).sum::<f64>() / n as f64, y.iter().map(|v| v[1]).sum::<f64>() / n as f64];
        assert!((at_mean[0] - ybar[0]).abs() < 1e-9 && (at_mean[1] - ybar[1]).abs() < 1e-9);

        // A tight prior on one raw coefficient pins it near zero for that output only.
        let pinned = ne.solve(0.0, &[[1e-4, f64::INFINITY], [f64::INFINITY; 2], [f64::INFINITY; 2]]).unwrap();
        assert!(pinned.raw_coef(0)[0].abs() < 0.01, "{:?}", pinned.raw_coef(0));
        assert!((pinned.raw_coef(0)[1] - 0.5).abs() < 1e-6);
        // ... and a centred one pins it at its mean, the others refitted around it.
        let centred = ne.solve_centred(0.0, &[[1e-4, f64::INFINITY], [f64::INFINITY; 2], [f64::INFINITY; 2]], &[[3.0, 0.0]]).unwrap();
        assert!((centred.raw_coef(0)[0] - 3.0).abs() < 0.01, "{:?}", centred.raw_coef(0));
        assert!((centred.raw_coef(0)[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn weights_and_rows_select_the_data() {
        // Rows outside `rows` and zero-weight rows do not influence the fit.
        let x = vec![0.0, 1.0, 2.0, 3.0, 100.0];
        let mut y: Vec<[f64; 2]> = x.iter().map(|&v| [2.0 * v, -v]).collect();
        y[4] = [-1e6, 1e6];
        let w = vec![1.0, 1.0, 1.0, 1.0, 0.0];
        let m = prepare(&x, 1, &y, &w, &[0, 1, 2, 3, 4], &[1e-9]).unwrap().solve(0.0, &[]).unwrap();
        assert!((m.raw_coef(0)[0] - 2.0).abs() < 1e-9);
        let m = prepare(&x, 1, &y, &[1.0; 5], &[0, 1, 2], &[1e-9]).unwrap().solve(0.0, &[]).unwrap();
        assert!((m.raw_coef(0)[1] + 1.0).abs() < 1e-9);
        assert!(prepare(&x, 1, &y, &w, &[], &[1e-9]).is_none());
        assert!(prepare(&x, 1, &y, &w, &[4], &[1e-9]).is_none(), "zero total weight");
    }

    #[test]
    fn cholesky_inverse_and_quad_form() {
        let a = vec![4.0, 1.0, 1.0, 3.0];
        let mut l = a.clone();
        assert!(cholesky(&mut l, 2));
        let inv = chol_inverse(&l, 2);
        // A * inv = I
        for i in 0..2 {
            for j in 0..2 {
                let v: f64 = (0..2).map(|k| a[i * 2 + k] * inv[k * 2 + j]).sum();
                assert!((v - f64::from(u8::from(i == j))).abs() < 1e-12);
            }
        }
        assert!((quad_form(&a, &[1.0, 2.0]) - (4.0 + 2.0 + 2.0 + 12.0)).abs() < 1e-12);
        let mut bad = vec![1.0, 2.0, 2.0, 1.0];
        assert!(!cholesky(&mut bad, 2), "indefinite");
        let mut nan = vec![f64::NAN, 0.0, 0.0, 1.0];
        assert!(!cholesky(&mut nan, 2));
    }
}
