//! CPU-side heatmap maths: covariance → Gaussian splat parameters, time-based weights, decay,
//! and a conservative upper bound on the accumulated density (used to stop rendering when the
//! heatmap has fully faded).
//!
//! # Model
//!
//! The GPU keeps a low-resolution density field `D`. Every rendered frame with elapsed time
//! `dt` it computes `D ← D · exp(-dt/τ) + Σ splats`, where each new [`GazeEstimate`] adds a
//! Gaussian whose shape comes from the estimate's covariance. A splat's weight is
//!
//! ```text
//! w = intensity · confidence · (Δt_sample / τ) · (σ_min² / (σ₁·σ₂))^γ
//! ```
//!
//! * `Δt_sample` is the time the sample stands for (gap to the previous sample, capped), so the
//!   result does not depend on the camera rate or the render rate;
//! * dividing by `τ` makes a steady, fully-confident gaze converge to a peak of `intensity`
//!   (`Σ (Δt/τ)·e^{-kΔt/τ} → 1`);
//! * the last factor dims uncertain estimates, with `γ = [heatmap] uncertainty_dimming`. A
//!   splat at the minimum sigma has peak factor 1 whatever `γ`. With `γ = 1` the splat's
//!   *integral* stays proportional to the confidence (a wide covariance spreads the same mass
//!   thinner), which at the landmark tracker's honest covariance (σ ≈ 0.14 × 0.13 of the screen
//!   height) leaves 7% of the peak: the heat barely crossed the visibility threshold. The
//!   default `γ ≈ 1/3` keeps the blob's SIZE as the statement of uncertainty and its
//!   BRIGHTNESS as the statement of where and how long: a wider blob is only gently dimmer
//!   (peak factor 0.41 at that covariance, 0.22 at `max_sigma`), so its integral grows as
//!   `(σ₁σ₂)^{1−γ}`. `γ = 0` does not dim at all.
//!
//! Distances are measured in an isotropic "aspect space" `(x·aspect, y)` where `aspect =
//! width/height`, so `min_sigma`/`max_sigma` are fractions of the screen *height* and circles
//! stay round on wide monitors.

use gaze_types::GazeEstimate;

/// Splats evaluated beyond this many squared standard deviations contribute nothing
/// (e^{-12.5} ≈ 4e-6); the shader uses the same cut-off.
pub const SPLAT_CUTOFF_Q: f32 = 25.0;

/// Densities below this are flushed to zero by the update shader so the field truly empties.
pub const DENSITY_FLUSH: f32 = 1e-5;

/// Parameters controlling splat generation (a subset of the `[heatmap]` config).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatSettings {
    /// Decay time constant τ in seconds.
    pub decay_seconds: f32,
    /// Minimum standard deviation, fraction of screen height.
    pub min_sigma: f32,
    /// Maximum standard deviation, fraction of screen height.
    pub max_sigma: f32,
    /// Steady-state peak density for a constant, fully confident gaze at `min_sigma`.
    pub intensity: f32,
    /// Exponent `γ` of the dimming of wide (uncertain) splats, 0..=1 (see the module docs).
    pub uncertainty_dimming: f32,
}

/// Default `[heatmap] uncertainty_dimming`: at the landmark tracker's live covariance a 1 s
/// fixation reaches about 0.55 of the colour map and a long stare about 0.8 (see the tests).
pub const DEFAULT_UNCERTAINTY_DIMMING: f32 = 0.33;

/// Peak factor of a splat with principal sigmas `s1`, `s2` (aspect space):
/// `(σ_min² / (σ₁σ₂))^γ`, at most 1.
pub fn uncertainty_factor(s1: f32, s2: f32, min_sigma: f32, dimming: f32) -> f32 {
    let min_sigma = min_sigma.max(1e-3);
    let ratio = ((min_sigma * min_sigma) / (s1 * s2).max(1e-12)).min(1.0);
    let gamma = if dimming.is_finite() { dimming.clamp(0.0, 1.0) } else { 1.0 };
    ratio.powf(gamma)
}

/// One Gaussian splat ready for the GPU, in aspect space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatParams {
    /// Centre `(x·aspect, y)`.
    pub center: [f32; 2],
    /// Inverse covariance as `(a, b, c)`: `q = a·dx² + 2b·dx·dy + c·dy²`.
    pub inv_cov: [f32; 3],
    /// Peak value added at the centre.
    pub weight: f32,
}

/// Eigen-decomposition of a symmetric 2x2 matrix `[[a, b], [b, c]]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eigen2 {
    /// Larger eigenvalue.
    pub l1: f32,
    /// Smaller eigenvalue.
    pub l2: f32,
    /// Angle (radians) of the eigenvector belonging to `l1`, measured from +x.
    pub angle: f32,
}

/// Eigen-decomposes a symmetric 2x2 matrix. Returns `None` for non-finite input.
pub fn eigen_sym2(a: f32, b: f32, c: f32) -> Option<Eigen2> {
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return None;
    }
    // Work in f64 for robustness with tiny/huge values.
    let (a, b, c) = (f64::from(a), f64::from(b), f64::from(c));
    let mean = 0.5 * (a + c);
    let diff = 0.5 * (a - c);
    let r = (diff * diff + b * b).sqrt();
    let angle = 0.5 * (2.0 * b).atan2(a - c);
    let out = Eigen2 {
        l1: (mean + r) as f32,
        l2: (mean - r) as f32,
        angle: angle as f32,
    };
    (out.l1.is_finite() && out.l2.is_finite() && out.angle.is_finite()).then_some(out)
}

/// Converts a normalized-units covariance into clamped splat shape parameters.
///
/// Returns `(inv_cov (a,b,c), sigma1, sigma2)` in aspect space. Non-finite or degenerate
/// covariance falls back to an isotropic `min_sigma` Gaussian; negative eigenvalues (a
/// non-PSD input) are clamped to `min_sigma` too, so the result is always a valid, finite,
/// positive-definite Gaussian at least `min_sigma` wide.
pub fn covariance_to_shape(cov: [[f32; 2]; 2], aspect: f32, min_sigma: f32, max_sigma: f32) -> ([f32; 3], f32, f32) {
    let min_sigma = if min_sigma.is_finite() && min_sigma > 0.0 { min_sigma } else { 1e-3 };
    let max_sigma = if max_sigma.is_finite() && max_sigma >= min_sigma { max_sigma } else { min_sigma };
    let aspect = if aspect.is_finite() && aspect > 0.0 { aspect } else { 1.0 };
    let min_l = min_sigma * min_sigma;
    let max_l = max_sigma * max_sigma;

    // x' = x·aspect  =>  Σ' = S Σ S with S = diag(aspect, 1). Symmetrize xy/yx.
    let sxx = cov[0][0] * aspect * aspect;
    let sxy = 0.5 * (cov[0][1] + cov[1][0]) * aspect;
    let syy = cov[1][1];

    let (l1, l2, angle) = match eigen_sym2(sxx, sxy, syy) {
        Some(e) => (e.l1, e.l2, e.angle),
        None => (min_l, min_l, 0.0),
    };
    let l1 = clamp_eigen(l1, min_l, max_l);
    let l2 = clamp_eigen(l2, min_l, max_l);

    // Σ'^{-1} = R diag(1/l1, 1/l2) Rᵀ, R = [[cos, -sin], [sin, cos]].
    let (s, c) = angle.sin_cos();
    let (i1, i2) = (1.0 / l1, 1.0 / l2);
    let a = c * c * i1 + s * s * i2;
    let b = c * s * (i1 - i2);
    let cc = s * s * i1 + c * c * i2;
    ([a, b, cc], l1.sqrt(), l2.sqrt())
}

fn clamp_eigen(l: f32, min_l: f32, max_l: f32) -> f32 {
    if !l.is_finite() || l < min_l {
        min_l
    } else if l > max_l {
        max_l
    } else {
        l
    }
}

/// Builds the splat for one estimate, or `None` if it carries no usable information
/// (non-finite position, zero/NaN confidence, or zero time weight).
pub fn splat_from_estimate(est: &GazeEstimate, aspect: f32, settings: &SplatSettings, sample_dt: f32) -> Option<SplatParams> {
    let [x, y] = est.pos;
    if !(x.is_finite() && y.is_finite()) {
        return None;
    }
    // Ignore wildly off-screen estimates (they cannot contribute visibly).
    if !(-1.0..=2.0).contains(&x) || !(-1.0..=2.0).contains(&y) {
        return None;
    }
    let conf = if est.confidence.is_finite() { est.confidence.clamp(0.0, 1.0) } else { 0.0 };
    if conf <= 0.0 || !(sample_dt.is_finite() && sample_dt > 0.0) {
        return None;
    }
    let aspect = if aspect.is_finite() && aspect > 0.0 { aspect } else { 1.0 };
    let (inv_cov, s1, s2) = covariance_to_shape(est.cov, aspect, settings.min_sigma, settings.max_sigma);
    let area_factor = uncertainty_factor(s1, s2, settings.min_sigma, settings.uncertainty_dimming);
    let tau = settings.decay_seconds.max(1e-3);
    let weight = settings.intensity.max(0.0) * conf * (sample_dt / tau) * area_factor;
    (weight.is_finite() && weight > 0.0).then_some(SplatParams {
        center: [x * aspect, y],
        inv_cov,
        weight,
    })
}

/// Evaluates a splat at an aspect-space point (CPU reference of the shader maths).
pub fn eval_splat(s: &SplatParams, p: [f32; 2]) -> f32 {
    let dx = p[0] - s.center[0];
    let dy = p[1] - s.center[1];
    let q = s.inv_cov[0] * dx * dx + 2.0 * s.inv_cov[1] * dx * dy + s.inv_cov[2] * dy * dy;
    if q < SPLAT_CUTOFF_Q { s.weight * (-0.5 * q).exp() } else { 0.0 }
}

/// `exp(-dt/τ)`, the fraction of density kept after `dt` seconds. Negative or non-finite
/// `dt` keeps everything.
pub fn decay_factor(dt: f64, tau: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 1.0;
    }
    let tau = f64::from(tau.max(1e-3));
    (-dt / tau).exp() as f32
}

/// Converts consecutive sample timestamps into per-sample time weights.
#[derive(Debug, Clone, Default)]
pub struct SampleClock {
    last: Option<f64>,
}

impl SampleClock {
    /// Weight assumed for the first sample after a gap or for out-of-order timestamps.
    pub const NOMINAL_DT: f32 = 1.0 / 30.0;
    /// Longest interval a single sample may stand for.
    pub const MAX_DT: f32 = 0.1;

    /// Returns the time (seconds) this sample represents and remembers its timestamp.
    pub fn sample_dt(&mut self, timestamp: f64) -> f32 {
        if !timestamp.is_finite() {
            return Self::NOMINAL_DT;
        }
        let dt = match self.last {
            Some(prev) if timestamp > prev => ((timestamp - prev) as f32).min(Self::MAX_DT),
            Some(_) | None => Self::NOMINAL_DT,
        };
        self.last = Some(timestamp);
        dt
    }

    /// Forgets the previous timestamp (e.g. after tracking was lost).
    pub fn reset(&mut self) {
        self.last = None;
    }
}

/// Conservative upper bound on the maximum of the density field.
///
/// Each splat's peak equals its weight and decay is linear, so `bound ← bound·decay + Σw` is
/// always ≥ the true maximum. When it drops below the visibility threshold the heatmap is
/// provably invisible and rendering can stop.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DensityBound {
    /// Current bound.
    pub value: f32,
}

impl DensityBound {
    /// Applies one update step.
    pub fn step(&mut self, decay: f32, added: f32) {
        let v = self.value * decay.clamp(0.0, 1.0) + added.max(0.0);
        self.value = if v.is_finite() { v } else { 0.0 };
        if self.value < DENSITY_FLUSH {
            self.value = 0.0;
        }
    }

    /// True if any pixel could exceed `threshold`.
    pub fn may_exceed(&self, threshold: f32) -> bool {
        self.value >= threshold
    }

    /// Resets to empty.
    pub fn clear(&mut self) {
        self.value = 0.0;
    }
}

/// Colormap position (0..1) a steady, fully confident fixation of `fixation_seconds` reaches:
/// the warm upper part of the colormap, with room above for longer fixations.
pub const FIXATION_LEVEL: f32 = 0.75;

/// Density → colormap position, `d / (d + scale)` (the composite shader does the same). Rises
/// steeply for small densities (short glances show up in the cool colours), approaches 1 only
/// asymptotically (a long stare never clips to a flat white blob), and is monotonic.
pub fn tone_map(d: f32, scale: f32) -> f32 {
    let d = d.max(0.0);
    if !d.is_finite() {
        return if d.is_nan() { 0.0 } else { 1.0 };
    }
    d / (d + scale.max(1e-6))
}

/// The `scale` of [`tone_map`] for which a fully confident gaze at the minimum sigma, held for
/// `fixation_seconds` from an empty field, maps to [`FIXATION_LEVEL`]. That fixation's peak
/// density is `intensity · (1 − e^{−T/τ})` (see the module docs).
pub fn tone_scale(intensity: f32, decay_seconds: f32, fixation_seconds: f32) -> f32 {
    let tau = decay_seconds.max(1e-3);
    let d_ref = intensity.max(1e-6) * (1.0 - (-fixation_seconds.max(0.0) / tau).exp());
    (d_ref * (1.0 - FIXATION_LEVEL) / FIXATION_LEVEL).max(1e-6)
}

/// Alpha the composite shader draws for density `d` (CPU reference of `heat_composite.wgsl`,
/// without its ±0.5 LSB dither): `opacity · smoothstep(threshold, threshold + softness, d) ·
/// mix(0.55, 1, tone_map(d, saturation))`. Zero below the threshold, so the faint skirt of a
/// wide blob never covers the game; `opacity` scales it linearly.
pub fn composite_alpha(d: f32, threshold: f32, softness: f32, opacity: f32, saturation: f32) -> f32 {
    let (t0, t1) = (threshold, threshold + softness.max(1e-4));
    let x = ((d - t0) / (t1 - t0)).clamp(0.0, 1.0);
    let ramp = x * x * (3.0 - 2.0 * x);
    if ramp <= 0.0 {
        return 0.0;
    }
    let v = tone_map(d, saturation.max(1e-4)).clamp(0.0, 1.0);
    (opacity.clamp(0.0, 1.0) * ramp * (0.55 + 0.45 * v)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> SplatSettings {
        SplatSettings {
            decay_seconds: 2.0,
            min_sigma: 0.03,
            max_sigma: 0.4,
            intensity: 1.0,
            uncertainty_dimming: DEFAULT_UNCERTAINTY_DIMMING,
        }
    }

    fn est(pos: [f32; 2], cov: [[f32; 2]; 2], confidence: f32) -> GazeEstimate {
        GazeEstimate { pos, cov, confidence, timestamp: 0.0 }
    }

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn eigen_of_diagonal_and_rotated() {
        let e = eigen_sym2(4.0, 0.0, 1.0).unwrap();
        assert!(approx(e.l1, 4.0, 1e-6) && approx(e.l2, 1.0, 1e-6));
        assert!(e.angle.abs() < 1e-6);
        let e = eigen_sym2(1.0, 0.0, 4.0).unwrap();
        assert!(approx(e.l1, 4.0, 1e-6) && approx(e.l2, 1.0, 1e-6));
        assert!(approx(e.angle.abs(), std::f32::consts::FRAC_PI_2, 1e-6));
        // 45° rotated: [[2.5,1.5],[1.5,2.5]] has eigenvalues 4 and 1 along (1,1) and (1,-1).
        let e = eigen_sym2(2.5, 1.5, 2.5).unwrap();
        assert!(approx(e.l1, 4.0, 1e-6) && approx(e.l2, 1.0, 1e-6));
        assert!(approx(e.angle, std::f32::consts::FRAC_PI_4, 1e-6));
        assert!(eigen_sym2(f32::NAN, 0.0, 1.0).is_none());
        assert!(eigen_sym2(1.0, f32::INFINITY, 1.0).is_none());
    }

    #[test]
    fn inverse_covariance_is_inverse() {
        // Aspect 1, sigmas well inside the clamp range.
        let cov = [[0.01, 0.004], [0.004, 0.0064]];
        let (inv, _, _) = covariance_to_shape(cov, 1.0, 0.01, 1.0);
        // Σ·Σ⁻¹ = I
        let m00 = cov[0][0] * inv[0] + cov[0][1] * inv[1];
        let m01 = cov[0][0] * inv[1] + cov[0][1] * inv[2];
        let m11 = cov[1][0] * inv[1] + cov[1][1] * inv[2];
        assert!(approx(m00, 1.0, 1e-4), "{m00}");
        assert!(m01.abs() < 1e-4, "{m01}");
        assert!(approx(m11, 1.0, 1e-4), "{m11}");
    }

    #[test]
    fn aspect_space_makes_physical_circles_round() {
        // A covariance that is round in *pixels* on a 16:9 screen is anisotropic in normalized
        // units: σx_norm = σ/aspect. In aspect space it must come out isotropic.
        let aspect = 16.0 / 9.0;
        let s = 0.1f32;
        let cov = [[(s / aspect).powi(2), 0.0], [0.0, s * s]];
        let (inv, s1, s2) = covariance_to_shape(cov, aspect, 0.01, 1.0);
        assert!(approx(s1, s, 1e-4) && approx(s2, s, 1e-4), "{s1} {s2}");
        assert!(approx(inv[0], inv[2], 1e-3) && inv[1].abs() < 1e-3);
    }

    #[test]
    fn min_sigma_clamp_prevents_pinpoints() {
        let tiny = [[1e-12, 0.0], [0.0, 1e-12]];
        let (inv, s1, s2) = covariance_to_shape(tiny, 1.5, 0.03, 0.4);
        assert!(approx(s1, 0.03, 1e-5) && approx(s2, 0.03, 1e-5));
        assert!(approx(inv[0], 1.0 / (0.03 * 0.03), 1e-4));
        // Only one axis tiny: the other is preserved.
        let thin = [[0.0, 0.0], [0.0, 0.01]];
        let (_, s1, s2) = covariance_to_shape(thin, 1.0, 0.03, 0.4);
        assert!(approx(s1, 0.1, 1e-4) && approx(s2, 0.03, 1e-4));
        // Max clamp.
        let huge = [[50.0, 0.0], [0.0, 50.0]];
        let (_, s1, s2) = covariance_to_shape(huge, 1.0, 0.03, 0.4);
        assert!(approx(s1, 0.4, 1e-5) && approx(s2, 0.4, 1e-5));
    }

    #[test]
    fn degenerate_and_nan_covariance_fall_back_to_isotropic() {
        for cov in [
            [[f32::NAN, 0.0], [0.0, 0.01]],
            [[f32::INFINITY, 0.0], [0.0, 0.01]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[-0.01, 0.0], [0.0, -0.02]],
            [[0.01, 0.5], [0.5, 0.01]], // indefinite (non-PSD)
        ] {
            let (inv, s1, s2) = covariance_to_shape(cov, 16.0 / 9.0, 0.03, 0.4);
            assert!(inv.iter().all(|v| v.is_finite()), "{cov:?} -> {inv:?}");
            assert!(s1 >= 0.03 - 1e-6 && s2 >= 0.03 - 1e-6, "{cov:?}");
            // positive definite
            assert!(inv[0] > 0.0 && inv[2] > 0.0 && inv[0] * inv[2] - inv[1] * inv[1] > 0.0, "{cov:?}");
        }
    }

    #[test]
    fn splat_rejects_unusable_estimates() {
        let s = settings();
        let good = est([0.5, 0.5], [[0.001, 0.0], [0.0, 0.001]], 0.8);
        assert!(splat_from_estimate(&good, 1.6, &s, 0.033).is_some());
        assert!(splat_from_estimate(&est([f32::NAN, 0.5], good.cov, 0.8), 1.6, &s, 0.033).is_none());
        assert!(splat_from_estimate(&est([0.5, 0.5], good.cov, 0.0), 1.6, &s, 0.033).is_none());
        assert!(splat_from_estimate(&est([0.5, 0.5], good.cov, f32::NAN), 1.6, &s, 0.033).is_none());
        assert!(splat_from_estimate(&est([5.0, 0.5], good.cov, 0.8), 1.6, &s, 0.033).is_none());
        assert!(splat_from_estimate(&good, 1.6, &s, 0.0).is_none());
        // NaN covariance still produces a (min-sigma) splat: position and confidence are fine.
        let nan_cov = est([0.5, 0.5], [[f32::NAN; 2]; 2], 0.8);
        let sp = splat_from_estimate(&nan_cov, 1.6, &s, 0.033).unwrap();
        assert!(sp.weight.is_finite() && sp.inv_cov.iter().all(|v| v.is_finite()));
        // Confidence above 1 is clamped.
        let a = splat_from_estimate(&est([0.5, 0.5], good.cov, 1.0), 1.6, &s, 0.033).unwrap();
        let b = splat_from_estimate(&est([0.5, 0.5], good.cov, 7.0), 1.6, &s, 0.033).unwrap();
        assert_eq!(a.weight, b.weight);
    }

    #[test]
    fn wide_covariance_is_dimmed_by_the_configured_exponent() {
        // γ = 1 (the behaviour before `uncertainty_dimming`): the same mass spread thinner.
        let s = SplatSettings { uncertainty_dimming: 1.0, ..settings() };
        let narrow = splat_from_estimate(&est([0.5, 0.5], [[0.0; 2]; 2], 1.0), 1.0, &s, 0.05).unwrap();
        let wide = splat_from_estimate(&est([0.5, 0.5], [[0.06 * 0.06, 0.0], [0.0, 0.06 * 0.06]], 1.0), 1.0, &s, 0.05).unwrap();
        assert!(approx(wide.weight * 4.0, narrow.weight, 1e-4));
        // Integrals (weight · 2π σ1 σ2) match.
        let int_n = narrow.weight * 0.03 * 0.03;
        let int_w = wide.weight * 0.06 * 0.06;
        assert!(approx(int_n, int_w, 1e-4));
        // The default: twice the sigma is only 4^-0.33 = 0.63 as bright at the centre, and its
        // integral grows.
        let s = settings();
        let narrow = splat_from_estimate(&est([0.5, 0.5], [[0.0; 2]; 2], 1.0), 1.0, &s, 0.05).unwrap();
        let wide = splat_from_estimate(&est([0.5, 0.5], [[0.06 * 0.06, 0.0], [0.0, 0.06 * 0.06]], 1.0), 1.0, &s, 0.05).unwrap();
        assert!(approx(wide.weight / narrow.weight, 0.25f32.powf(DEFAULT_UNCERTAINTY_DIMMING), 1e-4));
        assert!(wide.weight * 0.06 * 0.06 > narrow.weight * 0.03 * 0.03);
        // γ = 0: no dimming at all; out-of-range values are clamped.
        for (g, expected) in [(0.0, 1.0), (-3.0, 1.0), (7.0, 0.25), (f32::NAN, 0.25)] {
            assert!(approx(uncertainty_factor(0.06, 0.06, 0.03, g), expected, 1e-5), "{g}");
        }
        // A splat at (or clamped to) the minimum sigma is never dimmed.
        assert_eq!(uncertainty_factor(0.03, 0.03, 0.03, 1.0), 1.0);
    }

    #[test]
    fn eval_matches_gaussian() {
        let s = settings();
        let sp = splat_from_estimate(&est([0.5, 0.5], [[0.0; 2]; 2], 1.0), 1.0, &s, 0.05).unwrap();
        assert!(approx(eval_splat(&sp, [0.5, 0.5]), sp.weight, 1e-6));
        // One sigma away: e^{-1/2}.
        let v = eval_splat(&sp, [0.53, 0.5]);
        assert!(approx(v, sp.weight * (-0.5f32).exp(), 1e-3), "{v}");
        assert_eq!(eval_splat(&sp, [0.9, 0.9]), 0.0);
    }

    #[test]
    fn decay_factor_properties() {
        assert_eq!(decay_factor(0.0, 2.0), 1.0);
        assert_eq!(decay_factor(-1.0, 2.0), 1.0);
        assert_eq!(decay_factor(f64::NAN, 2.0), 1.0);
        assert!(approx(decay_factor(2.0, 2.0), (-1.0f32).exp(), 1e-6));
        // Composition: two half steps equal one full step.
        let a = decay_factor(0.3, 1.7) * decay_factor(0.3, 1.7);
        assert!(approx(a, decay_factor(0.6, 1.7), 1e-6));
        assert!(decay_factor(1e9, 2.0) == 0.0);
    }

    #[test]
    fn sample_clock_weights() {
        let mut c = SampleClock::default();
        assert_eq!(c.sample_dt(10.0), SampleClock::NOMINAL_DT);
        assert!(approx(c.sample_dt(10.02), 0.02, 1e-4));
        assert_eq!(c.sample_dt(15.0), SampleClock::MAX_DT);
        assert_eq!(c.sample_dt(14.0), SampleClock::NOMINAL_DT); // backwards
        assert_eq!(c.sample_dt(f64::NAN), SampleClock::NOMINAL_DT);
        c.reset();
        assert_eq!(c.sample_dt(20.0), SampleClock::NOMINAL_DT);
    }

    /// Simulates the GPU accumulation at the gaze point for a constant 30 Hz gaze stream,
    /// rendered at different frame rates. The density must not depend on the frame rate.
    fn simulate_center_density(render_hz: f64, camera_hz: f64, seconds: f64, s: &SplatSettings) -> f32 {
        simulate_density(render_hz, camera_hz, seconds, s, [[0.0; 2]; 2], 1.0)
    }

    /// [`simulate_center_density`] for a gaze with covariance `cov` (normalized units) on a
    /// screen of `aspect`, evaluated at the gaze point.
    fn simulate_density(render_hz: f64, camera_hz: f64, seconds: f64, s: &SplatSettings, cov: [[f32; 2]; 2], aspect: f32) -> f32 {
        let mut clock = SampleClock::default();
        let mut d = 0.0f32;
        let mut next_sample = 0.0f64;
        let frame_dt = 1.0 / render_hz;
        let mut t = 0.0f64;
        let mut pending = Vec::new();
        while t < seconds {
            t += frame_dt;
            while next_sample <= t {
                let e = GazeEstimate { pos: [0.5, 0.5], cov, confidence: 1.0, timestamp: next_sample };
                let dt = clock.sample_dt(e.timestamp);
                pending.push(splat_from_estimate(&e, aspect, s, dt).unwrap());
                next_sample += 1.0 / camera_hz;
            }
            d = d * decay_factor(frame_dt, s.decay_seconds) + pending.drain(..).map(|sp| eval_splat(&sp, [0.5 * aspect, 0.5])).sum::<f32>();
        }
        d
    }

    #[test]
    fn accumulation_is_frame_rate_independent() {
        let s = settings();
        let reference = simulate_center_density(60.0, 30.0, 3.0, &s);
        for hz in [24.0, 30.0, 75.0, 144.0, 240.0] {
            let v = simulate_center_density(hz, 30.0, 3.0, &s);
            assert!((v - reference).abs() / reference < 0.04, "{hz} Hz: {v} vs {reference}");
        }
        // And camera-rate independent.
        for cam in [15.0, 60.0, 90.0] {
            let v = simulate_center_density(60.0, cam, 3.0, &s);
            assert!((v - reference).abs() / reference < 0.04, "camera {cam} Hz: {v} vs {reference}");
        }
    }

    #[test]
    fn steady_state_peak_is_intensity() {
        let s = settings();
        let v = simulate_center_density(60.0, 30.0, 30.0, &s);
        assert!((v - s.intensity).abs() < 0.05, "{v}");
    }

    #[test]
    fn fixation_reaches_the_warm_end_and_glances_stay_cool() {
        // The shipped defaults: tau 2.5 s, intensity 1, a 1 s reference fixation.
        let s = shipped();
        let k = tone_scale(s.intensity, s.decay_seconds, 1.0);
        assert!((k - 0.1099).abs() < 1e-3, "{k}");
        for hz in [30.0, 60.0, 144.0] {
            // A steady 1 s fixation at full confidence: the warm upper part, as designed.
            let fix = tone_map(simulate_center_density(hz, 30.0, 1.0, &s), k);
            assert!((fix - FIXATION_LEVEL).abs() < 0.02, "{hz} Hz: {fix}");
            // A 0.2 s glance stays in the cool lower half (about 0.41 ideally; up to 0.48 when a
            // 30 Hz display and camera round it up to seven samples).
            let glance = tone_map(simulate_center_density(hz, 30.0, 0.2, &s), k);
            assert!((0.15..0.5).contains(&glance), "{hz} Hz: {glance}");
            // Staring for a long time gets hotter but never clips.
            let stare = tone_map(simulate_center_density(hz, 30.0, 30.0, &s), k);
            assert!((0.85..0.95).contains(&stare), "{hz} Hz: {stare}");
        }
        // Realistic classical tracking (confidence 0.85, sigma a little above the minimum) on a
        // 1 s fixation is still well into the upper half (0.70; it was 0.66 with γ = 1).
        let d = 0.85 * uncertainty_factor(0.04, 0.04, 0.035, s.uncertainty_dimming) * (1.0 - (-1.0f32 / 2.5).exp());
        assert!(tone_map(d, k) > 0.68, "{}", tone_map(d, k));
        // The intensity cancels out: only the threshold ramp sees it.
        let k2 = tone_scale(3.0, 2.5, 1.0);
        assert!((tone_map(3.0 * 0.3297, k2) - FIXATION_LEVEL).abs() < 1e-3);
    }

    /// The shipped `[heatmap]` defaults (see `config.rs`).
    fn shipped() -> SplatSettings {
        SplatSettings { decay_seconds: 2.5, min_sigma: 0.035, max_sigma: 0.35, intensity: 1.0, uncertainty_dimming: DEFAULT_UNCERTAINTY_DIMMING }
    }

    /// 16:9, as in the owner's set-up.
    const ASPECT: f32 = 16.0 / 9.0;
    /// The landmark tracker's honest covariance in the first live session: σ 0.08 of the width
    /// by 0.126 of the height (0.142 x 0.126 in aspect space).
    const LIVE_COV: [[f32; 2]; 2] = [[0.08 * 0.08, 0.0], [0.0, 0.126 * 0.126]];
    /// Wider than `max_sigma` on both axes: clamped to it.
    const MAX_COV: [[f32; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];
    const MIN_COV: [[f32; 2]; 2] = [[0.0; 2]; 2];

    /// Colour-map position at the gaze point after `seconds` of a steady, fully confident gaze.
    fn level(s: &SplatSettings, cov: [[f32; 2]; 2], seconds: f64) -> f32 {
        let k = tone_scale(s.intensity, s.decay_seconds, 1.0);
        tone_map(simulate_density(60.0, 30.0, seconds, s, cov, ASPECT), k)
    }

    /// Brightness says where and for how long; size says how sure. The three reference cases:
    /// minimum sigma, the live landmark covariance and `max_sigma`.
    #[test]
    fn brightness_follows_dwell_time_not_uncertainty() {
        let s = shipped();
        let cases = [("min sigma", MIN_COV), ("live", LIVE_COV), ("max sigma", MAX_COV)];
        let mut levels = Vec::new();
        for (name, cov) in cases {
            let dwell = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 30.0].map(|t| level(&s, cov, t));
            // Monotonic in dwell time, never clipping.
            for w in dwell.windows(2) {
                assert!(w[1] > w[0], "{name}: {dwell:?}");
            }
            assert!(dwell[6] < 0.95, "{name}: {dwell:?}");
            levels.push((name, dwell[3], dwell[6]));
        }
        let [(_, fix_min, stare_min), (_, fix_live, stare_live), (_, fix_max, stare_max)] = levels[..] else { unreachable!() };
        // Minimum sigma: as designed before (the reference of the tone map).
        assert!((fix_min - FIXATION_LEVEL).abs() < 0.02 && (0.85..0.95).contains(&stare_min), "{levels:?}");
        // The live covariance: a 1 s fixation in the middle of the colour map, a stare near 0.8.
        assert!((0.5..0.6).contains(&fix_live) && (0.75..0.85).contains(&stare_live), "{levels:?}");
        // max_sigma: dimmer still, but clearly visible.
        assert!((0.35..0.45).contains(&fix_max) && (0.6..0.72).contains(&stare_max), "{levels:?}");
        // Brightness decreases with uncertainty, gently.
        assert!(fix_min > fix_live && fix_live > fix_max && stare_min > stare_live && stare_live > stare_max, "{levels:?}");
        assert!(fix_max > 0.5 * fix_min, "{levels:?}");

        // Before `uncertainty_dimming` (γ = 1) the live covariance gave 0.17 for a 1 s fixation
        // and 0.38 for a stare.
        let old = SplatSettings { uncertainty_dimming: 1.0, ..s };
        let (fix_old, stare_old) = (level(&old, LIVE_COV, 1.0), level(&old, LIVE_COV, 30.0));
        assert!((0.15..0.2).contains(&fix_old) && (0.35..0.42).contains(&stare_old), "{fix_old} {stare_old}");
        // γ = 0 makes uncertainty invisible in the brightness.
        let flat = SplatSettings { uncertainty_dimming: 0.0, ..s };
        assert!((level(&flat, LIVE_COV, 1.0) - fix_min).abs() < 0.01);
        println!("levels (1 s, 30 s): {levels:?}; gamma 1 at live: {fix_old:.3} {stare_old:.3}");
    }

    /// The live blob over a game at the default opacity: soft-edged, transparent by two sigma.
    #[test]
    fn live_blob_footprint_leaves_the_game_readable() {
        let s = shipped();
        let k = tone_scale(s.intensity, s.decay_seconds, 1.0);
        let (threshold, softness, opacity) = (0.06, 0.12, 0.75);
        for (what, seconds) in [("1 s fixation", 1.0), ("long stare", 30.0)] {
            let peak = simulate_density(60.0, 30.0, seconds, &s, LIVE_COV, ASPECT);
            // Along a principal axis, density falls as exp(-r²/2) in units of that axis' sigma.
            let alpha = |r: f32| composite_alpha(peak * (-0.5 * r * r).exp(), threshold, softness, opacity, k);
            let (a0, a1, a2) = (alpha(0.0), alpha(1.0), alpha(2.0));
            println!("{what}: density {peak:.3}, alpha at 0/1/2 sigma {a0:.3} / {a1:.3} / {a2:.3}");
            assert!(a0 > 0.25 && a0 <= opacity, "{what}: {a0}");
            assert!(a1 < a0 && a2 < 0.01, "{what}: {a0} {a1} {a2}");
            // Opacity scales the whole blob linearly.
            let half = composite_alpha(peak, threshold, softness, opacity / 2.0, k);
            assert!(approx(half * 2.0, a0, 1e-5));
        }
        assert_eq!(composite_alpha(0.05, threshold, softness, 1.0, k), 0.0, "nothing below the threshold");
    }

    #[test]
    fn tone_map_is_monotonic_and_bounded() {
        let k = 0.11;
        let mut prev = -1.0;
        for i in 0..2000 {
            let v = tone_map(i as f32 * 0.01, k);
            assert!(v > prev && v < 1.0, "{i}: {v}");
            prev = v;
        }
        assert_eq!(tone_map(0.0, k), 0.0);
        assert_eq!(tone_map(-1.0, k), 0.0);
        assert_eq!(tone_map(f32::NAN, k), 0.0);
        assert_eq!(tone_map(f32::INFINITY, k), 1.0);
        for k in [tone_scale(1.0, 0.0, 0.0), tone_scale(f32::NAN, 2.5, 1.0), tone_scale(1.0, 2.5, f32::INFINITY)] {
            assert!(k.is_finite() && k > 0.0, "{k}");
        }
    }

    #[test]
    fn bound_dominates_true_maximum_and_reaches_zero() {
        let s = settings();
        let mut bound = DensityBound::default();
        let mut field = [0.0f32; 64];
        let mut clock = SampleClock::default();
        for frame in 0..120 {
            let t = frame as f64 / 60.0;
            let x = 0.2 + 0.6 * ((frame % 17) as f32 / 17.0);
            let e = GazeEstimate { pos: [x, 0.5], cov: [[0.0004, 0.0], [0.0, 0.0004]], confidence: 0.9, timestamp: t };
            let sp = splat_from_estimate(&e, 1.0, &s, clock.sample_dt(t)).unwrap();
            let decay = decay_factor(1.0 / 60.0, s.decay_seconds);
            for (i, v) in field.iter_mut().enumerate() {
                *v = *v * decay + eval_splat(&sp, [i as f32 / 63.0, 0.5]);
            }
            bound.step(decay, sp.weight);
            let max = field.iter().cloned().fold(0.0, f32::max);
            assert!(bound.value + 1e-6 >= max);
        }
        // Long idle: bound reaches exactly zero.
        bound.step(decay_factor(1000.0, s.decay_seconds), 0.0);
        assert_eq!(bound.value, 0.0);
        assert!(!bound.may_exceed(0.01));
    }
}
