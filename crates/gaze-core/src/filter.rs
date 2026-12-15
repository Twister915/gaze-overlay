//! Temporal filtering of gaze: a 2-D random-walk Kalman filter with a saccade gate.
//!
//! During a fixation, measurements are averaged with a gain set by the ratio of
//! process noise (how fast the gaze may drift) to measurement noise (from the
//! calibration, inflated by tracking quality). A measurement whose innovation exceeds
//! `saccade_gate` standard deviations is held back; if the next
//! `saccade_confirm_frames - 1` measurements land consistently near it, the filter
//! jumps there (a saccade) instead of smoothing towards it slowly. A single wild frame
//! is therefore ignored, and a real saccade costs one extra frame of latency with the
//! default of 2. All of it is time-step aware.

/// Smoothing configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalConfig {
    /// `false` passes measurements through unfiltered.
    pub enabled: bool,
    /// Random-walk standard deviation of the gaze during a fixation, normalized screen
    /// units per sqrt(second). Lower = smoother and laggier.
    pub process_noise: f32,
    /// Innovation threshold (in standard deviations) beyond which a measurement is
    /// treated as a possible saccade.
    pub saccade_gate: f32,
    /// Consecutive consistent out-of-gate measurements needed to jump (1 = jump on the
    /// first one).
    pub saccade_confirm_frames: u32,
}

impl Default for TemporalConfig {
    fn default() -> Self {
        Self::with_smoothing(0.5)
    }
}

impl TemporalConfig {
    /// Convenience mapping of a single `0..=1` smoothing strength (0 = almost raw,
    /// 1 = very smooth) to `process_noise` = 0.5 × 10^(-2·strength).
    pub fn with_smoothing(strength: f32) -> Self {
        let s = strength.clamp(0.0, 1.0);
        Self {
            enabled: true,
            process_noise: 0.5 * 10f32.powf(-2.0 * s),
            saccade_gate: 3.5,
            saccade_confirm_frames: 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct State {
    x: [f64; 2],
    p: [[f64; 2]; 2],
    t: f64,
    pending: u32,
    pending_z: [f64; 2],
}

/// Outcome of one filter update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterEvent {
    /// First measurement (or filter disabled).
    Initialized,
    /// Normal Kalman update.
    Updated,
    /// Out-of-gate measurement held back.
    Held,
    /// Saccade confirmed; state reset to the measurement.
    Jumped,
}

/// 2-D gaze filter. See the module docs.
#[derive(Debug, Clone)]
pub struct GazeFilter {
    cfg: TemporalConfig,
    state: Option<State>,
}

fn add(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [[a[0][0] + b[0][0], a[0][1] + b[0][1]], [a[1][0] + b[1][0], a[1][1] + b[1][1]]]
}

fn inv2(m: [[f64; 2]; 2]) -> Option<[[f64; 2]; 2]> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if det.abs() < 1e-30 || !det.is_finite() {
        return None;
    }
    Some([[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]])
}

fn mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let mut r = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    r
}

fn symmetrize(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let o = 0.5 * (m[0][1] + m[1][0]);
    [[m[0][0], o], [o, m[1][1]]]
}

impl GazeFilter {
    /// New, uninitialised filter.
    pub fn new(cfg: TemporalConfig) -> Self {
        Self { cfg, state: None }
    }

    /// Current configuration.
    pub fn config(&self) -> &TemporalConfig {
        &self.cfg
    }

    /// Replaces the configuration (state is kept).
    pub fn set_config(&mut self, cfg: TemporalConfig) {
        self.cfg = cfg;
    }

    /// Forgets the state.
    pub fn reset(&mut self) {
        self.state = None;
    }

    /// Current estimate `(position, covariance)` without advancing time.
    pub fn estimate(&self) -> Option<([f64; 2], [[f64; 2]; 2])> {
        self.state.map(|s| (s.x, s.p))
    }

    fn grow(&mut self, t: f64) {
        let q = f64::from(self.cfg.process_noise).powi(2);
        if let Some(s) = self.state.as_mut()
            && t.is_finite()
        {
            let dt = (t - s.t).clamp(0.0, 2.0);
            s.p[0][0] += q * dt;
            s.p[1][1] += q * dt;
            s.t = s.t.max(t);
        }
    }

    /// Advances to time `t` without a measurement (prediction only; the covariance
    /// grows). Returns the estimate.
    pub fn predict(&mut self, t: f64) -> Option<([f64; 2], [[f64; 2]; 2])> {
        self.grow(t);
        self.estimate()
    }

    /// Feeds measurement `z` with covariance `r` taken at time `t`.
    /// A non-finite `t`, `z` or `r` is ignored (reported as [`FilterEvent::Held`]) so
    /// that it cannot poison the state.
    pub fn update(&mut self, t: f64, z: [f64; 2], r: [[f64; 2]; 2]) -> FilterEvent {
        if !(t.is_finite() && z.iter().chain(r.iter().flatten()).all(|v| v.is_finite())) {
            return FilterEvent::Held;
        }
        let fresh = State {
            x: z,
            p: r,
            t,
            pending: 0,
            pending_z: z,
        };
        if !self.cfg.enabled || self.state.is_none() {
            self.state = Some(fresh);
            return FilterEvent::Initialized;
        }
        self.grow(t);
        let gate2 = f64::from(self.cfg.saccade_gate).powi(2);
        let confirm = self.cfg.saccade_confirm_frames.max(1);
        let s = self.state.as_mut().expect("initialised above");
        let sm = add(s.p, r);
        let Some(si) = inv2(sm) else {
            *s = fresh;
            return FilterEvent::Initialized;
        };
        let nu = [z[0] - s.x[0], z[1] - s.x[1]];
        let d2 = crate::linalg::mahalanobis2(nu, sm);
        if d2 > gate2 {
            let consistent = s.pending > 0
                && crate::linalg::mahalanobis2(
                    [z[0] - s.pending_z[0], z[1] - s.pending_z[1]],
                    add(r, r),
                ) <= gate2;
            s.pending = if consistent { s.pending + 1 } else { 1 };
            s.pending_z = z;
            if s.pending >= confirm {
                *s = fresh;
                return FilterEvent::Jumped;
            }
            return FilterEvent::Held;
        }
        s.pending = 0;
        let k = mul(s.p, si);
        s.x[0] += k[0][0] * nu[0] + k[0][1] * nu[1];
        s.x[1] += k[1][0] * nu[0] + k[1][1] * nu[1];
        let ikp = [
            [1.0 - k[0][0], -k[0][1]],
            [-k[1][0], 1.0 - k[1][1]],
        ];
        s.p = symmetrize(mul(ikp, s.p));
        FilterEvent::Updated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    const R: [[f64; 2]; 2] = [[0.03 * 0.03, 0.0], [0.0, 0.03 * 0.03]];

    #[test]
    fn smooths_noise_during_fixation() {
        let mut f = GazeFilter::new(TemporalConfig::default());
        let mut rng = Rng::new(9);
        let mut raw_err = 0.0;
        let mut filt_err = 0.0;
        let n = 300;
        for i in 0..n {
            let t = i as f64 / 30.0;
            let z = [0.4 + 0.03 * f64::from(rng.normal()), 0.6 + 0.03 * f64::from(rng.normal())];
            f.update(t, z, R);
            if i >= 30 {
                let (x, p) = f.estimate().unwrap();
                raw_err += (z[0] - 0.4).powi(2) + (z[1] - 0.6).powi(2);
                filt_err += (x[0] - 0.4).powi(2) + (x[1] - 0.6).powi(2);
                // Reported covariance shrinks below the measurement noise.
                assert!(p[0][0] < R[0][0]);
            }
        }
        let ratio = (filt_err / raw_err).sqrt();
        assert!(ratio < 0.5, "rms reduction ratio {ratio}");
    }

    #[test]
    fn jumps_on_saccade_and_ignores_single_outlier() {
        let mut f = GazeFilter::new(TemporalConfig::default());
        for i in 0..30 {
            f.update(i as f64 / 30.0, [0.2, 0.2], R);
        }
        // One wild frame: ignored.
        assert_eq!(f.update(1.0, [0.9, 0.9], R), FilterEvent::Held);
        assert_eq!(f.update(1.0 + 1.0 / 30.0, [0.2, 0.2], R), FilterEvent::Updated);
        let (x, _) = f.estimate().unwrap();
        assert!((x[0] - 0.2).abs() < 0.01);
        // Real step: held one frame, then jumps.
        assert_eq!(f.update(1.1, [0.8, 0.3], R), FilterEvent::Held);
        assert_eq!(f.update(1.1 + 1.0 / 30.0, [0.805, 0.3], R), FilterEvent::Jumped);
        let (x, _) = f.estimate().unwrap();
        assert!((x[0] - 0.805).abs() < 1e-9);
    }

    #[test]
    fn time_step_awareness() {
        // Same measurements at 60 Hz vs 15 Hz: after the same wall time the covariance
        // grows with elapsed time during prediction.
        let mut f = GazeFilter::new(TemporalConfig::default());
        f.update(0.0, [0.5, 0.5], R);
        let p0 = f.estimate().unwrap().1[0][0];
        let p1 = f.predict(1.0).unwrap().1[0][0];
        let q = f64::from(TemporalConfig::default().process_noise).powi(2);
        assert!((p1 - p0 - q).abs() < 1e-12);
        // Stronger smoothing → lower process noise.
        assert!(TemporalConfig::with_smoothing(0.9).process_noise < TemporalConfig::with_smoothing(0.1).process_noise);
    }
}
