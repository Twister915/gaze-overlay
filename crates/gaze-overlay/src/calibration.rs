//! Calibration flow as a pure state machine with injected time.
//!
//! ```text
//! Intro ──► Travel(0) ──► Collect(0) ──► Travel(1) ──► … ──► Collect(n-1) ──► Computing ──► Result ──► Done
//!   any phase ──cancel──► Done (cancelled)
//! ```
//!
//! The app calls [`CalibrationFlow::update`] every loop iteration and forwards the returned
//! [`CalibrationAction`]s to the backend. Phases advance by at most one step per `update`
//! call; if the app stalled (e.g. a tray menu was open), the next phase starts at the current
//! time instead of being skipped, so every target always gets its full collect window.

use crate::backend::{CalibrationGrade, CalibrationSummary};

/// Minimum time a result card with a problem or advice stays up (it has more to read).
pub const RESULT_READ_SECONDS: f64 = 7.0;

/// Phase durations in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationTimings {
    /// Instructions shown before the first target.
    pub intro: f64,
    /// Target moves / eyes settle (no samples).
    pub travel: f64,
    /// Samples collected.
    pub collect: f64,
    /// Result card.
    pub result: f64,
    /// Give up waiting for the backend's result.
    pub compute_timeout: f64,
}

impl Default for CalibrationTimings {
    fn default() -> Self {
        Self { intro: 4.0, travel: 0.8, collect: 1.0, result: 3.0, compute_timeout: 20.0 }
    }
}

impl CalibrationTimings {
    /// From the `[calibration]` config section.
    pub fn from_config(c: &crate::config::CalibrationConfig) -> Self {
        Self {
            intro: f64::from(c.intro_seconds),
            travel: f64::from(c.travel_seconds),
            collect: f64::from(c.collect_seconds),
            result: f64::from(c.result_seconds),
            compute_timeout: f64::from(c.compute_timeout_seconds),
        }
    }
}

/// Overshoot beyond which a late phase transition restarts timing from "now".
const MAX_CATCH_UP: f64 = 0.1;

/// Calibration target layout: the first is the screen centre, the rest are shuffled
/// deterministically from `seed`.
///
/// * 13 points: 3x3 grid at `margin` plus the 4 centres of the grid's quadrants.
/// * 9 points: the 3x3 grid.
/// * 5 points: centre plus the 4 corners at `margin`.
pub fn calibration_targets(points: u32, margin: f32, seed: u64) -> Vec<[f32; 2]> {
    let m = margin.clamp(0.0, 0.45);
    let lo = m;
    let hi = 1.0 - m;
    let mut rest: Vec<[f32; 2]> = Vec::new();
    match points {
        5 => {
            rest.extend([[lo, lo], [hi, lo], [lo, hi], [hi, hi]]);
        }
        9 | 13 => {
            for &y in &[lo, 0.5, hi] {
                for &x in &[lo, 0.5, hi] {
                    if (x, y) != (0.5, 0.5) {
                        rest.push([x, y]);
                    }
                }
            }
            if points == 13 {
                let a = 0.5 * (lo + 0.5);
                let b = 0.5 * (0.5 + hi);
                rest.extend([[a, a], [b, a], [a, b], [b, b]]);
            }
        }
        _ => return calibration_targets(13, margin, seed),
    }
    let mut rng = XorShift64::new(seed);
    // Fisher-Yates.
    for i in (1..rest.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        rest.swap(i, j);
    }
    let mut out = Vec::with_capacity(rest.len() + 1);
    out.push([0.5, 0.5]);
    out.extend(rest);
    out
}

/// Tiny deterministic PRNG (xorshift64*), also used by the simulated backend.
#[derive(Debug, Clone)]
pub struct XorShift64(u64);

impl XorShift64 {
    /// Seeds the generator (a zero seed is remapped).
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Standard normal (Box-Muller).
    pub fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// What the app must tell the backend.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationAction {
    /// Call `begin_target(index, pos)`.
    BeginTarget {
        /// Target index.
        index: usize,
        /// Normalized position.
        pos: [f32; 2],
    },
    /// Call `end_target(index)`.
    EndTarget {
        /// Target index.
        index: usize,
    },
    /// Call `finish_calibration()`.
    Finish,
    /// The flow is over (result card gone, or cancelled); unregister the Esc hotkey.
    Closed,
}

/// Current phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Instructions.
    Intro,
    /// Moving to target `n`.
    Travel(usize),
    /// Collecting samples for target `n`.
    Collect(usize),
    /// Waiting for the backend's result.
    Computing,
    /// Showing the result card.
    Result,
    /// Finished or cancelled.
    Done,
}

/// What to draw.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationView<'a> {
    /// Instructions; `t` is 0..1 through the intro.
    Intro {
        /// Progress through the intro, 0..1.
        t: f32,
    },
    /// A target.
    Target {
        /// Target index.
        index: usize,
        /// Number of targets.
        total: usize,
        /// Where to draw it now (interpolated during travel), normalized.
        pos: [f32; 2],
        /// True while samples are collected.
        collecting: bool,
        /// Collect progress 0..1 (0 while travelling).
        progress: f32,
        /// Travel progress 0..1 (1 while collecting).
        travel: f32,
    },
    /// Waiting for the backend.
    Computing {
        /// Seconds since computing started.
        elapsed: f32,
    },
    /// Result card.
    Result {
        /// The outcome.
        result: &'a Result<CalibrationSummary, String>,
        /// Progress through the result card, 0..1.
        t: f32,
    },
    /// Nothing to draw.
    Done,
}

/// The calibration state machine.
#[derive(Debug, Clone)]
pub struct CalibrationFlow {
    targets: Vec<[f32; 2]>,
    timings: CalibrationTimings,
    phase: Phase,
    phase_start: f64,
    result: Option<Result<CalibrationSummary, String>>,
    cancelled: bool,
}

impl CalibrationFlow {
    /// Starts a new run at time `now` (the app must have called `begin_calibration()`).
    pub fn new(targets: Vec<[f32; 2]>, timings: CalibrationTimings, now: f64) -> Self {
        assert!(!targets.is_empty(), "calibration needs at least one target");
        Self { targets, timings, phase: Phase::Intro, phase_start: now, result: None, cancelled: false }
    }

    /// Current phase.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// The targets in presentation order.
    pub fn targets(&self) -> &[[f32; 2]] {
        &self.targets
    }

    /// True once the flow has closed (result shown or cancelled).
    pub fn is_finished(&self) -> bool {
        self.phase == Phase::Done
    }

    /// True if the flow was cancelled.
    pub fn was_cancelled(&self) -> bool {
        self.cancelled
    }

    /// The backend's result, once delivered.
    pub fn result(&self) -> Option<&Result<CalibrationSummary, String>> {
        self.result.as_ref()
    }

    fn duration(&self, phase: Phase) -> f64 {
        match phase {
            Phase::Intro => self.timings.intro,
            Phase::Travel(_) => self.timings.travel,
            Phase::Collect(_) => self.timings.collect,
            Phase::Computing => self.timings.compute_timeout,
            Phase::Result => match &self.result {
                // Good news reads at a glance; problems and advice need time to read.
                Some(Ok(s)) if matches!(s.grade, CalibrationGrade::Excellent | CalibrationGrade::Good) => self.timings.result,
                Some(_) => self.timings.result.max(RESULT_READ_SECONDS),
                None => self.timings.result,
            },
            Phase::Done => f64::INFINITY,
        }
    }

    fn enter(&mut self, phase: Phase, scheduled: f64, now: f64) {
        self.phase = phase;
        self.phase_start = if now - scheduled > MAX_CATCH_UP { now } else { scheduled };
    }

    /// Advances time. Returns the backend calls to make, in order.
    pub fn update(&mut self, now: f64) -> Vec<CalibrationAction> {
        let mut actions = Vec::new();
        let end = self.phase_start + self.duration(self.phase);
        if now < end {
            return actions;
        }
        match self.phase {
            Phase::Intro => {
                self.enter(Phase::Travel(0), end, now);
            }
            Phase::Travel(i) => {
                actions.push(CalibrationAction::BeginTarget { index: i, pos: self.targets[i] });
                self.enter(Phase::Collect(i), end, now);
            }
            Phase::Collect(i) => {
                actions.push(CalibrationAction::EndTarget { index: i });
                if i + 1 < self.targets.len() {
                    self.enter(Phase::Travel(i + 1), end, now);
                } else {
                    actions.push(CalibrationAction::Finish);
                    self.enter(Phase::Computing, end, now);
                }
            }
            Phase::Computing => {
                // Timed out waiting for the backend.
                self.result = Some(Err("Calibration took too long to compute. Please try again.".to_string()));
                self.enter(Phase::Result, now, now);
            }
            Phase::Result => {
                actions.push(CalibrationAction::Closed);
                self.enter(Phase::Done, now, now);
            }
            Phase::Done => {}
        }
        actions
    }

    /// Delivers the backend's result. Ignored (returns false) unless computing.
    pub fn deliver_result(&mut self, result: Result<CalibrationSummary, String>, now: f64) -> bool {
        if self.phase != Phase::Computing {
            return false;
        }
        self.result = Some(result);
        self.enter(Phase::Result, now, now);
        true
    }

    /// The backend gave up early (e.g. the eyes were never found at the first dot): skip to
    /// the result card showing `reason`. Returns the backend calls to make (an `EndTarget` if
    /// a target is open); the app then calls `cancel_calibration()`. Only before computing.
    pub fn fail(&mut self, reason: String, now: f64) -> Vec<CalibrationAction> {
        let mut actions = Vec::new();
        match self.phase {
            Phase::Intro | Phase::Travel(_) => {}
            Phase::Collect(i) => actions.push(CalibrationAction::EndTarget { index: i }),
            Phase::Computing | Phase::Result | Phase::Done => return actions,
        }
        self.result = Some(Err(reason));
        self.enter(Phase::Result, now, now);
        actions
    }

    /// Cancels. Returns the backend calls to make *before* `cancel_calibration()` (an
    /// `EndTarget` if a target is open) followed by `Closed`. Idempotent.
    pub fn cancel(&mut self, now: f64) -> Vec<CalibrationAction> {
        let mut actions = Vec::new();
        if self.phase == Phase::Done {
            return actions;
        }
        if let Phase::Collect(i) = self.phase {
            actions.push(CalibrationAction::EndTarget { index: i });
        }
        actions.push(CalibrationAction::Closed);
        self.cancelled = true;
        self.enter(Phase::Done, now, now);
        actions
    }

    /// When the next phase transition is due (for the app's wait timeout), if timed.
    pub fn next_deadline(&self) -> Option<f64> {
        let d = self.duration(self.phase);
        d.is_finite().then_some(self.phase_start + d)
    }

    /// What to draw at `now`.
    pub fn view(&self, now: f64) -> CalibrationView<'_> {
        let elapsed = (now - self.phase_start).max(0.0);
        let frac = |d: f64| if d > 0.0 { (elapsed / d).clamp(0.0, 1.0) as f32 } else { 1.0 };
        match self.phase {
            Phase::Intro => CalibrationView::Intro { t: frac(self.timings.intro) },
            Phase::Travel(i) => {
                let t = frac(self.timings.travel);
                // Move during the first 60% of the travel phase, then settle.
                let from = if i == 0 { self.targets[0] } else { self.targets[i - 1] };
                let to = self.targets[i];
                let k = ease_in_out((t / 0.6).min(1.0));
                CalibrationView::Target {
                    index: i,
                    total: self.targets.len(),
                    pos: [from[0] + (to[0] - from[0]) * k, from[1] + (to[1] - from[1]) * k],
                    collecting: false,
                    progress: 0.0,
                    travel: t,
                }
            }
            Phase::Collect(i) => CalibrationView::Target {
                index: i,
                total: self.targets.len(),
                pos: self.targets[i],
                collecting: true,
                progress: frac(self.timings.collect),
                travel: 1.0,
            },
            Phase::Computing => CalibrationView::Computing { elapsed: elapsed as f32 },
            Phase::Result => match &self.result {
                Some(r) => CalibrationView::Result { result: r, t: frac(self.duration(Phase::Result)) },
                None => CalibrationView::Done,
            },
            Phase::Done => CalibrationView::Done,
        }
    }
}

/// Smoothstep-style easing on `[0, 1]`.
pub fn ease_in_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timings() -> CalibrationTimings {
        // Exactly representable durations so phase boundaries are exact in f64.
        CalibrationTimings { intro: 2.0, travel: 0.75, collect: 1.0, result: 3.0, compute_timeout: 5.0 }
    }

    fn summary() -> CalibrationSummary {
        CalibrationSummary { mean_error: 0.02, grade: CalibrationGrade::Excellent, points_used: 3, points_total: 3 }
    }

    #[test]
    fn target_layouts() {
        for (n, seed) in [(13u32, 1u64), (9, 2), (5, 3)] {
            let t = calibration_targets(n, 0.08, seed);
            assert_eq!(t.len(), n as usize);
            assert_eq!(t[0], [0.5, 0.5]);
            // All distinct and inside the margins.
            for (i, a) in t.iter().enumerate() {
                assert!(a[0] >= 0.08 && a[0] <= 0.92 && a[1] >= 0.08 && a[1] <= 0.92, "{a:?}");
                for b in &t[i + 1..] {
                    assert!(a != b, "duplicate {a:?}");
                }
            }
        }
        let t13 = calibration_targets(13, 0.08, 7);
        assert!(t13.contains(&[0.08, 0.08]) && t13.contains(&[0.92, 0.92]));
        let near = |p: [f32; 2]| t13.iter().any(|q| (q[0] - p[0]).abs() < 1e-5 && (q[1] - p[1]).abs() < 1e-5);
        assert!(near([0.29, 0.29]) && near([0.71, 0.29]) && near([0.29, 0.71]) && near([0.71, 0.71]));
        // Unsupported counts fall back to 13.
        assert_eq!(calibration_targets(4, 0.08, 1).len(), 13);
    }

    #[test]
    fn shuffle_is_deterministic_per_seed() {
        assert_eq!(calibration_targets(13, 0.08, 42), calibration_targets(13, 0.08, 42));
        let a = calibration_targets(13, 0.08, 1);
        let differs = (2..50).any(|s| calibration_targets(13, 0.08, s) != a);
        assert!(differs);
        // Same set regardless of seed.
        let mut x = calibration_targets(13, 0.08, 1);
        let mut y = calibration_targets(13, 0.08, 99);
        let key = |p: &[f32; 2]| ((p[1] * 1000.0) as i32, (p[0] * 1000.0) as i32);
        x.sort_by_key(key);
        y.sort_by_key(key);
        assert_eq!(x, y);
    }

    #[test]
    fn full_sequence_with_exact_timing() {
        let targets = vec![[0.5, 0.5], [0.1, 0.1], [0.9, 0.9]];
        let tm = timings();
        let mut f = CalibrationFlow::new(targets.clone(), tm, 100.0);
        let mut log = Vec::new();
        let dt = 0.01;
        let mut t = 100.0;
        let mut begin_times = Vec::new();
        let mut end_times = Vec::new();
        while t < 120.0 && !f.is_finished() {
            for a in f.update(t) {
                match &a {
                    CalibrationAction::BeginTarget { .. } => begin_times.push(t),
                    CalibrationAction::EndTarget { .. } => end_times.push(t),
                    _ => {}
                }
                log.push(a);
            }
            if f.phase() == Phase::Computing && t > 100.0 + 2.0 + 3.0 * 1.75 + 0.5 {
                assert!(f.deliver_result(Ok(summary()), t));
            }
            t += dt;
        }
        assert_eq!(
            log,
            vec![
                CalibrationAction::BeginTarget { index: 0, pos: targets[0] },
                CalibrationAction::EndTarget { index: 0 },
                CalibrationAction::BeginTarget { index: 1, pos: targets[1] },
                CalibrationAction::EndTarget { index: 1 },
                CalibrationAction::BeginTarget { index: 2, pos: targets[2] },
                CalibrationAction::EndTarget { index: 2 },
                CalibrationAction::Finish,
                CalibrationAction::Closed,
            ]
        );
        // First target opens after intro + travel; collect windows are 1.0 s; targets 1.75 s apart.
        assert!((begin_times[0] - 102.75).abs() < 0.02, "{begin_times:?}");
        for i in 0..3 {
            assert!((end_times[i] - begin_times[i] - 1.0).abs() < 0.02);
            if i > 0 {
                assert!((begin_times[i] - begin_times[i - 1] - 1.75).abs() < 0.02);
            }
        }
        assert!(!f.was_cancelled());
        assert_eq!(f.result(), Some(&Ok(summary())));
    }

    #[test]
    fn views_during_sequence() {
        let targets = vec![[0.5, 0.5], [0.1, 0.9]];
        let mut f = CalibrationFlow::new(targets, timings(), 0.0);
        assert!(matches!(f.view(1.0), CalibrationView::Intro { t } if (t - 0.5).abs() < 1e-6));
        f.update(2.0); // -> Travel(0)
        match f.view(2.4) {
            CalibrationView::Target { index: 0, collecting: false, pos, total: 2, .. } => assert_eq!(pos, [0.5, 0.5]),
            v => panic!("{v:?}"),
        }
        f.update(2.75); // -> Collect(0)
        match f.view(3.25) {
            CalibrationView::Target { collecting: true, progress, .. } => assert!((progress - 0.5).abs() < 1e-6),
            v => panic!("{v:?}"),
        }
        f.update(3.75); // -> Travel(1)
        // Halfway through the movement part of travel the target is between the two points.
        match f.view(3.75 + 0.225) {
            CalibrationView::Target { index: 1, pos, .. } => {
                assert!(pos[0] < 0.5 && pos[0] > 0.1 && pos[1] > 0.5 && pos[1] < 0.9, "{pos:?}");
            }
            v => panic!("{v:?}"),
        }
        // After 60% of travel it has arrived.
        match f.view(3.75 + 0.5) {
            CalibrationView::Target { pos, .. } => {
                assert!((pos[0] - 0.1).abs() < 1e-5 && (pos[1] - 0.9).abs() < 1e-5, "{pos:?}");
            }
            v => panic!("{v:?}"),
        }
        assert_eq!(f.next_deadline(), Some(3.75 + 0.75));
    }

    #[test]
    fn cancel_while_collecting_ends_target_first() {
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5], [0.2, 0.2]], timings(), 0.0);
        f.update(2.0);
        let a = f.update(2.75);
        assert_eq!(a, vec![CalibrationAction::BeginTarget { index: 0, pos: [0.5, 0.5] }]);
        let c = f.cancel(3.0);
        assert_eq!(c, vec![CalibrationAction::EndTarget { index: 0 }, CalibrationAction::Closed]);
        assert!(f.is_finished() && f.was_cancelled());
        assert!(f.cancel(3.1).is_empty());
        assert!(f.update(100.0).is_empty());
        assert_eq!(f.view(3.0), CalibrationView::Done);
    }

    #[test]
    fn cancel_during_intro_and_computing() {
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5]], timings(), 0.0);
        assert_eq!(f.cancel(0.5), vec![CalibrationAction::Closed]);
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5]], timings(), 0.0);
        f.update(2.0);
        f.update(2.75);
        assert_eq!(f.update(3.75), vec![CalibrationAction::EndTarget { index: 0 }, CalibrationAction::Finish]);
        assert_eq!(f.phase(), Phase::Computing);
        assert_eq!(f.cancel(4.0), vec![CalibrationAction::Closed]);
        // A late result is ignored.
        assert!(!f.deliver_result(Ok(summary()), 4.5));
    }

    #[test]
    fn compute_timeout_produces_error_card() {
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5]], timings(), 0.0);
        f.update(2.0);
        f.update(2.75);
        f.update(3.75);
        assert!(f.update(8.0).is_empty()); // 4.25 s < 5 s timeout
        assert!(f.update(8.9).is_empty()); // timed out -> Result
        assert_eq!(f.phase(), Phase::Result);
        assert!(matches!(f.view(9.0), CalibrationView::Result { result: Err(_), .. }));
        // Problems stay up long enough to read.
        assert!(f.update(8.9 + 3.0).is_empty());
        assert_eq!(f.update(8.9 + RESULT_READ_SECONDS), vec![CalibrationAction::Closed]);
        assert!(f.is_finished() && !f.was_cancelled());
    }

    #[test]
    fn early_failure_skips_to_the_result_card() {
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5], [0.2, 0.2]], timings(), 0.0);
        f.update(2.0);
        f.update(2.75); // collecting target 0
        let a = f.fail("no eyes".into(), 3.0);
        assert_eq!(a, vec![CalibrationAction::EndTarget { index: 0 }]);
        assert_eq!(f.phase(), Phase::Result);
        assert_eq!(f.result(), Some(&Err("no eyes".to_string())));
        assert!(!f.deliver_result(Ok(summary()), 3.1), "late results are ignored");
        assert!(f.fail("again".into(), 3.2).is_empty());
        assert_eq!(f.next_deadline(), Some(3.0 + RESULT_READ_SECONDS));
        assert_eq!(f.update(3.0 + RESULT_READ_SECONDS), vec![CalibrationAction::Closed]);
        // During the intro nothing is open.
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5]], timings(), 0.0);
        assert!(f.fail("x".into(), 1.0).is_empty());
        assert_eq!(f.phase(), Phase::Result);
    }

    #[test]
    fn good_results_close_quickly_and_poor_ones_stay() {
        for (grade, secs) in [(CalibrationGrade::Good, 3.0), (CalibrationGrade::Poor, RESULT_READ_SECONDS)] {
            let mut f = CalibrationFlow::new(vec![[0.5, 0.5]], timings(), 0.0);
            f.update(2.0);
            f.update(2.75);
            f.update(3.75);
            assert!(f.deliver_result(Ok(CalibrationSummary { grade, ..summary() }), 4.0));
            assert_eq!(f.next_deadline(), Some(4.0 + secs));
        }
    }

    #[test]
    fn stall_does_not_skip_collect_windows() {
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5], [0.2, 0.2]], timings(), 0.0);
        // App stalls for 10 s during the intro: only one step per update, and the travel phase
        // restarts from "now".
        assert!(f.update(10.0).is_empty());
        assert_eq!(f.phase(), Phase::Travel(0));
        assert!(f.update(10.5).is_empty());
        assert_eq!(f.update(10.8).len(), 1);
        assert_eq!(f.phase(), Phase::Collect(0));
        // Stall during collect: the target ends late but is not skipped, next travel starts now.
        let a = f.update(30.0);
        assert_eq!(a, vec![CalibrationAction::EndTarget { index: 0 }]);
        assert_eq!(f.phase(), Phase::Travel(1));
        assert!(f.update(30.5).is_empty());
    }

    #[test]
    fn rng_is_reasonable() {
        let mut r = XorShift64::new(0);
        let n = 20000;
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        for _ in 0..n {
            let g = f64::from(r.next_gaussian());
            sum += g;
            sum2 += g * g;
        }
        let mean = sum / f64::from(n);
        let var = sum2 / f64::from(n) - mean * mean;
        assert!(mean.abs() < 0.05, "{mean}");
        assert!((var - 1.0).abs() < 0.1, "{var}");
        let u = r.next_f32();
        assert!((0.0..1.0).contains(&u));
    }

    #[test]
    fn ease_endpoints() {
        assert_eq!(ease_in_out(0.0), 0.0);
        assert_eq!(ease_in_out(1.0), 1.0);
        assert_eq!(ease_in_out(0.5), 0.5);
        assert_eq!(ease_in_out(2.0), 1.0);
    }
}
