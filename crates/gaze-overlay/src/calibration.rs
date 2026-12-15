//! Calibration flow as a pure state machine with injected time.
//!
//! ```text
//! Intro ──► Travel(0) ──► Collect(0) ──► Travel(1) ──► … ──► Collect(n-1) ──► Computing ──► Result ──► Done
//!   any phase ──cancel──► Done (cancelled)
//! ```
//!
//! With a reference wait ([`CalibrationFlow::with_reference_wait`]) the first dot does not
//! collect until the backend has its head reference:
//!
//! ```text
//! Travel(0) ──StartReference──► WaitReference ──reference_ready()──► Travel(0) ──► Collect(0) …
//!                                    │ timeout: Result (no eyes) + CancelBackend
//!                                    │ timeout, persistent run: Collect(0) anyway
//! ```
//!
//! With a head-movement step ([`CalibrationFlow::with_head_movement`]) the run ends with the
//! dot back at the centre, where the user keeps looking while moving the head:
//!
//! ```text
//! … Collect(n-1) ──► HeadTravel ──BeginHeadMovement──► HeadMove ──EndHeadMovement, Finish──► Computing …
//! ```
//!
//! A quick re-centre ([`CalibrationFlow::touch_up`]) is the same machine with three dots, a
//! short intro, no reference wait and no head-movement step.
//!
//! The app calls [`CalibrationFlow::update`] every loop iteration and forwards the returned
//! [`CalibrationAction`]s to the backend. Phases advance by at most one step per `update`
//! call; if the app stalled (e.g. a tray menu was open), the next phase starts at the current
//! time instead of being skipped, so every target always gets its full collect window.

use crate::backend::{CalibrationGrade, CalibrationStage, CalibrationSummary};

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
    /// Give up waiting for the head reference at the first dot.
    pub reference_timeout: f64,
}

impl Default for CalibrationTimings {
    fn default() -> Self {
        Self { intro: 4.0, travel: 0.8, collect: 1.0, result: 3.0, compute_timeout: 20.0, reference_timeout: 10.0 }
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
            reference_timeout: f64::from(c.reference_timeout_seconds),
        }
    }
}

/// Overshoot beyond which a late phase transition restarts timing from "now".
const MAX_CATCH_UP: f64 = 0.1;

/// Where the head-movement step's dot is.
pub const HEAD_MOVEMENT_POS: [f32; 2] = [0.5, 0.5];

/// Seconds of instructions before a quick re-centre's first dot.
pub const TOUCH_UP_INTRO_SECONDS: f64 = 2.0;

/// Shortest time a quick re-centre's result card stays up.
pub const TOUCH_UP_RESULT_SECONDS: f64 = 5.0;

/// Distance of a quick re-centre's corner dots from the screen edges (normalized).
pub const TOUCH_UP_INSET: f32 = 0.2;

/// A quick re-centre's dots: the centre, then the top-left and bottom-right corners inset by
/// [`TOUCH_UP_INSET`] (opposite corners, so a scale error shows as well as an offset).
pub fn touch_up_targets() -> Vec<[f32; 2]> {
    let (lo, hi) = (TOUCH_UP_INSET, 1.0 - TOUCH_UP_INSET);
    vec![[0.5, 0.5], [lo, lo], [hi, hi]]
}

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
    /// Call `begin_head_movement(index, pos)`.
    BeginHeadMovement {
        /// Dot index (one past the last target).
        index: usize,
        /// Normalized position.
        pos: [f32; 2],
    },
    /// Call `end_head_movement()`.
    EndHeadMovement,
    /// Call `finish_calibration()`.
    Finish,
    /// Call `begin_reference()`; if it returns `false`, call
    /// [`CalibrationFlow::reference_ready`] at once (the backend has nothing to wait for).
    StartReference,
    /// The flow gave up (no head reference in time): call `cancel_calibration()`. The result
    /// card is showing the reason.
    CancelBackend,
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
    /// The first target waits for the backend's head reference.
    WaitReference,
    /// Collecting samples for target `n`.
    Collect(usize),
    /// The dot returns to the centre for the head-movement step.
    HeadTravel,
    /// The head-movement step.
    HeadMove,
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
        /// A quick re-centre rather than a calibration.
        touch_up: bool,
        /// The run ends with the head-movement step.
        head_movement: bool,
    },
    /// The head-movement step's dot.
    HeadMovement {
        /// Where to draw it now (interpolated while it returns to the centre), normalized.
        pos: [f32; 2],
        /// Return progress 0..1 (1 during the step).
        travel: f32,
        /// Progress through the step 0..1 (0 while returning).
        progress: f32,
        /// Seconds left in the step.
        remaining: f32,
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
        /// True while the dot waits for the head reference (nothing is collected).
        waiting: bool,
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
        /// The result of a quick re-centre.
        touch_up: bool,
    },
    /// Nothing to draw.
    Done,
}

/// How the first dot waits for the backend's head reference.
#[derive(Debug, Clone, PartialEq)]
struct ReferenceWait {
    /// Shown when the reference does not arrive in time.
    timeout_message: String,
    /// Never give up: collect anyway after the timeout (raw recording runs).
    persistent: bool,
    /// The backend reported the reference (or has none to wait for).
    ready: bool,
    /// The wait timed out in a persistent run.
    gave_up: bool,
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
    wait: Option<ReferenceWait>,
    /// Seconds of the head-movement step (0 = none).
    head_movement: f64,
    /// A quick re-centre.
    touch_up: bool,
}

impl CalibrationFlow {
    /// Starts a new run at time `now` (the app must have called `begin_calibration()`).
    pub fn new(targets: Vec<[f32; 2]>, timings: CalibrationTimings, now: f64) -> Self {
        assert!(!targets.is_empty(), "calibration needs at least one target");
        Self {
            targets,
            timings,
            phase: Phase::Intro,
            phase_start: now,
            result: None,
            cancelled: false,
            wait: None,
            head_movement: 0.0,
            touch_up: false,
        }
    }

    /// Starts a quick re-centre at `now` (the app must have called `begin_touch_up()`): the
    /// [`touch_up_targets`], a [`TOUCH_UP_INTRO_SECONDS`] intro, `timings`' travel and collect
    /// times.
    pub fn touch_up(timings: CalibrationTimings, now: f64) -> Self {
        let timings = CalibrationTimings { intro: TOUCH_UP_INTRO_SECONDS.min(timings.intro), ..timings };
        Self { touch_up: true, ..Self::new(touch_up_targets(), timings, now) }
    }

    /// Ends the run with the head-movement step for `seconds` (0 or less: none).
    pub fn with_head_movement(mut self, seconds: f64) -> Self {
        self.head_movement = if seconds.is_finite() { seconds.max(0.0) } else { 0.0 };
        self
    }

    /// True for a quick re-centre.
    pub fn is_touch_up(&self) -> bool {
        self.touch_up
    }

    /// Makes the first dot wait for the head reference (see the module docs): when it has
    /// settled the flow emits [`CalibrationAction::StartReference`] and holds the dot until
    /// [`Self::reference_ready`]. After `timings.reference_timeout` it shows `timeout_message`
    /// and emits [`CalibrationAction::CancelBackend`], or, if `persistent`, collects anyway.
    pub fn with_reference_wait(mut self, timeout_message: String, persistent: bool) -> Self {
        self.wait = Some(ReferenceWait { timeout_message, persistent, ready: false, gave_up: false });
        self
    }

    /// The backend has the head reference. Ends a reference wait (the dot settles once more,
    /// then collects); before the wait it means nothing (the reference requested at the wait
    /// is the one that counts) and is ignored. Returns true if it ended a wait.
    pub fn reference_ready(&mut self, now: f64) -> bool {
        if self.phase != Phase::WaitReference {
            return false;
        }
        if let Some(w) = &mut self.wait {
            w.ready = true;
        }
        self.enter(Phase::Travel(0), now, now);
        true
    }

    /// True while the first dot waits for the head reference.
    pub fn is_waiting_for_reference(&self) -> bool {
        self.phase == Phase::WaitReference
    }

    /// True if a persistent run stopped waiting for a reference that never came.
    pub fn gave_up_waiting(&self) -> bool {
        self.wait.as_ref().is_some_and(|w| w.gave_up)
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
            Phase::WaitReference => self.timings.reference_timeout,
            Phase::Collect(_) => self.timings.collect,
            Phase::HeadTravel => self.timings.travel,
            Phase::HeadMove => self.head_movement,
            Phase::Computing => self.timings.compute_timeout,
            Phase::Result => match &self.result {
                // Before and after numbers take a moment to read.
                Some(Ok(s)) if s.touch_up.is_some() => self.timings.result.max(TOUCH_UP_RESULT_SECONDS),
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
            Phase::Travel(0) if self.wait.as_ref().is_some_and(|w| !w.ready && !w.gave_up) => {
                actions.push(CalibrationAction::StartReference);
                self.enter(Phase::WaitReference, end, now);
            }
            Phase::Travel(i) => {
                actions.push(CalibrationAction::BeginTarget { index: i, pos: self.targets[i] });
                self.enter(Phase::Collect(i), end, now);
            }
            Phase::WaitReference => {
                let Some(w) = &mut self.wait else { return actions };
                if w.persistent {
                    tracing::warn!("calibration: no head reference after {:.0} s; showing every dot anyway", self.timings.reference_timeout);
                    w.gave_up = true;
                    actions.push(CalibrationAction::BeginTarget { index: 0, pos: self.targets[0] });
                    self.enter(Phase::Collect(0), end, now);
                } else {
                    tracing::warn!("calibration: no head reference after {:.0} s; giving up", self.timings.reference_timeout);
                    self.result = Some(Err(w.timeout_message.clone()));
                    actions.push(CalibrationAction::CancelBackend);
                    self.enter(Phase::Result, now, now);
                }
            }
            Phase::Collect(i) => {
                actions.push(CalibrationAction::EndTarget { index: i });
                if i + 1 < self.targets.len() {
                    self.enter(Phase::Travel(i + 1), end, now);
                } else if self.head_movement > 0.0 && !self.touch_up {
                    self.enter(Phase::HeadTravel, end, now);
                } else {
                    actions.push(CalibrationAction::Finish);
                    self.enter(Phase::Computing, end, now);
                }
            }
            Phase::HeadTravel => {
                actions.push(CalibrationAction::BeginHeadMovement { index: self.targets.len(), pos: HEAD_MOVEMENT_POS });
                self.enter(Phase::HeadMove, end, now);
            }
            Phase::HeadMove => {
                actions.push(CalibrationAction::EndHeadMovement);
                actions.push(CalibrationAction::Finish);
                self.enter(Phase::Computing, end, now);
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
            Phase::Intro | Phase::Travel(_) | Phase::WaitReference | Phase::HeadTravel => {}
            Phase::Collect(i) => actions.push(CalibrationAction::EndTarget { index: i }),
            Phase::HeadMove => actions.push(CalibrationAction::EndHeadMovement),
            Phase::Computing | Phase::Result | Phase::Done => return actions,
        }
        self.result = Some(Err(reason));
        self.enter(Phase::Result, now, now);
        actions
    }

    /// Cancels. Returns the backend calls to make *before* `cancel_calibration()` (an
    /// `EndTarget` if a target is open, an `EndHeadMovement` during that step) followed by
    /// `Closed`. Idempotent.
    pub fn cancel(&mut self, now: f64) -> Vec<CalibrationAction> {
        let mut actions = Vec::new();
        if self.phase == Phase::Done {
            return actions;
        }
        match self.phase {
            Phase::Collect(i) => actions.push(CalibrationAction::EndTarget { index: i }),
            Phase::HeadMove => actions.push(CalibrationAction::EndHeadMovement),
            _ => {}
        }
        actions.push(CalibrationAction::Closed);
        self.cancelled = true;
        self.enter(Phase::Done, now, now);
        actions
    }

    /// The screen state for [`crate::backend::GazeBackend::calibration_stage`].
    pub fn stage(&self) -> CalibrationStage {
        match self.phase {
            Phase::Intro => CalibrationStage::Intro {
                targets: self.targets.clone(),
                intro_seconds: self.timings.intro,
                travel_seconds: self.timings.travel,
                collect_seconds: self.timings.collect,
                reference_timeout_seconds: self.timings.reference_timeout,
            },
            Phase::Travel(i) => CalibrationStage::Travel { index: i, pos: self.targets[i] },
            Phase::WaitReference => CalibrationStage::WaitReference { index: 0, pos: self.targets[0] },
            Phase::Collect(i) if self.touch_up => CalibrationStage::TouchUp { index: i, pos: self.targets[i] },
            Phase::Collect(i) => CalibrationStage::Collect { index: i, pos: self.targets[i] },
            Phase::HeadTravel => CalibrationStage::Travel { index: self.targets.len(), pos: HEAD_MOVEMENT_POS },
            Phase::HeadMove => CalibrationStage::Posture { index: self.targets.len(), pos: HEAD_MOVEMENT_POS },
            Phase::Computing => CalibrationStage::Computing,
            Phase::Result => CalibrationStage::Result,
            Phase::Done => CalibrationStage::Closed,
        }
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
            Phase::Intro => CalibrationView::Intro {
                t: frac(self.timings.intro),
                touch_up: self.touch_up,
                head_movement: self.head_movement > 0.0 && !self.touch_up,
            },
            Phase::HeadTravel => {
                let t = frac(self.timings.travel);
                let from = self.targets[self.targets.len() - 1];
                let to = HEAD_MOVEMENT_POS;
                let k = ease_in_out((t / 0.6).min(1.0));
                CalibrationView::HeadMovement {
                    pos: [from[0] + (to[0] - from[0]) * k, from[1] + (to[1] - from[1]) * k],
                    travel: t,
                    progress: 0.0,
                    remaining: self.head_movement as f32,
                }
            }
            Phase::HeadMove => CalibrationView::HeadMovement {
                pos: HEAD_MOVEMENT_POS,
                travel: 1.0,
                progress: frac(self.head_movement),
                remaining: (self.head_movement - elapsed).max(0.0) as f32,
            },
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
                    waiting: false,
                }
            }
            Phase::WaitReference => CalibrationView::Target {
                index: 0,
                total: self.targets.len(),
                pos: self.targets[0],
                collecting: false,
                progress: 0.0,
                travel: 1.0,
                waiting: true,
            },
            Phase::Collect(i) => CalibrationView::Target {
                index: i,
                total: self.targets.len(),
                pos: self.targets[i],
                collecting: true,
                progress: frac(self.timings.collect),
                travel: 1.0,
                waiting: false,
            },
            Phase::Computing => CalibrationView::Computing { elapsed: elapsed as f32 },
            Phase::Result => match &self.result {
                Some(r) => CalibrationView::Result { result: r, t: frac(self.duration(Phase::Result)), touch_up: self.touch_up },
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
        CalibrationTimings { intro: 2.0, travel: 0.75, collect: 1.0, result: 3.0, compute_timeout: 5.0, reference_timeout: 4.0 }
    }

    fn waiting_flow(persistent: bool) -> CalibrationFlow {
        CalibrationFlow::new(vec![[0.5, 0.5], [0.2, 0.2]], timings(), 0.0).with_reference_wait("no eyes".into(), persistent)
    }

    /// Intro (2 s) and the first travel (0.75 s): the dot settles and the wait starts at 2.75.
    fn to_wait(f: &mut CalibrationFlow) {
        assert!(f.update(2.0).is_empty());
        assert_eq!(f.phase(), Phase::Travel(0));
        assert_eq!(f.update(2.75), vec![CalibrationAction::StartReference]);
        assert!(f.is_waiting_for_reference());
    }

    #[test]
    fn reference_arriving_quickly_settles_then_collects() {
        let mut f = waiting_flow(false);
        // A stale "ready" before the wait means nothing.
        assert!(!f.reference_ready(1.0));
        to_wait(&mut f);
        match f.view(3.0) {
            CalibrationView::Target { index: 0, waiting: true, collecting: false, progress, pos, .. } => {
                assert_eq!((progress, pos), (0.0, [0.5, 0.5]));
            }
            v => panic!("{v:?}"),
        }
        assert_eq!(f.stage(), CalibrationStage::WaitReference { index: 0, pos: [0.5, 0.5] });
        assert_eq!(f.next_deadline(), Some(2.75 + 4.0));
        assert!(f.update(2.9).is_empty());
        assert!(f.reference_ready(3.0));
        // Settle once more (the dot stays put), then the normal collect window.
        assert_eq!(f.phase(), Phase::Travel(0));
        assert!(matches!(f.view(3.2), CalibrationView::Target { waiting: false, pos: [0.5, 0.5], .. }));
        assert!(f.update(3.5).is_empty());
        assert_eq!(f.update(3.75), vec![CalibrationAction::BeginTarget { index: 0, pos: [0.5, 0.5] }]);
        assert_eq!(f.update(4.75), vec![CalibrationAction::EndTarget { index: 0 }]);
        // Later dots never wait again.
        assert_eq!(f.update(5.5), vec![CalibrationAction::BeginTarget { index: 1, pos: [0.2, 0.2] }]);
        assert!(!f.reference_ready(5.6), "ignored outside the wait");
        assert_eq!(f.update(6.5), vec![CalibrationAction::EndTarget { index: 1 }, CalibrationAction::Finish]);
        assert!(!f.gave_up_waiting());
    }

    #[test]
    fn reference_arriving_late_still_collects_every_dot() {
        let mut f = waiting_flow(false);
        to_wait(&mut f);
        // The app keeps updating while waiting: nothing happens until the timeout.
        let mut t = 2.75;
        while t < 2.75 + 3.9 {
            assert!(f.update(t).is_empty(), "at {t}");
            t += 0.05;
        }
        assert!(f.reference_ready(2.75 + 3.95));
        let t0 = 2.75 + 3.95;
        assert_eq!(f.update(t0 + 0.75), vec![CalibrationAction::BeginTarget { index: 0, pos: [0.5, 0.5] }]);
        assert_eq!(f.phase(), Phase::Collect(0));
    }

    #[test]
    fn reference_never_arriving_gives_up_with_the_message() {
        let mut f = waiting_flow(false);
        to_wait(&mut f);
        assert!(f.update(6.7).is_empty());
        assert_eq!(f.update(6.75), vec![CalibrationAction::CancelBackend]);
        assert_eq!(f.phase(), Phase::Result);
        assert_eq!(f.result(), Some(&Err("no eyes".to_string())));
        assert!(!f.reference_ready(6.8), "too late");
        assert_eq!(f.update(6.75 + RESULT_READ_SECONDS), vec![CalibrationAction::Closed]);
        assert!(f.is_finished() && !f.was_cancelled());
    }

    #[test]
    fn persistent_runs_show_every_dot_without_a_reference() {
        let mut f = waiting_flow(true);
        to_wait(&mut f);
        assert_eq!(f.update(6.75), vec![CalibrationAction::BeginTarget { index: 0, pos: [0.5, 0.5] }]);
        assert!(f.gave_up_waiting());
        assert_eq!(f.update(7.75), vec![CalibrationAction::EndTarget { index: 0 }]);
        assert_eq!(f.update(8.5), vec![CalibrationAction::BeginTarget { index: 1, pos: [0.2, 0.2] }]);
        assert_eq!(f.update(9.5), vec![CalibrationAction::EndTarget { index: 1 }, CalibrationAction::Finish]);
        assert_eq!(f.phase(), Phase::Computing);
    }

    #[test]
    fn cancel_while_waiting_for_the_reference() {
        let mut f = waiting_flow(false);
        to_wait(&mut f);
        // No target is open, so there is nothing to end.
        assert_eq!(f.cancel(4.0), vec![CalibrationAction::Closed]);
        assert!(f.is_finished() && f.was_cancelled());
        assert!(!f.reference_ready(4.1));
        assert!(f.update(100.0).is_empty());
        // A backend failure while waiting goes straight to the card, nothing to end either.
        let mut f = waiting_flow(false);
        to_wait(&mut f);
        assert!(f.fail("camera lost".into(), 4.0).is_empty());
        assert_eq!(f.phase(), Phase::Result);
    }

    #[test]
    fn stages_follow_the_phases() {
        let mut f = waiting_flow(false);
        match f.stage() {
            CalibrationStage::Intro { targets, travel_seconds, reference_timeout_seconds, .. } => {
                assert_eq!((targets.len(), travel_seconds, reference_timeout_seconds), (2, 0.75, 4.0));
            }
            s => panic!("{s:?}"),
        }
        f.update(2.0);
        assert_eq!(f.stage(), CalibrationStage::Travel { index: 0, pos: [0.5, 0.5] });
        f.cancel(2.1);
        assert_eq!(f.stage(), CalibrationStage::Closed);
    }

    fn summary() -> CalibrationSummary {
        CalibrationSummary { mean_error: 0.02, grade: CalibrationGrade::Excellent, points_used: 3, points_total: 3, notes: Vec::new(), touch_up: None, run_out_error: None }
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
        assert!(matches!(f.view(1.0), CalibrationView::Intro { t, .. } if (t - 0.5).abs() < 1e-6));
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

    /// Runs `f` to the end at 10 ms steps from `t0`, delivering `Ok(summary())` when computing;
    /// returns the actions with their times and the stages seen (in order, without repeats).
    fn run_through(f: &mut CalibrationFlow, t0: f64) -> (Vec<(f64, CalibrationAction)>, Vec<CalibrationStage>) {
        let mut log = Vec::new();
        let mut stages = vec![f.stage()];
        let mut t = t0;
        while t < t0 + 200.0 && !f.is_finished() {
            for a in f.update(t) {
                log.push((t, a));
            }
            if f.phase() == Phase::Computing {
                assert!(f.deliver_result(Ok(summary()), t));
            }
            if stages.last() != Some(&f.stage()) {
                stages.push(f.stage());
            }
            t = ((t + 0.01) * 100.0).round() / 100.0;
        }
        (log, stages)
    }

    #[test]
    fn the_head_movement_step_ends_the_run() {
        let targets = vec![[0.5, 0.5], [0.1, 0.9]];
        let mut f = CalibrationFlow::new(targets.clone(), timings(), 0.0).with_head_movement(10.0);
        assert!(matches!(f.view(0.5), CalibrationView::Intro { touch_up: false, head_movement: true, .. }));
        let (log, stages) = run_through(&mut f, 0.0);
        let actions: Vec<_> = log.iter().map(|(_, a)| a.clone()).collect();
        assert_eq!(
            actions,
            vec![
                CalibrationAction::BeginTarget { index: 0, pos: targets[0] },
                CalibrationAction::EndTarget { index: 0 },
                CalibrationAction::BeginTarget { index: 1, pos: targets[1] },
                CalibrationAction::EndTarget { index: 1 },
                CalibrationAction::BeginHeadMovement { index: 2, pos: HEAD_MOVEMENT_POS },
                CalibrationAction::EndHeadMovement,
                CalibrationAction::Finish,
                CalibrationAction::Closed,
            ]
        );
        // Intro 2, two dots of 0.75 + 1, the return to the centre 0.75, then 10 s.
        let at = |a: &CalibrationAction| log.iter().find(|(_, x)| x == a).map(|(t, _)| *t).unwrap();
        assert!((at(&CalibrationAction::BeginHeadMovement { index: 2, pos: HEAD_MOVEMENT_POS }) - 6.25).abs() < 0.02);
        assert!((at(&CalibrationAction::Finish) - 16.25).abs() < 0.02);
        let labels: Vec<_> = stages.iter().map(CalibrationStage::label).collect();
        assert_eq!(labels, ["intro", "travel", "collect", "travel", "collect", "travel", "posture", "result", "closed"]);
        assert!(stages.contains(&CalibrationStage::Posture { index: 2, pos: HEAD_MOVEMENT_POS }));

        // Views: the dot returns from the last target, then shows the step's progress.
        let mut f = CalibrationFlow::new(targets, timings(), 0.0).with_head_movement(10.0);
        for t in [2.0, 2.75, 3.75, 4.5, 5.5] {
            f.update(t);
        }
        assert_eq!(f.phase(), Phase::HeadTravel);
        assert!(matches!(f.view(5.5), CalibrationView::HeadMovement { pos: [0.1, 0.9], progress: 0.0, .. }));
        assert_eq!(f.update(6.25), vec![CalibrationAction::BeginHeadMovement { index: 2, pos: HEAD_MOVEMENT_POS }]);
        match f.view(8.75) {
            CalibrationView::HeadMovement { pos, travel, progress, remaining } => {
                assert_eq!((pos, travel), (HEAD_MOVEMENT_POS, 1.0));
                assert!((progress - 0.25).abs() < 1e-6 && (remaining - 7.5).abs() < 1e-5, "{progress} {remaining}");
            }
            v => panic!("{v:?}"),
        }
        assert_eq!(f.next_deadline(), Some(16.25));
    }

    #[test]
    fn the_head_movement_step_switched_off() {
        for seconds in [0.0, -1.0, f64::NAN] {
            let mut f = CalibrationFlow::new(vec![[0.5, 0.5]], timings(), 0.0).with_head_movement(seconds);
            assert!(matches!(f.view(0.5), CalibrationView::Intro { head_movement: false, .. }));
            let (log, stages) = run_through(&mut f, 0.0);
            assert!(log.iter().all(|(_, a)| !matches!(a, CalibrationAction::BeginHeadMovement { .. } | CalibrationAction::EndHeadMovement)));
            assert!(stages.iter().all(|s| s.label() != "posture"));
            assert!((log.iter().find(|(_, a)| *a == CalibrationAction::Finish).unwrap().0 - 3.75).abs() < 0.02);
        }
    }

    #[test]
    fn cancel_and_fail_at_every_stage_of_a_run_with_the_head_movement_step() {
        // Times inside each phase of a 2-dot run with a 10 s step (see the test above).
        let cases: [(f64, Phase, Vec<CalibrationAction>); 8] = [
            (1.0, Phase::Intro, vec![]),
            (2.5, Phase::Travel(0), vec![]),
            (3.0, Phase::Collect(0), vec![CalibrationAction::EndTarget { index: 0 }]),
            (4.0, Phase::Travel(1), vec![]),
            (5.0, Phase::Collect(1), vec![CalibrationAction::EndTarget { index: 1 }]),
            (6.0, Phase::HeadTravel, vec![]),
            (10.0, Phase::HeadMove, vec![CalibrationAction::EndHeadMovement]),
            (16.5, Phase::Computing, vec![]),
        ];
        for (t, phase, open) in cases {
            let run_to = |f: &mut CalibrationFlow| {
                let mut s = 0.0;
                while s <= t {
                    f.update(s);
                    s = ((s + 0.01) * 100.0).round() / 100.0;
                }
                assert_eq!(f.phase(), phase, "at {t}");
            };
            let mut f = CalibrationFlow::new(vec![[0.5, 0.5], [0.1, 0.9]], timings(), 0.0).with_head_movement(10.0);
            run_to(&mut f);
            let mut expected = open.clone();
            expected.push(CalibrationAction::Closed);
            assert_eq!(f.cancel(t), expected, "cancel in {phase:?}");
            assert!(f.is_finished() && f.was_cancelled() && f.update(t + 100.0).is_empty());
            // A backend failure ends the same open step (nothing once computing).
            let mut f = CalibrationFlow::new(vec![[0.5, 0.5], [0.1, 0.9]], timings(), 0.0).with_head_movement(10.0);
            run_to(&mut f);
            assert_eq!(f.fail("lost".into(), t), open, "fail in {phase:?}");
            if phase != Phase::Computing {
                assert_eq!(f.phase(), Phase::Result);
            }
        }
        // On the result card: nothing open, just closed.
        let mut f = CalibrationFlow::new(vec![[0.5, 0.5]], timings(), 0.0).with_head_movement(1.0);
        for t in [2.0, 2.75, 3.75, 4.5, 5.5] {
            f.update(t);
        }
        assert!(f.deliver_result(Ok(summary()), 5.6));
        assert_eq!(f.cancel(5.7), vec![CalibrationAction::Closed]);
    }

    #[test]
    fn a_quick_recentre_shows_three_dots_and_reads_its_result() {
        // The head-movement step never applies to a quick re-centre.
        let mut f = CalibrationFlow::touch_up(timings(), 0.0).with_head_movement(10.0);
        assert!(f.is_touch_up());
        assert_eq!(f.targets(), touch_up_targets().as_slice());
        assert_eq!(touch_up_targets(), vec![[0.5, 0.5], [0.2, 0.2], [0.8, 0.8]]);
        assert!(matches!(f.view(0.1), CalibrationView::Intro { touch_up: true, head_movement: false, .. }));
        let (log, stages) = run_through(&mut f, 0.0);
        let begins: Vec<_> = log.iter().filter_map(|(t, a)| matches!(a, CalibrationAction::BeginTarget { .. }).then_some(*t)).collect();
        // A 2 s intro (the configured one is longer only for calibrations), then 1.75 s a dot.
        assert_eq!(begins.len(), 3);
        assert!((begins[0] - 2.75).abs() < 0.02, "{begins:?}");
        assert!(log.iter().all(|(_, a)| !matches!(a, CalibrationAction::BeginHeadMovement { .. } | CalibrationAction::StartReference)));
        let labels: Vec<_> = stages.iter().map(CalibrationStage::label).collect();
        assert_eq!(labels, ["intro", "travel", "touchup", "travel", "touchup", "travel", "touchup", "result", "closed"]);
        assert!(stages.contains(&CalibrationStage::TouchUp { index: 2, pos: [0.8, 0.8] }));
        // A configured intro shorter than 2 s is kept.
        let short = CalibrationFlow::touch_up(CalibrationTimings { intro: 1.0, ..timings() }, 0.0);
        assert_eq!(short.next_deadline(), Some(1.0));
        // Its result card stays long enough to read the before and after numbers.
        let mut f = CalibrationFlow::touch_up(timings(), 0.0);
        for t in [2.0, 2.75, 3.75, 4.5, 5.5, 6.25, 7.25] {
            f.update(t);
        }
        assert_eq!(f.phase(), Phase::Computing);
        let s = CalibrationSummary { touch_up: Some(crate::backend::TouchUpSummary { before: 0.15, after: 0.04, applied: true, rough: false }), ..summary() };
        assert!(f.deliver_result(Ok(s), 7.5));
        assert_eq!(f.next_deadline(), Some(7.5 + TOUCH_UP_RESULT_SECONDS));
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
