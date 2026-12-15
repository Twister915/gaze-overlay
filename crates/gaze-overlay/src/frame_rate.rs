//! What frame rate the camera actually delivers (pure; fed by the worker thread).
//!
//! Some webcams halve their rate in low light (longer exposure), whatever mode was asked for,
//! so the rate is measured, logged once after start-up and whenever it changes materially,
//! and a warning is logged when it stays below [`LOW_FPS`].
//!
//! The rate is the camera's frame-sequence span over its own clock (device timestamps), like
//! `--camera-test`: frames the tracker skipped still count, start-up frames do not.

use std::collections::VecDeque;

/// Samples before this long after the first frame are start-up (exposure settling) and ignored.
pub const WARMUP_SECONDS: f64 = 1.5;
/// Measurement window.
pub const WINDOW_SECONDS: f64 = 3.0;
/// A rate is reported once the window spans at least this much.
pub const MIN_SPAN_SECONDS: f64 = 2.5;
/// How often the rate is re-evaluated.
pub const CHECK_SECONDS: f64 = 1.0;
/// A change of more than this fraction is logged.
pub const CHANGE_FRACTION: f64 = 0.15;
/// Below this the tracker degrades; warned about when it lasts [`LOW_SECONDS`].
pub const LOW_FPS: f64 = 24.0;
/// How long the rate must stay low before the warning.
pub const LOW_SECONDS: f64 = 5.0;

/// Something worth a log line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateEvent {
    /// The first measurement after the camera started.
    First(f64),
    /// The rate moved by more than [`CHANGE_FRACTION`] since the last report.
    Changed {
        /// Last reported rate.
        from: f64,
        /// New rate.
        to: f64,
    },
    /// The rate stayed below [`LOW_FPS`] for [`LOW_SECONDS`] (once per low spell).
    Low(f64),
    /// Back at or above [`LOW_FPS`] after a [`RateEvent::Low`].
    Recovered(f64),
}

/// Measures the delivered frame rate. Call [`FrameRateMonitor::reset`] when the camera
/// (re)opens.
#[derive(Debug, Clone, Default)]
pub struct FrameRateMonitor {
    first: Option<f64>,
    window: VecDeque<(u64, f64)>,
    rate: Option<f64>,
    /// The previous check's rate: a rate counts once two checks in a row agree (so the window
    /// sliding across a change is not reported step by step).
    last_check: Option<f64>,
    reported: Option<f64>,
    next_check: f64,
    low_since: Option<f64>,
    low_warned: bool,
}

impl FrameRateMonitor {
    /// A monitor waiting for the first frame.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forgets everything (camera reopened: sequence numbers and clocks restart).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The latest measured rate, once there is one.
    pub fn rate(&self) -> Option<f64> {
        self.rate
    }

    /// Adds a frame: its camera sequence number and its time in seconds (device clock when
    /// available). Returns what to log, if anything.
    pub fn push(&mut self, sequence: u64, t: f64) -> Option<RateEvent> {
        if !t.is_finite() {
            return None;
        }
        if let Some(&(s, last)) = self.window.back()
            && (sequence <= s || t <= last || t - last > WINDOW_SECONDS)
        {
            // Restarted, out of order, or a long gap (camera paused): measure afresh, but keep
            // what was reported so a different rate afterwards is still logged as a change.
            self.window.clear();
            self.rate = None;
            self.last_check = None;
            self.next_check = t + MIN_SPAN_SECONDS;
            if t <= last || sequence <= s {
                self.first = Some(t);
            }
        }
        let first = *self.first.get_or_insert(t);
        if t - first < WARMUP_SECONDS {
            self.next_check = self.next_check.max(first + WARMUP_SECONDS + MIN_SPAN_SECONDS);
            return None;
        }
        self.window.push_back((sequence, t));
        while self.window.front().is_some_and(|&(_, t0)| t - t0 > WINDOW_SECONDS) {
            self.window.pop_front();
        }
        if t < self.next_check {
            return None;
        }
        let (&(s0, t0), &(s1, t1)) = (self.window.front()?, self.window.back()?);
        if t1 - t0 < MIN_SPAN_SECONDS || s1 <= s0 {
            return None;
        }
        self.next_check = t + CHECK_SECONDS;
        let rate = (s1 - s0) as f64 / (t1 - t0);
        self.rate = Some(rate);
        self.evaluate(rate, t)
    }

    fn evaluate(&mut self, rate: f64, t: f64) -> Option<RateEvent> {
        let low = rate < LOW_FPS * 0.97;
        if low {
            self.low_since.get_or_insert(t);
        } else {
            self.low_since = None;
        }
        let stable = self.last_check.is_some_and(|p| (rate - p).abs() <= CHANGE_FRACTION * p);
        self.last_check = Some(rate);
        if !stable {
            return None;
        }
        // A warning matters more than a change notice.
        if let Some(since) = self.low_since
            && !self.low_warned
            && t - since >= LOW_SECONDS
        {
            self.low_warned = true;
            self.reported = Some(rate);
            return Some(RateEvent::Low(rate));
        }
        if !low && self.low_warned {
            self.low_warned = false;
            self.reported = Some(rate);
            return Some(RateEvent::Recovered(rate));
        }
        match self.reported {
            None => {
                self.reported = Some(rate);
                Some(RateEvent::First(rate))
            }
            Some(from) if (rate - from).abs() > CHANGE_FRACTION * from => {
                self.reported = Some(rate);
                Some(RateEvent::Changed { from, to: rate })
            }
            Some(_) => None,
        }
    }
}

/// The log line for an event, and whether it is a warning.
pub fn describe(event: RateEvent, size: Option<[u32; 2]>) -> (String, bool) {
    let size = size.map_or_else(String::new, |[w, h]| format!(" at {w}x{h}"));
    match event {
        RateEvent::First(r) => (format!("camera delivers {r:.1} fps{size}"), false),
        RateEvent::Changed { from, to } => (format!("camera frame rate changed from {from:.1} to {to:.1} fps{size}"), false),
        RateEvent::Low(r) => (
            format!(
                "camera frame rate has stayed at {r:.1} fps{size}, below {LOW_FPS:.0}: tracking gets less smooth. Webcams often slow down in dim light; more light on your face usually brings it back to 30"
            ),
            true,
        ),
        RateEvent::Recovered(r) => (format!("camera frame rate back to {r:.1} fps{size}"), false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `secs` of frames at `fps` starting at `t0` with sequence `s0`; returns the events
    /// with their times and the next (sequence, time).
    fn run(m: &mut FrameRateMonitor, s0: u64, t0: f64, fps: f64, secs: f64) -> (Vec<(f64, RateEvent)>, u64, f64) {
        let mut events = Vec::new();
        let n = (secs * fps).round() as u64;
        for k in 0..n {
            let t = t0 + k as f64 / fps;
            if let Some(e) = m.push(s0 + k, t) {
                events.push((t, e));
            }
        }
        (events, s0 + n, t0 + n as f64 / fps)
    }

    #[test]
    fn first_report_after_warmup_and_window() {
        let mut m = FrameRateMonitor::new();
        let (ev, ..) = run(&mut m, 1, 10.0, 30.0, 6.0);
        assert_eq!(ev.len(), 1, "{ev:?}");
        let (t, RateEvent::First(r)) = ev[0] else { panic!("{ev:?}") };
        assert!((r - 30.0).abs() < 0.05, "{r}");
        // Warm-up, a window of at least MIN_SPAN, and a second check that agrees.
        assert!((t - 10.0 - WARMUP_SECONDS - MIN_SPAN_SECONDS - CHECK_SECONDS).abs() < 0.1, "{t}");
        assert!((m.rate().unwrap() - 30.0).abs() < 0.05);
        // NTSC rates and small wobbles are not changes.
        let (ev, ..) = run(&mut m, 1000, 20.0, 29.97, 5.0);
        assert!(ev.iter().all(|(_, e)| !matches!(e, RateEvent::Changed { .. } | RateEvent::Low(_))), "{ev:?}");
    }

    #[test]
    fn frames_skipped_by_the_consumer_still_count() {
        // Every third frame reaches the tracker, but the sequence numbers say 30 fps.
        let mut m = FrameRateMonitor::new();
        let mut first = None;
        for k in (0..300u64).step_by(3) {
            if let Some(RateEvent::First(r)) = m.push(k, k as f64 / 30.0) {
                first = Some(r);
            }
        }
        assert!((first.unwrap() - 30.0).abs() < 0.1, "{first:?}");
    }

    #[test]
    fn a_halved_rate_is_a_change_then_a_warning_then_recovery() {
        let mut m = FrameRateMonitor::new();
        let (ev, s, t) = run(&mut m, 0, 0.0, 30.0, 6.0);
        assert!(matches!(ev[..], [(_, RateEvent::First(_))]), "{ev:?}");
        // Dim light: 15 fps.
        let (ev, s, t) = run(&mut m, s, t, 15.0, 12.0);
        let kinds: Vec<&str> = ev.iter().map(|(_, e)| match e {
            RateEvent::First(_) => "first",
            RateEvent::Changed { .. } => "changed",
            RateEvent::Low(_) => "low",
            RateEvent::Recovered(_) => "recovered",
        }).collect();
        assert_eq!(kinds, ["changed", "low"], "{ev:?}");
        // One change line once the window has settled on the new rate (not one per step).
        let (_, RateEvent::Changed { from, to }) = ev[0] else { panic!() };
        assert!((from - 30.0).abs() < 0.1 && (to - 15.0).abs() < 0.1, "{ev:?}");
        // The warning once the low rate has lasted LOW_SECONDS (it began at t = 6).
        let (t_low, RateEvent::Low(r)) = ev[1] else { panic!() };
        assert!((r - 15.0).abs() < 0.1, "{r}");
        assert!((6.0 + LOW_SECONDS..6.0 + LOW_SECONDS + WINDOW_SECONDS + CHECK_SECONDS + 0.1).contains(&t_low), "{t_low}");
        // Light back: one recovery line, no repeated warnings.
        let (ev, ..) = run(&mut m, s, t, 30.0, 8.0);
        assert!(matches!(ev[..], [(_, RateEvent::Recovered(r))] if (r - 30.0).abs() < 2.0), "{ev:?}");
    }

    #[test]
    fn short_dips_do_not_warn() {
        let mut m = FrameRateMonitor::new();
        let (_, s, t) = run(&mut m, 0, 0.0, 30.0, 6.0);
        let (ev1, s, t) = run(&mut m, s, t, 20.0, 2.0);
        let (ev2, ..) = run(&mut m, s, t, 30.0, 6.0);
        assert!(ev1.iter().chain(&ev2).all(|(_, e)| !matches!(e, RateEvent::Low(_))), "{ev1:?} {ev2:?}");
    }

    #[test]
    fn restarts_and_bad_input() {
        let mut m = FrameRateMonitor::new();
        assert_eq!(m.push(1, f64::NAN), None);
        let (_, _, t) = run(&mut m, 100, 50.0, 30.0, 6.0);
        // The camera reopened: sequence numbers and clock restart; a new warm-up, and the same
        // rate is not reported again.
        let (ev, ..) = run(&mut m, 1, 2.0, 30.0, 6.0);
        assert!(ev.is_empty(), "{ev:?}");
        assert!(t > 2.0);
        // After reset() it is a first report again.
        m.reset();
        let (ev, ..) = run(&mut m, 1, 0.0, 25.0, 6.0);
        assert!(matches!(ev[..], [(_, RateEvent::First(r))] if (r - 25.0).abs() < 0.1), "{ev:?}");
    }

    #[test]
    fn log_lines() {
        let (s, warn) = describe(RateEvent::First(29.97), Some([1920, 1080]));
        assert_eq!((s.as_str(), warn), ("camera delivers 30.0 fps at 1920x1080", false));
        let (s, warn) = describe(RateEvent::Low(15.0), None);
        assert!(warn && s.contains("15.0 fps, below 24") && s.contains("light"), "{s}");
        assert!(describe(RateEvent::Changed { from: 30.0, to: 15.0 }, None).0.contains("from 30.0 to 15.0"));
        assert!(!describe(RateEvent::Recovered(30.0), None).1);
    }
}
