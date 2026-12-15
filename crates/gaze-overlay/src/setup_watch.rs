//! Watching whether the camera moved since the calibration in use.
//!
//! The landmark tracker compares what the camera sees now with the set-up signature saved
//! with the calibration about once a second ([`gaze_landmarks::SetupMatch`]). One verdict is
//! never enough: a person walking behind the desk, a light switched on or a hand in front of
//! the lens all look like a different set-up for a moment. [`SetupWatch`] turns the stream of
//! verdicts into at most one banner per change: "different" must hold for
//! [`SUSTAIN_SECONDS`] in a row, and the banner can only come again after "same" has held as
//! long. "Unsure" is only logged.

use gaze_landmarks::{SetupMatch, SetupVerdict};

use crate::landmark_pool::describe_setup;

/// Seconds a verdict must hold before it counts (the tracker refreshes it about once a
/// second, so about five agreeing checks).
pub const SUSTAIN_SECONDS: f64 = 5.0;

/// What [`SetupWatch::update`] asks of the caller.
#[derive(Debug, Clone, PartialEq)]
pub enum SetupEvent {
    /// Show the "camera moved" banner (and log the line).
    Warn(String),
    /// Only log the line.
    Log(String),
}

/// State of the watch; see the module docs.
#[derive(Debug, Clone, Default)]
pub struct SetupWatch {
    /// Start of the current run of "different" verdicts.
    different_since: Option<f64>,
    /// Start of the current run of "same" verdicts after a warning.
    same_since: Option<f64>,
    /// The banner was shown for the current change.
    warned: bool,
    /// The last verdict logged (only changes are logged).
    logged: Option<SetupVerdict>,
}

impl SetupWatch {
    /// A watch with nothing seen.
    pub fn new() -> Self {
        Self::default()
    }

    /// A new calibration (or none): the comparison starts over, the banner may come again.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The verdict at `now` (seconds). `None` (no calibration in use, a calibration running,
    /// no signature on one side) interrupts any run of verdicts.
    pub fn update(&mut self, now: f64, m: Option<&SetupMatch>) -> Option<SetupEvent> {
        let Some(m) = m else {
            self.different_since = None;
            self.same_since = None;
            return None;
        };
        let changed = self.logged != Some(m.verdict);
        match m.verdict {
            SetupVerdict::Different => {
                self.same_since = None;
                let since = *self.different_since.get_or_insert(now);
                if !self.warned && now - since >= SUSTAIN_SECONDS {
                    self.warned = true;
                    self.logged = Some(m.verdict);
                    return Some(SetupEvent::Warn(format!(
                        "camera view differs from the calibration's for {:.0} s: {}; the camera has probably moved",
                        now - since,
                        describe_setup(Some(m))
                    )));
                }
                // Logged once it has held; a moment of "different" is not worth a line.
                None
            }
            SetupVerdict::Same => {
                self.different_since = None;
                if self.warned {
                    let since = *self.same_since.get_or_insert(now);
                    if now - since >= SUSTAIN_SECONDS {
                        self.warned = false;
                        self.same_since = None;
                        self.logged = Some(m.verdict);
                        return Some(SetupEvent::Log(format!("camera view matches the calibration's again: {}", describe_setup(Some(m)))));
                    }
                    return None;
                }
                if changed {
                    self.logged = Some(m.verdict);
                    return Some(SetupEvent::Log(format!("camera view matches the calibration's: {}", describe_setup(Some(m)))));
                }
                None
            }
            SetupVerdict::Unsure => {
                self.different_since = None;
                self.same_since = None;
                if changed {
                    self.logged = Some(m.verdict);
                    return Some(SetupEvent::Log(format!("camera view against the calibration's: not sure ({})", describe_setup(Some(m)))));
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict(v: SetupVerdict) -> SetupMatch {
        SetupMatch { verdict: v, background: Some(0.5), cells: 40, shift: [0.0, 0.0], pose_distance: 0.5 }
    }

    /// Feeds one verdict a second from `start`; returns the events with their times.
    fn feed(w: &mut SetupWatch, start: f64, verdicts: &[Option<SetupVerdict>]) -> Vec<(f64, SetupEvent)> {
        let mut out = Vec::new();
        for (i, v) in verdicts.iter().enumerate() {
            let t = start + i as f64;
            let m = v.map(verdict);
            if let Some(e) = w.update(t, m.as_ref()) {
                out.push((t, e));
            }
        }
        out
    }

    use SetupVerdict::{Different as D, Same as S, Unsure as U};

    #[test]
    fn a_moment_of_difference_is_not_a_move() {
        let mut w = SetupWatch::new();
        // Four seconds of "different" (someone behind the desk), then "same": no banner.
        let ev = feed(&mut w, 0.0, &[Some(S), Some(D), Some(D), Some(D), Some(D), Some(S), Some(D), Some(D)]);
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(matches!(&ev[0], (0.0, SetupEvent::Log(l)) if l.contains("matches")));
        // Unsure interrupts a run of "different" and is only logged (once per change).
        let mut w = SetupWatch::new();
        let ev = feed(&mut w, 0.0, &[Some(D), Some(D), Some(D), Some(U), Some(U), Some(D), Some(D), Some(D), Some(D)]);
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(matches!(&ev[0], (3.0, SetupEvent::Log(l)) if l.contains("not sure")));
        // So does "no verdict" (a calibration running, no calibration).
        let mut w = SetupWatch::new();
        let ev = feed(&mut w, 0.0, &[Some(D), Some(D), Some(D), Some(D), None, Some(D), Some(D), Some(D), Some(D)]);
        assert!(ev.is_empty(), "{ev:?}");
    }

    #[test]
    fn a_sustained_difference_warns_once_per_change() {
        let mut w = SetupWatch::new();
        let mut verdicts = vec![Some(D); 20];
        let ev = feed(&mut w, 100.0, &verdicts);
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(matches!(&ev[0], (105.0, SetupEvent::Warn(l)) if l.contains("probably moved")), "{ev:?}");
        // A short "same" (the camera nudged back for a moment) does not re-arm it.
        verdicts = [vec![Some(S); 3], vec![Some(D); 10]].concat();
        assert!(feed(&mut w, 200.0, &verdicts).is_empty());
        // Five seconds of "same" do: the next sustained change warns again.
        verdicts = [vec![Some(S); 6], vec![Some(D); 6]].concat();
        let ev = feed(&mut w, 300.0, &verdicts);
        assert_eq!(ev.len(), 2, "{ev:?}");
        assert!(matches!(&ev[0], (305.0, SetupEvent::Log(l)) if l.contains("again")));
        assert!(matches!(&ev[1], (311.0, SetupEvent::Warn(_))));
        // A new calibration starts over.
        w.reset();
        let ev = feed(&mut w, 400.0, &[Some(D); 6]);
        assert!(matches!(ev.as_slice(), [(405.0, SetupEvent::Warn(_))]), "{ev:?}");
    }
}
