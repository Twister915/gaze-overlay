//! Mapping tracker state to [`BackendStatus`], and debouncing it so a blink or a single bad
//! frame does not flash "No face in view" in the tray and banners.

use gaze_core::TrackingState;

use crate::backend::BackendStatus;

/// How long a raw face-level status must persist before it is shown, by the status it would
/// change to. Camera-level statuses (Starting, Paused, NoCamera, Error) are shown at once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebounceTimes {
    /// Before showing "No face in view" (losing the face).
    pub lose: f64,
    /// Before showing Tracking / Needs calibration (gaining the face).
    pub gain: f64,
}

impl Default for DebounceTimes {
    fn default() -> Self {
        Self { lose: 1.0, gain: 0.3 }
    }
}

/// Raw (per-frame) status from the tracker state. `calibrated` = a calibration is active, or
/// a calibration run is in progress (so the tray says "Tracking", not "Needs calibration",
/// while the dots are shown).
pub fn raw_status(state: TrackingState, calibrated: bool) -> BackendStatus {
    match state {
        TrackingState::NoFace => BackendStatus::NoFace,
        TrackingState::Tracking | TrackingState::Coasting if calibrated => BackendStatus::Tracking,
        TrackingState::Tracking | TrackingState::Coasting => BackendStatus::NeedsCalibration,
        // The saved head reference can't be matched to the face in view (other person,
        // glasses, very different light): only a new calibration fixes it.
        TrackingState::ReferenceNotFound => BackendStatus::NeedsCalibration,
    }
}

fn is_camera_level(s: &BackendStatus) -> bool {
    matches!(s, BackendStatus::Starting | BackendStatus::Paused | BackendStatus::NoCamera(_) | BackendStatus::Error(_))
}

/// Holds the shown status; a new raw status replaces it only after persisting for the
/// configured time.
#[derive(Debug, Clone)]
pub struct StatusDebouncer {
    times: DebounceTimes,
    shown: BackendStatus,
    candidate: Option<(BackendStatus, f64)>,
}

impl StatusDebouncer {
    /// Starts showing `initial`.
    pub fn new(initial: BackendStatus, times: DebounceTimes) -> Self {
        Self { times, shown: initial, candidate: None }
    }

    /// The status currently shown.
    pub fn shown(&self) -> &BackendStatus {
        &self.shown
    }

    /// Feeds the raw status at time `now`. Returns the new shown status when it changed.
    pub fn update(&mut self, raw: BackendStatus, now: f64) -> Option<BackendStatus> {
        if raw == self.shown {
            self.candidate = None;
            return None;
        }
        if is_camera_level(&raw) {
            self.candidate = None;
            self.shown = raw.clone();
            return Some(raw);
        }
        let hold = if raw == BackendStatus::NoFace { self.times.lose } else { self.times.gain };
        let since = match &self.candidate {
            Some((c, t)) if *c == raw => *t,
            _ => {
                self.candidate = Some((raw.clone(), now));
                now
            }
        };
        if now - since >= hold {
            self.candidate = None;
            self.shown = raw.clone();
            Some(raw)
        } else {
            None
        }
    }

    /// When the pending candidate would be shown if it persists (for wake-up scheduling).
    pub fn pending_deadline(&self) -> Option<f64> {
        self.candidate.as_ref().map(|(c, t)| t + if *c == BackendStatus::NoFace { self.times.lose } else { self.times.gain })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BackendStatus::*;

    #[test]
    fn mapping() {
        assert_eq!(raw_status(TrackingState::NoFace, true), NoFace);
        assert_eq!(raw_status(TrackingState::Tracking, true), Tracking);
        assert_eq!(raw_status(TrackingState::Coasting, true), Tracking);
        assert_eq!(raw_status(TrackingState::Tracking, false), NeedsCalibration);
        assert_eq!(raw_status(TrackingState::ReferenceNotFound, true), NeedsCalibration);
    }

    #[test]
    fn blips_are_ignored_and_persistent_changes_shown() {
        let mut d = StatusDebouncer::new(Starting, DebounceTimes::default());
        // Camera opened, first frames have no face yet, then tracking within 0.2 s: the
        // "No face" phase never shows.
        assert_eq!(d.update(NoFace, 0.0), None);
        assert_eq!(d.update(NoFace, 0.2), None);
        assert_eq!(d.update(Tracking, 0.25), None);
        assert_eq!(d.pending_deadline(), Some(0.55));
        assert_eq!(d.update(Tracking, 0.56), Some(Tracking));
        assert_eq!(d.pending_deadline(), None);
        // A half-second loss (blink, head turn) is not shown.
        for k in 0..15 {
            assert_eq!(d.update(NoFace, 1.0 + f64::from(k) / 30.0), None);
        }
        assert_eq!(d.update(Tracking, 1.5), None);
        assert_eq!(d.shown(), &Tracking);
        // A real loss is shown after a second.
        assert_eq!(d.update(NoFace, 2.0), None);
        assert_eq!(d.update(NoFace, 2.9), None);
        assert_eq!(d.update(NoFace, 3.0), Some(NoFace));
        // Interleaved different candidates restart the hold.
        assert_eq!(d.update(NeedsCalibration, 4.0), None);
        assert_eq!(d.update(Tracking, 4.2), None);
        assert_eq!(d.update(Tracking, 4.4), None);
        assert_eq!(d.update(Tracking, 4.51), Some(Tracking));
    }

    #[test]
    fn camera_problems_show_immediately() {
        let mut d = StatusDebouncer::new(Tracking, DebounceTimes::default());
        let e = NoCamera("Camera disconnected. Retrying…".into());
        assert_eq!(d.update(e.clone(), 10.0), Some(e.clone()));
        assert_eq!(d.update(e, 10.1), None);
        assert_eq!(d.update(Paused, 11.0), Some(Paused));
        assert_eq!(d.update(Error("x".into()), 11.0), Some(Error("x".into())));
        assert_eq!(d.update(Starting, 11.0), Some(Starting));
    }
}
