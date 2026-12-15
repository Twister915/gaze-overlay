//! User-facing text for camera and calibration problems: short, plain sentences that say what
//! to do next. Pure, so every mapping is unit-tested.

use gaze_capture::CaptureError;
use gaze_core::CalibrationError;

use crate::backend::{BackendStatus, CalibrationGrade, TouchUpSummary};
use crate::engine::{FitFailure, HeadMovementCheck, PoolOutcome};

/// Seconds between camera open attempts for problems that usually clear up by themselves
/// (camera busy, unplugged, slow to start).
pub const RETRY_FAST: f64 = 2.0;
/// Seconds between attempts for problems that need the user to change something (privacy
/// setting, wrong device name). Retrying is harmless and picks up the fix without a restart.
pub const RETRY_SLOW: f64 = 10.0;

/// Status to show for a camera open/stream error, and seconds until the next attempt.
pub fn camera_error_status(e: &CaptureError) -> (BackendStatus, f64) {
    use BackendStatus::{Error, NoCamera};
    match e {
        CaptureError::NoCamera => (NoCamera("No webcam found. Plug one in.".into()), RETRY_FAST),
        CaptureError::DeviceNotFound { .. } => (
            NoCamera("The camera set in config.toml isn't connected. Check [camera] device (--list-cameras).".into()),
            RETRY_SLOW,
        ),
        CaptureError::AccessDenied { .. } => (
            NoCamera("Windows is blocking the camera. Settings > Privacy & security > Camera: allow desktop apps.".into()),
            RETRY_SLOW,
        ),
        CaptureError::DeviceInUse { .. } => {
            (NoCamera("Camera is busy in another app (Discord, OBS?). Turn your video off there.".into()), RETRY_FAST)
        }
        CaptureError::DeviceLost { .. } | CaptureError::Stopped => (NoCamera("Camera disconnected. Retrying…".into()), RETRY_FAST),
        CaptureError::Timeout { .. } => (NoCamera("Camera isn't responding. Retrying…".into()), RETRY_FAST),
        CaptureError::UnsupportedFormat(_) => {
            (Error("This camera offers no video format the app can read (see the log).".into()), RETRY_SLOW)
        }
        CaptureError::FaceDetectionUnsupported(_) => (Error(FACE_DETECTION_MISSING.into()), 60.0),
        CaptureError::Convert(_) => (Error("Camera sent unreadable frames. Retrying…".into()), RETRY_FAST),
        CaptureError::Windows { .. } | CaptureError::Internal(_) => (Error("Camera error (details in the log). Retrying…".into()), RETRY_SLOW),
    }
}

/// Shown when Windows has no face detector (it is needed to find the face at all).
pub const FACE_DETECTION_MISSING: &str =
    "Windows face detection is missing (N edition?). Install the Media Feature Pack.";

/// Shown when the camera opened but stopped delivering frames.
pub const CAMERA_STALLED: &str = "Camera stopped sending video. Retrying…";

/// The result card's lines about pooled calibration runs: what this calibration integrated,
/// and what to do next. `calibrate_key` and `recenter_key` are the configured hotkey texts.
pub fn pool_notes(p: &PoolOutcome, calibrate_key: &str, recenter_key: &str) -> Vec<String> {
    let mut v = Vec::new();
    if p.fresh_start {
        v.push("Camera or seating looks different from earlier calibrations, so this one started fresh (1 run). The earlier runs are kept in a backup file.".to_string());
    } else if p.earlier == 0 {
        v.push("Started fresh (1 run).".to_string());
    } else {
        let s = if p.earlier == 1 { "" } else { "s" };
        v.push(format!("Added to {} earlier run{s} ({} in total).", p.earlier, p.total));
        v.push(format!(
            "Moved the camera since? Press {recenter_key} for a quick re-centre; if that is not enough, use Reset calibration in the tray menu, then press {calibrate_key}."
        ));
    }
    if p.total < 2 {
        v.push(format!("Calibrate once more ({calibrate_key}): two runs were about a quarter more accurate than one in tests, mostly up and down."));
    }
    v
}

/// The result card's line about the head-movement step, when there is advice.
pub fn head_movement_note(check: HeadMovementCheck) -> Option<&'static str> {
    match check {
        HeadMovementCheck::Enough => None,
        HeadMovementCheck::TooLittle => Some("Next time move your head more during the last step."),
        HeadMovementCheck::TooFewFrames => Some("Next time keep your eyes on the dot during the last step."),
    }
}

/// The text on the screen during the head-movement step.
pub const HEAD_MOVEMENT_PROMPT: &str = "Keep looking at the dot. Slowly turn your head, nod, lean closer and back.";

/// The text on the screen during a quick re-centre.
pub const TOUCH_UP_PROMPT: &str = "Quick re-centre: look at each dot until it moves on.";

/// A quick re-centre was asked for without a calibration in use.
pub fn touch_up_needs_calibration(calibrate_key: &str) -> String {
    format!("A quick re-centre adjusts a calibration, and there is none in use yet. Press {calibrate_key} to calibrate.")
}

/// A quick re-centre was asked for with a tracker that has none.
pub const TOUCH_UP_UNSUPPORTED: &str = "Quick re-centre works with the landmark tracker only. Recalibrate instead.";

/// The quick re-centre could not be fitted (too few usable frames on the dots).
pub fn touch_up_failed(preview_key: &str) -> String {
    format!(
        "Couldn't see your eyes well enough on the dots, so nothing was changed. Check the lighting and that your face is in view ({preview_key} shows the camera), then try again."
    )
}

/// The quick re-centre's dots asked for more than an offset (a large stretch or a flip): the
/// library refuses such a correction.
pub fn touch_up_implausible(recenter_key: &str, calibrate_key: &str) -> String {
    format!(
        "Couldn't use this re-centre, so nothing was changed. Try again ({recenter_key}), looking straight at each dot; if the camera moved, recalibrate ({calibrate_key})."
    )
}

/// Another calibration was installed while the quick re-centre's dots were shown.
pub fn touch_up_calibration_changed(recenter_key: &str) -> String {
    format!("The calibration changed during the re-centre, so nothing was changed. Try again ({recenter_key}).")
}

/// The result card's headline and lines for a quick re-centre. A rough fix (dots far off)
/// quotes no "now": the in-sample error after the correction says nothing about the rest of
/// the screen, and measured on recordings a re-centre after a camera move left about twice the
/// error of a fresh calibration.
pub fn touch_up_lines(t: &TouchUpSummary) -> (String, Vec<String>) {
    if t.applied && t.rough {
        (
            "Roughly re-centred".to_string(),
            vec![
                format!("Was off by {}. This is a rough fix: expect about twice the error of a fresh calibration.", screen_error_phrase(t.before)),
                "The correction stays until the next full calibration.".to_string(),
            ],
        )
    } else if t.applied {
        let after = screen_error_phrase(t.after);
        let after = after.strip_suffix(" of the screen").unwrap_or(&after);
        (
            "Re-centred".to_string(),
            vec![
                format!("Was off by {}; now {after}.", screen_error_phrase(t.before)),
                "The correction stays until the next full calibration.".to_string(),
            ],
        )
    } else {
        (
            "Calibration is fine".to_string(),
            vec![format!("Off by only {}, so nothing was changed.", screen_error_phrase(t.before))],
        )
    }
}

/// The extra line on a rough re-centre's card.
pub fn touch_up_recalibrate(calibrate_key: &str) -> String {
    format!("Recalibrate ({calibrate_key}) for full accuracy.")
}

/// Banner: the camera's view no longer matches the calibration's.
pub fn camera_moved(recenter_key: &str, calibrate_key: &str) -> String {
    format!("The camera looks like it has moved since calibration — run a quick re-centre ({recenter_key}) or recalibrate ({calibrate_key})")
}

/// Banner: the iPhone stands at another angle than at its calibration (from gravity).
pub fn phone_moved(degrees: f32, calibrate_key: &str) -> String {
    format!("The iPhone has been turned or tilted by about {degrees:.0}° since it was calibrated — put it back as it was, or recalibrate ({calibrate_key})")
}

/// Shown after "Reset calibration".
pub fn calibration_reset(calibrate_key: &str) -> String {
    format!("Calibration reset: earlier calibrations forgotten. Press {calibrate_key} to calibrate.")
}

/// Shown while the landmark tracker's model keeps failing on every frame.
pub const LANDMARK_MODEL_FAILING: &str =
    "The eye tracker's face model keeps failing (see the log). Restart the app, or set engine = \"classical\" in the config.";

/// Shown when the tracking thread died.
pub const TRACKING_CRASHED: &str = "Tracking stopped after an internal error (see the log). Restart the app.";

/// The calibration could not even start: no head reference by the end of the first dot.
pub fn no_eyes(preview_key: &str) -> String {
    format!("Couldn't find your eyes — check lighting and that your face is in view; {preview_key} shows the camera")
}

/// What went wrong with a gaze-core calibration fit, phrased for the user (see
/// [`fit_failure_text`]).
pub fn calibration_error_text(e: &CalibrationError, shown: usize) -> String {
    fit_failure_text(&FitFailure::from(e), shown, "")
}

/// What went wrong with a calibration fit (either tracker), phrased for the user, with what to
/// do next. `shown` is the number of dots that were displayed; `preview_key` the hotkey text for
/// [`no_eyes`].
pub fn fit_failure_text(e: &FitFailure, shown: usize, preview_key: &str) -> String {
    match e {
        FitFailure::NoSamples => no_eyes(preview_key),
        FitFailure::TooFewTargets { usable, required } => format!(
            "Only {usable} of {shown} dots gave usable eye data (need {required}). \
             Add light on your face, keep it in view, follow each dot, then try again."
        ),
        FitFailure::TooInaccurate { mean_error, .. } => {
            format!("Too inaccurate to use (off by {}). {}", screen_error_phrase(*mean_error), ADVICE)
        }
        FitFailure::Degenerate => {
            "Your eye position barely changed between dots. Follow each dot with your eyes, then try again.".into()
        }
        FitFailure::ReferenceMismatch => "Tracking was reset during calibration. Please try again.".into(),
    }
}

/// Practical advice for a poor calibration.
pub const ADVICE: &str = "Light your face from the front, sit closer, put the camera at eye level, avoid glare on glasses.";

/// A mean error (normalized screen units) as a complete phrase that reads naturally after
/// "off by" or "Typical error:": `"about 1/25 of the screen"`, `"less than 1/100 of the
/// screen"`, `"about half the screen"`, `"more than half the screen"`.
pub fn screen_error_phrase(err: f32) -> String {
    if err.is_nan() {
        return "an unknown amount".to_string();
    }
    if err <= 0.01 {
        return "less than 1/100 of the screen".to_string();
    }
    if err > 0.6 {
        return "more than half the screen".to_string();
    }
    let n = (1.0 / err).round().max(2.0) as u32;
    if n == 2 {
        // 0.4 .. 0.6.
        return "about half the screen".to_string();
    }
    format!("about 1/{n} of the screen")
}

/// One plain-language line about what a grade means for the heatmap.
pub fn grade_meaning(grade: CalibrationGrade) -> &'static str {
    match grade {
        CalibrationGrade::Excellent => "As good as webcam tracking gets.",
        CalibrationGrade::Good => "The heatmap will follow where you look.",
        CalibrationGrade::Fair => "Usable, but the blob will be broad.",
        CalibrationGrade::Poor => "Only a rough idea of where you look.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn pool_notes_say_what_was_integrated() {
        let key = "Ctrl+Shift+F9";
        let re = "Ctrl+Alt+R";
        let first = pool_notes(&PoolOutcome { earlier: 0, total: 1, fresh_start: false, run_out_error: None }, key, re);
        assert_eq!(first, ["Started fresh (1 run).", "Calibrate once more (Ctrl+Shift+F9): two runs were about a quarter more accurate than one in tests, mostly up and down."]);
        let second = pool_notes(&PoolOutcome { earlier: 1, total: 2, fresh_start: false, run_out_error: None }, key, re);
        assert_eq!(second[0], "Added to 1 earlier run (2 in total).");
        assert!(second[1].contains("Reset calibration") && second[1].contains(key) && second[1].contains("Press Ctrl+Alt+R for a quick re-centre"), "{second:?}");
        assert_eq!(second.len(), 2, "no 'calibrate once more' with two runs");
        assert_eq!(pool_notes(&PoolOutcome { earlier: 3, total: 4, fresh_start: false, run_out_error: None }, key, re)[0], "Added to 3 earlier runs (4 in total).");
        let moved = pool_notes(&PoolOutcome { earlier: 0, total: 1, fresh_start: true, run_out_error: None }, key, re);
        assert!(moved[0].starts_with("Camera or seating looks different") && moved[0].contains("started fresh (1 run)"), "{moved:?}");
        assert!(moved[1].starts_with("Calibrate once more"));
        assert!(calibration_reset(key).contains(key));
    }

    #[test]
    fn head_movement_and_quick_recentre_texts() {
        assert_eq!(head_movement_note(HeadMovementCheck::Enough), None);
        assert_eq!(head_movement_note(HeadMovementCheck::TooLittle), Some("Next time move your head more during the last step."));
        assert!(head_movement_note(HeadMovementCheck::TooFewFrames).is_some_and(|t| t.contains("eyes on the dot")));
        // Improved: the task's own example.
        let (head, lines) = touch_up_lines(&TouchUpSummary { before: 1.0 / 6.0, after: 0.1, applied: true, rough: false });
        assert_eq!(head, "Re-centred");
        assert_eq!(lines[0], "Was off by about 1/6 of the screen; now about 1/10.");
        // Far off (the recorded camera move: 0.580 before): no "now" figure, a rough fix.
        let (head, lines) = touch_up_lines(&TouchUpSummary { before: 0.58, after: 0.08, applied: true, rough: true });
        assert_eq!(head, "Roughly re-centred");
        assert_eq!(lines[0], "Was off by about half the screen. This is a rough fix: expect about twice the error of a fresh calibration.");
        assert!(lines.iter().all(|l| !l.contains("now") && !l.contains("1/12")), "{lines:?}");
        assert_eq!(touch_up_recalibrate("Ctrl+Alt+C"), "Recalibrate (Ctrl+Alt+C) for full accuracy.");
        // Already fine.
        let (head, lines) = touch_up_lines(&TouchUpSummary { before: 0.03, after: 0.02, applied: false, rough: false });
        assert_eq!(head, "Calibration is fine");
        assert_eq!(lines, ["Off by only about 1/33 of the screen, so nothing was changed."]);
        // Failed / impossible.
        assert!(touch_up_failed("Ctrl+Alt+P").contains("nothing was changed") && touch_up_failed("Ctrl+Alt+P").contains("Ctrl+Alt+P"));
        assert!(touch_up_needs_calibration("Ctrl+Alt+C").ends_with("Press Ctrl+Alt+C to calibrate."));
        assert_eq!(
            camera_moved("Ctrl+Alt+R", "Ctrl+Alt+C"),
            "The camera looks like it has moved since calibration — run a quick re-centre (Ctrl+Alt+R) or recalibrate (Ctrl+Alt+C)"
        );
    }

    #[test]
    fn camera_errors_map_to_actionable_statuses() {
        let (s, retry) = camera_error_status(&CaptureError::AccessDenied { hresult: 0x8007_0005 });
        assert!(matches!(&s, BackendStatus::NoCamera(m) if m.contains("Privacy")), "{s:?}");
        assert_eq!(retry, RETRY_SLOW);
        let busy = CaptureError::DeviceInUse { context: "x", hresult: 0x8007_0020, message: String::new() };
        let (s, retry) = camera_error_status(&busy);
        assert!(matches!(&s, BackendStatus::NoCamera(m) if m.contains("Discord")), "{s:?}");
        assert_eq!(retry, RETRY_FAST);
        assert!(matches!(camera_error_status(&CaptureError::NoCamera).0, BackendStatus::NoCamera(_)));
        assert_eq!(camera_error_status(&CaptureError::Timeout { what: "x", after: Duration::ZERO }).1, RETRY_FAST);
        let (s, _) = camera_error_status(&CaptureError::FaceDetectionUnsupported("n".into()));
        assert_eq!(s, BackendStatus::Error(FACE_DETECTION_MISSING.into()));
        assert!(matches!(camera_error_status(&CaptureError::UnsupportedFormat("x".into())).0, BackendStatus::Error(_)));
        let dnf = CaptureError::DeviceNotFound { requested: "camera index 3".into(), available: vec!["A".into()] };
        assert!(matches!(camera_error_status(&dnf).0, BackendStatus::NoCamera(m) if m.contains("[camera] device")));
        // Every message is short enough for the tray tooltip (127 UTF-16 units incl. prefix).
        for e in [
            CaptureError::NoCamera,
            dnf,
            CaptureError::AccessDenied { hresult: 5 },
            busy,
            CaptureError::DeviceLost { context: "x", hresult: None, message: String::new() },
            CaptureError::Stopped,
            CaptureError::Internal("boom".into()),
        ] {
            let text = camera_error_status(&e).0.describe();
            assert!(text.chars().count() <= 100, "{text}");
        }
    }

    #[test]
    fn calibration_errors_say_what_to_do() {
        let t = calibration_error_text(&CalibrationError::TooFewTargets { usable: 4, required: 6 }, 13);
        assert!(t.contains("Only 4 of 13") && t.contains("need 6") && t.contains("try again"), "{t}");
        let report = Box::new(gaze_core::CalibrationReport {
            targets: Vec::new(),
            mean_error: 0.25,
            median_error: 0.25,
            max_error: 0.3,
            rms_xy: [0.2, 0.2],
            feature_set: gaze_core::FeatureSet::Eyes,
            lambda: 1.0,
            candidates: Vec::new(),
            quality: gaze_core::CalibrationQuality::Poor,
        });
        let t = calibration_error_text(&CalibrationError::TooInaccurate { mean_error: 0.25, limit: 0.2, report }, 13);
        assert!(t.contains("off by about 1/4 of the screen).") && t.contains("Light your face"), "{t}");
        assert!(calibration_error_text(&CalibrationError::Degenerate, 13).contains("Follow each dot"));
        let t = calibration_error_text(&CalibrationError::ReferenceMismatch { expected: 1, got: 2 }, 13);
        assert!(t.contains("try again"));
        let n = no_eyes("Ctrl+Alt+P");
        assert_eq!(n, "Couldn't find your eyes — check lighting and that your face is in view; Ctrl+Alt+P shows the camera");
        // The engine-neutral failures read the same, and "no samples" is the no-eyes message.
        assert_eq!(fit_failure_text(&FitFailure::NoSamples, 13, "Ctrl+Alt+P"), n);
        assert_eq!(fit_failure_text(&FitFailure::TooFewTargets { usable: 4, required: 6 }, 13, "x"), calibration_error_text(&CalibrationError::TooFewTargets { usable: 4, required: 6 }, 13));
        assert!(fit_failure_text(&FitFailure::TooInaccurate { mean_error: 0.25, limit: 0.2 }, 13, "x").contains("off by about 1/4 of the screen)."));
    }

    #[test]
    fn fractions() {
        assert_eq!(screen_error_phrase(0.04), "about 1/25 of the screen");
        assert_eq!(screen_error_phrase(0.025), "about 1/40 of the screen");
        assert_eq!(screen_error_phrase(0.1), "about 1/10 of the screen");
        assert_eq!(screen_error_phrase(0.005), "less than 1/100 of the screen");
        assert_eq!(screen_error_phrase(0.3), "about 1/3 of the screen");
        assert_eq!(screen_error_phrase(0.45), "about half the screen");
        assert_eq!(screen_error_phrase(0.8), "more than half the screen");
        assert_eq!(screen_error_phrase(f32::INFINITY), "more than half the screen");
        assert_eq!(screen_error_phrase(f32::NAN), "an unknown amount");
        assert!(!grade_meaning(CalibrationGrade::Poor).is_empty());
    }

    /// The live-run bug: an error of 0.428 read "off by about half the screen or more of the
    /// screen". Every error, in both sentences that use the phrase, now reads as English.
    #[test]
    fn error_phrases_read_naturally_over_the_whole_range() {
        let report = || {
            Box::new(gaze_core::CalibrationReport {
                targets: Vec::new(),
                mean_error: 0.0,
                median_error: 0.0,
                max_error: 0.0,
                rms_xy: [0.0, 0.0],
                feature_set: gaze_core::FeatureSet::Eyes,
                lambda: 1.0,
                candidates: Vec::new(),
                quality: gaze_core::CalibrationQuality::Poor,
            })
        };
        let t = calibration_error_text(&CalibrationError::TooInaccurate { mean_error: 0.428, limit: 0.2, report: report() }, 13);
        assert!(t.starts_with("Too inaccurate to use (off by about half the screen). Light your face"), "{t}");
        let mut last_denominator = u32::MAX;
        let mut kinds = Vec::new();
        for i in 0..=3000 {
            let err = i as f32 * 0.001; // 0 to 3 screens
            let p = screen_error_phrase(err);
            let ok = p == "less than 1/100 of the screen"
                || p == "about half the screen"
                || p == "more than half the screen"
                || p.strip_prefix("about 1/").and_then(|r| r.strip_suffix(" of the screen")).and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| {
                    // Larger errors never give a smaller-looking fraction.
                    let fine = (3..=100).contains(&n) && n <= last_denominator;
                    last_denominator = n;
                    fine
                });
            assert!(ok, "{err}: {p:?}");
            assert_eq!(p.matches("screen").count(), 1, "{err}: {p:?}");
            assert!(!p.contains("or more"), "{err}: {p:?}");
            let kind = match p.as_str() {
                "less than 1/100 of the screen" => "less",
                "about half the screen" => "half",
                "more than half the screen" => "more",
                _ => "fraction",
            };
            if kinds.last() != Some(&kind) {
                kinds.push(kind);
            }
            for sentence in [
                calibration_error_text(&CalibrationError::TooInaccurate { mean_error: err, limit: 0.2, report: report() }, 13),
                format!("Typical error: {p} ({:.1}%).", err * 100.0),
            ] {
                assert!(!sentence.contains("  ") && !sentence.contains("of the screen of"), "{sentence}");
            }
        }
        // Small to large, each kind once, in order.
        assert_eq!(kinds, ["less", "fraction", "half", "more"]);
    }
}
