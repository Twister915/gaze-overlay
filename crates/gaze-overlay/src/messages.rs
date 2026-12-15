//! User-facing text for camera and calibration problems: short, plain sentences that say what
//! to do next. Pure, so every mapping is unit-tested.

use gaze_capture::CaptureError;
use gaze_core::CalibrationError;

use crate::backend::{BackendStatus, CalibrationGrade};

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
            (Error("Camera format not supported. Try another [camera] width/height.".into()), RETRY_SLOW)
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

/// Shown when the tracking thread died.
pub const TRACKING_CRASHED: &str = "Tracking stopped after an internal error (see the log). Restart the app.";

/// The calibration could not even start: no head reference by the end of the first dot.
pub fn no_eyes(preview_key: &str) -> String {
    format!("Couldn't find your eyes — check lighting and that your face is in view; {preview_key} shows the camera")
}

/// What went wrong with a calibration fit, phrased for the user, with what to do next.
/// `shown` is the number of dots that were displayed.
pub fn calibration_error_text(e: &CalibrationError, shown: usize) -> String {
    match e {
        CalibrationError::TooFewTargets { usable, required } => format!(
            "Only {usable} of {shown} dots gave usable eye data (need {required}). \
             Add light on your face, keep it in view, follow each dot, then try again."
        ),
        CalibrationError::TooInaccurate { mean_error, .. } => format!(
            "Too inaccurate to use (off by about {} of the screen). {}",
            fraction_of_screen(*mean_error),
            ADVICE
        ),
        CalibrationError::Degenerate => {
            "Your eye position barely changed between dots. Follow each dot with your eyes, then try again.".into()
        }
        CalibrationError::ReferenceMismatch { .. } => "Tracking was reset during calibration. Please try again.".into(),
    }
}

/// Practical advice for a poor calibration.
pub const ADVICE: &str = "Light your face from the front, sit closer, put the camera at eye level, avoid glare on glasses.";

/// A mean error (normalized screen units) as a simple fraction of the screen, e.g. `"1/25"`.
pub fn fraction_of_screen(err: f32) -> String {
    if !err.is_finite() || err >= 0.4 {
        return "half the screen or more".to_string();
    }
    if err <= 0.01 {
        return "under 1/100".to_string();
    }
    let n = (1.0 / err).round().max(2.0) as u32;
    format!("1/{n}")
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
        assert!(t.contains("1/4 of the screen") && t.contains("Light your face"), "{t}");
        assert!(calibration_error_text(&CalibrationError::Degenerate, 13).contains("Follow each dot"));
        let t = calibration_error_text(&CalibrationError::ReferenceMismatch { expected: 1, got: 2 }, 13);
        assert!(t.contains("try again"));
        let n = no_eyes("Ctrl+Alt+P");
        assert_eq!(n, "Couldn't find your eyes — check lighting and that your face is in view; Ctrl+Alt+P shows the camera");
    }

    #[test]
    fn fractions() {
        assert_eq!(fraction_of_screen(0.04), "1/25");
        assert_eq!(fraction_of_screen(0.025), "1/40");
        assert_eq!(fraction_of_screen(0.1), "1/10");
        assert_eq!(fraction_of_screen(0.005), "under 1/100");
        assert_eq!(fraction_of_screen(0.45), "half the screen or more");
        assert_eq!(fraction_of_screen(f32::NAN), "half the screen or more");
        assert_eq!(fraction_of_screen(0.3), "1/3");
        assert!(!grade_meaning(CalibrationGrade::Poor).is_empty());
    }
}
