//! Tests that need the model file. They print a message and pass when `models/` is absent.
//! No camera, no window: synthetic frames only.

use std::path::PathBuf;

use gaze_landmarks::{DetectorOptions, DevicePreference, LandmarkDetector, LandmarkError};
use gaze_types::{FaceBox, GrayImage};

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

fn prepared_model() -> Option<PathBuf> {
    let p = models_dir().join("face_landmark_detector.winml.onnx");
    if p.exists() {
        Some(p)
    } else {
        eprintln!("skipping: {} not found (see models/README.md)", p.display());
        None
    }
}

/// A crude face-like pattern: bright oval, two dark eyes, a dark mouth.
fn cartoon(w: u32, h: u32, shift: f32) -> GrayImage {
    let mut data = vec![40u8; (w * h) as usize];
    let (cx, cy) = (w as f32 * 0.5 + shift, h as f32 * 0.5);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 - cx, y as f32 - cy);
            let mut v = if (fx / 100.0).powi(2) + (fy / 130.0).powi(2) < 1.0 { 190 } else { 40 };
            for ex in [-40.0f32, 40.0] {
                if (fx - ex).hypot(fy + 30.0) < 9.0 {
                    v = 30;
                }
            }
            if (fx / 35.0).powi(2) + ((fy - 60.0) / 8.0).powi(2) < 1.0 {
                v = 60;
            }
            data[(y * w + x) as usize] = v;
        }
    }
    GrayImage::from_raw(w, h, data).unwrap()
}

#[test]
fn missing_and_unprepared_models_give_actionable_errors() {
    let err = LandmarkDetector::new(&models_dir().join("does-not-exist.onnx"), DevicePreference::Cpu).unwrap_err();
    assert!(matches!(err, LandmarkError::ModelMissing { .. }), "{err}");
    let published = models_dir().join("face_landmark_detector.onnx");
    if published.exists() {
        let err = LandmarkDetector::new(&published, DevicePreference::Cpu).unwrap_err();
        assert!(matches!(err, LandmarkError::ModelNeedsPreparation { .. }), "{err}");
        assert!(err.to_string().contains("prepare_model"), "{err}");
    } else {
        eprintln!("skipping the published-model check: {} not found", published.display());
    }
}

#[test]
fn runs_on_cpu_and_gpu_and_rewrites_the_input_in_place() {
    let Some(path) = prepared_model() else { return };
    let opts = |device| DetectorOptions { device, tracking: false, refine_on_acquire: false, ..DetectorOptions::default() };
    let a = cartoon(640, 480, 0.0);
    let b = cartoon(640, 480, 37.0);
    let fb = FaceBox { x: 220.0, y: 110.0, w: 200.0, h: 260.0 };
    let mut presences = Vec::new();
    for device in [DevicePreference::Cpu, DevicePreference::Gpu] {
        let mut det = match LandmarkDetector::with_options(&path, opts(device)) {
            Ok(d) => d,
            Err(LandmarkError::DeviceUnavailable { device, message }) => {
                eprintln!("skipping {device}: {message}");
                continue;
            }
            Err(e) => panic!("{e}"),
        };
        // No box, not tracking: nothing to crop from.
        assert!(det.detect(&a, None).unwrap().is_none());
        assert_eq!(det.last_timing().passes, 0);
        // A, B, A: the same input must give the same output after a different one was evaluated,
        // proving the persistent input tensor is really re-read on every evaluation.
        // Signature of one pass: presence plus the mean mesh x (or presence alone if no face).
        let mut p = Vec::new();
        for img in [&a, &b, &a] {
            let mean_x = det.detect(img, Some(fb)).unwrap().map(|r| r.mesh.iter().map(|q| q[0]).sum::<f32>() / 468.0);
            assert_eq!(det.last_timing().passes, 1);
            assert!((0.0..=1.0).contains(&det.last_presence()));
            p.push(mean_x.unwrap_or(-det.last_presence()));
        }
        assert!((p[0] - p[2]).abs() < 1e-3, "{device:?} {p:?}");
        assert!((p[0] - p[1]).abs() > 1e-2, "{device:?}: input change not picked up {p:?}");
        // Malformed frame is an error, not a panic.
        let bad = GrayImage { width: 64, height: 64, data: vec![0; 10] };
        assert!(matches!(det.detect(&bad, Some(fb)), Err(LandmarkError::InvalidFrame(_))));
        eprintln!("{device:?} -> {:?}: signatures {p:?}", det.device());
        presences.push(p);
    }
    // CPU and GPU agree.
    if presences.len() == 2 {
        for k in 0..3 {
            assert!((presences[0][k] - presences[1][k]).abs() < 0.05, "{presences:?}");
        }
    }
}
