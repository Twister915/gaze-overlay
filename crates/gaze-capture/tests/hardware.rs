//! Tests that use the real camera. All `#[ignore]`d: run them explicitly, with nobody relying on
//! the webcam (they turn the camera on), e.g.
//! `cargo test -p gaze-capture --test hardware -- --ignored --nocapture --test-threads=1`.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use gaze_capture::{
    Camera, CameraRequest, CaptureError, DiagnosticsOptions, FaceFinder, capture_diagnostics, list_cameras,
    now_seconds,
};

#[test]
#[ignore = "enumerates real cameras"]
fn enumerate_cameras() {
    let cams = list_cameras().expect("enumeration failed");
    for c in &cams {
        println!("{c} virtual={} link={}", c.looks_virtual(), c.symbolic_link);
    }
}

#[test]
#[ignore = "opens the real camera"]
fn open_and_grab_30_frames() {
    let camera = Camera::open(&CameraRequest::default()).expect("open failed");
    let info = camera.info().clone();
    println!("{} : {}", info.device, info.format);
    for n in &info.native_formats {
        println!("  native {n}");
    }
    let mut last_ts = f64::NEG_INFINITY;
    let mut last_seq = 0;
    for _ in 0..30 {
        let f = camera.next_frame(Duration::from_secs(3)).expect("frame");
        assert_eq!((f.image.width, f.image.height), (info.format.width, info.format.height));
        assert_eq!(f.image.data.len(), (f.image.width * f.image.height) as usize);
        assert!(f.timestamp > last_ts, "timestamps must increase");
        assert!(f.sequence > last_seq);
        assert!(f.captured_at <= f.arrived_at);
        assert!(f.timestamp <= now_seconds());
        last_ts = f.timestamp;
        last_seq = f.sequence;
        camera.recycle(f.image);
    }
}

#[test]
#[ignore = "opens the real camera"]
fn face_detection_on_live_frame() {
    let camera = Camera::open(&CameraRequest::default()).expect("open failed");
    let mut finder = match FaceFinder::new() {
        Ok(f) => f,
        Err(CaptureError::FaceDetectionUnsupported(why)) => {
            println!("face detection unsupported: {why}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    // Give auto-exposure a moment.
    let mut found = None;
    for _ in 0..30 {
        let f = camera.next_frame(Duration::from_secs(3)).expect("frame");
        let t = Instant::now();
        let face = finder.find(&f.image).expect("detection failed");
        println!("detect {:?} -> {face:?}", t.elapsed());
        if let Some(b) = face {
            assert!(b.x >= 0.0 && b.y >= 0.0 && b.x + b.w <= f.image.width as f32 && b.y + b.h <= f.image.height as f32);
            found = Some(b);
        }
    }
    println!("last face: {found:?} (sit in front of the camera for this to be Some)");
}

#[test]
#[ignore = "opens the real camera"]
fn drop_while_reading_does_not_deadlock() {
    let camera = Arc::new(Camera::open(&CameraRequest::default()).expect("open failed"));
    let stop = camera.stop_handle();
    let reader = {
        let camera = Arc::clone(&camera);
        thread::spawn(move || {
            let mut frames = 0;
            loop {
                match camera.next_frame(Duration::from_secs(5)) {
                    Ok(_) => frames += 1,
                    Err(CaptureError::Stopped) => return frames,
                    Err(e) => panic!("unexpected {e}"),
                }
            }
            // `camera` (last Arc) is dropped on this thread after the loop.
        })
    };
    thread::sleep(Duration::from_millis(700));
    let t = Instant::now();
    stop.stop();
    drop(camera);
    let frames = reader.join().expect("reader panicked");
    println!("reader got {frames} frames; stop+drop took {:?}", t.elapsed());
    assert!(t.elapsed() < Duration::from_secs(4));

    // The device must be free again: reopening right away has to work.
    let again = Camera::open(&CameraRequest::default()).expect("reopen after drop failed");
    again.next_frame(Duration::from_secs(3)).expect("frame after reopen");
}

#[test]
#[ignore = "opens the real camera"]
fn drop_immediately_after_open_is_prompt() {
    let camera = Camera::open(&CameraRequest::default()).expect("open failed");
    let t = Instant::now();
    drop(camera);
    println!("drop took {:?}", t.elapsed());
    assert!(t.elapsed() < Duration::from_secs(3));
}

#[test]
#[ignore = "opens the real camera"]
fn diagnostics_report() {
    let path = std::env::temp_dir().join("gaze-capture-diag.pgm");
    let report = capture_diagnostics(&DiagnosticsOptions { save_frames: Some(path), ..Default::default() })
        .expect("diagnostics failed");
    println!("{report}");
    assert!(report.frames_received > 0);
    assert!(report.timestamps_monotonic);
}
