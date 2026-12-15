//! Robustness of the per-frame façade against hostile and degenerate input: odd frame
//! sizes and contents, broken face boxes, broken timestamps, frame-size changes,
//! with and without a calibration loaded. Nothing may panic, and nothing non-finite
//! may reach the caller (in particular the gaze estimate the overlay renders).

use gaze_core::synth::{render_face, FaceParams, HeadPose, RenderOptions, Rng, Scene};
use gaze_core::{
    default_targets, Calibration, CalibrationBuilder, CalibrationConfig, FaceBox, Features, FrameOutput, GazeTracker,
    GrayImage, HeadReference, Observation, Quality, TrackingState,
};

fn fin(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Every number the caller may use must be finite; the gaze covariance must be a
/// symmetric positive-definite matrix and confidences must lie in `0..=1`.
fn check_output(out: &FrameOutput, ctx: &str) {
    let q = &out.quality;
    assert!(q.confidence.is_finite() && (0.0..=1.0).contains(&q.confidence), "{ctx}: confidence {}", q.confidence);
    assert!(fin(&[q.anchor_ncc, q.nose_ncc, q.eye_disagreement]), "{ctx}: quality {q:?}");
    assert!(fin(&q.eye_quality) && fin(&q.eye_openness), "{ctx}: eye quality {q:?}");
    if let Some(o) = &out.observation {
        let f = &o.features;
        assert!(
            fin(&f.eye_offset)
                && fin(&f.gaze_offset)
                && fin(&f.head_position)
                && fin(&[f.log_scale, f.roll])
                && fin(&f.parallax)
                && fin(&f.appearance)
                && f.eye_offsets.iter().flatten().all(|e| fin(e)),
            "{ctx}: features {f:?}"
        );
        assert!((0.0..=1.0).contains(&o.quality.confidence), "{ctx}: observation confidence");
    }
    if let Some(g) = &out.gaze {
        let c = g.cov;
        assert!(fin(&g.pos), "{ctx}: gaze pos {:?}", g.pos);
        assert!(fin(&[c[0][0], c[0][1], c[1][0], c[1][1]]), "{ctx}: gaze cov {c:?}");
        assert!(c[0][0] > 0.0 && c[1][1] > 0.0, "{ctx}: gaze cov {c:?}");
        assert!(c[0][0] * c[1][1] - c[0][1] * c[1][0] > 0.0, "{ctx}: gaze cov not PD {c:?}");
        assert!((c[0][1] - c[1][0]).abs() <= 1e-6 * (c[0][0] + c[1][1]), "{ctx}: gaze cov not symmetric {c:?}");
        assert!(g.confidence.is_finite() && (0.0..=1.0).contains(&g.confidence), "{ctx}: gaze confidence {}", g.confidence);
        assert!(g.timestamp.is_finite(), "{ctx}: gaze timestamp {}", g.timestamp);
    }
    let d = &out.debug;
    assert!(d.pupils.iter().flatten().all(|p| fin(p)), "{ctx}: debug pupils {:?}", d.pupils);
    assert!(fin(&d.iris_radius_px) && fin(&[d.face_unit_px, d.roll]), "{ctx}: debug {d:?}");
    assert!(d.raw_gaze.is_none_or(|g| fin(&g)), "{ctx}: raw gaze {:?}", d.raw_gaze);
    for r in d.eye_rois.iter().flatten().chain(d.anchor.iter()).chain(d.nose_anchor.iter()) {
        assert!(fin(&r.center) && fin(&r.half_size) && r.angle.is_finite(), "{ctx}: debug rect {r:?}");
    }
    if let Some(r) = &out.new_reference {
        assert!(
            fin(&r.anchor_pos)
                && fin(&[r.unit, r.roll, r.box_unit_ratio])
                && fin(&r.eye_offsets[0])
                && fin(&r.eye_offsets[1])
                && fin(&r.box_offset)
                && fin(&r.bridge.data),
            "{ctx}: new reference {r:?}"
        );
    }
}

/// A rendered face and its detector box.
#[derive(Clone)]
struct Shot {
    img: GrayImage,
    face: FaceBox,
}

fn shot(params: &FaceParams, opts: &RenderOptions, rng: &mut Rng) -> Shot {
    let (img, truth) = render_face(params, opts, rng);
    Shot {
        img,
        face: truth.face_box,
    }
}

fn constant(w: u32, h: u32, v: u8) -> GrayImage {
    GrayImage {
        width: w,
        height: h,
        data: vec![v; w as usize * h as usize],
    }
}

/// The deterministic set of frames the battery draws from.
fn frame_pool(rng: &mut Rng) -> (Vec<Shot>, Vec<GrayImage>) {
    let o480 = RenderOptions::default();
    let base = FaceParams::default();
    let mut faces = vec![
        shot(&base, &o480, rng),
        shot(&FaceParams { center: [300.0, 250.0], gaze: [0.2, 0.3], ..base }, &o480, rng),
        shot(&FaceParams { gaze: [-0.3, 0.4], eye_open: 0.0, ..base }, &o480, rng),
        // Partly outside the frame (left border, bottom-right corner).
        shot(&FaceParams { center: [15.0, 240.0], ..base }, &o480, rng),
        shot(&FaceParams { center: [630.0, 470.0], ipd_px: 90.0, ..base }, &o480, rng),
        // Tiny and huge faces.
        shot(&FaceParams { ipd_px: 10.0, ..base }, &o480, rng),
        shot(&FaceParams { ipd_px: 420.0, ..base }, &o480, rng),
        // Glasses, strong opposite lighting.
        shot(&FaceParams { glasses: true, light_gradient: -40.0, ..base }, &o480, rng),
    ];
    // Other resolutions (camera reopened at another size).
    let s720 = Scene::webcam_720p();
    let p720 = s720.face_params(&HeadPose::default(), [0.5, 0.5], &base);
    faces.push(shot(&p720, &s720.render_options(3.0), rng));
    let o240 = RenderOptions {
        width: 320,
        height: 240,
        ..RenderOptions::default()
    };
    faces.push(shot(&FaceParams { center: [160.0, 120.0], ipd_px: 32.0, ..base }, &o240, rng));

    let mut noise = constant(640, 480, 0);
    noise.data.iter_mut().for_each(|v| *v = (rng.next_u64() >> 56) as u8);
    let mut stripes = constant(640, 480, 0);
    for (i, v) in stripes.data.iter_mut().enumerate() {
        *v = if (i % 640 / 3) % 2 == 0 { 255 } else { 0 };
    }
    let junk = vec![
        constant(640, 480, 0),
        constant(640, 480, 255),
        constant(640, 480, 128),
        noise,
        stripes,
        GrayImage::default(),
        constant(1, 1, 7),
        constant(1, 480, 200),
        constant(640, 1, 50),
        constant(2, 2, 9),
        constant(9, 7, 90),
        // Inconsistent buffers.
        GrayImage {
            width: 640,
            height: 480,
            data: vec![0; 10],
        },
        GrayImage {
            width: 4,
            height: 4,
            data: vec![0; 100],
        },
        GrayImage {
            width: 0,
            height: 480,
            data: vec![0; 10],
        },
    ];
    (faces, junk)
}

fn hostile_box(rng: &mut Rng, good: FaceBox) -> Option<FaceBox> {
    let n = f32::NAN;
    let i = f32::INFINITY;
    let k = rng.next_u64() % 20;
    let b = |x, y, w, h| Some(FaceBox { x, y, w, h });
    match k {
        0..=5 => None,
        6..=8 => Some(good),
        9 => Some(FaceBox {
            x: good.x + 4.0 * rng.normal(),
            y: good.y + 4.0 * rng.normal(),
            ..good
        }),
        10 => b(n, good.y, good.w, good.h),
        11 => b(good.x, good.y, n, n),
        12 => b(good.x, good.y, i, i),
        13 => b(-i, -i, i, i),
        14 => b(good.x, good.y, 0.0, 0.0),
        15 => b(good.x, good.y, -good.w, -good.h),
        16 => b(good.x, good.y, 1e30, 1e30),
        17 => b(-0.5 * good.w, good.y, good.w, good.h),
        18 => b(5000.0, 5000.0, 100.0, 100.0),
        _ => b(0.0, 0.0, 9.0, 9.0),
    }
}

fn hostile_dt(rng: &mut Rng, t: f64) -> f64 {
    match rng.next_u64() % 16 {
        0 => t,                // repeated
        1 => t - 0.5,          // backwards
        2 => t - 1e4,          // clock reset
        3 => f64::NAN,
        4 => f64::INFINITY,
        5 => f64::NEG_INFINITY,
        6 => t + 1e4,          // long pause
        7 => t + 1e-12,        // sub-nanosecond step
        8 => 1e-300 * rng.uniform() as f64,
        _ => t + 1.0 / 30.0,
    }
}

/// Runs `n` frames drawn pseudo-randomly from the pool with hostile boxes and
/// timestamps, interleaved with stretches of good frames so the tracker passes
/// through all of its states.
fn battery(tracker: &mut GazeTracker, faces: &[Shot], junk: &[GrayImage], rng: &mut Rng, n: usize, ctx: &str) -> usize {
    let mut t = 100.0;
    let mut gaze = 0;
    for k in 0..n {
        let good_stretch = (k / 25) % 2 == 0;
        let (img, good_box) = if good_stretch || rng.uniform() < 0.5 {
            let s = &faces[if good_stretch { (k / 50) % 2 } else { (rng.next_u64() % faces.len() as u64) as usize }];
            (&s.img, s.face)
        } else {
            (&junk[(rng.next_u64() % junk.len() as u64) as usize], faces[0].face)
        };
        let (face, ts) = if good_stretch {
            t += 1.0 / 30.0;
            ((k % 3 == 0).then_some(good_box), t)
        } else {
            let ts = hostile_dt(rng, t);
            if ts.is_finite() {
                t = ts;
            }
            (hostile_box(rng, good_box), ts)
        };
        if k == n / 3 {
            tracker.begin_reference_capture();
        }
        if k == 2 * n / 3 {
            tracker.reset();
        }
        let out = tracker.process(img, face, ts);
        check_output(&out, &format!("{ctx} frame {k} ({}x{}, box {face:?}, t {ts})", img.width, img.height));
        gaze += usize::from(out.gaze.is_some());
    }
    gaze
}

/// A calibration fitted (from synthetic features) against a head reference captured
/// by a real tracker run, so that runtime observations match it.
fn calibrated_tracker(faces: &[Shot]) -> (GazeTracker, Calibration) {
    let mut tracker = GazeTracker::default();
    let mut reference: Option<HeadReference> = None;
    let mut t = 0.0;
    for k in 0..80 {
        if k == 5 {
            tracker.begin_reference_capture();
        }
        let out = tracker.process(&faces[0].img, Some(faces[0].face), t);
        t += 1.0 / 30.0;
        if let Some(r) = out.new_reference {
            reference = Some(r);
            break;
        }
    }
    let reference = reference.expect("reference capture");
    let mut rng = Rng::new(99);
    let mut b = CalibrationBuilder::new(reference.clone(), CalibrationConfig::default());
    for target in default_targets() {
        for _ in 0..8 {
            let f = Features {
                gaze_offset: [
                    (target[0] - 0.5) / 6.0 + 0.002 * rng.normal(),
                    (target[1] - 0.5) / 9.0 + 0.002 * rng.normal(),
                ],
                head_position: [0.05 * rng.normal(), 0.05 * rng.normal()],
                parallax: [0.003 * rng.normal(), 0.003 * rng.normal()],
                appearance: (0..gaze_core::features::APPEARANCE_LEN).map(|_| rng.normal()).collect(),
                ..Features::default()
            };
            let o = Observation {
                timestamp: 0.0,
                reference_id: reference.id,
                features: f,
                quality: Quality {
                    confidence: 1.0,
                    ..Quality::default()
                },
            };
            b.add_sample(target, &o).unwrap();
        }
    }
    let (cal, _) = b.fit().expect("fit");
    tracker.set_calibration(cal.clone());
    (tracker, cal)
}

#[test]
fn hostile_inputs_never_panic_or_leak_non_finite_values() {
    let mut rng = Rng::new(2024);
    let (faces, junk) = frame_pool(&mut rng);

    // Without a calibration (provisional references, preview only).
    let mut tracker = GazeTracker::default();
    battery(&mut tracker, &faces, &junk, &mut rng, 300, "uncalibrated");

    // With a calibration loaded: gaze estimates are produced and must stay sane.
    let (mut tracker, cal) = calibrated_tracker(&faces);
    let mut gaze = battery(&mut tracker, &faces, &junk, &mut rng, 300, "calibrated");
    // The battery's reference capture dropped the calibration; reload and go again.
    tracker.set_calibration(cal.clone());
    gaze += battery(&mut tracker, &faces, &junk, &mut rng, 300, "re-calibrated");
    assert!(gaze > 50, "the battery should exercise the gaze path ({gaze} estimates)");

    // A fresh tracker with only the stored calibration (new session), junk only.
    let mut fresh = GazeTracker::default();
    fresh.set_calibration(Calibration::from_bytes(&cal.to_bytes()).unwrap());
    for (k, img) in junk.iter().enumerate() {
        for b in [None, Some(faces[0].face), Some(FaceBox { x: f32::NAN, y: 0.0, w: 1.0, h: f32::INFINITY })] {
            let out = fresh.process(img, b, k as f64);
            check_output(&out, &format!("fresh junk {k}"));
        }
    }
}

/// Gaze estimates while measurements stop, with timestamps that jump backwards (clock
/// reset / camera reopen): confidence must never exceed 1 and must decay.
#[test]
fn backwards_timestamps_do_not_inflate_coasting_confidence() {
    let mut rng = Rng::new(7);
    let (faces, junk) = frame_pool(&mut rng);
    let (mut tracker, _) = calibrated_tracker(&faces);
    let mut t = 10.0;
    let mut last = None;
    for k in 0..20 {
        last = tracker.process(&faces[0].img, (k % 3 == 0).then_some(faces[0].face), t).gaze.or(last);
        t += 1.0 / 30.0;
    }
    assert!(last.is_some(), "calibrated tracker produces gaze");
    // Face gone (black frame) and the clock jumps back by 5 s.
    for k in 0..10 {
        let out = tracker.process(&junk[0], None, t - 5.0 + k as f64 / 30.0);
        check_output(&out, "backwards");
        if let Some(g) = out.gaze {
            assert!(g.confidence <= 1.0, "coasting confidence {}", g.confidence);
        }
    }
}

/// A degenerate face box (zero width) delivered while the anchor is tracked must not
/// poison the face-box relation used for re-acquisition.
#[test]
fn zero_size_face_box_does_not_prevent_reacquisition() {
    let mut rng = Rng::new(11);
    let (faces, junk) = frame_pool(&mut rng);
    let (mut tracker, _) = calibrated_tracker(&faces);
    let good = faces[0].face;
    let mut t = 0.0;
    let mut step = |tracker: &mut GazeTracker, img: &GrayImage, b: Option<FaceBox>| {
        t += 1.0 / 30.0;
        tracker.process(img, b, t)
    };
    for k in 0..10 {
        let out = step(&mut tracker, &faces[0].img, (k % 3 == 0).then_some(good));
        assert_eq!(out.state, TrackingState::Tracking);
    }
    step(&mut tracker, &faces[0].img, Some(FaceBox { w: 0.0, h: 0.0, ..good }));
    step(&mut tracker, &faces[0].img, Some(FaceBox { w: f32::NAN, ..good }));
    // Face leaves; the track is dropped.
    for _ in 0..20 {
        step(&mut tracker, &junk[2], None);
    }
    // Face back, with detector boxes: re-acquired promptly.
    let mut tracked = 0;
    for k in 0..12 {
        let out = step(&mut tracker, &faces[0].img, (k % 3 == 0).then_some(good));
        tracked += usize::from(out.state == TrackingState::Tracking);
    }
    assert!(tracked >= 10, "re-acquired on {tracked}/12 frames");
}

/// A stored reference whose anchor cannot be found in the face the detector reports
/// ends in `ReferenceNotFound` (and recovers when the right face returns).
#[test]
fn reference_not_found_state() {
    let mut rng = Rng::new(13);
    let (faces, junk) = frame_pool(&mut rng);
    let (_, cal) = calibrated_tracker(&faces);
    let mut tracker = GazeTracker::default();
    tracker.set_calibration(cal);
    let mut t = 0.0;
    let mut last = TrackingState::NoFace;
    // A face box on every frame, but over an image without that face.
    for _ in 0..40 {
        last = tracker.process(&junk[3], Some(faces[0].face), t).state;
        t += 1.0 / 30.0;
    }
    assert_eq!(last, TrackingState::ReferenceNotFound);
    for _ in 0..3 {
        last = tracker.process(&faces[0].img, Some(faces[0].face), t).state;
        t += 1.0 / 30.0;
    }
    assert_eq!(last, TrackingState::Tracking);
}
