//! End-to-end tests on synthetic video: acquisition, tracking without face boxes,
//! blinks, reference capture, a 13-point calibration with natural head motion, and
//! held-out evaluation of accuracy and covariance calibration.

use gaze_core::synth::{render_face, FaceParams, HeadPose, RenderOptions, Rng, Scene};
use gaze_core::{
    default_targets, mahalanobis2, Calibration, CalibrationBuilder, CalibrationConfig, FaceBox,
    FrameOutput, GazeTracker, GrayImage, TrackerConfig, TrackingState,
};

/// Synthetic webcam: a head that sways slowly, turns a little towards whatever it
/// looks at, blinks now and then; an OS face detector that fires on every 3rd frame
/// with several pixels of jitter.
struct Sim {
    scene: Scene,
    base: FaceParams,
    opts: RenderOptions,
    rng: Rng,
    t: f64,
    frame: u64,
    head_base: [f32; 3],
    phase: [f32; 6],
    blink_left: u32,
    blink_prob: f32,
    /// Multipliers for: translation sway, distance sway, head-turn coordination,
    /// rotation sway, roll.
    motion: [f32; 5],
    /// Amplitude of a time-varying side light (multiplicative, smooth step across the
    /// face, like a game screen lighting one side) applied to the rendered frames.
    side_light: f32,
}

/// Multiplies `img` by `1 + s·tanh(2u)`, `u` = horizontal distance from `cx` in face
/// units: smooth, non-linear and multiplicative (it scales the texture too), so not
/// something a plane-compensated match cancels exactly.
fn side_light(img: &mut GrayImage, s: f32, cx: f32, unit: f32) {
    let w = img.width as usize;
    for (i, v) in img.data.iter_mut().enumerate() {
        let u = ((i % w) as f32 - cx) / unit;
        *v = (f32::from(*v) * (1.0 + s * (2.0 * u).tanh())).round().clamp(0.0, 255.0) as u8;
    }
}

impl Sim {
    fn new(scene: Scene, seed: u64, noise: f32) -> Self {
        let mut rng = Rng::new(seed);
        let phase = [0; 6].map(|_| rng.range(0.0, std::f32::consts::TAU));
        Self {
            scene,
            base: FaceParams::default(),
            opts: scene.render_options(noise),
            rng,
            t: 0.0,
            frame: 0,
            head_base: [0.0, 4.0, 55.0],
            phase,
            blink_left: 0,
            blink_prob: 0.0,
            motion: [1.0; 5],
            side_light: 0.0,
        }
    }

    fn head(&self, target: [f32; 2]) -> HeadPose {
        let t = self.t as f32;
        let p = &self.phase;
        let m = &self.motion;
        let pos = [
            self.head_base[0] + m[0] * 0.8 * (0.31 * t + p[0]).sin(),
            self.head_base[1] + m[0] * 0.5 * (0.23 * t + p[1]).sin(),
            self.head_base[2] + m[1] * 2.0 * (0.17 * t + p[2]).sin(),
        ];
        let mut h = HeadPose {
            position_cm: pos,
            ..HeadPose::default()
        };
        let dir = self.scene.direction_to(&h, target);
        // Natural coordination: the head turns ~15% of the way towards the target.
        h.yaw = m[2] * 0.15 * dir[0] + m[3] * 0.03 * (0.29 * t + p[3]).sin();
        h.pitch = m[2] * 0.1 * dir[1] + m[3] * 0.02 * (0.37 * t + p[4]).sin();
        h.roll = m[4] * 0.03 * (0.21 * t + p[5]).sin();
        h
    }

    /// Renders the next frame looking at `target`.
    fn next(&mut self, target: [f32; 2]) -> (GrayImage, Option<FaceBox>, f64, bool) {
        let head = self.head(target);
        let mut params = self.scene.face_params(&head, target, &self.base);
        if self.blink_left == 0 && self.rng.uniform() < self.blink_prob {
            self.blink_left = 3;
        }
        let blinking = self.blink_left > 0;
        if blinking {
            params.eye_open = if self.blink_left == 2 { 0.0 } else { 0.3 };
            self.blink_left -= 1;
        }
        let (mut img, truth) = render_face(&params, &self.opts, &mut self.rng);
        if self.side_light != 0.0 {
            // Slowly changing scene light: swings from one side to the other.
            let s = self.side_light * (0.9 * self.t as f32).sin();
            side_light(&mut img, s, params.center[0], params.ipd_px);
        }
        let face = (self.frame % 3 == 0).then(|| {
            let b = truth.face_box;
            let s = 1.0 + 0.03 * self.rng.normal();
            FaceBox {
                x: b.x + 3.0 * self.rng.normal(),
                y: b.y + 3.0 * self.rng.normal(),
                w: b.w * s,
                h: b.h * s,
            }
        });
        let t = self.t;
        self.t += 1.0 / 30.0;
        self.frame += 1;
        (img, face, t, blinking)
    }
}

/// Runs the full calibration procedure. Returns the tracker (calibrated, via a
/// to_bytes/from_bytes round-trip) and the report.
fn calibrate(sim: &mut Sim, frames_per_target: usize, skip: usize) -> (GazeTracker, gaze_core::CalibrationReport) {
    let mut tracker = GazeTracker::new(TrackerConfig::default());
    let centre = [0.5, 0.5];
    // Settle on the centre target; the tracker acquires from the face box.
    for _ in 0..20 {
        let (f, b, t, _) = sim.next(centre);
        tracker.process(&f, b, t);
    }
    tracker.begin_reference_capture();
    let mut builder = None;
    for _ in 0..200 {
        let (f, b, t, _) = sim.next(centre);
        let out = tracker.process(&f, b, t);
        if let Some(r) = out.new_reference {
            builder = Some(CalibrationBuilder::new(r, CalibrationConfig::default()));
            break;
        }
    }
    let mut builder = builder.expect("reference capture completed");
    sim.blink_prob = 0.02;
    for target in default_targets() {
        for k in 0..frames_per_target {
            let (f, b, t, _) = sim.next(target);
            let out = tracker.process(&f, b, t);
            if k >= skip
                && let Some(obs) = &out.observation
            {
                builder.add_sample(target, obs).unwrap();
            }
        }
    }
    let (cal, report) = builder.fit().expect("calibration fit");
    let restored = Calibration::from_bytes(&cal.to_bytes()).expect("roundtrip");
    assert_eq!(restored, cal);
    tracker.set_calibration(restored);
    (tracker, report)
}

struct Eval {
    mean_err: f64,
    median_err: f64,
    coverage_2sigma: f64,
    mean_sigma: f64,
    frames: usize,
    with_gaze: usize,
}

/// Evaluates on held-out random targets: per target, frames after `settle` are
/// scored against the true target.
fn evaluate(sim: &mut Sim, tracker: &mut GazeTracker, n_targets: usize, frames: usize, settle: usize) -> Eval {
    let mut errs = Vec::new();
    let mut inside = Vec::new();
    let mut sig = Vec::new();
    let mut total = 0;
    for _ in 0..n_targets {
        let target = [sim.rng.range(0.05, 0.95), sim.rng.range(0.05, 0.95)];
        let mut t_in = 0.0;
        let mut t_n = 0.0;
        for k in 0..frames {
            let (f, b, t, blinking) = sim.next(target);
            let out = tracker.process(&f, b, t);
            if k < settle || blinking {
                continue;
            }
            total += 1;
            if let Some(g) = out.gaze {
                let d = [
                    f64::from(g.pos[0] - target[0]),
                    f64::from(g.pos[1] - target[1]),
                ];
                let c = g.cov.map(|r| r.map(f64::from));
                errs.push(d[0].hypot(d[1]));
                t_in += f64::from(u8::from(mahalanobis2(d, c) <= 4.0));
                t_n += 1.0;
                sig.push(((c[0][0] + c[1][1]) * 0.5).sqrt());
            }
        }
        if t_n > 0.0 {
            inside.push(t_in / t_n);
        }
    }
    let mut sorted = errs.clone();
    sorted.sort_by(f64::total_cmp);
    Eval {
        mean_err: errs.iter().sum::<f64>() / errs.len().max(1) as f64,
        median_err: sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN),
        coverage_2sigma: inside.iter().sum::<f64>() / inside.len().max(1) as f64,
        mean_sigma: sig.iter().sum::<f64>() / sig.len().max(1) as f64,
        frames: total,
        with_gaze: errs.len(),
    }
}

/// Calibrates, then evaluates a held-out session. `moving`: natural head motion
/// (sway, turning towards targets, roll) during both, and the held-out session
/// starts with the head 1.5 cm to the side and 3 cm closer than at calibration.
fn run_end_to_end(scene: Scene, seed: u64, moving: bool) -> (gaze_core::CalibrationReport, Eval) {
    let mut sim = Sim::new(scene, seed, 4.0);
    if !moving {
        sim.motion = [0.0; 5];
    }
    let (mut tracker, report) = calibrate(&mut sim, 30, 12);
    eprintln!(
        "calibration: model {} lambda {:.4} LOTO mean err {:.4} median {:.4} max {:.4} quality {:?}",
        report.feature_set.name(),
        report.lambda,
        report.mean_error,
        report.median_error,
        report.max_error,
        report.quality
    );
    if moving {
        sim.head_base = [1.5, 4.0, 52.0];
    }
    let ev = evaluate(&mut sim, &mut tracker, 16, 30, 12);
    eprintln!(
        "held-out: mean err {:.4} median {:.4} (normalized), 2-sigma coverage {:.3}, mean sigma {:.4}, gaze on {}/{} frames",
        ev.mean_err, ev.median_err, ev.coverage_2sigma, ev.mean_sigma, ev.with_gaze, ev.frames
    );
    (report, ev)
}

/// Tolerances. Normalized units: 0.01 ≈ 0.5 cm on a 53 cm wide screen ≈ 0.55° at
/// 55 cm; vertical errors are relative to the (shorter) screen height, ≈ 30 cm.
/// What limits accuracy here (measured with the diagnostics this test grew from):
/// * the whole screen height is only ≈ 0.075 face units of iris travel (≈ 5 px at
///   640x480, ≈ 8 px at 1280x720), so 0.1 px of pupil error is ≈ 1-2% of the height;
///   lid-dependent pupil bias when looking down adds a systematic y error;
/// * the LOTO numbers include extrapolating every edge/corner target from the others;
/// * head motion: after calibration the head keeps swaying beyond what was seen
///   during the ~13 s calibration, and the held-out session starts displaced.
///   Head rotation is compensated only through the noisy nose parallax.
///
/// The coverage band is wide because 16 targets give only ~16 independent
/// systematic errors (the per-frame noise is averaged by the filter).
///
/// These single-seed thresholds are not evidence on their own (see the seed sweeps
/// below); they are regression tripwires for the seeds they run.
fn check(report: &gaze_core::CalibrationReport, ev: &Eval, max_loto: f32, max_mean: f64, max_median: f64) {
    assert!(report.mean_error < max_loto, "calibration (LOTO) error {}", report.mean_error);
    assert!(ev.with_gaze as f64 >= 0.9 * ev.frames as f64, "gaze missing too often");
    assert!(ev.mean_err < max_mean, "held-out mean error {}", ev.mean_err);
    assert!(ev.median_err < max_median, "held-out median error {}", ev.median_err);
    check_uncertainty(ev);
}

/// Probability mass inside the 2-sigma ellipse of a 2-D Gaussian is 86.5%; the
/// lower bound catches over-confidence. There is no upper coverage bound any more:
/// the covariance is deliberately conservative (bias covariance from leave-one-target-
/// out residuals, which include extrapolating every edge target, while the held-out
/// targets are interior), and 16 targets often all fall inside (coverage 1.0 on 13 of
/// 30 seeds measured). Instead an upper bound on the reported spread catches gross
/// over-inflation: for a well-calibrated isotropic Gaussian the mean per-axis sigma is
/// 0.8x the mean 2-D error; measured 0.76-2.43x over the 20 seeds of the sweeps below.
fn check_uncertainty(ev: &Eval) {
    assert!(ev.coverage_2sigma >= 0.72, "2-sigma coverage {}", ev.coverage_2sigma);
    assert!(ev.mean_sigma < 3.0 * ev.mean_err, "sigma {} vs error {}: over-inflated", ev.mean_sigma, ev.mean_err);
}

#[test]
fn end_to_end_480p_moving_head() {
    let (report, ev) = run_end_to_end(Scene::webcam_480p(), 1, true);
    check(&report, &ev, 0.065, 0.09, 0.08);
}

/// 1280x720 (slow to render in debug builds; run with `--ignored`).
#[test]
#[ignore]
fn end_to_end_720p_moving_head() {
    let (report, ev) = run_end_to_end(Scene::webcam_720p(), 2, true);
    check(&report, &ev, 0.06, 0.085, 0.07);
}

/// Still head: the accuracy floor of the eye measurement + mapping.
#[test]
#[ignore]
fn end_to_end_720p_still_head() {
    let (report, ev) = run_end_to_end(Scene::webcam_720p(), 3, false);
    check(&report, &ev, 0.05, 0.06, 0.05);
}

/// The single-seed tests above can be passed by a lucky seed. Before the
/// raw-coefficient priors, 7 of these 10 seeds had 480p held-out mean errors of
/// 0.11-0.73 (the single-seed bound is 0.09), five of them with 2-sigma coverage of
/// 0-0.18 (spurious head-pose coefficients extrapolating once the head moved), while
/// their LOTO errors all looked fine (0.046-0.056).
///
/// Bounds: every seed below 0.1 (the worst measured: 0.087 at 480p, 0.077 at 720p),
/// the average below 0.07 (measured 0.056 and 0.059); before the priors the 480p
/// average was 0.27 and the 720p one 0.084 with a worst seed of 0.139.
fn seed_sweep(scene: Scene) {
    let mut rows = Vec::new();
    for seed in 1..=10 {
        let (report, ev) = run_end_to_end(scene, seed, true);
        rows.push((seed, report.mean_error, ev));
    }
    for (seed, loto, ev) in &rows {
        eprintln!(
            "seed {seed:2}: LOTO {loto:.4} held-out {:.4} coverage {:.3} sigma/err {:.2} gaze {}/{}",
            ev.mean_err,
            ev.coverage_2sigma,
            ev.mean_sigma / ev.mean_err,
            ev.with_gaze,
            ev.frames
        );
    }
    let avg = rows.iter().map(|r| r.2.mean_err).sum::<f64>() / rows.len() as f64;
    eprintln!("average held-out mean error {avg:.4}");
    for (seed, _, ev) in &rows {
        assert!(ev.mean_err < 0.1, "seed {seed}: held-out mean error {}", ev.mean_err);
        assert!(ev.with_gaze as f64 >= 0.9 * ev.frames as f64, "seed {seed}: gaze missing too often");
        check_uncertainty(ev);
    }
    assert!(avg < 0.07, "average held-out error {avg}");
}

#[test]
#[ignore]
fn end_to_end_480p_seed_sweep() {
    seed_sweep(Scene::webcam_480p());
}

#[test]
#[ignore]
fn end_to_end_720p_seed_sweep() {
    seed_sweep(Scene::webcam_720p());
}

/// Calibrated under steady light, used under a strong side light that swings across
/// the face (a game screen lighting one side; multiplicative and non-linear, ±50%).
/// With plain zero-mean NCC the anchor was lost on half the frames (gaze on 133/267,
/// mean error 0.13); with the plane-compensated match: 267/267, 0.069 (0.054 without
/// the light). The error bound is the unlit test's. Coverage is not asserted: it
/// falls to 0.56, because nothing in the covariance models lighting (pupil and nose
/// positions shift under the light).
#[test]
#[ignore]
fn end_to_end_480p_changing_side_light() {
    let mut sim = Sim::new(Scene::webcam_480p(), 1, 4.0);
    let (mut tracker, report) = calibrate(&mut sim, 30, 12);
    eprintln!("calibration LOTO {:.4}", report.mean_error);
    sim.side_light = 0.5;
    let ev = evaluate(&mut sim, &mut tracker, 16, 30, 12);
    eprintln!(
        "side light ±50%: held-out mean err {:.4} median {:.4}, coverage {:.3}, gaze on {}/{} frames",
        ev.mean_err, ev.median_err, ev.coverage_2sigma, ev.with_gaze, ev.frames
    );
    assert!(ev.with_gaze as f64 >= 0.9 * ev.frames as f64, "gaze on {}/{}", ev.with_gaze, ev.frames);
    assert!(ev.mean_err < 0.09, "held-out mean error {}", ev.mean_err);
}

/// Tracking continues without face boxes, follows head motion, and the pupils land
/// on the truth.
#[test]
fn tracks_without_face_boxes_and_detects_blinks() {
    let scene = Scene::webcam_480p();
    let mut rng = Rng::new(77);
    let opts = scene.render_options(4.0);
    let mut tracker = GazeTracker::default();
    let mut t = 0.0;
    let mut last: Option<FrameOutput> = None;
    for k in 0..60 {
        // Head drifts 4 cm sideways over two seconds; face box only on frame 0.
        let head = HeadPose {
            position_cm: [-2.0 + 4.0 * k as f32 / 60.0, 4.0, 55.0],
            ..HeadPose::default()
        };
        let p = scene.face_params(&head, [0.5, 0.5], &FaceParams::default());
        let (img, truth) = render_face(&p, &opts, &mut rng);
        let face = (k == 0).then_some(truth.face_box);
        let out = tracker.process(&img, face, t);
        t += 1.0 / 30.0;
        assert_eq!(out.state, TrackingState::Tracking, "frame {k}");
        for e in 0..2 {
            let pp = out.debug.pupils[e].expect("pupil");
            let tr = truth.iris_centers[e];
            let err = (pp[0] - tr[0]).hypot(pp[1] - tr[1]);
            assert!(err < 0.6, "frame {k} eye {e} pupil error {err}px");
        }
        assert!(out.observation.is_some());
        assert!(out.quality.confidence > 0.5, "confidence {}", out.quality.confidence);
        last = Some(out);
    }
    assert!(last.unwrap().observation.unwrap().features.eye_offset[0].abs() < 0.02);

    // Blink: closed eyes → blink flag, zero confidence, no observation; tracking holds.
    let head = HeadPose {
        position_cm: [2.0, 4.0, 55.0],
        ..HeadPose::default()
    };
    let p = FaceParams {
        eye_open: 0.0,
        ..scene.face_params(&head, [0.5, 0.5], &FaceParams::default())
    };
    let (img, _) = render_face(&p, &opts, &mut rng);
    let out = tracker.process(&img, None, t);
    assert!(out.quality.blink);
    assert_eq!(out.quality.confidence, 0.0);
    assert!(out.observation.is_none());
    assert_eq!(out.state, TrackingState::Tracking);
}

/// The loaded reference is found again from a face box in a "new session" (new
/// tracker), at a different head position.
#[test]
fn reacquires_stored_reference_in_new_session() {
    let mut sim = Sim::new(Scene::webcam_480p(), 5, 4.0);
    let (tracker, _) = calibrate(&mut sim, 12, 4);
    let cal = tracker.calibration().unwrap().clone();
    let mut fresh = GazeTracker::default();
    fresh.set_calibration(Calibration::from_bytes(&cal.to_bytes()).unwrap());
    sim.head_base = [-3.0, 6.0, 62.0];
    let mut tracked = 0;
    let mut gaze = 0;
    for _ in 0..30 {
        let (f, b, t, _) = sim.next([0.3, 0.6]);
        let out = fresh.process(&f, b, t);
        tracked += usize::from(out.state == TrackingState::Tracking);
        gaze += usize::from(out.gaze.is_some());
    }
    assert!(tracked >= 27, "tracked {tracked}/30");
    assert!(gaze >= 25, "gaze {gaze}/30");
}

/// Per-frame cost at 1280x720 in a calibrated steady state. Run in release:
/// `cargo test -p gaze-core --release -- --ignored --nocapture`.
#[test]
#[ignore]
fn timing_per_frame_720p() {
    let mut sim = Sim::new(Scene::webcam_720p(), 9, 4.0);
    let (mut tracker, _) = calibrate(&mut sim, 10, 3);
    // Pre-render frames so only the tracker is timed.
    let targets = [[0.2, 0.3], [0.8, 0.7], [0.5, 0.5], [0.3, 0.8]];
    let frames: Vec<_> = (0..120).map(|i| sim.next(targets[(i / 30) % 4])).collect();
    let mut times = Vec::new();
    let mut gaze = 0;
    for (f, b, t, _) in &frames {
        let start = std::time::Instant::now();
        let out = tracker.process(f, *b, *t);
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        gaze += usize::from(out.gaze.is_some());
    }
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let p95 = times[(times.len() as f64 * 0.95) as usize];
    let max = times[times.len() - 1];
    eprintln!("per-frame time at 1280x720: mean {mean:.3} ms, p95 {p95:.3} ms, max {max:.3} ms ({gaze}/{} with gaze)", frames.len());

    // The expensive states: the anchor lost while the face detector keeps reporting a
    // box (wide re-search of the stored reference on every box), and no face at all.
    // The face leaves the picture: textured junk with a face box on every 3rd frame.
    let mut rng = Rng::new(5);
    let (w, h) = (1280usize, 720usize);
    let junk = GrayImage {
        width: w as u32,
        height: h as u32,
        data: (0..w * h).map(|_| (128.0 + 40.0 * rng.normal()).clamp(0.0, 255.0) as u8).collect(),
    };
    let fb = frames.iter().find_map(|f| f.1).expect("a face box");
    let mut lost = Vec::new();
    let mut t = frames.last().unwrap().2;
    let mut states = std::collections::BTreeMap::new();
    for k in 0..120 {
        t += 1.0 / 30.0;
        let b = (k % 3 == 0).then_some(fb);
        let start = std::time::Instant::now();
        let out = tracker.process(&junk, b, t);
        lost.push(start.elapsed().as_secs_f64() * 1000.0);
        *states.entry(format!("{:?}", out.state)).or_insert(0) += 1;
    }
    lost.sort_by(f64::total_cmp);
    let lmean = lost.iter().sum::<f64>() / lost.len() as f64;
    let lp95 = lost[(lost.len() as f64 * 0.95) as usize];
    let lmax = lost[lost.len() - 1];
    eprintln!("lost/re-search frames at 1280x720: mean {lmean:.3} ms, p95 {lp95:.3} ms, max {lmax:.3} ms, states {states:?}");
    if !cfg!(debug_assertions) {
        assert!(p95 < 4.0, "p95 {p95} ms");
        assert!(lp95 < 4.0, "lost-state p95 {lp95} ms");
    }
}
