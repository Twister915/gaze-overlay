//! Headless end-to-end test of the camera pipeline on synthetic video (`gaze_core::synth`):
//! the real calibration state machine drives the pure [`Pipeline`] through the intro, 13 dots
//! with settle/collect windows and the fit, exactly as the app and worker thread would. Then:
//! accuracy on held-out gaze points, reloading the saved file, header mismatches, and that a
//! cancelled or failed calibration keeps the previous one.

use gaze_core::synth::{FaceParams, HeadPose, RenderOptions, Rng, Scene, render_face};
use gaze_types::{FaceBox, GrayImage};

use crate::backend::BackendStatus;
use crate::calibration::{CalibrationAction, CalibrationFlow, CalibrationTimings, CalibrationView, calibration_targets};
use crate::config::Config;
use crate::engine::EngineKind;
use crate::pipeline::{Fitted, Pipeline, PipelineConfig};
use crate::saved;

pub(crate) const CAMERA: &str = "Synthetic Cam";
pub(crate) const MONITOR: [u32; 2] = [2560, 1440];

/// Synthetic webcam (after gaze-core's end-to-end test): a head that sways slowly, turns a
/// little towards what it looks at and blinks now and then. The OS face detector is the
/// ground-truth face box with a few pixels of jitter, delivered only when the pipeline asks.
pub(crate) struct Sim {
    scene: Scene,
    base: FaceParams,
    opts: RenderOptions,
    rng: Rng,
    t: f64,
    phase: [f32; 6],
    blink_left: u32,
    blink_prob: f32,
    /// Render no face at all (user away / camera covered).
    away: bool,
    /// Render no face for this many more frames.
    away_frames: u32,
}

impl Sim {
    pub(crate) fn new(seed: u64) -> Self {
        Self::with_scene(seed, Scene::webcam_480p())
    }

    pub(crate) fn with_scene(seed: u64, scene: Scene) -> Self {
        let mut rng = Rng::new(seed);
        let phase = [0; 6].map(|_| rng.range(0.0, std::f32::consts::TAU));
        Self { scene, base: FaceParams::default(), opts: scene.render_options(3.0), rng, t: 100.0, phase, blink_left: 0, blink_prob: 0.0, away: false, away_frames: 0 }
    }

    fn head(&self, target: [f32; 2]) -> HeadPose {
        let t = self.t as f32;
        let p = &self.phase;
        let mut h = HeadPose {
            position_cm: [0.6 * (0.31 * t + p[0]).sin(), 4.0 + 0.4 * (0.23 * t + p[1]).sin(), 55.0 + 1.5 * (0.17 * t + p[2]).sin()],
            ..HeadPose::default()
        };
        let dir = self.scene.direction_to(&h, target);
        h.yaw = 0.15 * dir[0] + 0.02 * (0.29 * t + p[3]).sin();
        h.pitch = 0.1 * dir[1] + 0.015 * (0.37 * t + p[4]).sin();
        h.roll = 0.02 * (0.21 * t + p[5]).sin();
        h
    }

    /// The next frame (30 fps) looking at `target`, with the detector's box for it.
    pub(crate) fn next(&mut self, target: [f32; 2]) -> (GrayImage, Option<FaceBox>, f64) {
        let t = self.t;
        self.t += 1.0 / 30.0;
        if self.away || self.away_frames > 0 {
            self.away_frames = self.away_frames.saturating_sub(1);
            let [w, h] = self.scene.image_size;
            return (GrayImage { width: w, height: h, data: vec![90; (w * h) as usize] }, None, t);
        }
        let head = self.head(target);
        let mut params = self.scene.face_params(&head, target, &self.base);
        if self.blink_left == 0 && self.rng.uniform() < self.blink_prob {
            self.blink_left = 3;
        }
        if self.blink_left > 0 {
            params.eye_open = if self.blink_left == 2 { 0.0 } else { 0.3 };
            self.blink_left -= 1;
        }
        let (img, truth) = render_face(&params, &self.opts, &mut self.rng);
        let b = truth.face_box;
        let s = 1.0 + 0.03 * self.rng.normal();
        let face = FaceBox { x: b.x + 3.0 * self.rng.normal(), y: b.y + 3.0 * self.rng.normal(), w: b.w * s, h: b.h * s };
        (img, Some(face), t)
    }

    /// Feeds one frame to the pipeline the way the worker does (face box only when due).
    pub(crate) fn feed(&mut self, p: &mut Pipeline, target: [f32; 2]) -> crate::pipeline::FrameEvents {
        let (img, face, t) = self.next(target);
        let face = if p.needs_face(t) { face } else { None };
        p.process(&img, face, t)
    }
}

pub(crate) fn new_pipeline() -> Pipeline {
    let mut p = Pipeline::new(PipelineConfig::default(), MONITOR);
    p.set_camera(CAMERA);
    p
}

/// Runs a full calibration with the app's real flow and default timings. `cancel_at` may stop
/// the run early (returns true = cancel now). A successful fit is committed (the shell took it).
fn run_calibration(p: &mut Pipeline, sim: &mut Sim, seed: u64, cancel_at: impl FnMut(&CalibrationFlow) -> bool) -> Option<Result<Fitted, String>> {
    p.begin_calibration();
    let r = match run_dots(p, sim, seed, cancel_at)? {
        Ok(()) => p.finish_calibration(),
        Err(e) => Err(e),
    };
    if r.is_ok() {
        assert!(!p.is_calibrated() && p.has_uncommitted_calibration(), "not active before the shell accepts it");
        assert!(p.commit_calibration());
    }
    Some(r)
}

/// Shows the intro and every dot of a run already begun (`begin_calibration`), feeding the
/// pipeline the user's view, with the first dot waiting for the head reference like the app.
/// `Some(Ok(()))` = ready to fit, `Some(Err(_))` = early failure (run cancelled), `None` =
/// cancelled by `cancel_at`.
pub(crate) fn run_dots(p: &mut Pipeline, sim: &mut Sim, seed: u64, cancel_at: impl FnMut(&CalibrationFlow) -> bool) -> Option<Result<(), String>> {
    run_dots_logged(p, sim, seed, cancel_at, &mut Vec::new())
}

/// [`run_dots`], also logging the flow phase of every frame.
fn run_dots_logged(
    p: &mut Pipeline,
    sim: &mut Sim,
    seed: u64,
    mut cancel_at: impl FnMut(&CalibrationFlow) -> bool,
    phases: &mut Vec<crate::calibration::Phase>,
) -> Option<Result<(), String>> {
    let cfg = Config::default();
    let targets = calibration_targets(cfg.calibration.points, cfg.calibration.margin, seed);
    assert_eq!(targets.len(), 13);
    let mut flow = CalibrationFlow::new(targets, CalibrationTimings::from_config(&cfg.calibration), sim.t)
        .with_reference_wait(crate::messages::no_eyes(&p.config().preview_key), !p.config().abort_without_eyes);
    sim.blink_prob = 0.02;
    loop {
        let now = sim.t;
        // What the app does on every poll: the backend's level signal ends the wait.
        if flow.is_waiting_for_reference() && p.has_reference() {
            assert!(flow.reference_ready(now));
        }
        for a in flow.update(now) {
            match a {
                CalibrationAction::BeginTarget { index, pos } => p.begin_target(index, pos),
                CalibrationAction::EndTarget { index } => {
                    if let Some(e) = p.end_target(index) {
                        p.cancel_calibration();
                        return Some(Err(e));
                    }
                }
                CalibrationAction::Finish => return Some(Ok(())),
                CalibrationAction::StartReference => p.begin_reference(),
                CalibrationAction::BeginHeadMovement { index, pos } => p.begin_head_movement(index, pos),
                CalibrationAction::EndHeadMovement => p.end_head_movement(),
                CalibrationAction::CancelBackend => {
                    p.cancel_calibration();
                    return Some(Err(flow.result().cloned().expect("a reason").expect_err("a failure")));
                }
                CalibrationAction::Closed => unreachable!(),
            }
        }
        phases.push(flow.phase());
        if cancel_at(&flow) {
            for a in flow.cancel(now) {
                if let CalibrationAction::EndTarget { index } = a {
                    let _ = p.end_target(index);
                }
            }
            p.cancel_calibration();
            return None;
        }
        // The user reads the intro card in the middle of the screen, then follows the dot.
        let look = match flow.view(now) {
            CalibrationView::Target { pos, .. } | CalibrationView::HeadMovement { pos, .. } => pos,
            _ => [0.5, 0.5],
        };
        let ev = sim.feed(p, look);
        assert!(ev.estimate.is_none(), "no heatmap estimates while calibrating");
    }
}

struct Eval {
    mean_err: f64,
    frames: usize,
    with_gaze: usize,
    last_status: BackendStatus,
}

/// Looks at `n` random held-out points for 1 s each; scores estimates after 0.4 s.
fn evaluate(p: &mut Pipeline, sim: &mut Sim, n: usize, settle_frames: usize) -> Eval {
    // Let tracking (re)acquire first.
    for _ in 0..settle_frames {
        sim.feed(p, [0.5, 0.5]);
    }
    let mut errs = Vec::new();
    let mut frames = 0;
    let mut last_status = BackendStatus::Starting;
    for _ in 0..n {
        let target = [sim.rng.range(0.1, 0.9), sim.rng.range(0.1, 0.9)];
        for k in 0..30 {
            let ev = sim.feed(p, target);
            last_status = ev.status.clone();
            if k < 12 {
                continue;
            }
            frames += 1;
            if let Some(g) = ev.estimate {
                assert!(g.confidence >= p.config().min_confidence);
                assert!((g.timestamp - (sim.t - 1.0 / 30.0)).abs() < 1e-9, "estimates carry the frame time");
                errs.push(f64::from(g.pos[0] - target[0]).hypot(f64::from(g.pos[1] - target[1])));
            }
        }
    }
    Eval { mean_err: errs.iter().sum::<f64>() / errs.len().max(1) as f64, frames, with_gaze: errs.len(), last_status }
}

fn assert_accurate(e: &Eval, what: &str) {
    eprintln!("{what}: held-out mean error {:.4}, gaze on {}/{} frames, status {:?}", e.mean_err, e.with_gaze, e.frames, e.last_status);
    assert!(e.with_gaze as f64 >= 0.7 * e.frames as f64, "{what}: gaze missing too often ({}/{})", e.with_gaze, e.frames);
    assert!(e.mean_err < 0.12, "{what}: held-out mean error {}", e.mean_err);
    assert_eq!(e.last_status, BackendStatus::Tracking, "{what}");
}

#[test]
fn calibration_end_to_end_on_synthetic_video() {
    let mut sim = Sim::new(7);
    let mut p = new_pipeline();

    // Before any calibration: tracking, but no gaze and "needs calibration".
    for _ in 0..30 {
        let ev = sim.feed(&mut p, [0.5, 0.5]);
        assert!(ev.estimate.is_none());
    }
    assert_eq!(sim.feed(&mut p, [0.5, 0.5]).status, BackendStatus::NeedsCalibration);

    // 1. Full calibration through the real flow.
    let fitted = run_calibration(&mut p, &mut sim, 1, |_| false).expect("ran to the end").expect("calibration succeeds");
    let s = &fitted.summary;
    eprintln!(
        "calibration: shown error {:.4} ({:?}), LOTO {:.4}, nested {:?}, {}/{} dots",
        s.mean_error, s.grade, fitted.loto_error, fitted.nested_error, s.points_used, s.points_total
    );
    // The card shows the honest (nested) estimate when it was affordable, else the fit's own.
    assert_eq!(s.mean_error, fitted.nested_error.unwrap_or(fitted.loto_error));
    assert_eq!(s.grade, crate::backend::CalibrationGrade::from_mean_error(s.mean_error));
    assert_eq!(s.points_total, 13);
    assert!(s.points_used >= 10, "{s:?}");
    assert!(s.mean_error < 0.1, "{s:?}");
    assert!(p.is_calibrated() && !p.is_calibrating());
    assert_eq!(
        fitted.context,
        saved::CalibrationContext { engine: EngineKind::Classical, camera: CAMERA.into(), frame_size: [640, 480], monitor_size: MONITOR }
    );
    let first = evaluate(&mut p, &mut sim, 6, 5);
    assert_accurate(&first, "after calibration");

    // 2. The saved bytes reload into an equivalent pipeline.
    let (ctx, _) = saved::decode(&fitted.file).expect("valid header");
    assert_eq!(ctx, fitted.context);
    let mut reloaded = new_pipeline();
    assert_eq!(reloaded.load_saved(&fitted.file).expect("loads"), fitted.context);
    assert!(!reloaded.is_calibrated(), "activated only once the frame size is known");
    let again = evaluate(&mut reloaded, &mut sim, 6, 30);
    assert!(reloaded.is_calibrated());
    assert_accurate(&again, "reloaded");

    // 3. A header that does not match this setup is not used.
    let mut other_monitor = Pipeline::new(PipelineConfig::default(), [1920, 1080]);
    other_monitor.set_camera(CAMERA);
    other_monitor.load_saved(&fitted.file).expect("file itself is fine");
    let mut other_camera = new_pipeline();
    other_camera.set_camera("Another Cam");
    other_camera.load_saved(&fitted.file).expect("file itself is fine");
    for q in [&mut other_monitor, &mut other_camera] {
        let mut last = None;
        for _ in 0..40 {
            let ev = sim.feed(q, [0.5, 0.5]);
            assert!(ev.estimate.is_none(), "mismatched calibration must not produce gaze");
            last = Some(ev.status);
        }
        assert!(!q.is_calibrated());
        assert_eq!(last, Some(BackendStatus::NeedsCalibration));
    }
    // ...and becomes active when the setup matches again (monitor switched back).
    other_monitor.set_monitor(MONITOR);
    sim.feed(&mut other_monitor, [0.5, 0.5]);
    assert!(other_monitor.is_calibrated());
    // A different capture size (e.g. a 720p calibration after the switch to automatic 1080p)
    // is the same plain "needs calibration" state: the file loads, is not used, no error.
    let mut other_size = new_pipeline();
    other_size.load_saved(&fitted.file).expect("file itself is fine");
    let mut last = None;
    for _ in 0..40 {
        let (img, face, t) = sim.next([0.5, 0.5]);
        // The same picture on a larger canvas: 720x540 instead of 640x480.
        let (w, h) = (720usize, 540usize);
        let mut data = vec![img.data[0]; w * h];
        for y in 0..img.height as usize {
            let src = &img.data[y * img.width as usize..(y + 1) * img.width as usize];
            data[y * w..y * w + src.len()].copy_from_slice(src);
        }
        let big = GrayImage { width: w as u32, height: h as u32, data };
        let ev = other_size.process(&big, face, t);
        assert!(ev.estimate.is_none(), "a calibration for another frame size must not produce gaze");
        last = Some(ev.status);
    }
    assert!(!other_size.is_calibrated());
    assert_eq!(last, Some(BackendStatus::NeedsCalibration));
    // A calibration made by the other tracker loads (the file is fine) but is never activated:
    // the same plain "needs calibration" state.
    let (_, blob) = saved::decode(&fitted.file).unwrap();
    let landmark_file = saved::encode(&saved::CalibrationContext { engine: EngineKind::Landmarks, ..fitted.context.clone() }, blob);
    let mut other_engine = new_pipeline();
    assert_eq!(other_engine.load_saved(&landmark_file).expect("file itself is fine").engine, EngineKind::Landmarks);
    let mut last = None;
    for _ in 0..40 {
        let ev = sim.feed(&mut other_engine, [0.5, 0.5]);
        assert!(ev.estimate.is_none(), "another tracker's calibration must not produce gaze");
        last = Some(ev.status);
    }
    assert!(!other_engine.is_calibrated());
    assert_eq!(last, Some(BackendStatus::NeedsCalibration));
    // A file saved before the header recorded the tracker (version 1) is the classical
    // tracker's and is used as before.
    let mut v1 = fitted.file[..8].to_vec();
    v1.extend_from_slice(&saved::VERSION_1.to_le_bytes());
    v1.extend_from_slice(&fitted.file[16..]);
    let mut old_file = new_pipeline();
    assert_eq!(old_file.load_saved(&v1).expect("version 1 loads"), fitted.context);
    sim.feed(&mut old_file, [0.5, 0.5]);
    assert!(old_file.is_calibrated());

    // 4. Cancel half-way keeps the previous calibration.
    let mut dots = 0;
    let r = run_calibration(&mut p, &mut sim, 2, |f| {
        if matches!(f.phase(), crate::calibration::Phase::Collect(_)) {
            dots += 1;
        }
        dots > 60 // a few dots in
    });
    assert!(r.is_none(), "cancelled");
    assert!(p.is_calibrated() && !p.is_calibrating());
    assert_accurate(&evaluate(&mut p, &mut sim, 4, 30), "after cancel");

    // 5. A failed calibration keeps the previous one too: (a) eyes never found.
    sim.away = true;
    let r = run_calibration(&mut p, &mut sim, 3, |_| false).expect("ends early");
    let msg = r.expect_err("no face, no calibration");
    assert!(msg.starts_with("Couldn't find your eyes") && msg.contains("Ctrl+Alt+P"), "{msg}");
    sim.away = false;
    assert!(p.is_calibrated());
    assert_accurate(&evaluate(&mut p, &mut sim, 4, 30), "after a run without eyes");

    // (b) the fit itself fails (face gone after the first dot: too few usable dots).
    p.begin_calibration();
    for _ in 0..10 {
        sim.feed(&mut p, [0.5, 0.5]);
    }
    p.begin_target(0, [0.5, 0.5]);
    for _ in 0..40 {
        sim.feed(&mut p, [0.5, 0.5]);
    }
    assert_eq!(p.end_target(0), None, "reference captured at the first dot");
    sim.away = true;
    for i in 1..13 {
        p.begin_target(i, [0.1 + 0.06 * i as f32, 0.3]);
        for _ in 0..3 {
            sim.feed(&mut p, [0.5, 0.5]);
        }
        assert_eq!(p.end_target(i), None);
    }
    let err = p.finish_calibration().expect_err("too few dots");
    assert!(err.contains("of 13 dots gave usable eye data"), "{err}");
    sim.away = false;
    assert!(p.is_calibrated());
    assert_accurate(&evaluate(&mut p, &mut sim, 4, 30), "after a failed fit");
}

/// The first dot holds until the head reference is captured (the first live run gave up after
/// one second), gives up only after `reference_timeout_seconds`, and never gives up in
/// raw-recording runs.
#[test]
fn first_dot_waits_for_the_head_reference() {
    use crate::calibration::Phase;
    let waited = |phases: &[Phase]| phases.iter().filter(|p| **p == Phase::WaitReference).count();
    let fps = 30.0;
    let timings = CalibrationTimings::from_config(&Config::default().calibration);
    let mut sim = Sim::new(21);
    let mut p = new_pipeline();
    for _ in 0..30 {
        sim.feed(&mut p, [0.5, 0.5]);
    }

    // (a) Face in view: the reference arrives quickly and the run completes.
    p.begin_calibration();
    let mut phases = Vec::new();
    assert_eq!(run_dots_logged(&mut p, &mut sim, 1, |_| false, &mut phases), Some(Ok(())));
    let w = waited(&phases);
    eprintln!("reference wait with the face in view: {w} frames");
    assert!((1..30).contains(&w), "{w} frames waiting");
    assert!(p.finish_calibration().is_ok());
    assert!(p.commit_calibration());

    // (b) The face shows up 4 s into the wait: the dot is still there and the run completes.
    let before_wait = ((timings.intro + timings.travel) * fps) as u32;
    sim.away_frames = before_wait + 120;
    p.begin_calibration();
    phases.clear();
    assert_eq!(run_dots_logged(&mut p, &mut sim, 2, |_| false, &mut phases), Some(Ok(())));
    let w = waited(&phases);
    eprintln!("reference wait with the face arriving late: {w} frames");
    assert!((110..300).contains(&w), "{w} frames waiting");
    let collected = |phases: &[Phase]| {
        let mut dots: Vec<usize> = phases.iter().filter_map(|p| if let Phase::Collect(i) = p { Some(*i) } else { None }).collect();
        dots.dedup();
        dots.len()
    };
    assert_eq!(collected(&phases), 13);
    assert!(p.finish_calibration().is_ok(), "a late reference is as good as an early one");
    assert!(p.commit_calibration());

    // (c) Never: the run gives up after the timeout with the no-eyes message; the previous
    // calibration stays.
    sim.away = true;
    p.begin_calibration();
    phases.clear();
    let msg = run_dots_logged(&mut p, &mut sim, 3, |_| false, &mut phases).expect("ends").expect_err("no eyes");
    assert!(msg.starts_with("Couldn't find your eyes") && msg.contains("Ctrl+Alt+P"), "{msg}");
    let w = waited(&phases) as f64;
    assert!((w - timings.reference_timeout * fps).abs() <= 2.0, "{w} frames waiting");
    assert_eq!(collected(&phases), 0);
    assert!(p.is_calibrated() && !p.is_calibrating());

    // (d) Cancelled while waiting: nothing was collected, the previous calibration stays.
    p.begin_calibration();
    phases.clear();
    assert_eq!(run_dots_logged(&mut p, &mut sim, 4, |f| f.is_waiting_for_reference(), &mut phases), None);
    assert!(p.is_calibrated() && !p.is_calibrating());

    // (e) Raw-recording runs show every dot without a reference; the fit fails at the end.
    let mut raw = Pipeline::new(PipelineConfig { abort_without_eyes: false, ..PipelineConfig::default() }, MONITOR);
    raw.set_camera(CAMERA);
    raw.begin_calibration();
    phases.clear();
    assert_eq!(run_dots_logged(&mut raw, &mut sim, 5, |_| false, &mut phases), Some(Ok(())));
    assert_eq!(collected(&phases), 13);
    let err = raw.finish_calibration().expect_err("no eyes, no fit");
    assert!(err.starts_with("Couldn't find your eyes"), "{err}");
}

/// "Reset calibration" leaves the tracker uncalibrated (a run in progress cancelled), and the
/// saved calibration is not reinstalled afterwards.
#[test]
fn reset_forgets_the_calibration() {
    let mut sim = Sim::new(31);
    let mut p = new_pipeline();
    for _ in 0..30 {
        sim.feed(&mut p, [0.5, 0.5]);
    }
    let fitted = run_calibration(&mut p, &mut sim, 1, |_| false).expect("ran").expect("fits");
    assert!(fitted.summary.notes.is_empty() && fitted.pool.is_none(), "the classical tracker keeps no runs");
    sim.feed(&mut p, [0.5, 0.5]);
    assert!(p.is_calibrated());
    // Mid-run: cancelled, and nothing comes back.
    p.begin_calibration();
    sim.feed(&mut p, [0.5, 0.5]);
    p.reset_calibration();
    assert!(!p.is_calibrating() && !p.has_uncommitted_calibration());
    for _ in 0..10 {
        sim.feed(&mut p, [0.5, 0.5]);
    }
    assert!(!p.is_calibrated(), "the reset calibration stays gone");
    // A new calibration works as usual.
    run_calibration(&mut p, &mut sim, 2, |_| false).expect("ran").expect("fits");
    sim.feed(&mut p, [0.5, 0.5]);
    assert!(p.is_calibrated());
}

/// The automatic camera mode gives 1080p frames: the pipeline tracks them (head reference,
/// eyes, preview at a third of the size) and the per-frame time is printed for
/// `cargo test --release ... -- --nocapture` (no timing assertion; debug builds are slow).
#[test]
fn pipeline_tracks_1080p_frames() {
    // The 720p scene's camera at 1.5x the resolution (same field of view).
    let scene = Scene { image_size: [1920, 1080], focal_px: 914.0 * 1.5, ..Scene::webcam_720p() };
    let mut sim = Sim::with_scene(21, scene);
    let mut p = new_pipeline();
    p.set_preview_enabled(true);
    p.set_capture_info(Some("1920x1080 30 fps".into()));
    let mut busy = std::time::Duration::ZERO;
    let mut previews = Vec::new();
    let mut statuses = Vec::new();
    let n = 45;
    for _ in 0..n {
        let (img, face, t) = sim.next([0.5, 0.5]);
        let face = if p.needs_face(t) { face } else { None };
        let start = std::time::Instant::now();
        let ev = p.process(&img, face, t);
        busy += start.elapsed();
        statuses.push(ev.status);
        previews.extend(ev.preview);
    }
    // Not calibrated: tracking shows as "needs calibration" once the eyes are found.
    assert_eq!(statuses.last(), Some(&BackendStatus::NeedsCalibration), "{statuses:?}");
    let pv = previews.last().expect("previews while enabled");
    assert_eq!((pv.image.width, pv.image.height), (640, 360), "downscaled by 3 for the preview");
    assert!(pv.info.starts_with("1920x1080 30 fps · "), "{}", pv.info);
    println!("1080p pipeline: {:.2} ms per frame over {n} frames ({} previews)", busy.as_secs_f64() * 1e3 / n as f64, previews.len());
}
