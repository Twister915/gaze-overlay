//! The landmark engine with the real model on a recorded raw session (`recordings/gaze-raw-*`,
//! luma frames read in place), through the pipeline's calibration protocol as the app drives it:
//! reference at the first dot, thirteen dots, fit, commit, save, reload into a fresh pipeline,
//! estimates. Skips (with a note) when the model or the recordings are not present.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gaze_types::{FaceBox, GrayImage};

use crate::engine::{DEFAULT_LANDMARK_MODEL, EngineKind, PoolOutcome, find_model_here};
use crate::engine_landmarks;
use crate::pipeline::{Pipeline, PipelineConfig};
use crate::saved;

const CAMERA: &str = "recorded camera";
const MONITOR: [u32; 2] = [1920, 1080];

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Row {
    t: f64,
    phase: String,
    dot: Option<(usize, [f32; 2])>,
    face: Option<FaceBox>,
    file: PathBuf,
}

fn read_rows(dir: &Path) -> Option<Vec<Row>> {
    let text = std::fs::read_to_string(dir.join("frames.csv")).ok()?;
    let mut lines = text.lines();
    let header: HashMap<&str, usize> = lines.next()?.split(',').enumerate().map(|(i, h)| (h.trim(), i)).collect();
    let mut rows = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        let get = |name: &str| header.get(name).and_then(|&i| f.get(i)).map(|s| s.trim()).filter(|s| !s.is_empty());
        let num = |name: &str| get(name).and_then(|s| s.parse::<f64>().ok());
        let (Some(t), Some(file)) = (num("t"), get("frame_file")) else { continue };
        let face = match (num("face_x"), num("face_y"), num("face_w"), num("face_h")) {
            (Some(x), Some(y), Some(w), Some(h)) => Some(FaceBox { x: x as f32, y: y as f32, w: w as f32, h: h as f32 }),
            _ => None,
        };
        let dot = match (num("dot_index"), num("dot_x"), num("dot_y")) {
            (Some(i), Some(x), Some(y)) => Some((i as usize, [x as f32, y as f32])),
            _ => None,
        };
        rows.push(Row { t, phase: get("phase").unwrap_or("").to_string(), dot, face, file: dir.join(file) });
    }
    Some(rows)
}

fn read_pgm(path: &Path) -> GrayImage {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut pos = 0;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while b.get(pos).is_some_and(u8::is_ascii_whitespace) {
            pos += 1;
        }
        if b.get(pos) == Some(&b'#') {
            while b.get(pos).is_some_and(|&c| c != b'\n') {
                pos += 1;
            }
            continue;
        }
        let s = pos;
        while b.get(pos).is_some_and(|c| !c.is_ascii_whitespace()) {
            pos += 1;
        }
        assert!(s < pos, "{}: truncated header", path.display());
        tokens.push(String::from_utf8_lossy(&b[s..pos]).into_owned());
    }
    let n = |i: usize| tokens[i].parse::<u32>().expect("PGM header");
    assert!(tokens[0] == "P5" && n(3) == 255, "{}: not an 8-bit PGM", path.display());
    let (w, h) = (n(1), n(2));
    let data = b[pos + 1..pos + 1 + (w * h) as usize].to_vec();
    GrayImage::from_raw(w, h, data).expect("PGM size")
}

/// The first raw session (by name) with thirteen collected dots and a reference phase.
fn pick_session(root: &Path) -> Option<(PathBuf, Vec<Row>)> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("gaze-raw-")))
        .collect();
    dirs.sort();
    dirs.into_iter().find_map(|d| {
        let rows = read_rows(&d)?;
        let mut dots: Vec<usize> = rows.iter().filter(|r| r.phase == "collect").filter_map(|r| r.dot.map(|(i, _)| i)).collect();
        dots.sort_unstable();
        dots.dedup();
        (dots.len() == 13 && rows.iter().any(|r| r.phase == "wait_reference")).then_some((d, rows))
    })
}

/// The face box for frame `i` when the pipeline asks for one: the row's own, else the nearest
/// recorded one within half a second (the recording ran detection at the classical cadence).
fn face_for(rows: &[Row], i: usize) -> Option<FaceBox> {
    rows[i].face.or_else(|| {
        rows.iter()
            .filter_map(|r| r.face.map(|b| ((r.t - rows[i].t).abs(), b)))
            .filter(|(dt, _)| *dt <= 0.5)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, b)| b)
    })
}

/// The fit's time on real observations (appearance patches included), at the recorded sample
/// count and at six times it (each sample repeated, as six pooled runs would give): the shell
/// waits 20 s for it. Run with `--nocapture` to see the numbers.
#[test]
fn landmark_fit_time_on_recorded_samples() {
    let model = find_model_here(None).found.unwrap_or_else(|| repo().join(DEFAULT_LANDMARK_MODEL));
    if !model.is_file() {
        eprintln!("skipping: no landmark model at {}", model.display());
        return;
    }
    let Some((dir, rows)) = pick_session(&repo().join("recordings")) else {
        eprintln!("skipping: no recorded raw session with thirteen dots under recordings/");
        return;
    };
    let cfg = PipelineConfig::default();
    let mut tracker = gaze_landmarks::LandmarkGazeTracker::new(&model, engine_landmarks::tracker_config(&cfg)).expect("model loads");
    let mut samples = Vec::new();
    let mut reference = None;
    let mut started = false;
    for (i, r) in rows.iter().enumerate().filter(|(_, r)| r.phase == "wait_reference" || r.phase == "collect") {
        if !started {
            tracker.begin_reference_capture();
            started = true;
        }
        let face = if tracker.detector().is_tracking() { None } else { face_for(&rows, i) };
        let out = tracker.process(&read_pgm(&r.file), face, r.t);
        if let Some(n) = out.new_reference {
            reference = Some(n);
        }
        if let (true, Some((_, dot)), Some(o), true) = (r.phase == "collect", r.dot, out.observation, reference.is_some()) {
            samples.push((dot, o));
        }
    }
    let reference = reference.expect("a reference");
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    for copies in [1, 6] {
        let mut b = gaze_landmarks::LandmarkCalibrationBuilder::new(reference, engine_landmarks::calibration_config(&cfg));
        for k in 0..copies {
            for (dot, o) in &samples {
                let o = gaze_landmarks::LandmarkObservation { timestamp: o.timestamp + 1000.0 * f64::from(k), ..*o };
                b.add_sample(*dot, &o).expect("same reference");
            }
        }
        let t = std::time::Instant::now();
        let fit = engine_landmarks::fit_builder(&b).expect("fits");
        let secs = t.elapsed().as_secs_f64();
        eprintln!(
            "{name}: fit on {} samples x {copies}: {secs:.2} s ({} model, LOTO {:.4}, nested {:?})",
            samples.len(),
            fit.model,
            fit.loto_error,
            fit.nested_error
        );
        assert!(secs < 10.0, "fit took {secs:.1} s; the shell waits 20 s");
    }
}

/// Runs one recorded calibration through `p` as the app drives it (reference at the first dot,
/// the dots as recorded, fit), with the recording's times shifted by `t0`. Returns the fit and
/// the last time fed.
fn calibrate_on(p: &mut Pipeline, rows: &[Row], t0: f64) -> (Result<crate::pipeline::Fitted, String>, f64) {
    p.begin_calibration();
    let (mut reference_started, mut current, mut collected) = (false, None::<usize>, false);
    let mut last_t = t0;
    for (i, r) in rows.iter().enumerate() {
        match (r.phase.as_str(), r.dot) {
            ("wait_reference", _) if !reference_started => {
                p.begin_reference();
                reference_started = true;
            }
            ("collect", Some((d, pos))) => {
                if current != Some(d) {
                    if let Some(c) = current {
                        p.end_target(c);
                    }
                    p.begin_target(d, pos);
                    current = Some(d);
                    collected = true;
                }
            }
            ("collect", None) => {}
            _ => {
                if let Some(c) = current.take() {
                    p.end_target(c);
                }
                if collected && r.phase == "computing" {
                    break;
                }
            }
        }
        last_t = t0 + r.t;
        let face = if p.needs_face(last_t) { face_for(rows, i) } else { None };
        p.process(&read_pgm(&r.file), face, last_t);
    }
    if let Some(c) = current {
        p.end_target(c);
    }
    (p.finish_calibration().map_err(|e| e.to_string()), last_t)
}

/// A quick re-centre on the first `dots` collected dots of a recorded run (times shifted by
/// `t0`), as the app drives it. Returns the result and the last time fed.
type TouchUpResult = Result<(crate::backend::CalibrationSummary, Option<Vec<u8>>), String>;

fn touch_up_on(p: &mut Pipeline, rows: &[Row], t0: f64, dots: usize) -> (TouchUpResult, f64) {
    p.begin_touch_up().expect("a calibration to correct");
    assert!(p.is_touching_up());
    // (recorded dot, index shown) of the dot collecting.
    let (mut current, mut shown, mut last_t) = (None::<(usize, usize)>, 0, t0);
    for (i, r) in rows.iter().enumerate().filter(|(_, r)| r.phase == "collect") {
        let Some((d, pos)) = r.dot else { continue };
        if current.map(|c| c.0) != Some(d) {
            if let Some((_, k)) = current.take() {
                assert_eq!(p.end_target(k), None);
            }
            if shown == dots {
                break;
            }
            p.begin_target(shown, pos);
            current = Some((d, shown));
            shown += 1;
        }
        last_t = t0 + r.t;
        let face = if p.needs_face(last_t) { face_for(rows, i) } else { None };
        p.process(&read_pgm(&r.file), face, last_t);
    }
    if let Some((_, k)) = current {
        p.end_target(k);
    }
    (p.finish_touch_up(), last_t)
}

/// Rows of the named session under recordings/, when it is there with thirteen dots.
fn session(name: &str) -> Option<Vec<Row>> {
    let rows = read_rows(&repo().join("recordings").join(name))?;
    let mut dots: Vec<usize> = rows.iter().filter(|r| r.phase == "collect").filter_map(|r| r.dot.map(|(i, _)| i)).collect();
    dots.sort_unstable();
    dots.dedup();
    (dots.len() == 13).then_some(rows)
}

/// Two recorded runs from the same camera position as two successive calibrations pool into
/// two runs; a third recording of that position is tracked with the pooled calibration; a run
/// recorded with the camera elsewhere starts a fresh set. Run with `--nocapture` for the
/// numbers (the decision's numbers are in the log line, see `fit_pooled`).
#[test]
fn landmark_runs_pool_across_recorded_sessions() {
    let model = find_model_here(None).found.unwrap_or_else(|| repo().join(DEFAULT_LANDMARK_MODEL));
    if !model.is_file() {
        eprintln!("skipping: no landmark model at {}", model.display());
        return;
    }
    let names = ["gaze-raw-20261215-043042", "gaze-raw-20261215-043348", "gaze-raw-20261215-043128", "gaze-raw-20261215-043610"];
    let Some(sessions) = names.iter().map(|n| session(n)).collect::<Option<Vec<_>>>() else {
        eprintln!("skipping: the recordings {names:?} are not all under recordings/");
        return;
    };
    let cfg = PipelineConfig::default();
    let mut p = Pipeline::with_engine(cfg.clone(), engine_landmarks::load(&model, &cfg).expect("model loads"), MONITOR);
    p.set_camera(CAMERA);
    let mut t0 = 0.0;
    let mut outcomes = Vec::new();
    let mut last_file = Vec::new();
    for (k, rows) in [&sessions[0], &sessions[1]].into_iter().enumerate() {
        let started = std::time::Instant::now();
        let (fitted, end) = calibrate_on(&mut p, rows, t0);
        let fitted = fitted.unwrap_or_else(|e| panic!("calibration {} failed: {e}", names[k]));
        eprintln!(
            "{}: error {:.4} (LOTO {:.4}, nested {:?}) in {:.1} s; {:?}; notes {:?}",
            names[k],
            fitted.summary.mean_error,
            fitted.loto_error,
            fitted.nested_error,
            started.elapsed().as_secs_f64(),
            fitted.pool,
            fitted.summary.notes
        );
        assert!(p.commit_calibration());
        outcomes.push(fitted.pool);
        last_file = fitted.file;
        t0 = end + 10.0;
    }
    assert_eq!(outcomes[0], Some(PoolOutcome { earlier: 0, total: 1, fresh_start: false, run_out_error: None }));
    assert_eq!(outcomes[1], Some(PoolOutcome { earlier: 1, total: 2, fresh_start: false, run_out_error: outcomes[1].and_then(|p| p.run_out_error) }), "same camera: pooled");
    let pool_file = p.pool_file().expect("a pool file");
    let (ctx, blob) = saved::decode(&pool_file).expect("pool file decodes");
    assert_eq!((ctx.engine, ctx.frame_size), (EngineKind::Landmarks, [1920, 1080]));
    let pool = crate::landmark_pool::RunPool::from_bytes(blob).expect("pool decodes");
    assert_eq!(pool.len(), 2);
    assert!(pool.runs().iter().all(|r| r.setup.is_some()), "each run keeps its camera set-up signature");

    // A start with the other head movement setting refits the saved runs (no recalibration),
    // a start with the same one keeps the file, and without the runs the file is kept too.
    let posture_of = |file: &[u8]| {
        let (_, blob) = saved::decode(file).expect("decodes");
        gaze_landmarks::LandmarkCalibration::from_bytes(blob).expect("calibration").posture_model()
    };
    assert_eq!(posture_of(&last_file), gaze_landmarks::PostureModel::STEADY, "the default");
    let mut sharp_file = None;
    for (setting, with_pool, refits) in [
        (crate::config::PostureModelSetting::Sharp, true, true),
        (crate::config::PostureModelSetting::Steady, true, false),
        (crate::config::PostureModelSetting::Sharp, false, false),
    ] {
        let c = PipelineConfig { posture_model: setting, ..cfg.clone() };
        let mut q = Pipeline::with_engine(c.clone(), engine_landmarks::load(&model, &c).expect("model loads"), MONITOR);
        q.set_camera(CAMERA);
        q.load_saved(&last_file).expect("loads");
        if with_pool {
            q.load_pool(&pool_file).expect("pool loads");
        }
        let started = std::time::Instant::now();
        let upgraded = q.upgrade_posture_model();
        eprintln!("start with {setting:?} (saved runs: {with_pool}): refitted {} in {:.1} s", upgraded.is_some(), started.elapsed().as_secs_f64());
        assert_eq!(upgraded.is_some(), refits, "{setting:?}, runs {with_pool}");
        if let Some(file) = upgraded {
            assert_eq!(posture_of(&file), gaze_landmarks::PostureModel::SHARP);
            assert_eq!(saved::decode(&file).unwrap().0, saved::decode(&last_file).unwrap().0, "same context");
            sharp_file = Some(file);
        }
    }

    // The quick re-centre predicts as the tracker does (head terms on or off, `use_parallax`),
    // and is refused when another calibration was installed (or none left) while its dots
    // were shown; the same calibration reinstalled does not count as a change.
    {
        use crate::engine::{GazeEngine, TouchUpFailure};
        let steady = saved::decode(&last_file).unwrap().1.to_vec();
        let sharp = saved::decode(sharp_file.as_ref().expect("a refitted file")).unwrap().1.to_vec();
        for parallax in [true, false] {
            let mut c = cfg.clone();
            c.calibration.use_parallax = parallax;
            let mut e = engine_landmarks::load_engine(&model, &c).expect("model loads");
            assert!(!e.begin_touch_up(), "nothing to correct yet");
            e.install_calibration(&steady).expect("installs");
            assert!(e.begin_touch_up());
            assert_eq!(e.touch_up_head_terms(), Some(parallax), "use_parallax {parallax}");
            e.install_calibration(&steady).expect("installs");
            assert!(matches!(e.finish_touch_up(), Err(TouchUpFailure::TooFewFrames(_))), "same calibration, no frames");
            assert!(e.begin_touch_up());
            e.install_calibration(&sharp).expect("installs");
            assert!(matches!(e.finish_touch_up(), Err(TouchUpFailure::CalibrationChanged)), "another calibration installed");
            assert!(e.begin_touch_up());
            e.clear_calibration();
            assert!(matches!(e.finish_touch_up(), Err(TouchUpFailure::CalibrationChanged)), "calibration cleared");
        }
    }

    // A third sitting at the same position, tracked with the pooled calibration.
    let third = &sessions[2];
    let (mut frames, mut estimates, mut err_sum) = (0, 0, 0.0f64);
    for (i, r) in third.iter().enumerate().filter(|(_, r)| r.phase == "collect") {
        let t = t0 + r.t;
        let face = if p.needs_face(t) { face_for(third, i) } else { None };
        let ev = p.process(&read_pgm(&r.file), face, t);
        frames += 1;
        if let (Some(g), Some((_, dot))) = (ev.estimate, r.dot) {
            estimates += 1;
            err_sum += (f64::from(g.pos[0]) - f64::from(dot[0])).hypot(f64::from(g.pos[1]) - f64::from(dot[1]));
        }
    }
    eprintln!("{}: {estimates}/{frames} frames with an estimate, mean distance to the dot {:.3}", names[2], err_sum / f64::from(estimates.max(1)));
    assert!(p.is_calibrated() && estimates * 2 >= frames, "{estimates}/{frames} frames with an estimate");
    eprintln!("{}: camera view against the calibration: {}", names[2], crate::landmark_pool::describe_setup(p.setup_check().as_ref()));
    t0 += third.last().map_or(0.0, |r| r.t) + 10.0;

    // A quick re-centre on the first three dots of that held-out run, then on the run recorded
    // with the camera elsewhere (before calibrating on it): the result either improves the
    // calibration (and is installed and saved) or finds it fine (and leaves no correction).
    for (k, rows) in [(2, third), (3, &sessions[3])] {
        let (result, end) = touch_up_on(&mut p, rows, t0, 3);
        let (summary, file) = result.unwrap_or_else(|e| panic!("quick re-centre on {} failed: {e}", names[k]));
        let t = summary.touch_up.expect("a quick re-centre summary");
        eprintln!("{}: quick re-centre: {:?}; card: {:?}", names[k], t, crate::messages::touch_up_lines(&t));
        assert!(t.before.is_finite() && (!t.applied || t.after <= t.before), "{t:?}");
        if k == 3 {
            // The camera moved: far off before, corrected, but only as a rough fix: the card
            // quotes no "now" and the summary error is at least twice the calibration's own.
            assert!(t.applied && t.before > 0.2 && t.rough, "{t:?}");
            assert!(summary.mean_error >= 2.0 * 0.05 && summary.notes.iter().any(|n| n.starts_with("Recalibrate")), "{summary:?}");
        }
        assert!(summary.points_used <= 3 && summary.points_total == 3);
        if let Some(file) = &file {
            let (_, blob) = saved::decode(file).expect("decodes");
            let cal = gaze_landmarks::LandmarkCalibration::from_bytes(blob).expect("calibration decodes");
            assert_eq!(cal.correction().is_some(), t.applied, "the file holds the correction exactly when it is applied");
            assert!(p.commit_touch_up());
        } else {
            assert!(!p.commit_touch_up());
        }
        assert!(p.is_calibrated() && !p.is_touching_up());
        t0 = end + 10.0;
    }

    // The head movement setting changed while a quick re-centre's dots are shown: the saved
    // runs are refitted and installed at once, and the re-centre (measured against the old
    // calibration) fails cleanly instead of correcting the new one. Then back to the default.
    {
        use crate::config::PostureModelSetting;
        let tuning = |posture_model| crate::backend::LiveTuning {
            posture_model,
            ..crate::backend::LiveTuning::from_config(&crate::config::Config::default())
        };
        p.begin_touch_up().expect("a calibration to correct");
        let rows = &sessions[2];
        p.begin_target(0, [0.5; 2]);
        for (i, r) in rows.iter().enumerate().filter(|(_, r)| r.phase == "collect").take(20) {
            let t = t0 + r.t;
            let face = if p.needs_face(t) { face_for(rows, i) } else { None };
            p.process(&read_pgm(&r.file), face, t);
        }
        assert!(p.set_tuning(&tuning(PostureModelSetting::Sharp)).is_some(), "refitted during the re-centre");
        p.end_target(0);
        let err = p.finish_touch_up().expect_err("the calibration changed under it");
        assert!(err.starts_with("The calibration changed during the re-centre"), "{err}");
        assert!(p.is_calibrated() && !p.is_touching_up());
        assert_eq!(p.calibration_posture_model(), Some(PostureModelSetting::Sharp), "the refitted calibration is in use");
        assert!(p.set_tuning(&tuning(PostureModelSetting::Steady)).is_some());
        assert_eq!(p.calibration_posture_model(), Some(PostureModelSetting::Steady));
        t0 += rows.last().map_or(0.0, |r| r.t) + 10.0;
    }

    // The camera elsewhere: a fresh set with that run alone.
    let (fitted, _) = calibrate_on(&mut p, &sessions[3], t0);
    let fitted = fitted.unwrap_or_else(|e| panic!("calibration {} failed: {e}", names[3]));
    eprintln!("{}: error {:.4}; {:?}; notes {:?}", names[3], fitted.summary.mean_error, fitted.pool, fitted.summary.notes);
    assert_eq!(fitted.pool, Some(PoolOutcome { earlier: 0, total: 1, fresh_start: true, run_out_error: None }), "moved camera: fresh start");
    assert!(fitted.summary.notes[0].starts_with("Camera or seating looks different"));
    assert!(p.commit_calibration());
    let pool_file = p.pool_file().expect("a pool file");
    let (_, blob) = saved::decode(&pool_file).expect("decodes");
    assert_eq!(crate::landmark_pool::RunPool::from_bytes(blob).expect("pool decodes").len(), 1);
}

#[test]
fn landmark_engine_calibrates_on_a_recorded_session() {
    // The test binary sits deeper under target\ than the app's exe (below build\…\out), out of
    // reach of the app's search: fall back to the repository's models\ folder.
    let model = find_model_here(None).found.unwrap_or_else(|| repo().join(DEFAULT_LANDMARK_MODEL));
    if !model.is_file() {
        eprintln!("skipping: no landmark model at {}", model.display());
        return;
    }
    let Some((dir, rows)) = pick_session(&repo().join("recordings")) else {
        eprintln!("skipping: no recorded raw session with thirteen dots under recordings/");
        return;
    };
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    eprintln!("model {}, session {name} ({} frames)", model.display(), rows.len());
    let cfg = PipelineConfig::default();
    let engine = engine_landmarks::load(&model, &cfg).expect("model loads");
    let mut p = Pipeline::with_engine(cfg.clone(), engine, MONITOR);
    assert_eq!(p.engine_kind(), EngineKind::Landmarks);
    p.set_camera(CAMERA);

    // The run, phase by phase as recorded.
    p.begin_calibration();
    let (mut reference_started, mut current, mut faces, mut collected) = (false, None::<usize>, 0, false);
    let mut reference_at = None;
    for (i, r) in rows.iter().enumerate() {
        match (r.phase.as_str(), r.dot) {
            ("wait_reference", _) if !reference_started => {
                p.begin_reference();
                reference_started = true;
            }
            ("collect", Some((d, pos))) => {
                if current != Some(d) {
                    if let Some(c) = current {
                        assert_eq!(p.end_target(c), None);
                    }
                    p.begin_target(d, pos);
                    current = Some(d);
                    collected = true;
                }
            }
            ("collect", None) => {}
            _ => {
                if let Some(c) = current.take() {
                    assert_eq!(p.end_target(c), None);
                }
                if collected && r.phase == "computing" {
                    break;
                }
            }
        }
        let face = if p.needs_face(r.t) {
            faces += 1;
            face_for(&rows, i)
        } else {
            None
        };
        p.process(&read_pgm(&r.file), face, r.t);
        if reference_at.is_none() && p.has_reference() {
            reference_at = Some((i, r.phase.clone()));
        }
    }
    if let Some(c) = current {
        p.end_target(c);
    }
    eprintln!("reference captured at frame {reference_at:?}; {faces} face detections requested over {} frames", rows.len());
    assert!(reference_at.is_some(), "no head reference");
    let started = std::time::Instant::now();
    let fitted = p.finish_calibration().unwrap_or_else(|e| panic!("calibration failed on {name}: {e}"));
    let fit_seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "fitted in {fit_seconds:.2} s: {}/{} dots, error {:.4} (LOTO {:.4}, nested {:?}), grade {:?}",
        fitted.summary.points_used, fitted.summary.points_total, fitted.summary.mean_error, fitted.loto_error, fitted.nested_error, fitted.summary.grade
    );
    assert!(fit_seconds < 10.0, "fit took {fit_seconds:.1} s; the shell waits 20 s");
    assert!(fitted.summary.points_used >= cfg.calibration.min_targets);
    assert_eq!(fitted.context.engine, EngineKind::Landmarks);
    assert!(p.commit_calibration());
    let first = &rows[0];
    p.process(&read_pgm(&first.file), face_for(&rows, 0), rows.last().unwrap().t + 1.0);
    assert!(p.is_calibrated());

    // Saved and loaded into a fresh pipeline (a new start of the app).
    let (ctx, blob) = saved::decode(&fitted.file).expect("saved file decodes");
    assert_eq!((ctx.engine, ctx.camera.as_str(), ctx.monitor_size), (EngineKind::Landmarks, CAMERA, MONITOR));
    assert!(!blob.is_empty());
    let engine = engine_landmarks::load(&model, &cfg).expect("model loads again");
    let mut q = Pipeline::with_engine(cfg, engine, MONITOR);
    q.set_camera(CAMERA);
    q.load_saved(&fitted.file).expect("saved calibration loads");
    let (mut frames, mut estimates, mut err_sum) = (0, 0, 0.0f64);
    for (i, r) in rows.iter().enumerate().filter(|(_, r)| r.phase == "collect") {
        let face = if q.needs_face(r.t) { face_for(&rows, i) } else { None };
        let ev = q.process(&read_pgm(&r.file), face, r.t);
        frames += 1;
        if let (Some(g), Some((_, dot))) = (ev.estimate, r.dot) {
            estimates += 1;
            err_sum += (f64::from(g.pos[0]) - f64::from(dot[0])).hypot(f64::from(g.pos[1]) - f64::from(dot[1]));
        }
    }
    assert!(q.is_calibrated(), "the reloaded calibration is active");
    eprintln!("reloaded: {estimates}/{frames} collect frames with an estimate, mean distance to the dot {:.3}", err_sum / f64::from(estimates.max(1)));
    assert!(estimates * 2 >= frames, "{estimates}/{frames} frames with an estimate");
}
