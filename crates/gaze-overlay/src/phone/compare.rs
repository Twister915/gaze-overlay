//! A like-for-like comparison of the webcam and the iPhone after a calibration with both.
//!
//! Each source's own figures (the webcam's held-out and leave-one-run-out errors, the
//! iPhone's) are computed its own way: on the dots that source could use, averaged its own way.
//! They do not compare. This module scores both with one definition:
//!
//! * **The same dot measurements.** A measurement is one dot position in one calibration run.
//!   Runs are matched by the webcam run's id (the iPhone's runs carry the id of the webcam run
//!   recorded at the same time); only measurements both sources could use count, for training
//!   and for testing.
//! * **The same folds, with the choice made inside each.** Held-out: each dot position is left
//!   out in turn (in every run at once). Leave-one-run-out: each run is left out in turn. In
//!   every fold each source selects its model (inputs and ridge strength, its own usual way)
//!   and fits it on the fold's training measurements only, plus the head-movement step of the
//!   training runs; then it predicts the left-out measurements.
//! * **The same unit and averaging.** A measurement's error is the mean distance of its frames'
//!   predictions from the dot (normalized screen units: both axes span 0 to 1); a figure is the
//!   mean over measurements, every measurement weighing the same.
//!
//! Folds that either source cannot fit are dropped for both. Too few dots in common
//! ([`MIN_DOTS`]) gives no comparison; leave-one-run-out needs two runs in common.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gaze_landmarks::LandmarkCalibrationBuilder;

use super::fit::{FitConfig, PhoneRun, comparison_dots, comparison_fold};

/// An `Arc` that compares by identity, so data can ride in `PartialEq` structs.
pub struct Shared<T>(pub Arc<T>);

impl<T> Shared<T> {
    /// Wraps `v`.
    pub fn new(v: T) -> Self {
        Self(Arc::new(v))
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl<T> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Shared<{}>", std::any::type_name::<T>())
    }
}

impl<T> std::ops::Deref for Shared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// The webcam's calibration runs as fitted (landmark tracker only).
pub type WebcamRuns = Shared<LandmarkCalibrationBuilder>;

/// The iPhone runs a calibration was fitted on, and the fit options.
#[derive(Debug, Clone, PartialEq)]
pub struct PhoneRuns {
    /// The runs (the newest last).
    pub runs: Vec<PhoneRun>,
    /// The options they were fitted with.
    pub cfg: FitConfig,
}

/// A dot measurement: (webcam run id, dot position).
pub type Key = (u64, [f32; 2]);

/// One side of the comparison.
pub trait Source {
    /// The dot measurements this source can use.
    fn dots(&self) -> Vec<Key>;
    /// Selects and fits on the `train` measurements plus the head-movement step of `head_runs`,
    /// and nothing else; then returns, per `test` measurement, the residuals of its frames
    /// (prediction minus dot, normalized screen units). `None` when the fold cannot be fitted.
    fn fold(&self, train: &[Key], head_runs: &[u64], test: &[Key]) -> Option<Vec<Vec<[f64; 2]>>>;
}

impl Source for LandmarkCalibrationBuilder {
    fn dots(&self) -> Vec<Key> {
        self.comparison_dots()
    }
    fn fold(&self, train: &[Key], head_runs: &[u64], test: &[Key]) -> Option<Vec<Vec<[f64; 2]>>> {
        self.comparison_fold(train, head_runs, test)
    }
}

impl Source for PhoneRuns {
    fn dots(&self) -> Vec<Key> {
        comparison_dots(&self.runs, &self.cfg)
    }
    fn fold(&self, train: &[Key], head_runs: &[u64], test: &[Key]) -> Option<Vec<Vec<[f64; 2]>>> {
        comparison_fold(&self.runs, &self.cfg, train, head_runs, test)
    }
}

/// Fewest dot positions in common for a comparison.
pub const MIN_DOTS: usize = 6;

/// Both sources' errors on the same measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Figures {
    /// The webcam's error (normalized screen units).
    pub webcam: f32,
    /// The iPhone's.
    pub iphone: f32,
    /// Dot measurements scored.
    pub measurements: usize,
    /// Dot positions among them.
    pub dots: usize,
    /// Runs among them.
    pub runs: usize,
}

/// A finished comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comparison {
    /// Each dot position left out in turn.
    pub held_out: Figures,
    /// Each run left out in turn (two runs or more in common).
    pub run_out: Option<Figures>,
    /// Seconds it took.
    pub seconds: f32,
}

/// What [`compare`] came to.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Both scored.
    Done(Comparison),
    /// Too few dot measurements in common.
    TooFew {
        /// Dot positions in common (scored).
        dots: usize,
        /// Runs in common.
        runs: usize,
    },
    /// The time allowed ran out (or would have).
    OutOfTime,
    /// Not possible for this calibration (the reason, for the card and the log).
    Unavailable(String),
    /// The calibration ended first.
    Cancelled,
}

/// The error of one measurement: the mean distance of its frames' predictions from the dot.
pub fn measurement_error(residuals: &[[f64; 2]]) -> f64 {
    residuals.iter().map(|r| r[0].hypot(r[1])).sum::<f64>() / residuals.len().max(1) as f64
}

/// A figure: the mean over measurements.
pub fn mean(errors: &[f64]) -> f64 {
    errors.iter().sum::<f64>() / errors.len().max(1) as f64
}

fn same(a: &Key, b: &Key) -> bool {
    a.0 == b.0 && (a.1[0] - b.1[0]).abs() < 1e-3 && (a.1[1] - b.1[1]).abs() < 1e-3
}

fn distinct_positions(keys: &[Key]) -> Vec<[f32; 2]> {
    let mut v: Vec<[f32; 2]> = Vec::new();
    for k in keys {
        if !v.iter().any(|p| same(&(0, *p), &(0, k.1))) {
            v.push(k.1);
        }
    }
    v
}

fn distinct_runs(keys: &[Key]) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    for k in keys {
        if !v.contains(&k.0) {
            v.push(k.0);
        }
    }
    v
}

/// The measurements both sources have (each once).
pub fn common_dots(webcam: &[Key], iphone: &[Key]) -> Vec<Key> {
    let mut out: Vec<Key> = Vec::new();
    for k in webcam {
        if iphone.iter().any(|p| same(p, k)) && !out.iter().any(|o| same(o, k)) {
            out.push(*k);
        }
    }
    out
}

struct Fold {
    train: Vec<Key>,
    head_runs: Vec<u64>,
    test: Vec<Key>,
    run_out: bool,
}

/// Scores both sources (see the module docs). Stops with [`Outcome::OutOfTime`] when
/// `deadline` passes or the folds left would not finish by then, and with
/// [`Outcome::Cancelled`] when `cancel` is set.
pub fn compare(webcam: &dyn Source, iphone: &dyn Source, deadline: Option<Instant>, cancel: &AtomicBool) -> Outcome {
    let started = Instant::now();
    let common = common_dots(&webcam.dots(), &iphone.dots());
    let positions = distinct_positions(&common);
    let runs = distinct_runs(&common);
    if positions.len() < MIN_DOTS {
        return Outcome::TooFew { dots: positions.len(), runs: runs.len() };
    }
    let mut folds = Vec::new();
    for p in &positions {
        let (test, train): (Vec<Key>, Vec<Key>) = common.iter().partition(|k| same(&(0, k.1), &(0, *p)));
        folds.push(Fold { train, head_runs: runs.clone(), test, run_out: false });
    }
    if runs.len() >= 2 {
        for &r in &runs {
            let (test, train): (Vec<Key>, Vec<Key>) = common.iter().partition(|k| k.0 == r);
            if distinct_positions(&train).len() < MIN_DOTS {
                continue;
            }
            folds.push(Fold { train, head_runs: runs.iter().copied().filter(|&o| o != r).collect(), test, run_out: true });
        }
    }
    // Per figure: the scored keys and both sources' errors.
    let mut scored: [(Vec<Key>, Vec<f64>, Vec<f64>); 2] = Default::default();
    let total = folds.len();
    for (done, f) in folds.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Outcome::Cancelled;
        }
        if let Some(d) = deadline {
            let now = Instant::now();
            let per_fold = if done > 0 { started.elapsed() / done as u32 } else { std::time::Duration::ZERO };
            if now >= d || now + per_fold * (total - done) as u32 > d {
                return Outcome::OutOfTime;
            }
        }
        let (Some(w), Some(p)) = (webcam.fold(&f.train, &f.head_runs, &f.test), iphone.fold(&f.train, &f.head_runs, &f.test)) else {
            tracing::debug!("comparison: a fold could not be fitted by both; left out for both");
            continue;
        };
        if w.len() != f.test.len() || p.len() != f.test.len() {
            continue;
        }
        let s = &mut scored[usize::from(f.run_out)];
        for ((k, w), p) in f.test.iter().zip(&w).zip(&p) {
            if w.is_empty() || p.is_empty() {
                continue;
            }
            s.0.push(*k);
            s.1.push(measurement_error(w));
            s.2.push(measurement_error(p));
        }
    }
    let figures = |s: &(Vec<Key>, Vec<f64>, Vec<f64>)| Figures {
        webcam: mean(&s.1) as f32,
        iphone: mean(&s.2) as f32,
        measurements: s.0.len(),
        dots: distinct_positions(&s.0).len(),
        runs: distinct_runs(&s.0).len(),
    };
    let held_out = figures(&scored[0]);
    if held_out.dots < MIN_DOTS {
        return Outcome::TooFew { dots: held_out.dots, runs: held_out.runs };
    }
    let run_out = figures(&scored[1]);
    let run_out = (run_out.runs >= 2).then_some(run_out);
    Outcome::Done(Comparison { held_out, run_out, seconds: started.elapsed().as_secs_f32() })
}

fn figure(e: f32) -> String {
    format!("{e:.3}")
}

fn coverage(f: &Figures) -> String {
    format!("{} dots in {} run{}, {} measurements", f.dots, f.runs, if f.runs == 1 { "" } else { "s" }, f.measurements)
}

/// The result card's lines for a comparison.
pub fn card_lines(o: &Outcome) -> Vec<String> {
    match o {
        Outcome::Done(c) => {
            let mut v = vec![format!(
                "Same dots for both ({}), choices redone in every fold: held-out error webcam {}, iPhone {}.",
                coverage(&c.held_out),
                figure(c.held_out.webcam),
                figure(c.held_out.iphone)
            )];
            match &c.run_out {
                Some(r) => v.push(format!("Leave-one-run-out on the same dots ({}): webcam {}, iPhone {}.", coverage(r), figure(r.webcam), figure(r.iphone))),
                None => v.push("Leave-one-run-out: needs two runs with both (calibrate again from the same spot).".into()),
            }
            v
        }
        Outcome::TooFew { dots, .. } => vec![format!("No like-for-like comparison: only {dots} dots had usable data from both ({MIN_DOTS} needed).")],
        Outcome::OutOfTime => vec!["No like-for-like comparison: it could not finish in the time the result can wait.".into()],
        Outcome::Unavailable(why) => vec![format!("No like-for-like comparison: {why}.")],
        Outcome::Cancelled => Vec::new(),
    }
}

/// The log line for a comparison.
pub fn log_line(o: &Outcome) -> String {
    match o {
        Outcome::Done(c) => format!(
            "same dots and runs for both, selection inside every fold, mean over dot measurements: held-out ({}): webcam {:.4}, iPhone {:.4}; leave-one-run-out {}; {:.2} s",
            coverage(&c.held_out),
            c.held_out.webcam,
            c.held_out.iphone,
            c.run_out.map_or_else(|| "n/a (fewer than two runs in common)".to_string(), |r| format!("({}): webcam {:.4}, iPhone {:.4}", coverage(&r), r.webcam, r.iphone)),
            c.seconds
        ),
        Outcome::TooFew { dots, runs } => format!("not computed: {dots} dot positions in {runs} run(s) in common, {MIN_DOTS} needed"),
        Outcome::OutOfTime => "not computed: out of time".into(),
        Outcome::Unavailable(why) => format!("not computed: {why}"),
        Outcome::Cancelled => "not computed: cancelled".into(),
    }
}

/// The settings window's line for the last comparison (one line on the iPhone tab).
pub fn settings_line(c: &Comparison) -> String {
    format!(
        "Same dots ({} dots in {} run{}), webcam vs iPhone: held-out error {} vs {}{}.",
        c.held_out.dots,
        c.held_out.runs,
        if c.held_out.runs == 1 { "" } else { "s" },
        figure(c.held_out.webcam),
        figure(c.held_out.iphone),
        c.run_out.map_or_else(String::new, |r| format!(", leave-one-run-out {} vs {}", figure(r.webcam), figure(r.iphone)))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landmark_pool::builder_for;
    use crate::landmark_pool::tests::{synthetic_run, thirteen_dots};
    use crate::phone::fit::fit_runs;
    use crate::phone::fit::tests::run_at;
    use gaze_landmarks::LandmarkCalibrationConfig;
    use gaze_phone::sim::ZSign;

    /// A source with fixed per-frame residuals for each measurement (whatever the training
    /// set), so the scoring alone is under test.
    struct Scripted {
        dots: Vec<Key>,
        fail_on: Option<[f32; 2]>,
    }

    fn residuals(k: &Key) -> Vec<[f64; 2]> {
        // Deterministic, different per measurement, several frames.
        let s = (k.0 as f64) * 0.001 + f64::from(k.1[0]) * 0.07 + f64::from(k.1[1]) * 0.03;
        (0..4).map(|i| [s * (1.0 + 0.1 * f64::from(i)), 0.5 * s]).collect()
    }

    impl Source for Scripted {
        fn dots(&self) -> Vec<Key> {
            self.dots.clone()
        }
        fn fold(&self, train: &[Key], _: &[u64], test: &[Key]) -> Option<Vec<Vec<[f64; 2]>>> {
            // Never trained on what it is tested on.
            assert!(train.iter().all(|t| !test.iter().any(|k| same(t, k))));
            if test.iter().any(|k| self.fail_on.is_some_and(|f| same(&(0, k.1), &(0, f)))) {
                return None;
            }
            Some(test.iter().map(residuals).collect())
        }
    }

    fn grid(runs: &[u64], n: usize) -> Vec<Key> {
        runs.iter().flat_map(|&r| crate::phone::fit::tests::DOTS_13.iter().take(n).map(move |d| (r, *d))).collect()
    }

    #[test]
    fn identical_samples_score_identically_on_the_same_measurements() {
        // The webcam has a third run and a dot the iPhone lacks; the iPhone lacks a dot of run 2.
        let mut webcam = grid(&[1, 2, 3], 13);
        webcam.push((1, [0.33, 0.66]));
        let mut iphone = grid(&[1, 2], 13);
        iphone.retain(|k| !(k.0 == 2 && same(&(0, k.1), &(0, crate::phone::fit::tests::DOTS_13[4]))));
        let cancel = AtomicBool::new(false);
        let w = Scripted { dots: webcam, fail_on: None };
        let p = Scripted { dots: iphone.clone(), fail_on: None };
        let Outcome::Done(c) = compare(&w, &p, None, &cancel) else { panic!("no comparison") };
        // Identical residuals through both scoring paths: identical figures.
        assert_eq!(c.held_out.webcam, c.held_out.iphone);
        let r = c.run_out.unwrap();
        assert_eq!(r.webcam, r.iphone);
        // Exactly the 25 measurements both have, each weighing the same (not a mean of run means).
        assert_eq!((c.held_out.measurements, c.held_out.dots, c.held_out.runs), (25, 13, 2));
        assert_eq!((r.measurements, r.dots, r.runs), (25, 13, 2));
        let expected = mean(&iphone.iter().map(|k| measurement_error(&residuals(k))).collect::<Vec<_>>()) as f32;
        assert!((c.held_out.webcam - expected).abs() < 1e-7, "{} vs {expected}", c.held_out.webcam);
        let run_means: Vec<f64> = [1u64, 2]
            .iter()
            .map(|&run| mean(&iphone.iter().filter(|k| k.0 == run).map(|k| measurement_error(&residuals(k))).collect::<Vec<_>>()))
            .collect();
        assert!((f64::from(r.webcam) - mean(&run_means)).abs() > 1e-6, "the runs differ in size, so the averaging shows");

        // A fold one source cannot fit is dropped for both.
        let w = Scripted { dots: grid(&[1, 2], 13), fail_on: Some(crate::phone::fit::tests::DOTS_13[0]) };
        let p = Scripted { dots: grid(&[1, 2], 13), fail_on: None };
        let Outcome::Done(c) = compare(&w, &p, None, &cancel) else { panic!("no comparison") };
        assert_eq!((c.held_out.measurements, c.held_out.dots), (24, 12));
        assert_eq!(c.held_out.webcam, c.held_out.iphone);
        assert!(c.run_out.is_none(), "every run fold holds the failing dot");
    }

    #[test]
    fn too_few_out_of_time_and_cancelled() {
        let cancel = AtomicBool::new(false);
        let few = Scripted { dots: grid(&[1], 5), fail_on: None };
        let many = Scripted { dots: grid(&[1], 13), fail_on: None };
        assert_eq!(compare(&few, &many, None, &cancel), Outcome::TooFew { dots: 5, runs: 1 });
        // Other runs do not match.
        let other = Scripted { dots: grid(&[2], 13), fail_on: None };
        assert_eq!(compare(&many, &other, None, &cancel), Outcome::TooFew { dots: 0, runs: 0 });
        assert_eq!(compare(&many, &many, Some(Instant::now()), &cancel), Outcome::OutOfTime);
        cancel.store(true, Ordering::Relaxed);
        assert_eq!(compare(&many, &many, None, &cancel), Outcome::Cancelled);
        // One run: held-out only.
        let Outcome::Done(c) = compare(&many, &many, None, &AtomicBool::new(false)) else { panic!() };
        assert!(c.run_out.is_none());
        assert_eq!(card_lines(&Outcome::Done(c))[1], "Leave-one-run-out: needs two runs with both (calibrate again from the same spot).");
        assert_eq!(card_lines(&Outcome::TooFew { dots: 4, runs: 1 }), vec!["No like-for-like comparison: only 4 dots had usable data from both (6 needed).".to_string()]);
    }

    #[test]
    fn real_webcam_and_iphone_runs_compare_on_the_same_measurements() {
        // Two webcam runs (synthetic landmarks) and the iPhone runs recorded with them, plus a
        // third webcam run without the iPhone and an iPhone run without a webcam match.
        let cfg = LandmarkCalibrationConfig::default();
        let webcam_runs = [synthetic_run(1, 6, [0.0, 0.0], false), synthetic_run(2, 6, [0.0, 0.0], false), synthetic_run(3, 6, [0.0, 0.0], false)];
        let b = builder_for(&webcam_runs, &cfg).unwrap();
        let ids: Vec<u64> = (0..3).map(|i| b.run_id(i).unwrap()).collect();
        let dots = thirteen_dots();
        let mut phone = vec![
            run_at(&dots, [0.0, 0.15, 0.6], 0.01, ZSign::Negative, 21),
            run_at(&dots, [0.02, 0.14, 0.62], 0.01, ZSign::Negative, 22),
            run_at(&dots, [0.01, 0.15, 0.61], 0.01, ZSign::Negative, 23),
        ];
        phone[0].webcam_run = Some(ids[0]);
        phone[1].webcam_run = Some(ids[1]);
        // phone[2] has no webcam run: never compared.
        let fit = FitConfig::default();
        let phone_runs = PhoneRuns { runs: phone, cfg: fit.clone() };
        // Both at the overlay's thirteen dots.
        let common = common_dots(&b.dots(), &phone_runs.dots());
        let shared: Vec<[f32; 2]> = distinct_positions(&common);
        assert_eq!(shared.len(), 13, "{shared:?}");
        let cancel = AtomicBool::new(false);
        let Outcome::Done(c) = compare(&b, &phone_runs, None, &cancel) else { panic!("no comparison") };
        eprintln!("{}", log_line(&Outcome::Done(c)));
        assert_eq!(c.held_out.runs, 2);
        assert_eq!(c.held_out.measurements, 2 * shared.len());
        let r = c.run_out.unwrap();
        assert_eq!((r.runs, r.measurements), (2, 2 * shared.len()));
        for e in [c.held_out.webcam, c.held_out.iphone, r.webcam, r.iphone] {
            assert!(e.is_finite() && e > 0.0 && e < 0.5, "{c:?}");
        }
        // The iPhone's own leave-one-run-out error uses the same definition: on the same runs
        // and dots it is the comparison's figure.
        let mut both: Vec<PhoneRun> = phone_runs.runs[..2].to_vec();
        for r in &mut both {
            r.dots.retain(|d| d.head_movement || shared.iter().any(|s| same(&(0, *s), &(0, d.target))));
        }
        let own = fit_runs(&both, &fit).unwrap().calibration.run_out_error.unwrap();
        assert!((own - r.iphone).abs() < 1e-5, "{own} vs {}", r.iphone);
    }
}
