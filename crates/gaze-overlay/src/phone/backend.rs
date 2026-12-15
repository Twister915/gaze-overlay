//! [`CombinedBackend`]: the webcam backend plus the optional iPhone input.
//!
//! * Every call goes to the webcam backend exactly as before; the iPhone input runs beside it.
//! * The live gaze comes from the source the user chose (`[phone] source`), never from the
//!   other one: when the iPhone is chosen and stops sending, the status says so
//!   ([`BackendStatus::NoPhone`]) and nothing is drawn; there is no silent switch.
//! * A calibration measures both on the same dots when the iPhone input is on. Each source is
//!   fitted on its own and keeps its own calibration when it succeeds, whichever is in use, so
//!   either can be chosen afterwards. When both succeed they are then compared like for like
//!   ([`super::compare`]: the same dot measurements, folds and averaging), and the result card
//!   and the log give those figures.
//! * The joined result reaches the shell before it stops waiting
//!   (`calibration.compute_timeout_seconds`): a late iPhone fit or comparison is left out and
//!   the card says so. The webcam's calibration is saved as soon as its result is in; if the
//!   shell still stops waiting (or the user cancels) after that, a banner says the webcam
//!   calibration was kept.
//! * "Reset calibration" forgets both calibrations; the pairing stays.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::{
    BackendInfo, BackendStatus, BackendUpdate, CalibrationGrade, CalibrationStage, CalibrationSummary, GazeBackend, LiveTuning, ShellClock,
    TargetMonitor, TouchUpSummary, UiWaker,
};
use crate::config::GazeSource;

use super::compare::{self, Comparison, Outcome, WebcamRuns};
use super::worker::{PhoneEnvironment, PhoneInput, PhoneOutcome, PhoneSettings, PhoneState};

/// After `finish_calibration`, wait at most this long for the iPhone's result (seconds).
const PHONE_RESULT_WAIT: f64 = 12.0;
/// The joined result is handed over this long (seconds) before the shell stops waiting for it.
const JOIN_MARGIN: f64 = 1.0;
/// With the iPhone as the source, the calibration waits at most this long for the webcam's
/// head reference (seconds), so a webcam without a face does not hold the iPhone up.
const REFERENCE_WAIT_PHONE: f64 = 3.0;

/// The status shown while the iPhone is the source (see the module docs).
pub fn phone_status(s: &PhoneState, active: bool, now: f64) -> BackendStatus {
    if !active {
        return BackendStatus::Paused;
    }
    if !s.enabled {
        return BackendStatus::NoPhone("The gaze source is the iPhone, but the iPhone input is off. Turn it on in Settings, iPhone tab, or choose the webcam.".into());
    }
    if let Some(e) = &s.pairing_error {
        return BackendStatus::NoPhone(format!("iPhone pairing: {e}. Pair again in Settings, iPhone tab."));
    }
    if !s.paired {
        return BackendStatus::NoPhone("No iPhone is paired. Pair one in Settings, iPhone tab.".into());
    }
    if let Some(e) = &s.listen_error {
        return BackendStatus::NoPhone(e.clone());
    }
    if s.listening.is_none() {
        return BackendStatus::Starting;
    }
    if s.device.is_none() {
        return BackendStatus::NoPhone("Waiting for the iPhone: open gaze-overlay on the phone (same network as this PC).".into());
    }
    if !s.streaming(now) {
        return BackendStatus::NoPhone("The iPhone stopped sending. Is gaze-overlay still open on the phone?".into());
    }
    if !s.face {
        return BackendStatus::NoFace;
    }
    if s.calibration.is_none() {
        return BackendStatus::NeedsCalibration;
    }
    BackendStatus::Tracking
}

/// One error figure for a note.
fn figure(e: f32) -> String {
    format!("{e:.3}")
}

/// What a calibration with both sources says, line by line.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Notes {
    /// The webcam's own figures (its own definition), or why it did not calibrate.
    pub webcam: Option<String>,
    /// The iPhone's own figures, or why it did not calibrate.
    pub iphone: Option<String>,
    /// Further iPhone lines (runs set aside).
    pub extra: Vec<String>,
    /// The like-for-like comparison, or why there is none.
    pub comparison: Vec<String>,
    /// The comparison was computed.
    pub compared: bool,
}

impl Notes {
    /// Every line, for the log.
    pub fn all(&self) -> Vec<String> {
        self.webcam.iter().chain(&self.iphone).chain(&self.extra).chain(&self.comparison).cloned().collect()
    }

    /// The result card's lines: the like-for-like comparison when there is one (the two
    /// sources' own figures are not comparable, so they are left out), else each source's own
    /// line and why there is no comparison.
    pub fn card(&self) -> Vec<String> {
        if self.compared { self.extra.iter().chain(&self.comparison).cloned().collect() } else { self.all() }
    }
}

/// The lines of a calibration with both sources (see [`Notes`]).
pub fn comparison_notes(
    source: GazeSource,
    webcam: Option<&Result<CalibrationSummary, String>>,
    phone: Option<&Result<PhoneOutcome, String>>,
    comparison: Option<&Outcome>,
) -> Notes {
    let tag = |s: GazeSource| if s == source { " (in use)" } else { "" };
    let webcam = match webcam {
        Some(Ok(w)) if w.touch_up.is_none() => Some(format!(
            "Webcam{}: held-out error {}{} (its own figures).",
            tag(GazeSource::Webcam),
            figure(w.mean_error),
            w.run_out_error.map_or_else(String::new, |e| format!(", leave-one-run-out {}", figure(e)))
        )),
        Some(Err(e)) => Some(format!("Webcam{}: not calibrated ({e}).", tag(GazeSource::Webcam))),
        _ => None,
    };
    let mut notes = Notes { webcam, ..Notes::default() };
    match phone {
        Some(Ok(PhoneOutcome::Calibrated { held_out, run_out, runs, set_aside, .. })) => {
            notes.iphone = Some(format!(
                "iPhone{}: held-out error {}{} (its own figures).",
                tag(GazeSource::Iphone),
                figure(*held_out),
                match run_out {
                    Some(e) => format!(", leave-one-run-out {} ({runs} runs)", figure(*e)),
                    None => String::new(),
                }
            ));
            if *set_aside > 0 {
                notes.extra.push(format!("The iPhone stands at another angle than in {set_aside} earlier run(s); those were set aside."));
            }
        }
        Some(Err(e)) => notes.iphone = Some(format!("iPhone{}: not calibrated ({e}).", tag(GazeSource::Iphone))),
        _ => {}
    }
    if let Some(o) = comparison {
        notes.comparison = compare::card_lines(o);
        notes.compared = matches!(o, Outcome::Done(_));
    }
    notes
}

/// The log line of a calibration (only when the iPhone took part).
pub fn comparison_log_line(phone_took_part: bool, notes: &Notes, comparison: Option<&Outcome>) -> Option<String> {
    phone_took_part.then(|| {
        format!(
            "calibration with the webcam and the iPhone on the same dots: {} Like-for-like comparison: {}",
            notes.webcam.iter().chain(&notes.iphone).chain(&notes.extra).cloned().collect::<Vec<_>>().join(" "),
            comparison.map_or_else(|| "not computed (a source did not calibrate)".to_string(), compare::log_line)
        )
    })
}

/// A comparison running on its own thread; dropping it stops it.
struct Job {
    slot: Arc<Mutex<Option<Outcome>>>,
    cancel: Arc<AtomicBool>,
}

impl Job {
    fn start(webcam: WebcamRuns, phone: compare::PhoneRuns, deadline: Instant, waker: Option<UiWaker>) -> Self {
        let slot = Arc::new(Mutex::new(None));
        let cancel = Arc::new(AtomicBool::new(false));
        let (s, c) = (Arc::clone(&slot), Arc::clone(&cancel));
        let spawned = std::thread::Builder::new().name("gaze-compare".into()).spawn(move || {
            let o = compare::compare(&*webcam, &phone, Some(deadline), &c);
            *s.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(o);
            if let Some(w) = waker {
                w.wake();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!("cannot start the calibration comparison: {e}");
            *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Outcome::Unavailable(format!("it could not start ({e})")));
        }
        Self { slot, cancel }
    }

    fn take(&self) -> Option<Outcome> {
        self.slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

struct Run {
    g: u64,
    touch_up: bool,
    /// The iPhone takes part.
    phone: bool,
    webcam: Option<Result<CalibrationSummary, String>>,
    /// The webcam's runs as fitted (landmark tracker), with its result.
    webcam_runs: Option<WebcamRuns>,
    phone_result: Option<Result<PhoneOutcome, String>>,
    /// The comparison while it runs, and its outcome.
    job: Option<Job>,
    comparison: Option<Outcome>,
    /// When `finish_calibration` came.
    finished_at: Option<f64>,
    finished: bool,
    /// How long the shell waits for this run's result (seconds; as when the run began).
    compute_timeout: f64,
    /// The shell asked for the head reference at.
    reference_at: Option<f64>,
}

impl Run {
    fn new(g: u64, touch_up: bool, phone: bool, compute_timeout: f64) -> Self {
        Self {
            g,
            touch_up,
            phone,
            webcam: None,
            webcam_runs: None,
            phone_result: None,
            job: None,
            comparison: None,
            finished_at: None,
            finished: false,
            reference_at: None,
            compute_timeout,
        }
    }

    /// When the joined result must be handed over (shell clock): before the shell stops
    /// waiting (`None` until `finish_calibration`).
    fn result_deadline(&self) -> Option<f64> {
        self.finished_at.map(|t| t + result_wait(self.compute_timeout))
    }
}

/// How long after `finish_calibration` the joined result is handed over at the latest
/// (seconds), when the shell waits `compute_timeout` for it: [`JOIN_MARGIN`] earlier, and never
/// later than half the wait for short waits (the shell's clock reading lags a little).
pub fn result_wait(compute_timeout: f64) -> f64 {
    (compute_timeout - JOIN_MARGIN).max(0.5 * compute_timeout).max(0.0)
}

/// The banner when a run with the iPhone ends without a result (cancelled, or the shell stopped
/// waiting) after the webcam's calibration was already saved and put in use.
fn kept_webcam_notice(run: &Run) -> Option<String> {
    match &run.webcam {
        Some(Ok(w)) if run.phone && !run.touch_up => Some(format!(
            "The webcam calibration had already finished and was kept (held-out error {}); only the iPhone part did not finish.",
            figure(w.mean_error)
        )),
        _ => None,
    }
}

/// The webcam backend with the iPhone input beside it. See the module docs.
pub struct CombinedBackend {
    inner: Box<dyn GazeBackend>,
    phone: Option<PhoneInput>,
    pending: Option<PhoneEnvironment>,
    settings: PhoneSettings,
    calibrate_key: String,
    clock: ShellClock,
    waker: Option<UiWaker>,
    active: bool,
    generation: u64,
    run: Option<Run>,
    state: PhoneState,
    webcam_status: BackendStatus,
    /// How long the shell waits for a calibration result (seconds).
    compute_timeout: f64,
    /// The last like-for-like comparison since the start.
    last_comparison: Option<Comparison>,
    /// A one-time banner for the shell.
    notice: Option<String>,
}

impl CombinedBackend {
    /// `inner` (the webcam backend) plus an iPhone input that starts with the backend.
    /// `compute_timeout` is `calibration.compute_timeout_seconds`.
    pub fn new(inner: Box<dyn GazeBackend>, env: PhoneEnvironment, settings: PhoneSettings, calibrate_key: String, compute_timeout: f64) -> Self {
        Self {
            inner,
            phone: None,
            pending: Some(env),
            settings,
            calibrate_key,
            clock: ShellClock::new(),
            waker: None,
            active: true,
            generation: 0,
            run: None,
            state: PhoneState::default(),
            webcam_status: BackendStatus::Starting,
            compute_timeout,
            last_comparison: None,
            notice: None,
        }
    }

    fn source(&self) -> GazeSource {
        self.settings.source
    }

    fn phone_takes_part(&self) -> bool {
        self.settings.enabled && self.state.paired
    }

    /// Starts the comparison when both sources calibrated (or notes why there can be none).
    fn start_comparison(&self, run: &mut Run, deadline: f64, now: f64) {
        let (Some(Ok(w)), Some(Ok(PhoneOutcome::Calibrated { data, .. }))) = (&run.webcam, &run.phone_result) else { return };
        if w.touch_up.is_some() {
            return;
        }
        let Some(webcam) = run.webcam_runs.clone() else {
            run.comparison = Some(Outcome::Unavailable("the webcam tracker in use keeps no samples to compare (the classical tracker)".into()));
            return;
        };
        // The new iPhone run was recorded with the webcam's new run.
        let mut phone = (*data.0).clone();
        if let Some(new) = phone.runs.last_mut() {
            new.webcam_run = Some(webcam.reference().id);
        }
        let deadline = Instant::now() + Duration::from_secs_f64((deadline - now).clamp(0.0, 300.0));
        run.job = Some(Job::start(webcam, phone, deadline, self.waker.clone()));
    }

    /// The joined result of the current run, once both parts are in (or the iPhone's is late)
    /// and the comparison is done (or out of time).
    fn joined(&mut self, now: f64) -> Option<Result<CalibrationSummary, String>> {
        let mut run = self.run.take()?;
        let deadline = run.result_deadline();
        let out_of_time = deadline.is_some_and(|d| now >= d);
        let webcam_done = run.webcam.is_some();
        let phone_done = !run.phone || run.phone_result.is_some();
        let phone_late = run.finished_at.is_some_and(|t| now - t > PHONE_RESULT_WAIT) || out_of_time;
        if !(webcam_done && (phone_done || phone_late)) {
            self.run = Some(run);
            return None;
        }
        if run.phone && run.phone_result.is_none() {
            tracing::warn!("iPhone calibration result did not arrive in time; webcam result only");
            if let Some(p) = &self.phone {
                p.cancel(run.g);
            }
            run.phone_result = Some(Err("its fit did not finish in time".into()));
        }
        // The like-for-like comparison, once both calibrated.
        if !run.touch_up && run.comparison.is_none() {
            if run.job.is_none() {
                self.start_comparison(&mut run, deadline.unwrap_or(now), now);
            }
            if let Some(job) = &run.job {
                match job.take() {
                    Some(o) => run.comparison = Some(o),
                    None if out_of_time => {
                        tracing::warn!("calibration comparison did not finish before the result was due; left out");
                        run.comparison = Some(Outcome::OutOfTime);
                    }
                    None => {
                        self.run = Some(run);
                        return None;
                    }
                }
                run.job = None;
            }
        }
        let webcam = run.webcam.take()?;
        let phone = run.phone_result.take();
        // Each source keeps its own successful calibration; the iPhone run keeps the id of the
        // webcam run recorded with it, for later comparisons.
        if matches!(phone, Some(Ok(PhoneOutcome::Calibrated { .. } | PhoneOutcome::Recentred { applied: true, .. })))
            && let Some(p) = &self.phone
        {
            let webcam_run = match &webcam {
                Ok(_) => run.webcam_runs.as_ref().map(|w| w.reference().id),
                Err(_) => None,
            };
            p.commit(run.g, webcam_run);
        }
        if let Some(Outcome::Done(c)) = &run.comparison {
            self.last_comparison = Some(*c);
        }
        let notes = comparison_notes(self.source(), Some(&webcam), phone.as_ref(), run.comparison.as_ref());
        if !run.touch_up
            && let Some(line) = comparison_log_line(run.phone, &notes, run.comparison.as_ref())
        {
            tracing::info!("{line}");
        }
        Some(match self.source() {
            GazeSource::Iphone if run.phone => self.phone_summary(phone, &webcam, notes.card(), run.touch_up),
            _ => match webcam {
                Ok(mut w) => {
                    if run.phone && !run.touch_up {
                        w.notes.extend(notes.card());
                    }
                    Ok(w)
                }
                Err(e) => Err(match phone {
                    Some(Ok(PhoneOutcome::Calibrated { held_out, .. })) => {
                        format!("{e}\nThe iPhone was calibrated (held-out error {}); choose it as the gaze source in Settings to use it.", figure(held_out))
                    }
                    _ => e,
                }),
            },
        })
    }

    /// The result card when the iPhone is the source.
    fn phone_summary(&self, phone: Option<Result<PhoneOutcome, String>>, webcam: &Result<CalibrationSummary, String>, notes: Vec<String>, touch_up: bool) -> Result<CalibrationSummary, String> {
        match phone {
            Some(Ok(PhoneOutcome::Calibrated { held_out, run_out, dots, .. })) => Ok(CalibrationSummary {
                mean_error: held_out,
                grade: CalibrationGrade::from_mean_error(held_out),
                points_used: dots.0 as usize,
                points_total: dots.1,
                notes,
                touch_up: None,
                run_out_error: run_out,
            }),
            Some(Ok(PhoneOutcome::Recentred { before, after, applied })) => Ok(CalibrationSummary {
                mean_error: after,
                grade: CalibrationGrade::from_mean_error(after),
                points_used: 0,
                points_total: 0,
                notes: Vec::new(),
                touch_up: Some(TouchUpSummary { before, after, applied, rough: false }),
                run_out_error: None,
            }),
            Some(Err(e)) => {
                let webcam_line = match webcam {
                    Ok(w) if !touch_up => format!("\nThe webcam was calibrated (held-out error {}); choose it as the gaze source in Settings to use it.", figure(w.mean_error)),
                    _ => String::new(),
                };
                Err(format!("iPhone: {e}{webcam_line}"))
            }
            None => Err("the iPhone took no part in this run".into()),
        }
    }
}


impl GazeBackend for CombinedBackend {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn start(&mut self, waker: UiWaker, monitor: TargetMonitor, clock: ShellClock) {
        self.clock = clock;
        self.inner.start(waker.clone(), monitor, clock);
        if let Some(env) = self.pending.take() {
            let p = PhoneInput::start(env, self.settings.clone(), waker, clock);
            p.set_active(self.active);
            self.state = p.state();
            self.phone = Some(p);
        }
    }

    fn set_target_monitor(&mut self, monitor: TargetMonitor) {
        self.inner.set_target_monitor(monitor);
    }

    fn set_active(&mut self, active: bool) {
        self.active = active;
        self.inner.set_active(active);
        if let Some(p) = &self.phone {
            p.set_active(active);
        }
    }

    fn poll(&mut self) -> BackendUpdate {
        let now = self.clock.now();
        let mut u = self.inner.poll();
        if u.notice.is_none() {
            u.notice = self.notice.take();
        }
        // For the comparison only; the shell has no use for it.
        let webcam_runs = u.webcam_runs.take();
        self.webcam_status = u.status.clone();
        let crate::phone::worker::Polled { estimates, result, moved, state } = match &self.phone {
            Some(p) => p.poll(),
            None => crate::phone::worker::Polled { state: self.state.clone(), ..Default::default() },
        };
        self.state = state;
        let iphone = self.source() == GazeSource::Iphone;
        if iphone {
            u.estimates = estimates;
            u.status = phone_status(&self.state, self.active, now);
            if let Some(d) = moved {
                u.camera_moved = Some(crate::messages::phone_moved(d, &self.calibrate_key));
            } else {
                // The webcam's view is not what draws the heatmap.
                u.camera_moved = None;
            }
        } else if let Some(d) = moved {
            tracing::info!("the iPhone is tilted {d:.1} degrees from its calibration (not in use)");
        }
        let webcam_failed = self.webcam_status_failed();
        let webcam_text = self.webcam_status.describe();
        // Results of the current run.
        if let Some(run) = &mut self.run {
            if let Some((g, r)) = result
                && g == run.g
            {
                run.phone_result = Some(r);
            }
            if let Some(w) = u.calibration_result.take() {
                let early = !run.finished;
                if early && iphone && run.phone {
                    // The webcam gave up early (e.g. no eyes found); the iPhone carries on.
                    tracing::info!("webcam calibration stopped early ({}); the iPhone run continues", w.as_ref().err().map_or("", String::as_str));
                    self.inner.cancel_calibration();
                } else if early {
                    // The run is over for the shell: the iPhone part stops too.
                    if let Some(p) = &self.phone {
                        p.cancel(run.g);
                    }
                    self.run = None;
                    u.calibration_result = Some(w);
                    return u;
                }
                run.webcam_runs = webcam_runs.filter(|_| w.is_ok());
                run.webcam = Some(w);
            }
            if run.finished && run.webcam.is_none() && !run.touch_up && iphone && run.phone && webcam_failed {
                // No webcam result will come (camera unavailable).
                run.webcam = Some(Err(webcam_text));
            }
            if let Some(reference_at) = run.reference_at
                && iphone
                && run.phone
                && !u.reference_ready
                && now - reference_at > REFERENCE_WAIT_PHONE
            {
                u.reference_ready = true;
            }
            u.calibration_result = self.joined(now);
        } else if u.calibration_result.is_some() {
            // A run this backend does not know about (should not happen): pass it on.
        }
        u
    }

    fn begin_calibration(&mut self) {
        self.generation += 1;
        let g = self.generation;
        let phone = self.phone_takes_part();
        self.inner.begin_calibration();
        if phone && let Some(p) = &self.phone {
            p.begin(g);
        }
        self.run = Some(Run::new(g, false, phone, self.compute_timeout));
    }

    fn begin_reference(&mut self) -> bool {
        let asked = self.inner.begin_reference();
        if let Some(r) = &mut self.run {
            r.reference_at = Some(self.clock.now());
        }
        asked
    }

    fn calibration_stage(&mut self, stage: &CalibrationStage) {
        self.inner.calibration_stage(stage);
    }

    fn raw_recording(&self) -> Option<&Path> {
        self.inner.raw_recording()
    }

    fn begin_target(&mut self, index: usize, pos: [f32; 2]) {
        self.inner.begin_target(index, pos);
        if let (Some(r), Some(p)) = (&self.run, &self.phone)
            && r.phone
        {
            p.begin_target(r.g, pos);
        }
    }

    fn end_target(&mut self, index: usize) {
        self.inner.end_target(index);
        if let (Some(r), Some(p)) = (&self.run, &self.phone)
            && r.phone
        {
            p.end_target(r.g);
        }
    }

    fn begin_head_movement(&mut self, index: usize, pos: [f32; 2]) {
        self.inner.begin_head_movement(index, pos);
        if let (Some(r), Some(p)) = (&self.run, &self.phone)
            && r.phone
        {
            p.head_movement(r.g, Some(pos));
        }
    }

    fn end_head_movement(&mut self) {
        self.inner.end_head_movement();
        if let (Some(r), Some(p)) = (&self.run, &self.phone)
            && r.phone
        {
            p.head_movement(r.g, None);
        }
    }

    fn begin_touch_up(&mut self) {
        self.generation += 1;
        let g = self.generation;
        let iphone = self.source() == GazeSource::Iphone;
        let possible = self.phone_takes_part() && self.state.calibration.is_some();
        // A re-centre corrects the source in use only.
        if iphone {
            let mut run = Run::new(g, true, true, self.compute_timeout);
            run.webcam = Some(Err("not re-centred".into()));
            self.run = Some(run);
            if possible && let Some(p) = &self.phone {
                p.begin_touch_up(g);
            } else if let Some(r) = &mut self.run {
                r.phone_result = Some(Err("no iPhone calibration to re-centre".into()));
            }
        } else {
            self.inner.begin_touch_up();
            self.run = Some(Run::new(g, true, false, self.compute_timeout));
        }
    }

    fn finish_calibration(&mut self) {
        let touch_up_on_phone = self.run.as_ref().is_some_and(|r| r.touch_up && r.phone);
        if !touch_up_on_phone {
            self.inner.finish_calibration();
        }
        if let Some(r) = &mut self.run {
            r.finished = true;
            r.finished_at = Some(self.clock.now());
            if r.phone
                && let Some(p) = &self.phone
            {
                p.finish(r.g);
            }
        }
    }

    fn cancel_calibration(&mut self) {
        self.inner.cancel_calibration();
        if let Some(r) = self.run.take() {
            if let Some(p) = &self.phone {
                p.cancel(r.g);
            }
            self.notice = kept_webcam_notice(&r);
        }
    }

    fn set_preview_enabled(&mut self, enabled: bool) {
        self.inner.set_preview_enabled(enabled);
    }

    fn reset_calibration(&mut self) {
        self.inner.reset_calibration();
        if let Some(r) = self.run.take()
            && let Some(p) = &self.phone
        {
            p.cancel(r.g);
        }
        if let Some(p) = &self.phone {
            p.reset();
        }
    }

    fn set_tuning(&mut self, tuning: &LiveTuning) {
        self.inner.set_tuning(tuning);
        self.calibrate_key = tuning.calibrate_key.clone();
        self.compute_timeout = f64::from(tuning.compute_timeout_seconds);
        let s = PhoneSettings {
            enabled: tuning.phone_enabled,
            port: tuning.phone_port,
            source: tuning.gaze_source,
            smoothing: tuning.smoothing,
            covariance_scale: tuning.covariance_scale,
        };
        if s != self.settings {
            self.settings = s.clone();
            if let Some(p) = &self.phone {
                p.set_settings(s);
            }
        }
    }

    fn info(&self) -> BackendInfo {
        let mut i = self.inner.info();
        i.source = self.source();
        i.comparison = self.last_comparison;
        i.phone = Some(self.phone.as_ref().map_or_else(|| self.state.clone(), PhoneInput::state));
        if self.source() == GazeSource::Iphone {
            // The quick re-centre corrects the source in use.
            i.touch_up = self.state.calibration.is_some();
        }
        i
    }

    fn phone_pairing_changed(&mut self) {
        if let Some(p) = &self.phone {
            p.pairing_changed();
        }
    }

    fn set_phone_wanted(&mut self, wanted: bool) {
        if let Some(p) = &self.phone {
            p.set_wanted(wanted);
        }
    }

    fn shutdown(&mut self) {
        if let Some(mut p) = self.phone.take() {
            p.shutdown();
        }
        self.inner.shutdown();
    }
}

impl CombinedBackend {
    fn webcam_status_failed(&self) -> bool {
        matches!(self.webcam_status, BackendStatus::NoCamera(_) | BackendStatus::Error(_))
    }
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
    use std::time::{Duration, Instant};

    use gaze_phone::body::{Body, ByeReason};
    use gaze_phone::keys::{PAIRING_KEY_LEN, PairingKey};
    use gaze_phone::sim::{Gaze, PhoneSim, ZSign, synthetic_face};
    use gaze_types::GazeEstimate;

    use super::*;
    use crate::phone::fit::FitConfig;
    use crate::phone::fit::tests::{DOTS_13, screen_point};
    use crate::phone::store::PhoneFiles;
    use crate::phone::worker::{PhoneDevice, clock_ns};

    /// A webcam backend that reports `result` when the run finishes.
    struct FakeWebcam {
        result: Option<Result<CalibrationSummary, String>>,
        finished: bool,
    }

    impl GazeBackend for FakeWebcam {
        fn name(&self) -> &str {
            "fake webcam"
        }
        fn start(&mut self, _: UiWaker, _: TargetMonitor, _: ShellClock) {}
        fn set_target_monitor(&mut self, _: TargetMonitor) {}
        fn poll(&mut self) -> BackendUpdate {
            let mut u = BackendUpdate::status(BackendStatus::Tracking);
            u.estimates = vec![GazeEstimate { pos: [0.9, 0.9], cov: [[0.01, 0.0], [0.0, 0.01]], confidence: 1.0, timestamp: 0.0 }];
            if self.finished {
                u.calibration_result = self.result.take();
            }
            u
        }
        fn begin_calibration(&mut self) {
            self.finished = false;
        }
        fn begin_target(&mut self, _: usize, _: [f32; 2]) {}
        fn end_target(&mut self, _: usize) {}
        fn finish_calibration(&mut self) {
            self.finished = true;
        }
        fn cancel_calibration(&mut self) {}
        fn set_preview_enabled(&mut self, _: bool) {}
    }

    fn webcam_ok(e: f32, run_out: Option<f32>) -> Result<CalibrationSummary, String> {
        Ok(CalibrationSummary { mean_error: e, grade: CalibrationGrade::from_mean_error(e), points_used: 7, points_total: 7, notes: vec!["webcam note".into()], touch_up: None, run_out_error: run_out })
    }

    fn temp_files(name: &str) -> PhoneFiles {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-phone-backend-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        PhoneFiles { dir }
    }

    fn monitor() -> TargetMonitor {
        TargetMonitor { left: 0, top: 0, width: 1920, height: 1080, dpi: 96 }
    }

    fn settings(source: GazeSource) -> PhoneSettings {
        PhoneSettings { enabled: true, port: 0, source, smoothing: 0.2, covariance_scale: 1.0 }
    }

    fn env(files: PhoneFiles) -> PhoneEnvironment {
        PhoneEnvironment { files, bind: IpAddr::V4(Ipv4Addr::LOCALHOST), raw_dir: None, fit: FitConfig::default() }
    }

    fn wait_for(b: &mut CombinedBackend, what: &str, mut done: impl FnMut(&BackendUpdate, &BackendInfo) -> bool) -> BackendUpdate {
        let start = Instant::now();
        loop {
            let u = b.poll();
            if done(&u, &b.info()) {
                return u;
            }
            assert!(start.elapsed() < Duration::from_secs(30), "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The simulated phone on its own loopback socket.
    struct Phone {
        sim: PhoneSim,
        sock: UdpSocket,
        pc: SocketAddr,
        clock: ShellClock,
        z: ZSign,
        received: Vec<Body>,
    }

    impl Phone {
        fn new(key: PairingKey, pc: SocketAddr, clock: ShellClock, z: ZSign) -> Self {
            let sock = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            sock.set_nonblocking(true).unwrap();
            let mut sim = PhoneSim::new(key).unwrap();
            // The phone's clock is far from the PC's; the receiver corrects it.
            sim.set_clock_offset_ns(7_000_000_000_123);
            Self { sim, sock, pc, clock, z, received: Vec::new() }
        }

        fn pump(&mut self) {
            let mut buf = [0u8; 2048];
            while let Ok((n, _)) = self.sock.recv_from(&mut buf) {
                if let Some(b) = self.sim.receive(&buf[..n], clock_ns(&self.clock)) {
                    self.received.push(b);
                }
            }
        }

        fn connect(&mut self) {
            let start = Instant::now();
            while !self.sim.connected() {
                let hello = self.sim.hello(clock_ns(&self.clock));
                self.sock.send_to(&hello, self.pc).unwrap();
                std::thread::sleep(Duration::from_millis(30));
                self.pump();
                assert!(start.elapsed() < Duration::from_secs(5), "no WELCOME");
            }
        }

        /// Frames for `seconds`, looking where `gaze(t)` says.
        fn stream(&mut self, seconds: f64, gaze: impl Fn(f64) -> Gaze) {
            let start = Instant::now();
            while start.elapsed().as_secs_f64() < seconds {
                let now = clock_ns(&self.clock);
                let face = synthetic_face(&gaze(start.elapsed().as_secs_f64()), self.z);
                if let Some(d) = self.sim.frame(now, now - 4_000_000, Some(face)) {
                    self.sock.send_to(&d, self.pc).unwrap();
                }
                self.pump();
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    fn look(u: f32, v: f32) -> impl Fn(f64) -> Gaze {
        move |t| {
            let s = (t * 7.0).sin() as f32;
            Gaze { head: [0.01 * s, 0.15, 0.6], yaw: 0.02 * s, pitch: 0.0, target: screen_point(u, v), blink: 0.0 }
        }
    }

    /// The whole path over loopback with the face at negative z: pairing key, HELLO/WELCOME,
    /// frames, a calibration on the same dots as a webcam that fails, the live estimate from
    /// the iPhone only, the quiet-phone status, reset (calibration gone, pairing kept), unpair
    /// (BYE to the phone, socket closed).
    #[test]
    fn loopback_calibration_with_the_iphone_as_source() {
        let files = temp_files("e2e");
        let key = PairingKey::from_bytes([42u8; PAIRING_KEY_LEN]);
        files.save_key(&key).unwrap();
        let webcam = FakeWebcam { result: Some(Err("the eyes were not found".into())), finished: false };
        let mut b = CombinedBackend::new(Box::new(webcam), env(files.clone()), settings(GazeSource::Iphone), "Ctrl+Alt+C".into(), 20.0);
        let clock = ShellClock::new();
        b.start(UiWaker::noop(), monitor(), clock);
        b.set_active(true);
        let u = wait_for(&mut b, "listening", |_, i| i.phone.as_ref().is_some_and(|p| p.listening.is_some()));
        assert!(matches!(u.status, BackendStatus::NoPhone(_)), "{:?}", u.status);
        let pc = b.info().phone.unwrap().listening.unwrap();
        assert!(pc.ip().is_loopback());
        let mut phone = Phone::new(key, pc, clock, ZSign::Negative);
        phone.connect();
        phone.stream(0.2, look(0.5, 0.5));
        let u = wait_for(&mut b, "connected", |_, i| i.phone.as_ref().is_some_and(|p| p.device.is_some()));
        assert_eq!(u.status, BackendStatus::NeedsCalibration);
        let PhoneDevice { model, .. } = b.info().phone.unwrap().device.unwrap();
        assert_eq!(model.as_deref(), Some("simulated phone"));

        // Calibration: the same dots go to both sources.
        b.begin_calibration();
        for (i, d) in DOTS_13.iter().take(7).enumerate() {
            b.begin_target(i, *d);
            phone.stream(0.4, look(d[0], d[1]));
            b.end_target(i);
            let _ = b.poll();
        }
        b.begin_head_movement(7, [0.5, 0.5]);
        phone.stream(0.8, |t| {
            let p = (t * 8.0) as f32;
            Gaze { head: [0.04 * p.sin(), 0.15 + 0.03 * (0.7 * p).cos(), 0.6 + 0.05 * (1.3 * p).sin()], yaw: 0.2 * p.sin(), pitch: 0.15 * (0.7 * p).cos(), target: screen_point(0.5, 0.5), blink: 0.0 }
        });
        b.end_head_movement();
        b.finish_calibration();
        let start = Instant::now();
        let result = loop {
            phone.stream(0.05, look(0.5, 0.5));
            if let Some(r) = b.poll().calibration_result {
                break r;
            }
            assert!(start.elapsed() < Duration::from_secs(30), "no calibration result");
        };
        let s = result.expect("the iPhone calibrates although the webcam failed");
        eprintln!("result: {s:?}");
        assert!(s.mean_error < 0.1, "{}", s.mean_error);
        assert_eq!((s.points_used, s.points_total), (7, 7));
        assert!(s.notes.iter().any(|n| n.starts_with("Webcam: not calibrated (the eyes were not found)")), "{:?}", s.notes);
        assert!(s.notes.iter().any(|n| n.starts_with("iPhone (in use): held-out error")), "{:?}", s.notes);
        // Committed and saved.
        let saved = wait_for(&mut b, "saved", |_, i| i.phone.as_ref().is_some_and(|p| p.calibration.is_some()));
        assert!(files.calibration().exists());
        let _ = saved;

        // Live: estimates come from the iPhone only (the fake webcam's are at 0.9, 0.9).
        let mut estimates = Vec::new();
        let start = Instant::now();
        while estimates.len() < 20 {
            phone.stream(0.03, look(0.3, 0.6));
            let u = b.poll();
            assert_eq!(u.status, BackendStatus::Tracking);
            estimates.extend(u.estimates);
            assert!(start.elapsed() < Duration::from_secs(10), "no estimates");
        }
        assert!(estimates.iter().all(|e| (e.pos[0] - 0.9).abs() > 0.2), "a webcam estimate got through");
        let last = estimates.last().unwrap();
        assert!((last.pos[0] - 0.3).abs() < 0.1 && (last.pos[1] - 0.6).abs() < 0.1, "{last:?}");

        // The phone goes quiet: a clear status, and no switch to the webcam.
        std::thread::sleep(Duration::from_millis(1300));
        let u = b.poll();
        assert!(matches!(&u.status, BackendStatus::NoPhone(m) if m.contains("stopped sending")), "{:?}", u.status);
        assert!(u.estimates.iter().all(|e| (e.pos[0] - 0.9).abs() > 0.2));

        // Reset: both calibrations go, the pairing stays.
        b.reset_calibration();
        wait_for(&mut b, "reset", |_, i| i.phone.as_ref().is_some_and(|p| p.calibration.is_none()));
        assert!(!files.calibration().exists());
        assert!(files.load_key().unwrap().is_some());

        // Unpair: the phone hears BYE (unpaired) and the socket closes.
        files.delete_key().unwrap();
        b.phone_pairing_changed();
        wait_for(&mut b, "unpaired", |_, i| i.phone.as_ref().is_some_and(|p| !p.paired && p.listening.is_none()));
        std::thread::sleep(Duration::from_millis(50));
        phone.pump();
        assert!(phone.received.iter().any(|m| matches!(m, Body::Bye(bye) if bye.reason == ByeReason::UNPAIRED)), "{:?}", phone.received.last());
        b.shutdown();
        let _ = std::fs::remove_dir_all(&files.dir);
    }

    /// Webcam as the source and the iPhone input off: everything as without the iPhone.
    #[test]
    fn iphone_off_leaves_the_webcam_as_it_was() {
        let files = temp_files("off");
        let webcam = FakeWebcam { result: Some(webcam_ok(0.12, None)), finished: false };
        let mut s = settings(GazeSource::Webcam);
        s.enabled = false;
        let mut b = CombinedBackend::new(Box::new(webcam), env(files.clone()), s, "Ctrl+Alt+C".into(), 20.0);
        b.start(UiWaker::noop(), monitor(), ShellClock::new());
        let u = b.poll();
        assert_eq!(u.status, BackendStatus::Tracking);
        assert_eq!(u.estimates.len(), 1);
        b.begin_calibration();
        b.begin_target(0, [0.5, 0.5]);
        b.end_target(0);
        b.finish_calibration();
        let r = wait_for(&mut b, "result", |u, _| u.calibration_result.is_some()).calibration_result.unwrap();
        assert_eq!(r, webcam_ok(0.12, None));
        std::thread::sleep(Duration::from_millis(100));
        assert!(b.info().phone.unwrap().listening.is_none(), "no socket while the iPhone input is off");
        b.shutdown();
        assert!(!files.dir.exists(), "nothing written");
    }

    #[test]
    fn statuses_and_notes() {
        let now = 100.0;
        let mut s = PhoneState { enabled: true, paired: true, listening: Some("127.0.0.1:5".parse().unwrap()), ..PhoneState::default() };
        assert_eq!(phone_status(&s, false, now), BackendStatus::Paused);
        assert!(matches!(phone_status(&s, true, now), BackendStatus::NoPhone(m) if m.contains("Waiting")));
        s.device = Some(PhoneDevice { model: None, os: None, app: None, peer: "127.0.0.1:6".parse().unwrap() });
        s.last_frame = Some(now - 2.0);
        assert!(matches!(phone_status(&s, true, now), BackendStatus::NoPhone(m) if m.contains("stopped")));
        s.last_frame = Some(now - 0.1);
        assert_eq!(phone_status(&s, true, now), BackendStatus::NoFace);
        s.face = true;
        assert_eq!(phone_status(&s, true, now), BackendStatus::NeedsCalibration);
        for (change, want) in [
            (PhoneState { enabled: false, ..s.clone() }, "off"),
            (PhoneState { paired: false, ..s.clone() }, "No iPhone is paired"),
            (PhoneState { listen_error: Some("port in use".into()), ..s.clone() }, "port in use"),
        ] {
            assert!(matches!(phone_status(&change, true, now), BackendStatus::NoPhone(m) if m.contains(want)), "{want}");
        }
        assert!(phone_status(&PhoneState { listening: None, ..s.clone() }, true, now).is_warming_up());
        assert!(BackendStatus::NoPhone("x".into()).can_calibrate());
    }

    fn phone_calibrated(set_aside: usize, data: compare::PhoneRuns) -> Result<PhoneOutcome, String> {
        Ok(PhoneOutcome::Calibrated { held_out: 0.051, nested: true, run_out: Some(0.07), runs: 2, set_aside, dots: (13, 13), data: compare::Shared::new(data) })
    }

    fn no_runs() -> compare::PhoneRuns {
        compare::PhoneRuns { runs: Vec::new(), cfg: FitConfig::default() }
    }

    #[test]
    fn notes_and_the_card() {
        let phone = phone_calibrated(1, no_runs());
        let webcam = webcam_ok(0.1496, Some(0.2216));
        // No comparison (e.g. too few dots in common): each source's own figures, and why.
        let too_few = Outcome::TooFew { dots: 4, runs: 1 };
        let notes = comparison_notes(GazeSource::Webcam, Some(&webcam), Some(&phone), Some(&too_few));
        assert_eq!(
            notes.all(),
            vec![
                "Webcam (in use): held-out error 0.150, leave-one-run-out 0.222 (its own figures).".to_string(),
                "iPhone: held-out error 0.051, leave-one-run-out 0.070 (2 runs) (its own figures).".to_string(),
                "The iPhone stands at another angle than in 1 earlier run(s); those were set aside.".to_string(),
                "No like-for-like comparison: only 4 dots had usable data from both (6 needed).".to_string(),
            ]
        );
        assert_eq!(notes.card(), notes.all(), "no comparison: each source's own figures");
        // With the comparison, the card gives it instead of the two incomparable own figures.
        let f = |webcam, iphone| compare::Figures { webcam, iphone, measurements: 26, dots: 13, runs: 2 };
        let done = Outcome::Done(Comparison { held_out: f(0.161, 0.062), run_out: Some(f(0.231, 0.083)), seconds: 0.3 });
        let notes = comparison_notes(GazeSource::Iphone, Some(&webcam), Some(&phone), Some(&done));
        assert_eq!(
            notes.card(),
            vec![
                "The iPhone stands at another angle than in 1 earlier run(s); those were set aside.".to_string(),
                "Same dots for both (13 dots in 2 runs, 26 measurements), choices redone in every fold: held-out error webcam 0.161, iPhone 0.062.".to_string(),
                "Leave-one-run-out on the same dots (13 dots in 2 runs, 26 measurements): webcam 0.231, iPhone 0.083.".to_string(),
            ]
        );
        let notes = comparison_notes(GazeSource::Iphone, Some(&Err("no eyes".into())), Some(&Err("too few dots".into())), None);
        assert_eq!(notes.all(), vec!["Webcam: not calibrated (no eyes).".to_string(), "iPhone (in use): not calibrated (too few dots).".to_string()]);
        assert_eq!(notes.card(), notes.all());
    }

    /// Point of the log gate: no comparison line unless the iPhone took part.
    #[test]
    fn comparison_log_only_with_the_iphone() {
        let webcam = webcam_ok(0.12, None);
        let notes = comparison_notes(GazeSource::Webcam, Some(&webcam), None, None);
        assert_eq!(comparison_log_line(false, &notes, None), None);
        let phone = phone_calibrated(0, no_runs());
        let notes = comparison_notes(GazeSource::Webcam, Some(&webcam), Some(&phone), Some(&Outcome::OutOfTime));
        let line = comparison_log_line(true, &notes, Some(&Outcome::OutOfTime)).unwrap();
        assert!(line.contains("Webcam (in use): held-out error 0.120") && line.contains("not computed: out of time"), "{line}");
    }

    #[test]
    fn result_is_due_before_the_shell_stops_waiting() {
        assert_eq!(result_wait(20.0), 19.0);
        assert_eq!(result_wait(1.0), 0.5);
        assert_eq!(result_wait(1.5), 0.75);
        for t in [1.0, 2.0, 5.0, 12.0, 30.0, 300.0] {
            assert!(result_wait(t) < t);
        }
    }

    /// A backend with the iPhone input on and paired, without its worker (no socket): the
    /// iPhone's part never answers.
    fn without_worker(webcam: FakeWebcam, compute_timeout: f64) -> CombinedBackend {
        let mut b = CombinedBackend::new(Box::new(webcam), env(temp_files("unused")), settings(GazeSource::Webcam), "Ctrl+Alt+C".into(), compute_timeout);
        b.pending = None;
        b.state.paired = true;
        b
    }

    /// With a short `compute_timeout_seconds` the joined result comes before the shell stops
    /// waiting, with the iPhone's part reported late; it is never held past that.
    #[test]
    fn short_compute_timeout_hands_over_the_webcam_result_in_time() {
        let webcam = FakeWebcam { result: Some(webcam_ok(0.12, None)), finished: false };
        let mut b = without_worker(webcam, 1.0);
        b.begin_calibration();
        assert!(b.run.as_ref().unwrap().phone, "the iPhone takes part");
        b.finish_calibration();
        let finished = b.clock.now();
        assert!(b.poll().calibration_result.is_none(), "waits for the iPhone at first");
        let r = loop {
            if let Some(r) = b.poll().calibration_result {
                break r;
            }
            assert!(b.clock.now() - finished < 1.0, "the shell would have given up");
            std::thread::sleep(Duration::from_millis(5));
        };
        let waited = b.clock.now() - finished;
        assert!((0.5..0.9).contains(&waited), "{waited}");
        let s = r.unwrap();
        assert_eq!(s.mean_error, 0.12);
        assert!(s.notes.iter().any(|n| n == "iPhone: not calibrated (its fit did not finish in time)."), "{:?}", s.notes);
        assert!(b.poll().notice.is_none());
    }

    /// The shell stops waiting (or the user cancels) after the webcam calibration was saved:
    /// a banner says it was kept.
    #[test]
    fn cancel_after_the_webcam_result_says_it_was_kept() {
        let webcam = FakeWebcam { result: Some(webcam_ok(0.1234, None)), finished: false };
        let mut b = without_worker(webcam, 20.0);
        b.begin_calibration();
        b.finish_calibration();
        assert!(b.poll().calibration_result.is_none());
        assert!(b.run.as_ref().unwrap().webcam.is_some(), "the webcam's result is in (and saved)");
        b.cancel_calibration();
        let notice = b.poll().notice.unwrap();
        assert_eq!(notice, "The webcam calibration had already finished and was kept (held-out error 0.123); only the iPhone part did not finish.");
        assert!(b.poll().notice.is_none(), "once");
        // Cancelled before the webcam's result: nothing was saved, no banner.
        let webcam = FakeWebcam { result: None, finished: false };
        let mut b = without_worker(webcam, 20.0);
        b.begin_calibration();
        b.finish_calibration();
        let _ = b.poll();
        b.cancel_calibration();
        assert!(b.poll().notice.is_none());
    }

    /// The join with real data on both sides: the comparison runs on the runs both recorded
    /// (the new iPhone run tagged with the new webcam run) and its lines reach the card.
    #[test]
    fn join_compares_like_for_like() {
        use crate::landmark_pool::builder_for;
        use crate::landmark_pool::tests::{synthetic_run, thirteen_dots};
        use crate::phone::fit::tests::run_at;
        use gaze_landmarks::LandmarkCalibrationConfig;
        let cfg = LandmarkCalibrationConfig::default();
        let builder = builder_for(&[synthetic_run(1, 6, [0.0, 0.0], false), synthetic_run(2, 6, [0.0, 0.0], false)], &cfg).unwrap();
        let ids = [builder.run_id(0).unwrap(), builder.run_id(1).unwrap()];
        let dots = thirteen_dots();
        let mut earlier = run_at(&dots, [0.0, 0.15, 0.6], 0.01, ZSign::Negative, 31);
        earlier.webcam_run = Some(ids[0]);
        // The new iPhone run is untagged until the join tags it with the new webcam run.
        let new = run_at(&dots, [0.02, 0.14, 0.62], 0.01, ZSign::Negative, 32);
        let data = compare::PhoneRuns { runs: vec![earlier, new], cfg: FitConfig::default() };
        let webcam = FakeWebcam { result: None, finished: false };
        let mut b = without_worker(webcam, 60.0);
        b.begin_calibration();
        b.finish_calibration();
        let run = b.run.as_mut().unwrap();
        run.webcam = Some(webcam_ok(0.15, None));
        run.webcam_runs = Some(compare::Shared::new(builder));
        run.phone_result = Some(phone_calibrated(0, data));
        let start = Instant::now();
        let s = loop {
            if let Some(r) = b.joined(b.clock.now()) {
                break r.unwrap();
            }
            assert!(start.elapsed() < Duration::from_secs(50), "no comparison");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert!(s.notes.iter().any(|n| n.starts_with("Same dots for both (13 dots in 2 runs, 26 measurements)")), "{:?}", s.notes);
        assert!(s.notes.iter().any(|n| n.starts_with("Leave-one-run-out on the same dots")), "{:?}", s.notes);
        assert!(!s.notes.iter().any(|n| n.contains("its own figures")), "{:?}", s.notes);
        let c = b.info().comparison.unwrap();
        assert_eq!((c.held_out.dots, c.held_out.runs, c.held_out.measurements), (13, 2, 26));
    }
}
