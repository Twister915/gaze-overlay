//! [`LandmarkEngine`]: gaze-landmarks' [`LandmarkGazeTracker`] (a face-mesh model run by
//! Windows ML, iris and eyelid geometry, head pose) behind the [`GazeEngine`] seam.
//!
//! Differences from the classical engine the pipeline sees:
//! * the tracker follows the face from its own previous mesh, so OS face boxes are only needed
//!   to (re)acquire it: while it tracks, [`GazeEngine::face_interval`] drops to a keep-alive
//!   ([`KEEPALIVE_FACE_INTERVAL`]);
//! * its "head reference" is just a few frames with both irises found;
//! * the model can fail at run time (an inference error): after [`FAULT_LIMIT`] failures in a
//!   row the frame carries a failure message, which the pipeline turns into an error status;
//! * it can take the camera's colour planes ([`Frame::Yuv420`], converted only inside the
//!   model's crop), used when [`crate::pipeline::TRACK_IN_COLOR`] is on.

use std::path::Path;
use std::time::Instant;

use gaze_core::{Quality, TrackingState};
use gaze_landmarks::{
    FeatureSet, Frame, LandmarkCalibration, LandmarkCalibrationBuilder, LandmarkCalibrationConfig, LandmarkCalibrationError,
    LandmarkDebug, LandmarkGazeTracker, LandmarkObservation, LandmarkQuality, LandmarkReference, LandmarkTrackerConfig, PostureModel,
    SetupMatch, TouchUpBuilder, TouchUpError,
};
use gaze_types::{FaceBox, GrayImage};

use crate::backend::{MarkerColor, PreviewMarker};
use crate::config::PostureModelSetting;
use crate::engine::{EngineFit, EngineFrame, EngineInput, EngineKind, FitFailure, GazeEngine, PoolOutcome, PostureRefit, TouchUpFailure, TouchUpFit};
use crate::phone::compare::Shared;
use crate::landmark_pool::{PoolRun, RunPool, builder_for, describe_setup, head_movement_check, pool_decision, transfer_error};
use crate::messages;
use crate::pipeline::PipelineConfig;
use crate::recorder::LandmarkRow;
use gaze_capture::ChromaPlanes;

/// Consecutive frames on which the model failed before the engine reports a failure (about two
/// seconds at 30 fps: a one-off hiccup, e.g. a GPU driver reset, does not trigger it).
pub const FAULT_LIMIT: u32 = 60;

/// Seconds between OS face detections while the tracker follows the face by itself: a
/// keep-alive (the box is a sanity check on the track then).
pub const KEEPALIVE_FACE_INTERVAL: f64 = 1.0;

/// While the tracker is not tracking, the last OS face box is passed again on frames without a
/// fresh one for this long (seconds), so re-acquisition does not wait for the next detection.
pub const STALE_BOX_SECONDS: f64 = 0.5;

/// The tracker settings from the pipeline's: smoothing (`temporal`), coasting and the head
/// terms (`[tracking] use_parallax`). The rest (reference frames, blink and eye-confidence
/// thresholds, the model's crop) are gaze-landmarks' own defaults: the classical keys for those
/// do not apply.
pub fn tracker_config(cfg: &PipelineConfig) -> LandmarkTrackerConfig {
    LandmarkTrackerConfig {
        temporal: cfg.tracker.temporal,
        max_coast_seconds: cfg.tracker.max_coast_seconds,
        head_terms: cfg.calibration.use_parallax,
        ..LandmarkTrackerConfig::default()
    }
}

/// The calibration settings from the pipeline's: sample confidence and the minimum number of
/// dots. Acceptance is gaze-landmarks' own rule (a fit is refused only when it is no better than
/// a constant guess), so `calibration_max_error` does not apply. Without head terms the feature
/// sets are restricted to head-free ones.
pub fn calibration_config(cfg: &PipelineConfig) -> LandmarkCalibrationConfig {
    let mut c = LandmarkCalibrationConfig {
        min_confidence: cfg.calibration.min_confidence,
        min_targets: cfg.calibration.min_targets,
        posture_model: posture_model(cfg.posture_model),
        ..LandmarkCalibrationConfig::default()
    };
    if !cfg.calibration.use_parallax {
        let mut sets: Vec<FeatureSet> = Vec::new();
        for s in c.feature_sets.iter().map(|s| s.without_head()) {
            if !sets.contains(&s) {
                sets.push(s);
            }
        }
        c.feature_sets = sets;
    }
    c
}

/// gaze-landmarks' preset for the setting.
pub fn posture_model(s: PostureModelSetting) -> PostureModel {
    match s {
        PostureModelSetting::Steady => PostureModel::STEADY,
        PostureModelSetting::Sharp => PostureModel::SHARP,
    }
}

/// The setting a calibration's posture model corresponds to (`None` for a model the app does
/// not offer).
pub fn posture_setting(m: PostureModel) -> Option<PostureModelSetting> {
    [PostureModelSetting::Steady, PostureModelSetting::Sharp].into_iter().find(|s| posture_model(*s) == m)
}

/// Loads the model at `model` and wraps the tracker (the [`crate::engine::LandmarkLoader`]).
pub fn load(model: &Path, cfg: &PipelineConfig) -> Result<Box<dyn GazeEngine>, String> {
    Ok(Box::new(load_engine(model, cfg)?))
}

/// [`load`], unboxed.
pub fn load_engine(model: &Path, cfg: &PipelineConfig) -> Result<LandmarkEngine, String> {
    let started = Instant::now();
    let tracker = LandmarkGazeTracker::new(model, tracker_config(cfg)).map_err(|e| e.to_string())?;
    tracing::info!("landmark model loaded in {:.2} s, running on {:?}", started.elapsed().as_secs_f64(), tracker.detector().device());
    Ok(LandmarkEngine::new(tracker, calibration_config(cfg)))
}

/// The landmark tracker, its pool of calibration runs and what the last frame left for the
/// preview.
pub struct LandmarkEngine {
    tracker: LandmarkGazeTracker,
    calibration_config: LandmarkCalibrationConfig,
    /// The reference captured since the last `begin_reference_capture`.
    reference: Option<LandmarkReference>,
    runs: PoolState,
    /// The last frame's measurement (for `add_sample`) and preview data.
    observation: Option<LandmarkObservation>,
    state: TrackingState,
    quality: LandmarkQuality,
    debug: LandmarkDebug,
    last_box: Option<(FaceBox, f64)>,
    faults: FaultWatch,
    /// A quick re-centre in progress, with the serialized calibration it is fitted for (the
    /// correction is only applied to that calibration).
    touch: Option<(TouchUpBuilder, Vec<u8>)>,
}

impl LandmarkEngine {
    /// Around a loaded tracker.
    pub fn new(tracker: LandmarkGazeTracker, calibration_config: LandmarkCalibrationConfig) -> Self {
        Self {
            tracker,
            calibration_config,
            reference: None,
            runs: PoolState::default(),
            observation: None,
            state: TrackingState::NoFace,
            quality: LandmarkQuality::default(),
            debug: LandmarkDebug::default(),
            last_box: None,
            faults: FaultWatch::default(),
            touch: None,
        }
    }

    /// Whether the quick re-centre in progress predicts with the head-pose terms (tests: it
    /// must follow the tracker's `use_parallax`).
    #[cfg(test)]
    pub(crate) fn touch_up_head_terms(&self) -> Option<bool> {
        self.touch.as_ref().map(|(b, _)| b.head_terms())
    }

    /// The box to pass with this frame: the fresh one, else (only while the tracker has lost
    /// the face) a recent one.
    fn face_for_frame(&mut self, face: Option<FaceBox>, t: f64) -> Option<FaceBox> {
        if let Some(b) = face {
            self.last_box = Some((b, t));
            return Some(b);
        }
        if self.tracker.detector().is_tracking() {
            // A stale box far from the track would make the detector drop it.
            return None;
        }
        self.last_box.filter(|(_, bt)| t >= *bt && t - bt <= STALE_BOX_SECONDS).map(|(b, _)| b)
    }
}

/// The colour planes, when they fit the luma (4:2:0, `ceil(w/2) x ceil(h/2)`).
fn matching_planes<'a>(gray: &GrayImage, chroma: Option<&'a ChromaPlanes>) -> Option<&'a ChromaPlanes> {
    let (cw, ch) = (gray.width.div_ceil(2), gray.height.div_ceil(2));
    let fits = |p: &GrayImage| p.width == cw && p.height == ch && p.data.len() == (cw * ch) as usize;
    chroma.filter(|c| gray.data.len() == (gray.width * gray.height) as usize && fits(&c.u) && fits(&c.v))
}

impl GazeEngine for LandmarkEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Landmarks
    }

    fn accepts_color(&self) -> bool {
        true
    }

    fn reset(&mut self) {
        self.tracker.reset();
        self.last_box = None;
        self.observation = None;
        self.state = TrackingState::NoFace;
    }

    fn set_temporal(&mut self, temporal: gaze_core::TemporalConfig) {
        self.tracker.set_temporal(temporal);
    }

    fn pool_len(&self, bytes: &[u8]) -> Option<usize> {
        crate::landmark_pool::RunPool::from_bytes(bytes).ok().map(|p| p.len())
    }

    fn face_interval(&self, configured: f64) -> f64 {
        face_interval(configured, self.tracker.detector().is_tracking())
    }

    fn process(&mut self, frame: EngineInput<'_>, face: Option<FaceBox>, t: f64) -> EngineFrame {
        let face = self.face_for_frame(face, t);
        let gray = frame.gray;
        let input = match matching_planes(gray, frame.chroma) {
            Some(c) => Frame::Yuv420 { width: gray.width, height: gray.height, y: &gray.data, u: &c.u.data, v: &c.v.data },
            None => Frame::Gray(gray),
        };
        let out = self.tracker.process(input, face, t);
        let failure = self.faults.update(self.tracker.consecutive_faults(), out.fault.as_deref());
        let reference_captured = out.new_reference.is_some();
        if let Some(r) = out.new_reference {
            self.reference = Some(r);
        }
        let landmarks = out.observation.as_ref().map(|o| landmark_row(o, gray.width));
        self.observation = out.observation;
        self.state = out.state;
        self.quality = out.quality;
        self.debug = out.debug;
        EngineFrame {
            state: out.state,
            gaze: out.gaze,
            reference_captured,
            quality: core_quality(&out.quality),
            features: None,
            landmarks,
            raw_gaze: out.debug.raw_gaze,
            failure,
        }
    }

    fn preview_overlay(&self, scale: f32, markers: &mut Vec<PreviewMarker>) -> String {
        if self.state == TrackingState::Tracking {
            overlay_markers(&self.debug, scale, markers);
        }
        readout(self.state, &self.quality, self.observation.as_ref())
    }

    fn begin_reference_capture(&mut self) {
        self.tracker.begin_reference_capture();
        self.reference = None;
        self.runs.abandon();
    }

    fn start_samples(&mut self) -> bool {
        match self.reference.take() {
            Some(r) => {
                self.runs.start(r);
                true
            }
            None => false,
        }
    }

    /// Keeps the tracker's observation exactly as it came (eye-appearance patch included).
    fn add_sample(&mut self, target: [f32; 2]) -> bool {
        self.observation.as_ref().is_some_and(|obs| self.runs.add(target, obs))
    }

    fn wants_head_movement(&self) -> bool {
        true
    }

    fn add_head_movement_sample(&mut self, target: [f32; 2]) -> bool {
        self.runs.head_movement_shown = true;
        self.observation.as_ref().is_some_and(|obs| self.runs.add_head_movement(target, obs))
    }

    /// The run takes the camera set-up signature the tracker built over it before fitting.
    fn fit(&mut self) -> Result<EngineFit, FitFailure> {
        self.runs.set_setup(self.tracker.run_setup_signature());
        self.runs.fit(&self.calibration_config)
    }

    /// The builder comes from the tracker, so its predictions use the tracker's head-terms
    /// setting (`use_parallax`) and match what the overlay shows.
    fn begin_touch_up(&mut self) -> bool {
        self.touch = self.tracker.touch_up_builder().zip(self.tracker.calibration().map(LandmarkCalibration::to_bytes));
        self.touch.is_some()
    }

    fn add_touch_up_sample(&mut self, target: [f32; 2]) -> bool {
        match (&mut self.touch, &self.observation) {
            (Some((b, _)), Some(obs)) => b.add_sample(target, obs),
            _ => false,
        }
    }

    /// Refused when the installed calibration is no longer the one the dots were measured
    /// against (another calibration was installed, refitted or cleared in between): the
    /// correction would land on a calibration it was not fitted for.
    fn finish_touch_up(&mut self) -> Result<TouchUpFit, TouchUpFailure> {
        let (b, fitted_for) = self.touch.take().ok_or_else(|| TouchUpFailure::Other("no quick re-centre is running".into()))?;
        let mut cal = self.tracker.calibration().cloned().ok_or(TouchUpFailure::CalibrationChanged)?;
        if cal.to_bytes() != fitted_for {
            return Err(TouchUpFailure::CalibrationChanged);
        }
        let (correction, report) = b.fit(None).map_err(|e| match e {
            TouchUpError::Degenerate => TouchUpFailure::Implausible,
            e @ TouchUpError::NoDots { .. } => TouchUpFailure::TooFewFrames(e.to_string()),
        })?;
        for d in &report.dots {
            tracing::info!(
                "quick re-centre dot at {:.2}, {:.2}: {} frames, off by {:+.3}, {:+.3} before, {:+.3}, {:+.3} after",
                d.target[0],
                d.target[1],
                d.samples,
                d.before[0],
                d.before[1],
                d.after[0],
                d.after[1]
            );
        }
        cal.set_correction(Some(correction));
        let corrected = cal.to_bytes();
        cal.set_correction(None);
        Ok(TouchUpFit {
            before: report.mean_error_before,
            after: report.mean_error_after,
            typical: cal.nested_error().unwrap_or_else(|| cal.mean_error()),
            dots: report.dots.len(),
            kind: format!("{:?}", report.kind),
            corrected,
            uncorrected: cal.to_bytes(),
        })
    }

    fn cancel_touch_up(&mut self) {
        self.touch = None;
    }

    fn setup_check(&self) -> Option<SetupMatch> {
        self.tracker.setup_check()
    }

    fn describe_calibration(&self, bytes: &[u8]) -> Option<String> {
        let c = LandmarkCalibration::from_bytes(bytes).ok()?;
        Some(format!(
            "{} model ({}), held-out error {}{}",
            c.feature_set().name(),
            c.posture_model().name(),
            c.nested_error().map_or_else(|| format!("{:.4} (LOTO)", c.mean_error()), |e| format!("{e:.4} (nested)")),
            if c.correction().is_some() { ", with a quick re-centre correction" } else { "" }
        ))
    }

    fn posture_model_of(&self, bytes: &[u8]) -> Option<PostureModelSetting> {
        LandmarkCalibration::from_bytes(bytes).ok().and_then(|c| posture_setting(c.posture_model()))
    }

    fn set_posture_model(&mut self, model: PostureModelSetting) -> bool {
        let m = posture_model(model);
        let changed = self.calibration_config.posture_model != m;
        self.calibration_config.posture_model = m;
        changed
    }

    fn refit_pool(&mut self) -> PostureRefit {
        let runs = self.runs.pool().runs();
        let Some(b) = builder_for(runs, &self.calibration_config) else { return PostureRefit::Nothing };
        match fit_builder(&b) {
            Ok(mut f) => {
                f.pool = Some(PoolOutcome { earlier: runs.len() - 1, total: runs.len(), fresh_start: false, run_out_error: None });
                PostureRefit::Refitted(f)
            }
            Err(e) => PostureRefit::Failed(e),
        }
    }

    /// Drops this run only (the committed pool is untouched). The tracker's own cancel stops a
    /// capture in progress, keeping the model and the face track; the calibration it restores
    /// is cleared again because the pipeline reinstalls the one it wants right after.
    fn abandon_run(&mut self) {
        self.tracker.cancel_reference_capture();
        self.tracker.clear_calibration();
        self.reference = None;
        self.runs.abandon();
    }

    fn keeps_runs(&self) -> bool {
        true
    }

    fn pool_bytes(&self) -> Option<Vec<u8>> {
        self.runs.pool_bytes()
    }

    fn load_pool(&mut self, bytes: &[u8]) -> Result<usize, String> {
        self.runs.load(bytes)
    }

    fn clear_pool(&mut self) {
        self.runs.clear();
    }

    fn commit_run(&mut self) {
        self.runs.commit();
    }

    fn decode_calibration(&self, bytes: &[u8]) -> Result<[u32; 2], String> {
        LandmarkCalibration::from_bytes(bytes).map(|c| c.reference().frame_size).map_err(|e| e.to_string())
    }

    fn install_calibration(&mut self, bytes: &[u8]) -> Result<(), String> {
        let cal = LandmarkCalibration::from_bytes(bytes).map_err(|e| e.to_string())?;
        self.tracker.set_calibration(cal);
        Ok(())
    }

    fn clear_calibration(&mut self) {
        self.tracker.clear_calibration();
    }

    fn calibration_bytes(&self) -> Option<Vec<u8>> {
        self.tracker.calibration().map(LandmarkCalibration::to_bytes)
    }
}

/// The engine's calibration runs: the committed pool, the run being collected, and the pool a
/// fitted run would make (until the shell accepts or drops the fit).
#[derive(Debug, Default)]
pub struct PoolState {
    pool: RunPool,
    current: Option<PoolRun>,
    pending: Option<RunPool>,
    /// The current run had a head-movement step (even if none of its frames was usable).
    head_movement_shown: bool,
}

impl PoolState {
    /// The committed runs.
    pub fn pool(&self) -> &RunPool {
        &self.pool
    }

    /// A run against `reference` begins (a run not yet fitted is dropped).
    pub fn start(&mut self, reference: LandmarkReference) {
        self.current = Some(PoolRun::new(reference));
        self.pending = None;
        self.head_movement_shown = false;
    }

    /// The current run's sample list for `obs` at `target`: `None` without a run, for another
    /// reference's observation, or a non-finite target.
    fn accepts(&mut self, target: [f32; 2], obs: &LandmarkObservation) -> Option<&mut PoolRun> {
        self.current.as_mut().filter(|run| obs.reference_id == run.reference.id && target.iter().all(|v| v.is_finite()))
    }

    /// Adds an observation of the current run as it came from the tracker; false without a
    /// run, for another reference's observation, or a non-finite target.
    pub fn add(&mut self, target: [f32; 2], obs: &LandmarkObservation) -> bool {
        self.accepts(target, obs).map(|run| run.samples.push((target, *obs))).is_some()
    }

    /// Adds a head-movement observation of the current run (the user looks at `target` and
    /// moves the head); false as for [`Self::add`].
    pub fn add_head_movement(&mut self, target: [f32; 2], obs: &LandmarkObservation) -> bool {
        self.head_movement_shown = true;
        self.accepts(target, obs).map(|run| run.posture.push((target, *obs))).is_some()
    }

    /// The camera set-up signature of the current run.
    pub fn set_setup(&mut self, setup: Option<gaze_landmarks::SetupSignature>) {
        if let Some(run) = self.current.as_mut() {
            run.setup = setup;
        }
    }

    /// Fits the current run (see [`fit_pooled`]); the pool it implies waits for
    /// [`Self::commit`]. A run with a head-movement step reports how much the head moved.
    pub fn fit(&mut self, cfg: &LandmarkCalibrationConfig) -> Result<EngineFit, FitFailure> {
        let Some(run) = self.current.take() else { return Err(FitFailure::NoSamples) };
        let check = self.head_movement_shown.then(|| head_movement_check(&run.posture, cfg.min_confidence));
        let (mut fit, pending) = fit_pooled(&self.pool, run, cfg)?;
        fit.head_movement = check;
        self.pending = Some(pending);
        Ok(fit)
    }

    /// The last fit was accepted.
    pub fn commit(&mut self) {
        if let Some(p) = self.pending.take() {
            self.pool = p;
        }
    }

    /// The run (collecting or fitted) is dropped; the committed pool stays.
    pub fn abandon(&mut self) {
        self.current = None;
        self.pending = None;
        self.head_movement_shown = false;
    }

    /// The committed pool serialized, when not empty.
    pub fn pool_bytes(&self) -> Option<Vec<u8>> {
        (!self.pool.is_empty()).then(|| self.pool.to_bytes())
    }

    /// Replaces the committed pool with a saved one.
    pub fn load(&mut self, bytes: &[u8]) -> Result<usize, String> {
        self.pool = RunPool::from_bytes(bytes)?;
        self.pending = None;
        Ok(self.pool.len())
    }

    /// Empties everything.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// OS face-detection interval: the configured one while the face must be found, a keep-alive
/// (never faster than configured) while the tracker follows it.
pub fn face_interval(configured: f64, tracking: bool) -> f64 {
    if tracking { configured.max(KEEPALIVE_FACE_INTERVAL) } else { configured }
}

/// Fits `b` and maps the outcome (the nested held-out error is computed inside gaze-landmarks'
/// `fit`, within its own time budget).
pub fn fit_builder(b: &LandmarkCalibrationBuilder) -> Result<EngineFit, FitFailure> {
    fit_with_run_out(b).map(|(f, _)| f)
}

/// [`fit_builder`] plus the leave-one-run-out error (with several runs).
fn fit_with_run_out(b: &LandmarkCalibrationBuilder) -> Result<(EngineFit, Option<f32>), FitFailure> {
    let started = Instant::now();
    let result = b.fit();
    let fit_seconds = started.elapsed().as_secs_f64();
    match result {
        Ok((cal, report)) => Ok((
            EngineFit {
                calibration: cal.to_bytes(),
                frame_size: cal.reference().frame_size,
                model: format!("{} ({})", report.feature_set.name(), cal.posture_model().name()),
                loto_error: report.mean_error,
                median_error: report.median_error,
                max_error: report.max_error,
                nested_error: report.nested_mean_error.filter(|e| e.is_finite()),
                dots_used: report.targets.iter().filter(|t| t.used).count(),
                fit_seconds,
                pool: None,
                comparison: None,
                head_movement: None,
            },
            report.run_out_error.filter(|e| e.is_finite()),
        )),
        Err(e) => Err(fit_failure(&e)),
    }
}

/// The held-out error a fit is judged by: nested when computed, else the selected model's own.
fn honest(f: &EngineFit) -> f32 {
    f.nested_error.unwrap_or(f.loto_error)
}

/// The pooling decision's log line (info, or a warning); tests also print it, for the numbers.
fn log_decision(line: String, warn: bool) {
    if warn {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
    #[cfg(test)]
    eprintln!("{line}");
}

/// Fits a new `run` alone and, when `pool` has earlier runs, pooled with them; decides which to
/// use (see [`camera_moved`]: the earlier runs' own calibration, fitted without the nested
/// error, is tried on the new run) and returns that fit with the pool it implies (to become the
/// committed pool if the shell accepts the fit). A run that cannot be fitted alone fails, and
/// the pool is left as it was. Logs the numbers and the decision on every calibration.
pub fn fit_pooled(pool: &RunPool, run: PoolRun, cfg: &LandmarkCalibrationConfig) -> Result<(EngineFit, RunPool), FitFailure> {
    let solo_builder = builder_for(std::slice::from_ref(&run), cfg).expect("one run");
    let (mut solo, _) = fit_with_run_out(&solo_builder)?;
    let solo_error = honest(&solo);
    let solo_text = format!("{solo_error:.4} ({})", if solo.nested_error.is_some() { "nested" } else { "LOTO, nested skipped" });
    let earlier = pool.earlier_for_new_run();
    if earlier.is_empty() {
        log_decision(format!("calibration runs: 0 earlier runs; new run alone: held-out error {solo_text}; decision: start a set with this run (1 run)"), false);
        solo.pool = Some(PoolOutcome { earlier: 0, total: 1, fresh_start: false, run_out_error: None });
        solo.comparison = Some(Shared::new(solo_builder));
        return Ok((solo, RunPool::from_runs(vec![run])));
    }
    let n = earlier.len();
    let started = Instant::now();
    let quick = LandmarkCalibrationConfig { nested: false, ..cfg.clone() };
    let transfer = builder_for(earlier, &quick)
        .and_then(|b| b.fit().ok())
        .and_then(|(cal, _)| transfer_error(&cal, &run, cfg.min_confidence));
    let mut all = earlier.to_vec();
    all.push(run.clone());
    let all_builder = builder_for(&all, cfg).expect("runs");
    // The new run's camera view against the earlier runs' (`None` when a side has no signature).
    let setup = all_builder.current_run_setup_match();
    let pooled = fit_with_run_out(&all_builder);
    let extra_seconds = started.elapsed().as_secs_f64();
    let num = |e: Option<f32>| e.map_or_else(|| "n/a".to_string(), |e| format!("{e:.4}"));
    let decision = pool_decision(transfer, solo_error, setup.map(|m| m.verdict));
    match pooled {
        Ok((mut p, run_out)) => {
            let moved = decision.fresh_start;
            log_decision(
                format!(
                    "calibration runs: {n} earlier run(s); pooled: leave-one-run-out error {}, held-out {:.4}; earlier runs on the new run: {}; new run alone: held-out error {solo_text}; camera view against the earlier runs: {}; decision: {} ({})",
                    num(run_out),
                    honest(&p),
                    num(transfer),
                    describe_setup(setup.as_ref()),
                    if moved {
                        "the set-up changed (camera moved?): start a new set with this run (1 run)".to_string()
                    } else {
                        format!("add the run ({} runs)", n + 1)
                    },
                    decision.reason
                ),
                false,
            );
            // The time of all three fits.
            let total_seconds = solo.fit_seconds + extra_seconds;
            if moved {
                solo.pool = Some(PoolOutcome { earlier: 0, total: 1, fresh_start: true, run_out_error: None });
                solo.comparison = Some(Shared::new(solo_builder));
                solo.fit_seconds = total_seconds;
                Ok((solo, RunPool::from_runs(vec![run])))
            } else {
                p.fit_seconds = total_seconds;
                p.pool = Some(PoolOutcome { earlier: n, total: n + 1, fresh_start: false, run_out_error: run_out });
                p.comparison = Some(Shared::new(all_builder));
                Ok((p, pool.with(run)))
            }
        }
        Err(e) => {
            // Rare (the new run fits alone, the pool does not); in doubt the runs are kept, and
            // the new run's own calibration is used this time.
            log_decision(
                format!(
                    "calibration runs: {n} earlier run(s); the pooled fit failed ({e}); earlier runs on the new run: {}; new run alone: held-out error {solo_text}; camera view against the earlier runs: {}; decision: add the run ({} runs), use its own calibration this time",
                    num(transfer),
                    describe_setup(setup.as_ref()),
                    n + 1
                ),
                true,
            );
            solo.pool = Some(PoolOutcome { earlier: n, total: n + 1, fresh_start: false, run_out_error: None });
            solo.comparison = Some(Shared::new(solo_builder));
            Ok((solo, pool.with(run)))
        }
    }
}

/// gaze-landmarks' fit errors in the engine-neutral terms.
pub fn fit_failure(e: &LandmarkCalibrationError) -> FitFailure {
    match e {
        LandmarkCalibrationError::TooFewTargets { usable, required } => FitFailure::TooFewTargets { usable: *usable, required: *required },
        LandmarkCalibrationError::TooInaccurate { mean_error, limit, .. } => FitFailure::TooInaccurate { mean_error: *mean_error, limit: *limit },
        LandmarkCalibrationError::Degenerate => FitFailure::Degenerate,
        LandmarkCalibrationError::ReferenceMismatch { .. } => FitFailure::ReferenceMismatch,
    }
}

/// The engine-neutral quality numbers (openness, validity, blink, confidence) in gaze-core's
/// struct; its classical-only fields stay zero (the recorder leaves their columns empty).
pub fn core_quality(q: &LandmarkQuality) -> Quality {
    Quality {
        eye_openness: q.eye_openness,
        eye_valid: q.eye_valid,
        eye_disagreement: q.eye_disagreement,
        blink: q.blink,
        confidence: q.confidence,
        ..Quality::default()
    }
}

/// The recorder's landmark columns for one observation (`frame_width` in pixels).
pub fn landmark_row(o: &LandmarkObservation, frame_width: u32) -> LandmarkRow {
    let f = &o.features;
    LandmarkRow {
        presence: o.quality.presence,
        iris: [f.eyes[0].iris, f.eyes[1].iris],
        iris_confidence: o.quality.eye_confidence,
        openness: [f.eyes[0].openness, f.eyes[1].openness],
        pose: [f.yaw, f.pitch, f.roll],
        eye_span: f.log_scale.exp() * frame_width as f32,
        head_position: f.head_position,
    }
}

/// Preview geometry (frame pixels times `s`): the model's crop (white), each eye's lid contour
/// and corners (yellow when used, red when dropped), the iris ring and centre (cyan), and the
/// rigid points the head pose comes from (green).
pub fn overlay_markers(d: &LandmarkDebug, s: f32, markers: &mut Vec<PreviewMarker>) {
    let p = |q: [f32; 2]| [q[0] * s, q[1] * s];
    if let Some(roi) = d.roi {
        markers.push(PreviewMarker::Polyline { points: roi.map(p).to_vec(), closed: true, color: MarkerColor::White });
    }
    for e in &d.eyes {
        let color = if e.valid { MarkerColor::Yellow } else { MarkerColor::Red };
        markers.push(PreviewMarker::Polyline { points: e.contour.map(p).to_vec(), closed: true, color });
        markers.push(PreviewMarker::Point { pos: p(e.outer), color });
        markers.push(PreviewMarker::Point { pos: p(e.inner), color });
        if e.iris_radius.is_finite() && e.iris_radius > 0.0 {
            markers.push(PreviewMarker::Circle { center: p(e.iris_center), radius: e.iris_radius * s, color: MarkerColor::Cyan });
            markers.push(PreviewMarker::Point { pos: p(e.iris_center), color: MarkerColor::Cyan });
        }
    }
    for r in d.rigid {
        markers.push(PreviewMarker::Point { pos: p(r), color: MarkerColor::Green });
    }
}

/// The engine's part of the preview readout.
pub fn readout(state: TrackingState, q: &LandmarkQuality, obs: Option<&LandmarkObservation>) -> String {
    if state == TrackingState::NoFace {
        return "looking for a face".to_string();
    }
    let pose = obs.map_or(String::new(), |o| format!(" · yaw {:+.0}° pitch {:+.0}°", o.features.yaw.to_degrees(), o.features.pitch.to_degrees()));
    format!(
        "presence {:.2} · iris {:.2}/{:.2}{pose} · conf {:.2}{}",
        q.presence,
        q.eye_confidence[0],
        q.eye_confidence[1],
        q.confidence,
        if q.blink { " · blink" } else { "" }
    )
}

/// Turns the tracker's consecutive-fault count into a failure message once it reaches
/// [`FAULT_LIMIT`], logging the transitions once.
#[derive(Debug, Default)]
pub struct FaultWatch {
    failing: bool,
    reported_first: bool,
}

impl FaultWatch {
    /// `consecutive`: the tracker's count after this frame; `fault`: this frame's error.
    pub fn update(&mut self, consecutive: u32, fault: Option<&str>) -> Option<String> {
        if let Some(f) = fault
            && !self.reported_first
        {
            // The first error of a streak, once; the rest of it only if it persists.
            tracing::warn!("landmark model error: {f}");
            self.reported_first = true;
        }
        if consecutive >= FAULT_LIMIT {
            if !self.failing {
                tracing::error!("landmark model failed on {consecutive} frames in a row; last error: {}", fault.unwrap_or("?"));
                self.failing = true;
            }
            return Some(messages::LANDMARK_MODEL_FAILING.to_string());
        }
        if consecutive == 0 {
            if self.failing {
                tracing::info!("landmark model working again");
            }
            self.failing = false;
            self.reported_first = false;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaze_landmarks::{EyeDebug, EyeFeatures, LandmarkFeatures};

    #[test]
    fn settings_map_onto_gaze_landmarks() {
        let mut cfg = PipelineConfig::default();
        cfg.tracker.temporal.process_noise *= 3.0;
        cfg.tracker.max_coast_seconds = 0.8;
        cfg.calibration.min_confidence = 0.42;
        cfg.calibration.min_targets = 7;
        cfg.calibration.max_mean_error = 0.01;
        let t = tracker_config(&cfg);
        let d = LandmarkTrackerConfig::default();
        assert_eq!((t.temporal, t.max_coast_seconds, t.head_terms), (cfg.tracker.temporal, 0.8, true));
        // Its own thresholds, not the classical ones.
        assert_eq!((t.reference_frames, t.blink_ratio, t.min_eye_confidence), (d.reference_frames, d.blink_ratio, d.min_eye_confidence));
        let c = calibration_config(&cfg);
        let dc = LandmarkCalibrationConfig::default();
        assert_eq!((c.min_confidence, c.min_targets), (0.42, 7));
        // Acceptance is the crate's baseline-relative rule, not the classical limit.
        assert_eq!((c.max_mean_error, c.max_relative_error), (dc.max_mean_error, dc.max_relative_error));
        assert_eq!(c.feature_sets, dc.feature_sets);

        // No parallax: no head terms anywhere.
        cfg.calibration.use_parallax = false;
        assert!(!tracker_config(&cfg).head_terms);
        let c = calibration_config(&cfg);
        assert!(!c.feature_sets.is_empty());
        for s in &c.feature_sets {
            assert_eq!(*s, s.without_head(), "{}", s.name());
        }
        let mut unique = c.feature_sets.clone();
        unique.dedup();
        assert_eq!(unique.len(), c.feature_sets.len());
    }

    #[test]
    fn face_detection_slows_down_while_tracking() {
        assert_eq!(face_interval(0.25, false), 0.25);
        assert_eq!(face_interval(0.25, true), KEEPALIVE_FACE_INTERVAL);
        assert_eq!(face_interval(2.0, true), 2.0, "never faster than configured");
    }

    #[test]
    fn faults_need_a_streak_and_clear_on_recovery() {
        let mut w = FaultWatch::default();
        for n in 1..FAULT_LIMIT {
            assert_eq!(w.update(n, Some("boom")), None, "{n}");
        }
        let m = w.update(FAULT_LIMIT, Some("boom")).expect("failing");
        assert_eq!(m, messages::LANDMARK_MODEL_FAILING);
        assert!(w.update(FAULT_LIMIT + 1, Some("boom")).is_some());
        assert_eq!(w.update(0, None), None);
        assert_eq!(w.update(1, Some("again")), None);
    }

    fn observation() -> LandmarkObservation {
        let eye = |h: f32, v: f32, open: f32| EyeFeatures { iris: [h, v], openness: open, confidence: 0.8, valid: true, ..EyeFeatures::default() };
        LandmarkObservation {
            timestamp: 1.0,
            reference_id: 7,
            features: LandmarkFeatures {
                eyes: [eye(0.05, -0.01, 0.3), eye(0.04, -0.02, 0.28)],
                yaw: 0.2,
                pitch: -0.1,
                roll: 0.03,
                head_position: [0.5, 0.4],
                log_scale: (0.125f32).ln(),
            },
            quality: LandmarkQuality {
                presence: 0.99,
                eye_confidence: [0.8, 0.6],
                eye_openness: [1.0, 0.9],
                eye_valid: [true, false],
                eye_disagreement: 0.1,
                blink: false,
                confidence: 0.7,
            },
            patch: None,
        }
    }

    #[test]
    fn rows_quality_and_readout() {
        let o = observation();
        let r = landmark_row(&o, 1280);
        assert_eq!((r.presence, r.iris, r.iris_confidence), (0.99, [[0.05, -0.01], [0.04, -0.02]], [0.8, 0.6]));
        assert_eq!((r.openness, r.pose, r.head_position), ([0.3, 0.28], [0.2, -0.1, 0.03], [0.5, 0.4]));
        assert!((r.eye_span - 160.0).abs() < 1e-3, "{}", r.eye_span);

        let q = core_quality(&o.quality);
        assert_eq!((q.eye_openness, q.eye_valid, q.confidence, q.blink), ([1.0, 0.9], [true, false], 0.7, false));
        assert_eq!((q.anchor_ncc, q.nose_ncc, q.eye_quality), (0.0, 0.0, [0.0; 2]));

        assert_eq!(readout(TrackingState::NoFace, &o.quality, None), "looking for a face");
        let text = readout(TrackingState::Tracking, &o.quality, Some(&o));
        assert_eq!(text, "presence 0.99 · iris 0.80/0.60 · yaw +11° pitch -6° · conf 0.70");
        let blink = LandmarkQuality { blink: true, ..o.quality };
        assert!(readout(TrackingState::Coasting, &blink, None).ends_with("conf 0.70 · blink"));
    }

    #[test]
    fn preview_geometry() {
        let eye = |x: f32, valid| EyeDebug {
            outer: [x, 100.0],
            inner: [x + 40.0, 100.0],
            contour: std::array::from_fn(|k| [x + k as f32, 100.0]),
            iris_center: [x + 20.0, 100.0],
            iris_radius: 8.0,
            valid,
        };
        let d = LandmarkDebug {
            face_box: None,
            roi: Some([[0.0, 0.0], [200.0, 0.0], [200.0, 200.0], [0.0, 200.0]]),
            eyes: [eye(50.0, true), eye(120.0, false)],
            rigid: [[100.0, 150.0]; 6],
            raw_gaze: None,
        };
        let mut m = Vec::new();
        overlay_markers(&d, 0.5, &mut m);
        let count = |f: fn(&PreviewMarker) -> bool| m.iter().filter(|x| f(x)).count();
        assert_eq!(count(|x| matches!(x, PreviewMarker::Polyline { closed: true, .. })), 3, "crop and two lids");
        assert_eq!(count(|x| matches!(x, PreviewMarker::Circle { color: MarkerColor::Cyan, .. })), 2);
        assert_eq!(count(|x| matches!(x, PreviewMarker::Point { color: MarkerColor::Green, .. })), 6);
        assert_eq!(count(|x| matches!(x, PreviewMarker::Point { color: MarkerColor::Red, .. })), 2, "the dropped eye's corners");
        // Scaled to the preview image.
        assert!(m.iter().any(|x| matches!(x, PreviewMarker::Circle { center, radius, .. } if *center == [35.0, 50.0] && *radius == 4.0)));
        assert!(m.iter().any(|x| matches!(x, PreviewMarker::Polyline { points, .. } if points[2] == [100.0, 100.0])));
    }

    #[test]
    fn fit_errors_map() {
        let e = LandmarkCalibrationError::TooFewTargets { usable: 2, required: 6 };
        assert_eq!(fit_failure(&e), FitFailure::TooFewTargets { usable: 2, required: 6 });
        assert_eq!(fit_failure(&LandmarkCalibrationError::Degenerate), FitFailure::Degenerate);
        assert_eq!(fit_failure(&LandmarkCalibrationError::ReferenceMismatch { expected: 1, got: 2 }), FitFailure::ReferenceMismatch);
    }

    #[test]
    fn colour_planes_must_match_the_luma() {
        let gray = GrayImage::new(5, 3);
        let ok = ChromaPlanes { u: GrayImage::new(3, 2), v: GrayImage::new(3, 2) };
        assert!(matching_planes(&gray, Some(&ok)).is_some());
        let bad = ChromaPlanes { u: GrayImage::new(2, 2), v: GrayImage::new(3, 2) };
        assert!(matching_planes(&gray, Some(&bad)).is_none());
        assert!(matching_planes(&gray, None).is_none());
    }

    /// Synthetic samples for `dots` x `per_dot` frames: iris and lids follow the dot, with
    /// noise and a little head motion.
    fn synthetic_builder(dots: &[[f32; 2]], per_dot: usize, cfg: LandmarkCalibrationConfig) -> LandmarkCalibrationBuilder {
        let reference = LandmarkReference { id: 1, frame_size: [1280, 720], openness: [0.28; 2], eye_span: 160.0, pose: [0.0; 3], head_position: [0.5, 0.4] };
        let mut b = LandmarkCalibrationBuilder::new(reference, cfg);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut noise = move || {
            // xorshift, uniform in [-0.5, 0.5)
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        for (i, d) in dots.iter().enumerate() {
            for k in 0..per_dot {
                let mut eye = |dx: f32| EyeFeatures {
                    iris: [0.25 * (d[0] - 0.5) + dx + 0.01 * noise(), 0.08 * (d[1] - 0.5) + 0.01 * noise()],
                    openness: 0.28 - 0.06 * (d[1] - 0.5) + 0.005 * noise(),
                    upper_lid: -0.14 + 0.05 * (d[1] - 0.5) + 0.004 * noise(),
                    lower_lid: 0.12 + 0.004 * noise(),
                    iris_visible: 0.8 + 0.02 * noise(),
                    width: 40.0,
                    tilt: 0.0,
                    confidence: 0.9,
                    valid: true,
                };
                let features = LandmarkFeatures {
                    eyes: [eye(0.0), eye(0.01)],
                    yaw: 0.02 * noise(),
                    pitch: 0.02 * noise(),
                    roll: 0.01 * noise(),
                    head_position: [0.5 + 0.005 * noise(), 0.4 + 0.005 * noise()],
                    log_scale: (0.125f32).ln() + 0.01 * noise(),
                };
                let quality = LandmarkQuality {
                    presence: 0.99,
                    eye_confidence: [0.9; 2],
                    eye_openness: [1.0; 2],
                    eye_valid: [true; 2],
                    confidence: 0.9,
                    ..LandmarkQuality::default()
                };
                // No appearance patch: the default feature sets do not use one.
                let obs = LandmarkObservation { timestamp: (i * per_dot + k) as f64 / 30.0, reference_id: 1, features, quality, patch: None };
                b.add_sample(*d, &obs).expect("same reference");
            }
        }
        b
    }

    /// The thirteen-dot layout the overlay shows.
    fn thirteen_dots() -> Vec<[f32; 2]> {
        let mut v = vec![[0.5, 0.5]];
        for y in [0.1, 0.5, 0.9] {
            for x in [0.1, 0.5, 0.9] {
                if [x, y] != [0.5, 0.5] {
                    v.push([x, y]);
                }
            }
        }
        v.extend([[0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7]]);
        v
    }

    fn run_into(state: &mut PoolState, run: &PoolRun) {
        state.start(run.reference);
        for (t, o) in &run.samples {
            assert!(state.add(*t, o));
        }
    }

    /// First run, a second from the same set-up, an abandoned third, and a run from a moved
    /// camera, through the engine's run state as the pipeline drives it.
    #[test]
    fn runs_pool_up_and_a_moved_camera_starts_fresh() {
        use crate::landmark_pool::tests::synthetic_run;
        let cfg = calibration_config(&PipelineConfig::default());
        let mut s = PoolState::default();
        assert_eq!(s.fit(&cfg), Err(FitFailure::NoSamples));

        run_into(&mut s, &synthetic_run(1, 20, [0.0; 2], false));
        let f = s.fit(&cfg).expect("first run fits");
        assert_eq!(f.pool, Some(PoolOutcome { earlier: 0, total: 1, fresh_start: false, run_out_error: None }));
        assert!(s.pool().is_empty(), "nothing committed before the shell accepts");
        s.commit();
        assert_eq!(s.pool().len(), 1);

        run_into(&mut s, &synthetic_run(2, 20, [0.0; 2], false));
        let f = s.fit(&cfg).expect("second run fits");
        assert_eq!(f.pool, Some(PoolOutcome { earlier: 1, total: 2, fresh_start: false, run_out_error: f.pool.and_then(|p| p.run_out_error) }));
        assert!(f.pool.and_then(|p| p.run_out_error).is_some_and(|e| e.is_finite() && e > 0.0), "two runs report a leave-one-run-out error");
        s.commit();
        assert_eq!(s.pool().len(), 2);

        // Abandoned while collecting, and after a fit the shell did not take: the pool stays.
        let third = synthetic_run(3, 20, [0.0; 2], false);
        run_into(&mut s, &third);
        s.abandon();
        assert_eq!(s.fit(&cfg), Err(FitFailure::NoSamples));
        run_into(&mut s, &third);
        assert!(s.fit(&cfg).is_ok());
        s.abandon();
        s.commit();
        assert_eq!(s.pool().len(), 2);
        // Another reference's observations are refused.
        s.start(third.reference);
        let other = synthetic_run(4, 1, [0.0; 2], false);
        assert!(!s.add(other.samples[0].0, &other.samples[0].1));

        // The whole mapping shifted (camera moved): a fresh start with the new run only.
        run_into(&mut s, &synthetic_run(5, 20, [0.12, 0.08], false));
        let f = s.fit(&cfg).expect("moved run fits alone");
        assert_eq!(f.pool, Some(PoolOutcome { earlier: 0, total: 1, fresh_start: true, run_out_error: None }));
        s.commit();
        assert_eq!(s.pool().len(), 1);
        assert_eq!(s.pool().runs()[0].reference.id, crate::landmark_pool::tests::reference(5).id);

        // The pool survives a save and load; clear empties it.
        let bytes = s.pool_bytes().expect("a pool");
        let mut t = PoolState::default();
        assert_eq!(t.load(&bytes), Ok(1));
        assert_eq!(t.pool(), s.pool());
        t.clear();
        assert!(t.pool().is_empty() && t.pool_bytes().is_none());
        assert!(t.load(b"junk").is_err());
    }

    /// The landmark fit (nested held-out error included) runs on the camera worker while the
    /// shell waits up to 20 s (`compute_timeout_seconds`). Timed here on 13 dots x 30 frames
    /// and six times that; run with `--nocapture` to see the numbers.
    #[test]
    fn fit_time_is_far_below_the_shell_timeout() {
        let dots = thirteen_dots();
        assert_eq!(dots.len(), 13);
        for per_dot in [30, 180] {
            let b = synthetic_builder(&dots, per_dot, calibration_config(&PipelineConfig::default()));
            let started = Instant::now();
            let fit = fit_builder(&b).expect("synthetic data fit");
            let total = started.elapsed().as_secs_f64();
            println!(
                "landmark fit, 13 dots x {per_dot} samples: {total:.3} s ({} model, LOTO {:.4}, nested {:?}, {} dots)",
                fit.model, fit.loto_error, fit.nested_error, fit.dots_used
            );
            assert_eq!(fit.dots_used, 13);
            assert!(fit.loto_error < 0.05, "{fit:?}");
            assert!(total < 5.0, "{total:.2} s leaves too little margin under the 20 s timeout");
        }
    }
}
