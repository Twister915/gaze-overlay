//! The landmark tracker's pool of calibration runs.
//!
//! Each calibration (Ctrl+Alt+C) adds a run; the calibration is fitted on all runs pooled,
//! which made the error in a new sitting about a quarter smaller than one run did (0.126 instead
//! of 0.170 of the screen on recordings), provided the runs come from the same camera
//! position. A run whose set-up evidently changed (camera moved, seating
//! changed) restarts the pool (see [`pool_decision`]). At most [`MAX_RUNS`] runs are kept, the
//! oldest dropped first.
//!
//! The pool keeps every run's raw observations (what [`LandmarkCalibrationBuilder::add_sample`]
//! and [`LandmarkCalibrationBuilder::add_posture_sample`] were given) and its camera set-up
//! signature, so any subset of runs can be refitted, under any posture model: gaze-landmarks'
//! builder can only drop its newest run. Persisted beside `calibration.bin` as
//! `calibration-samples.bin`, wrapped in the same context header ([`crate::saved`]). Blob
//! format, little-endian:
//!
//! ```text
//! "GZOVPOOL"           8 bytes magic
//! version              u32 (= 2; version 1 files, without the last two items per run, are read)
//! run count            u32
//! per run:
//!   reference          id u64, frame w/h u32 x2, openness x2, eye span, yaw, pitch, roll,
//!                      head x, head y (f32 x8)
//!   sample count       u32
//!   per sample:        target x, y (f32 x2); timestamp (f64);
//!                      per eye: iris along/across, openness, upper lid, lower lid,
//!                        iris visible, width, tilt, confidence (f32 x9), valid (u8);
//!                      yaw, pitch, roll, head x, head y, log scale (f32 x6);
//!                      presence, eye confidence x2, eye openness x2 (f32 x5),
//!                        eye valid x2 (u8 x2), eye disagreement (f32), blink (u8),
//!                        confidence (f32);
//!                      patch flag (u8), then PATCH_LEN i16 in units of 1/1024 when 1
//!   head-movement sample count   u32, then the samples as above (target = the fixation dot)
//!   set-up flag        u8, then SetupSignature::ENCODED_LEN bytes when 1
//! FNV-1a 64 of everything before it   u64
//! ```

use gaze_landmarks::{
    EyeFeatures, EyePatch, LandmarkCalibration, LandmarkCalibrationBuilder, LandmarkCalibrationConfig, LandmarkFeatures, LandmarkObservation,
    LandmarkQuality, LandmarkReference, PATCH_LEN, SetupMatch, SetupSignature, SetupVerdict,
};

/// Runs kept in the pool; a further run drops the oldest. Six runs are some three minutes of
/// calibrating; older ones are likely to predate a change of set-up anyway.
pub const MAX_RUNS: usize = 6;

/// The moved-camera rule ([`camera_moved`]): the error of the earlier runs' calibration on the
/// new run (the "transfer" error: how well the pool would have tracked this sitting) must
/// exceed this multiple of the new run's own (solo) held-out error...
///
/// Measured on real recordings (held-out error, fraction of the screen): one run predicted from
/// another run at the same camera position, about 0.126 (gaze-landmarks' leave-one-run-out
/// error of two pooled runs, which is the mean of the two transfer errors), while one run's own
/// nested error is about 0.10–0.17 (ratio about 0.75–1.3); runs from different camera positions
/// give 0.37–0.40 (ratio about 2.2–4 against the same solo errors). A ratio of 2 sits between
/// the two.
pub const MOVED_RATIO: f32 = 2.0;

/// ...and exceed it by at least this much (fraction of the screen), so that excellent runs
/// (e.g. 0.03 solo, 0.07 transfer) are never split over a difference nobody would notice. The
/// measured moved-camera cases exceed it by 0.2 or more, the same-camera ones stay below 0.03.
///
/// Both conditions together are deliberately conservative: a missed detection costs one manual
/// "Reset calibration", a false one throws good runs away. Every calibration logs the numbers
/// (pooled leave-one-run-out, transfer, solo, runs, decision) so the rule can be tuned from
/// real logs.
pub const MOVED_MIN_GAP: f32 = 0.10;

/// Whether the new run evidently comes from another set-up than the earlier runs: the earlier
/// runs' calibration predicts it much worse (`transfer`) than it predicts itself held out
/// (`solo`); see [`MOVED_RATIO`] and [`MOVED_MIN_GAP`]. Without a transfer error (the earlier
/// runs did not fit, or nothing could be predicted) there is no evidence, so no.
pub fn camera_moved(transfer: Option<f32>, solo: f32) -> bool {
    match transfer {
        Some(p) if p.is_finite() && solo.is_finite() => p > MOVED_RATIO * solo && p - solo > MOVED_MIN_GAP,
        _ => false,
    }
}

/// Whether a new run starts a fresh set rather than joining the earlier runs, from the two
/// signals: the transfer rule ([`camera_moved`]) and the camera set-up signatures (the new run's
/// against the earlier runs', [`LandmarkCalibrationBuilder::current_run_setup_match`]).
///
/// A fresh start throws good runs away when it is wrong, so it needs a clear signal:
///
/// | transfer rule      | set-up verdict          | decision                                  |
/// |--------------------|-------------------------|-------------------------------------------|
/// | moved              | same                    | keep: the camera evidently did not move   |
/// | moved              | different, unsure, none | fresh start                               |
/// | not moved          | any                     | keep: the earlier runs predict this one   |
/// | no transfer error  | different               | fresh start (nothing contradicts it)      |
/// | no transfer error  | same, unsure, none      | keep                                      |
pub fn pool_decision(transfer: Option<f32>, solo: f32, setup: Option<SetupVerdict>) -> PoolDecision {
    let moved = camera_moved(transfer, solo);
    let transfer_known = transfer.is_some_and(f32::is_finite) && solo.is_finite();
    match (moved, setup) {
        (true, Some(SetupVerdict::Same)) => PoolDecision { fresh_start: false, reason: "the transfer rule says the set-up changed, but the camera's view is the same: keeping the runs" },
        (true, _) => PoolDecision { fresh_start: true, reason: "the earlier runs predict the new run poorly and the camera's view does not say it is the same" },
        (false, Some(SetupVerdict::Different)) if !transfer_known => {
            PoolDecision { fresh_start: true, reason: "the camera's view differs and there is no transfer error to contradict it" }
        }
        (false, Some(SetupVerdict::Different)) => {
            PoolDecision { fresh_start: false, reason: "the camera's view differs, but the earlier runs still predict the new run: keeping the runs" }
        }
        (false, _) => PoolDecision { fresh_start: false, reason: "no clear sign of a changed set-up" },
    }
}

/// Outcome of [`pool_decision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolDecision {
    /// Start a new set with the new run only.
    pub fresh_start: bool,
    /// Why, for the log.
    pub reason: &'static str,
}

/// A set-up comparison for the log: verdict, background match, aim shift, pose distance.
pub fn describe_setup(m: Option<&SetupMatch>) -> String {
    match m {
        None => "not available (no set-up signature on one side)".to_string(),
        Some(m) => format!(
            "{:?} (background match {}, {} cells, aim shift {:.3} frame widths, pose distance {:.2})",
            m.verdict,
            m.background.map_or_else(|| "n/a".to_string(), |b| format!("{b:.2}")),
            m.cells,
            m.shift_magnitude(),
            m.pose_distance
        ),
    }
}

/// How much the head moved during a run's head-movement step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeadMovementCheck {
    /// Enough movement for the model to tell a nod from a glance.
    Enough,
    /// The head hardly moved: advise moving more next time.
    TooLittle,
    /// Too few usable frames to judge (eyes closed, looked away, face lost).
    TooFewFrames,
}

/// Usable head-movement frames below which the step cannot be judged (a third of the default
/// 10 s at 30 fps, after blinks and low-confidence frames).
pub const MIN_HEAD_MOVEMENT_FRAMES: usize = 60;
/// Standard deviation of head pitch, degrees, from which the user nodded enough (a slow nod of
/// about ±5 degrees gives some 3.5; sitting still gives under 1).
pub const MIN_PITCH_SD_DEG: f32 = 2.5;
/// Standard deviation of head yaw, degrees, from which the user turned enough.
pub const MIN_YAW_SD_DEG: f32 = 4.0;
/// Standard deviation of the log eye span (distance), from which the user leaned enough (about
/// ±5 % closer and back).
pub const MIN_SCALE_SD: f32 = 0.03;

/// Judges the head-movement step from its samples: enough when the head nodded (pitch is what
/// the model must tell from a glance) and also turned or leaned. Frames with a blink or below
/// `min_confidence` are left out, as the calibration does.
pub fn head_movement_check(samples: &[([f32; 2], LandmarkObservation)], min_confidence: f32) -> HeadMovementCheck {
    let used: Vec<&LandmarkObservation> = samples.iter().map(|(_, o)| o).filter(|o| !o.quality.blink && o.quality.confidence >= min_confidence).collect();
    if used.len() < MIN_HEAD_MOVEMENT_FRAMES {
        return HeadMovementCheck::TooFewFrames;
    }
    let sd = |f: &dyn Fn(&LandmarkObservation) -> f32| {
        let n = used.len() as f64;
        let mean = used.iter().map(|o| f64::from(f(o))).sum::<f64>() / n;
        (used.iter().map(|o| (f64::from(f(o)) - mean).powi(2)).sum::<f64>() / n).sqrt() as f32
    };
    let pitch = sd(&|o| o.features.pitch.to_degrees());
    let yaw = sd(&|o| o.features.yaw.to_degrees());
    let scale = sd(&|o| o.features.log_scale);
    let enough = pitch >= MIN_PITCH_SD_DEG && (yaw >= MIN_YAW_SD_DEG || scale >= MIN_SCALE_SD);
    tracing::info!(
        "head-movement step: {} usable frames, head pitch SD {pitch:.1} deg (enough from {MIN_PITCH_SD_DEG}), yaw SD {yaw:.1} deg (from {MIN_YAW_SD_DEG}), distance SD {scale:.3} (from {MIN_SCALE_SD}): {}",
        used.len(),
        if enough { "enough movement" } else { "too little movement" }
    );
    if enough { HeadMovementCheck::Enough } else { HeadMovementCheck::TooLittle }
}

/// Mean over the run's dots of the mean distance between `cal`'s prediction and the dot, for
/// the samples a calibration would accept (no blink, confidence at least `min_confidence`).
/// `None` when nothing could be predicted.
pub fn transfer_error(cal: &LandmarkCalibration, run: &PoolRun, min_confidence: f32) -> Option<f32> {
    let mut per_dot: Vec<([f32; 2], f64, usize)> = Vec::new();
    for (target, obs) in &run.samples {
        if obs.quality.blink || obs.quality.confidence < min_confidence {
            continue;
        }
        let Some(p) = cal.predict_observation(obs) else { continue };
        let d = (p.pos[0] - f64::from(target[0])).hypot(p.pos[1] - f64::from(target[1]));
        if !d.is_finite() {
            continue;
        }
        match per_dot.iter_mut().find(|(t, ..)| t == target) {
            Some((_, sum, n)) => {
                *sum += d;
                *n += 1;
            }
            None => per_dot.push((*target, d, 1)),
        }
    }
    (!per_dot.is_empty()).then(|| (per_dot.iter().map(|(_, s, n)| s / *n as f64).sum::<f64>() / per_dot.len() as f64) as f32)
}

/// One calibration run: its reference, every observation given while a dot was shown, the
/// head-movement step's observations and the camera set-up signature.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolRun {
    /// The head reference captured at the run's first dot.
    pub reference: LandmarkReference,
    /// `(dot position, observation)` in arrival order; observations carry the run's reference
    /// id.
    pub samples: Vec<([f32; 2], LandmarkObservation)>,
    /// The head-movement step: `(fixation dot, observation)` while the user kept looking at the
    /// dot and moved the head ([`LandmarkCalibrationBuilder::add_posture_sample`]).
    pub posture: Vec<([f32; 2], LandmarkObservation)>,
    /// The camera set-up signature of the run (`None` for runs saved before it existed).
    pub setup: Option<SetupSignature>,
}

impl PoolRun {
    /// An empty run against `reference`.
    pub fn new(reference: LandmarkReference) -> Self {
        Self { reference, samples: Vec::new(), posture: Vec::new(), setup: None }
    }
}

/// The committed runs, oldest first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunPool {
    runs: Vec<PoolRun>,
}

impl RunPool {
    /// A pool of `runs` (the newest [`MAX_RUNS`] of them).
    pub fn from_runs(mut runs: Vec<PoolRun>) -> Self {
        let excess = runs.len().saturating_sub(MAX_RUNS);
        runs.drain(..excess);
        Self { runs }
    }

    /// The runs, oldest first.
    pub fn runs(&self) -> &[PoolRun] {
        &self.runs
    }

    /// Number of runs.
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    /// No runs.
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// The runs a new run is pooled with: the newest `MAX_RUNS - 1`.
    pub fn earlier_for_new_run(&self) -> &[PoolRun] {
        &self.runs[self.runs.len().saturating_sub(MAX_RUNS - 1)..]
    }

    /// This pool with `run` added (the oldest dropped beyond [`MAX_RUNS`]).
    pub fn with(&self, run: PoolRun) -> Self {
        let mut runs = self.earlier_for_new_run().to_vec();
        runs.push(run);
        Self::from_runs(runs)
    }

    /// Serialized (see the module docs).
    pub fn to_bytes(&self) -> Vec<u8> {
        let n: usize = self.runs.iter().map(|r| r.samples.len() + r.posture.len()).sum();
        let mut o = Vec::with_capacity(32 + (56 + SetupSignature::ENCODED_LEN) * self.runs.len() + (150 + 2 * PATCH_LEN) * n);
        o.extend_from_slice(MAGIC);
        put_u32(&mut o, VERSION);
        put_u32(&mut o, self.runs.len() as u32);
        for r in &self.runs {
            put_reference(&mut o, &r.reference);
            for samples in [&r.samples, &r.posture] {
                put_u32(&mut o, samples.len() as u32);
                for (target, obs) in samples {
                    put_f32s(&mut o, target);
                    put_observation(&mut o, obs);
                }
            }
            match &r.setup {
                Some(s) => {
                    o.push(1);
                    o.extend_from_slice(&s.to_bytes());
                }
                None => o.push(0),
            }
        }
        let sum = fnv64(&o);
        o.extend_from_slice(&sum.to_le_bytes());
        o
    }

    /// Reads [`Self::to_bytes`] output.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < MAGIC.len() + 4 + 4 + 8 || &bytes[..MAGIC.len()] != MAGIC {
            return Err("not a calibration-run file".into());
        }
        let (body, sum) = bytes.split_at(bytes.len() - 8);
        if fnv64(body) != u64::from_le_bytes(sum.try_into().expect("8 bytes")) {
            return Err("calibration-run file is corrupt (checksum)".into());
        }
        let mut r = Reader { b: body, pos: MAGIC.len() };
        let version = r.u32()?;
        if !(1..=VERSION).contains(&version) {
            return Err(format!("calibration-run file version {version} is not supported (expected {VERSION} or older)"));
        }
        let count = r.u32()? as usize;
        if count == 0 || count > 1000 {
            return Err("calibration-run file has an invalid run count".into());
        }
        // Only the newest MAX_RUNS runs are kept, so at most MAX_RUNS + 1 are ever held decoded
        // (each sample list is also bounded by the bytes present, see `read_samples`).
        let mut runs = std::collections::VecDeque::with_capacity(MAX_RUNS + 1);
        for _ in 0..count {
            let reference = read_reference(&mut r)?;
            let samples = read_samples(&mut r, reference.id)?;
            let (posture, setup) = if version >= 2 {
                let posture = read_samples(&mut r, reference.id)?;
                let setup = if r.flag()? {
                    let b = r.take(SetupSignature::ENCODED_LEN)?;
                    Some(SetupSignature::from_bytes(b).ok_or_else(|| "calibration-run file has an invalid set-up signature".to_string())?)
                } else {
                    None
                };
                (posture, setup)
            } else {
                (Vec::new(), None)
            };
            runs.push_back(PoolRun { reference, samples, posture, setup });
            if runs.len() > MAX_RUNS {
                runs.pop_front();
            }
        }
        if r.pos != body.len() {
            return Err("calibration-run file has trailing bytes".into());
        }
        Ok(Self::from_runs(runs.into()))
    }
}

/// A builder holding `runs` (oldest first) as successive runs, each with its head-movement
/// samples and set-up signature; `None` without runs.
pub fn builder_for(runs: &[PoolRun], config: &LandmarkCalibrationConfig) -> Option<LandmarkCalibrationBuilder> {
    let (first, rest) = runs.split_first()?;
    let mut b = LandmarkCalibrationBuilder::new(first.reference, config.clone());
    for (i, run) in std::iter::once(first).chain(rest).enumerate() {
        if i > 0 {
            b.begin_run(run.reference);
        }
        b.set_run_setup(run.setup.clone());
        // Every stored observation carries its run's reference id (decoding stamps it), so
        // none should be refused; any that are are counted, not silently dropped.
        let (mut refused, mut last_error) = (0usize, None);
        for (target, obs) in &run.samples {
            if let Err(e) = b.add_sample(*target, obs) {
                refused += 1;
                last_error = Some(e.to_string());
            }
        }
        for (target, obs) in &run.posture {
            if let Err(e) = b.add_posture_sample(*target, obs) {
                refused += 1;
                last_error = Some(e.to_string());
            }
        }
        if let Some(e) = last_error {
            tracing::warn!(
                "calibration run {} of {}: {refused} of {} saved samples refused ({e})",
                i + 1,
                runs.len(),
                run.samples.len() + run.posture.len()
            );
        }
    }
    Some(b)
}

const MAGIC: &[u8; 8] = b"GZOVPOOL";
const VERSION: u32 = 2;
/// Patch values are stored as i16 in units of 1/1024 (patches have unit RMS), as gaze-landmarks
/// stores them in its own sample files.
const PATCH_QUANT: f32 = 1024.0;

fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3))
}

fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

fn put_f32s(o: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        o.extend_from_slice(&x.to_le_bytes());
    }
}

fn put_reference(o: &mut Vec<u8>, r: &LandmarkReference) {
    o.extend_from_slice(&r.id.to_le_bytes());
    put_u32(o, r.frame_size[0]);
    put_u32(o, r.frame_size[1]);
    put_f32s(o, &[r.openness[0], r.openness[1], r.eye_span, r.pose[0], r.pose[1], r.pose[2], r.head_position[0], r.head_position[1]]);
}

fn put_observation(o: &mut Vec<u8>, obs: &LandmarkObservation) {
    o.extend_from_slice(&obs.timestamp.to_le_bytes());
    let f = &obs.features;
    for e in &f.eyes {
        put_f32s(o, &[e.iris[0], e.iris[1], e.openness, e.upper_lid, e.lower_lid, e.iris_visible, e.width, e.tilt, e.confidence]);
        o.push(u8::from(e.valid));
    }
    put_f32s(o, &[f.yaw, f.pitch, f.roll, f.head_position[0], f.head_position[1], f.log_scale]);
    let q = &obs.quality;
    put_f32s(o, &[q.presence, q.eye_confidence[0], q.eye_confidence[1], q.eye_openness[0], q.eye_openness[1]]);
    o.push(u8::from(q.eye_valid[0]));
    o.push(u8::from(q.eye_valid[1]));
    put_f32s(o, &[q.eye_disagreement]);
    o.push(u8::from(q.blink));
    put_f32s(o, &[q.confidence]);
    match &obs.patch {
        Some(p) => {
            o.push(1);
            for &v in &p.0 {
                o.extend_from_slice(&((v * PATCH_QUANT).round().clamp(-32767.0, 32767.0) as i16).to_le_bytes());
            }
        }
        None => o.push(0),
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.b.get(self.pos..self.pos + n).ok_or_else(|| "calibration-run file is truncated".to_string())?;
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn flag(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("calibration-run file has an invalid flag".into()),
        }
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn f32s<const N: usize>(&mut self) -> Result<[f32; N], String> {
        let mut v = [0.0; N];
        for x in &mut v {
            *x = self.f32()?;
        }
        Ok(v)
    }
}

fn read_reference(r: &mut Reader<'_>) -> Result<LandmarkReference, String> {
    let id = r.u64()?;
    let frame_size = [r.u32()?, r.u32()?];
    let v = r.f32s::<8>()?;
    if id == 0 || frame_size.contains(&0) || !v.iter().all(|x| x.is_finite()) {
        return Err("calibration-run file has an invalid reference".into());
    }
    Ok(LandmarkReference { id, frame_size, openness: [v[0], v[1]], eye_span: v[2], pose: [v[3], v[4], v[5]], head_position: [v[6], v[7]] })
}

/// Most samples (or head-movement samples) one run may hold: a run at 30 fps with 13 dots of
/// 5 s and a 30 s head-movement step has about 2900; the cap keeps a hostile file from
/// decoding into gigabytes (a decoded observation holds its patch inline, about 2 KB).
pub const MAX_SAMPLES_PER_LIST: usize = 20_000;

/// The fewest bytes one encoded sample takes (target, observation without a patch).
const MIN_SAMPLE_BYTES: usize = 8 + 8 + 2 * (9 * 4 + 1) + 6 * 4 + 5 * 4 + 2 + 4 + 1 + 4 + 1;

fn read_samples(r: &mut Reader<'_>, reference_id: u64) -> Result<Vec<([f32; 2], LandmarkObservation)>, String> {
    let n = r.u32()? as usize;
    // Bounded by the cap and by the bytes actually present, before anything is allocated.
    if n > MAX_SAMPLES_PER_LIST || n.saturating_mul(MIN_SAMPLE_BYTES) > r.b.len() - r.pos {
        return Err("calibration-run file has an invalid sample count".into());
    }
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let target = [r.f32()?, r.f32()?];
        let obs = read_observation(r, reference_id)?;
        samples.push((target, obs));
    }
    Ok(samples)
}

fn read_observation(r: &mut Reader<'_>, reference_id: u64) -> Result<LandmarkObservation, String> {
    let timestamp = f64::from_le_bytes(r.take(8)?.try_into().expect("8 bytes"));
    let mut eyes = [EyeFeatures::default(); 2];
    for e in &mut eyes {
        let v = r.f32s::<9>()?;
        *e = EyeFeatures {
            iris: [v[0], v[1]],
            openness: v[2],
            upper_lid: v[3],
            lower_lid: v[4],
            iris_visible: v[5],
            width: v[6],
            tilt: v[7],
            confidence: v[8],
            valid: r.flag()?,
        };
    }
    let h = r.f32s::<6>()?;
    let features = LandmarkFeatures { eyes, yaw: h[0], pitch: h[1], roll: h[2], head_position: [h[3], h[4]], log_scale: h[5] };
    let q = r.f32s::<5>()?;
    let eye_valid = [r.flag()?, r.flag()?];
    let eye_disagreement = r.f32()?;
    let blink = r.flag()?;
    let confidence = r.f32()?;
    let quality = LandmarkQuality {
        presence: q[0],
        eye_confidence: [q[1], q[2]],
        eye_openness: [q[3], q[4]],
        eye_valid,
        eye_disagreement,
        blink,
        confidence,
    };
    let patch = if r.flag()? {
        let b = r.take(2 * PATCH_LEN)?;
        let mut p = [0.0f32; PATCH_LEN];
        for (v, c) in p.iter_mut().zip(b.as_chunks::<2>().0) {
            *v = f32::from(i16::from_le_bytes(*c)) / PATCH_QUANT;
        }
        Some(EyePatch(p))
    } else {
        None
    };
    Ok(LandmarkObservation { timestamp, reference_id, features, quality, patch })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A reference with a distinct id per `seed`.
    pub(crate) fn reference(seed: u32) -> LandmarkReference {
        let mut r = LandmarkReference {
            id: 0,
            frame_size: [1920, 1080],
            openness: [0.28, 0.27],
            eye_span: 240.0 + seed as f32,
            pose: [0.01, -0.02, 0.0],
            head_position: [0.5, 0.42],
        };
        r.id = r.compute_id();
        r
    }

    /// The thirteen-dot layout the overlay shows.
    pub(crate) fn thirteen_dots() -> Vec<[f32; 2]> {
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

    /// A synthetic run: `per_dot` frames at each dot, iris and lids following the dot (`shift`
    /// moves the whole mapping, as a moved camera would), noise from `seed`, optionally with
    /// eye patches.
    pub(crate) fn synthetic_run(seed: u32, per_dot: usize, shift: [f32; 2], patches: bool) -> PoolRun {
        let reference = reference(seed);
        let mut state = 0x2545_f491_4f6c_dd1du64 ^ (u64::from(seed) << 32 | 0x9e37);
        let mut noise = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut run = PoolRun::new(reference);
        for (i, d) in thirteen_dots().iter().enumerate() {
            for k in 0..per_dot {
                let mut eye = |dx: f32| EyeFeatures {
                    iris: [0.25 * (d[0] - 0.5) + shift[0] + dx + 0.01 * noise(), 0.08 * (d[1] - 0.5) + shift[1] + 0.01 * noise()],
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
                    blink: k == 3,
                    ..LandmarkQuality::default()
                };
                let patch = patches.then(|| EyePatch(std::array::from_fn(|j| (j as f32 * 0.37 + d[1] * 3.0).sin() + 0.1 * noise())));
                let obs = LandmarkObservation { timestamp: (i * per_dot + k) as f64 / 30.0, reference_id: reference.id, features, quality, patch };
                run.samples.push((*d, obs));
            }
        }
        run
    }

    /// A set-up signature from its encoding: a textured background (pattern `seed`), seen
    /// everywhere, the head at the frame centre.
    pub(crate) fn signature(seed: u32) -> SetupSignature {
        const W: usize = 64;
        const H: usize = 36;
        let mut b = Vec::with_capacity(SetupSignature::ENCODED_LEN);
        b.extend_from_slice(gaze_landmarks::SETUP_MAGIC);
        b.extend_from_slice(&(W as u16).to_le_bytes());
        b.extend_from_slice(&(H as u16).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&1920u32.to_le_bytes());
        b.extend_from_slice(&1080u32.to_le_bytes());
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(seed).wrapping_mul(0x2545_f491_4f6c_dd1d);
        for _ in 0..W * H {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let angle = (state >> 40) as f32 / (1u64 << 24) as f32 * std::f32::consts::TAU;
            b.extend_from_slice(&[(angle.cos() * 80.0) as i8 as u8, (angle.sin() * 80.0) as i8 as u8]);
        }
        b.extend(std::iter::repeat_n(0xFFu8, W * H / 8));
        for v in [0.0f32, 0.0, 0.5, 0.45, (0.125f32).ln()] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&40u32.to_le_bytes());
        SetupSignature::from_bytes(&b).expect("a valid signature")
    }

    /// The run with head-movement samples (the centre dot, the head nodding and turning) and a
    /// set-up signature.
    pub(crate) fn with_head_movement(mut run: PoolRun, frames: usize, amplitude_deg: f32, setup: u32) -> PoolRun {
        let template = run.samples[0].1;
        for k in 0..frames {
            let mut obs = template;
            let phase = k as f32 / 30.0;
            obs.timestamp = 100.0 + f64::from(phase);
            obs.features.pitch = (amplitude_deg * (phase * 1.3).sin()).to_radians();
            obs.features.yaw = (1.5 * amplitude_deg * (phase * 0.7).sin()).to_radians();
            obs.quality.blink = false;
            run.posture.push(([0.5, 0.5], obs));
        }
        run.setup = Some(signature(setup));
        run
    }

    /// The old (version 1) encoding: no head-movement samples, no set-up signatures.
    fn to_bytes_v1(pool: &RunPool) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend_from_slice(MAGIC);
        put_u32(&mut o, 1);
        put_u32(&mut o, pool.len() as u32);
        for r in pool.runs() {
            put_reference(&mut o, &r.reference);
            put_u32(&mut o, r.samples.len() as u32);
            for (target, obs) in &r.samples {
                put_f32s(&mut o, target);
                put_observation(&mut o, obs);
            }
        }
        let sum = fnv64(&o);
        o.extend_from_slice(&sum.to_le_bytes());
        o
    }

    fn assert_same_samples(a: &[([f32; 2], LandmarkObservation)], b: &[([f32; 2], LandmarkObservation)]) {
        assert_eq!(a.len(), b.len());
        for ((ta, oa), (tb, ob)) in a.iter().zip(b) {
            assert_eq!((ta, oa.timestamp, oa.reference_id, oa.features, oa.quality), (tb, ob.timestamp, ob.reference_id, ob.features, ob.quality));
            match (&oa.patch, &ob.patch) {
                (Some(pa), Some(pb)) => assert!(pa.0.iter().zip(&pb.0).all(|(x, y)| (x - y).abs() <= 0.5 / PATCH_QUANT)),
                (None, None) => {}
                _ => panic!("patch presence differs"),
            }
        }
    }

    #[test]
    fn round_trip() {
        let first = with_head_movement(synthetic_run(1, 4, [0.0; 2], true), 50, 6.0, 1);
        let pool = RunPool::from_runs(vec![first, synthetic_run(2, 3, [0.0; 2], false)]);
        let bytes = pool.to_bytes();
        let back = RunPool::from_bytes(&bytes).expect("decodes");
        assert_eq!(back.len(), 2);
        for (a, b) in pool.runs().iter().zip(back.runs()) {
            assert_eq!(a.reference, b.reference);
            assert_same_samples(&a.samples, &b.samples);
            assert_same_samples(&a.posture, &b.posture);
            assert_eq!(a.setup, b.setup);
        }
        assert_eq!(back.runs()[0].posture.len(), 50, "head-movement samples are kept");
        assert!(back.runs()[0].setup.is_some() && back.runs()[1].setup.is_none());
        // Damage is refused, not misread.
        let mut bad = bytes.clone();
        bad[40] ^= 1;
        assert!(RunPool::from_bytes(&bad).unwrap_err().contains("checksum"));
        assert!(RunPool::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(RunPool::from_bytes(b"junk").is_err());
        assert!(RunPool::from_bytes(&[]).is_err());
        // A file with a valid checksum claiming more samples than its bytes can hold (or more
        // than any run has) is refused before anything is allocated for them.
        for claimed in [1000u32, MAX_SAMPLES_PER_LIST as u32 + 1, u32::MAX] {
            let mut o = MAGIC.to_vec();
            put_u32(&mut o, VERSION);
            put_u32(&mut o, 1);
            put_reference(&mut o, &reference(1));
            put_u32(&mut o, claimed);
            o.extend_from_slice(&[0; 64]);
            let sum = fnv64(&o);
            o.extend_from_slice(&sum.to_le_bytes());
            assert!(RunPool::from_bytes(&o).unwrap_err().contains("sample count"), "{claimed}");
        }
    }

    #[test]
    fn keeps_the_newest_runs() {
        let mut pool = RunPool::default();
        for seed in 0..9 {
            pool = pool.with(synthetic_run(seed, 1, [0.0; 2], false));
            assert_eq!(pool.len(), (seed as usize + 1).min(MAX_RUNS));
        }
        let ids: Vec<u64> = pool.runs().iter().map(|r| r.reference.id).collect();
        let want: Vec<u64> = (3..9).map(|s| reference(s).id).collect();
        assert_eq!(ids, want, "the oldest went first");
        assert_eq!(pool.earlier_for_new_run().len(), MAX_RUNS - 1);
        // A decoded file longer than the cap keeps its newest runs too.
        let long = RunPool { runs: (0..8).map(|s| synthetic_run(s, 1, [0.0; 2], false)).collect() };
        assert_eq!(RunPool::from_bytes(&long.to_bytes()).unwrap().runs()[0].reference.id, reference(2).id);
    }

    #[test]
    fn the_moved_camera_rule() {
        // The measured cases: same camera (one run predicted from another: 0.126, against one
        // run's own 0.10-0.17) keeps the pool; mixed positions (0.37-0.40) start fresh.
        for solo in [0.10, 0.12, 0.14, 0.17] {
            assert!(!camera_moved(Some(0.126), solo), "same camera, solo {solo}");
            assert!(camera_moved(Some(0.37), solo), "moved, solo {solo}");
            assert!(camera_moved(Some(0.40), solo), "moved, solo {solo}");
        }
        // Small absolute differences never split excellent runs.
        assert!(!camera_moved(Some(0.07), 0.03));
        // A transfer that is merely somewhat worse is still pooled: both conditions must hold.
        assert!(!camera_moved(Some(0.19), 0.10), "ratio under 2");
        assert!(!camera_moved(Some(0.30), 0.16), "a large gap, ratio under 2");
        assert!(!camera_moved(Some(0.11), 0.04), "ratio over 2, gap under 0.10");
        assert!(camera_moved(Some(0.25), 0.05));
        // No run-out error, or nonsense numbers: no evidence.
        assert!(!camera_moved(None, 0.1));
        assert!(!camera_moved(Some(f32::NAN), 0.1));
        assert!(!camera_moved(Some(0.5), f32::INFINITY));
    }

    #[test]
    fn builder_holds_every_run() {
        let runs = [synthetic_run(1, 5, [0.0; 2], false), synthetic_run(2, 5, [0.0; 2], false)];
        let b = builder_for(&runs, &LandmarkCalibrationConfig::default()).expect("a builder");
        assert_eq!(b.run_count(), 2);
        assert_eq!(*b.reference(), runs[1].reference, "the newest run's reference is current");
        // Blink frames are counted as rejected, not kept.
        assert_eq!(b.sample_count(), 2 * 13 * 4);
        assert_eq!(b.posture_sample_count(), 0);
        assert!(b.current_run_setup_match().is_none(), "no signatures");
        assert!(builder_for(&[], &LandmarkCalibrationConfig::default()).is_none());
    }

    /// Version 1 files (before head-movement samples and set-up signatures) still load.
    #[test]
    fn old_files_load_without_head_movement_or_signatures() {
        let pool = RunPool::from_runs(vec![synthetic_run(1, 3, [0.0; 2], false), synthetic_run(2, 2, [0.0; 2], false)]);
        let back = RunPool::from_bytes(&to_bytes_v1(&pool)).expect("a version 1 file loads");
        assert_eq!(back, pool, "nothing lost");
        assert!(back.runs().iter().all(|r| r.posture.is_empty() && r.setup.is_none()));
        // A version from the future is refused, not misread.
        let mut future = pool.to_bytes();
        future[8..12].copy_from_slice(&3u32.to_le_bytes());
        let n = future.len() - 8;
        let sum = fnv64(&future[..n]);
        future[n..].copy_from_slice(&sum.to_le_bytes());
        assert!(RunPool::from_bytes(&future).unwrap_err().contains("version 3"));
    }

    /// The saved head-movement samples and signatures come back into the builder, so a refit
    /// (another posture model) or the next run's pooling decision uses them.
    #[test]
    fn head_movement_samples_and_signatures_reach_the_builder() {
        let runs = [
            with_head_movement(synthetic_run(1, 5, [0.0; 2], false), 80, 6.0, 7),
            with_head_movement(synthetic_run(2, 5, [0.0; 2], false), 70, 6.0, 7),
        ];
        let back = RunPool::from_bytes(&RunPool::from_runs(runs.to_vec()).to_bytes()).expect("decodes");
        let b = builder_for(back.runs(), &LandmarkCalibrationConfig::default()).expect("a builder");
        assert_eq!(b.posture_sample_count(), 150);
        assert_eq!(b.run_setup(0), Some(&signature(7)));
        assert_eq!(b.current_run_setup_match().map(|m| m.verdict), Some(SetupVerdict::Same), "same signature, same set-up");
        // A run whose camera saw another scene.
        let moved = [runs[0].clone(), with_head_movement(synthetic_run(3, 5, [0.0; 2], false), 10, 6.0, 99)];
        let b = builder_for(&moved, &LandmarkCalibrationConfig::default()).expect("a builder");
        assert_ne!(b.current_run_setup_match().map(|m| m.verdict), Some(SetupVerdict::Same), "{:?}", b.current_run_setup_match());
        assert!(b.fit().is_ok(), "the head-movement samples fit with the dots");
    }

    #[test]
    fn the_pooling_decision_needs_a_clear_signal() {
        use SetupVerdict::{Different, Same, Unsure};
        let (moved, kept) = (Some(0.37), Some(0.126));
        let fresh = |t: Option<f32>, v: Option<SetupVerdict>| pool_decision(t, 0.12, v).fresh_start;
        // The transfer rule says moved: fresh unless the camera's view is clearly the same.
        assert!(!fresh(moved, Some(Same)));
        assert!(fresh(moved, Some(Different)));
        assert!(fresh(moved, Some(Unsure)));
        assert!(fresh(moved, None), "older runs without signatures: the transfer rule alone, as before");
        // The earlier runs predict the new run: kept whatever the view says.
        for v in [None, Some(Same), Some(Unsure), Some(Different)] {
            assert!(!fresh(kept, v), "{v:?}");
        }
        // No transfer error: only a clearly different view starts afresh.
        assert!(fresh(None, Some(Different)));
        assert!(fresh(Some(f32::NAN), Some(Different)));
        for v in [None, Some(Same), Some(Unsure)] {
            assert!(!fresh(None, v), "{v:?}");
        }
        assert!(!pool_decision(moved, 0.12, Some(Same)).reason.is_empty());
        assert!(describe_setup(None).contains("not available"));
    }

    #[test]
    fn head_movement_is_judged_by_the_spread_of_the_pose() {
        let run = synthetic_run(1, 2, [0.0; 2], false);
        let check = |frames: usize, amplitude: f32| head_movement_check(&with_head_movement(run.clone(), frames, amplitude, 1).posture, 0.3);
        assert_eq!(check(300, 6.0), HeadMovementCheck::Enough, "a slow nod and turn of about 6 degrees");
        assert_eq!(check(300, 1.0), HeadMovementCheck::TooLittle, "sitting still");
        assert_eq!(check(MIN_HEAD_MOVEMENT_FRAMES - 1, 6.0), HeadMovementCheck::TooFewFrames);
        assert_eq!(head_movement_check(&[], 0.3), HeadMovementCheck::TooFewFrames);
        // Blinks and unsure frames are not counted.
        let mut blinks = with_head_movement(run.clone(), 300, 6.0, 1).posture;
        for (_, o) in &mut blinks {
            o.quality.confidence = 0.1;
        }
        assert_eq!(head_movement_check(&blinks, 0.3), HeadMovementCheck::TooFewFrames);
    }
}
