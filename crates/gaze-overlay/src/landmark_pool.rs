//! The landmark tracker's pool of calibration runs.
//!
//! Each calibration (Ctrl+Alt+C) adds a run; the calibration is fitted on all runs pooled,
//! which roughly halves the error in a new sitting compared with one run, provided the runs come
//! from the same camera position. A run whose set-up evidently changed (camera moved, seating
//! changed) restarts the pool (see [`camera_moved`]). At most [`MAX_RUNS`] runs are kept, the
//! oldest dropped first.
//!
//! The pool keeps every run's raw observations (what [`LandmarkCalibrationBuilder::add_sample`]
//! was given), so any subset of runs can be refitted: gaze-landmarks' builder can only drop its
//! newest run. Persisted beside `calibration.bin` as `calibration-samples.bin`, wrapped in the
//! same context header ([`crate::saved`]). Blob format, little-endian:
//!
//! ```text
//! "GZOVPOOL"           8 bytes magic
//! version              u32 (= 1)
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
//! FNV-1a 64 of everything before it   u64
//! ```

use gaze_landmarks::{
    EyeFeatures, EyePatch, LandmarkCalibration, LandmarkCalibrationBuilder, LandmarkCalibrationConfig, LandmarkFeatures, LandmarkObservation,
    LandmarkQuality, LandmarkReference, PATCH_LEN,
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

/// One calibration run: its reference and every observation given while a dot was shown.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolRun {
    /// The head reference captured at the run's first dot.
    pub reference: LandmarkReference,
    /// `(dot position, observation)` in arrival order; observations carry the run's reference
    /// id.
    pub samples: Vec<([f32; 2], LandmarkObservation)>,
}

impl PoolRun {
    /// An empty run against `reference`.
    pub fn new(reference: LandmarkReference) -> Self {
        Self { reference, samples: Vec::new() }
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
        let n: usize = self.runs.iter().map(|r| r.samples.len()).sum();
        let mut o = Vec::with_capacity(32 + 48 * self.runs.len() + (150 + 2 * PATCH_LEN) * n);
        o.extend_from_slice(MAGIC);
        put_u32(&mut o, VERSION);
        put_u32(&mut o, self.runs.len() as u32);
        for r in &self.runs {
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
        if version != VERSION {
            return Err(format!("calibration-run file version {version} is not supported (expected {VERSION})"));
        }
        let count = r.u32()? as usize;
        if count == 0 || count > 1000 {
            return Err("calibration-run file has an invalid run count".into());
        }
        let mut runs = Vec::with_capacity(count.min(MAX_RUNS));
        for _ in 0..count {
            let reference = read_reference(&mut r)?;
            let n = r.u32()? as usize;
            if n > 1_000_000 {
                return Err("calibration-run file has an invalid sample count".into());
            }
            let mut samples = Vec::with_capacity(n.min(4096));
            for _ in 0..n {
                let target = [r.f32()?, r.f32()?];
                let obs = read_observation(&mut r, reference.id)?;
                samples.push((target, obs));
            }
            runs.push(PoolRun { reference, samples });
        }
        if r.pos != body.len() {
            return Err("calibration-run file has trailing bytes".into());
        }
        Ok(Self::from_runs(runs))
    }
}

/// A builder holding `runs` (oldest first) as successive runs; `None` without runs.
pub fn builder_for(runs: &[PoolRun], config: &LandmarkCalibrationConfig) -> Option<LandmarkCalibrationBuilder> {
    let (first, rest) = runs.split_first()?;
    let mut b = LandmarkCalibrationBuilder::new(first.reference, config.clone());
    for (i, run) in std::iter::once(first).chain(rest).enumerate() {
        if i > 0 {
            b.begin_run(run.reference);
        }
        for (target, obs) in &run.samples {
            // Every stored observation carries its run's reference id; a mismatch cannot occur.
            let _ = b.add_sample(*target, obs);
        }
    }
    Some(b)
}

const MAGIC: &[u8; 8] = b"GZOVPOOL";
const VERSION: u32 = 1;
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

    #[test]
    fn round_trip() {
        let pool = RunPool::from_runs(vec![synthetic_run(1, 4, [0.0; 2], true), synthetic_run(2, 3, [0.0; 2], false)]);
        let bytes = pool.to_bytes();
        let back = RunPool::from_bytes(&bytes).expect("decodes");
        assert_eq!(back.len(), 2);
        for (a, b) in pool.runs().iter().zip(back.runs()) {
            assert_eq!(a.reference, b.reference);
            assert_eq!(a.samples.len(), b.samples.len());
            for ((ta, oa), (tb, ob)) in a.samples.iter().zip(&b.samples) {
                assert_eq!((ta, oa.timestamp, oa.reference_id, oa.features, oa.quality), (tb, ob.timestamp, ob.reference_id, ob.features, ob.quality));
                match (&oa.patch, &ob.patch) {
                    (Some(pa), Some(pb)) => assert!(pa.0.iter().zip(&pb.0).all(|(x, y)| (x - y).abs() <= 0.5 / PATCH_QUANT)),
                    (None, None) => {}
                    _ => panic!("patch presence differs"),
                }
            }
        }
        // Damage is refused, not misread.
        let mut bad = bytes.clone();
        bad[40] ^= 1;
        assert!(RunPool::from_bytes(&bad).unwrap_err().contains("checksum"));
        assert!(RunPool::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(RunPool::from_bytes(b"junk").is_err());
        assert!(RunPool::from_bytes(&[]).is_err());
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
        assert!(builder_for(&[], &LandmarkCalibrationConfig::default()).is_none());
    }
}
