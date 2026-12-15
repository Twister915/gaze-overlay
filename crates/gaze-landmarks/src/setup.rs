//! Camera set-up signature: is this the set-up an earlier calibration was made in?
//!
//! A calibration maps camera-relative eye and head features to the screen, so it (and pooling
//! its samples with a new run) is only valid while camera, screen and the user's place keep their
//! geometry. The signature has two cues:
//!
//! 1. **Static background.** The frame shrunk to a tiny luma image (64 x 36 area means) with the
//!    user's head, hair, shoulders and body masked out using the face mesh, reduced to its
//!    gradient *orientation field*: per sample the doubled-angle unit vector of the gradient,
//!    weighted by the gradient magnitude relative to the frame's typical background gradient.
//!    Orientations do not change with exposure, gain, gamma or white balance, and relative
//!    magnitudes hardly do; averaged over frames, structure that moves (an arm, a screen) fades.
//!    Two signatures are aligned by the global shift (up to 6 samples across, 4 down) that
//!    best correlates their fields, and compared cell by cell ([`GRID_W`] x [`GRID_H`] cells of
//!    4 x 4 samples) only where both see background: the score is the *fraction* of comparable
//!    cells whose structure matches, so a door that opened, a chair that moved or a monitor
//!    whose content changed costs a few cells, not the verdict. The shift itself says how far
//!    the camera's aim moved.
//! 2. **Head pose in the camera frame** (median yaw, pitch, eye-corner centroid, scale). Camera
//!    positions differ sharply in it, but posture changes it too (the same set-up gave yaw
//!    medians 16 degrees apart), so it only vetoes: it turns a background "same" into "unsure",
//!    and when the background cannot be seen (the face fills the frame) it says "different"
//!    only when the difference is far beyond posture.
//!
//! [`SetupSignature::compare`] returns [`SetupVerdict::Same`], [`SetupVerdict::Different`] or
//! [`SetupVerdict::Unsure`] with the scores. A false "same" silently pools data from another
//! geometry, so "same" needs both a high match fraction and a small shift; the unsure band is
//! wide.

use crate::detector::FaceLandmarks;
use crate::frame::Frame;

/// Tiny-image width, samples.
const IMG_W: usize = 64;
/// Tiny-image height, samples.
const IMG_H: usize = 36;
const SAMPLES: usize = IMG_W * IMG_H;
/// Cell side, samples.
const CELL: usize = 4;
/// Comparison grid width, cells.
pub const GRID_W: usize = IMG_W / CELL;
/// Comparison grid height, cells.
pub const GRID_H: usize = IMG_H / CELL;
/// Largest shift searched, samples (6 / 64 and 4 / 36 of the frame).
const MAX_SHIFT: [i32; 2] = [6, 4];
/// Relative gradient weights are capped here (and quantised over this range).
const WEIGHT_CAP: f32 = 3.0;
/// Gradient magnitude (grey levels per tiny-image sample) below which a sample has no
/// structure whatever the rest of the frame does (sensor noise, smooth lighting falloff).
const ENERGY_FLOOR: f32 = 1.0;

/// Fewer comparable cells than this: the background cannot decide.
pub const MIN_CELLS: usize = 10;
/// Background match fraction at or above which (with a small shift) the set-up is the same.
pub const SAME_SCORE: f32 = 0.75;
/// Background match fraction at or below which the set-up is different.
pub const DIFFERENT_SCORE: f32 = 0.45;
/// Aim shift (fraction of the frame width) up to which the set-up can be the same.
pub const SAME_SHIFT: f32 = 0.0275;
/// Aim shift (fraction of the frame width) from which the set-up is different.
pub const DIFFERENT_SHIFT: f32 = 0.05;
/// Pose distance (see [`SetupPose::distance`]) beyond which posture cannot explain the
/// difference.
pub const POSE_DECISIVE: f32 = 4.0;
/// Pose distance beyond which a background "same" is demoted to "unsure".
pub const POSE_VETO: f32 = 3.0;
/// Cell correlation at which two cells match.
const CELL_MATCH: f32 = 0.6;
/// Mean squared weight of a cell with structure / of a flat cell / of a strongly structured
/// cell. A structured cell against a flat one is a mismatch only when it is strongly
/// structured; in between, the cell is left out.
const STRUCTURED: f32 = 0.15;
const FLAT: f32 = 0.04;
const STRONG: f32 = 1.0;

/// Median head pose and face placement in the camera frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SetupPose {
    /// Yaw, degrees.
    pub yaw: f32,
    /// Pitch, degrees.
    pub pitch: f32,
    /// Eye-corner centroid, frame widths / heights.
    pub position: [f32; 2],
    /// `ln(outer-corner distance / frame width)`.
    pub log_scale: f32,
}

impl SetupPose {
    /// Typical within-set-up spread of each component (posture, where the user looks), from the
    /// dense recordings: yaw medians 16 degrees apart and the face 0.16 frame widths apart in one
    /// set-up. Used as the unit of [`Self::distance`].
    const SPREAD: [f32; 5] = [15.0, 8.0, 0.15, 0.10, 0.20];

    /// Largest component difference in units of its typical within-set-up spread.
    pub fn distance(&self, o: &Self) -> f32 {
        let d = [self.yaw - o.yaw, self.pitch - o.pitch, self.position[0] - o.position[0], self.position[1] - o.position[1], self.log_scale - o.log_scale];
        d.iter().zip(Self::SPREAD).map(|(v, s)| v.abs() / s).fold(0.0, f32::max)
    }

    fn is_finite(&self) -> bool {
        [self.yaw, self.pitch, self.position[0], self.position[1], self.log_scale].iter().all(|v| v.is_finite())
    }
}

/// Signature of a camera set-up: the background's gradient-orientation field at 64 x 36 (the
/// user masked out; not an image: no intensities are kept) and the median head pose. About
/// 5 kB serialised ([`Self::to_bytes`]).
#[derive(Debug, Clone, PartialEq)]
pub struct SetupSignature {
    /// Per sample: doubled-angle gradient vector times relative weight, quantised
    /// (`127 / WEIGHT_CAP` per unit).
    field: Vec<[i8; 2]>,
    /// Per sample: seen as background.
    valid: Vec<bool>,
    /// Frame size it was taken at.
    frame_size: [u32; 2],
    /// Median pose while the signature was taken.
    pose: SetupPose,
    /// Frames accumulated.
    frames: u32,
}

/// Outcome of [`SetupSignature::compare`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SetupVerdict {
    /// Same camera set-up: calibration data may be pooled and an old calibration is valid.
    Same,
    /// A different set-up: start a fresh calibration (keep the old data for when the user
    /// returns to that set-up).
    Different,
    /// Cannot tell (face fills the frame, little background texture, or cues disagree).
    Unsure,
}

/// Scores behind a [`SetupVerdict`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetupMatch {
    /// The verdict.
    pub verdict: SetupVerdict,
    /// Fraction of comparable background cells whose structure matches after alignment
    /// (`None` when fewer than 10 were comparable).
    pub background: Option<f32>,
    /// Comparable background cells.
    pub cells: usize,
    /// Estimated shift of the camera's aim, `[x, y]` in frame widths (NaN without enough
    /// background).
    pub shift: [f32; 2],
    /// Pose distance (units of typical posture spread).
    pub pose_distance: f32,
}

impl SetupMatch {
    /// Length of [`Self::shift`].
    pub fn shift_magnitude(&self) -> f32 {
        self.shift[0].hypot(self.shift[1])
    }
}

impl SetupSignature {
    /// Median pose.
    pub fn pose(&self) -> SetupPose {
        self.pose
    }

    /// Frames it was accumulated over.
    pub fn frames(&self) -> u32 {
        self.frames
    }

    /// Frame size it was taken at.
    pub fn frame_size(&self) -> [u32; 2] {
        self.frame_size
    }

    /// Cells (of the background grid) that are background with structure.
    pub fn textured_cells(&self) -> usize {
        let f = self.unpacked();
        (0..GRID_H * GRID_W)
            .filter(|&c| {
                let (cx, cy) = (c % GRID_W, c / GRID_W);
                let (mut n, mut e) = (0, 0.0);
                for j in cy * CELL..(cy + 1) * CELL {
                    for i in cx * CELL..(cx + 1) * CELL {
                        let k = j * IMG_W + i;
                        if self.valid[k] {
                            n += 1;
                            e += f[k][0] * f[k][0] + f[k][1] * f[k][1];
                        }
                    }
                }
                n >= 10 && e / n as f32 >= STRUCTURED
            })
            .count()
    }

    fn unpacked(&self) -> Vec<[f32; 2]> {
        let s = WEIGHT_CAP / 127.0;
        self.field.iter().map(|v| [f32::from(v[0]) * s, f32::from(v[1]) * s]).collect()
    }

    /// The field blurred with a [1 2 1] kernel over valid samples.
    fn blurred(&self) -> Vec<[f32; 2]> {
        let f = self.unpacked();
        let pass = |src: &[[f32; 2]], horizontal: bool| -> Vec<[f32; 2]> {
            let mut out = vec![[0.0f32; 2]; SAMPLES];
            for j in 0..IMG_H {
                for i in 0..IMG_W {
                    let k = j * IMG_W + i;
                    if !self.valid[k] {
                        continue;
                    }
                    let (mut acc, mut wsum) = ([0.0f32; 2], 0.0f32);
                    for (d, w) in [(-1i32, 1.0f32), (0, 2.0), (1, 1.0)] {
                        let (ii, jj) = if horizontal { (i as i32 + d, j as i32) } else { (i as i32, j as i32 + d) };
                        if ii < 0 || jj < 0 || ii >= IMG_W as i32 || jj >= IMG_H as i32 {
                            continue;
                        }
                        let kk = jj as usize * IMG_W + ii as usize;
                        if self.valid[kk] {
                            acc[0] += w * src[kk][0];
                            acc[1] += w * src[kk][1];
                            wsum += w;
                        }
                    }
                    out[k] = [acc[0] / wsum, acc[1] / wsum];
                }
            }
            out
        };
        let h = pass(&f, true);
        pass(&h, false)
    }

    /// Compares two signatures (symmetric up to the sign of the shift).
    pub fn compare(&self, other: &Self) -> SetupMatch {
        let pose_distance = self.pose.distance(&other.pose);
        let (a, b) = (self.blurred(), other.blurred());
        // Global alignment: the shift (of `other` relative to `self`) maximising the field
        // correlation over samples valid in both.
        let ncc = |dx: i32, dy: i32| -> f32 {
            let (mut num, mut ea, mut eb, mut n) = (0.0f32, 0.0f32, 0.0f32, 0usize);
            for j in 0..IMG_H as i32 {
                let jb = j + dy;
                if jb < 0 || jb >= IMG_H as i32 {
                    continue;
                }
                for i in 0..IMG_W as i32 {
                    let ib = i + dx;
                    if ib < 0 || ib >= IMG_W as i32 {
                        continue;
                    }
                    let (ka, kb) = (j as usize * IMG_W + i as usize, jb as usize * IMG_W + ib as usize);
                    if self.valid[ka] && other.valid[kb] {
                        let (va, vb) = (a[ka], b[kb]);
                        num += va[0] * vb[0] + va[1] * vb[1];
                        ea += va[0] * va[0] + va[1] * va[1];
                        eb += vb[0] * vb[0] + vb[1] * vb[1];
                        n += 1;
                    }
                }
            }
            if n < MIN_CELLS * CELL * CELL || ea <= 0.0 || eb <= 0.0 { f32::NAN } else { num / (ea * eb).sqrt() }
        };
        let (sw, sh) = (2 * MAX_SHIFT[0] + 1, 2 * MAX_SHIFT[1] + 1);
        let mut scores = vec![f32::NAN; (sw * sh) as usize];
        let mut best: Option<(i32, i32, f32)> = None;
        for dy in -MAX_SHIFT[1]..=MAX_SHIFT[1] {
            for dx in -MAX_SHIFT[0]..=MAX_SHIFT[0] {
                let s = ncc(dx, dy);
                scores[((dy + MAX_SHIFT[1]) * sw + dx + MAX_SHIFT[0]) as usize] = s;
                // Ties go to the smaller shift (searched outward order is not guaranteed, so
                // compare explicitly).
                let better = match best {
                    None => s.is_finite(),
                    Some((bx, by, bs)) => s > bs + 1e-6 || ((s - bs).abs() <= 1e-6 && dx.abs() + dy.abs() < bx.abs() + by.abs()),
                };
                if better {
                    best = Some((dx, dy, s));
                }
            }
        }
        let Some((dx, dy, _)) = best else {
            let verdict = if pose_distance >= POSE_DECISIVE { SetupVerdict::Different } else { SetupVerdict::Unsure };
            return SetupMatch { verdict, background: None, cells: 0, shift: [f32::NAN; 2], pose_distance };
        };
        // Sub-sample refinement (parabola through the neighbours).
        let at = |x: i32, y: i32| -> f32 {
            if x.abs() > MAX_SHIFT[0] || y.abs() > MAX_SHIFT[1] { f32::NAN } else { scores[((y + MAX_SHIFT[1]) * sw + x + MAX_SHIFT[0]) as usize] }
        };
        let refine = |m: f32, c: f32, p: f32| -> f32 {
            let d = m - 2.0 * c + p;
            if m.is_finite() && p.is_finite() && d < 0.0 { (0.5 * (m - p) / d).clamp(-0.5, 0.5) } else { 0.0 }
        };
        let c = at(dx, dy);
        let fx = dx as f32 + refine(at(dx - 1, dy), c, at(dx + 1, dy));
        let fy = dy as f32 + refine(at(dx, dy - 1), c, at(dx, dy + 1));
        // In frame widths: a sample is 1/64 of the width across and 1/36 of the height down.
        let (w, h) = (self.frame_size[0].max(1) as f32, self.frame_size[1].max(1) as f32);
        let shift = [fx / IMG_W as f32, fy / IMG_H as f32 * h / w];
        // Robust match fraction at the best integer shift.
        let (mut compared, mut matched) = (0usize, 0usize);
        for cy in 0..GRID_H {
            for cx in 0..GRID_W {
                let (mut num, mut ea, mut eb, mut n) = (0.0f32, 0.0f32, 0.0f32, 0usize);
                for j in cy * CELL..(cy + 1) * CELL {
                    for i in cx * CELL..(cx + 1) * CELL {
                        let (ib, jb) = (i as i32 + dx, j as i32 + dy);
                        if ib < 0 || jb < 0 || ib >= IMG_W as i32 || jb >= IMG_H as i32 {
                            continue;
                        }
                        let (ka, kb) = (j * IMG_W + i, jb as usize * IMG_W + ib as usize);
                        if self.valid[ka] && other.valid[kb] {
                            let (va, vb) = (a[ka], b[kb]);
                            num += va[0] * vb[0] + va[1] * vb[1];
                            ea += va[0] * va[0] + va[1] * va[1];
                            eb += vb[0] * vb[0] + vb[1] * vb[1];
                            n += 1;
                        }
                    }
                }
                if n < 10 {
                    continue;
                }
                let (ma, mb) = (ea / n as f32, eb / n as f32);
                let (hi, lo) = (ma.max(mb), ma.min(mb));
                if hi < STRUCTURED {
                    continue;
                }
                if lo < FLAT {
                    if hi >= STRONG {
                        compared += 1;
                    }
                    continue;
                }
                if lo < STRUCTURED {
                    continue;
                }
                compared += 1;
                if num / (ea * eb).sqrt() >= CELL_MATCH {
                    matched += 1;
                }
            }
        }
        let background = (compared >= MIN_CELLS).then_some(matched as f32 / compared as f32);
        let moved = shift[0].hypot(shift[1]);
        let aspect = |s: [u32; 2]| s[0] as f32 / s[1].max(1) as f32;
        let same_aspect = (aspect(self.frame_size) / aspect(other.frame_size) - 1.0).abs() < 0.02;
        let verdict = match background {
            Some(s) if s <= DIFFERENT_SCORE => SetupVerdict::Different,
            Some(s) if s >= SAME_SCORE && moved >= DIFFERENT_SHIFT => SetupVerdict::Different,
            Some(s) if s >= SAME_SCORE && moved <= SAME_SHIFT && pose_distance < POSE_VETO && same_aspect => SetupVerdict::Same,
            _ if pose_distance >= POSE_DECISIVE => SetupVerdict::Different,
            _ => SetupVerdict::Unsure,
        };
        SetupMatch { verdict, background, cells: compared, shift, pose_distance }
    }

    /// Length of [`Self::to_bytes`] output.
    pub const ENCODED_LEN: usize = 24 + 2 * SAMPLES + SAMPLES / 8 + 24;

    /// Versioned little-endian encoding (magic [`SETUP_MAGIC`]).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(Self::ENCODED_LEN);
        o.extend_from_slice(SETUP_MAGIC);
        o.extend_from_slice(&(IMG_W as u16).to_le_bytes());
        o.extend_from_slice(&(IMG_H as u16).to_le_bytes());
        o.extend_from_slice(&0u32.to_le_bytes());
        o.extend_from_slice(&self.frame_size[0].to_le_bytes());
        o.extend_from_slice(&self.frame_size[1].to_le_bytes());
        for v in &self.field {
            o.extend_from_slice(&[v[0] as u8, v[1] as u8]);
        }
        for chunk in self.valid.chunks(8) {
            o.push(chunk.iter().enumerate().fold(0u8, |b, (i, &v)| b | (u8::from(v) << i)));
        }
        let p = &self.pose;
        for v in [p.yaw, p.pitch, p.position[0], p.position[1], p.log_scale] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&self.frames.to_le_bytes());
        o
    }

    /// Decodes [`Self::to_bytes`] output; `None` when malformed.
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() != Self::ENCODED_LEN || &b[..8] != SETUP_MAGIC {
            return None;
        }
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as usize;
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        if u16_at(8) != IMG_W || u16_at(10) != IMG_H || u32_at(12) != 0 {
            return None;
        }
        let frame_size = [u32_at(16), u32_at(20)];
        if frame_size[0] == 0 || frame_size[1] == 0 {
            return None;
        }
        let mut o = 24;
        let field: Vec<[i8; 2]> = (0..SAMPLES).map(|k| [b[o + 2 * k] as i8, b[o + 2 * k + 1] as i8]).collect();
        o += 2 * SAMPLES;
        let valid: Vec<bool> = (0..SAMPLES).map(|k| b[o + k / 8] >> (k % 8) & 1 == 1).collect();
        o += SAMPLES / 8;
        let f = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let pose = SetupPose { yaw: f(o), pitch: f(o + 4), position: [f(o + 8), f(o + 12)], log_scale: f(o + 16) };
        let frames = u32_at(o + 20);
        (pose.is_finite() && frames > 0).then_some(Self { field, valid, frame_size, pose, frames })
    }
}

/// Magic of [`SetupSignature::to_bytes`].
pub const SETUP_MAGIC: &[u8; 8] = b"GZSETUP1";

/// Accumulates frames into a [`SetupSignature`] (over a reference capture, or a rolling
/// window while tracking). Each [`Self::add`] costs about 0.3 ms (a 64 x 36 area-sampled
/// image); feed it a handful of frames, not every frame.
#[derive(Debug, Clone, Default)]
pub struct SetupAccumulator {
    /// Per sample: sum of the per-frame weighted doubled-angle vectors, and frames seen.
    sum: Vec<[f32; 2]>,
    seen: Vec<f32>,
    frame_size: [u32; 2],
    poses: Vec<SetupPose>,
    weight: f32,
}

impl SetupAccumulator {
    /// Empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Frames added (after [`Self::decay`], the effective number).
    pub fn frames(&self) -> u32 {
        self.weight.round() as u32
    }

    fn ensure(&mut self, frame_size: [u32; 2]) {
        if self.sum.is_empty() || self.frame_size != frame_size {
            // A different frame size starts over (a new camera mode is a new set-up).
            *self = Self { sum: vec![[0.0; 2]; SAMPLES], seen: vec![0.0; SAMPLES], frame_size, poses: Vec::new(), weight: 0.0 };
        }
    }

    /// Adds one frame with the face found in it. Returns false (nothing added) for a degenerate
    /// face or frame.
    pub fn add(&mut self, frame: &Frame<'_>, face: &FaceLandmarks) -> bool {
        let size = [frame.width(), frame.height()];
        let Some(pose) = pose_of(face, size) else { return false };
        let Some((field, valid)) = frame_field(frame, face) else { return false };
        self.ensure(size);
        for k in 0..SAMPLES {
            if valid[k] {
                self.seen[k] += 1.0;
                self.sum[k][0] += field[k][0];
                self.sum[k][1] += field[k][1];
            }
        }
        self.poses.push(pose);
        self.weight += 1.0;
        true
    }

    /// Adds another accumulator's frames (e.g. to pool several windows). Ignored when it was
    /// taken at another frame size.
    pub fn merge(&mut self, other: &Self) {
        if other.weight <= 0.0 || other.sum.is_empty() {
            return;
        }
        if self.sum.is_empty() {
            *self = other.clone();
            return;
        }
        if self.frame_size != other.frame_size {
            return;
        }
        for k in 0..SAMPLES {
            self.sum[k][0] += other.sum[k][0];
            self.sum[k][1] += other.sum[k][1];
            self.seen[k] += other.seen[k];
        }
        self.poses.extend_from_slice(&other.poses);
        self.weight += other.weight;
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Scales the accumulated evidence by `keep` (0..=1), for a rolling signature: with one
    /// frame a second and `keep = 0.9`, the signature describes roughly the last ten seconds.
    pub fn decay(&mut self, keep: f32) {
        let keep = keep.clamp(0.0, 1.0);
        for k in 0..self.sum.len() {
            self.sum[k][0] *= keep;
            self.sum[k][1] *= keep;
            self.seen[k] *= keep;
        }
        self.weight *= keep;
        let n = (self.poses.len() as f32 * keep).round() as usize;
        let drop = self.poses.len().saturating_sub(n);
        self.poses.drain(..drop);
    }

    /// The signature (`None` before the first frame). A sample counts as background when it
    /// was seen in at least half of the frames; its vector is the mean over those frames, so
    /// structure that changes between frames averages towards zero.
    pub fn signature(&self) -> Option<SetupSignature> {
        if self.weight < 0.5 || self.poses.is_empty() || self.sum.is_empty() {
            return None;
        }
        let q = 127.0 / WEIGHT_CAP;
        let mut field = vec![[0i8; 2]; SAMPLES];
        let mut valid = vec![false; SAMPLES];
        for k in 0..SAMPLES {
            let seen = self.seen[k];
            if seen >= 0.5 * self.weight && seen > 0.0 {
                valid[k] = true;
                field[k] = [(self.sum[k][0] / seen * q).round().clamp(-127.0, 127.0) as i8, (self.sum[k][1] / seen * q).round().clamp(-127.0, 127.0) as i8];
            }
        }
        let med = |f: &dyn Fn(&SetupPose) -> f32| {
            let mut v: Vec<f32> = self.poses.iter().map(f).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let pose = SetupPose { yaw: med(&|p| p.yaw), pitch: med(&|p| p.pitch), position: [med(&|p| p.position[0]), med(&|p| p.position[1])], log_scale: med(&|p| p.log_scale) };
        Some(SetupSignature { field, valid, frame_size: self.frame_size, pose, frames: self.frames().max(1) })
    }
}

/// The live signature keeps this much of its evidence per sampled frame (with one frame a
/// second: roughly the last ten seconds).
const LIVE_KEEP: f32 = 0.9;
/// Frames the live signature needs before it is compared.
const LIVE_MIN_FRAMES: u32 = 3;

/// The tracker's set-up bookkeeping: the calibration run's signature (every reference-capture
/// frame, then one frame per interval until the session ends) and the rolling live signature
/// with its comparison against the loaded calibration's.
#[derive(Debug, Clone, Default)]
pub(crate) struct SetupMonitor {
    run: Option<SetupAccumulator>,
    run_open: bool,
    run_last_t: Option<f64>,
    live: SetupAccumulator,
    live_last_t: Option<f64>,
    check: Option<SetupMatch>,
}

impl SetupMonitor {
    /// A calibration session starts: a fresh run signature.
    pub(crate) fn begin_run(&mut self) {
        self.run = Some(SetupAccumulator::new());
        self.run_open = true;
        self.run_last_t = None;
    }

    /// The session ended with a calibration (the run signature stays readable) or was
    /// abandoned (`keep = false`: dropped).
    pub(crate) fn end_run(&mut self, keep: bool) {
        self.run_open = false;
        if !keep {
            self.run = None;
        }
    }

    /// The loaded calibration changed: the last comparison no longer applies.
    pub(crate) fn calibration_changed(&mut self) {
        self.check = None;
    }

    pub(crate) fn run_signature(&self) -> Option<SetupSignature> {
        self.run.as_ref().and_then(SetupAccumulator::signature)
    }

    pub(crate) fn live_signature(&self) -> Option<SetupSignature> {
        (self.live.frames() >= LIVE_MIN_FRAMES).then(|| self.live.signature()).flatten()
    }

    pub(crate) fn check(&self) -> Option<SetupMatch> {
        self.check
    }

    /// One frame with a face. `capturing`: a reference capture is in progress (every frame
    /// goes into the run signature); `against`: the loaded calibration's signature.
    pub(crate) fn frame(&mut self, frame: &Frame<'_>, face: &FaceLandmarks, t: f64, interval: f32, capturing: bool, against: Option<&SetupSignature>) {
        if interval.is_nan() || interval <= 0.0 || !t.is_finite() {
            return;
        }
        let due = |last: Option<f64>| last.is_none_or(|t0| t < t0 || t - t0 >= f64::from(interval));
        if self.run_open
            && let Some(run) = self.run.as_mut()
            && (capturing || due(self.run_last_t))
            && run.add(frame, face)
        {
            self.run_last_t = Some(t);
        }
        if due(self.live_last_t) {
            self.live.decay(LIVE_KEEP);
            if self.live.add(frame, face) {
                self.live_last_t = Some(t);
                self.check = match (against, self.live_signature()) {
                    (Some(a), Some(l)) => Some(a.compare(&l)),
                    _ => None,
                };
            }
        }
    }
}

fn pose_of(face: &FaceLandmarks, size: [u32; 2]) -> Option<SetupPose> {
    let (fw, fh) = (size[0].max(1) as f32, size[1].max(1) as f32);
    let c = [face.right_eye.outer_corner, face.right_eye.inner_corner, face.left_eye.outer_corner, face.left_eye.inner_corner];
    let m = c.iter().fold([0.0f32; 2], |s, p| [s[0] + p[0] / 4.0, s[1] + p[1] / 4.0]);
    let p = SetupPose {
        yaw: face.pose.yaw.to_degrees(),
        pitch: face.pose.pitch.to_degrees(),
        position: [m[0] / fw, m[1] / fh],
        log_scale: (face.pose.eye_span.max(1e-3) / fw).ln(),
    };
    p.is_finite().then_some(p)
}

/// Image-space region of the user, as boxes `[x0, y0, x1, y1]`: the mesh bounding box widened
/// by 45 % of its width to each side and 70 % of its height upwards (hair, headphones), and
/// from the chin to the bottom of the frame over 2.2 face widths each side of the face (neck,
/// shoulders, arms resting).
fn user_mask(face: &FaceLandmarks) -> Option<[[f32; 4]; 2]> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in &face.mesh {
        if p[0].is_finite() && p[1].is_finite() {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
    }
    let (w, h) = (x1 - x0, y1 - y0);
    if !(w > 2.0 && h > 2.0) {
        return None;
    }
    let cx = 0.5 * (x0 + x1);
    let head = [x0 - 0.45 * w, y0 - 0.7 * h, x1 + 0.45 * w, y1 + 0.1 * h];
    let body = [cx - 2.0 * w, y1 - 0.1 * h, cx + 2.0 * w, f32::INFINITY];
    Some([head, body])
}

/// One frame's weighted doubled-angle gradient field and background mask.
fn frame_field(frame: &Frame<'_>, face: &FaceLandmarks) -> Option<(Vec<[f32; 2]>, Vec<bool>)> {
    let (fw, fh) = (frame.width() as f32, frame.height() as f32);
    if fw < IMG_W as f32 || fh < IMG_H as f32 {
        return None;
    }
    let mask = user_mask(face)?;
    // Tiny image: each sample the mean of 4 x 4 bilinear taps over its footprint.
    let (sx, sy) = (fw / IMG_W as f32, fh / IMG_H as f32);
    let mut img = vec![0.0f32; SAMPLES];
    for j in 0..IMG_H {
        for i in 0..IMG_W {
            let mut acc = 0.0;
            for tj in 0..4 {
                for ti in 0..4 {
                    let x = (i as f32 + (ti as f32 + 0.5) / 4.0) * sx - 0.5;
                    let y = (j as f32 + (tj as f32 + 0.5) / 4.0) * sy - 0.5;
                    acc += frame.sample_luma(x, y);
                }
            }
            img[j * IMG_W + i] = acc / 16.0;
        }
    }
    if !img.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut grad = vec![[0.0f32; 3]; SAMPLES];
    let mut valid = vec![false; SAMPLES];
    let mut mags = Vec::with_capacity(SAMPLES);
    for j in 0..IMG_H {
        for i in 0..IMG_W {
            // A sample is background when its footprint, grown by one sample, misses the user.
            let (ax, ay, bx, by) = ((i as f32 - 1.0) * sx, (j as f32 - 1.0) * sy, (i as f32 + 2.0) * sx, (j as f32 + 2.0) * sy);
            if mask.iter().any(|r| ax < r[2] && bx > r[0] && ay < r[3] && by > r[1]) {
                continue;
            }
            let (il, ir) = (i.saturating_sub(1), (i + 1).min(IMG_W - 1));
            let (ju, jd) = (j.saturating_sub(1), (j + 1).min(IMG_H - 1));
            let gx = (img[j * IMG_W + ir] - img[j * IMG_W + il]) / (ir - il) as f32;
            let gy = (img[jd * IMG_W + i] - img[ju * IMG_W + i]) / (jd - ju) as f32;
            let m = gx.hypot(gy);
            let k = j * IMG_W + i;
            grad[k] = [gx, gy, m];
            valid[k] = true;
            mags.push(m);
        }
    }
    let mut field = vec![[0.0f32; 2]; SAMPLES];
    if mags.is_empty() {
        return Some((field, valid));
    }
    // Weights relative to the upper quartile of the background's gradient magnitudes
    // (exposure-invariant); nothing below the absolute floor.
    mags.sort_by(f32::total_cmp);
    let typical = mags[mags.len() * 3 / 4].max(ENERGY_FLOOR);
    for k in 0..SAMPLES {
        let [gx, gy, m] = grad[k];
        if !valid[k] || m < ENERGY_FLOOR {
            continue;
        }
        let w = (m / typical).min(WEIGHT_CAP);
        let m2 = m * m;
        field[k] = [w * (gx * gx - gy * gy) / m2, w * 2.0 * gx * gy / m2];
    }
    Some((field, valid))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::geometry::RotatedRect;
    use gaze_types::GrayImage;

    /// Synthetic room: value noise, rectangles of different sizes and contrasts, a diagonal
    /// edge and a few stripes; `dx` shifts the view in pixels, `gain` / `offset` change
    /// exposure.
    pub(crate) fn room(w: u32, h: u32, dx: f32, gain: f32, offset: f32) -> GrayImage {
        let rects: [(f32, f32, f32, f32, f32); 9] = [
            (0.03, 0.08, 0.21, 0.83, 200.0),
            (0.30, 0.05, 0.37, 0.40, 40.0),
            (0.66, 0.48, 0.93, 0.60, 30.0),
            (0.80, 0.10, 0.97, 0.30, 170.0),
            (0.45, 0.70, 0.52, 0.95, 60.0),
            (0.08, 0.86, 0.35, 0.97, 150.0),
            (0.58, 0.15, 0.62, 0.35, 220.0),
            (0.70, 0.70, 0.78, 0.90, 190.0),
            (0.25, 0.45, 0.29, 0.60, 20.0),
        ];
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let (u, v) = ((x as f32 + dx) / w as f32, y as f32 / h as f32);
                // Smooth value noise (lattice of 1/24 of the width) for varied orientations.
                let (gu, gv) = (u * 24.0 + 10.0, v * 13.5);
                let (iu, iv) = (gu.floor(), gv.floor());
                let (fu, fv) = (gu - iu, gv - iv);
                let hash = |a: f32, b: f32| {
                    let n = (a as i32).wrapping_mul(374_761_393).wrapping_add((b as i32).wrapping_mul(668_265_263));
                    let n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
                    ((n ^ (n >> 16)) & 0xff) as f32 / 255.0
                };
                let noise = (hash(iu, iv) * (1.0 - fu) + hash(iu + 1.0, iv) * fu) * (1.0 - fv) + (hash(iu, iv + 1.0) * (1.0 - fu) + hash(iu + 1.0, iv + 1.0) * fu) * fv;
                let mut val = 80.0 + 25.0 * u + 60.0 * noise;
                if v > 0.9 - 0.3 * u {
                    val -= 30.0;
                }
                for &(x0, y0, x1, y1, c) in &rects {
                    if (x0..x1).contains(&u) && (y0..y1).contains(&v) {
                        val = c;
                    }
                }
                if ((u * 50.0) as i32) % 2 == 0 && (0.88..0.98).contains(&v) && u > 0.6 {
                    val += 40.0;
                }
                data.push((val * gain + offset).clamp(0.0, 255.0) as u8);
            }
        }
        GrayImage { width: w, height: h, data }
    }

    /// A face of 8 % of the frame width at `cx`, its mesh a vertical strip.
    pub(crate) fn face(w: f32, h: f32, cx: f32, yaw_deg: f32) -> FaceLandmarks {
        let mut f = FaceLandmarks { presence: 1.0, roi: RotatedRect { cx, cy: 0.4 * h, size: 0.3 * h, angle: 0.0 }, ..FaceLandmarks::default() };
        let (fw, fh) = (0.08 * w, 0.2 * h);
        for (k, p) in f.mesh.iter_mut().enumerate() {
            let t = k as f32 / 467.0;
            *p = [cx - 0.5 * fw + fw * (t * 7.0).fract(), 0.3 * h + fh * t, 0.0];
        }
        f.right_eye.outer_corner = [cx - 0.03 * w, 0.4 * h];
        f.right_eye.inner_corner = [cx - 0.01 * w, 0.4 * h];
        f.left_eye.inner_corner = [cx + 0.01 * w, 0.4 * h];
        f.left_eye.outer_corner = [cx + 0.03 * w, 0.4 * h];
        f.pose.eye_span = 0.06 * w;
        f.pose.yaw = yaw_deg.to_radians();
        f.pose.pitch = 0.2;
        f
    }

    fn signature(img: &GrayImage, f: &FaceLandmarks) -> SetupSignature {
        let mut a = SetupAccumulator::new();
        assert!(a.add(&Frame::Gray(img), f));
        a.signature().unwrap()
    }

    /// Signature of the synthetic room viewed `dx` frame widths to the side (640 x 360).
    pub(crate) fn signature_at(dx: f32) -> SetupSignature {
        signature(&room(640, 360, dx * 640.0, 1.0, 0.0), &face(640.0, 360.0, 320.0, 0.0))
    }

    #[test]
    fn same_room_matches_despite_exposure_and_user_moving() {
        let (w, h) = (640u32, 360u32);
        let (fw, fh) = (w as f32, h as f32);
        let a = signature(&room(w, h, 0.0, 1.0, 0.0), &face(fw, fh, 320.0, 0.0));
        let b = signature(&room(w, h, 0.0, 0.7, 25.0), &face(fw, fh, 360.0, 10.0));
        let m = a.compare(&b);
        assert_eq!(m.verdict, SetupVerdict::Same, "{m:?}");
        assert!(m.background.unwrap() > 0.9 && m.shift_magnitude() < 0.005, "{m:?}");
        // Nudged by 1.5 % of the width: still the same, and the shift is measured.
        let n = signature(&room(w, h, 0.015 * fw, 1.0, 0.0), &face(fw, fh, 320.0, 0.0));
        let m = a.compare(&n);
        assert_eq!(m.verdict, SetupVerdict::Same, "{m:?}");
        assert!((m.shift[0].abs() - 0.015).abs() < 0.006 && m.shift[1].abs() < 0.006, "{m:?}");
        // Re-aimed by 7 % of the width: same room, different set-up.
        let c = signature(&room(w, h, 0.07 * fw, 1.0, 0.0), &face(fw, fh, 320.0, 0.0));
        let m = a.compare(&c);
        assert_eq!(m.verdict, SetupVerdict::Different, "{m:?}");
        // Re-aimed by 30 %: beyond the search, nothing matches.
        let c = signature(&room(w, h, 0.3 * fw, 1.0, 0.0), &face(fw, fh, 320.0, 0.0));
        let m = a.compare(&c);
        assert_eq!(m.verdict, SetupVerdict::Different, "{m:?}");
        // Round trip, and corruption.
        let back = SetupSignature::from_bytes(&a.to_bytes()).unwrap();
        assert_eq!(back, a);
        assert_eq!(a.to_bytes().len(), SetupSignature::ENCODED_LEN);
        assert!(SetupSignature::from_bytes(&a.to_bytes()[1..]).is_none());
        // Pooling and decay keep the verdict.
        let mut acc = SetupAccumulator::new();
        for k in 0..4 {
            assert!(acc.add(&Frame::Gray(&room(w, h, 0.0, 1.0 - 0.05 * k as f32, 0.0)), &face(fw, fh, 300.0 + 10.0 * k as f32, 0.0)));
        }
        acc.decay(0.5);
        assert_eq!(acc.frames(), 2);
        assert_eq!(acc.signature().unwrap().compare(&a).verdict, SetupVerdict::Same);
    }

    #[test]
    fn face_filling_the_frame_is_unsure_unless_the_pose_is_decisive() {
        let (w, h) = (640u32, 360u32);
        let mut big = face(w as f32, h as f32, 320.0, 0.0);
        for p in big.mesh.iter_mut() {
            p[0] = 320.0 + (p[0] - 320.0) * 6.0;
            p[1] = (p[1] - 0.3 * h as f32) * 3.0;
        }
        let a = signature(&room(w, h, 0.0, 1.0, 0.0), &big);
        let b = signature(&room(w, h, 0.3 * w as f32, 1.0, 0.0), &big);
        let m = a.compare(&b);
        assert!(m.background.is_none(), "{m:?}");
        assert_eq!(m.verdict, SetupVerdict::Unsure);
        let mut turned = big.clone();
        turned.pose.yaw = 70f32.to_radians();
        let c = signature(&room(w, h, 0.0, 1.0, 0.0), &turned);
        assert_eq!(a.compare(&c).verdict, SetupVerdict::Different);
    }
}
