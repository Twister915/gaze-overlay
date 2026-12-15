//! End-to-end replay of the landmark gaze path over recorded calibration runs:
//! detector → [`GazeEstimator`] (the code inside `LandmarkGazeTracker::process`) → builder →
//! fit → report → predict, within each run and across runs.
//!
//! ```text
//! gaze_replay <session dir>... [--model PATH] [--device cpu|gpu]
//!             [--modes gray,rgb,grayx,gray720,rgb720] [--out DIR] [--max-frames N]
//!             [--groups A,A,B,..] [--investigate] [--dots] [--appearance] [--pooled-only]
//!             [--learning-all] [--curves] [--png]
//! ```
//!
//! `--groups` labels each session with its camera position; cross-run summaries only pair
//! sessions with the same label. Without it, sessions are grouped automatically by comparing
//! the background of their first collect frame (the face region masked out). `--investigate`
//! scores single feature sets, `--dots` prints per-dot feature means, `--appearance` runs the
//! eye-patch regression study (`appearance.rs`): within-run and same-camera pairs, then
//! for every camera group of three or more runs the pooled study (leave one run out, fit on one
//! run and predict each other, learning curve over the number of calibration runs, travel-phase
//! check). `--pooled-only` skips the per-run part; the learning curve runs for the first mode
//! only unless `--learning-all`. Any frame size works (720p, 1080p with 960x540 chroma);
//! `gray720` / `rgb720` feed the same frames area-downscaled to 1280 wide. `--curves` adds the
//! library's learning curve (fit on n runs of the held-out run's camera group, through
//! `LandmarkCalibrationBuilder::begin_run`) to the model comparison.
//!
//! `--posture` runs the posture study (`posture.rs`) after the per-run part for the first mode:
//! per configuration variant, leave-one-run-out per camera group, coefficient anatomy,
//! within-dot and same-dot posture sensitivity, run-level bias against posture differences,
//! the head-turning run as extra training data, temporal-filter jitter and lag, and the touch-up
//! table within and across camera positions. `--posture-warp` adds the synthetic perturbation
//! test (collect frames translated, scaled and rolled before detection); `--posture-only`
//! implies `--posture` and stops after it. `GAZE_POSTURE_VARIANTS=0,3` picks variants;
//! `GAZE_REPLAY_MAX_CROP_TAPS` overrides `DetectorOptions::max_crop_taps`.
//!
//! `--verdict` prints one table to choose the posture model (`verdict.rs`): per
//! `PostureModel`, LORO per camera group, the posture-stress score, the pitch slopes, a cross
//! evaluation between two camera positions (`GAZE_CROSS=A,N`) raw and with a 1-/3-dot
//! touch-up, and the decision by the stated rule; `GAZE_VERDICT_VARIANTS=0,5` picks models.
//! Frames labelled `posture` (head-movement phase) and `touchup` in `frames.csv` are used:
//! every model is fitted without and with the head-movement frames, a held-out run's
//! head-movement frames are scored as a measured counter-rotation test, and its touch-up
//! frames as a real touch-up (leave one touch-up dot out). `--as-posture NAME,..` turns whole
//! runs into head-movement data for older recordings. For the morning recordings:
//!
//! ```text
//! gaze_replay <old runs...> <new runs...> --modes gray --groups ...,M,M,M --verdict
//! ```
//!
//! Reads both layouts:
//! * raw recordings: `frames.csv` with `phase`, `dot_index`, `dot_x`, `dot_y`, `frame_file`,
//!   optional `u_file` / `v_file` (else `frame-N.u.pgm` / `frame-N.v.pgm` next to the luma file
//!   are used when present); only `collect` rows are calibration samples;
//! * older recordings: `target_index`, `target_x`, `target_y` mark the collect window, and only
//!   some rows have a `frame_file`.
//!
//! Columns are looked up by name; missing ones are tolerated. Face boxes: the row's own box when
//! face detection ran on it, else (only while the detector is not tracking, as the app asks for
//! a detection at once when tracking is lost) the nearest box within 0.5 s.
//!
//! Colour modes: `gray` = luma as the app passes it (R = G = B = Y code values); `rgb` = the
//! camera's planes as `Frame::Yuv420` (BT.601 limited range, converted inside the crops only);
//! `grayx` = the luma range-expanded like the RGB path (separates range from colour).
//!
//! The recordings are webcam images of the user: PNGs go to the scratch directory only.

mod appearance;
mod posture;
mod verdict;
mod setup;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gaze_landmarks::{
    DetectorOptions, DevicePreference, EyePatch, FaceLandmarks, eye_patch, FeatureSet, Frame, GazeEstimator, LandmarkCalibration, LandmarkCalibrationBuilder,
    LandmarkCalibrationConfig, LandmarkCalibrationReport, LandmarkDetector, LandmarkFrameOutput, LandmarkTrackerConfig,
    SetupAccumulator,
};
use gaze_types::{FaceBox, GrayImage};

const DEFAULT_OUT: &str = r"target\landmarks-replay\dense";
/// The app drops estimates below this confidence (`[tracking] min_confidence`).
const MIN_CONFIDENCE: f32 = 0.3;

// ---------------------------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Intro,
    Travel,
    WaitReference,
    Collect,
    /// Head-movement phase: fixating the dot while moving the head.
    Posture,
    /// Touch-up dots after a calibration.
    Touchup,
    Other,
}

#[derive(Debug, Clone)]
struct FrameInfo {
    t: f64,
    phase: Phase,
    dot: Option<(usize, [f32; 2])>,
    face: Option<FaceBox>,
    file: PathBuf,
    chroma: Option<(PathBuf, PathBuf)>,
}

struct Session {
    name: String,
    frames: Vec<FrameInfo>,
    /// Every face box in the CSV (also rows without a saved frame), by time.
    boxes: Vec<(f64, FaceBox)>,
}

fn read_session(dir: &Path, max_frames: usize) -> Result<Session, String> {
    let text = std::fs::read_to_string(dir.join("frames.csv")).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut lines = text.lines();
    let header: HashMap<String, usize> = lines.next().ok_or("empty csv")?.split(',').enumerate().map(|(i, h)| (h.trim().to_string(), i)).collect();
    let has_phase = header.contains_key("phase");
    let mut frames = Vec::new();
    let mut boxes = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        let get = |name: &str| header.get(name).and_then(|&i| f.get(i)).map(|s| s.trim()).filter(|s| !s.is_empty());
        let num = |name: &str| get(name).and_then(|s| s.parse::<f64>().ok());
        let Some(t) = num("t") else { continue };
        let face = match (num("face_x"), num("face_y"), num("face_w"), num("face_h")) {
            (Some(x), Some(y), Some(w), Some(h)) => Some(FaceBox { x: x as f32, y: y as f32, w: w as f32, h: h as f32 }),
            _ => None,
        };
        if let Some(b) = face {
            boxes.push((t, b));
        }
        let Some(file) = get("frame_file") else { continue };
        let (phase, dot) = if has_phase {
            let phase = match get("phase") {
                Some("intro") => Phase::Intro,
                Some("travel") => Phase::Travel,
                Some("wait_reference") => Phase::WaitReference,
                Some("collect") => Phase::Collect,
                Some("posture") => Phase::Posture,
                Some("touchup") => Phase::Touchup,
                _ => Phase::Other,
            };
            let dot = match (num("dot_index"), num("dot_x"), num("dot_y")) {
                (Some(i), Some(x), Some(y)) => Some((i as usize, [x as f32, y as f32])),
                _ => None,
            };
            (phase, dot)
        } else {
            match (num("target_index"), num("target_x"), num("target_y")) {
                (Some(i), Some(x), Some(y)) => (Phase::Collect, Some((i as usize, [x as f32, y as f32]))),
                _ => (Phase::Other, None),
            }
        };
        let file = dir.join(file);
        let named = |col: &str, suffix: &str| -> Option<PathBuf> {
            get(col).map(|s| dir.join(s)).or_else(|| {
                let p = PathBuf::from(file.to_string_lossy().trim_end_matches(".pgm").to_string() + suffix);
                p.exists().then_some(p)
            })
        };
        let chroma = named("u_file", ".u.pgm").zip(named("v_file", ".v.pgm"));
        frames.push(FrameInfo { t, phase, dot, face, file, chroma });
        if frames.len() >= max_frames {
            break;
        }
    }
    let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Ok(Session { name, frames, boxes })
}

fn read_pgm(path: &Path) -> Result<GrayImage, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut pos = 0;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while pos < b.len() && b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < b.len() && b[pos] == b'#' {
            while pos < b.len() && b[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let s = pos;
        while pos < b.len() && !b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if s == pos {
            return Err(format!("{}: truncated header", path.display()));
        }
        tokens.push(String::from_utf8_lossy(&b[s..pos]).into_owned());
    }
    let p = |i: usize| tokens[i].parse::<u32>().map_err(|_| format!("{}: bad header", path.display()));
    if tokens[0] != "P5" || p(3)? != 255 {
        return Err(format!("{}: not an 8-bit binary PGM", path.display()));
    }
    let (w, h) = (p(1)?, p(2)?);
    let data = b.get(pos + 1..pos + 1 + (w * h) as usize).ok_or_else(|| format!("{}: truncated", path.display()))?.to_vec();
    GrayImage::from_raw(w, h, data).ok_or_else(|| "size".to_string())
}

fn write_png(path: &Path, w: usize, h: usize, gray: &[u8]) -> std::io::Result<()> {
    let mut table = [0u32; 256];
    for (n, e) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *e = c;
    }
    let crc = |d: &[u8]| !d.iter().fold(!0u32, |c, &b| table[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8));
    let mut raw = Vec::with_capacity((w + 1) * h);
    for row in gray.chunks_exact(w) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, c) in chunks.iter().enumerate() {
        z.push(u8::from(i + 1 == chunks.len()));
        z.extend_from_slice(&(c.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
        z.extend_from_slice(c);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc(&body).to_be_bytes());
    };
    let mut ihdr = (w as u32).to_be_bytes().to_vec();
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    std::fs::write(path, out)
}

// ---------------------------------------------------------------------------------------------
// Detection pass
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Gray,
    Rgb,
    GrayX,
    /// The same frames downscaled to 1280 wide (area filter), gray / colour.
    Gray720,
    Rgb720,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Gray => "gray",
            Self::Rgb => "rgb",
            Self::GrayX => "grayx",
            Self::Gray720 => "gray720",
            Self::Rgb720 => "rgb720",
        }
    }
}

struct Detected {
    /// Size of the frames this mode fed the detector.
    frame_size: [u32; 2],
    landmarks: Vec<Option<FaceLandmarks>>,
    /// The tracker's eye patch per frame (what `LandmarkGazeTracker::process` attaches).
    eye: Vec<Option<EyePatch>>,
    faces: Vec<Option<FaceBox>>,
    /// Per frame: colour conversion and detect, ms.
    convert_ms: Vec<f64>,
    detect_ms: Vec<f64>,
    /// Per frame: the detector's crop, inference and post-processing times, ms.
    stages_ms: Vec<[f64; 3]>,
    /// `[spec][frame]`: both eyes' normalised patches (right, then mirrored left), see
    /// `appearance::SPECS`; empty unless `--appearance`.
    patches: Vec<Vec<Option<Vec<f32>>>>,
}

struct Run {
    session: Session,
    /// Background thumbnail of the first collect frame with a face (block means, face blocks
    /// NaN) for grouping runs by camera position.
    thumb: Vec<f32>,
    modes: Vec<(Mode, Detected)>,
    /// `--setup`: per frame, the first mode's single-frame set-up accumulator (None without a
    /// face), the same on an exposure-altered copy of every tenth frame, and the cost in ms.
    setup: Vec<Option<SetupAccumulator>>,
    setup_dim: Vec<Option<SetupAccumulator>>,
    setup_ms: Vec<f64>,
}

fn nearest_box(boxes: &[(f64, FaceBox)], t: f64) -> Option<FaceBox> {
    boxes.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs())).filter(|(bt, _)| (bt - t).abs() <= 0.5).map(|&(_, b)| b)
}

#[allow(clippy::too_many_arguments)]
fn detect_run(session: Session, modes: &[Mode], model: &Path, device: DevicePreference, png_dir: Option<&Path>, png_frames: &[usize], with_patches: bool, with_setup: bool) -> Run {
    let (mut setup, mut setup_dim, mut setup_ms) = (Vec::new(), Vec::new(), Vec::new());
    let mut dim = GrayImage::default();
    let mut dets: Vec<(Mode, LandmarkDetector, Detected)> = modes
        .iter()
        .map(|&m| {
            let max_crop_taps = std::env::var("GAZE_REPLAY_MAX_CROP_TAPS").ok().and_then(|s| s.parse().ok()).unwrap_or(DetectorOptions::default().max_crop_taps);
            let d = LandmarkDetector::with_options(model, DetectorOptions { device, max_crop_taps, ..DetectorOptions::default() }).expect("load model");
            let patches = if with_patches { vec![Vec::new(); appearance::SPECS.len()] } else { Vec::new() };
            (m, d, Detected { frame_size: [0, 0], landmarks: Vec::new(), eye: Vec::new(), faces: Vec::new(), convert_ms: Vec::new(), detect_ms: Vec::new(), stages_ms: Vec::new(), patches })
        })
        .collect();
    let mut gx = GrayImage::default();
    let mut wrote_png = false;
    let mut thumb = Vec::new();
    for f in &session.frames {
        let luma = match read_pgm(&f.file) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("{e}");
                for (_, _, r) in &mut dets {
                    r.landmarks.push(None);
                    r.eye.push(None);
                    r.faces.push(None);
                    r.convert_ms.push(0.0);
                    r.detect_ms.push(0.0);
                    r.stages_ms.push([0.0; 3]);
                    r.patches.iter_mut().for_each(|p| p.push(None));
                }
                if with_setup {
                    setup.push(None);
                    setup_dim.push(None);
                }
                continue;
            }
        };
        let index = dets.first().map_or(0, |d| d.2.landmarks.len());
        if ((!wrote_png && f.phase == Phase::Collect) || png_frames.contains(&index))
            && let Some(dir) = png_dir
        {
            // Half-size frame for checking the camera position.
            let (w, h) = (luma.width as usize / 2, luma.height as usize / 2);
            let small: Vec<u8> = (0..h)
                .flat_map(|j| {
                    let l = &luma;
                    (0..w).map(move |i| {
                        let p = |x: usize, y: usize| u16::from(l.data[y * l.width as usize + x]);
                        ((p(2 * i, 2 * j) + p(2 * i + 1, 2 * j) + p(2 * i, 2 * j + 1) + p(2 * i + 1, 2 * j + 1)) / 4) as u8
                    })
                })
                .collect();
            let _ = std::fs::create_dir_all(dir);
            let name = if wrote_png { format!("{}-frame-{index}.png", session.name) } else { format!("{}-first-collect.png", session.name) };
            let _ = write_png(&dir.join(name), w, h, &small);
            wrote_png = true;
        }
        let chroma = f.chroma.as_ref().and_then(|(u, v)| Some((read_pgm(u).ok()?, read_pgm(v).ok()?)));
        // Downscaled copies for the 720 modes (only when the frame is larger).
        let scale = (1280.0 / luma.width as f32).min(1.0);
        let small = (scale < 1.0 && dets.iter().any(|d| matches!(d.0, Mode::Gray720 | Mode::Rgb720))).then(|| {
            let (w, h) = (1280u32, (luma.height as f32 * scale).round() as u32);
            let c = chroma.as_ref().map(|(u, v)| (downscale(u, w.div_ceil(2), h.div_ceil(2)), downscale(v, w.div_ceil(2), h.div_ceil(2))));
            (downscale(&luma, w, h), c)
        });
        for (mi, (mode, det, r)) in dets.iter_mut().enumerate() {
            let small_mode = matches!(mode, Mode::Gray720 | Mode::Rgb720) && small.is_some();
            let s = if small_mode { scale } else { 1.0 };
            let face = f.face.or_else(|| if det.is_tracking() { None } else { nearest_box(&session.boxes, f.t) }).map(|b| FaceBox { x: b.x * s, y: b.y * s, w: b.w * s, h: b.h * s });
            let t0 = Instant::now();
            let base = if small_mode { small.as_ref().map(|s| &s.0).unwrap_or(&luma) } else { &luma };
            let base_chroma = if small_mode { small.as_ref().and_then(|s| s.1.as_ref()) } else { chroma.as_ref() };
            r.frame_size = [base.width, base.height];
            let frame = match mode {
                Mode::Gray720 => Some(Frame::Gray(base)),
                Mode::Rgb720 => yuv_frame(base, base_chroma),
                Mode::Gray => Some(Frame::Gray(&luma)),
                // Crop-local conversion: the planes go to the model as they are.
                Mode::Rgb => chroma.as_ref().filter(|(u, v)| u.width == luma.width.div_ceil(2) && u.height == luma.height.div_ceil(2) && v.width == u.width && v.height == u.height).map(|(u, v)| Frame::Yuv420 {
                    width: luma.width,
                    height: luma.height,
                    y: &luma.data,
                    u: &u.data,
                    v: &v.data,
                }),
                Mode::GrayX => {
                    gx.width = luma.width;
                    gx.height = luma.height;
                    gx.data.clear();
                    gx.data.extend(luma.data.iter().map(|&y| (1.164 * (f32::from(y) - 16.0)).round().clamp(0.0, 255.0) as u8));
                    Some(Frame::Gray(&gx))
                }
            };
            let t1 = Instant::now();
            let lm = match frame {
                Some(fr) => det.detect(fr, face).ok().flatten().cloned(),
                None => None,
            };
            r.convert_ms.push((t1 - t0).as_secs_f64() * 1e3);
            r.detect_ms.push(t1.elapsed().as_secs_f64() * 1e3);
            let st = det.last_timing();
            r.stages_ms.push([st.crop, st.inference, st.post].map(|d| d.as_secs_f64() * 1e3));
            for (k, (_, spec)) in appearance::SPECS.iter().enumerate().take(r.patches.len()) {
                let p = match (frame, &lm) {
                    (Some(fr), Some(l)) if !spec.chroma || matches!(fr, Frame::Yuv420 { .. }) => {
                        let mut v = Vec::with_capacity(2 * spec.len());
                        (eye_patch(&fr, &l.right_eye, false, spec, &mut v) && eye_patch(&fr, &l.left_eye, true, spec, &mut v)).then_some(v)
                    }
                    _ => None,
                };
                r.patches[k].push(p);
            }
            if thumb.is_empty()
                && f.phase == Phase::Collect
                && let Some(l) = &lm
            {
                thumb = background_thumb(&luma, l);
            }
            if with_setup && mi == 0 {
                let (acc, alt) = match (frame, &lm) {
                    (Some(fr), Some(l)) => {
                        let t = Instant::now();
                        let mut a = SetupAccumulator::new();
                        let ok = a.add(&fr, l);
                        setup_ms.push(t.elapsed().as_secs_f64() * 1e3);
                        // Exposure / gain / gamma change: darker, flatter, lifted blacks.
                        let alt = (setup.len() % 10 == 0 && ok).then(|| {
                            dim.width = luma.width;
                            dim.height = luma.height;
                            dim.data.clear();
                            dim.data.extend(luma.data.iter().map(|&y| (20.0 + 0.6 * 255.0 * (f32::from(y) / 255.0).powf(1.4)).round() as u8));
                            let mut b = SetupAccumulator::new();
                            // The landmarks are in the mode's frame coordinates; scale for 720 modes.
                            (b.add(&Frame::Gray(&dim), l) && r.frame_size == [luma.width, luma.height]).then_some(b)
                        });
                        (ok.then_some(a), alt.flatten())
                    }
                    _ => (None, None),
                };
                setup.push(acc);
                setup_dim.push(alt);
            }
            r.eye.push(match (frame, &lm) {
                (Some(fr), Some(l)) => EyePatch::extract(&fr, &l.right_eye, &l.left_eye),
                _ => None,
            });
            r.landmarks.push(lm);
            r.faces.push(face);
        }
    }
    Run { session, thumb, modes: dets.into_iter().map(|(m, _, r)| (m, r)).collect(), setup, setup_dim, setup_ms }
}

/// The camera planes as a frame when the chroma planes have the 4:2:0 size.
fn yuv_frame<'a>(l: &'a GrayImage, c: Option<&'a (GrayImage, GrayImage)>) -> Option<Frame<'a>> {
    c.filter(|(u, v)| u.width == l.width.div_ceil(2) && u.height == l.height.div_ceil(2) && v.width == u.width && v.height == u.height).map(|(u, v)| Frame::Yuv420 {
        width: l.width,
        height: l.height,
        y: &l.data,
        u: &u.data,
        v: &v.data,
    })
}

/// Area-filtered downscale (2x2 bilinear taps per output pixel).
fn downscale(img: &GrayImage, w: u32, h: u32) -> GrayImage {
    let (sx, sy) = (img.width as f32 / w as f32, img.height as f32 / h as f32);
    let (iw, ih) = (img.width as usize, img.height as usize);
    let at = |x: f32, y: f32| {
        let (x, y) = (x.clamp(0.0, (iw - 1) as f32), y.clamp(0.0, (ih - 1) as f32));
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(iw - 1), (y0 + 1).min(ih - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let p = |a: usize, b: usize| f32::from(img.data[b * iw + a]);
        (p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx) * (1.0 - fy) + (p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx) * fy
    };
    let mut data = Vec::with_capacity((w * h) as usize);
    for j in 0..h {
        for i in 0..w {
            let mut acc = 0.0;
            for (a, b) in [(0.25f32, 0.25f32), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                acc += at((i as f32 + a) * sx - 0.5, (j as f32 + b) * sy - 0.5);
            }
            data.push((acc / 4.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    GrayImage { width: w, height: h, data }
}

const THUMB: (usize, usize) = (32, 18);

/// Block means of the luma on a 32x18 grid, with blocks near the face (a box of three face-crop
/// sizes around the landmark crop, extended to the bottom for the body) set to NaN.
fn background_thumb(luma: &GrayImage, l: &FaceLandmarks) -> Vec<f32> {
    let (w, h) = (luma.width as usize, luma.height as usize);
    let (bw, bh) = (w / THUMB.0, h / THUMB.1);
    let (cx, cy, s) = (l.roi.cx, l.roi.cy, l.roi.size);
    let mut out = Vec::with_capacity(THUMB.0 * THUMB.1);
    for j in 0..THUMB.1 {
        for i in 0..THUMB.0 {
            let (x0, y0) = (i * bw, j * bh);
            let (mx, my) = ((x0 + bw / 2) as f32, (y0 + bh / 2) as f32);
            if (mx - cx).abs() < 1.0 * s && my > cy - 1.0 * s {
                out.push(f32::NAN);
                continue;
            }
            let mut sum = 0u64;
            for y in y0..y0 + bh {
                sum += luma.data[y * w + x0..y * w + x0 + bw].iter().map(|&v| u64::from(v)).sum::<u64>();
            }
            out.push(sum as f32 / (bw * bh) as f32);
        }
    }
    out
}

/// Normalised correlation of two thumbnails over blocks valid in both (NaN if too few).
fn thumb_similarity(a: &[f32], b: &[f32]) -> f32 {
    let pairs: Vec<(f32, f32)> = a.iter().zip(b).filter(|(x, y)| x.is_finite() && y.is_finite()).map(|(x, y)| (*x, *y)).collect();
    if pairs.len() < 50 {
        return f32::NAN;
    }
    let n = pairs.len() as f32;
    let (ma, mb) = (pairs.iter().map(|p| p.0).sum::<f32>() / n, pairs.iter().map(|p| p.1).sum::<f32>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in pairs {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    sab / (saa * sbb).sqrt().max(1e-6)
}

/// Camera-position groups: runs whose backgrounds correlate above 0.5 (transitively). On the
/// 2026-12-15 runs: 0.71 for the same camera position, 0.39 after re-aiming, at most 0.22 between
/// the two positions.
fn auto_groups(runs: &[Run]) -> Vec<String> {
    let n = runs.len();
    let mut label: Vec<usize> = (0..n).collect();
    for a in 0..n {
        for b in a + 1..n {
            let s = thumb_similarity(&runs[a].thumb, &runs[b].thumb);
            println!("  background similarity {} vs {}: {s:.2}", short(&runs[a].session.name), short(&runs[b].session.name));
            if s > 0.5 {
                let (la, lb) = (label[a], label[b]);
                label.iter_mut().filter(|l| **l == lb).for_each(|l| *l = la);
            }
        }
    }
    label.iter().map(|l| format!("cam{l}")).collect()
}

// ---------------------------------------------------------------------------------------------
// Estimator passes (the tracker's code path after the model)
// ---------------------------------------------------------------------------------------------

struct CalPass {
    outs: Vec<LandmarkFrameOutput>,
    builder: Option<LandmarkCalibrationBuilder>,
}

/// Calibration run as the app's pipeline drives it: reference capture restarted when the first
/// dot is shown (wait_reference / its collect), samples during collect windows.
fn calibrate(run: &Run, det: &Detected, cfg: &LandmarkCalibrationConfig) -> CalPass {
    let mut g = GazeEstimator::new(LandmarkTrackerConfig::default());
    let mut builder: Option<LandmarkCalibrationBuilder> = None;
    let mut started = false;
    let mut outs = Vec::with_capacity(run.session.frames.len());
    for (k, f) in run.session.frames.iter().enumerate() {
        if !started && matches!(f.phase, Phase::WaitReference | Phase::Collect) {
            g.begin_reference_capture();
            started = true;
        }
        let out = g.step_with_patch(det.landmarks[k].as_ref(), det.eye[k], det.frame_size, det.faces[k], f.t);
        if let Some(r) = out.new_reference
            && builder.is_none()
        {
            builder = Some(LandmarkCalibrationBuilder::new(r, cfg.clone()));
        }
        if f.phase == Phase::Collect
            && let (Some(b), Some((_, pos)), Some(obs)) = (builder.as_mut(), f.dot, out.observation.as_ref())
        {
            let _ = b.add_sample(pos, obs);
        }
        outs.push(out);
    }
    CalPass { outs, builder }
}

/// Tracker outputs and per-frame extrapolation factors with a calibration loaded.
fn predict(run: &Run, det: &Detected, cal: &LandmarkCalibration, head_terms: bool) -> (Vec<LandmarkFrameOutput>, Vec<f64>) {
    let mut g = GazeEstimator::new(LandmarkTrackerConfig { head_terms, ..LandmarkTrackerConfig::default() });
    g.set_calibration(cal.clone());
    let outs: Vec<LandmarkFrameOutput> =
        run.session.frames.iter().enumerate().map(|(k, f)| g.step_with_patch(det.landmarks[k].as_ref(), det.eye[k], det.frame_size, det.faces[k], f.t)).collect();
    let ex = outs.iter().map(|o| o.observation.as_ref().and_then(|ob| cal.predict_observation(ob)).map_or(f64::NAN, |p| p.extrapolation)).collect();
    (outs, ex)
}

#[derive(Debug, Default, Clone, Copy)]
struct Eval {
    collect: usize,
    used: usize,
    mean: f64,
    rms: [f64; 2],
    bias_rms: [f64; 2],
    coverage2: f64,
    raw_mean: f64,
    travel_dist_median: f64,
    jitter: f64,
    /// Median extrapolation factor and estimate confidence over collect frames.
    extrap: f64,
    conf: f64,
}

/// Errors of the filtered estimate (what the app draws) on collect frames, the raw prediction's
/// error, 2-sigma coverage of the reported covariance, travel-phase distance from the segment
/// between consecutive dots, and collect-phase frame-to-frame jitter.
fn evaluate(run: &Run, (outs, extrap): &(Vec<LandmarkFrameOutput>, Vec<f64>), min_conf: f32) -> Eval {
    let mut e = Eval::default();
    let mut ex = Vec::new();
    let mut confs = Vec::new();
    let (mut sq, mut inside, mut raw_n) = ([0.0f64; 2], 0usize, 0usize);
    let mut per_dot: BTreeMap<usize, (f64, f64, f64)> = BTreeMap::new();
    let mut prev_dot: Option<[f32; 2]> = None;
    let mut travel = Vec::new();
    let mut last_pos: Option<[f32; 2]> = None;
    let mut steps = Vec::new();
    for (f, o) in run.session.frames.iter().zip(outs) {
        let g = o.gaze.filter(|g| g.confidence >= min_conf);
        match (f.phase, f.dot) {
            (Phase::Collect, Some((i, t))) => {
                e.collect += 1;
                if let Some(g) = o.gaze {
                    confs.push(f64::from(g.confidence));
                }
                if let Some(raw) = o.debug.raw_gaze {
                    e.raw_mean += f64::from((raw[0] - t[0]).hypot(raw[1] - t[1]));
                    raw_n += 1;
                }
                if let Some(g) = g {
                    e.used += 1;
                    let d = [f64::from(g.pos[0] - t[0]), f64::from(g.pos[1] - t[1])];
                    e.mean += d[0].hypot(d[1]);
                    sq[0] += d[0] * d[0];
                    sq[1] += d[1] * d[1];
                    let c = g.cov.map(|r| r.map(f64::from));
                    let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
                    let m2 = (c[1][1] * d[0] * d[0] - 2.0 * c[0][1] * d[0] * d[1] + c[0][0] * d[1] * d[1]) / det;
                    inside += usize::from(m2 <= 4.0);
                    let s = per_dot.entry(i).or_default();
                    s.0 += d[0];
                    s.1 += d[1];
                    s.2 += 1.0;
                    if let Some(p) = last_pos {
                        steps.push(f64::from((g.pos[0] - p[0]).hypot(g.pos[1] - p[1])));
                    }
                    last_pos = Some(g.pos);
                } else {
                    last_pos = None;
                }
                prev_dot = Some(t);
            }
            (Phase::Travel, Some((_, next))) => {
                last_pos = None;
                if let (Some(a), Some(g)) = (prev_dot, g) {
                    // Distance from the segment a→next.
                    let (ab, ap) = ([next[0] - a[0], next[1] - a[1]], [g.pos[0] - a[0], g.pos[1] - a[1]]);
                    let l2 = (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-9);
                    let s = ((ap[0] * ab[0] + ap[1] * ab[1]) / l2).clamp(0.0, 1.0);
                    travel.push(f64::from((ap[0] - s * ab[0]).hypot(ap[1] - s * ab[1])));
                }
            }
            _ => last_pos = None,
        }
    }
    for (f, x) in run.session.frames.iter().zip(extrap) {
        if f.phase == Phase::Collect && x.is_finite() {
            ex.push(*x);
        }
    }
    e.extrap = median(&mut ex);
    e.conf = median(&mut confs);
    let n = e.used.max(1) as f64;
    e.mean /= n;
    e.rms = [(sq[0] / n).sqrt(), (sq[1] / n).sqrt()];
    let nd = per_dot.len().max(1) as f64;
    let b = per_dot.values().fold([0.0, 0.0], |s, v| [s[0] + (v.0 / v.2).powi(2), s[1] + (v.1 / v.2).powi(2)]);
    e.bias_rms = [(b[0] / nd).sqrt(), (b[1] / nd).sqrt()];
    e.coverage2 = inside as f64 / n;
    e.raw_mean /= raw_n.max(1) as f64;
    travel.sort_by(f64::total_cmp);
    e.travel_dist_median = travel.get(travel.len() / 2).copied().unwrap_or(f64::NAN);
    steps.sort_by(f64::total_cmp);
    e.jitter = steps.get(steps.len() / 2).copied().unwrap_or(f64::NAN);
    e
}

fn fmt_fit(r: &LandmarkCalibrationReport) -> String {
    let nr = r.nested_rms_xy.unwrap_or([f32::NAN; 2]);
    let mut choices: BTreeMap<String, usize> = BTreeMap::new();
    for (s, _) in &r.nested_choices {
        *choices.entry(s.name()).or_default() += 1;
    }
    format!(
        "nested {:.3} (rms x {:.3} y {:.3}) | selected {:.3} (rms x {:.3} y {:.3}) | {} lambda {:.0e} | sd bias x {:.3} y {:.3}, noise x {:.3} y {:.3} | fold choices {:?}",
        r.nested_mean_error.unwrap_or(f32::NAN),
        nr[0],
        nr[1],
        r.mean_error,
        r.rms_xy[0],
        r.rms_xy[1],
        r.feature_set.name(),
        r.lambda,
        r.cov_bias[0][0].sqrt(),
        r.cov_bias[1][1].sqrt(),
        r.cov_noise[0][0].sqrt(),
        r.cov_noise[1][1].sqrt(),
        choices
    )
}

fn fit(pass: &CalPass) -> Result<(LandmarkCalibration, LandmarkCalibrationReport), String> {
    let b = pass.builder.as_ref().ok_or("no reference captured")?;
    b.fit().map_err(|e| match e {
        gaze_landmarks::LandmarkCalibrationError::TooInaccurate { report, .. } => format!("too inaccurate: {}", fmt_fit(&report)),
        e => e.to_string(),
    })
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dirs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += if matches!(args[i].as_str(), "--investigate" | "--png" | "--dots" | "--appearance" | "--pooled-only" | "--learning-all" | "--curves" | "--setup" | "--setup-only" | "--posture" | "--posture-warp" | "--posture-only" | "--verdict") { 1 } else { 2 };
        } else {
            dirs.push(PathBuf::from(&args[i]));
            i += 1;
        }
    }
    if dirs.is_empty() {
        eprintln!("usage: gaze_replay <session dir>... [--model PATH] [--device cpu|gpu] [--modes gray,rgb,grayx] [--out DIR] [--max-frames N] [--groups A,A,B,..] [--investigate] [--png]");
        std::process::exit(2);
    }
    let model = arg(&args, "--model")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(gaze_landmarks::DEFAULT_MODEL_PATH));
    let device = if arg(&args, "--device").as_deref() == Some("gpu") { DevicePreference::Gpu } else { DevicePreference::Cpu };
    let modes: Vec<Mode> = arg(&args, "--modes")
        .unwrap_or_else(|| "gray".into())
        .split(',')
        .filter_map(|m| match m {
            "gray" => Some(Mode::Gray),
            "rgb" => Some(Mode::Rgb),
            "grayx" => Some(Mode::GrayX),
            "gray720" => Some(Mode::Gray720),
            "rgb720" => Some(Mode::Rgb720),
            _ => None,
        })
        .collect();
    let max_frames: usize = arg(&args, "--max-frames").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let out_dir = PathBuf::from(arg(&args, "--out").unwrap_or_else(|| DEFAULT_OUT.into()));
    let png = args.iter().any(|a| a == "--png");
    let investigate = args.iter().any(|a| a == "--investigate");
    let dots = args.iter().any(|a| a == "--dots");
    let with_appearance = args.iter().any(|a| a == "--appearance");
    let pooled_only = args.iter().any(|a| a == "--pooled-only");
    let learning_all = args.iter().any(|a| a == "--learning-all");
    let curves = args.iter().any(|a| a == "--curves");
    let setup_only = args.iter().any(|a| a == "--setup-only");
    // With --png: also these frame indices (half size), e.g. to look at a window the set-up
    // check flags.
    let png_frames: Vec<usize> = arg(&args, "--png-frames").map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or_default();
    let with_setup = setup_only || args.iter().any(|a| a == "--setup");
    let posture_only = args.iter().any(|a| a == "--posture-only");
    let posture_warp = args.iter().any(|a| a == "--posture-warp");
    let posture_on = posture_only || posture_warp || args.iter().any(|a| a == "--posture");
    let verdict_on = args.iter().any(|a| a == "--verdict");

    // 1. Detection (once per frame per mode).
    let mut runs = Vec::new();
    for d in &dirs {
        let s = match read_session(d, max_frames) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                continue;
            }
        };
        let t0 = Instant::now();
        let run = detect_run(s, &modes, &model, device, png.then_some(out_dir.as_path()), &png_frames, with_appearance, with_setup);
        let s = &run.session;
        let n_collect = s.frames.iter().filter(|f| f.phase == Phase::Collect).count();
        let dots: std::collections::BTreeSet<usize> = s.frames.iter().filter(|f| f.phase == Phase::Collect).filter_map(|f| f.dot.map(|d| d.0)).collect();
        println!(
            "\n=== {}: {} frames ({} collect, {} dots, {} with chroma), detection {:.1} s",
            s.name,
            s.frames.len(),
            n_collect,
            dots.len(),
            s.frames.iter().filter(|f| f.chroma.is_some()).count(),
            t0.elapsed().as_secs_f64()
        );
        for (m, det) in &run.modes {
            let found = det.landmarks.iter().filter(|l| l.is_some()).count();
            let mut dm = det.detect_ms.clone();
            let mut cm = det.convert_ms.clone();
            let p90 = {
                let mut v = det.detect_ms.clone();
                v.sort_by(f64::total_cmp);
                v.get(v.len() * 9 / 10).copied().unwrap_or(f64::NAN)
            };
            let stage = |k: usize| median(&mut det.stages_ms.iter().map(|s| s[k]).collect::<Vec<_>>());
            let (sc, si, sp) = (stage(0), stage(1), stage(2));
            println!(
                "  [{}] landmarks on {found}/{} frames; per frame: conversion median {:.2} ms, detect median {:.2} ms (p90 {:.2}; crop {sc:.2}, inference {si:.2}, post {sp:.2})",
                m.name(),
                det.landmarks.len(),
                median(&mut cm),
                median(&mut dm),
                p90
            );
        }
        // Camera / head position summary from the landmarks.
        if let Some((_, det)) = run.modes.first() {
            let mut v: [Vec<f64>; 6] = Default::default();
            for (f, l) in s.frames.iter().zip(&det.landmarks) {
                if let (Phase::Collect, Some(l)) = (f.phase, l) {
                    v[0].push(f64::from(l.pose.yaw.to_degrees()));
                    v[1].push(f64::from(l.pose.pitch.to_degrees()));
                    v[2].push(f64::from(l.pose.roll.to_degrees()));
                    v[3].push(f64::from(l.pose.eye_span));
                    v[4].push(f64::from(l.rigid.nose_bridge[0]));
                    v[5].push(f64::from(l.rigid.nose_bridge[1]));
                }
            }
            let range = |v: &[f64]| {
                let mut s = v.to_vec();
                s.sort_by(f64::total_cmp);
                let q = |p: f64| s.get(((s.len().max(1) - 1) as f64 * p) as usize).copied().unwrap_or(f64::NAN);
                (q(0.05), q(0.95))
            };
            let (y0, y1) = range(&v[0]);
            let (p0, p1) = range(&v[1]);
            // Per-dot median yaw/pitch spread: head turning toward the dots shows here.
            let mut per_dot: std::collections::BTreeMap<usize, (Vec<f64>, Vec<f64>)> = Default::default();
            for (f, l) in s.frames.iter().zip(&det.landmarks) {
                if let (Phase::Collect, Some((d, _)), Some(l)) = (f.phase, f.dot, l) {
                    let e = per_dot.entry(d).or_default();
                    e.0.push(f64::from(l.pose.yaw.to_degrees()));
                    e.1.push(f64::from(l.pose.pitch.to_degrees()));
                }
            }
            let meds: Vec<(f64, f64)> = per_dot.values_mut().map(|(a, b)| (median(a), median(b))).collect();
            let sd = |v: Vec<f64>| {
                let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
                (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
            };
            println!(
                "  head rotation range (collect frames, p5..p95): yaw {y0:.1}..{y1:.1} deg, pitch {p0:.1}..{p1:.1} deg; SD over dots of the per-dot median: yaw {:.1} deg, pitch {:.1} deg",
                sd(meds.iter().map(|m| m.0).collect()),
                sd(meds.iter().map(|m| m.1).collect())
            );
            let [a, b, c, d, e, f] = &mut v;
            println!(
                "  head (collect frames, medians): yaw {:.1} deg, pitch {:.1} deg, roll {:.1} deg, eye span {:.1} px, nose bridge at ({:.0}, {:.0}) px",
                median(a),
                median(b),
                median(c),
                median(d),
                median(e),
                median(f)
            );
        }
        runs.push(run);
    }

    // Camera-position groups, one label per session (default: all the same).
    let groups: Vec<String> = match arg(&args, "--groups") {
        Some(g) => g.split(',').map(str::to_string).collect(),
        None => auto_groups(&runs),
    };
    println!("camera-position groups: {}", runs.iter().zip(&groups).map(|(r, g)| format!("{} = {g}", short(&r.session.name))).collect::<Vec<_>>().join(", "));
    assert_eq!(groups.len(), runs.len(), "--groups needs one label per session");
    if with_setup {
        setup::study(&runs, &groups);
        if setup_only {
            return;
        }
    }
    let cfg = LandmarkCalibrationConfig::default();
    for mi in 0..modes.len() {
        let mode = modes[mi];
        println!("\n##### mode {} #####", mode.name());
        // 2. Within-run calibration (default configuration).
        let mut cals: Vec<Option<LandmarkCalibration>> = Vec::new();
        let mut passes = Vec::new();
        for run in &runs {
            let det = &run.modes[mi].1;
            let t0 = Instant::now();
            let pass = calibrate(run, det, &cfg);
            let fitted = fit(&pass);
            let secs = t0.elapsed().as_secs_f64();
            match &fitted {
                Ok((_, r)) => {
                    println!("{} fit ({:.2} s incl. nested): {}", run.session.name, secs, fmt_fit(r));
                    let coefs: Vec<String> = r.coefficients.iter().map(|(i, c)| format!("{} [{:+.3}, {:+.3}]", i.name(), c[0], c[1])).collect();
                    println!("    coefficients (screen units per feature unit): {}", coefs.join(", "));
                    let used: usize = r.targets.iter().map(|t| t.samples_used).sum();
                    let rej: usize = r.targets.iter().map(|t| t.samples_rejected).sum();
                    println!("    samples used {used}, rejected {rej}");
                }
                Err(e) => println!("{} fit failed: {e}", run.session.name),
            }
            // Eye diagnostics over the whole run.
            let blinks = pass.outs.iter().filter(|o| o.quality.blink).count();
            let both = pass.outs.iter().filter(|o| o.quality.eye_valid[0] && o.quality.eye_valid[1]).count();
            let one = pass.outs.iter().filter(|o| o.quality.eye_valid[0] != o.quality.eye_valid[1]).count();
            let q = |mut v: Vec<f64>, p: f64| {
                v.sort_by(f64::total_cmp);
                v.get(((v.len().max(1) - 1) as f64 * p) as usize).copied().unwrap_or(f64::NAN)
            };
            let rel: Vec<f64> = pass.outs.iter().filter_map(|o| o.observation.map(|ob| f64::from(0.5 * (ob.quality.eye_openness[0] + ob.quality.eye_openness[1])))).collect();
            let lm: Vec<&FaceLandmarks> = det.landmarks.iter().flatten().collect();
            let ic: Vec<f64> = lm.iter().flat_map(|l| [l.right_eye.iris_confidence, l.left_eye.iris_confidence]).map(f64::from).collect();
            let iv: Vec<f64> = lm.iter().flat_map(|l| [l.right_eye.iris_visible, l.left_eye.iris_visible]).map(f64::from).collect();
            let op: Vec<f64> = lm.iter().flat_map(|l| [l.right_eye.openness, l.left_eye.openness]).map(f64::from).collect();
            println!(
                "    frames: both eyes valid {both}, one eye {one}, blink {blinks} of {}; relative openness p1 {:.2} p5 {:.2} p50 {:.2}; iris confidence p10 {:.2} p50 {:.2}; iris visible p10 {:.2} p50 {:.2}; openness p50 {:.3}",
                pass.outs.len(),
                q(rel.clone(), 0.01),
                q(rel.clone(), 0.05),
                q(rel, 0.5),
                q(ic.clone(), 0.1),
                q(ic, 0.5),
                q(iv.clone(), 0.1),
                q(iv, 0.5),
                q(op, 0.5)
            );
            if dots {
                dot_table(run, &pass);
            }
            cals.push(fitted.ok().map(|(c, _)| c));
            passes.push(pass);
        }

        if verdict_on && mi == 0 {
            let as_posture: Vec<String> = arg(&args, "--as-posture").map(|s| s.split(',').map(str::to_string).collect()).unwrap_or_default();
            verdict::run(&runs, &passes, mi, &groups, &as_posture);
            return;
        }
        if posture_on && mi == 0 {
            let ctx = posture::Ctx { runs: &runs, passes: &passes, mi, groups: &groups, model: &model, device, warp: posture_warp };
            posture::study(&ctx, &posture::variants(&cfg));
            if posture_only {
                return;
            }
        }

        if with_appearance {
            if !pooled_only {
                appearance::study(&runs, &passes, mi, &groups);
            }
            let mut labels: Vec<&String> = groups.iter().collect();
            labels.dedup();
            for g in labels {
                let members: Vec<usize> = (0..runs.len()).filter(|&i| &groups[i] == g).collect();
                appearance::pooled_study(&runs, &passes, mi, &members, mi == 0 || learning_all);
            }
        }

        // 3. Cross-run, pooled and per-model comparison.
        use FeatureSet as F;
        let lenient = LandmarkCalibrationConfig { max_mean_error: f32::INFINITY, ..cfg.clone() };
        // Explicit feature sets are compared under the free head model, which uses them as given.
        let only = |sets: Vec<FeatureSet>| LandmarkCalibrationConfig { feature_sets: sets, posture_model: gaze_landmarks::PostureModel::SHARP, ..lenient.clone() };
        let base = F::EYES | F::OPENNESS;
        let mut models: Vec<(String, LandmarkCalibrationConfig)> = vec![
            ("default selection (with appearance)".into(), lenient.clone()),
            ("previous default (no appearance)".into(), only(vec![base | F::HEAD_ROTATION, base])),
            ("ridge eyes+openness+appearance".into(), only(vec![base | F::APPEARANCE])),
        ];
        if investigate {
            for set in [
                F::EYES,
                F::GEOMETRIC,
                F::GEOMETRIC | F::EYE_GAIN,
                F::GEOMETRIC | F::OPENNESS,
                F::GEOMETRIC | F::EYE_GAIN | F::OPENNESS,
                F::EYES | F::OPENNESS,
                F::EYES_SPLIT | F::OPENNESS,
                F::EYES | F::UPPER_LID,
                F::EYES | F::UPPER_LID | F::LOWER_LID,
                F::EYES | F::IRIS_VISIBLE,
                F::EYES | F::OPENNESS | F::HEAD_POSITION,
                F::EYES | F::OPENNESS | F::HEAD_ROTATION | F::HEAD_POSITION,
                F::GEOMETRIC | F::UPPER_LID,
                F::GEOMETRIC | F::HEAD_ROTATION,
            ] {
                models.push((format!("ridge {}", set.name()), only(vec![set])));
            }
            models.push(("eyes+openness+head-rotation, no sign check".into(), LandmarkCalibrationConfig { head_sign_check: false, ..only(vec![F::EYES | F::OPENNESS | F::HEAD_ROTATION]) }));
        }
        println!("model comparison (errors in screen units; cross = fit on one run, predict another's collect frames, every filtered estimate; cover = fraction inside the 2-sigma ellipse; LORO = pooled fit on all other runs):");
        println!("  {:<44} | nested within-run per run      | same-camera cross: mean  x     y     cover used | other-camera cross | pooled LORO: mean  x     y     cover", "model");
        let mut detail = Vec::new();
        for (name, mcfg) in &models {
            let cals: Vec<Option<(LandmarkCalibration, LandmarkCalibrationReport)>> =
                runs.iter().zip(&passes).map(|(run, pass)| pass.builder.as_ref().and_then(|_| rebuild(mcfg, pass, run).fit().ok())).collect();
            let nested: Vec<String> = cals.iter().map(|c| c.as_ref().map_or("  -  ".into(), |(_, r)| format!("{:.3}", r.nested_mean_error.unwrap_or(f32::NAN)))).collect();
            let only_cals: Vec<Option<LandmarkCalibration>> = cals.iter().map(|c| c.as_ref().map(|(c, _)| c.clone())).collect();
            let mut same = Vec::new();
            let mut other = Vec::new();
            let mut pairs = Vec::new();
            for (a, cal) in only_cals.iter().enumerate() {
                let Some(cal) = cal else { continue };
                for (b, run) in runs.iter().enumerate() {
                    if a == b {
                        continue;
                    }
                    let p = predict(run, &run.modes[mi].1, cal, true);
                    let e = evaluate(run, &p, 0.0);
                    let g = evaluate(run, &p, MIN_CONFIDENCE);
                    pairs.push((a, b, e, g));
                    if groups[a] == groups[b] { same.push((e, g)) } else { other.push(e) }
                }
            }
            // Pooled: fit on every other run of the same camera group, predict the held-out one;
            // learning curve: n of those runs (every cyclic choice), predict the held-out one.
            let mut loro = Vec::new();
            let mut curve: Vec<(usize, Vec<Eval>, Vec<f32>)> = Vec::new();
            for held in 0..runs.len() {
                let train: Vec<usize> = (0..runs.len()).filter(|&k| k != held && groups[k] == groups[held] && passes[k].builder.is_some()).collect();
                if train.is_empty() {
                    continue;
                }
                if let Ok((cal, _)) = pooled(&runs, &passes, &train, mcfg).fit() {
                    loro.push(evaluate(&runs[held], &predict(&runs[held], &runs[held].modes[mi].1, &cal, true), 0.0));
                }
                if curves {
                    for n in 1..=train.len() {
                        let starts = if n == train.len() { 1 } else { train.len() };
                        for s0 in 0..starts {
                            let set: Vec<usize> = (0..n).map(|j| train[(s0 + j) % train.len()]).collect();
                            let t0 = Instant::now();
                            if let Ok((cal, _)) = pooled(&runs, &passes, &set, mcfg).fit() {
                                let secs = t0.elapsed().as_secs_f32();
                                let e = evaluate(&runs[held], &predict(&runs[held], &runs[held].modes[mi].1, &cal, true), 0.0);
                                match curve.iter_mut().find(|c| c.0 == n) {
                                    Some(c) => {
                                        c.1.push(e);
                                        c.2.push(secs);
                                    }
                                    None => curve.push((n, vec![e], vec![secs])),
                                }
                            }
                        }
                    }
                }
            }
            let avg = |v: &[Eval], f: &dyn Fn(&Eval) -> f64| if v.is_empty() { f64::NAN } else { v.iter().map(f).sum::<f64>() / v.len() as f64 };
            let s: Vec<Eval> = same.iter().map(|p| p.0).collect();
            let used = if same.is_empty() { f64::NAN } else { same.iter().map(|p| p.1.used as f64 / p.1.collect.max(1) as f64).sum::<f64>() / same.len() as f64 };
            println!(
                "  {:<44} | {} | {:.3} {:.3} {:.3} {:.2}  {:>3.0}% | {:.3}              | {:.3} {:.3} {:.3} {:.2}",
                name,
                nested.join(" "),
                avg(&s, &|e| e.mean),
                avg(&s, &|e| e.rms[0]),
                avg(&s, &|e| e.rms[1]),
                avg(&s, &|e| e.coverage2),
                100.0 * used,
                avg(&other, &|e| e.mean),
                avg(&loro, &|e| e.mean),
                avg(&loro, &|e| e.rms[0]),
                avg(&loro, &|e| e.rms[1]),
                avg(&loro, &|e| e.coverage2)
            );
            if !loro.is_empty() {
                println!(
                    "  {:<44}   LORO per held-out run: {}",
                    "",
                    loro.iter().map(|e| format!("{:.3}/{:.3}/{:.3} c{:.2} travel {:.3}", e.mean, e.rms[0], e.rms[1], e.coverage2, e.travel_dist_median)).collect::<Vec<_>>().join(" | ")
                );
            }
            curve.sort_by_key(|c| c.0);
            if !curve.is_empty() {
                let pts: Vec<String> = curve
                    .iter()
                    .map(|(n, e, s)| {
                        let mut s = s.clone();
                        s.sort_by(f32::total_cmp);
                        format!("{n} run{}: {:.3} (x {:.3}, y {:.3}, c{:.2}, fit {:.2} s)", if *n == 1 { "" } else { "s" }, avg(e, &|e| e.mean), avg(e, &|e| e.rms[0]), avg(e, &|e| e.rms[1]), avg(e, &|e| e.coverage2), s[s.len() / 2])
                    })
                    .collect();
                println!("  {:<44}   learning curve (held-out run, n calibration runs of its group): {}", "", pts.join(" | "));
            }
            if detail.len() < 7 {
                detail.push((name.clone(), pairs, cals));
            }
        }
        for (name, pairs, cals) in &detail {
            println!("  pairs for {name}:");
            for (a, b, e, g) in pairs {
                println!(
                    "    {} -> {} {:<6} all: mean {:.3} rms x {:.3} y {:.3} bias x {:.3} y {:.3} cover {:.2} | conf>={MIN_CONFIDENCE}: used {:>3}/{} mean {:.3} | extrap {:.1} conf {:.2} | travel {:.3} jitter {:.4}",
                    short(&runs[*a].session.name),
                    short(&runs[*b].session.name),
                    if groups[*a] == groups[*b] { "" } else { "(cam!)" },
                    e.mean,
                    e.rms[0],
                    e.rms[1],
                    e.bias_rms[0],
                    e.bias_rms[1],
                    e.coverage2,
                    g.used,
                    g.collect,
                    g.mean,
                    e.extrap,
                    e.conf,
                    e.travel_dist_median,
                    e.jitter
                );
            }
            for (k, c) in cals.iter().enumerate() {
                if let Some((_, r)) = c {
                    let coefs: Vec<String> = r.coefficients.iter().map(|(i, c)| format!("{} [{:+.2}, {:+.2}]", i.name(), c[0], c[1])).collect();
                    println!("    fit {}: {} | {}", short(&runs[k].session.name), fmt_fit(r), coefs.join(", "));
                }
            }
        }
        // Landmark stability per run in this mode (collect frames).
        for run in &runs {
            let det = &run.modes[mi].1;
            let mut by_dot: BTreeMap<usize, Vec<&FaceLandmarks>> = BTreeMap::new();
            for (f, l) in run.session.frames.iter().zip(&det.landmarks) {
                if let (Phase::Collect, Some((i, _)), Some(l)) = (f.phase, f.dot, l) {
                    by_dot.entry(i).or_default().push(l);
                }
            }
            let mut sd = [0.0f64; 4];
            let mut conf = (0.0f64, 0usize);
            let mut corner_jit = Vec::new();
            let mut ndots = 0.0f64;
            for ls in by_dot.values() {
                if ls.len() < 3 {
                    continue;
                }
                ndots += 1.0;
                for (k, e) in [|l: &FaceLandmarks| l.right_eye, |l: &FaceLandmarks| l.left_eye].iter().enumerate() {
                    for axis in 0..2 {
                        let v: Vec<f64> = ls.iter().map(|l| f64::from(e(l).iris_offset()[axis])).collect();
                        let m = v.iter().sum::<f64>() / v.len() as f64;
                        sd[k * 2 + axis] += v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64;
                    }
                }
                for l in ls {
                    conf.0 += f64::from(l.right_eye.iris_confidence + l.left_eye.iris_confidence) / 2.0;
                    conf.1 += 1;
                }
                for w in ls.windows(2) {
                    // Corner-midpoint jitter relative to the nose bridge (head motion removed).
                    let rel = |l: &FaceLandmarks| {
                        let e = &l.right_eye;
                        [0.5 * (e.outer_corner[0] + e.inner_corner[0]) - l.rigid.nose_bridge[0], 0.5 * (e.outer_corner[1] + e.inner_corner[1]) - l.rigid.nose_bridge[1]]
                    };
                    let (a, b) = (rel(w[0]), rel(w[1]));
                    corner_jit.push(f64::from((a[0] - b[0]).hypot(a[1] - b[1])));
                }
            }
            let s = sd.map(|v| (v / ndots.max(1.0)).sqrt());
            println!(
                "  [{}] {} stability: within-dot SD of iris offset (eye widths) R h {:.4} v {:.4}, L h {:.4} v {:.4}; mean iris confidence {:.3}; eye-corner jitter vs nose bridge median {:.3} px/frame",
                mode.name(),
                run.session.name,
                s[0],
                s[1],
                s[2],
                s[3],
                conf.0 / conf.1.max(1) as f64,
                median(&mut corner_jit)
            );
        }
    }
}

/// Per-dot means of the features over collect frames, and their correlation with the target
/// across dots (which cues carry the gaze in this recording).
fn dot_table(run: &Run, pass: &CalPass) {
    const NAMES: [&str; 12] = ["h", "v", "open", "upper", "lower", "visible", "yaw deg", "pitch deg", "roll deg", "head x", "head y", "log scale"];
    let mut by_dot: BTreeMap<usize, ([f32; 2], Vec<[f64; 12]>)> = BTreeMap::new();
    for (f, o) in run.session.frames.iter().zip(&pass.outs) {
        let (Phase::Collect, Some((i, t)), Some(ob)) = (f.phase, f.dot, o.observation.as_ref()) else { continue };
        let fe = &ob.features;
        let e: Vec<&gaze_landmarks::EyeFeatures> = fe.eyes.iter().filter(|e| e.valid).collect();
        if e.is_empty() {
            continue;
        }
        let m = |g: &dyn Fn(&gaze_landmarks::EyeFeatures) -> f32| f64::from(e.iter().map(|x| g(x)).sum::<f32>() / e.len() as f32);
        let row = [
            m(&|x| x.iris[0]),
            m(&|x| x.iris[1]),
            m(&|x| x.openness),
            m(&|x| x.upper_lid),
            m(&|x| x.lower_lid),
            m(&|x| x.iris_visible),
            f64::from(fe.yaw.to_degrees()),
            f64::from(fe.pitch.to_degrees()),
            f64::from(fe.roll.to_degrees()),
            f64::from(fe.head_position[0]),
            f64::from(fe.head_position[1]),
            f64::from(fe.log_scale),
        ];
        by_dot.entry(i).or_insert((t, Vec::new())).1.push(row);
    }
    println!("    per-dot feature means (valid eyes averaged), {}:", run.session.name);
    println!("      dot  tx    ty    n  | {}", NAMES.map(|s| format!("{s:>9}")).join(" "));
    let mut means = Vec::new();
    for (i, (t, rows)) in &by_dot {
        let mean: [f64; 12] = std::array::from_fn(|k| rows.iter().map(|r| r[k]).sum::<f64>() / rows.len() as f64);
        println!("      {i:>3}  {:.2}  {:.2}  {:>2} | {}", t[0], t[1], rows.len(), mean.map(|v| format!("{v:>9.4}")).join(" "));
        means.push((*t, mean));
    }
    let corr = |a: &[f64], b: &[f64]| {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
        let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
        cov / (va * vb).sqrt()
    };
    for axis in 0..2 {
        let t: Vec<f64> = means.iter().map(|m| f64::from(m.0[axis])).collect();
        let cs: Vec<String> = (0..12).map(|k| format!("{:>9.2}", corr(&t, &means.iter().map(|m| m.1[k]).collect::<Vec<_>>()))).collect();
        println!("      corr with t{}         | {}", ["x", "y"][axis], cs.join(" "));
    }
}

fn short(name: &str) -> &str {
    &name[name.len().saturating_sub(15)..]
}

/// One builder over several runs' collect frames, as the app accumulates runs
/// (`begin_run` with each run's reference; dots at the same position are one cross-validation
/// target, held out of every run at once).
fn pooled(runs: &[Run], passes: &[CalPass], train: &[usize], cfg: &LandmarkCalibrationConfig) -> LandmarkCalibrationBuilder {
    let r = *passes[train[0]].builder.as_ref().expect("checked").reference();
    let mut nb = LandmarkCalibrationBuilder::new(r, cfg.clone());
    for (n, &k) in train.iter().enumerate() {
        let Some(rk) = passes[k].builder.as_ref().map(|b| *b.reference()) else { continue };
        if n > 0 {
            nb.begin_run(rk);
        }
        for (f, o) in runs[k].session.frames.iter().zip(&passes[k].outs) {
            if f.phase == Phase::Collect
                && let (Some((_, pos)), Some(obs)) = (f.dot, o.observation.as_ref())
                && obs.reference_id == rk.id
            {
                let _ = nb.add_sample(pos, obs);
            }
        }
    }
    nb
}

/// The builder from a calibration pass, re-created with another configuration (same samples).
fn rebuild(cfg: &LandmarkCalibrationConfig, pass: &CalPass, run: &Run) -> LandmarkCalibrationBuilder {
    let r = *pass.builder.as_ref().expect("checked").reference();
    let mut nb = LandmarkCalibrationBuilder::new(r, cfg.clone());
    let mut have_ref = false;
    for (f, o) in run.session.frames.iter().zip(&pass.outs) {
        if o.new_reference.is_some() {
            have_ref = true;
        }
        if have_ref
            && f.phase == Phase::Collect
            && let (Some((_, pos)), Some(obs)) = (f.dot, o.observation.as_ref())
        {
            let _ = nb.add_sample(pos, obs);
        }
    }
    nb
}
