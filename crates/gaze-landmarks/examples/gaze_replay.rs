//! End-to-end replay of the landmark gaze path over recorded calibration runs:
//! detector → [`GazeEstimator`] (the code inside `LandmarkGazeTracker::process`) → builder →
//! fit → report → predict, within each run and across runs.
//!
//! ```text
//! gaze_replay <session dir>... [--model PATH] [--device cpu|gpu] [--modes gray,rgb,grayx]
//!             [--out DIR] [--max-frames N] [--groups A,A,B,..] [--investigate] [--png]
//! ```
//!
//! `--groups` labels each session with its camera position; cross-run summaries only pair
//! sessions with the same label. `--investigate` scores single feature sets.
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
//! Colour modes: `gray` = luma as the app passes it (R = G = B = Y code values); `rgb` = BT.601
//! limited-range Y'CbCr → RGB (chroma upsampled by replication); `grayx` = the same luma
//! range-expanded like the RGB path (separates the range effect from the colour effect).
//!
//! The recordings are webcam images of the user: PNGs go to the scratch directory only.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gaze_landmarks::{
    DetectorOptions, DevicePreference, FaceLandmarks, FeatureSet, Frame, GazeEstimator, LandmarkCalibration, LandmarkCalibrationBuilder,
    LandmarkCalibrationConfig, LandmarkCalibrationReport, LandmarkDetector, LandmarkFrameOutput, LandmarkTrackerConfig,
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

/// BT.601 limited range Y'CbCr → RGB, chroma replicated over 2x2 luma pixels.
fn yuv_to_rgb(y: &GrayImage, u: &GrayImage, v: &GrayImage, out: &mut Vec<u8>) -> bool {
    let (w, h) = (y.width as usize, y.height as usize);
    let (cw, ch) = (u.width as usize, u.height as usize);
    if cw * 2 < w || ch * 2 < h || v.width != u.width || v.height != u.height {
        return false;
    }
    out.resize(w * h * 3, 0);
    let clamp = |x: f32| x.round().clamp(0.0, 255.0) as u8;
    for j in 0..h {
        for i in 0..w {
            let yy = 1.164 * (f32::from(y.data[j * w + i]) - 16.0);
            let c = (j / 2) * cw + i / 2;
            let (cb, cr) = (f32::from(u.data[c]) - 128.0, f32::from(v.data[c]) - 128.0);
            let k = (j * w + i) * 3;
            out[k] = clamp(yy + 1.596 * cr);
            out[k + 1] = clamp(yy - 0.392 * cb - 0.813 * cr);
            out[k + 2] = clamp(yy + 2.017 * cb);
        }
    }
    true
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
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Gray => "gray",
            Self::Rgb => "rgb",
            Self::GrayX => "grayx",
        }
    }
}

struct Detected {
    landmarks: Vec<Option<FaceLandmarks>>,
    faces: Vec<Option<FaceBox>>,
    /// Per frame: colour conversion and detect, ms.
    convert_ms: Vec<f64>,
    detect_ms: Vec<f64>,
}

struct Run {
    session: Session,
    frame_size: [u32; 2],
    modes: Vec<(Mode, Detected)>,
}

fn nearest_box(boxes: &[(f64, FaceBox)], t: f64) -> Option<FaceBox> {
    boxes.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs())).filter(|(bt, _)| (bt - t).abs() <= 0.5).map(|&(_, b)| b)
}

fn detect_run(session: Session, modes: &[Mode], model: &Path, device: DevicePreference, png_dir: Option<&Path>) -> Run {
    let mut dets: Vec<(Mode, LandmarkDetector, Detected)> = modes
        .iter()
        .map(|&m| {
            let d = LandmarkDetector::with_options(model, DetectorOptions { device, ..DetectorOptions::default() }).expect("load model");
            (m, d, Detected { landmarks: Vec::new(), faces: Vec::new(), convert_ms: Vec::new(), detect_ms: Vec::new() })
        })
        .collect();
    let mut rgb = Vec::new();
    let mut gx = GrayImage::default();
    let mut frame_size = [0, 0];
    let mut wrote_png = false;
    for f in &session.frames {
        let luma = match read_pgm(&f.file) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("{e}");
                for (_, _, r) in &mut dets {
                    r.landmarks.push(None);
                    r.faces.push(None);
                    r.convert_ms.push(0.0);
                    r.detect_ms.push(0.0);
                }
                continue;
            }
        };
        frame_size = [luma.width, luma.height];
        if !wrote_png
            && f.phase == Phase::Collect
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
            let _ = write_png(&dir.join(format!("{}-first-collect.png", session.name)), w, h, &small);
            wrote_png = true;
        }
        let chroma = f.chroma.as_ref().and_then(|(u, v)| Some((read_pgm(u).ok()?, read_pgm(v).ok()?)));
        for (mode, det, r) in &mut dets {
            let face = f.face.or_else(|| if det.is_tracking() { None } else { nearest_box(&session.boxes, f.t) });
            let t0 = Instant::now();
            let frame = match mode {
                Mode::Gray => Some(Frame::Gray(&luma)),
                Mode::Rgb => chroma.as_ref().filter(|(u, v)| yuv_to_rgb(&luma, u, v, &mut rgb)).map(|_| Frame::Rgb { width: luma.width, height: luma.height, data: &rgb }),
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
            r.landmarks.push(lm);
            r.faces.push(face);
        }
    }
    Run { session, frame_size, modes: dets.into_iter().map(|(m, _, r)| (m, r)).collect() }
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
        let out = g.step(det.landmarks[k].as_ref(), run.frame_size, det.faces[k], f.t);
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
    let outs: Vec<LandmarkFrameOutput> = run.session.frames.iter().enumerate().map(|(k, f)| g.step(det.landmarks[k].as_ref(), run.frame_size, det.faces[k], f.t)).collect();
    let ex = outs.iter().map(|o| o.observation.and_then(|ob| cal.predict(&ob.features)).map_or(f64::NAN, |p| p.extrapolation)).collect();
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
            i += if matches!(args[i].as_str(), "--investigate" | "--png" | "--dots") { 1 } else { 2 };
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
            _ => None,
        })
        .collect();
    let max_frames: usize = arg(&args, "--max-frames").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let out_dir = PathBuf::from(arg(&args, "--out").unwrap_or_else(|| DEFAULT_OUT.into()));
    let png = args.iter().any(|a| a == "--png");
    let investigate = args.iter().any(|a| a == "--investigate");
    let dots = args.iter().any(|a| a == "--dots");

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
        let run = detect_run(s, &modes, &model, device, png.then_some(out_dir.as_path()));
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
            println!(
                "  [{}] landmarks on {found}/{} frames; per frame: conversion median {:.2} ms, detect median {:.2} ms (p90 {:.2})",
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
        None => vec![String::new(); runs.len()],
    };
    assert_eq!(groups.len(), runs.len(), "--groups needs one label per session");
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

        // 3. Cross-run, pooled and per-model comparison.
        use FeatureSet as F;
        let lenient = LandmarkCalibrationConfig { max_mean_error: f32::INFINITY, ..cfg.clone() };
        let only = |sets: Vec<FeatureSet>| LandmarkCalibrationConfig { feature_sets: sets, ..lenient.clone() };
        let mut models: Vec<(String, LandmarkCalibrationConfig)> = vec![
            ("default selection".into(), lenient.clone()),
            ("ridge eyes".into(), only(vec![F::EYES])),
            ("ridge eyes+openness+head-rotation".into(), only(vec![F::EYES | F::OPENNESS | F::HEAD_ROTATION])),
            ("geometric".into(), only(vec![F::GEOMETRIC])),
            ("geometric+eye-gain".into(), only(vec![F::GEOMETRIC | F::EYE_GAIN])),
            ("geometric+openness".into(), only(vec![F::GEOMETRIC | F::OPENNESS])),
            ("geometric+eye-gain+openness".into(), only(vec![F::GEOMETRIC | F::EYE_GAIN | F::OPENNESS])),
        ];
        if investigate {
            for set in [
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
            // Pooled: fit on every other run, predict the held-out one.
            let mut loro = Vec::new();
            for held in 0..runs.len() {
                let train: Vec<usize> = (0..runs.len()).filter(|&k| k != held && passes[k].builder.is_some()).collect();
                if train.is_empty() {
                    continue;
                }
                if let Ok((cal, _)) = pooled(&runs, &passes, &train, mcfg).fit() {
                    loro.push(evaluate(&runs[held], &predict(&runs[held], &runs[held].modes[mi].1, &cal, true), 0.0));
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

/// One builder over several runs' collect frames (dots at the same position are one dot, so
/// leave-one-dot-out holds it out of every run).
fn pooled(runs: &[Run], passes: &[CalPass], train: &[usize], cfg: &LandmarkCalibrationConfig) -> LandmarkCalibrationBuilder {
    let r = *passes[train[0]].builder.as_ref().expect("checked").reference();
    let mut nb = LandmarkCalibrationBuilder::new(r, cfg.clone());
    for &k in train {
        for (f, o) in runs[k].session.frames.iter().zip(&passes[k].outs) {
            if f.phase == Phase::Collect
                && let (Some((_, pos)), Some(obs)) = (f.dot, o.observation.as_ref())
                && obs.reference_id != 0
            {
                let mut obs = *obs;
                obs.reference_id = r.id;
                let _ = nb.add_sample(pos, &obs);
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
