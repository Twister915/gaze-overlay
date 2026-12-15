//! Runs the landmark detector over a recorded session and reports what it sees.
//!
//! ```text
//! landmarks_replay <session dir> [--model PATH] [--device cpu|gpu] [--cpu-threads N]
//!                  [--out DIR] [--images all|some|none] [--bench N]
//! ```
//!
//! * Face boxes come from the nearest CSV row that has one (within 0.5 s); between them the
//!   detector tracks from its own landmarks.
//! * Writes annotated PNGs (dependency-free encoder, stored deflate blocks) to `--out`:
//!   `<frame>.png` (face crop with mesh, eye outlines, iris circles) and `eyes_montage.png`
//!   (both eyes of every calibration frame, one row per dot).
//! * Prints stability (within-dot scatter of the iris relative to the eye corners), signal
//!   (per-dot means against the target) and a leave-one-dot-out least-squares fit, plus timing.
//! * `--bench N`: also times N steady-state tracking calls on one frame.
//!
//! The recordings are webcam images of the user: output stays in the scratch directory.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use gaze_landmarks::{DetectorOptions, DevicePreference, EyeLandmarks, FaceLandmarks, LandmarkDetector, mesh};
use gaze_types::{FaceBox, GrayImage};

const DEFAULT_OUT: &str = r"target\landmarks-replay";

// ---------------------------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Row {
    t: f64,
    seq: i64,
    target: Option<(usize, f32, f32)>,
    face: Option<FaceBox>,
    frame_file: Option<String>,
}

fn read_csv(path: &Path) -> Result<Vec<Row>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().ok_or("empty csv")?.split(',').collect();
    let col = |name: &str| header.iter().position(|h| h.trim() == name).ok_or(format!("no column {name}"));
    let (ct, cs, cti, ctx, cty) = (col("t")?, col("sequence")?, col("target_index")?, col("target_x")?, col("target_y")?);
    let (cfx, cfy, cfw, cfh, cff) = (col("face_x")?, col("face_y")?, col("face_w")?, col("face_h")?, col("frame_file")?);
    let mut rows = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        let get = |i: usize| f.get(i).map(|s| s.trim()).filter(|s| !s.is_empty());
        let num = |i: usize| get(i).and_then(|s| s.parse::<f64>().ok());
        let Some(t) = num(ct) else { continue };
        let target = match (num(cti), num(ctx), num(cty)) {
            (Some(i), Some(x), Some(y)) => Some((i as usize, x as f32, y as f32)),
            _ => None,
        };
        let face = match (num(cfx), num(cfy), num(cfw), num(cfh)) {
            (Some(x), Some(y), Some(w), Some(h)) => Some(FaceBox { x: x as f32, y: y as f32, w: w as f32, h: h as f32 }),
            _ => None,
        };
        rows.push(Row {
            t,
            seq: num(cs).unwrap_or(-1.0) as i64,
            target,
            face,
            frame_file: get(cff).map(str::to_string),
        });
    }
    Ok(rows)
}

fn read_pgm(path: &Path) -> Result<GrayImage, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut pos = 0;
    let mut token = || -> Result<String, String> {
        loop {
            while pos < b.len() && b[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < b.len() && b[pos] == b'#' {
                while pos < b.len() && b[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            break;
        }
        let s = pos;
        while pos < b.len() && !b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        Ok(String::from_utf8_lossy(&b[s..pos]).into_owned())
    };
    if token()? != "P5" {
        return Err("not a binary PGM".into());
    }
    let w: u32 = token()?.parse().map_err(|_| "bad width")?;
    let h: u32 = token()?.parse().map_err(|_| "bad height")?;
    let maxval: u32 = token()?.parse().map_err(|_| "bad maxval")?;
    if maxval != 255 {
        return Err(format!("maxval {maxval} unsupported"));
    }
    let start = pos + 1;
    let data = b.get(start..start + (w * h) as usize).ok_or("truncated PGM")?.to_vec();
    GrayImage::from_raw(w, h, data).ok_or_else(|| "size mismatch".into())
}

// ---------------------------------------------------------------------------------------------
// PNG output (stored deflate blocks) and drawing
// ---------------------------------------------------------------------------------------------

fn crc32_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for (n, e) in t.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *e = c;
    }
    t
}

fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) -> std::io::Result<()> {
    let table = crc32_table();
    let crc = |data: &[u8]| {
        let mut c = 0xFFFF_FFFFu32;
        for &b in data {
            c = table[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
        }
        c ^ 0xFFFF_FFFF
    };
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for row in rgb.chunks_exact(w * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, c) in chunks.iter().enumerate() {
        z.push(u8::from(i + 1 == chunks.len()));
        let len = c.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(c);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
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
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    std::fs::write(path, out)
}

/// RGB canvas showing an axis-aligned, scaled view of the image.
struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    origin: [f32; 2],
    scale: f32, // image pixels per canvas pixel
}

impl Canvas {
    fn view(img: &GrayImage, center: [f32; 2], span: [f32; 2], w: usize, h: usize) -> Self {
        let scale = (span[0] / w as f32).max(span[1] / h as f32);
        let origin = [center[0] - 0.5 * w as f32 * scale, center[1] - 0.5 * h as f32 * scale];
        let mut rgb = vec![0u8; w * h * 3];
        for j in 0..h {
            for i in 0..w {
                let x = origin[0] + (i as f32 + 0.5) * scale - 0.5;
                let y = origin[1] + (j as f32 + 0.5) * scale - 0.5;
                let v = bilinear(img, x, y) as u8;
                rgb[(j * w + i) * 3..(j * w + i) * 3 + 3].fill(v);
            }
        }
        Self { w, h, rgb, origin, scale }
    }

    fn to_canvas(&self, p: [f32; 2]) -> [f32; 2] {
        [(p[0] + 0.5 - self.origin[0]) / self.scale - 0.5, (p[1] + 0.5 - self.origin[1]) / self.scale - 0.5]
    }

    fn put(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let k = (y as usize * self.w + x as usize) * 3;
            self.rgb[k..k + 3].copy_from_slice(&c);
        }
    }

    fn line(&mut self, a: [f32; 2], b: [f32; 2], c: [u8; 3]) {
        let (a, b) = (self.to_canvas(a), self.to_canvas(b));
        let n = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()).ceil() as i32).max(1);
        for k in 0..=n {
            let t = k as f32 / n as f32;
            self.put((a[0] + (b[0] - a[0]) * t).round() as i32, (a[1] + (b[1] - a[1]) * t).round() as i32, c);
        }
    }

    fn dot(&mut self, p: [f32; 2], r: i32, c: [u8; 3]) {
        let q = self.to_canvas(p);
        let (x, y) = (q[0].round() as i32, q[1].round() as i32);
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.put(x + dx, y + dy, c);
                }
            }
        }
    }

    fn cross(&mut self, p: [f32; 2], len: i32, c: [u8; 3]) {
        let q = self.to_canvas(p);
        let (x, y) = (q[0].round() as i32, q[1].round() as i32);
        for d in -len..=len {
            self.put(x + d, y, c);
            self.put(x, y + d, c);
        }
    }

    fn circle(&mut self, p: [f32; 2], r_img: f32, c: [u8; 3]) {
        let q = self.to_canvas(p);
        let r = r_img / self.scale;
        let n = (r * 8.0).max(16.0) as i32;
        for k in 0..n {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            self.put((q[0] + r * a.cos()).round() as i32, (q[1] + r * a.sin()).round() as i32, c);
        }
    }

    fn blit_into(&self, dst: &mut [u8], dst_w: usize, x0: usize, y0: usize) {
        for j in 0..self.h {
            let d = ((y0 + j) * dst_w + x0) * 3;
            dst[d..d + self.w * 3].copy_from_slice(&self.rgb[j * self.w * 3..(j + 1) * self.w * 3]);
        }
    }
}

fn bilinear(img: &GrayImage, x: f32, y: f32) -> f32 {
    let (w, h) = (img.width as usize, img.height as usize);
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx: usize, yy: usize| img.data[yy * w + xx] as f32;
    let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * fx;
    let bot = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * fx;
    top + (bot - top) * fy
}

const RED: [u8; 3] = [255, 40, 40];
const GREEN: [u8; 3] = [40, 230, 60];
const CYAN: [u8; 3] = [40, 220, 255];
const YELLOW: [u8; 3] = [255, 230, 0];
const MAGENTA: [u8; 3] = [255, 60, 255];
const DIM: [u8; 3] = [120, 120, 255];

fn draw_eye(c: &mut Canvas, e: &EyeLandmarks, detail: bool) {
    let mut contour = vec![e.outer_corner];
    contour.extend(e.upper_lid);
    contour.push(e.inner_corner);
    contour.extend(e.lower_lid.iter().rev());
    contour.push(e.outer_corner);
    for w in contour.windows(2) {
        c.line(w[0], w[1], GREEN);
    }
    c.dot(e.outer_corner, if detail { 2 } else { 1 }, YELLOW);
    c.dot(e.inner_corner, if detail { 2 } else { 1 }, YELLOW);
    let col = if e.iris_confidence >= 0.3 { RED } else { MAGENTA };
    c.circle(e.iris_center, e.iris_radius, col);
    c.cross(e.iris_center, if detail { 4 } else { 2 }, col);
}

fn draw_face(c: &mut Canvas, r: &FaceLandmarks) {
    for p in r.mesh.iter() {
        c.put(c.to_canvas([p[0], p[1]])[0].round() as i32, c.to_canvas([p[0], p[1]])[1].round() as i32, DIM);
    }
    for k in 0..mesh::FACE_OVAL.len() {
        let a = r.mesh[mesh::FACE_OVAL[k]];
        let b = r.mesh[mesh::FACE_OVAL[(k + 1) % mesh::FACE_OVAL.len()]];
        c.line([a[0], a[1]], [b[0], b[1]], CYAN);
    }
    // Crop square.
    let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)].map(|(u, v)| r.roi.crop_to_image(u, v));
    for w in corners.windows(2) {
        c.line(w[0], w[1], [90, 90, 90]);
    }
    draw_eye(c, &r.right_eye, false);
    draw_eye(c, &r.left_eye, false);
    for p in [r.rigid.nose_tip, r.rigid.nose_bridge, r.rigid.forehead, r.rigid.chin, r.rigid.left_cheek, r.rigid.right_cheek] {
        c.dot([p[0], p[1]], 2, CYAN);
    }
}

fn eye_view(img: &GrayImage, e: &EyeLandmarks, w: usize, h: usize) -> Canvas {
    let c = [(e.outer_corner[0] + e.inner_corner[0]) * 0.5, (e.outer_corner[1] + e.inner_corner[1]) * 0.5];
    let width = e.width();
    let mut cv = Canvas::view(img, c, [width * 1.7, width * 1.7 * h as f32 / w as f32], w, h);
    draw_eye(&mut cv, e, true);
    cv
}

// ---------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len().max(1) as f32
}

fn var(v: &[f32]) -> f32 {
    if v.len() < 2 {
        return 0.0;
    }
    let m = mean(v);
    v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / (v.len() - 1) as f32
}

fn corr(a: &[f32], b: &[f32]) -> f32 {
    let (ma, mb) = (mean(a), mean(b));
    let mut sab = 0.0;
    let mut saa = 0.0;
    let mut sbb = 0.0;
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    sab / (saa * sbb).sqrt().max(1e-12)
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Ridge least squares with an unpenalised intercept; features standardised on the training set.
/// Returns a predictor.
fn ridge_fit(x: &[Vec<f64>], y: &[f64], lambda: f64) -> impl Fn(&[f64]) -> f64 + use<> {
    let n = x.len();
    let p = x[0].len();
    let mu: Vec<f64> = (0..p).map(|j| x.iter().map(|r| r[j]).sum::<f64>() / n as f64).collect();
    let sd: Vec<f64> = (0..p)
        .map(|j| (x.iter().map(|r| (r[j] - mu[j]).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-9))
        .collect();
    let ym = y.iter().sum::<f64>() / n as f64;
    // Normal equations on standardised, centred data.
    let mut a = vec![vec![0.0; p + 1]; p];
    for (r, &yy) in x.iter().zip(y) {
        let z: Vec<f64> = (0..p).map(|j| (r[j] - mu[j]) / sd[j]).collect();
        for i in 0..p {
            for j in 0..p {
                a[i][j] += z[i] * z[j];
            }
            a[i][p] += z[i] * (yy - ym);
        }
    }
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += lambda * n as f64;
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..p {
        let piv = (col..p).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, piv);
        let d = a[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for v in &mut a[col][col..=p] {
            *v /= d;
        }
        for i in 0..p {
            if i != col {
                let f = a[i][col];
                for k in col..=p {
                    a[i][k] -= f * a[col][k];
                }
            }
        }
    }
    let beta: Vec<f64> = (0..p).map(|i| a[i][p]).collect();
    move |r: &[f64]| ym + (0..p).map(|j| beta[j] * (r[j] - mu[j]) / sd[j]).sum::<f64>()
}

// ---------------------------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    file: String,
    seq: i64,
    target: Option<(usize, f32, f32)>,
    res: Box<FaceLandmarks>,
    face_box_rect_ratio: Option<[f32; 3]>,
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(session) = args.get(1).filter(|a| !a.starts_with("--")) else {
        eprintln!("usage: landmarks_replay <session dir> [--model PATH] [--device cpu|gpu] [--cpu-threads N] [--out DIR] [--images all|some|none] [--bench N]");
        std::process::exit(2);
    };
    let session = PathBuf::from(session);
    let model = arg(&args, "--model").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(gaze_landmarks::DEFAULT_MODEL_PATH)
    });
    let device = match arg(&args, "--device").as_deref() {
        Some("gpu") => DevicePreference::Gpu,
        Some("cpu") | None => DevicePreference::Cpu,
        Some(o) => {
            eprintln!("unknown device {o}");
            std::process::exit(2);
        }
    };
    let cpu_threads: u32 = arg(&args, "--cpu-threads").and_then(|s| s.parse().ok()).unwrap_or(1);
    let images = arg(&args, "--images").unwrap_or_else(|| "some".into());
    let bench: usize = arg(&args, "--bench").and_then(|s| s.parse().ok()).unwrap_or(0);
    let name = session.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let out = PathBuf::from(arg(&args, "--out").unwrap_or_else(|| DEFAULT_OUT.into())).join(&name);
    if images != "none" {
        std::fs::create_dir_all(&out).expect("create output dir");
    }

    let rows = read_csv(&session.join("frames.csv")).unwrap_or_else(|e| panic!("{e}"));
    let boxes: Vec<(f64, FaceBox)> = rows.iter().filter_map(|r| r.face.map(|f| (r.t, f))).collect();
    let nearest_box = |t: f64| {
        boxes
            .iter()
            .min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs()))
            .filter(|(bt, _)| (bt - t).abs() <= 0.5)
            .map(|&(_, b)| b)
    };

    let options = DetectorOptions { device, cpu_threads, ..DetectorOptions::default() };
    let t_load = Instant::now();
    let mut det = match LandmarkDetector::with_options(&model, options) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("cannot create the detector: {e}");
            std::process::exit(1);
        }
    };
    println!("session {name}: model loaded on {:?} in {:?} (cpu_threads {cpu_threads})", det.device(), t_load.elapsed());

    let mut samples: Vec<Sample> = Vec::new();
    let mut times: Vec<(Duration, Duration, Duration, u32)> = Vec::new();
    let mut misses = Vec::new();
    let mut first = true;
    let mut last_img = None;
    for r in rows.iter().filter(|r| r.frame_file.is_some()) {
        let file = r.frame_file.clone().unwrap();
        let img = match read_pgm(&session.join(&file)) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("{file}: {e}");
                continue;
            }
        };
        let fb = nearest_box(r.t);
        let t0 = Instant::now();
        let res = det.detect(&img, fb).unwrap_or_else(|e| panic!("{file}: {e}")).cloned();
        let total = t0.elapsed();
        let st = det.last_timing();
        if !first {
            times.push((total, st.crop, st.inference, st.passes));
        }
        first = false;
        match res {
            None => {
                misses.push((file.clone(), det.last_presence(), fb.is_some()));
                if images != "none" {
                    // Whole frame at half size, with the face box, to see why.
                    let mut cv = Canvas::view(&img, [639.5, 359.5], [1280.0, 720.0], 640, 360);
                    if let Some(b) = fb {
                        let c = [[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h], [b.x, b.y]];
                        for w in c.windows(2) {
                            cv.line(w[0], w[1], YELLOW);
                        }
                    }
                    let _ = write_png(&out.join(format!("{}-MISSED.png", file.trim_end_matches(".pgm"))), 640, 360, &cv.rgb);
                }
            }
            Some(res) => {
                let ratio = fb.and_then(|b| {
                    let m = &res.mesh;
                    let roi = gaze_landmarks::rect_from_points(
                        m.iter().map(|q| [q[0], q[1]]),
                        [m[mesh::RIGHT_EYE.outer][0], m[mesh::RIGHT_EYE.outer][1]],
                        [m[mesh::LEFT_EYE.outer][0], m[mesh::LEFT_EYE.outer][1]],
                        1.5,
                    )?;
                    let bc = [b.x + b.w * 0.5 - 0.5, b.y + b.h * 0.5 - 0.5];
                    Some([roi.size / b.w.max(b.h), (roi.cx - bc[0]) / b.w, (roi.cy - bc[1]) / b.h])
                });
                samples.push(Sample { file: file.clone(), seq: r.seq, target: r.target, res: Box::new(res), face_box_rect_ratio: ratio });
            }
        }
        last_img = Some((img, fb));
    }
    println!(
        "frames: {} detected, {} missed {:?}",
        samples.len(),
        misses.len(),
        misses.iter().take(8).collect::<Vec<_>>()
    );

    // Timing.
    if !times.is_empty() {
        let mut tot: Vec<f64> = times.iter().map(|t| t.0.as_secs_f64() * 1e3).collect();
        let mut crop: Vec<f64> = times.iter().map(|t| t.1.as_secs_f64() * 1e3 / t.3.max(1) as f64).collect();
        let mut inf: Vec<f64> = times.iter().map(|t| t.2.as_secs_f64() * 1e3 / t.3.max(1) as f64).collect();
        let single: Vec<f64> = times.iter().filter(|t| t.3 == 1).map(|t| t.0.as_secs_f64() * 1e3).collect();
        let mut single = single;
        println!(
            "timing per frame (ms): total median {:.2} p90 {:.2} max {:.2}; single-pass frames median {:.2} (n={}); per pass: crop {:.2}, inference {:.2}; passes histogram {:?}",
            percentile(&mut tot, 0.5),
            percentile(&mut tot, 0.9),
            percentile(&mut tot, 1.0),
            percentile(&mut single, 0.5),
            single.len(),
            percentile(&mut crop, 0.5),
            percentile(&mut inf, 0.5),
            times.iter().fold(BTreeMap::new(), |mut m, t| {
                *m.entry(t.3).or_insert(0) += 1;
                m
            })
        );
    }
    if bench > 0
        && let Some((img, fb)) = &last_img
    {
        let _ = det.detect(img, *fb);
        let mut v = Vec::new();
        let mut vi = Vec::new();
        let mut vc = Vec::new();
        let mut vp = Vec::new();
        for _ in 0..bench {
            let t0 = Instant::now();
            let _ = det.detect(img, *fb).expect("bench detect");
            v.push(t0.elapsed().as_secs_f64() * 1e3);
            let st = det.last_timing();
            vi.push(st.inference.as_secs_f64() * 1e3);
            vc.push(st.crop.as_secs_f64() * 1e3);
            vp.push(st.post.as_secs_f64() * 1e3);
        }
        println!(
            "bench {bench} tracking calls on one frame (ms): total median {:.3} p90 {:.3} p99 {:.3}; crop {:.3}, inference {:.3}, post (decode+iris+pose) {:.3}",
            percentile(&mut v, 0.5),
            percentile(&mut v, 0.9),
            percentile(&mut v, 0.99),
            percentile(&mut vc, 0.5),
            percentile(&mut vi, 0.5),
            percentile(&mut vp, 0.5)
        );
    }

    // Face box â†’ crop geometry (to set DetectorOptions::face_box_*).
    let ratios: Vec<[f32; 3]> = samples.iter().filter_map(|s| s.face_box_rect_ratio).collect();
    if !ratios.is_empty() {
        let med = |k: usize| {
            let mut v: Vec<f64> = ratios.iter().map(|r| r[k] as f64).collect();
            percentile(&mut v, 0.5)
        };
        println!(
            "landmark crop vs face box (n={}): size/max(w,h) median {:.3}, centre dx/w {:.3}, dy/h {:.3}",
            ratios.len(),
            med(0),
            med(1),
            med(2)
        );
    }

    // Per-frame dump.
    let mut csv = String::from(
        "file,seq,target,tx,ty,presence,source,yaw,pitch,roll,eye_span,r_w,r_off_x,r_off_y,r_open,r_conf,l_w,l_off_x,l_off_y,l_open,l_conf,nose_x,nose_y\n",
    );
    for s in &samples {
        let r = &s.res;
        let (ti, tx, ty) = s.target.map_or((String::new(), String::new(), String::new()), |(i, x, y)| (i.to_string(), x.to_string(), y.to_string()));
        let ro = r.right_eye.iris_offset();
        let lo = r.left_eye.iris_offset();
        csv += &format!(
            "{},{},{ti},{tx},{ty},{:.4},{:?},{:.4},{:.4},{:.4},{:.2},{:.2},{:.4},{:.4},{:.4},{:.3},{:.2},{:.4},{:.4},{:.4},{:.3},{:.2},{:.2}\n",
            s.file,
            s.seq,
            r.presence,
            r.source,
            r.pose.yaw,
            r.pose.pitch,
            r.pose.roll,
            r.pose.eye_span,
            r.right_eye.width(),
            ro[0],
            ro[1],
            r.right_eye.openness,
            r.right_eye.iris_confidence,
            r.left_eye.width(),
            lo[0],
            lo[1],
            r.left_eye.openness,
            r.left_eye.iris_confidence,
            r.rigid.nose_tip[0],
            r.rigid.nose_tip[1]
        );
    }
    if images != "none" {
        let _ = std::fs::write(out.join("landmarks.csv"), csv);
    }
    let low_conf: Vec<&str> = samples
        .iter()
        .filter(|s| s.res.right_eye.iris_confidence < 0.3 || s.res.left_eye.iris_confidence < 0.3)
        .map(|s| s.file.as_str())
        .collect();
    println!("frames with an iris confidence < 0.3: {} {:?}", low_conf.len(), low_conf.iter().take(10).collect::<Vec<_>>());
    let yaws: Vec<f32> = samples.iter().map(|s| s.res.pose.yaw.to_degrees()).collect();
    let pitches: Vec<f32> = samples.iter().map(|s| s.res.pose.pitch.to_degrees()).collect();
    if !yaws.is_empty() {
        println!(
            "head pose range: yaw {:.1}..{:.1} deg, pitch {:.1}..{:.1} deg",
            yaws.iter().cloned().fold(f32::INFINITY, f32::min),
            yaws.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            pitches.iter().cloned().fold(f32::INFINITY, f32::min),
            pitches.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        );
    }

    // Images.
    if images != "none" {
        let mut written = 0;
        let extreme_yaw: Vec<String> = {
            let mut v: Vec<(f32, String)> = samples.iter().map(|s| (s.res.pose.yaw.abs(), s.file.clone())).collect();
            v.sort_by(|a, b| b.0.total_cmp(&a.0));
            v.into_iter().take(4).map(|x| x.1).collect()
        };
        for (k, s) in samples.iter().enumerate() {
            let want = images == "all"
                || s.target.is_some()
                || k % 6 == 0
                || extreme_yaw.contains(&s.file)
                || low_conf.contains(&s.file.as_str());
            if !want {
                continue;
            }
            let Ok(img) = read_pgm(&session.join(&s.file)) else { continue };
            let r = &s.res;
            let mut cv = Canvas::view(&img, [r.roi.cx, r.roi.cy], [r.roi.size, r.roi.size], 448, 448);
            draw_face(&mut cv, r);
            // Eye zooms below the face view.
            let ez_r = eye_view(&img, &r.right_eye, 224, 140);
            let ez_l = eye_view(&img, &r.left_eye, 224, 140);
            let (w, h) = (448, 448 + 140);
            let mut rgb = vec![0u8; w * h * 3];
            cv.blit_into(&mut rgb, w, 0, 0);
            ez_r.blit_into(&mut rgb, w, 0, 448);
            ez_l.blit_into(&mut rgb, w, 224, 448);
            let stem = s.file.trim_end_matches(".pgm");
            let tag = s.target.map_or(String::new(), |(i, _, _)| format!("-dot{i:02}"));
            if write_png(&out.join(format!("{stem}{tag}.png")), w, h, &rgb).is_ok() {
                written += 1;
            }
        }
        // Calibration montage: one row per dot, both eyes of each frame.
        let mut by_dot: BTreeMap<usize, Vec<&Sample>> = BTreeMap::new();
        for s in &samples {
            if let Some((i, _, _)) = s.target {
                by_dot.entry(i).or_default().push(s);
            }
        }
        if !by_dot.is_empty() {
            let cols = by_dot.values().map(Vec::len).max().unwrap_or(0);
            let (ew, eh) = (160, 100);
            let (w, h) = (cols * 2 * ew + (cols - 1) * 6, by_dot.len() * eh);
            let mut rgb = vec![40u8; w * h * 3];
            for (row, (_, ss)) in by_dot.iter().enumerate() {
                for (col, s) in ss.iter().enumerate() {
                    let Ok(img) = read_pgm(&session.join(&s.file)) else { continue };
                    let x0 = col * (2 * ew + 6);
                    eye_view(&img, &s.res.right_eye, ew, eh).blit_into(&mut rgb, w, x0, row * eh);
                    eye_view(&img, &s.res.left_eye, ew, eh).blit_into(&mut rgb, w, x0 + ew, row * eh);
                }
            }
            let _ = write_png(&out.join("eyes_montage.png"), w, h, &rgb);
        }
        println!("wrote {written} annotated frames to {}", out.display());
    }

    analyse(&samples);
}

/// Features per frame for the gaze fit.
fn features(r: &FaceLandmarks, set: &str) -> Vec<f64> {
    let ro = r.right_eye.iris_offset();
    let lo = r.left_eye.iris_offset();
    let h = 0.5 * (ro[0] + lo[0]) as f64;
    let v = 0.5 * (ro[1] + lo[1]) as f64;
    let open = 0.5 * (r.right_eye.openness + r.left_eye.openness) as f64;
    let yaw = r.pose.yaw as f64;
    let pitch = r.pose.pitch as f64;
    let nose = r.rigid.nose_bridge;
    let (nx, ny) = (nose[0] as f64 / 1280.0, nose[1] as f64 / 720.0);
    match set {
        "eyes(h,v)" => vec![h, v],
        "eyes(h,v,open)" => vec![h, v, open],
        "eyes per-eye" => vec![ro[0] as f64, ro[1] as f64, lo[0] as f64, lo[1] as f64, open],
        "eyes+h*v" => vec![h, v, open, h * v],
        "eyes+pose" => vec![h, v, open, yaw, pitch],
        "eyes+pose+pos" => vec![h, v, open, yaw, pitch, nx, ny],
        "pose only" => vec![yaw, pitch, nx, ny],
        _ => unreachable!(),
    }
}

fn analyse(samples: &[Sample]) {
    let mut by_dot: BTreeMap<usize, Vec<&Sample>> = BTreeMap::new();
    for s in samples {
        if let Some((i, _, _)) = s.target {
            by_dot.entry(i).or_default().push(s);
        }
    }
    if by_dot.len() < 4 {
        println!("(no calibration run with enough dots in this session: {} dot(s))", by_dot.len());
        return;
    }
    println!("\n== calibration dots: {} dots, {} frames", by_dot.len(), by_dot.values().map(Vec::len).sum::<usize>());

    // Stability: within-dot scatter of the iris offset (per eye), pixels and eye widths.
    for (label, pick) in [("right eye", 0usize), ("left eye", 1usize)] {
        let mut var_px = [Vec::new(), Vec::new()];
        let mut var_w = [Vec::new(), Vec::new()];
        for ss in by_dot.values() {
            let e = |s: &Sample| if pick == 0 { s.res.right_eye } else { s.res.left_eye };
            for axis in 0..2 {
                let w: Vec<f32> = ss.iter().map(|s| e(s).iris_offset()[axis]).collect();
                let px: Vec<f32> = ss.iter().map(|s| e(s).iris_offset()[axis] * e(s).width()).collect();
                var_w[axis].push(var(&w));
                var_px[axis].push(var(&px));
            }
        }
        let width = mean(&samples.iter().map(|s| if pick == 0 { s.res.right_eye.width() } else { s.res.left_eye.width() }).collect::<Vec<_>>());
        println!(
            "stability {label} (eye width {width:.1} px): within-dot SD horizontal {:.2} px = {:.4} eye widths, vertical {:.2} px = {:.4} eye widths",
            mean(&var_px[0]).sqrt(),
            mean(&var_w[0]).sqrt(),
            mean(&var_px[1]).sqrt(),
            mean(&var_w[1]).sqrt()
        );
    }

    // Signal: per-dot means vs targets.
    println!("dot  target        h(R)    h(L)    v(R)    v(L)   open   yaw(deg) pitch(deg)  n");
    let mut dm: Vec<(f32, f32, f32, f32, f32)> = Vec::new(); // tx, ty, h, v, open
    let mut within_h = Vec::new();
    let mut within_v = Vec::new();
    let mut within_o = Vec::new();
    for (i, ss) in &by_dot {
        let (_, tx, ty) = ss[0].target.unwrap();
        let hr: Vec<f32> = ss.iter().map(|s| s.res.right_eye.iris_offset()[0]).collect();
        let hl: Vec<f32> = ss.iter().map(|s| s.res.left_eye.iris_offset()[0]).collect();
        let vr: Vec<f32> = ss.iter().map(|s| s.res.right_eye.iris_offset()[1]).collect();
        let vl: Vec<f32> = ss.iter().map(|s| s.res.left_eye.iris_offset()[1]).collect();
        let op: Vec<f32> = ss.iter().map(|s| 0.5 * (s.res.right_eye.openness + s.res.left_eye.openness)).collect();
        let h: Vec<f32> = hr.iter().zip(&hl).map(|(a, b)| 0.5 * (a + b)).collect();
        let v: Vec<f32> = vr.iter().zip(&vl).map(|(a, b)| 0.5 * (a + b)).collect();
        within_h.push(var(&h));
        within_v.push(var(&v));
        within_o.push(var(&op));
        let yaw = mean(&ss.iter().map(|s| s.res.pose.yaw.to_degrees()).collect::<Vec<_>>());
        let pitch = mean(&ss.iter().map(|s| s.res.pose.pitch.to_degrees()).collect::<Vec<_>>());
        println!(
            "{i:>3}  ({tx:.2},{ty:.2})  {:+.4} {:+.4} {:+.4} {:+.4}  {:.3}  {yaw:+6.1}   {pitch:+6.1}    {}",
            mean(&hr),
            mean(&hl),
            mean(&vr),
            mean(&vl),
            mean(&op),
            ss.len()
        );
        dm.push((tx, ty, mean(&h), mean(&v), mean(&op)));
    }
    let tx: Vec<f32> = dm.iter().map(|d| d.0).collect();
    let ty: Vec<f32> = dm.iter().map(|d| d.1).collect();
    let h: Vec<f32> = dm.iter().map(|d| d.2).collect();
    let v: Vec<f32> = dm.iter().map(|d| d.3).collect();
    let o: Vec<f32> = dm.iter().map(|d| d.4).collect();
    println!(
        "signal: corr(h, target_x) = {:+.3}, corr(v, target_y) = {:+.3}, corr(openness, target_y) = {:+.3}, corr(h, target_y) = {:+.3}, corr(v, target_x) = {:+.3}",
        corr(&h, &tx),
        corr(&v, &ty),
        corr(&o, &ty),
        corr(&h, &ty),
        corr(&v, &tx)
    );
    println!(
        "between-dot SD vs within-dot SD: h {:.4} vs {:.4} (ratio {:.1}), v {:.4} vs {:.4} (ratio {:.1}), openness {:.4} vs {:.4} (ratio {:.1})",
        var(&h).sqrt(),
        mean(&within_h).sqrt(),
        var(&h).sqrt() / mean(&within_h).sqrt().max(1e-9),
        var(&v).sqrt(),
        mean(&within_v).sqrt(),
        var(&v).sqrt() / mean(&within_v).sqrt().max(1e-9),
        var(&o).sqrt(),
        mean(&within_o).sqrt(),
        var(&o).sqrt() / mean(&within_o).sqrt().max(1e-9)
    );

    // Leave-one-dot-out least squares.
    let all: Vec<&Sample> = by_dot.values().flatten().copied().collect();
    let constant_err = {
        let mut errs = Vec::new();
        for (i, ss) in &by_dot {
            let train: Vec<&&Sample> = all.iter().filter(|s| s.target.unwrap().0 != *i).collect();
            let mx = train.iter().map(|s| s.target.unwrap().1).sum::<f32>() / train.len() as f32;
            let my = train.iter().map(|s| s.target.unwrap().2).sum::<f32>() / train.len() as f32;
            for s in ss {
                let (_, x, y) = s.target.unwrap();
                errs.push((mx - x).hypot(my - y));
            }
        }
        mean(&errs)
    };
    println!("leave-one-dot-out (mean Euclidean error, fraction of screen; constant-prediction baseline {constant_err:.3}):");
    for set in ["eyes(h,v)", "eyes(h,v,open)", "eyes per-eye", "eyes+h*v", "eyes+pose", "eyes+pose+pos", "pose only"] {
        for lambda in [1e-3, 1e-2, 1e-1] {
            let mut errs = Vec::new();
            let mut dot_errs = Vec::new();
            let mut ex = Vec::new();
            let mut ey = Vec::new();
            for (i, ss) in &by_dot {
                let train: Vec<&Sample> = all.iter().filter(|s| s.target.unwrap().0 != *i).copied().collect();
                let xs: Vec<Vec<f64>> = train.iter().map(|s| features(&s.res, set)).collect();
                let fx = ridge_fit(&xs, &train.iter().map(|s| s.target.unwrap().1 as f64).collect::<Vec<_>>(), lambda);
                let fy = ridge_fit(&xs, &train.iter().map(|s| s.target.unwrap().2 as f64).collect::<Vec<_>>(), lambda);
                let mut px = Vec::new();
                let mut py = Vec::new();
                for s in ss {
                    let f = features(&s.res, set);
                    let (_, x, y) = s.target.unwrap();
                    let (qx, qy) = (fx(&f) as f32, fy(&f) as f32);
                    errs.push((qx - x).hypot(qy - y));
                    ex.push(qx - x);
                    ey.push(qy - y);
                    px.push(qx);
                    py.push(qy);
                }
                let (_, x, y) = ss[0].target.unwrap();
                dot_errs.push((mean(&px) - x).hypot(mean(&py) - y));
            }
            let rms = |v: &[f32]| (v.iter().map(|e| e * e).sum::<f32>() / v.len() as f32).sqrt();
            println!(
                "  {set:<16} lambda {lambda:<6}: per-frame {:.3}  (rms x {:.3}, y {:.3}); per-dot-mean {:.3}",
                mean(&errs),
                rms(&ex),
                rms(&ey),
                mean(&dot_errs)
            );
        }
    }
}
