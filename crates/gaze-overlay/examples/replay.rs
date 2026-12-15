//! Offline replay of a recorded session (`--record`) through gaze-core.
//!
//! ```text
//! cargo run --release -p gaze-overlay --example replay -- <session dir> [options]
//!   --out <dir>        where annotated PNGs and the summary CSV go (required for images)
//!   --sequential       also run all saved frames through one tracker (large time step)
//!   --calibrate        sequential replay of a calibration session + LOTO fit (implies --sequential)
//!   --no-images        numbers only
//!   --limit <n>        first n saved frames only
//!   --every <n>        independent acquisition (and its images) on every n-th frame only
//!   --app-boxes        give the tracker a face box only on frames the app ran face
//!                      detection on (`face_checked` = 1 in a raw recording)
//! ```
//!
//! Raw recordings (`gaze-raw-*`, every camera frame) are recognised by the `phase` column:
//! their calibration samples are the `collect` rows of each dot, the head reference is
//! captured from the first frame of the first dot, and the chroma `.u.pgm`/`.v.pgm` files
//! are ignored.
//!
//! Every saved PGM is treated as an independent acquisition: the Windows face detector
//! (CPU only) is run on it, then a fresh `GazeTracker` acquires from that box. Per frame it
//! prints the face box, the acquired eye pair (ROIs, iris centres, radii, qualities) and
//! the pair geometry relative to the box, and writes an annotated crop of the face and a
//! 3x zoom of the eye band. Contact sheets of all crops make it quick to check every frame
//! by eye.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gaze_capture::FaceFinder;
use gaze_core::{
    find_eye_pair, CalibrationBuilder, CalibrationConfig, EyePairSearch, FaceBox, FrameOutput, GazeTracker, GrayImage,
    Observation, RotRect, TrackerConfig,
};

// ---------------------------------------------------------------------------------------
// Minimal PNG (RGB, stored deflate blocks).

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_png_rgb(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((3 * w + 1) * h);
    for y in 0..h {
        raw.push(0u8);
        raw.extend_from_slice(&rgb[3 * y * w..3 * (y + 1) * w]);
    }
    let mut z = vec![0x78, 0x01];
    let n_blocks = raw.len().div_ceil(65535).max(1);
    for (i, block) in raw.chunks(65535).enumerate() {
        z.push(u8::from(i + 1 == n_blocks));
        z.extend_from_slice(&(block.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        z.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &v in &raw {
        a = (a + u32::from(v)) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &z);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

// ---------------------------------------------------------------------------------------
// PGM.

fn read_pgm(path: &Path) -> Result<GrayImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let s = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8_lossy(&bytes[s..i]).to_string());
    }
    i += 1; // single whitespace after maxval
    if fields.len() < 4 || fields[0] != "P5" {
        return Err(format!("{}: not a binary PGM", path.display()));
    }
    let w: u32 = fields[1].parse().map_err(|_| "bad width")?;
    let h: u32 = fields[2].parse().map_err(|_| "bad height")?;
    let data = bytes.get(i..i + (w * h) as usize).ok_or("truncated PGM")?.to_vec();
    GrayImage::from_raw(w, h, data).ok_or_else(|| "bad PGM size".to_string())
}

// ---------------------------------------------------------------------------------------
// Drawing.

type Rgb = [u8; 3];
const GREEN: Rgb = [40, 230, 40];
const YELLOW: Rgb = [250, 230, 30];
const RED: Rgb = [255, 40, 40];
const CYAN: Rgb = [30, 220, 240];
const MAGENTA: Rgb = [240, 40, 240];
const BLUE: Rgb = [70, 110, 255];
const ORANGE: Rgb = [255, 150, 30];
const WHITE: Rgb = [255, 255, 255];
const GREY: Rgb = [120, 120, 120];

/// A crop of a frame, upscaled by `scale`, with drawing in frame coordinates.
struct Canvas {
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    scale: f32,
    rgb: Vec<u8>,
}

impl Canvas {
    fn new(frame: &GrayImage, x0: f32, y0: f32, fw: f32, fh: f32, scale: f32) -> Self {
        let w = (fw * scale).round().max(1.0) as usize;
        let h = (fh * scale).round().max(1.0) as usize;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let fx = (x0 + (x as f32 + 0.5) / scale - 0.5).round();
                let fy = (y0 + (y as f32 + 0.5) / scale - 0.5).round();
                let v = if fx >= 0.0 && fy >= 0.0 && (fx as u32) < frame.width && (fy as u32) < frame.height {
                    frame.data[fy as usize * frame.width as usize + fx as usize]
                } else {
                    0
                };
                rgb[3 * (y * w + x)..3 * (y * w + x) + 3].copy_from_slice(&[v, v, v]);
            }
        }
        Self { w, h, x0, y0, scale, rgb }
    }

    fn to_canvas(&self, p: [f32; 2]) -> [f32; 2] {
        [(p[0] + 0.5 - self.x0) * self.scale, (p[1] + 0.5 - self.y0) * self.scale]
    }

    fn put(&mut self, x: i64, y: i64, c: Rgb) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = 3 * (y as usize * self.w + x as usize);
            self.rgb[i..i + 3].copy_from_slice(&c);
        }
    }

    /// Line between frame points.
    fn line(&mut self, a: [f32; 2], b: [f32; 2], c: Rgb) {
        let (a, b) = (self.to_canvas(a), self.to_canvas(b));
        let n = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()).ceil() as usize).clamp(1, 20000);
        for k in 0..=n {
            let t = k as f32 / n as f32;
            self.put((a[0] + t * (b[0] - a[0])) as i64, (a[1] + t * (b[1] - a[1])) as i64, c);
        }
    }

    fn rot_rect(&mut self, r: &RotRect, c: Rgb) {
        let k = r.corners();
        for i in 0..4 {
            self.line(k[i], k[(i + 1) % 4], c);
        }
    }

    fn face_box(&mut self, b: &FaceBox, c: Rgb) {
        let r = RotRect { center: b.center(), half_size: [0.5 * b.w, 0.5 * b.h], angle: 0.0 };
        self.rot_rect(&r, c);
    }

    fn circle(&mut self, p: [f32; 2], r: f32, c: Rgb) {
        let n = 48;
        for k in 0..n {
            let a0 = k as f32 / n as f32 * std::f32::consts::TAU;
            let a1 = (k + 1) as f32 / n as f32 * std::f32::consts::TAU;
            self.line([p[0] + r * a0.cos(), p[1] + r * a0.sin()], [p[0] + r * a1.cos(), p[1] + r * a1.sin()], c);
        }
    }

    fn cross(&mut self, p: [f32; 2], r: f32, c: Rgb) {
        self.line([p[0] - r, p[1]], [p[0] + r, p[1]], c);
        self.line([p[0], p[1] - r], [p[0], p[1] + r], c);
    }

    fn save(&self, path: &Path) {
        if let Err(e) = std::fs::write(path, encode_png_rgb(self.w, self.h, &self.rgb)) {
            eprintln!("cannot write {}: {e}", path.display());
        }
    }
}

/// Tiles equally sized canvases into one image.
fn contact_sheet(tiles: &[Canvas], cols: usize, path: &Path) {
    let Some(first) = tiles.first() else { return };
    let (tw, th) = (first.w, first.h);
    let rows = tiles.len().div_ceil(cols);
    let (w, h) = (cols * tw, rows * th);
    let mut rgb = vec![0u8; w * h * 3];
    for (i, t) in tiles.iter().enumerate() {
        let (ox, oy) = ((i % cols) * tw, (i / cols) * th);
        for y in 0..th.min(t.h) {
            for x in 0..tw.min(t.w) {
                let s = 3 * (y * t.w + x);
                let d = 3 * ((oy + y) * w + ox + x);
                rgb[d..d + 3].copy_from_slice(&t.rgb[s..s + 3]);
            }
        }
    }
    if let Err(e) = std::fs::write(path, encode_png_rgb(w, h, &rgb)) {
        eprintln!("cannot write {}: {e}", path.display());
    }
}

/// Draws a tiny 3x5 digit/letter label (frame index) at a canvas position.
fn label(cv: &mut Canvas, text: &str, x: usize, y: usize, c: Rgb) {
    const GLYPHS: &[(char, [u8; 5])] = &[
        ('0', [7, 5, 5, 5, 7]),
        ('1', [2, 6, 2, 2, 7]),
        ('2', [7, 1, 7, 4, 7]),
        ('3', [7, 1, 7, 1, 7]),
        ('4', [5, 5, 7, 1, 1]),
        ('5', [7, 4, 7, 1, 7]),
        ('6', [7, 4, 7, 5, 7]),
        ('7', [7, 1, 1, 1, 1]),
        ('8', [7, 5, 7, 5, 7]),
        ('9', [7, 5, 7, 1, 7]),
        ('-', [0, 0, 7, 0, 0]),
        ('.', [0, 0, 0, 0, 2]),
        ('V', [5, 5, 5, 5, 2]),
        ('X', [5, 5, 2, 5, 5]),
        ('T', [7, 2, 2, 2, 2]),
        (' ', [0, 0, 0, 0, 0]),
    ];
    let s = 3usize;
    for (k, ch) in text.chars().enumerate() {
        let Some((_, g)) = GLYPHS.iter().find(|(gc, _)| *gc == ch) else { continue };
        for (row, bits) in g.iter().enumerate() {
            for col in 0..3 {
                if bits & (4 >> col) != 0 {
                    for dy in 0..s {
                        for dx in 0..s {
                            cv.put((x + k * 4 * s + col * s + dx) as i64, (y + row * s + dy) as i64, c);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Session CSV.

struct CsvRow {
    fields: HashMap<String, String>,
}

impl CsvRow {
    fn get(&self, k: &str) -> Option<f64> {
        self.fields.get(k).and_then(|v| v.parse().ok())
    }
}

fn read_csv(path: &Path) -> Vec<CsvRow> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut lines = text.lines();
    let Some(header) = lines.next() else { return Vec::new() };
    let names: Vec<String> = header.split(',').map(|s| s.trim().to_string()).collect();
    lines
        .map(|l| CsvRow {
            fields: names.iter().cloned().zip(l.split(',').map(|s| s.trim().to_string())).collect(),
        })
        .collect()
}

// ---------------------------------------------------------------------------------------

struct Args {
    dir: PathBuf,
    out: Option<PathBuf>,
    sequential: bool,
    calibrate: bool,
    images: bool,
    raw: bool,
    eye_crops: bool,
    limit: usize,
    eye_y: Option<f32>,
    eye_dx: Option<f32>,
    every: usize,
    app_boxes: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        dir: PathBuf::new(),
        out: None,
        sequential: false,
        calibrate: false,
        images: true,
        raw: false,
        eye_crops: false,
        limit: usize::MAX,
        eye_y: None,
        eye_dx: None,
        every: 1,
        app_boxes: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--out" => a.out = it.next().map(PathBuf::from),
            "--sequential" => a.sequential = true,
            "--calibrate" => {
                a.calibrate = true;
                a.sequential = true;
            }
            "--no-images" => a.images = false,
            "--raw" => a.raw = true,
            "--eye-crops" => a.eye_crops = true,
            "--eye-y" => a.eye_y = it.next().and_then(|v| v.parse().ok()),
            "--eye-dx" => a.eye_dx = it.next().and_then(|v| v.parse().ok()),
            "--limit" => a.limit = it.next().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            "--every" => a.every = it.next().and_then(|v| v.parse().ok()).unwrap_or(1).max(1),
            "--app-boxes" => a.app_boxes = true,
            _ => a.dir = PathBuf::from(s),
        }
    }
    if a.dir.as_os_str().is_empty() {
        eprintln!(
            "usage: replay <session dir> [--out DIR] [--sequential] [--calibrate] [--no-images] [--limit N] [--every N] [--app-boxes]"
        );
        std::process::exit(2);
    }
    a
}

struct Frame {
    name: String,
    image: GrayImage,
    face: Option<FaceBox>,
    t: f64,
    target: Option<(usize, [f32; 2])>,
    /// Raw recordings: the frame was shown the first dot before collection started (the
    /// app captures the head reference then).
    reference_phase: bool,
}

/// Pair-finder statistics per frame: (eye-line y / h, mid dx / w, IPD / w), r / IPD, score.
type PairStat = ([f32; 3], f32, f32);

fn fmt_opt2(p: Option<[f32; 2]>) -> String {
    p.map_or("-".into(), |p| format!("{:.1},{:.1}", p[0], p[1]))
}

/// Pair geometry relative to the face box: (eye-line y / h, midpoint x offset / w, IPD / w).
fn pair_geometry(b: &FaceBox, l: [f32; 2], r: [f32; 2]) -> [f32; 3] {
    let mid = [0.5 * (l[0] + r[0]), 0.5 * (l[1] + r[1])];
    let ipd = (r[0] - l[0]).hypot(r[1] - l[1]);
    [(mid[1] - b.y) / b.h, (mid[0] - b.x) / b.w - 0.5, ipd / b.w]
}

/// The old (pre-fix) acquisition step on its own: `locate_pupil` in each face-box ROI of
/// the original fixed geometry, independently per eye.
fn raw_rois(frame: &GrayImage, b: &FaceBox) -> [(RotRect, Option<gaze_core::PupilResult>); 2] {
    let (eye_y, eye_dx, roi_half, ipd_ratio) = (0.36f32, 0.25f32, [0.17f32, 0.12f32], 0.5f32);
    let r_px = gaze_core::pupil::IRIS_RADIUS_UNITS * ipd_ratio * b.w;
    [-1.0f32, 1.0].map(|sx| {
        let roi = RotRect {
            center: [b.x + b.w * (0.5 + sx * eye_dx), b.y + eye_y * b.h],
            half_size: [roi_half[0] * b.w, roi_half[1] * b.w],
            angle: 0.0,
        };
        (roi, gaze_core::pupil::locate_pupil(frame, &roi, r_px))
    })
}

fn annotate_search(cv: &mut Canvas, s: &EyePairSearch) {
    cv.rot_rect(&s.band, BLUE);
    for (k, c) in s.candidates.iter().enumerate() {
        let in_pair = s.pair.is_some_and(|p| p.candidates.contains(&k));
        let col = if in_pair { GREEN } else if c.score > 0.0 { WHITE } else { GREY };
        match c.pupil {
            Some(p) => cv.circle(p.center, p.radius.max(2.0), col),
            None => cv.cross(c.coarse, 3.0, col),
        }
    }
}

fn annotate_raw(cv: &mut Canvas, raw: &[(RotRect, Option<gaze_core::PupilResult>); 2]) {
    for (roi, p) in raw {
        cv.rot_rect(roi, BLUE);
        if let Some(p) = p {
            cv.circle(p.center, p.radius.max(2.0), BLUE);
        }
    }
}

fn annotate(cv: &mut Canvas, out: &FrameOutput, face: Option<FaceBox>, cfg: &TrackerConfig) {
    if let Some(b) = face {
        cv.face_box(&b, GREEN);
        // Expected eye positions from the face-box geometry.
        let g = cfg.face_box;
        for sx in [-1.0f32, 1.0] {
            cv.cross([b.x + b.w * (0.5 + sx * g.eye_dx), b.y + g.eye_y * b.h], 4.0, BLUE);
        }
    }
    let d = &out.debug;
    for roi in d.eye_rois.iter().flatten() {
        cv.rot_rect(roi, YELLOW);
    }
    if let Some(a) = &d.anchor {
        cv.rot_rect(a, CYAN);
    }
    if let Some(a) = &d.nose_anchor {
        cv.rot_rect(a, MAGENTA);
    }
    for e in 0..2 {
        if let Some(p) = d.pupils[e] {
            let c = if out.quality.eye_valid[e] { RED } else { ORANGE };
            cv.circle(p, d.iris_radius_px[e].max(2.0), c);
            cv.cross(p, 2.0, c);
        }
    }
}

fn main() {
    let args = parse_args();
    let session = args.dir.file_name().map_or("session".into(), |s| s.to_string_lossy().to_string());
    let rows = read_csv(&args.dir.join("frames.csv"));
    let by_file: HashMap<String, &CsvRow> =
        rows.iter().filter_map(|r| r.fields.get("frame_file").filter(|f| !f.is_empty()).map(|f| (f.clone(), r))).collect();

    let mut names: Vec<String> = std::fs::read_dir(&args.dir)
        .expect("session dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".pgm") && !n.ends_with(".u.pgm") && !n.ends_with(".v.pgm"))
        .collect();
    names.sort();
    names.truncate(args.limit);
    let raw_recording = rows.first().is_some_and(|r| r.fields.contains_key("phase"));

    let mut finder = FaceFinder::new().expect("Windows face detector");
    let mut frames = Vec::new();
    for (k, n) in names.iter().enumerate() {
        let image = match read_pgm(&args.dir.join(n)) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("{e}");
                continue;
            }
        };
        let row = by_file.get(n);
        let detect = !args.app_boxes || row.and_then(|r| r.get("face_checked")).is_some_and(|v| v > 0.5);
        let face = if detect {
            finder.find(&image).unwrap_or_else(|e| {
                eprintln!("{n}: face detection failed: {e}");
                None
            })
        } else {
            None
        };
        let t = row.and_then(|r| r.get("t")).unwrap_or(k as f64 / 3.0);
        let phase = row.and_then(|r| r.fields.get("phase")).map_or("", |s| s.as_str());
        let target = if raw_recording {
            row.filter(|_| phase == "collect").and_then(|r| {
                Some((r.get("dot_index")? as usize, [r.get("dot_x")? as f32, r.get("dot_y")? as f32]))
            })
        } else {
            row.and_then(|r| {
                let i = r.get("target_index")?;
                Some((i as usize, [r.get("target_x")? as f32, r.get("target_y")? as f32]))
            })
        };
        let reference_phase = raw_recording && (phase == "wait_reference" || (phase == "collect" && target.is_some_and(|t| t.0 == 0)));
        frames.push(Frame { name: n.clone(), image, face, t, target, reference_phase });
    }
    eprintln!("{session}: {} frames loaded, {} with a face box", frames.len(), frames.iter().filter(|f| f.face.is_some()).count());

    let img_dir = args.out.as_ref().map(|o| o.join(&session));
    if let (Some(d), true) = (&img_dir, args.images) {
        std::fs::create_dir_all(d).expect("output dir");
    }

    // ---- independent acquisition per frame ----
    let mut cfg = TrackerConfig::default();
    if let Some(v) = args.eye_y {
        cfg.face_box.eye_y = v;
    }
    if let Some(v) = args.eye_dx {
        cfg.face_box.eye_dx = v;
    }
    println!("face-box geometry: {:?}", cfg.face_box);
    let mut pair_stats: Vec<PairStat> = Vec::new();
    let mut tiles = Vec::new();
    let mut strips: Vec<Canvas> = Vec::new();
    let mut csv = String::from("frame,face_x,face_y,face_w,face_h,acquired,lx,ly,rx,ry,lr,rr,lq,rq,lvalid,rvalid,eye_y_rel,mid_dx_rel,ipd_rel,anchor_x,anchor_y\n");
    let mut stats = Stats::default();
    for f in frames.iter().step_by(args.every) {
        let mut tracker = GazeTracker::new(cfg.clone());
        let out = tracker.process(&f.image, f.face, f.t);
        let d = &out.debug;
        let q = &out.quality;
        let geom = match (f.face, d.pupils[0], d.pupils[1]) {
            (Some(b), Some(l), Some(r)) => Some(pair_geometry(&b, l, r)),
            _ => None,
        };
        stats.add(&out, geom);
        // Frame line first; the legacy-ROI, candidate and pair lines below belong to it.
        println!(
            "{} box {} acq {} L {} r{:.1} q{:.2} {} | R {} r{:.1} q{:.2} {} | {}",
            f.name,
            f.face.map_or("-".into(), |b| format!("{:.0},{:.0},{:.0}x{:.0}", b.x, b.y, b.w, b.h)),
            u8::from(out.observation.is_some() || d.anchor.is_some()),
            fmt_opt2(d.pupils[0]),
            d.iris_radius_px[0],
            q.eye_quality[0],
            if q.eye_valid[0] { "V" } else { "x" },
            fmt_opt2(d.pupils[1]),
            d.iris_radius_px[1],
            q.eye_quality[1],
            if q.eye_valid[1] { "V" } else { "x" },
            geom.map_or("-".into(), |g| format!("eye_y {:.3} mid_dx {:+.3} ipd/w {:.3}", g[0], g[1], g[2])),
        );
        let raw = f.face.map(|b| raw_rois(&f.image, &b));
        if let Some(raw) = &raw {
            let s = |p: &Option<gaze_core::PupilResult>| {
                p.map_or("none".to_string(), |p| {
                    format!("{:.1},{:.1} r{:.1} q{:.2}{}", p.center[0], p.center[1], p.radius, p.quality, if p.refined { "" } else { " coarse" })
                })
            };
            println!("  raw ROI L {} | R {}", s(&raw[0].1), s(&raw[1].1));
        }
        let search = f.face.map(|b| find_eye_pair(&f.image, &b, &cfg.face_box));
        if let (Some(s), Some(b)) = (&search, f.face) {
            for (k, c) in s.candidates.iter().enumerate() {
                println!(
                    "  cand {k} blob {:.3} at {:.0},{:.0} -> {} eyeness {:.2} score {:.2}",
                    c.blob,
                    c.coarse[0],
                    c.coarse[1],
                    c.pupil.map_or("none".into(), |p| format!(
                        "{:.1},{:.1} r{:.1} q{:.2} (box {:.3},{:.3})",
                        p.center[0],
                        p.center[1],
                        p.radius,
                        p.quality,
                        (p.center[0] - b.x) / b.w,
                        (p.center[1] - b.y) / b.h
                    )),
                    c.eyeness,
                    c.score
                );
            }
            match s.pair {
                Some(p) => {
                    let g = pair_geometry(&b, p.eyes[0].center, p.eyes[1].center);
                    pair_stats.push((g, 0.5 * (p.eyes[0].radius + p.eyes[1].radius) / p.ipd_px, p.score));
                    println!(
                        "  PAIR {:?} score {:.3} ipd {:.1}px roll {:+.3} eye_y {:.3} mid_dx {:+.3} ipd/w {:.3} r/ipd {:.3} q {:.2},{:.2}",
                        p.candidates,
                        p.score,
                        p.ipd_px,
                        p.roll,
                        g[0],
                        g[1],
                        g[2],
                        0.5 * (p.eyes[0].radius + p.eyes[1].radius) / p.ipd_px,
                        p.eyes[0].quality,
                        p.eyes[1].quality
                    )
                }
                None => println!("  PAIR none"),
            }
        }
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{:.2},{:.2},{:.3},{:.3},{},{},{},{},{},{},{}",
            f.name,
            f.face.map_or(String::new(), |b| b.x.to_string()),
            f.face.map_or(String::new(), |b| b.y.to_string()),
            f.face.map_or(String::new(), |b| b.w.to_string()),
            f.face.map_or(String::new(), |b| b.h.to_string()),
            u8::from(d.anchor.is_some()),
            d.pupils[0].map_or(",".into(), |p| format!("{:.2},{:.2}", p[0], p[1])),
            d.pupils[1].map_or(",".into(), |p| format!("{:.2},{:.2}", p[0], p[1])),
            d.iris_radius_px[0],
            d.iris_radius_px[1],
            q.eye_quality[0],
            q.eye_quality[1],
            u8::from(q.eye_valid[0]),
            u8::from(q.eye_valid[1]),
            geom.map_or(String::new(), |g| format!("{:.4}", g[0])),
            geom.map_or(String::new(), |g| format!("{:.4}", g[1])),
            geom.map_or(String::new(), |g| format!("{:.4}", g[2])),
            d.anchor.map_or(String::new(), |a| format!("{:.2}", a.center[0])),
            d.anchor.map_or(String::new(), |a| format!("{:.2}", a.center[1])),
        );
        if let (Some(dir), true, Some(b)) = (&img_dir, args.images, f.face) {
            let c = b.center();
            let (cw, ch) = (420.0, 420.0);
            let mut cv = Canvas::new(&f.image, c[0] - 0.5 * cw, c[1] - 0.5 * ch - 20.0, cw, ch, 1.0);
            annotate(&mut cv, &out, f.face, &cfg);
            let digits: String = f.name.chars().filter(|c| c.is_ascii_digit()).collect();
            let v = format!(
                "{} {}{}",
                digits.trim_start_matches('0'),
                if q.eye_valid[0] { 'V' } else { 'X' },
                if q.eye_valid[1] { 'V' } else { 'X' }
            );
            label(&mut cv, &v, 4, 4, YELLOW);
            // Uncluttered eye-band strip (tracker pupils only) for judging correctness.
            {
                let (sw, sh) = (230.0, 64.0);
                let ey = b.y + cfg.face_box.eye_y * b.h;
                let mut st = Canvas::new(&f.image, c[0] - 0.5 * sw, ey - 0.5 * sh, sw, sh, 2.0);
                for e in 0..2 {
                    if let Some(p) = out.debug.pupils[e] {
                        let col = if q.eye_valid[e] { RED } else { ORANGE };
                        st.circle(p, out.debug.iris_radius_px[e].max(2.0), col);
                        st.cross(p, 1.0, col);
                    }
                }
                label(&mut st, &v, 2, 2, YELLOW);
                strips.push(st);
            }
            // Eye band zoom.
            let (zw, zh) = (1.25 * b.w, 0.45 * b.h);
            let mut z = Canvas::new(&f.image, c[0] - 0.5 * zw, b.y + 0.12 * b.h, zw, zh, 3.0);
            if let (Some(raw), true) = (&raw, args.raw) {
                annotate_raw(&mut z, raw);
            }
            if let Some(s) = &search {
                annotate_search(&mut z, s);
                annotate_search(&mut cv, s);
            }
            annotate(&mut z, &out, f.face, &cfg);
            z.save(&dir.join(format!("{}-eyes.png", f.name.trim_end_matches(".pgm"))));
            if args.eye_crops {
                // 8x crops of each tracked eye with the fitted circle.
                for e in 0..2 {
                    if let Some(p) = out.debug.pupils[e] {
                        let r = out.debug.iris_radius_px[e].max(4.0);
                        let half = 3.2 * r;
                        let mut ec = Canvas::new(&f.image, p[0] - half, p[1] - 0.7 * half, 2.0 * half, 1.4 * half, 8.0);
                        ec.circle(p, out.debug.iris_radius_px[e], RED);
                        ec.cross(p, 0.5, RED);
                        ec.save(&dir.join(format!("{}-eye{e}.png", f.name.trim_end_matches(".pgm"))));
                    }
                }
            }
            tiles.push(cv);
        }
    }
    if let Some(dir) = &img_dir {
        if args.images {
            for (k, chunk) in tiles.chunks(12).enumerate() {
                contact_sheet(chunk, 4, &dir.join(format!("sheet-{k:02}.png")));
            }
            for (k, chunk) in strips.chunks(30).enumerate() {
                contact_sheet(chunk, 3, &dir.join(format!("strips-{k:02}.png")));
            }
        }
        let _ = std::fs::write(dir.join("independent.csv"), csv);
    }
    stats.print("independent acquisition (tracker)");
    {
        let n = pair_stats.len();
        let col = |f: &dyn Fn(&PairStat) -> f32| {
            let mut v: Vec<f32> = pair_stats.iter().map(f).collect();
            v.sort_by(f32::total_cmp);
            if v.is_empty() {
                return "-".to_string();
            }
            let m = v.iter().sum::<f32>() / v.len() as f32;
            let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt();
            format!("mean {m:.3} sd {sd:.3} median {:.3} [{:.3}..{:.3}]", v[v.len() / 2], v[0], v[v.len() - 1])
        };
        println!(
            "== pair finder: {n}/{} frames with a pair",
            frames.iter().step_by(args.every).filter(|f| f.face.is_some()).count()
        );
        println!("   eye_y/h   {}", col(&|s| s.0[0]));
        println!("   mid dx/w  {}", col(&|s| s.0[1]));
        println!("   ipd/w     {}", col(&|s| s.0[2]));
        println!("   r/ipd     {}", col(&|s| s.1));
        println!("   score     {}", col(&|s| s.2));
    }

    if args.sequential {
        sequential(&frames, &cfg, args.calibrate, img_dir.as_deref().filter(|_| args.images));
    }
}

#[derive(Default)]
struct Stats {
    n: usize,
    acquired: usize,
    valid: [usize; 2],
    both: usize,
    q: [Vec<f32>; 2],
    ipd: Vec<f32>,
    eye_y: Vec<f32>,
    mid_dx: Vec<f32>,
}

impl Stats {
    fn add(&mut self, out: &FrameOutput, geom: Option<[f32; 3]>) {
        self.n += 1;
        self.acquired += usize::from(out.debug.anchor.is_some());
        for e in 0..2 {
            self.valid[e] += usize::from(out.quality.eye_valid[e]);
            if out.debug.pupils[e].is_some() {
                self.q[e].push(out.quality.eye_quality[e]);
            }
        }
        self.both += usize::from(out.quality.eye_valid[0] && out.quality.eye_valid[1]);
        if let Some(g) = geom {
            self.eye_y.push(g[0]);
            self.mid_dx.push(g[1]);
            self.ipd.push(g[2]);
        }
    }

    fn print(&self, what: &str) {
        let ms = |v: &[f32]| {
            if v.is_empty() {
                return "-".to_string();
            }
            let mut s = v.to_vec();
            s.sort_by(f32::total_cmp);
            let m = s.iter().sum::<f32>() / s.len() as f32;
            let sd = (s.iter().map(|x| (x - m).powi(2)).sum::<f32>() / s.len() as f32).sqrt();
            format!("mean {m:.3} sd {sd:.3} median {:.3} [{:.3}..{:.3}]", s[s.len() / 2], s[0], s[s.len() - 1])
        };
        println!("== {what}: {} frames, acquired {}, valid L {} R {} both {}", self.n, self.acquired, self.valid[0], self.valid[1], self.both);
        println!("   quality L {}", ms(&self.q[0]));
        println!("   quality R {}", ms(&self.q[1]));
        println!("   ipd/w     {}", ms(&self.ipd));
        println!("   eye_y/h   {}", ms(&self.eye_y));
        println!("   mid dx/w  {}", ms(&self.mid_dx));
    }
}

/// All saved frames through one tracker, in order, with the recorded time stamps (≈0.33 s
/// apart). With `calibrate`, the session's calibration protocol is replayed: reference
/// capture from the first frame of target 0, then samples per target, then a fit.
fn sequential(frames: &[Frame], cfg: &TrackerConfig, calibrate: bool, img_dir: Option<&Path>) {
    let mut tracker = GazeTracker::new(cfg.clone());
    let mut tiles = Vec::new();
    let mut stats = Stats::default();
    let mut builder: Option<CalibrationBuilder> = None;
    let mut started = false;
    let mut samples: Vec<(usize, [f32; 2], Observation)> = Vec::new();
    let dense = frames.iter().any(|f| f.reference_phase);
    let mut times: Vec<f64> = Vec::new();
    for (k, f) in frames.iter().enumerate() {
        let first_dot = if dense { f.reference_phase } else { f.target.is_some_and(|t| t.0 == 0) };
        if calibrate && !started && first_dot {
            tracker.begin_reference_capture();
            started = true;
        }
        // A reference capture needs 12 good frames; saved frames of a sparse recording are
        // every 10th camera frame, so feed each capture frame several times (same image,
        // advancing time) until it completes. Raw recordings have every frame.
        let t0 = std::time::Instant::now();
        let mut out = tracker.process(&f.image, f.face, f.t);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        let mut rep = 0;
        while !dense
            && tracker.is_capturing_reference() && out.new_reference.is_none() && rep < 11 && out.quality.eye_valid == [true, true] {
            rep += 1;
            out = tracker.process(&f.image, None, f.t + 0.01 * rep as f64);
        }
        if let Some(r) = out.new_reference.clone() {
            println!("   reference captured at {}", f.name);
            // Sparse recordings save every 10th camera frame: 3 per target, below the
            // live minimum of 5.
            let cal_cfg = if dense {
                CalibrationConfig::default()
            } else {
                CalibrationConfig { min_samples_per_target: 3, ..CalibrationConfig::default() }
            };
            builder = Some(CalibrationBuilder::new(r, cal_cfg));
        }
        let d = &out.debug;
        let geom = match (f.face, d.pupils[0], d.pupils[1]) {
            (Some(b), Some(l), Some(r)) => Some(pair_geometry(&b, l, r)),
            _ => None,
        };
        stats.add(&out, geom);
        let obs = out.observation.as_ref();
        println!(
            "seq {} {:?} tgt {} ncc {:.3} L {} q{:.2} {} R {} q{:.2} {} conf {:.2} eye_off {} gaze_off {}",
            f.name,
            out.state,
            f.target.map_or("-".into(), |t| t.0.to_string()),
            out.quality.anchor_ncc,
            fmt_opt2(d.pupils[0]),
            out.quality.eye_quality[0],
            if out.quality.eye_valid[0] { "V" } else { "x" },
            fmt_opt2(d.pupils[1]),
            out.quality.eye_quality[1],
            if out.quality.eye_valid[1] { "V" } else { "x" },
            out.quality.confidence,
            obs.map_or("-".into(), |o| format!("{:+.4},{:+.4}", o.features.eye_offset[0], o.features.eye_offset[1])),
            obs.map_or("-".into(), |o| format!("{:+.4},{:+.4}", o.features.gaze_offset[0], o.features.gaze_offset[1])),
        );
        if let (Some((ti, tp)), Some(o)) = (f.target, obs)
            && builder.is_some()
        {
            samples.push((ti, tp, o.clone()));
        }
        // Raw recordings: a tile for every 10th frame only.
        if let (Some(_), Some(b), true) = (img_dir, f.face.or(d.face_box), !dense || k % 10 == 0) {
            let c = b.center();
            let mut cv = Canvas::new(&f.image, c[0] - 210.0, c[1] - 230.0, 420.0, 420.0, 1.0);
            annotate(&mut cv, &out, f.face, cfg);
            let digits: String = f.name.chars().filter(|c| c.is_ascii_digit()).collect();
            label(&mut cv, &format!("{} T{}", digits.trim_start_matches('0'), f.target.map_or(-1, |t| t.0 as i64)), 4, 4, YELLOW);
            tiles.push(cv);
        }
    }
    if let Some(dir) = img_dir {
        for (k, chunk) in tiles.chunks(12).enumerate() {
            contact_sheet(chunk, 4, &dir.join(format!("seq-sheet-{k:02}.png")));
        }
    }
    stats.print("sequential");
    times.sort_by(f64::total_cmp);
    if let Some(&max) = times.last() {
        let n = times.len();
        println!(
            "   tracker time per frame: mean {:.2} ms, median {:.2}, p95 {:.2}, max {:.2} (includes the face-box checks)",
            times.iter().sum::<f64>() / n as f64,
            times[n / 2],
            times[n * 95 / 100],
            max
        );
    }
    if calibrate {
        calibration_report(builder, &samples);
    }
}

fn calibration_report(builder: Option<CalibrationBuilder>, samples: &[(usize, [f32; 2], Observation)]) {
    let Some(mut builder) = builder else {
        println!("no reference captured: no calibration");
        return;
    };
    // Per-target table of the gaze signal.
    let mut per: std::collections::BTreeMap<usize, ([f32; 2], Vec<[f32; 2]>)> = Default::default();
    for (ti, tp, o) in samples {
        per.entry(*ti).or_insert((*tp, Vec::new())).1.push(o.features.gaze_offset);
    }
    println!("target  tx    ty    n  gaze_off_x (mean ± sd)   gaze_off_y (mean ± sd)");
    let mut within = [0.0f64; 2];
    let mut nw = 0.0;
    let mut means = Vec::new();
    for (ti, (tp, v)) in &per {
        let n = v.len() as f32;
        let m = [v.iter().map(|p| p[0]).sum::<f32>() / n, v.iter().map(|p| p[1]).sum::<f32>() / n];
        let sd = [0, 1].map(|a| (v.iter().map(|p| (p[a] - m[a]).powi(2)).sum::<f32>() / (n - 1.0).max(1.0)).sqrt());
        for a in 0..2 {
            within[a] += f64::from(sd[a].powi(2)) * f64::from(n - 1.0);
        }
        nw += f64::from(n - 1.0);
        means.push((*tp, m));
        // Head features of the same samples (means), to see what the gaze offset competes with.
        let hs: Vec<&Observation> = samples.iter().filter(|s| s.0 == *ti).map(|s| &s.2).collect();
        let mean = |f: &dyn Fn(&Observation) -> f32| hs.iter().map(|o| f(o)).sum::<f32>() / hs.len().max(1) as f32;
        println!(
            "{ti:4}  {:.2}  {:.2}  {:2}  {:+.4} ± {:.4}        {:+.4} ± {:.4}   eye_off {:+.4},{:+.4} head {:+.3},{:+.3} scale {:+.3} parallax {:+.4},{:+.4}",
            tp[0],
            tp[1],
            v.len(),
            m[0],
            sd[0],
            m[1],
            sd[1],
            mean(&|o| o.features.eye_offset[0]),
            mean(&|o| o.features.eye_offset[1]),
            mean(&|o| o.features.head_position[0]),
            mean(&|o| o.features.head_position[1]),
            mean(&|o| o.features.log_scale),
            mean(&|o| o.features.parallax[0]),
            mean(&|o| o.features.parallax[1]),
        );
    }
    // Between-target spread explained by a linear fit of the means on the target.
    for a in 0..2 {
        let n = means.len() as f64;
        let xs: Vec<f64> = means.iter().map(|(t, _)| f64::from(t[a])).collect();
        let ys: Vec<f64> = means.iter().map(|(_, m)| f64::from(m[a])).collect();
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
        let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
        let syy: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
        let slope = sxy / sxx.max(1e-12);
        let r = sxy / (sxx * syy).sqrt().max(1e-12);
        let resid = ((syy - slope * sxy) / (n - 2.0).max(1.0)).max(0.0).sqrt();
        let within_sd = (within[a] / nw.max(1.0)).sqrt();
        println!(
            "axis {}: slope {:+.4} face units per screen, r {:+.3}, per-target-mean residual sd {:.4}, within-target sd {:.4}, signal range {:.4}",
            ["x", "y"][a],
            slope,
            r,
            resid,
            within_sd,
            slope.abs()
        );
    }
    for (ti, tp, o) in samples {
        let _ = ti;
        let _ = builder.add_sample(*tp, o);
    }
    match builder.fit() {
        Ok((_, report)) => println!(
            "calibration fit: model {} lambda {:.4} LOTO mean {:.4} median {:.4} max {:.4} quality {:?}",
            report.feature_set.name(),
            report.lambda,
            report.mean_error,
            report.median_error,
            report.max_error,
            report.quality
        ),
        Err(e) => println!("calibration fit failed: {e}"),
    }
}
