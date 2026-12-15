//! Deterministic synthetic face renderer and scene model, for tests.
//!
//! Public so integration tests elsewhere in the workspace can reuse it. It is a
//! cartoon, but a physically motivated one:
//!
//! * all face geometry is in *face units* (1 unit = inter-pupillary distance, ~63 mm),
//!   origin at the midpoint between the eye centres, x towards image right, y down,
//!   depth towards the camera;
//! * head yaw/pitch shift each feature by `depth * sin(angle)` (orthographic parallax):
//!   the nose tip (depth 0.45) moves more than the bridge (0.25), the eyeball rotation
//!   centres (depth -0.15) move the other way;
//! * the iris sits 0.17 units in front of the eyeball rotation centre along the gaze
//!   ray, is drawn as a foreshortened ellipse with a darker limbal ring, a pupil and
//!   radial texture; the corneal glint sits 0.09 units along the gaze ray (as for a
//!   light source near the camera);
//! * the upper and lower lids follow the vertical eye-in-head angle, so looking down
//!   at a monitor below the camera covers part of the iris (realistic occlusion);
//!   lashes, lid crease, eyebrows, nose shading, nostrils, mouth, hair line, optional
//!   glasses (rims cross the eye ROIs and the bridge), static skin texture;
//! * optional real-world distractors next to the eyes ([`FaceParams::with_distractors`]):
//!   a dark textured hair mass behind the head with a wavy fringe hanging to the
//!   eyebrows, over-ear headphone cups beside the face at eye height, a beard and
//!   moustache, thick dark eyebrows — the structures an eye finder confused with eyes
//!   on the first live recordings;
//! * a detector-like truth face box shaped like the Windows face detector's: tall
//!   (forehead to below the chin, [`BOX_WIDTH_UNITS`] x [`BOX_HEIGHT_UNITS`]) with the
//!   eye line at [`BOX_EYE_LINE`] of its height, moving with yaw like a real box;
//! * anti-aliased edges (adjustable softness = optical blur), Gaussian sensor noise,
//!   8-bit quantisation.

use gaze_types::{FaceBox, GrayImage};

/// Small deterministic PRNG (SplitMix64). Not for cryptography.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    /// Seeded generator; the same seed always yields the same sequence.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x5DEE_CE66_D1CE_4E5B,
            spare: None,
        }
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.uniform()
    }

    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (std::f32::consts::TAU * u2).sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}

/// Parameters of one rendered face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceParams {
    /// Image position (px) of the midpoint between the two eye centres.
    pub center: [f32; 2],
    /// Inter-pupillary distance in pixels (the face unit).
    pub ipd_px: f32,
    /// In-plane rotation, radians (positive turns image +x towards +y).
    pub roll: f32,
    /// Head yaw, radians (positive moves the nose towards image +x).
    pub yaw: f32,
    /// Head pitch, radians (positive moves the nose towards image +y, i.e. down).
    pub pitch: f32,
    /// x/y components of the unit gaze direction in camera coordinates (x image-right,
    /// y image-down). `[0, 0]` looks straight into the camera.
    pub gaze: [f32; 2],
    /// Lid opening, 1 = normal, 0 = closed (blink).
    pub eye_open: f32,
    /// Skin intensity.
    pub skin: f32,
    /// Sclera intensity.
    pub sclera: f32,
    /// Iris intensity.
    pub iris: f32,
    /// Pupil intensity.
    pub pupil: f32,
    /// Eyebrow intensity.
    pub brow: f32,
    /// Side lighting: intensity change per face unit along x.
    pub light_gradient: f32,
    /// Static skin texture amplitude (DN).
    pub texture: f32,
    /// Draw a corneal glint.
    pub glint: bool,
    /// Draw glasses rims.
    pub glasses: bool,
    /// Dark hair, 0..=1 (opacity): a hair mass behind the head framing the face, and a
    /// textured fringe hanging over the forehead down to the eyebrows. 0 = only the
    /// cartoon hair line of the original renderer.
    pub hair: f32,
    /// Large over-ear headphones: dark cups beside the face at eye-to-mouth height and
    /// a head band.
    pub headphones: bool,
    /// Dark, textured beard and moustache, 0..=1 (opacity).
    pub beard: f32,
}

impl FaceParams {
    /// The default face with the dark structures real webcam faces put next to the eyes
    /// (measured on the first live recordings): dark hair with a fringe reaching the
    /// eyebrows, over-ear headphones, a beard and darker, thicker eyebrows. The original
    /// cartoon had none of them, which hid an eye finder that locked onto hair and
    /// headphone cups.
    pub fn with_distractors(self) -> Self {
        Self {
            hair: 1.0,
            headphones: true,
            beard: 1.0,
            brow: 45.0,
            ..self
        }
    }
}

impl Default for FaceParams {
    fn default() -> Self {
        Self {
            center: [320.0, 240.0],
            ipd_px: 64.0,
            roll: 0.0,
            yaw: 0.0,
            pitch: 0.0,
            gaze: [0.0, 0.0],
            eye_open: 1.0,
            skin: 150.0,
            sclera: 195.0,
            iris: 72.0,
            pupil: 28.0,
            brow: 68.0,
            light_gradient: 12.0,
            texture: 3.0,
            glint: true,
            glasses: false,
            hair: 0.0,
            headphones: false,
            beard: 0.0,
        }
    }
}

/// Image-level rendering options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderOptions {
    /// Image width, px.
    pub width: u32,
    /// Image height, px.
    pub height: u32,
    /// Gaussian sensor noise sigma (DN).
    pub noise_sigma: f32,
    /// Edge softness (≈ optical blur), px.
    pub edge_blur_px: f32,
    /// Mean background intensity.
    pub background: f32,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            noise_sigma: 3.0,
            edge_blur_px: 0.9,
            background: 85.0,
        }
    }
}

/// Ground truth of a rendered face (image px). Index 0 is the eye on the image left.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SynthTruth {
    /// Centres of the projected iris ellipses.
    pub iris_centers: [[f32; 2]; 2],
    /// Iris radius (px).
    pub iris_radius_px: f32,
    /// Centres of the eye openings (lid geometry, gaze independent).
    pub eye_centers: [[f32; 2]; 2],
    /// A detector-like, axis-aligned face box without jitter.
    pub face_box: FaceBox,
}

const EYE_HALF_WIDTH: f32 = 0.23;
const EYEBALL_DEPTH: f32 = -0.15;
const IRIS_FROM_ROTATION_CENTRE: f32 = 0.17;
const GLINT_FROM_ROTATION_CENTRE: f32 = 0.09;
const IRIS_RADIUS: f32 = 0.093;
/// Face-box width in face units (inter-pupillary distance / box width = 0.435, measured
/// on frontal frames of the Windows face detector).
pub const BOX_WIDTH_UNITS: f32 = 2.3;
/// Face-box height in face units (height / width = 1.32, measured).
pub const BOX_HEIGHT_UNITS: f32 = 3.04;
/// Eye line as a fraction of the box height from its top (measured 0.42-0.43).
pub const BOX_EYE_LINE: f32 = 0.425;
/// Depth of the box centre (face units, towards the camera positive): the box follows
/// the head silhouette, which sits behind the eyes, so with yaw the eyes move off the
/// box centre towards the nose side (≈0.1-0.15 box widths measured at ≈30-40° yaw).
const BOX_DEPTH: f32 = -0.5;

struct EyeGeom {
    cx: f32,
    iris_c: [f32; 2],
    glint_c: [f32; 2],
    h_up: f32,
    y_low: f32,
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Approximate signed distance to an axis-aligned ellipse with semi-axes `a`, `b`.
#[inline]
fn ellipse_sd(x: f32, y: f32, a: f32, b: f32) -> f32 {
    let k = ((x / a).powi(2) + (y / b).powi(2)).sqrt();
    let g = ((x / (a * a)).powi(2) + (y / (b * b)).powi(2)).sqrt();
    if g < 1e-9 {
        return -a.min(b);
    }
    (k - 1.0) * k / g
}

fn hash2(i: i32, j: i32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x8DA6_B343) ^ (j as u32).wrapping_mul(0xD816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 16;
    (h & 0xFFFF) as f32 / 32767.5 - 1.0
}

/// Smooth value noise in [-1, 1] with unit cell size.
fn value_noise(x: f32, y: f32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (i, j) = (fx as i32, fy as i32);
    let (tx, ty) = (x - fx, y - fy);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let a = hash2(i, j);
    let b = hash2(i + 1, j);
    let c = hash2(i, j + 1);
    let d = hash2(i + 1, j + 1);
    lerp(lerp(a, b, sx), lerp(c, d, sx), sy)
}

/// Renders one face. Deterministic for a given `rng` state.
pub fn render_face(p: &FaceParams, opt: &RenderOptions, rng: &mut Rng) -> (GrayImage, SynthTruth) {
    let (w, h) = (opt.width as usize, opt.height as usize);
    let u = p.ipd_px.max(1.0);
    let (sr, cr) = p.roll.sin_cos();
    let par = [p.yaw.sin(), p.pitch.sin()];
    let g = [
        cr * p.gaze[0] + sr * p.gaze[1],
        -sr * p.gaze[0] + cr * p.gaze[1],
    ];
    let gz = (1.0 - g[0] * g[0] - g[1] * g[1]).max(0.05).sqrt();
    let gnorm = g[0].hypot(g[1]);
    let gdir = if gnorm > 1e-4 { [g[0] / gnorm, g[1] / gnorm] } else { [1.0, 0.0] };
    let rel_y = g[1] - par[1];
    let open = p.eye_open.clamp(0.0, 1.0);
    let to_img = |q: [f32; 2]| {
        [
            p.center[0] + u * (cr * q[0] - sr * q[1]),
            p.center[1] + u * (sr * q[0] + cr * q[1]),
        ]
    };
    let eyes: [EyeGeom; 2] = [-1.0f32, 1.0].map(|sx| {
        let ball = [sx * 0.5 + EYEBALL_DEPTH * par[0], EYEBALL_DEPTH * par[1]];
        EyeGeom {
            cx: sx * 0.5,
            iris_c: [
                ball[0] + IRIS_FROM_ROTATION_CENTRE * g[0],
                ball[1] + IRIS_FROM_ROTATION_CENTRE * g[1],
            ],
            glint_c: [
                ball[0] + GLINT_FROM_ROTATION_CENTRE * g[0],
                ball[1] + GLINT_FROM_ROTATION_CENTRE * g[1],
            ],
            h_up: 0.075 - 0.20 * rel_y,
            y_low: 0.10 + 0.08 * rel_y.max(0.0),
        }
    });
    let blur_u = (opt.edge_blur_px / u).max(1e-4);
    let cov = |d: f32| (0.5 - d / (2.0 * blur_u)).clamp(0.0, 1.0);

    // Pixel bounding box of the face region (and hair / headphones around it).
    let mut bb = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    let ext = if p.hair > 0.0 || p.headphones { [1.5, 1.7] } else { [1.1, 1.05] };
    for q in [[-ext[0], -ext[1]], [ext[0], -ext[1]], [-ext[0], 1.75], [ext[0], 1.75]] {
        let i = to_img(q);
        bb = [bb[0].min(i[0]), bb[1].min(i[1]), bb[2].max(i[0]), bb[3].max(i[1])];
    }
    let x0 = bb[0].floor().max(0.0) as usize;
    let y0 = bb[1].floor().max(0.0) as usize;
    let x1 = (bb[2].ceil().max(0.0) as usize).min(w);
    let y1 = (bb[3].ceil().max(0.0) as usize).min(h);

    let background = |x: f32, y: f32| {
        opt.background + 12.0 * (0.031 * x + 0.4).sin() * (0.023 * y).cos()
    };

    let mut data = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32, y as f32);
            let mut v = background(fx, fy);
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                let dx = (fx - p.center[0]) / u;
                let dy = (fy - p.center[1]) / u;
                let q = [cr * dx + sr * dy, -sr * dx + cr * dy];
                v = shade(p, &eyes, q, par, gdir, gz, open, v, &cov);
            }
            let n = if opt.noise_sigma > 0.0 { opt.noise_sigma * rng.normal() } else { 0.0 };
            data[y * w + x] = (v + n).round().clamp(0.0, 255.0) as u8;
        }
    }

    // Detector-like box: the Windows face detector's tall box (forehead to chin), which
    // follows the head silhouette rather than the eyes, so head yaw moves the eyes off
    // its centre line.
    let (bw, bh) = (BOX_WIDTH_UNITS, BOX_HEIGHT_UNITS);
    let fb_c = to_img([BOX_DEPTH * par[0], (0.5 - BOX_EYE_LINE) * bh + BOX_DEPTH * par[1]]);
    let truth = SynthTruth {
        iris_centers: [to_img(eyes[0].iris_c), to_img(eyes[1].iris_c)],
        iris_radius_px: IRIS_RADIUS * u,
        eye_centers: [to_img([-0.5, 0.0]), to_img([0.5, 0.0])],
        face_box: FaceBox {
            x: fb_c[0] - 0.5 * bw * u,
            y: fb_c[1] - 0.5 * bh * u,
            w: bw * u,
            h: bh * u,
        },
    };
    (
        GrayImage {
            width: opt.width,
            height: opt.height,
            data,
        },
        truth,
    )
}

/// Textured hair intensity at face position `h` (strands run roughly vertically).
fn hair_value(h: [f32; 2]) -> f32 {
    30.0 + 9.0 * value_noise(h[0] / 0.025, h[1] / 0.2) + 4.0 * value_noise(h[0] / 0.08, h[1] / 0.08)
}

/// Face plus the layers around it: hair mass behind the head, the face, the fringe in
/// front of the forehead, headphones on top.
#[allow(clippy::too_many_arguments)]
#[inline]
fn shade(
    p: &FaceParams,
    eyes: &[EyeGeom; 2],
    q: [f32; 2],
    par: [f32; 2],
    gdir: [f32; 2],
    gz: f32,
    open: f32,
    bg: f32,
    cov: &impl Fn(f32) -> f32,
) -> f32 {
    let at = |depth: f32| [q[0] - depth * par[0], q[1] - depth * par[1]];
    let hair = p.hair.clamp(0.0, 1.0);
    let mut back = bg;
    if hair > 0.0 {
        // Hair mass behind the face (depth -0.3), framing it down to the jaw.
        let hb = at(-0.3);
        let d = ellipse_sd(hb[0], hb[1] + 0.25, 1.12, 1.2).max(hb[1] - 0.55);
        back = lerp(back, hair_value(hb), hair * cov(d));
    }
    let mut v = shade_face(p, eyes, q, par, gdir, gz, open, back, cov);
    if hair > 0.0 {
        // Fringe over the forehead, its wavy lower edge reaching the eyebrows.
        let hf = at(0.05);
        let edge = -0.40 + 0.045 * (11.0 * hf[0]).sin() + 0.025 * (23.0 * hf[0] + 1.0).sin();
        let d = (hf[1] - edge).max(ellipse_sd(hf[0], hf[1] + 0.25, 1.05, 1.15));
        v = lerp(v, hair_value(hf), hair * cov(d));
    }
    if p.headphones {
        // Cups beside the head (depth -0.6), head band over it.
        let hp = at(-0.6);
        for sx in [-1.0f32, 1.0] {
            let d = ellipse_sd(hp[0] - sx * 1.15, hp[1] - 0.15, 0.22, 0.4);
            let rim = 6.0 * (-((d + 0.03) / 0.02).powi(2)).exp();
            v = lerp(v, 22.0 + rim + 3.0 * value_noise(hp[0] / 0.05, hp[1] / 0.05), cov(d));
        }
        let d_band = ellipse_sd(hp[0], hp[1] + 0.2, 1.13, 1.38).abs() - 0.06;
        v = lerp(v, 28.0, cov(d_band.max(hp[1] + 0.2)));
    }
    v
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shade_face(
    p: &FaceParams,
    eyes: &[EyeGeom; 2],
    q: [f32; 2],
    par: [f32; 2],
    gdir: [f32; 2],
    gz: f32,
    open: f32,
    bg: f32,
    cov: &impl Fn(f32) -> f32,
) -> f32 {
    let at = |depth: f32| [q[0] - depth * par[0], q[1] - depth * par[1]];
    // Face oval with lighting gradient and static texture.
    let qf = at(0.0);
    let d_face = ellipse_sd(qf[0], qf[1] - 0.35, 0.95, 1.25);
    let c_face = cov(d_face);
    if c_face <= 0.0 {
        return bg;
    }
    let skin = p.skin
        + p.light_gradient * qf[0]
        + p.texture * value_noise(qf[0] / 0.035, qf[1] / 0.035);
    let mut v = skin;

    // Hair line.
    v = lerp(v, 48.0, cov(qf[1] + 0.62 + 0.08 * qf[0] * qf[0]));

    // Nose bridge side shading (depth 0.25), tip highlight (0.45), nostrils (0.33).
    let qn = at(0.25);
    if qn[1] > -0.12 && qn[1] < 0.85 {
        let fade = smoothstep(-0.1, 0.06, qn[1]) * (1.0 - smoothstep(0.7, 0.82, qn[1]));
        let wn = 0.10 + 0.06 * (qn[1] / 0.8).clamp(0.0, 1.0);
        for sx in [-1.0f32, 1.0] {
            let dd = (qn[0] - sx * wn) / 0.035;
            v -= 16.0 * fade * (-dd * dd).exp();
        }
    }
    let qt = at(0.45);
    v += 14.0 * (-(qt[0] * qt[0] + (qt[1] - 0.74).powi(2)) / (0.07 * 0.07)).exp();
    let qs = at(0.33);
    for sx in [-1.0f32, 1.0] {
        let d = ellipse_sd(qs[0] - sx * 0.085, qs[1] - 0.865, 0.042, 0.022);
        v = lerp(v, skin - 75.0, 0.9 * cov(d));
    }
    v -= 12.0 * (-((qs[1] - 0.91) / 0.025).powi(2)).exp() * (-(qs[0] / 0.16).powi(2)).exp();

    // Beard (depth 0.1): from under the nose and up the jaw to the sideburns.
    let beard = p.beard.clamp(0.0, 1.0);
    if beard > 0.0 {
        let qd = at(0.1);
        let ax = (qd[0].abs() / 0.9).min(1.2);
        let start = 0.97 - 0.62 * ax * ax;
        let c = cov(start - qd[1]);
        if c > 0.0 {
            let stubble = 10.0 * value_noise(qd[0] / 0.018, qd[1] / 0.018);
            v = lerp(v, skin - 62.0 + stubble, 0.85 * beard * c);
        }
    }

    // Mouth (depth 0.1).
    let qm = at(0.1);
    v = lerp(v, skin - 55.0, cov(ellipse_sd(qm[0], qm[1] - 1.27, 0.25, 0.02)));

    // Eyebrows (depth 0.12).
    let qb = at(0.12);
    let xb = qb[0].abs();
    if xb > 0.15 && xb < 0.95 {
        let s = (xb - 0.54) / 0.33;
        let yb = -0.30 - 0.035 * (1.0 - s * s).max(0.0);
        let th = 0.03 * (1.0 - 0.4 * s * s).max(0.3);
        let d = ((qb[1] - yb).abs() - th).max((xb - 0.54).abs() - 0.33);
        v = lerp(v, p.brow, 0.85 * cov(d));
    }

    // Eyes (lid plane at depth 0).
    for e in eyes {
        let lx = qf[0] - e.cx;
        if lx.abs() > 0.4 {
            continue;
        }
        let t = lx / EYE_HALF_WIDTH;
        let shape = (1.0 - t * t).max(0.0);
        let y_low = e.y_low * shape;
        let y_up = lerp(y_low - 0.004, -e.h_up * shape, open);
        let y = qf[1];
        // Crease.
        if t.abs() < 1.15 {
            let yc = -(0.16 - 0.05 * (1.0 - open)) * (1.0 - 0.6 * t * t);
            v -= 14.0 * (-((y - yc) / 0.022).powi(2)).exp();
        }
        let d_open = (lx.abs() - EYE_HALF_WIDTH).max((y_up - y).max(y - y_low));
        let c_open = cov(d_open);
        if c_open > 0.0 {
            let mut ve = p.sclera * (1.0 - 0.18 * t * t);
            // Iris ellipse: minor axis along the gaze direction.
            let ix = qf[0] - e.iris_c[0];
            let iy = y - e.iris_c[1];
            let along = ix * gdir[0] + iy * gdir[1];
            let perp = -ix * gdir[1] + iy * gdir[0];
            let ra = IRIS_RADIUS * gz;
            let d_iris = ellipse_sd(along, perp, ra, IRIS_RADIUS);
            let c_iris = cov(d_iris);
            if c_iris > 0.0 {
                let k = ((along / ra).powi(2) + (perp / IRIS_RADIUS).powi(2)).sqrt();
                let theta = perp.atan2(along);
                let mut vi = p.iris + 7.0 * (13.0 * theta + 3.0 * (5.0 * theta).sin()).sin()
                    - 20.0 * smoothstep(0.72, 1.0, k);
                let d_pupil = ellipse_sd(along, perp, 0.42 * ra, 0.42 * IRIS_RADIUS);
                vi = lerp(vi, p.pupil, cov(d_pupil));
                ve = lerp(ve, vi, c_iris);
            }
            if p.glint {
                let d_glint = (qf[0] - e.glint_c[0]).hypot(y - e.glint_c[1]) - 0.012;
                ve = lerp(ve, 245.0, cov(d_glint));
            }
            v = lerp(v, ve, c_open);
        }
        // Upper lashes (occlude the top of the opening slightly) and lower lashes.
        if t.abs() < 1.06 {
            let d_lash = (y - (y_up - 0.008)).abs() - 0.009;
            v = lerp(v, 35.0, 0.9 * cov(d_lash));
            let d_low = (y - (y_low + 0.006)).abs() - 0.005;
            v = lerp(v, 70.0, 0.35 * cov(d_low));
        }
    }

    // Glasses (depth 0.3).
    if p.glasses {
        let qg = at(0.3);
        for sx in [-1.0f32, 1.0] {
            let px = (qg[0] - sx * 0.5).abs();
            let py = (qg[1] - 0.02).abs();
            let rad = 0.08;
            let ax = (px - 0.29 + rad).max(0.0);
            let ay = (py - 0.17 + rad).max(0.0);
            let d_box = ax.hypot(ay) + (px - 0.29 + rad).max(py - 0.17 + rad).min(0.0) - rad;
            v = lerp(v, 30.0, cov(d_box.abs() - 0.011));
        }
        let d_bridge = (qg[0].abs() - 0.21).max((qg[1] + 0.03).abs() - 0.01);
        v = lerp(v, 30.0, cov(d_bridge));
    }

    lerp(bg, v, c_face)
}

/// Head pose in camera coordinates (cm; x image-right, y image-down, z away from the
/// camera towards the user).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadPose {
    /// Position of the midpoint between the eyes, cm.
    pub position_cm: [f32; 3],
    /// Yaw, radians (see [`FaceParams::yaw`]).
    pub yaw: f32,
    /// Pitch, radians (see [`FaceParams::pitch`]).
    pub pitch: f32,
    /// Roll, radians.
    pub roll: f32,
}

impl Default for HeadPose {
    fn default() -> Self {
        Self {
            position_cm: [0.0, 3.0, 60.0],
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
        }
    }
}

/// Webcam-on-top-of-monitor scene: maps a head pose and a gazed screen point to
/// [`FaceParams`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scene {
    /// Image size, px.
    pub image_size: [u32; 2],
    /// Pinhole focal length, px.
    pub focal_px: f32,
    /// Visible screen size, cm.
    pub screen_cm: [f32; 2],
    /// Vertical gap between the camera and the top edge of the screen, cm.
    pub camera_gap_cm: f32,
    /// Inter-pupillary distance, cm.
    pub ipd_cm: f32,
}

impl Scene {
    /// 1280x720 webcam with ~70° horizontal FOV above a 27" 16:9 monitor.
    pub fn webcam_720p() -> Self {
        Self {
            image_size: [1280, 720],
            focal_px: 914.0,
            screen_cm: [60.0, 34.0],
            camera_gap_cm: 1.5,
            ipd_cm: 6.3,
        }
    }

    /// 640x480 webcam with ~60° horizontal FOV above the same monitor.
    pub fn webcam_480p() -> Self {
        Self {
            image_size: [640, 480],
            focal_px: 554.0,
            ..Self::webcam_720p()
        }
    }

    /// World position (cm) of a normalized screen point (0,0 = top-left as the user
    /// sees it; the unmirrored camera sees the user's left on image right).
    pub fn target_world(&self, t: [f32; 2]) -> [f32; 3] {
        [
            (0.5 - t[0]) * self.screen_cm[0],
            self.camera_gap_cm + t[1] * self.screen_cm[1],
            0.0,
        ]
    }

    /// Yaw/pitch (radians) of the direction from the head to a screen target, i.e. the
    /// head rotation that would point the face straight at it.
    pub fn direction_to(&self, head: &HeadPose, target: [f32; 2]) -> [f32; 2] {
        let t = self.target_world(target);
        let e = head.position_cm;
        [(t[0] - e[0]).atan2(e[2]), (t[1] - e[1]).atan2(e[2])]
    }

    /// Face parameters (geometry + gaze) for a head pose and a gazed screen target;
    /// appearance fields are taken from `base`.
    pub fn face_params(&self, head: &HeadPose, target: [f32; 2], base: &FaceParams) -> FaceParams {
        let e = head.position_cm;
        let t = self.target_world(target);
        let d = [t[0] - e[0], t[1] - e[1], t[2] - e[2]];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let z = e[2].max(1.0);
        FaceParams {
            center: [
                0.5 * self.image_size[0] as f32 + self.focal_px * e[0] / z,
                0.5 * self.image_size[1] as f32 + self.focal_px * e[1] / z,
            ],
            ipd_px: self.focal_px * self.ipd_cm / z,
            roll: head.roll,
            yaw: head.yaw,
            pitch: head.pitch,
            gaze: [d[0] / n, d[1] / n],
            ..*base
        }
    }

    /// Render options matching this scene's image size.
    pub fn render_options(&self, noise_sigma: f32) -> RenderOptions {
        RenderOptions {
            width: self.image_size[0],
            height: self.image_size[1],
            noise_sigma,
            ..RenderOptions::default()
        }
    }
}

/// Encodes an 8-bit grayscale image as an uncompressed PNG (debug aid for viewing
/// synthetic frames; no compression).
pub fn encode_png(img: &GrayImage) -> Vec<u8> {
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
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let mut raw = Vec::with_capacity((w + 1) * h);
    for y in 0..h {
        raw.push(0u8);
        raw.extend_from_slice(&img.data[y * w..(y + 1) * w]);
    }
    let mut z = vec![0x78, 0x01];
    for (i, block) in raw.chunks(65535).enumerate() {
        let last = (i + 1) * 65535 >= raw.len();
        z.push(u8::from(last));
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
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes sample renders to `GAZE_DUMP_DIR` for eyeballing.
    #[test]
    #[ignore]
    fn dump_samples() {
        let Ok(dir) = std::env::var("GAZE_DUMP_DIR") else {
            return;
        };
        let mut rng = Rng::new(7);
        let opts = RenderOptions::default();
        for (name, p) in [
            ("default", FaceParams { ipd_px: 120.0, gaze: [0.2, 0.3], ..FaceParams::default() }),
            ("glasses", FaceParams { ipd_px: 120.0, gaze: [-0.3, 0.45], glasses: true, ..FaceParams::default() }),
            ("closed", FaceParams { ipd_px: 120.0, eye_open: 0.0, ..FaceParams::default() }),
            ("small", FaceParams { ipd_px: 55.0, gaze: [0.3, 0.4], yaw: 0.2, ..FaceParams::default() }),
            ("distractors", FaceParams { ipd_px: 90.0, gaze: [0.2, 0.3], yaw: 0.35, ..FaceParams::default() }.with_distractors()),
            ("distractors-yaw", FaceParams { ipd_px: 70.0, gaze: [-0.1, 0.2], yaw: -0.5, roll: 0.1, ..FaceParams::default() }.with_distractors()),
        ] {
            let (mut img, truth) = render_face(&p, &opts, &mut rng);
            // Face box outline, for checking the detector-like geometry.
            let b = truth.face_box;
            let (w, h) = (img.width as i64, img.height as i64);
            let mut put = |x: f32, y: f32| {
                let (x, y) = (x.round() as i64, y.round() as i64);
                if x >= 0 && y >= 0 && x < w && y < h {
                    img.data[(y * w + x) as usize] = 255;
                }
            };
            for k in 0..=100 {
                let t = k as f32 / 100.0;
                put(b.x + t * b.w, b.y);
                put(b.x + t * b.w, b.y + b.h);
                put(b.x, b.y + t * b.h);
                put(b.x + b.w, b.y + t * b.h);
            }
            std::fs::write(format!("{dir}/{name}.png"), encode_png(&img)).unwrap();
        }
    }

    #[test]
    fn render_is_deterministic_and_plausible() {
        let p = FaceParams::default();
        let o = RenderOptions::default();
        let (a, ta) = render_face(&p, &o, &mut Rng::new(1));
        let (b, _) = render_face(&p, &o, &mut Rng::new(1));
        assert_eq!(a, b);
        // Iris darker than sclera beside it, at the truth positions (sampled off-centre:
        // looking into the camera puts the glint on the pupil centre).
        let ic = ta.iris_centers[0];
        let iris = a
            .get((ic[0] - 0.7 * ta.iris_radius_px).round() as u32, ic[1].round() as u32)
            .unwrap();
        let sc = a
            .get((ic[0] - 1.6 * ta.iris_radius_px).round() as u32, ic[1].round() as u32)
            .unwrap();
        assert!(iris < 80 && sc > 140, "iris {iris} sclera {sc}");
    }

    #[test]
    fn scene_gaze_moves_iris_by_realistic_amount() {
        let s = Scene::webcam_480p();
        let head = HeadPose::default();
        let base = FaceParams::default();
        let o = s.render_options(0.0);
        let mut rng = Rng::new(3);
        let (_, l) = render_face(&s.face_params(&head, [0.0, 0.5], &base), &o, &mut rng);
        let (_, r) = render_face(&s.face_params(&head, [1.0, 0.5], &base), &o, &mut rng);
        let dx = (l.iris_centers[0][0] - r.iris_centers[0][0]).abs();
        // The brief: about ±5 px at 640x480 across the screen.
        assert!(dx > 6.0 && dx < 14.0, "iris travel {dx}px");
    }
}
