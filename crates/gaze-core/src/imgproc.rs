//! Image primitives. Everything here works on small regions of interest (eye
//! patches, anchor templates); nothing is meant to run over a whole frame per frame.
//!
//! Coordinate convention everywhere in this crate: integer pixel coordinates are pixel
//! *centres*, x to the right, y down, origin at the top-left pixel centre.

use gaze_types::GrayImage;

/// Single-channel `f32` image, row-major, tightly packed. Values are usually in the
/// 0..=255 range of the source frame but nothing enforces that.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FloatImage {
    /// Width in samples.
    pub width: usize,
    /// Height in samples.
    pub height: usize,
    /// `width * height` samples, row-major.
    pub data: Vec<f32>,
}

impl FloatImage {
    /// Zero-filled image.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    /// Converts an 8-bit image (whole image; only use on small images).
    pub fn from_gray(img: &GrayImage) -> Self {
        Self {
            width: img.width as usize,
            height: img.height as usize,
            data: img.data.iter().map(|&v| f32::from(v)).collect(),
        }
    }

    /// Pixel at integer position. Panics when out of bounds.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    /// Bilinear sample with clamp-to-edge.
    #[inline]
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        bilinear(&self.data, self.width, self.height, x, y, |v| v)
    }

    /// Mean and standard deviation of all samples.
    pub fn mean_std(&self) -> (f32, f32) {
        mean_std(&self.data)
    }
}

#[inline]
fn bilinear<T: Copy>(
    data: &[T],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    conv: impl Fn(T) -> f32,
) -> f32 {
    let xf = x.clamp(0.0, (w - 1) as f32);
    let yf = y.clamp(0.0, (h - 1) as f32);
    let x0 = xf as usize; // xf >= 0, so truncation == floor
    let y0 = yf as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = xf - x0 as f32;
    let fy = yf - y0 as f32;
    let r0 = y0 * w;
    let r1 = y1 * w;
    let a = conv(data[r0 + x0]);
    let b = conv(data[r0 + x1]);
    let c = conv(data[r1 + x0]);
    let d = conv(data[r1 + x1]);
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    top + (bot - top) * fy
}

/// Bilinear sample of an 8-bit frame with clamp-to-edge. Returns 0 for an empty image.
#[inline]
pub fn sample_gray(img: &GrayImage, x: f32, y: f32) -> f32 {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 || img.data.len() < w * h {
        return 0.0;
    }
    bilinear(&img.data, w, h, x, y, f32::from)
}

/// Affine sampling grid: sample `(i, j)` maps to frame point `origin + i*ex + j*ey`.
/// Used to cut rotated, scaled ROIs out of a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    /// Frame position of sample (0, 0).
    pub origin: [f32; 2],
    /// Frame displacement per +1 in `i`.
    pub ex: [f32; 2],
    /// Frame displacement per +1 in `j`.
    pub ey: [f32; 2],
    /// Samples along `i`.
    pub width: usize,
    /// Samples along `j`.
    pub height: usize,
}

impl Grid {
    /// Grid of `width x height` samples, `spacing` frame pixels apart, rotated by
    /// `angle` radians (x axis towards `(cos, sin)`), centred on `center`.
    pub fn centered(center: [f32; 2], spacing: f32, angle: f32, width: usize, height: usize) -> Self {
        let (s, c) = angle.sin_cos();
        let ex = [spacing * c, spacing * s];
        let ey = [-spacing * s, spacing * c];
        let hx = (width as f32 - 1.0) * 0.5;
        let hy = (height as f32 - 1.0) * 0.5;
        Self {
            origin: [
                center[0] - hx * ex[0] - hy * ey[0],
                center[1] - hx * ex[1] - hy * ey[1],
            ],
            ex,
            ey,
            width,
            height,
        }
    }

    /// Frame position of (fractional) grid coordinate `(i, j)`.
    #[inline]
    pub fn to_frame(&self, i: f32, j: f32) -> [f32; 2] {
        [
            self.origin[0] + i * self.ex[0] + j * self.ey[0],
            self.origin[1] + i * self.ex[1] + j * self.ey[1],
        ]
    }

    /// Grid coordinate of frame point `p` (inverse of [`Grid::to_frame`]).
    pub fn to_grid(&self, p: [f32; 2]) -> [f32; 2] {
        let dx = p[0] - self.origin[0];
        let dy = p[1] - self.origin[1];
        let det = self.ex[0] * self.ey[1] - self.ex[1] * self.ey[0];
        if det.abs() < 1e-12 {
            return [0.0, 0.0];
        }
        [
            (dx * self.ey[1] - dy * self.ey[0]) / det,
            (self.ex[0] * dy - self.ex[1] * dx) / det,
        ]
    }

    /// Distance in frame pixels between neighbouring samples along `i`.
    pub fn spacing(&self) -> f32 {
        self.ex[0].hypot(self.ex[1])
    }
}

/// Supersampling factor that roughly area-averages when the grid spacing exceeds one
/// frame pixel (anti-aliasing for downscaled ROIs). Capped at 3 to bound cost.
pub fn supersample_for(spacing_px: f32) -> usize {
    (spacing_px.round() as usize).clamp(1, 3)
}

/// Resamples `img` on `grid`, averaging `supersample^2` bilinear taps per output sample.
pub fn resample(img: &GrayImage, grid: &Grid, supersample: usize) -> FloatImage {
    let mut out = FloatImage::new(grid.width, grid.height);
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 || img.data.len() < w * h {
        return out;
    }
    let ss = supersample.max(1);
    let inv = 1.0 / (ss * ss) as f32;
    // Sub-sample offsets in grid units, centred on the sample.
    let mut offs = [[0.0f32; 2]; 9];
    let mut n = 0;
    for sj in 0..ss {
        for si in 0..ss {
            let oi = (si as f32 + 0.5) / ss as f32 - 0.5;
            let oj = (sj as f32 + 0.5) / ss as f32 - 0.5;
            offs[n] = [
                oi * grid.ex[0] + oj * grid.ey[0],
                oi * grid.ex[1] + oj * grid.ey[1],
            ];
            n += 1;
        }
    }
    let offs = &offs[..n];
    for j in 0..grid.height {
        let row = grid.to_frame(0.0, j as f32);
        for i in 0..grid.width {
            let bx = row[0] + i as f32 * grid.ex[0];
            let by = row[1] + i as f32 * grid.ex[1];
            let mut acc = 0.0;
            for o in offs {
                acc += bilinear(&img.data, w, h, bx + o[0], by + o[1], f32::from);
            }
            out.data[j * grid.width + i] = acc * inv;
        }
    }
    out
}

/// Separable Gaussian blur with clamp-to-edge borders. `sigma <= 0` returns a copy.
pub fn gaussian_blur(img: &FloatImage, sigma: f32) -> FloatImage {
    if sigma <= 0.0 || img.width == 0 || img.height == 0 {
        return img.clone();
    }
    let rad = (3.0 * sigma).ceil() as isize;
    let mut k: Vec<f32> = (-rad..=rad)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    let (w, h) = (img.width as isize, img.height as isize);
    let mut tmp = FloatImage::new(img.width, img.height);
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (t, kv) in k.iter().enumerate() {
                let xx = (x + t as isize - rad).clamp(0, w - 1);
                acc += kv * img.data[(y * w + xx) as usize];
            }
            tmp.data[(y * w + x) as usize] = acc;
        }
    }
    let mut out = FloatImage::new(img.width, img.height);
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (t, kv) in k.iter().enumerate() {
                let yy = (y + t as isize - rad).clamp(0, h - 1);
                acc += kv * tmp.data[(yy * w + x) as usize];
            }
            out.data[(y * w + x) as usize] = acc;
        }
    }
    out
}

/// 2x2 box downsample (drops a trailing odd row/column). Sample `(i, j)` of the
/// result sits at `(2i + 0.5, 2j + 0.5)` in the input.
pub fn downsample2(img: &FloatImage) -> FloatImage {
    let w = img.width / 2;
    let h = img.height / 2;
    let mut out = FloatImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let a = img.at(2 * x, 2 * y);
            let b = img.at(2 * x + 1, 2 * y);
            let c = img.at(2 * x, 2 * y + 1);
            let d = img.at(2 * x + 1, 2 * y + 1);
            out.data[y * w + x] = 0.25 * (a + b + c + d);
        }
    }
    out
}

/// Central-difference gradients `(gx, gy)` (one-sided at the borders).
pub fn gradients(img: &FloatImage) -> (FloatImage, FloatImage) {
    let (w, h) = (img.width, img.height);
    let mut gx = FloatImage::new(w, h);
    let mut gy = FloatImage::new(w, h);
    if w < 2 || h < 2 {
        return (gx, gy);
    }
    for y in 0..h {
        for x in 0..w {
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
            gx.data[y * w + x] = (img.at(xr, y) - img.at(xl, y)) / (xr - xl) as f32;
            gy.data[y * w + x] = (img.at(x, yd) - img.at(x, yu)) / (yd - yu) as f32;
        }
    }
    (gx, gy)
}

fn rank_filter(img: &FloatImage, half: usize, take_max: bool) -> FloatImage {
    let (w, h) = (img.width, img.height);
    let pick = |a: f32, b: f32| if take_max { a.max(b) } else { a.min(b) };
    let mut tmp = FloatImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let lo = x.saturating_sub(half);
            let hi = (x + half).min(w - 1);
            let mut v = img.at(lo, y);
            for xx in lo + 1..=hi {
                v = pick(v, img.at(xx, y));
            }
            tmp.data[y * w + x] = v;
        }
    }
    let mut out = FloatImage::new(w, h);
    for y in 0..h {
        let lo = y.saturating_sub(half);
        let hi = (y + half).min(h - 1);
        for x in 0..w {
            let mut v = tmp.at(x, lo);
            for yy in lo + 1..=hi {
                v = pick(v, tmp.at(x, yy));
            }
            out.data[y * w + x] = v;
        }
    }
    out
}

/// Grayscale erosion (min filter) with a `(2*half+1)^2` square.
pub fn erode(img: &FloatImage, half: usize) -> FloatImage {
    rank_filter(img, half, false)
}

/// Grayscale dilation (max filter) with a `(2*half+1)^2` square.
pub fn dilate(img: &FloatImage, half: usize) -> FloatImage {
    rank_filter(img, half, true)
}

/// Grayscale opening (erode then dilate): removes bright structures smaller than the
/// square while keeping the edges of larger ones in place.
pub fn opening(img: &FloatImage, half: usize) -> FloatImage {
    dilate(&erode(img, half), half)
}

/// `p`-th percentile (0..=100) by sorting a copy; fine for ROI-sized data.
pub fn percentile(data: &[f32], p: f32) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let mut v: Vec<f32> = data.to_vec();
    v.sort_unstable_by(f32::total_cmp);
    let idx = ((p / 100.0).clamp(0.0, 1.0) * (v.len() - 1) as f32).round() as usize;
    v[idx]
}

/// Mean and (population) standard deviation.
pub fn mean_std(data: &[f32]) -> (f32, f32) {
    if data.is_empty() {
        return (0.0, 0.0);
    }
    let n = data.len() as f64;
    let mean = data.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = data
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean as f32, var.sqrt() as f32)
}

/// Subtracts the mean and scales to unit Euclidean norm in place. Returns the
/// standard deviation before scaling (0 for a flat patch, which is left all-zero).
pub fn normalize_unit(data: &mut [f32]) -> f32 {
    let (mean, std) = mean_std(data);
    let norm = std * (data.len() as f32).sqrt();
    if norm < 1e-6 {
        data.iter_mut().for_each(|v| *v = 0.0);
        return 0.0;
    }
    data.iter_mut().for_each(|v| *v = (*v - mean) / norm);
    std
}

/// Centred coordinates of a `w x h` grid for plane removal: `(hx, hy, sxx, syy)` with
/// `hx, hy` the grid centre and `sxx = Σ (x-hx)²`, `syy = Σ (y-hy)²` over all samples.
/// On a full grid `1`, `x-hx` and `y-hy` are mutually orthogonal.
pub(crate) fn plane_moments(w: usize, h: usize) -> (f64, f64, f64, f64) {
    let hx = (w as f64 - 1.0) * 0.5;
    let hy = (h as f64 - 1.0) * 0.5;
    let sxx = (0..w).map(|i| (i as f64 - hx).powi(2)).sum::<f64>() * h as f64;
    let syy = (0..h).map(|j| (j as f64 - hy).powi(2)).sum::<f64>() * w as f64;
    (hx, hy, sxx, syy)
}

/// Subtracts the least-squares plane `a + b·x + c·y` of a row-major `w x h` patch
/// (a smooth illumination ramp) and scales the residual to unit Euclidean norm, in
/// place. Returns the residual's standard deviation before scaling (0 for a planar
/// or inconsistent patch, which is left all-zero).
pub fn normalize_plane(data: &mut [f32], w: usize, h: usize) -> f32 {
    let n = w * h;
    if n == 0 || data.len() != n {
        data.iter_mut().for_each(|v| *v = 0.0);
        return 0.0;
    }
    let (hx, hy, sxx, syy) = plane_moments(w, h);
    let (mut s1, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    for (i, &v) in data.iter().enumerate() {
        let v = f64::from(v);
        s1 += v;
        sx += ((i % w) as f64 - hx) * v;
        sy += ((i / w) as f64 - hy) * v;
    }
    let a = s1 / n as f64;
    let b = if sxx > 0.0 { sx / sxx } else { 0.0 };
    let c = if syy > 0.0 { sy / syy } else { 0.0 };
    let mut ss = 0.0f64;
    let mut res = vec![0.0f64; n];
    for (i, (r, &v)) in res.iter_mut().zip(data.iter()).enumerate() {
        *r = f64::from(v) - a - b * ((i % w) as f64 - hx) - c * ((i / w) as f64 - hy);
        ss += *r * *r;
    }
    let norm = ss.sqrt();
    // Also catches NaN.
    if norm.is_nan() || norm < 1e-6 {
        data.iter_mut().for_each(|v| *v = 0.0);
        return 0.0;
    }
    for (d, r) in data.iter_mut().zip(&res) {
        *d = (r / norm) as f32;
    }
    (ss / n as f64).sqrt() as f32
}

/// Rank-based histogram equalisation to 0..=255 (ties share the mean rank).
/// Intended for small patches.
pub fn equalize(img: &FloatImage) -> FloatImage {
    let n = img.data.len();
    let mut out = img.clone();
    if n < 2 {
        return out;
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_unstable_by(|&a, &b| img.data[a].total_cmp(&img.data[b]));
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && img.data[idx[end]] == img.data[idx[start]] {
            end += 1;
        }
        let rank = 0.5 * (start + end - 1) as f32;
        let v = 255.0 * rank / (n - 1) as f32;
        for &k in &idx[start..end] {
            out.data[k] = v;
        }
        start = end;
    }
    out
}

/// Summed-area table with an extra zero row/column, in `f64`.
pub(crate) struct Integral {
    w: usize,
    sum: Vec<f64>,
    sq: Vec<f64>,
    /// Sums of `x·v` and `y·v` (global sample coordinates), for plane moments.
    xs: Vec<f64>,
    ys: Vec<f64>,
}

impl Integral {
    pub(crate) fn new(img: &FloatImage) -> Self {
        let w = img.width + 1;
        let h = img.height + 1;
        let mut sum = vec![0.0; w * h];
        let mut sq = vec![0.0; w * h];
        let mut xs = vec![0.0; w * h];
        let mut ys = vec![0.0; w * h];
        for y in 0..img.height {
            let mut rs = 0.0;
            let mut rq = 0.0;
            let mut rx = 0.0;
            for x in 0..img.width {
                let v = f64::from(img.at(x, y));
                rs += v;
                rq += v * v;
                rx += x as f64 * v;
                let (i, up) = ((y + 1) * w + x + 1, y * w + x + 1);
                sum[i] = sum[up] + rs;
                sq[i] = sq[up] + rq;
                xs[i] = xs[up] + rx;
                ys[i] = ys[up] + y as f64 * rs;
            }
        }
        Self { w, sum, sq, xs, ys }
    }

    /// (sum, sum of squares, Σ x·v, Σ y·v) over the `rw x rh` rectangle at `(x, y)`,
    /// with `x`, `y` the global sample coordinates.
    #[inline]
    pub(crate) fn rect_moments(&self, x: usize, y: usize, rw: usize, rh: usize) -> (f64, f64, f64, f64) {
        let w = self.w;
        let (a, b, c, d) = (y * w + x, y * w + x + rw, (y + rh) * w + x, (y + rh) * w + x + rw);
        let f = |t: &[f64]| t[d] - t[b] - t[c] + t[a];
        (f(&self.sum), f(&self.sq), f(&self.xs), f(&self.ys))
    }
}

/// Sub-sample offset of the vertex of a parabola through `(-1, a), (0, b), (1, c)`,
/// clamped to `[-0.5, 0.5]`. Returns 0 when the points are not a proper maximum.
#[inline]
pub fn parabola_peak(a: f32, b: f32, c: f32) -> f32 {
    let den = a - 2.0 * b + c;
    if den >= -1e-12 {
        return 0.0;
    }
    (0.5 * (a - c) / den).clamp(-0.5, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_roundtrip_and_resample_identity() {
        let g = Grid::centered([10.3, 7.7], 1.7, 0.4, 9, 5);
        let p = g.to_frame(3.25, 1.5);
        let q = g.to_grid(p);
        assert!((q[0] - 3.25).abs() < 1e-4 && (q[1] - 1.5).abs() < 1e-4);
        let c = g.to_frame(4.0, 2.0);
        assert!((c[0] - 10.3).abs() < 1e-4 && (c[1] - 7.7).abs() < 1e-4);

        // Linear ramp image: bilinear sampling of it is exact.
        let mut img = GrayImage::new(40, 30);
        for y in 0..30 {
            for x in 0..40 {
                img.data[y * 40 + x] = (2 * x + 3 * y) as u8;
            }
        }
        let g = Grid::centered([20.0, 15.0], 0.5, 0.3, 11, 7);
        let r = resample(&img, &g, 1);
        for j in 0..7 {
            for i in 0..11 {
                let p = g.to_frame(i as f32, j as f32);
                let want = 2.0 * p[0] + 3.0 * p[1];
                assert!((r.at(i, j) - want).abs() < 1e-3);
            }
        }
        // Supersampling a linear ramp is also exact (symmetric taps).
        let r3 = resample(&img, &g, 3);
        assert!((r3.at(5, 3) - r.at(5, 3)).abs() < 1e-3);
    }

    #[test]
    fn blur_preserves_mean_and_opening_removes_spot() {
        let mut img = FloatImage::new(21, 21);
        img.data.iter_mut().for_each(|v| *v = 50.0);
        img.data[10 * 21 + 10] = 250.0;
        let b = gaussian_blur(&img, 1.2);
        let (m0, _) = img.mean_std();
        let (m1, _) = b.mean_std();
        assert!((m0 - m1).abs() < 0.5);
        assert!(b.at(10, 10) < 120.0);
        let o = opening(&img, 1);
        assert!((o.at(10, 10) - 50.0).abs() < 1e-6);
    }

    #[test]
    fn parabola_and_normalize() {
        // f(x) = -(x - 0.3)^2
        let f = |x: f32| -(x - 0.3) * (x - 0.3);
        assert!((parabola_peak(f(-1.0), f(0.0), f(1.0)) - 0.3).abs() < 1e-5);
        let mut d = vec![1.0, 2.0, 3.0, 4.0];
        normalize_unit(&mut d);
        let s: f32 = d.iter().sum();
        let n: f32 = d.iter().map(|v| v * v).sum();
        assert!(s.abs() < 1e-5 && (n - 1.0).abs() < 1e-5);
        let e = equalize(&FloatImage {
            width: 4,
            height: 1,
            data: vec![10.0, 5.0, 10.0, 100.0],
        });
        assert_eq!(e.data, vec![127.5, 0.0, 127.5, 255.0]);
    }
}
