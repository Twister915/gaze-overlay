//! Input frames and resampling (bilinear, with box supersampling when shrinking).

use gaze_types::GrayImage;

use crate::geometry::RotatedRect;

/// A camera frame. Grayscale today; RGB is accepted so a colour capture path can be plugged in
/// without an API change (the model was trained on RGB, see [`crate::LandmarkDetector`]).
#[derive(Debug, Clone, Copy)]
pub enum Frame<'a> {
    /// 8-bit luma. Replicated into the three model channels.
    Gray(&'a GrayImage),
    /// Interleaved 8-bit RGB (R, G, B per pixel), row-major, tightly packed
    /// (`data.len() == width * height * 3`).
    Rgb {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Pixel data.
        data: &'a [u8],
    },
    /// Planar Y'CbCr 4:2:0 as the camera delivers it (NV12 de-interleaved): full-resolution luma
    /// and two chroma planes of `ceil(width / 2) x ceil(height / 2)` whose sample `(x, y)` covers
    /// luma pixels `2x..2x+1, 2y..2y+1`. BT.601 limited range (16..235 / 16..240, 128 = no
    /// colour). Converted to RGB only where the model's crop samples it (no full-frame pass).
    Yuv420 {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Luma plane, `width * height` bytes.
        y: &'a [u8],
        /// Cb plane.
        u: &'a [u8],
        /// Cr plane.
        v: &'a [u8],
    },
}

/// BT.601 limited-range Y'CbCr code values to full-range RGB (0..=255, unclamped floats).
#[inline]
pub fn yuv_to_rgb(y: f32, u: f32, v: f32) -> [f32; 3] {
    let yy = 1.164 * (y - 16.0);
    let (cb, cr) = (u - 128.0, v - 128.0);
    [(yy + 1.596 * cr).clamp(0.0, 255.0), (yy - 0.392 * cb - 0.813 * cr).clamp(0.0, 255.0), (yy + 2.017 * cb).clamp(0.0, 255.0)]
}

impl<'a> From<&'a GrayImage> for Frame<'a> {
    fn from(g: &'a GrayImage) -> Self {
        Frame::Gray(g)
    }
}

impl Frame<'_> {
    /// Width in pixels.
    pub fn width(&self) -> u32 {
        match self {
            Frame::Gray(g) => g.width,
            Frame::Rgb { width, .. } | Frame::Yuv420 { width, .. } => *width,
        }
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        match self {
            Frame::Gray(g) => g.height,
            Frame::Rgb { height, .. } | Frame::Yuv420 { height, .. } => *height,
        }
    }

    /// Checks that the buffer matches the stated size.
    pub fn validate(&self) -> Result<(), String> {
        let (w, h) = (self.width() as usize, self.height() as usize);
        if w == 0 || h == 0 {
            return Err(format!("empty frame {w}x{h}"));
        }
        let (len, bpp) = match self {
            Frame::Gray(g) => (g.data.len(), 1),
            Frame::Rgb { data, .. } => (data.len(), 3),
            Frame::Yuv420 { y, u, v, .. } => {
                let need = w.div_ceil(2) * h.div_ceil(2);
                if u.len() != need || v.len() != need {
                    return Err(format!("{w}x{h} frame needs chroma planes of {need} bytes, got {} and {}", u.len(), v.len()));
                }
                (y.len(), 1)
            }
        };
        let need = w.checked_mul(h).and_then(|n| n.checked_mul(bpp)).ok_or("frame size overflows")?;
        if len != need {
            return Err(format!("{w}x{h} frame needs {need} bytes, got {len}"));
        }
        Ok(())
    }

    /// Bilinear sample at index coordinates `(x, y)`, border replicated; returns `[r, g, b]` in
    /// 0..=255 (all equal for gray frames).
    #[inline]
    pub(crate) fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        match self {
            Frame::Gray(g) => {
                let v = bilinear::<1>(&g.data, g.width as usize, g.height as usize, x, y)[0];
                [v, v, v]
            }
            Frame::Rgb { width, height, data } => bilinear::<3>(data, *width as usize, *height as usize, x, y),
            Frame::Yuv420 { width, height, y: yp, u, v } => {
                let (w, h) = (*width as usize, *height as usize);
                let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
                let (cx, cy) = ((x - 0.5) * 0.5, (y - 0.5) * 0.5);
                yuv_to_rgb(bilinear::<1>(yp, w, h, x, y)[0], bilinear::<1>(u, cw, ch, cx, cy)[0], bilinear::<1>(v, cw, ch, cx, cy)[0])
            }
        }
    }

    /// Bilinear luma sample (Rec. 601 weights for RGB).
    #[inline]
    pub(crate) fn sample_luma(&self, x: f32, y: f32) -> f32 {
        match self {
            Frame::Gray(g) => bilinear::<1>(&g.data, g.width as usize, g.height as usize, x, y)[0],
            Frame::Rgb { .. } => {
                let [r, g, b] = self.sample(x, y);
                0.299 * r + 0.587 * g + 0.114 * b
            }
            // The RGB path's luma without converting chroma.
            Frame::Yuv420 { width, height, y: yp, .. } => (1.164 * (bilinear::<1>(yp, *width as usize, *height as usize, x, y)[0] - 16.0)).clamp(0.0, 255.0),
        }
    }
}

/// Bilinear interpolation of a `C`-channel 8-bit image at index coordinates, clamped to the border.
#[inline]
fn bilinear<const C: usize>(data: &[u8], w: usize, h: usize, x: f32, y: f32) -> [f32; C] {
    let xc = x.clamp(0.0, (w - 1) as f32);
    let yc = y.clamp(0.0, (h - 1) as f32);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = xc - x0 as f32;
    let fy = yc - y0 as f32;
    let mut out = [0.0f32; C];
    let (r0, r1) = (y0 * w, y1 * w);
    for (c, o) in out.iter_mut().enumerate() {
        let p00 = data[(r0 + x0) * C + c] as f32;
        let p01 = data[(r0 + x1) * C + c] as f32;
        let p10 = data[(r1 + x0) * C + c] as f32;
        let p11 = data[(r1 + x1) * C + c] as f32;
        let top = p00 + (p01 - p00) * fx;
        let bot = p10 + (p11 - p10) * fx;
        *o = top + (bot - top) * fy;
    }
    out
}

/// Number of taps per axis used to box-filter one output pixel that covers `footprint` source
/// pixels: plain bilinear when enlarging or nearly 1:1, otherwise `ceil(footprint)` (max 8).
#[inline]
pub(crate) fn taps_for(footprint: f32) -> usize {
    if footprint <= 1.25 { 1 } else { (footprint.ceil() as usize).min(8) }
}

/// Resamples `rect` into a planar NCHW float tensor of `3 x n x n`, values scaled by `1/255`
/// (the model's `[0, 1]` range), channel order R, G, B. `out.len()` must be `3 * n * n`.
///
/// Tensor pixel `(i, j)` covers the crop extent `[i/n, (i+1)/n] x [j/n, (j+1)/n]`; it is the mean
/// of `k x k` bilinear taps spread over that footprint (an area filter when shrinking).
pub fn sample_crop_nchw(frame: &Frame<'_>, rect: &RotatedRect, n: usize, out: &mut [f32]) {
    sample_crop_nchw_with_taps(frame, rect, n, 8, out);
}

/// [`sample_crop_nchw`] with at most `max_taps` taps per axis (the cost is `taps²` bilinear
/// samples per output pixel; the detector uses [`crate::DetectorOptions::max_crop_taps`]).
pub fn sample_crop_nchw_with_taps(frame: &Frame<'_>, rect: &RotatedRect, n: usize, max_taps: usize, out: &mut [f32]) {
    assert_eq!(out.len(), 3 * n * n, "output buffer must be 3*n*n");
    let step = rect.size / n as f32;
    let (eu, ev) = rect.axes();
    let k = taps_for(step).min(max_taps.max(1));
    let inv_taps = 1.0 / (k * k) as f32 / 255.0;
    // Image position of the crop extent's corner (u = v = 0).
    let ox = rect.cx - 0.5 * rect.size * (eu[0] + ev[0]);
    let oy = rect.cy - 0.5 * rect.size * (eu[1] + ev[1]);
    let plane = n * n;
    if let Frame::Yuv420 { width, height, y: yp, u, v } = *frame {
        // Luma area-filtered like the other paths; chroma (half resolution, smooth) taken once at
        // the footprint centre, then converted (linear, so converting the mean luma equals the
        // mean of converted taps up to clamping).
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        for j in 0..n {
            for i in 0..n {
                let mut acc = 0.0f32;
                for tj in 0..k {
                    let b = (j as f32 + (tj as f32 + 0.5) / k as f32) * step;
                    for ti in 0..k {
                        let a = (i as f32 + (ti as f32 + 0.5) / k as f32) * step;
                        acc += bilinear::<1>(yp, w, h, ox + a * eu[0] + b * ev[0], oy + a * eu[1] + b * ev[1])[0];
                    }
                }
                let (a, b) = ((i as f32 + 0.5) * step, (j as f32 + 0.5) * step);
                let (cx, cy) = ((ox + a * eu[0] + b * ev[0] - 0.5) * 0.5, (oy + a * eu[1] + b * ev[1] - 0.5) * 0.5);
                let rgb = yuv_to_rgb(acc / (k * k) as f32, bilinear::<1>(u, cw, ch, cx, cy)[0], bilinear::<1>(v, cw, ch, cx, cy)[0]);
                let idx = j * n + i;
                out[idx] = rgb[0] / 255.0;
                out[plane + idx] = rgb[1] / 255.0;
                out[2 * plane + idx] = rgb[2] / 255.0;
            }
        }
        return;
    }
    let gray = matches!(frame, Frame::Gray(_));
    for j in 0..n {
        for i in 0..n {
            let mut acc = [0.0f32; 3];
            for tj in 0..k {
                let b = (j as f32 + (tj as f32 + 0.5) / k as f32) * step;
                for ti in 0..k {
                    let a = (i as f32 + (ti as f32 + 0.5) / k as f32) * step;
                    let x = ox + a * eu[0] + b * ev[0];
                    let y = oy + a * eu[1] + b * ev[1];
                    if gray {
                        acc[0] += frame.sample_luma(x, y);
                    } else {
                        let s = frame.sample(x, y);
                        acc[0] += s[0];
                        acc[1] += s[1];
                        acc[2] += s[2];
                    }
                }
            }
            let idx = j * n + i;
            if gray {
                out[idx] = acc[0] * inv_taps;
            } else {
                out[idx] = acc[0] * inv_taps;
                out[plane + idx] = acc[1] * inv_taps;
                out[2 * plane + idx] = acc[2] * inv_taps;
            }
        }
    }
    if gray {
        let (r, gb) = out.split_at_mut(plane);
        gb[..plane].copy_from_slice(r);
        gb[plane..].copy_from_slice(r);
    }
}

/// Resamples a `w x h` luma patch whose pixel `(i, j)` centre lies at
/// `origin + i * du + j * dv` (image index coordinates), area-filtered when shrinking.
pub(crate) fn sample_patch_luma(frame: &Frame<'_>, origin: [f32; 2], du: [f32; 2], dv: [f32; 2], w: usize, h: usize, out: &mut [f32]) {
    debug_assert_eq!(out.len(), w * h);
    let footprint = (du[0].hypot(du[1])).max(dv[0].hypot(dv[1]));
    let k = taps_for(footprint);
    let inv = 1.0 / (k * k) as f32;
    for j in 0..h {
        for i in 0..w {
            let mut acc = 0.0;
            for tj in 0..k {
                let b = j as f32 + (tj as f32 + 0.5) / k as f32 - 0.5;
                for ti in 0..k {
                    let a = i as f32 + (ti as f32 + 0.5) / k as f32 - 0.5;
                    acc += frame.sample_luma(origin[0] + a * du[0] + b * dv[0], origin[1] + a * du[1] + b * dv[1]);
                }
            }
            out[j * w + i] = acc * inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: u32, h: u32) -> GrayImage {
        let data = (0..h).flat_map(|y| (0..w).map(move |x| ((x * 3 + y * 5) % 256) as u8)).collect();
        GrayImage::from_raw(w, h, data).unwrap()
    }

    #[test]
    fn validate_sizes() {
        let g = GrayImage::new(4, 3);
        assert!(Frame::from(&g).validate().is_ok());
        let bad = GrayImage { width: 4, height: 3, data: vec![0; 5] };
        assert!(Frame::Gray(&bad).validate().is_err());
        assert!(Frame::Rgb { width: 2, height: 2, data: &[0; 12] }.validate().is_ok());
        assert!(Frame::Rgb { width: 2, height: 2, data: &[0; 4] }.validate().is_err());
        assert!(Frame::Gray(&GrayImage::new(0, 3)).validate().is_err());
        let (y, c) = ([0u8; 15], [128u8; 6]);
        assert!(Frame::Yuv420 { width: 5, height: 3, y: &y, u: &c, v: &c }.validate().is_ok());
        assert!(Frame::Yuv420 { width: 5, height: 3, y: &y, u: &c[..4], v: &c }.validate().is_err());
    }

    #[test]
    fn yuv_samples_like_the_converted_rgb_frame() {
        // Luma ramp with a chroma pattern; the crop-local conversion must equal converting the
        // whole frame first (chroma replicated over 2x2) at pixel centres.
        let (w, h) = (8usize, 6usize);
        let y: Vec<u8> = (0..w * h).map(|i| (40 + 3 * i) as u8).collect();
        let u: Vec<u8> = (0..12).map(|i| (100 + 7 * i) as u8).collect();
        let v: Vec<u8> = (0..12).map(|i| (160 - 5 * i) as u8).collect();
        let f = Frame::Yuv420 { width: w as u32, height: h as u32, y: &y, u: &u, v: &v };
        assert!(f.validate().is_ok());
        for (cx, cy) in [(0usize, 0usize), (2, 1), (3, 2)] {
            // At a 2x2 block centre the chroma sample is exact and the luma is the block mean.
            let yb = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|&(i, j)| f32::from(y[(2 * cy + j) * w + 2 * cx + i])).sum::<f32>() / 4.0;
            let want = yuv_to_rgb(yb, f32::from(u[cy * 4 + cx]), f32::from(v[cy * 4 + cx]));
            let got = f.sample(2.0 * cx as f32 + 0.5, 2.0 * cy as f32 + 0.5);
            for c in 0..3 {
                assert!((got[c] - want[c]).abs() < 1e-3, "{cx},{cy} channel {c}: {got:?} vs {want:?}");
            }
        }        // Luma path equals the RGB path's Rec. 601 luma for grey (neutral chroma) pixels.
        let n = [128u8; 12];
        let g = Frame::Yuv420 { width: w as u32, height: h as u32, y: &y, u: &n, v: &n };
        let [r, gg, b] = g.sample(3.0, 2.0);
        assert!((g.sample_luma(3.0, 2.0) - (0.299 * r + 0.587 * gg + 0.114 * b)).abs() < 1e-3);
    }

    #[test]
    fn bilinear_exact_on_linear_ramp_and_clamped() {
        let img = ramp(40, 30);
        let f = Frame::from(&img);
        // Ramp is linear (no wrap below x*3+y*5 < 256): bilinear reproduces it exactly.
        for &(x, y) in &[(1.0f32, 1.0f32), (2.25, 3.5), (10.75, 7.125)] {
            assert!((f.sample_luma(x, y) - (3.0 * x + 5.0 * y)).abs() < 1e-3, "{x} {y}");
        }
        // Outside: replicated border.
        assert_eq!(f.sample_luma(-5.0, 0.0), 0.0);
        assert_eq!(f.sample_luma(-5.0, -9.0), f.sample_luma(0.0, 0.0));
    }

    #[test]
    fn crop_identity_and_channels() {
        // A crop exactly covering a 16x16 image at 1:1 reproduces the pixels.
        let img = ramp(16, 16);
        let rect = RotatedRect { cx: 7.5, cy: 7.5, size: 16.0, angle: 0.0 };
        let mut out = vec![0.0; 3 * 16 * 16];
        sample_crop_nchw(&Frame::from(&img), &rect, 16, &mut out);
        for j in 0..16 {
            for i in 0..16 {
                let want = img.data[j * 16 + i] as f32 / 255.0;
                for c in 0..3 {
                    assert!((out[c * 256 + j * 16 + i] - want).abs() < 1e-6);
                }
            }
        }
        // RGB path keeps channel order.
        let rgb: Vec<u8> = (0..16 * 16).flat_map(|_| [10u8, 20, 30]).collect();
        let f = Frame::Rgb { width: 16, height: 16, data: &rgb };
        sample_crop_nchw(&f, &rect, 16, &mut out);
        assert!((out[5] - 10.0 / 255.0).abs() < 1e-6);
        assert!((out[256 + 5] - 20.0 / 255.0).abs() < 1e-6);
        assert!((out[512 + 5] - 30.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn crop_rotation_and_area_filter() {
        // Image with one bright pixel at index (30, 10).
        let mut img = GrayImage::new(64, 64);
        img.data[10 * 64 + 30] = 255;
        // 90-degree crop centred on the pixel: +u runs along image +y, so the bright pixel
        // stays at the centre and an offset along image +x shows up at -v.
        let rect = RotatedRect { cx: 30.0, cy: 10.0, size: 9.0, angle: std::f32::consts::FRAC_PI_2 };
        let mut out = vec![0.0; 3 * 9 * 9];
        sample_crop_nchw(&Frame::from(&img), &rect, 9, &mut out);
        assert!((out[4 * 9 + 4] - 1.0).abs() < 1e-6);
        let rect2 = RotatedRect { cx: 31.0, cy: 10.0, ..rect };
        sample_crop_nchw(&Frame::from(&img), &rect2, 9, &mut out);
        // Image x = 30 is one pixel left of the centre, i.e. v = centre + 1 row (ev = (-1, 0)).
        assert!((out[5 * 9 + 4] - 1.0).abs() < 1e-6, "{:?}", &out[..81]);
        // Shrinking 4:1 averages: a 64x64 checkerboard becomes uniform grey.
        let cb: Vec<u8> = (0..64 * 64).map(|i| if (i % 64 + i / 64) % 2 == 0 { 255 } else { 0 }).collect();
        let cb = GrayImage::from_raw(64, 64, cb).unwrap();
        let rect = RotatedRect { cx: 31.5, cy: 31.5, size: 64.0, angle: 0.0 };
        let mut out = vec![0.0; 3 * 16 * 16];
        sample_crop_nchw(&Frame::from(&cb), &rect, 16, &mut out);
        assert!(out.iter().all(|&v| (v - 0.5).abs() < 0.02), "{:?}", &out[..16]);
    }

    #[test]
    fn taps() {
        assert_eq!(taps_for(0.3), 1);
        assert_eq!(taps_for(1.2), 1);
        assert_eq!(taps_for(1.9), 2);
        assert_eq!(taps_for(2.1), 3);
        assert_eq!(taps_for(100.0), 8);
    }
}
