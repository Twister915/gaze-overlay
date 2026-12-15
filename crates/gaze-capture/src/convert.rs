//! Pure pixel-format conversions to 8-bit luminance.
//!
//! Every function here works on byte slices only (no Windows calls), validates the whole layout
//! before touching any pixel, and returns [`ConvertError`] for undersized buffers or impossible
//! strides instead of panicking.
//!
//! # Stride convention
//!
//! A [`PlaneLayout`] gives the byte `offset` of the **top-left pixel** inside the slice and the
//! signed `stride`: the byte distance from the start of one image row to the start of the row
//! *below* it. A negative stride means a bottom-up image (the top row has the highest address),
//! which is exactly the Media Foundation `MF_MT_DEFAULT_STRIDE` / `IMF2DBuffer` pitch convention.
//! Use [`PlaneLayout::from_stride`] for a contiguous buffer whose lowest address is `src[0]`.
//!
//! # Luma values
//!
//! For YUV sources the output is the raw Y' code value (usually limited range 16..=235, exactly
//! what the camera produced); for RGB sources it is BT.601 luma computed from full-range RGB.

use crate::error::ConvertError;
use gaze_types::GrayImage;

/// How luminance is stored in one row of a source format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LumaLayout {
    /// One luma byte per pixel: the Y plane of NV12 / NV21 / I420 / YV12, or 8-bit gray (L8).
    Planar8,
    /// Packed 4:2:2 `Y0 U Y1 V` (YUY2 / YUYV): luma at even bytes.
    Yuyv,
    /// Packed 4:2:2 `U Y0 V Y1` (UYVY): luma at odd bytes.
    Uyvy,
    /// 32-bit `B G R X` / `B G R A` in memory (MF `RGB32` / `ARGB32`).
    Bgrx32,
    /// 24-bit `B G R` in memory (MF `RGB24`).
    Bgr24,
}

impl LumaLayout {
    /// Bytes one row of `width` pixels occupies (the minimum valid `|stride|`).
    pub fn row_bytes(self, width: u32) -> Option<usize> {
        let w = width as usize;
        match self {
            LumaLayout::Planar8 => Some(w),
            LumaLayout::Yuyv | LumaLayout::Uyvy => w.checked_mul(2),
            LumaLayout::Bgrx32 => w.checked_mul(4),
            LumaLayout::Bgr24 => w.checked_mul(3),
        }
    }
}

/// Position of an image's rows inside a byte slice. See the [module docs](self).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneLayout {
    /// Byte offset of the first byte of the top row.
    pub offset: usize,
    /// Signed byte distance from one row to the row below it (negative = bottom-up).
    pub stride: isize,
}

impl PlaneLayout {
    /// Layout of a contiguous buffer starting at the lowest address, for a (possibly negative)
    /// stride: a positive stride puts the top row at offset 0; a negative stride puts it at
    /// `(height - 1) * |stride|`. Returns `None` on overflow or zero height.
    pub fn from_stride(stride: isize, height: u32) -> Option<Self> {
        if height == 0 {
            return None;
        }
        let offset = if stride < 0 {
            (height as usize - 1).checked_mul(stride.unsigned_abs())?
        } else {
            0
        };
        Some(Self { offset, stride })
    }
}

/// Validates a layout and returns the (top-row start, row bytes) pair.
fn validate(
    layout: LumaLayout,
    src_len: usize,
    width: u32,
    height: u32,
    plane: PlaneLayout,
) -> Result<(isize, usize), ConvertError> {
    if width == 0 || height == 0 {
        return Err(ConvertError::InvalidDimensions { width, height });
    }
    let row_bytes = layout.row_bytes(width).ok_or(ConvertError::InvalidDimensions { width, height })?;
    validate_rows(src_len, width, height, row_bytes, plane)
}

/// Checks that `height` rows of `row_bytes` bytes at `plane` lie inside `src_len` bytes.
/// `width`/`height` only label errors. Returns the (top-row start, row bytes) pair.
fn validate_rows(
    src_len: usize,
    width: u32,
    height: u32,
    row_bytes: usize,
    plane: PlaneLayout,
) -> Result<(isize, usize), ConvertError> {
    let bad_dims = ConvertError::InvalidDimensions { width, height };
    if width == 0 || height == 0 || row_bytes == 0 {
        return Err(bad_dims);
    }
    if plane.stride.unsigned_abs() < row_bytes {
        return Err(ConvertError::InvalidStride { stride: plane.stride, row_bytes });
    }
    let first = isize::try_from(plane.offset).map_err(|_| ConvertError::BufferTooSmall {
        needed: plane.offset,
        actual: src_len,
    })?;
    let span = isize::try_from(height - 1)
        .ok()
        .and_then(|h| h.checked_mul(plane.stride))
        .ok_or(bad_dims.clone())?;
    let last = first.checked_add(span).ok_or(bad_dims.clone())?;
    let (lo, hi) = (first.min(last), first.max(last));
    if lo < 0 {
        return Err(ConvertError::InvalidOffset { offset: plane.offset, stride: plane.stride });
    }
    let needed = (hi as usize).checked_add(row_bytes).ok_or(bad_dims)?;
    if needed > src_len {
        return Err(ConvertError::BufferTooSmall { needed, actual: src_len });
    }
    Ok((first, row_bytes))
}

/// Extracts luminance from `src` into `out` (resized to `width * height`, allocation reused).
///
/// This is the single entry point all format-specific helpers use.
pub fn luma_into(
    layout: LumaLayout,
    src: &[u8],
    width: u32,
    height: u32,
    plane: PlaneLayout,
    out: &mut Vec<u8>,
) -> Result<(), ConvertError> {
    let (first, row_bytes) = validate(layout, src.len(), width, height, plane)?;
    let w = width as usize;
    out.clear();
    out.reserve(w * height as usize);
    for y in 0..height as usize {
        // In bounds: validate() checked the first and last rows, and rows are monotonic.
        let start = (first + y as isize * plane.stride) as usize;
        let row = &src[start..start + row_bytes];
        match layout {
            LumaLayout::Planar8 => out.extend_from_slice(&row[..w]),
            LumaLayout::Yuyv => out.extend(row.as_chunks::<2>().0.iter().map(|p| p[0])),
            LumaLayout::Uyvy => out.extend(row.as_chunks::<2>().0.iter().map(|p| p[1])),
            LumaLayout::Bgrx32 => out.extend(row.as_chunks::<4>().0.iter().map(|p| bgr_luma(p[0], p[1], p[2]))),
            LumaLayout::Bgr24 => out.extend(row.as_chunks::<3>().0.iter().map(|p| bgr_luma(p[0], p[1], p[2]))),
        }
    }
    debug_assert_eq!(out.len(), w * height as usize);
    Ok(())
}

/// BT.601 luma, integer weights summing to 256: 0.299 R + 0.587 G + 0.114 B.
#[inline]
fn bgr_luma(b: u8, g: u8, r: u8) -> u8 {
    ((77 * r as u32 + 150 * g as u32 + 29 * b as u32 + 128) >> 8) as u8
}

fn to_image(
    layout: LumaLayout,
    src: &[u8],
    width: u32,
    height: u32,
    stride: isize,
) -> Result<GrayImage, ConvertError> {
    let plane = PlaneLayout::from_stride(stride, height)
        .ok_or(ConvertError::InvalidDimensions { width, height })?;
    let mut data = Vec::new();
    luma_into(layout, src, width, height, plane, &mut data)?;
    Ok(GrayImage { width, height, data })
}

/// NV12 (also NV21 / I420 / YV12: any format whose first plane is 8-bit Y) → gray.
///
/// `src` starts at the lowest address of the buffer; `stride` is the Y-plane stride (≥ width).
/// Only the Y plane is read, so a buffer only needs to hold the luma rows.
pub fn nv12_to_gray(src: &[u8], width: u32, height: u32, stride: isize) -> Result<GrayImage, ConvertError> {
    to_image(LumaLayout::Planar8, src, width, height, stride)
}

/// YUY2 (`Y0 U Y1 V`) → gray. `stride` ≥ `2 * width` bytes.
pub fn yuy2_to_gray(src: &[u8], width: u32, height: u32, stride: isize) -> Result<GrayImage, ConvertError> {
    to_image(LumaLayout::Yuyv, src, width, height, stride)
}

/// UYVY (`U Y0 V Y1`) → gray. `stride` ≥ `2 * width` bytes.
pub fn uyvy_to_gray(src: &[u8], width: u32, height: u32, stride: isize) -> Result<GrayImage, ConvertError> {
    to_image(LumaLayout::Uyvy, src, width, height, stride)
}

/// RGB32 / ARGB32 (`B G R X` bytes) → gray. A negative `stride` means bottom-up rows.
pub fn bgra_to_gray(src: &[u8], width: u32, height: u32, stride: isize) -> Result<GrayImage, ConvertError> {
    to_image(LumaLayout::Bgrx32, src, width, height, stride)
}

/// RGB24 (`B G R` bytes) → gray. A negative `stride` means bottom-up rows.
pub fn bgr24_to_gray(src: &[u8], width: u32, height: u32, stride: isize) -> Result<GrayImage, ConvertError> {
    to_image(LumaLayout::Bgr24, src, width, height, stride)
}

// ---------------------------------------------------------------------------------------------
// Chroma (colour) planes.

/// The two colour-difference planes of a frame at 4:2:0 resolution: `U` (Cb) and `V` (Cr), each
/// `ceil(width / 2) x ceil(height / 2)` with tightly packed rows. Raw code values as the camera
/// produced them (usually limited range 16..=240, 128 = no colour). Sample `(x, y)` covers luma
/// pixels `(2x..2x+1, 2y..2y+1)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ChromaPlanes {
    /// Cb plane.
    pub u: GrayImage,
    /// Cr plane.
    pub v: GrayImage,
}

/// Size of each chroma plane for a `width x height` luma image (4:2:0: halved, rounded up).
pub fn chroma_size(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(2), height.div_ceil(2))
}

/// De-interleaves the NV12 `U V U V ...` plane (`V U ...` for NV21 with `swap_uv`) into separate
/// planes. `width`/`height` are the **luma** size of the visible image; `uv` locates the visible
/// area's top-left `U V` pair and the UV plane's signed stride (see [`nv12_uv_plane`]). The output
/// vectors are resized to [`chroma_size`] (allocations reused).
pub fn nv12_chroma_into(
    src: &[u8],
    width: u32,
    height: u32,
    uv: PlaneLayout,
    swap_uv: bool,
    u_out: &mut Vec<u8>,
    v_out: &mut Vec<u8>,
) -> Result<(), ConvertError> {
    if width == 0 || height == 0 {
        return Err(ConvertError::InvalidDimensions { width, height });
    }
    let (cw, ch) = chroma_size(width, height);
    let row_bytes = (cw as usize).checked_mul(2).ok_or(ConvertError::InvalidDimensions { width, height })?;
    let (first, row_bytes) = validate_rows(src.len(), cw, ch, row_bytes, uv)?;
    let n = cw as usize * ch as usize;
    u_out.clear();
    v_out.clear();
    u_out.reserve(n);
    v_out.reserve(n);
    for y in 0..ch as usize {
        // In bounds: validate_rows() checked the first and last rows; rows are monotonic.
        let start = (first + y as isize * uv.stride) as usize;
        let row = &src[start..start + row_bytes];
        for p in row.as_chunks::<2>().0 {
            let (a, b) = if swap_uv { (p[1], p[0]) } else { (p[0], p[1]) };
            u_out.push(a);
            v_out.push(b);
        }
    }
    debug_assert_eq!(u_out.len(), n);
    Ok(())
}

/// Where the UV plane of an NV12 buffer starts, given the **coded** luma plane (`luma.offset` =
/// top row of the whole coded frame), the coded height and the visible area's top-left pixel.
///
/// * Positive stride: the UV plane directly follows the `coded_height` luma rows, same stride.
/// * Negative stride (bottom-up storage, which cameras do not normally produce): the UV plane
///   follows the luma plane in memory and is bottom-up too, so its top row is its highest row.
/// * The crop offsets must be even (a chroma sample covers 2x2 luma pixels); odd offsets are an
///   [`ConvertError::InvalidOffset`].
pub fn nv12_uv_plane(luma: PlaneLayout, coded_height: u32, crop_x: u32, crop_y: u32) -> Result<PlaneLayout, ConvertError> {
    let bad = ConvertError::InvalidOffset { offset: luma.offset, stride: luma.stride };
    if crop_x % 2 != 0 || crop_y % 2 != 0 || coded_height == 0 {
        return Err(bad);
    }
    let s = luma.stride;
    let a = s.unsigned_abs();
    let coded_ch = coded_height.div_ceil(2) as usize;
    let base = isize::try_from(luma.offset).map_err(|_| bad.clone())?;
    let top = if s >= 0 {
        isize::try_from(coded_height as usize).ok().and_then(|h| h.checked_mul(s)).and_then(|d| base.checked_add(d))
    } else {
        // Luma block ends one row above (in memory: after) its top row; the UV block's top row
        // is its last memory row.
        coded_ch
            .checked_sub(1)
            .and_then(|r| r.checked_mul(a))
            .and_then(|d| d.checked_add(a))
            .and_then(|d| isize::try_from(d).ok())
            .and_then(|d| base.checked_add(d))
    };
    let dy = isize::try_from(crop_y / 2).ok().and_then(|y| y.checked_mul(s));
    let offset = top
        .zip(dy)
        .and_then(|(t, dy)| t.checked_add(dy))
        .and_then(|o| o.checked_add(crop_x as isize))
        .and_then(|o| usize::try_from(o).ok())
        .ok_or(bad)?;
    Ok(PlaneLayout { offset, stride: s })
}

/// NV12 (a whole contiguous buffer: `height` luma rows then the UV rows, both with `stride`) →
/// chroma planes. A negative stride follows the convention of [`nv12_uv_plane`].
pub fn nv12_to_chroma(src: &[u8], width: u32, height: u32, stride: isize) -> Result<ChromaPlanes, ConvertError> {
    let luma = PlaneLayout::from_stride(stride, height).ok_or(ConvertError::InvalidDimensions { width, height })?;
    let uv = nv12_uv_plane(luma, height, 0, 0)?;
    let (cw, chh) = chroma_size(width, height);
    let (mut u, mut v) = (Vec::new(), Vec::new());
    nv12_chroma_into(src, width, height, uv, false, &mut u, &mut v)?;
    Ok(ChromaPlanes { u: GrayImage { width: cw, height: chh, data: u }, v: GrayImage { width: cw, height: chh, data: v } })
}

/// Packed 4:2:2 (`layout` = [`LumaLayout::Yuyv`] or [`LumaLayout::Uyvy`]) → 4:2:0-style planes:
/// each macropixel gives one U and one V sample, and vertically adjacent row pairs are averaged
/// (rounding half up; a last odd row is used alone). `plane` locates the visible top-left
/// macropixel. Other layouts are [`ConvertError::InvalidDimensions`].
pub fn packed422_chroma_into(
    layout: LumaLayout,
    src: &[u8],
    width: u32,
    height: u32,
    plane: PlaneLayout,
    u_out: &mut Vec<u8>,
    v_out: &mut Vec<u8>,
) -> Result<(), ConvertError> {
    let (ui, vi) = match layout {
        LumaLayout::Yuyv => (1, 3),
        LumaLayout::Uyvy => (0, 2),
        _ => return Err(ConvertError::InvalidDimensions { width, height }),
    };
    if width == 0 || height == 0 {
        return Err(ConvertError::InvalidDimensions { width, height });
    }
    let (cw, ch) = chroma_size(width, height);
    // An odd width still needs its last (half-used) macropixel for the chroma.
    let row_bytes = (cw as usize).checked_mul(4).ok_or(ConvertError::InvalidDimensions { width, height })?;
    let (first, row_bytes) = validate_rows(src.len(), width, height, row_bytes, plane)?;
    let row_at = |y: usize| {
        let start = (first + y as isize * plane.stride) as usize;
        &src[start..start + row_bytes]
    };
    u_out.clear();
    v_out.clear();
    u_out.reserve(cw as usize * ch as usize);
    v_out.reserve(cw as usize * ch as usize);
    for cy in 0..ch as usize {
        let r0 = row_at(2 * cy);
        let r1 = if 2 * cy + 1 < height as usize { row_at(2 * cy + 1) } else { r0 };
        for (a, b) in r0.as_chunks::<4>().0.iter().zip(r1.as_chunks::<4>().0) {
            u_out.push((u16::from(a[ui]) + u16::from(b[ui])).div_ceil(2) as u8);
            v_out.push((u16::from(a[vi]) + u16::from(b[vi])).div_ceil(2) as u8);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a top-down buffer with `stride` bytes per row filled by `f(x_byte, y)`, padding = 0xEE.
    fn buf(row_bytes: usize, stride: usize, height: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut v = vec![0xEE; stride * height];
        for y in 0..height {
            for x in 0..row_bytes {
                v[y * stride + x] = f(x, y);
            }
        }
        v
    }

    #[test]
    fn nv12_odd_size_with_padding_and_chroma() {
        let (w, h, stride) = (5u32, 3u32, 8usize);
        let mut src = buf(5, stride, 3, |x, y| (y * 10 + x) as u8);
        // Append a chroma plane (ceil(h/2) rows) that must be ignored.
        src.extend(std::iter::repeat_n(0x80, stride * 2));
        let img = nv12_to_gray(&src, w, h, stride as isize).unwrap();
        assert_eq!((img.width, img.height), (5, 3));
        assert_eq!(img.data, vec![0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24]);
    }

    #[test]
    fn nv12_exact_minimal_buffer_and_last_row_short() {
        // Last row needs only `width` bytes, not a full stride.
        let src: Vec<u8> = (0..(8 + 8 + 5)).map(|i| i as u8).collect();
        let img = nv12_to_gray(&src, 5, 3, 8).unwrap();
        assert_eq!(&img.data[10..], &[16, 17, 18, 19, 20]);
        let err = nv12_to_gray(&src[..20], 5, 3, 8).unwrap_err();
        assert_eq!(err, ConvertError::BufferTooSmall { needed: 21, actual: 20 });
    }

    #[test]
    fn yuy2_odd_width_padded() {
        // 3 pixels wide: Y0 U Y1 V Y2 U (Y3 V padding macropixel) -> row bytes 8, stride 10.
        let (w, h, stride) = (3u32, 2u32, 10usize);
        let src = buf(8, stride, 2, |x, y| if x % 2 == 0 { (100 + y * 10 + x / 2) as u8 } else { 0x80 });
        let img = yuy2_to_gray(&src, w, h, stride as isize).unwrap();
        assert_eq!(img.data, vec![100, 101, 102, 110, 111, 112]);
    }

    #[test]
    fn uyvy_reads_odd_bytes() {
        let src = [0x80, 1, 0x80, 2, 0x80, 3, 0x80, 4];
        let img = uyvy_to_gray(&src, 2, 2, 4).unwrap();
        assert_eq!(img.data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn bgra_weights_and_bottom_up() {
        // 2x2, bottom-up: memory row 0 is the image's bottom row.
        let white = [255, 255, 255, 0];
        let black = [0, 0, 0, 0];
        let red = [0, 0, 255, 0];
        let green = [0, 255, 0, 0];
        let mut src = Vec::new();
        src.extend(black); // bottom-left
        src.extend(white); // bottom-right
        src.extend(red); // top-left
        src.extend(green); // top-right
        // red: (77*255 + 128) >> 8 = 77; green: (150*255 + 128) >> 8 = 149.
        let img = bgra_to_gray(&src, 2, 2, -8).unwrap();
        assert_eq!(img.data, vec![77, 149, 0, 255]);
        // Same memory read top-down gives the flipped image.
        let img = bgra_to_gray(&src, 2, 2, 8).unwrap();
        assert_eq!(img.data, vec![0, 255, 77, 149]);
    }

    #[test]
    fn bgr24_odd_width_padded_negative_stride() {
        // 3x2 bottom-up with stride 12 (9 bytes + 3 padding).
        let mut src = vec![0xEE; 24];
        for x in 0..3 {
            src[x * 3..x * 3 + 3].copy_from_slice(&[0, 0, 0]); // bottom row black
            src[12 + x * 3..12 + x * 3 + 3].copy_from_slice(&[255, 255, 255]); // top row white
        }
        let img = bgr24_to_gray(&src, 3, 2, -12).unwrap();
        assert_eq!(img.data, vec![255, 255, 255, 0, 0, 0]);
    }

    #[test]
    fn explicit_offset_layout_like_lock2d() {
        // Bottom-up 2x3 planar inside a larger buffer: top row at offset 2 + 2*4 = 10.
        let mut src = vec![0u8; 16];
        let rows = [[1, 2], [3, 4], [5, 6]]; // top..bottom
        for (y, r) in rows.iter().enumerate() {
            let start = 10 - y * 4;
            src[start..start + 2].copy_from_slice(r);
        }
        let mut out = Vec::new();
        luma_into(LumaLayout::Planar8, &src, 2, 3, PlaneLayout { offset: 10, stride: -4 }, &mut out).unwrap();
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6]);
        // Offset too small for the negative stride -> error, not a wrap-around read.
        let e = luma_into(LumaLayout::Planar8, &src, 2, 3, PlaneLayout { offset: 6, stride: -4 }, &mut out);
        assert_eq!(e, Err(ConvertError::InvalidOffset { offset: 6, stride: -4 }));
    }

    #[test]
    fn undersized_and_invalid_inputs_error() {
        assert!(matches!(nv12_to_gray(&[0; 10], 4, 4, 4), Err(ConvertError::BufferTooSmall { needed: 16, actual: 10 })));
        assert!(matches!(yuy2_to_gray(&[0; 100], 4, 2, 6), Err(ConvertError::InvalidStride { stride: 6, row_bytes: 8 })));
        assert!(matches!(bgra_to_gray(&[0; 100], 4, 2, -15), Err(ConvertError::InvalidStride { .. })));
        assert!(matches!(nv12_to_gray(&[], 0, 4, 4), Err(ConvertError::InvalidDimensions { .. })));
        assert!(matches!(nv12_to_gray(&[0; 16], 4, 0, 4), Err(ConvertError::InvalidDimensions { .. })));
        assert!(matches!(bgra_to_gray(&[0; 31], 4, 2, -16), Err(ConvertError::BufferTooSmall { needed: 32, actual: 31 })));
        assert!(matches!(nv12_to_gray(&[], 1, 1, 1), Err(ConvertError::BufferTooSmall { .. })));
        // Huge dimensions must not overflow or allocate.
        assert!(nv12_to_gray(&[0; 16], u32::MAX, u32::MAX, isize::MAX).is_err());
        assert!(nv12_to_gray(&[0; 16], 4, u32::MAX, isize::MIN).is_err());
        let mut out = Vec::new();
        assert!(luma_into(LumaLayout::Planar8, &[0; 16], 4, 4, PlaneLayout { offset: usize::MAX, stride: 4 }, &mut out).is_err());
    }

    #[test]
    fn luma_into_reuses_buffer() {
        let mut out = vec![9; 100];
        luma_into(LumaLayout::Planar8, &[1, 2, 3, 4], 2, 2, PlaneLayout { offset: 0, stride: 2 }, &mut out).unwrap();
        assert_eq!(out, vec![1, 2, 3, 4]);
        assert!(out.capacity() >= 100);
    }

    /// NV12 buffer: `h` luma rows (value 1) then `ceil(h/2)` UV rows, `stride` bytes each (padding
    /// 0xEE); pair `x` of UV row `r` holds U = 100 + 10r + x, V = 200 + 10r + x. Top-down.
    fn nv12_buf(w: usize, h: usize, stride: usize) -> Vec<u8> {
        let mut v = buf(w, stride, h, |_, _| 1);
        let ch = h.div_ceil(2);
        v.extend(buf(2 * w.div_ceil(2), stride, ch, |x, r| if x % 2 == 0 { (100 + 10 * r + x / 2) as u8 } else { (200 + 10 * r + x / 2) as u8 }));
        v
    }

    #[test]
    fn nv12_chroma_odd_size_padded() {
        let src = nv12_buf(5, 3, 8);
        let c = nv12_to_chroma(&src, 5, 3, 8).unwrap();
        assert_eq!((c.u.width, c.u.height, c.v.width, c.v.height), (3, 2, 3, 2));
        assert_eq!(c.u.data, vec![100, 101, 102, 110, 111, 112]);
        assert_eq!(c.v.data, vec![200, 201, 202, 210, 211, 212]);
        // NV21 is the same plane with V first.
        let uv = nv12_uv_plane(PlaneLayout { offset: 0, stride: 8 }, 3, 0, 0).unwrap();
        assert_eq!(uv, PlaneLayout { offset: 24, stride: 8 });
        let (mut u, mut v) = (Vec::new(), Vec::new());
        nv12_chroma_into(&src, 5, 3, uv, true, &mut u, &mut v).unwrap();
        assert_eq!((u, v), (c.v.data.clone(), c.u.data.clone()));
    }

    #[test]
    fn nv12_chroma_negative_stride() {
        // The same image stored bottom-up: luma rows reversed, then UV rows reversed.
        let top_down = nv12_buf(5, 3, 8);
        let (luma, uv) = top_down.split_at(3 * 8);
        let mut bottom_up: Vec<u8> = luma.chunks(8).rev().flatten().copied().collect();
        bottom_up.extend(uv.chunks(8).rev().flatten().copied());
        let c = nv12_to_chroma(&bottom_up, 5, 3, -8).unwrap();
        assert_eq!(c, nv12_to_chroma(&top_down, 5, 3, 8).unwrap());
        // Luma of the same buffer reads correctly through the existing path.
        assert_eq!(nv12_to_gray(&bottom_up, 5, 3, -8).unwrap().data, vec![1; 15]);
    }

    #[test]
    fn nv12_chroma_crop_halves_even_offsets() {
        // Coded 6x4, stride 8; visible 2x2 at (2, 2) -> chroma 1x1 at UV row 1, pair 1.
        let src = nv12_buf(6, 4, 8);
        let uv = nv12_uv_plane(PlaneLayout { offset: 0, stride: 8 }, 4, 2, 2).unwrap();
        assert_eq!(uv.offset, 4 * 8 + 8 + 2);
        let (mut u, mut v) = (Vec::new(), Vec::new());
        nv12_chroma_into(&src, 2, 2, uv, false, &mut u, &mut v).unwrap();
        assert_eq!((u, v), (vec![111], vec![211]));
        // Odd offsets cannot be split between chroma samples.
        assert!(matches!(nv12_uv_plane(PlaneLayout { offset: 0, stride: 8 }, 4, 1, 0), Err(ConvertError::InvalidOffset { .. })));
        assert!(matches!(nv12_uv_plane(PlaneLayout { offset: 0, stride: 8 }, 4, 0, 3), Err(ConvertError::InvalidOffset { .. })));
        // Bottom-up crop: the visible area's top row is lower in memory.
        let (luma, uvp) = src.split_at(4 * 8);
        let mut bottom_up: Vec<u8> = luma.chunks(8).rev().flatten().copied().collect();
        bottom_up.extend(uvp.chunks(8).rev().flatten().copied());
        let coded = PlaneLayout::from_stride(-8, 4).unwrap();
        let uv = nv12_uv_plane(coded, 4, 2, 2).unwrap();
        let (mut u, mut v) = (Vec::new(), Vec::new());
        nv12_chroma_into(&bottom_up, 2, 2, uv, false, &mut u, &mut v).unwrap();
        assert_eq!((u, v), (vec![111], vec![211]));
    }

    #[test]
    fn chroma_errors_instead_of_panics() {
        let src = nv12_buf(4, 4, 4);
        // Luma only: the UV rows are missing.
        assert!(matches!(nv12_to_chroma(&src[..16], 4, 4, 4), Err(ConvertError::BufferTooSmall { needed: 24, actual: 16 })));
        assert!(matches!(nv12_to_chroma(&src[..23], 4, 4, 4), Err(ConvertError::BufferTooSmall { .. })));
        assert!(nv12_to_chroma(&src, 4, 4, 4).is_ok());
        assert!(matches!(nv12_to_chroma(&src, 0, 4, 4), Err(ConvertError::InvalidDimensions { .. })));
        assert!(matches!(nv12_to_chroma(&src, 4, 4, 3), Err(ConvertError::InvalidStride { .. })));
        assert!(nv12_to_chroma(&src, u32::MAX, u32::MAX, isize::MAX).is_err());
        assert!(nv12_to_chroma(&src, 4, u32::MAX, isize::MIN).is_err());
        assert!(nv12_uv_plane(PlaneLayout { offset: usize::MAX, stride: 4 }, 4, 0, 0).is_err());
        assert!(nv12_uv_plane(PlaneLayout { offset: 0, stride: isize::MAX }, 4, 0, 0).is_err());
        let (mut u, mut v) = (Vec::new(), Vec::new());
        let r = nv12_chroma_into(&src, 4, 4, PlaneLayout { offset: 20, stride: -4 }, false, &mut u, &mut v);
        assert!(r.is_ok(), "{r:?}");
        let r = nv12_chroma_into(&src, 4, 4, PlaneLayout { offset: 2, stride: -4 }, false, &mut u, &mut v);
        assert!(matches!(r, Err(ConvertError::InvalidOffset { .. })), "{r:?}");
        let r = packed422_chroma_into(LumaLayout::Planar8, &src, 2, 2, PlaneLayout { offset: 0, stride: 4 }, &mut u, &mut v);
        assert!(r.is_err());
        let r = packed422_chroma_into(LumaLayout::Yuyv, &[0; 7], 2, 2, PlaneLayout { offset: 0, stride: 4 }, &mut u, &mut v);
        assert!(matches!(r, Err(ConvertError::BufferTooSmall { .. })), "{r:?}");
    }

    #[test]
    fn yuy2_chroma_averages_row_pairs() {
        // 3x3, stride 10 (two macropixels = 8 bytes + 2 padding). Row y, macropixel m:
        // U = 10 + 20y + m, V = 100 + 20y + m.
        let (w, h, stride) = (3u32, 3u32, 10usize);
        let src = buf(8, stride, 3, |x, y| match x % 4 {
            1 => (10 + 20 * y + x / 4) as u8,
            3 => (100 + 20 * y + x / 4) as u8,
            _ => 50,
        });
        let (mut u, mut v) = (Vec::new(), Vec::new());
        packed422_chroma_into(LumaLayout::Yuyv, &src, w, h, PlaneLayout { offset: 0, stride: stride as isize }, &mut u, &mut v).unwrap();
        // Rows 0+1 averaged ((10 + 30 + 1) / 2 = 20), row 2 alone.
        assert_eq!(u, vec![20, 21, 50, 51]);
        assert_eq!(v, vec![110, 111, 140, 141]);
        // UYVY: chroma at bytes 0 and 2.
        let src = [10, 1, 20, 2, 30, 3, 40, 4];
        packed422_chroma_into(LumaLayout::Uyvy, &src, 2, 2, PlaneLayout { offset: 0, stride: 4 }, &mut u, &mut v).unwrap();
        assert_eq!((u, v), (vec![20], vec![30]));
    }

    #[test]
    fn from_stride_offsets() {
        assert_eq!(PlaneLayout::from_stride(8, 3), Some(PlaneLayout { offset: 0, stride: 8 }));
        assert_eq!(PlaneLayout::from_stride(-8, 3), Some(PlaneLayout { offset: 16, stride: -8 }));
        assert_eq!(PlaneLayout::from_stride(8, 0), None);
    }
}
