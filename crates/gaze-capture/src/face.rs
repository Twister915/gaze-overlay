//! Face detection with `Windows.Media.FaceAnalysis.FaceDetector`.

use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use gaze_types::{FaceBox, GrayImage};
use tracing::{debug, info, warn};
use windows::Foundation::IMemoryBufferReference;
use windows::Graphics::Imaging::{BitmapBuffer, BitmapBufferAccessMode, BitmapPixelFormat, BitmapSize, SoftwareBitmap};
use windows::Media::FaceAnalysis::FaceDetector;
use windows::Win32::System::WinRT::IMemoryBufferByteAccess;
use windows::core::Interface;

use crate::com::MtaUsage;
use crate::error::{CaptureError, ConvertError, win_err};

/// Blocks on a WinRT `IAsyncOperation` with a timeout; evaluates to `Result<T, CaptureError>`.
/// (A macro because the operation type lives in `windows-future`, which we cannot name.)
macro_rules! await_op {
    ($op:expr, $timeout:expr, $what:literal) => {{
        let op = $op;
        let timeout: Duration = $timeout;
        let (tx, rx) = mpsc::channel::<()>();
        match op.when(move |_| {
            let _ = tx.send(());
        }) {
            Err(e) => Err(win_err($what)(e)),
            Ok(()) => match rx.recv_timeout(timeout) {
                Ok(()) | Err(RecvTimeoutError::Disconnected) => op.GetResults().map_err(win_err($what)),
                Err(RecvTimeoutError::Timeout) => {
                    let _ = op.Cancel();
                    Err(CaptureError::Timeout { what: $what, after: timeout })
                }
            },
        }
    }};
}

/// Tuning for [`FaceFinder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceFinderOptions {
    /// The frame is box-downscaled by an integer factor until it fits `max_width x max_height`
    /// before detection (default 320 x 240: 1280x720 → 320x180, 1920x1080 → 320x180).
    pub max_width: u32,
    /// See `max_width`.
    pub max_height: u32,
    /// Smallest face to look for, as a fraction of the downscaled image's shorter side
    /// (default 0.12). Never below the detector's own minimum. Larger = faster.
    pub min_face_fraction: f32,
    /// Upper bound on one detection (and on creating the detector). Default 2 s.
    pub timeout: Duration,
}

impl Default for FaceFinderOptions {
    fn default() -> Self {
        Self { max_width: 320, max_height: 240, min_face_fraction: 0.12, timeout: Duration::from_secs(2) }
    }
}

/// What the system detector reported when the [`FaceFinder`] was created.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectorInfo {
    /// Pixel format used for the detector input ("Gray8", or "Nv12" as a fallback).
    pub pixel_format: &'static str,
    /// Raw `BitmapPixelFormat` values the detector supports.
    pub supported_formats: Vec<i32>,
    /// Detector's default minimum detectable face size (w, h), in detector-input pixels.
    pub default_min_face: (u32, u32),
    /// Detector's default maximum detectable face size (w, h), in detector-input pixels.
    pub default_max_face: (u32, u32),
}

/// Finds the user's face in a [`GrayImage`] using the built-in Windows face detector.
///
/// Each call downscales the frame (integer box filter, see [`FaceFinderOptions`]), copies it into
/// a reused `SoftwareBitmap`, runs `FaceDetector::DetectFacesAsync`, blocks for the result
/// (bounded by `timeout`) and returns the most plausible face scaled back to full-resolution
/// pixel coordinates. Typical cost is a few milliseconds at 320x180; call it at ~5-10 Hz.
///
/// Threading: `FaceFinder` is `Send` (the WinRT objects are agile and it holds an MTA usage
/// cookie, so any thread works, whatever its COM apartment). Use it from one thread at a time
/// (`&mut self`).
pub struct FaceFinder {
    // Field order: WinRT objects are released before the MTA usage cookie.
    detector: FaceDetector,
    bitmap: Option<(SoftwareBitmap, u32, u32)>,
    small: Vec<u8>,
    nv12: bool,
    options: FaceFinderOptions,
    info: DetectorInfo,
    _mta: MtaUsage,
}

impl std::fmt::Debug for FaceFinder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceFinder").field("info", &self.info).field("options", &self.options).finish_non_exhaustive()
    }
}

impl FaceFinder {
    /// `FaceDetector::IsSupported()`.
    pub fn is_supported() -> Result<bool, CaptureError> {
        let _mta = MtaUsage::acquire()?;
        FaceDetector::IsSupported().map_err(win_err("FaceDetector::IsSupported"))
    }

    /// Creates a finder with default options.
    ///
    /// Returns [`CaptureError::FaceDetectionUnsupported`] if the system has no face detector (e.g.
    /// Windows "N" editions without the Media Feature Pack); degrade gracefully on that error.
    pub fn new() -> Result<Self, CaptureError> {
        Self::with_options(FaceFinderOptions::default())
    }

    /// Creates a finder with explicit options.
    pub fn with_options(options: FaceFinderOptions) -> Result<Self, CaptureError> {
        let mta = MtaUsage::acquire()?;
        let unsupported = |e: windows::core::Error| CaptureError::FaceDetectionUnsupported(format!("{e}"));
        if !FaceDetector::IsSupported().map_err(unsupported)? {
            return Err(CaptureError::FaceDetectionUnsupported(
                "FaceDetector::IsSupported() returned false (Windows N edition without the Media Feature Pack?)".into(),
            ));
        }
        let supported_formats: Vec<i32> = match FaceDetector::GetSupportedBitmapPixelFormats() {
            Ok(v) => (0..v.Size().unwrap_or(0)).filter_map(|i| v.GetAt(i).ok()).map(|f| f.0).collect(),
            Err(e) => {
                debug!("GetSupportedBitmapPixelFormats failed: {e}");
                Vec::new()
            }
        };
        let supports = |f: BitmapPixelFormat| FaceDetector::IsBitmapPixelFormatSupported(f).unwrap_or(false);
        let (nv12, pixel_format) = if supports(BitmapPixelFormat::Gray8) {
            (false, "Gray8")
        } else if supports(BitmapPixelFormat::Nv12) {
            (true, "Nv12")
        } else {
            return Err(CaptureError::FaceDetectionUnsupported(format!(
                "detector supports neither Gray8 nor Nv12 (supported BitmapPixelFormat values: {supported_formats:?})"
            )));
        };
        let create = FaceDetector::CreateAsync().map_err(win_err("FaceDetector::CreateAsync"))?;
        let detector: FaceDetector = await_op!(create, options.timeout, "FaceDetector::CreateAsync")?;
        let min = detector.MinDetectableFaceSize().map_err(win_err("FaceDetector::MinDetectableFaceSize"))?;
        let max = detector.MaxDetectableFaceSize().map_err(win_err("FaceDetector::MaxDetectableFaceSize"))?;
        let info = DetectorInfo {
            pixel_format,
            supported_formats,
            default_min_face: (min.Width, min.Height),
            default_max_face: (max.Width, max.Height),
        };
        info!(?info, "face detector ready");
        Ok(Self { detector, bitmap: None, small: Vec::new(), nv12, options, info, _mta: mta })
    }

    /// What the detector reported at creation.
    pub fn detector_info(&self) -> &DetectorInfo {
        &self.info
    }

    /// The most plausible user face (largest, most central), in `image` pixel coordinates.
    pub fn find(&mut self, image: &GrayImage) -> Result<Option<FaceBox>, CaptureError> {
        let faces = self.find_all(image)?;
        Ok(select_primary_face(&faces, image.width as f32, image.height as f32))
    }

    /// Every detected face, in `image` pixel coordinates, in detector order.
    pub fn find_all(&mut self, image: &GrayImage) -> Result<Vec<FaceBox>, CaptureError> {
        let factor = downscale_factor(image.width, image.height, self.options.max_width, self.options.max_height);
        let (sw, sh) = downscale_into(image, factor, &mut self.small)?;
        // NV12 bitmaps need even dimensions: drop the last odd row/column.
        let (bw, bh) = if self.nv12 { (sw & !1, sh & !1) } else { (sw, sh) };
        if bw == 0 || bh == 0 {
            return Err(ConvertError::InvalidDimensions { width: image.width, height: image.height }.into());
        }
        let bitmap = self.bitmap_for(bw, bh)?;
        write_bitmap(&bitmap, &self.small, sw, bw, bh, self.nv12)?;
        let op = self.detector.DetectFacesAsync(&bitmap).map_err(win_err("FaceDetector::DetectFacesAsync"))?;
        let faces = match await_op!(op, self.options.timeout, "FaceDetector::DetectFacesAsync") {
            Ok(f) => f,
            Err(e) => {
                // The cancelled operation may still read the bitmap: never write it again.
                self.bitmap = None;
                return Err(e);
            }
        };
        let n = faces.Size().map_err(win_err("reading detected faces"))?;
        let mut out = Vec::with_capacity(n as usize);
        for i in 0..n {
            let b = faces.GetAt(i).and_then(|f| f.FaceBox()).map_err(win_err("reading detected faces"))?;
            let small_box = FaceBox { x: b.X as f32, y: b.Y as f32, w: b.Width as f32, h: b.Height as f32 };
            out.push(scale_face_box(small_box, factor, image.width, image.height));
        }
        Ok(out)
    }

    /// Returns the cached bitmap, (re)creating it and the face-size limits when the size changes.
    fn bitmap_for(&mut self, w: u32, h: u32) -> Result<SoftwareBitmap, CaptureError> {
        if let Some((bmp, bw, bh)) = &self.bitmap
            && (*bw, *bh) == (w, h)
        {
            return Ok(bmp.clone());
        }
        let format = if self.nv12 { BitmapPixelFormat::Nv12 } else { BitmapPixelFormat::Gray8 };
        let bmp = SoftwareBitmap::Create(format, w as i32, h as i32).map_err(win_err("SoftwareBitmap::Create"))?;
        let (dmin_w, dmin_h) = self.info.default_min_face;
        let (dmax_w, dmax_h) = self.info.default_max_face;
        let wanted = (self.options.min_face_fraction.max(0.0) * w.min(h) as f32).round() as u32;
        let side = wanted.max(dmin_w).max(dmin_h);
        // The setting persists on the detector: when this size does not call for a larger
        // minimum, restore the default instead of keeping one chosen for an earlier size.
        let min = if side > dmin_w.max(dmin_h) && side < dmax_w.min(dmax_h) {
            BitmapSize { Width: side, Height: side }
        } else {
            BitmapSize { Width: dmin_w, Height: dmin_h }
        };
        if let Err(e) = self.detector.SetMinDetectableFaceSize(min) {
            warn!("could not set the minimum face size to {}x{}: {e}", min.Width, min.Height);
        } else {
            debug!("minimum detectable face size {}x{} at {w}x{h}", min.Width, min.Height);
        }
        self.bitmap = Some((bmp.clone(), w, h));
        Ok(bmp)
    }
}

/// Closes a `BitmapBuffer` on drop.
struct CloseBuffer(BitmapBuffer);
impl Drop for CloseBuffer {
    fn drop(&mut self) {
        let _ = self.0.Close();
    }
}

/// Closes an `IMemoryBufferReference` on drop.
struct CloseReference(IMemoryBufferReference);
impl Drop for CloseReference {
    fn drop(&mut self) {
        let _ = self.0.Close();
    }
}

/// Copies `bw x bh` pixels of `pixels` (row stride `src_stride`) into the bitmap's first plane;
/// for NV12 also fills the chroma plane with neutral 128.
fn write_bitmap(
    bitmap: &SoftwareBitmap,
    pixels: &[u8],
    src_stride: u32,
    bw: u32,
    bh: u32,
    nv12: bool,
) -> Result<(), CaptureError> {
    let buffer = CloseBuffer(bitmap.LockBuffer(BitmapBufferAccessMode::Write).map_err(win_err("locking the bitmap"))?);
    let reference = CloseReference(buffer.0.CreateReference().map_err(win_err("locking the bitmap"))?);
    let access: IMemoryBufferByteAccess = reference.0.cast().map_err(win_err("IMemoryBufferByteAccess"))?;
    let mut data: *mut u8 = std::ptr::null_mut();
    let mut capacity = 0u32;
    // SAFETY: valid out-pointers; the memory stays valid until `reference` is closed, which
    // happens after the last use of `mem` (guards drop in reverse declaration order).
    unsafe { access.GetBuffer(&mut data, &mut capacity) }.map_err(win_err("IMemoryBufferByteAccess::GetBuffer"))?;
    if data.is_null() {
        return Err(ConvertError::BufferTooSmall { needed: (bw * bh) as usize, actual: 0 }.into());
    }
    // SAFETY: GetBuffer returned a writable region of `capacity` bytes owned by the locked bitmap,
    // with no other live references to it in this process.
    let mem = unsafe { std::slice::from_raw_parts_mut(data, capacity as usize) };

    let plane = buffer.0.GetPlaneDescription(0).map_err(win_err("bitmap plane 0"))?;
    let (w, h, sstride) = (bw as usize, bh as usize, src_stride as usize);
    for y in 0..h {
        let dst = plane_row(mem.len(), plane.StartIndex, plane.Stride, y, w)?;
        let src = pixels
            .get(y * sstride..y * sstride + w)
            .ok_or(ConvertError::BufferTooSmall { needed: y * sstride + w, actual: pixels.len() })?;
        mem[dst..dst + w].copy_from_slice(src);
    }
    if nv12 {
        let uv = buffer.0.GetPlaneDescription(1).map_err(win_err("bitmap plane 1"))?;
        // An NV12 chroma row holds w/2 UV pairs = w bytes.
        for y in 0..uv.Height.max(0) as usize {
            let dst = plane_row(mem.len(), uv.StartIndex, uv.Stride, y, w)?;
            mem[dst..dst + w].fill(128);
        }
    }
    Ok(())
}

/// Byte index of row `y` of a plane, verified to have `row_bytes` bytes inside `len`.
fn plane_row(len: usize, start: i32, stride: i32, y: usize, row_bytes: usize) -> Result<usize, ConvertError> {
    let bad = ConvertError::InvalidOffset { offset: start.max(0) as usize, stride: stride as isize };
    if start < 0 || stride <= 0 || (stride as usize) < row_bytes {
        return Err(bad);
    }
    let pos = (start as usize).checked_add(y.checked_mul(stride as usize).ok_or(bad.clone())?).ok_or(bad)?;
    if pos.saturating_add(row_bytes) > len {
        return Err(ConvertError::BufferTooSmall { needed: pos.saturating_add(row_bytes), actual: len });
    }
    Ok(pos)
}

/// Integer downscale factor so that `width/factor <= max_w` and `height/factor <= max_h`
/// (at least 1, and never so large that the result would be empty).
pub fn downscale_factor(width: u32, height: u32, max_w: u32, max_h: u32) -> u32 {
    if width == 0 || height == 0 || max_w == 0 || max_h == 0 {
        return 1;
    }
    let k = width.div_ceil(max_w).max(height.div_ceil(max_h)).max(1);
    k.min(width.min(height))
}

/// Box-filters `src` down by an integer `factor` into `out` (allocation reused), returning the
/// output size `(width / factor, height / factor)`; leftover right/bottom pixels are ignored, so
/// output pixel `(x, y)` covers source pixels `[x*factor, (x+1)*factor)`. Values are rounded.
pub fn downscale_into(src: &GrayImage, factor: u32, out: &mut Vec<u8>) -> Result<(u32, u32), ConvertError> {
    let (w, h) = (src.width as usize, src.height as usize);
    if w == 0 || h == 0 || factor == 0 {
        return Err(ConvertError::InvalidDimensions { width: src.width, height: src.height });
    }
    let needed = w.checked_mul(h).ok_or(ConvertError::InvalidDimensions { width: src.width, height: src.height })?;
    if src.data.len() < needed {
        return Err(ConvertError::BufferTooSmall { needed, actual: src.data.len() });
    }
    let k = factor as usize;
    let (sw, sh) = (w / k, h / k);
    if sw == 0 || sh == 0 {
        return Err(ConvertError::InvalidDimensions { width: src.width, height: src.height });
    }
    out.clear();
    out.reserve(sw * sh);
    if k == 1 {
        out.extend_from_slice(&src.data[..needed]);
        return Ok((sw as u32, sh as u32));
    }
    let area = (k * k) as u32;
    let mut acc = vec![0u32; sw];
    for oy in 0..sh {
        acc.fill(0);
        for dy in 0..k {
            let start = (oy * k + dy) * w;
            let row = &src.data[start..start + sw * k];
            for (a, chunk) in acc.iter_mut().zip(row.chunks_exact(k)) {
                *a += chunk.iter().map(|&p| p as u32).sum::<u32>();
            }
        }
        out.extend(acc.iter().map(|&s| ((s + area / 2) / area) as u8));
    }
    Ok((sw as u32, sh as u32))
}

/// Allocating wrapper around [`downscale_into`].
pub fn downscale(src: &GrayImage, factor: u32) -> Result<GrayImage, ConvertError> {
    let mut data = Vec::new();
    let (width, height) = downscale_into(src, factor, &mut data)?;
    Ok(GrayImage { width, height, data })
}

/// Maps a box from a `factor`-downscaled image back to full resolution, clamped to the
/// `width x height` image.
pub fn scale_face_box(b: FaceBox, factor: u32, width: u32, height: u32) -> FaceBox {
    let k = factor.max(1) as f32;
    let (wf, hf) = (width as f32, height as f32);
    let x0 = (b.x * k).clamp(0.0, wf);
    let y0 = (b.y * k).clamp(0.0, hf);
    let x1 = ((b.x + b.w) * k).clamp(0.0, wf);
    let y1 = ((b.y + b.h) * k).clamp(0.0, hf);
    FaceBox { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }
}

/// Picks the face most likely to be the user: score = area × centrality, where centrality falls
/// linearly from 1 at the image centre to 0.5 at a corner. So a face twice the area of another
/// wins unless it sits in a corner while the other is centred. Degenerate boxes are ignored.
pub fn select_primary_face(faces: &[FaceBox], width: f32, height: f32) -> Option<FaceBox> {
    let (cx, cy) = (width * 0.5, height * 0.5);
    let half_diag = (cx * cx + cy * cy).sqrt().max(1e-6);
    faces
        .iter()
        .filter(|b| b.w > 0.0 && b.h > 0.0 && [b.x, b.y, b.w, b.h].iter().all(|v| v.is_finite()))
        .map(|b| {
            let [fx, fy] = b.center();
            let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt() / half_diag;
            (b.w * b.h * (1.0 - 0.5 * d.min(1.0)), *b)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, b)| b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fb(x: f32, y: f32, w: f32, h: f32) -> FaceBox {
        FaceBox { x, y, w, h }
    }

    #[test]
    fn factor_choice() {
        assert_eq!(downscale_factor(1280, 720, 320, 240), 4);
        assert_eq!(downscale_factor(1920, 1080, 320, 240), 6);
        assert_eq!(downscale_factor(640, 480, 320, 240), 2);
        assert_eq!(downscale_factor(320, 240, 320, 240), 1);
        assert_eq!(downscale_factor(100, 50, 320, 240), 1);
        assert_eq!(downscale_factor(1000, 3, 10, 10), 3); // never larger than the short side
        assert_eq!(downscale_factor(0, 10, 10, 10), 1);
        assert_eq!(downscale_factor(10, 10, 0, 10), 1);
    }

    #[test]
    fn box_filter_values_and_leftovers() {
        // 5x3 image, factor 2 -> 2x1, last column and row ignored.
        let img = GrayImage::from_raw(5, 3, vec![0, 2, 10, 20, 99, 4, 6, 30, 41, 99, 99, 99, 99, 99, 99]).unwrap();
        let small = downscale(&img, 2).unwrap();
        assert_eq!((small.width, small.height), (2, 1));
        // (0+2+4+6)/4 = 3; (10+20+30+41)/4 = 25.25 -> 25
        assert_eq!(small.data, vec![3, 25]);
        // Rounding: (1+1+1+2)/4 = 1.25 -> 1, (1+2+2+2)/4 = 1.75 -> 2.
        let img = GrayImage::from_raw(4, 2, vec![1, 1, 1, 2, 1, 2, 2, 2]).unwrap();
        assert_eq!(downscale(&img, 2).unwrap().data, vec![1, 2]);
        // Factor 1 is a copy.
        assert_eq!(downscale(&img, 1).unwrap(), img);
        // Uniform image stays uniform at large factors.
        let img = GrayImage::from_raw(1280, 720, vec![200; 1280 * 720]).unwrap();
        let s = downscale(&img, 4).unwrap();
        assert_eq!((s.width, s.height), (320, 180));
        assert!(s.data.iter().all(|&v| v == 200));
    }

    #[test]
    fn downscale_rejects_bad_input() {
        let bad = GrayImage { width: 4, height: 4, data: vec![0; 10] };
        assert!(matches!(downscale(&bad, 2), Err(ConvertError::BufferTooSmall { needed: 16, actual: 10 })));
        let img = GrayImage::new(3, 3);
        assert!(downscale(&img, 4).is_err());
        assert!(downscale(&img, 0).is_err());
        assert!(downscale(&GrayImage::new(0, 3), 1).is_err());
    }

    #[test]
    fn box_scaling_and_clamping() {
        assert_eq!(scale_face_box(fb(10.0, 20.0, 30.0, 40.0), 4, 1280, 720), fb(40.0, 80.0, 120.0, 160.0));
        // Box partly outside the image is clamped.
        assert_eq!(scale_face_box(fb(300.0, 170.0, 40.0, 40.0), 4, 1280, 720), fb(1200.0, 680.0, 80.0, 40.0));
        assert_eq!(scale_face_box(fb(1.0, 1.0, 1.0, 1.0), 0, 10, 10), fb(1.0, 1.0, 1.0, 1.0));
    }

    #[test]
    fn primary_face_selection() {
        let (w, h) = (1280.0, 720.0);
        assert_eq!(select_primary_face(&[], w, h), None);
        // Largest wins when equally central.
        let big = fb(540.0, 260.0, 200.0, 200.0);
        let small = fb(600.0, 320.0, 80.0, 80.0);
        assert_eq!(select_primary_face(&[small, big], w, h), Some(big));
        // A centred face beats a slightly larger one in the corner.
        let corner = fb(0.0, 0.0, 220.0, 220.0);
        let centre = fb(540.0, 260.0, 200.0, 200.0);
        assert_eq!(select_primary_face(&[corner, centre], w, h), Some(centre));
        // ...but not a much larger one.
        let huge_corner = fb(0.0, 0.0, 400.0, 400.0);
        assert_eq!(select_primary_face(&[huge_corner, centre], w, h), Some(huge_corner));
        // Degenerate boxes ignored.
        let nan = fb(f32::NAN, 0.0, 10.0, 10.0);
        let empty = fb(10.0, 10.0, 0.0, 50.0);
        assert_eq!(select_primary_face(&[nan, empty], w, h), None);
        assert_eq!(select_primary_face(&[nan, small], w, h), Some(small));
    }

    /// Exercises the WinRT path (detector creation, SoftwareBitmap lock/write, async wait) on a
    /// synthetic image. No camera, no window. Passes trivially where FaceDetector is unsupported.
    #[test]
    fn winrt_detector_runs_on_synthetic_frames() {
        let mut finder = match FaceFinder::new() {
            Ok(f) => f,
            Err(CaptureError::FaceDetectionUnsupported(why)) => {
                eprintln!("skipping: {why}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        // Smooth gradient: no face.
        let grad: Vec<u8> = (0..640 * 480).map(|i| ((i % 640) * 255 / 639) as u8).collect();
        let img = GrayImage::from_raw(640, 480, grad).unwrap();
        assert_eq!(finder.find(&img).unwrap(), None);
        // Same size again reuses the bitmap; then an odd size forces a new one.
        assert_eq!(finder.find(&img).unwrap(), None);
        let odd = GrayImage::from_raw(333, 199, vec![90; 333 * 199]).unwrap();
        assert!(finder.find_all(&odd).unwrap().is_empty());
        // Undersized data is an error, not a panic.
        let bad = GrayImage { width: 64, height: 64, data: vec![0; 10] };
        assert!(finder.find(&bad).is_err());
    }

    #[test]
    fn plane_row_bounds() {
        assert_eq!(plane_row(100, 0, 10, 3, 10), Ok(30));
        assert_eq!(plane_row(100, 5, 10, 9, 5), Ok(95));
        assert!(matches!(plane_row(100, 5, 10, 9, 6), Err(ConvertError::BufferTooSmall { .. })));
        assert!(plane_row(100, -1, 10, 0, 1).is_err());
        assert!(plane_row(100, 0, 0, 0, 1).is_err());
        assert!(plane_row(100, 0, 4, 0, 5).is_err());
        assert!(plane_row(100, 0, i32::MAX, usize::MAX, 1).is_err());
    }
}
