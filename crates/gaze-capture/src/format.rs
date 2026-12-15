//! Video subtypes, native-format description and the (pure) format-selection policy.

use std::cmp::Reverse;
use std::fmt;

use windows::core::GUID;

use crate::convert::LumaLayout;

/// Media Foundation video subtype of a native or output format.
///
/// MF video subtype GUIDs are `XXXXXXXX-0000-0010-8000-00AA00389B71` where `XXXXXXXX` is a
/// FOURCC or a `D3DFORMAT` value; [`VideoSubtype::from_guid`] decodes that.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoSubtype {
    /// 4:2:0 Y plane + interleaved UV plane.
    Nv12,
    /// 4:2:0 Y plane + interleaved VU plane.
    Nv21,
    /// 4:2:0 planar Y, U, V (also `IYUV`).
    I420,
    /// 4:2:0 planar Y, V, U.
    Yv12,
    /// Packed 4:2:2 `Y0 U Y1 V` (also `YUYV`).
    Yuy2,
    /// Packed 4:2:2 `U Y0 V Y1`.
    Uyvy,
    /// 32-bit BGRX.
    Rgb32,
    /// 32-bit BGRA.
    Argb32,
    /// 24-bit BGR.
    Rgb24,
    /// 8-bit luminance (typical of IR cameras).
    L8,
    /// Motion JPEG (compressed; needs the system MJPEG decoder).
    Mjpg,
    /// H.264 (compressed; needs a decoder).
    H264,
    /// Anything else: the FOURCC / D3DFORMAT number, or 0 if the GUID is not FOURCC-based.
    Other(u32),
}

const FOURCC_BASE_DATA4: [u8; 8] = [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71];

const fn fourcc(s: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*s)
}

impl VideoSubtype {
    /// Decodes an `MF_MT_SUBTYPE` GUID.
    pub fn from_guid(guid: &GUID) -> Self {
        if guid.data2 != 0 || guid.data3 != 0x0010 || guid.data4 != FOURCC_BASE_DATA4 {
            return VideoSubtype::Other(0);
        }
        Self::from_code(guid.data1)
    }

    fn from_code(code: u32) -> Self {
        match code {
            c if c == fourcc(b"NV12") => VideoSubtype::Nv12,
            c if c == fourcc(b"NV21") => VideoSubtype::Nv21,
            c if c == fourcc(b"I420") || c == fourcc(b"IYUV") => VideoSubtype::I420,
            c if c == fourcc(b"YV12") => VideoSubtype::Yv12,
            c if c == fourcc(b"YUY2") || c == fourcc(b"YUYV") => VideoSubtype::Yuy2,
            c if c == fourcc(b"UYVY") => VideoSubtype::Uyvy,
            c if c == fourcc(b"MJPG") => VideoSubtype::Mjpg,
            c if c == fourcc(b"H264") => VideoSubtype::H264,
            22 => VideoSubtype::Rgb32,  // D3DFMT_X8R8G8B8
            21 => VideoSubtype::Argb32, // D3DFMT_A8R8G8B8
            20 => VideoSubtype::Rgb24,  // D3DFMT_R8G8B8
            50 => VideoSubtype::L8,     // D3DFMT_L8
            other => VideoSubtype::Other(other),
        }
    }

    /// The `data1` code (FOURCC or D3DFORMAT) of this subtype.
    pub fn code(self) -> u32 {
        match self {
            VideoSubtype::Nv12 => fourcc(b"NV12"),
            VideoSubtype::Nv21 => fourcc(b"NV21"),
            VideoSubtype::I420 => fourcc(b"I420"),
            VideoSubtype::Yv12 => fourcc(b"YV12"),
            VideoSubtype::Yuy2 => fourcc(b"YUY2"),
            VideoSubtype::Uyvy => fourcc(b"UYVY"),
            VideoSubtype::Mjpg => fourcc(b"MJPG"),
            VideoSubtype::H264 => fourcc(b"H264"),
            VideoSubtype::Rgb32 => 22,
            VideoSubtype::Argb32 => 21,
            VideoSubtype::Rgb24 => 20,
            VideoSubtype::L8 => 50,
            VideoSubtype::Other(c) => c,
        }
    }

    /// The MF subtype GUID (`None` for `Other(0)`).
    pub fn to_guid(self) -> Option<GUID> {
        match self {
            VideoSubtype::Other(0) => None,
            s => Some(GUID::from_values(s.code(), 0, 0x0010, FOURCC_BASE_DATA4)),
        }
    }

    /// How to read luminance from a buffer of this subtype, if we can.
    pub fn luma_layout(self) -> Option<LumaLayout> {
        match self {
            VideoSubtype::Nv12 | VideoSubtype::Nv21 | VideoSubtype::I420 | VideoSubtype::Yv12 | VideoSubtype::L8 => {
                Some(LumaLayout::Planar8)
            }
            VideoSubtype::Yuy2 => Some(LumaLayout::Yuyv),
            VideoSubtype::Uyvy => Some(LumaLayout::Uyvy),
            VideoSubtype::Rgb32 | VideoSubtype::Argb32 => Some(LumaLayout::Bgrx32),
            VideoSubtype::Rgb24 => Some(LumaLayout::Bgr24),
            VideoSubtype::Mjpg | VideoSubtype::H264 | VideoSubtype::Other(_) => None,
        }
    }

    /// `true` for formats a camera may offer that the source reader can turn into something we
    /// read (everything we read directly, plus MJPG and H.264 through system decoders).
    pub fn is_usable(self) -> bool {
        self.luma_layout().is_some() || matches!(self, VideoSubtype::Mjpg | VideoSubtype::H264)
    }

    /// Preference among formats with equal size/rate: cheaper to get luma from is better.
    fn cost_rank(self) -> u8 {
        match self {
            VideoSubtype::Nv12 => 9,
            VideoSubtype::Yuy2 => 8,
            VideoSubtype::I420 | VideoSubtype::Yv12 | VideoSubtype::Nv21 => 7,
            VideoSubtype::Uyvy => 6,
            VideoSubtype::L8 => 5,
            VideoSubtype::Rgb32 | VideoSubtype::Argb32 | VideoSubtype::Rgb24 => 4,
            VideoSubtype::Mjpg => 3,
            VideoSubtype::H264 => 1,
            VideoSubtype::Other(_) => 0,
        }
    }
}

impl fmt::Display for VideoSubtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            VideoSubtype::Nv12 => "NV12",
            VideoSubtype::Nv21 => "NV21",
            VideoSubtype::I420 => "I420",
            VideoSubtype::Yv12 => "YV12",
            VideoSubtype::Yuy2 => "YUY2",
            VideoSubtype::Uyvy => "UYVY",
            VideoSubtype::Rgb32 => "RGB32",
            VideoSubtype::Argb32 => "ARGB32",
            VideoSubtype::Rgb24 => "RGB24",
            VideoSubtype::L8 => "L8",
            VideoSubtype::Mjpg => "MJPG",
            VideoSubtype::H264 => "H264",
            VideoSubtype::Other(code) => {
                let b = code.to_le_bytes();
                return if b.iter().all(|c| c.is_ascii_graphic() || *c == b' ') {
                    write!(f, "{}", String::from_utf8_lossy(&b))
                } else {
                    write!(f, "subtype#{code}")
                };
            }
        };
        f.write_str(name)
    }
}

/// One native format offered by the camera (`IMFSourceReader::GetNativeMediaType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeFormat {
    /// Index for `GetNativeMediaType`.
    pub index: u32,
    /// Pixel format.
    pub subtype: VideoSubtype,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frame-rate numerator (`MF_MT_FRAME_RATE` high 32 bits); 0 if unknown.
    pub fps_num: u32,
    /// Frame-rate denominator (`MF_MT_FRAME_RATE` low 32 bits); 0 if unknown.
    pub fps_den: u32,
}

impl NativeFormat {
    /// Nominal frames per second (0 if unknown).
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 { 0.0 } else { self.fps_num as f64 / self.fps_den as f64 }
    }
}

impl fmt::Display for NativeFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}x{}@{:.2}", self.subtype, self.width, self.height, self.fps())
    }
}

/// What capture format to aim for. See [`rank_formats`] for exactly how it is applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapturePreference {
    /// Preferred minimum width (default 1280).
    pub min_width: u32,
    /// Preferred minimum height (default 720).
    pub min_height: u32,
    /// Maximum width worth processing (default 1920).
    pub max_width: u32,
    /// Maximum height worth processing (default 1080).
    pub max_height: u32,
    /// Preferred minimum frame rate (default 30; 29.97 counts).
    pub min_fps: f64,
    /// Frame rates above this are not preferred over more pixels (default 60).
    pub max_useful_fps: f64,
}

impl Default for CapturePreference {
    fn default() -> Self {
        Self {
            min_width: 1280,
            min_height: 720,
            max_width: 1920,
            max_height: 1080,
            min_fps: 30.0,
            max_useful_fps: 60.0,
        }
    }
}

/// Ranks native formats best-first and returns their positions in `formats`.
/// Formats we cannot use at all ([`VideoSubtype::is_usable`] false, zero size) are left out.
///
/// Ordering (each criterion only breaks ties of the previous ones):
/// 1. within `max_width x max_height` beats larger (larger ones: smaller is better);
/// 2. tier: (≥ min size and ≥ min fps) > (≥ min fps only) > (≥ min size only) > neither —
///    frame rate is favoured over resolution when both cannot be had;
/// 3. for formats ≥ min size: frame rate (rounded, capped at `max_useful_fps`), then pixel count;
///    for smaller formats: pixel count, then frame rate;
/// 4. cheaper pixel format (NV12 > YUY2 > other raw > RGB > MJPG > H.264);
/// 5. original enumeration order.
pub fn rank_formats(formats: &[NativeFormat], pref: &CapturePreference) -> Vec<usize> {
    let mut keyed: Vec<_> = formats
        .iter()
        .enumerate()
        .filter(|(_, f)| f.subtype.is_usable() && f.width > 0 && f.height > 0)
        .map(|(i, f)| {
            let fps = f.fps();
            let pixels = f.width as i64 * f.height as i64;
            let in_cap = f.width <= pref.max_width && f.height <= pref.max_height;
            let res_ok = f.width >= pref.min_width && f.height >= pref.min_height;
            let fps_ok = fps >= pref.min_fps * 0.97;
            let tier = match (res_ok, fps_ok) {
                (true, true) => 3,
                (false, true) => 2,
                (true, false) => 1,
                (false, false) => 0,
            };
            let fps_q = fps.min(pref.max_useful_fps).round() as i64;
            let px = if in_cap { pixels } else { -pixels };
            let (a, b) = if res_ok { (fps_q, px) } else { (px, fps_q) };
            let key = (in_cap, tier, a, b, f.subtype.cost_rank(), Reverse(i));
            (Reverse(key), i)
        })
        .collect();
    keyed.sort();
    keyed.into_iter().map(|(_, i)| i).collect()
}

/// The best native format for `pref`, if any is usable.
pub fn choose_format<'a>(formats: &'a [NativeFormat], pref: &CapturePreference) -> Option<&'a NativeFormat> {
    rank_formats(formats, pref).first().map(|&i| &formats[i])
}

/// Output subtypes to request from the source reader for a given native subtype, in order.
///
/// If we can read the native format directly it comes first (no conversion cost); then NV12,
/// YUY2 and RGB32, which the reader's decoder / video processor can usually produce.
pub fn output_candidates(native: VideoSubtype) -> Vec<VideoSubtype> {
    let mut out = Vec::with_capacity(4);
    if native.luma_layout().is_some() {
        out.push(native);
    }
    for s in [VideoSubtype::Nv12, VideoSubtype::Yuy2, VideoSubtype::Rgb32] {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Media::MediaFoundation::{
        MFVideoFormat_ARGB32, MFVideoFormat_H264, MFVideoFormat_I420, MFVideoFormat_IYUV, MFVideoFormat_L8,
        MFVideoFormat_MJPG, MFVideoFormat_NV12, MFVideoFormat_RGB24, MFVideoFormat_RGB32, MFVideoFormat_UYVY,
        MFVideoFormat_YUY2, MFVideoFormat_YV12,
    };

    fn nf(index: u32, subtype: VideoSubtype, width: u32, height: u32, num: u32, den: u32) -> NativeFormat {
        NativeFormat { index, subtype, width, height, fps_num: num, fps_den: den }
    }

    fn pick(list: &[NativeFormat]) -> Option<NativeFormat> {
        choose_format(list, &CapturePreference::default()).copied()
    }

    use VideoSubtype::*;

    #[test]
    fn guid_round_trip() {
        let cases = [
            (MFVideoFormat_NV12, Nv12),
            (MFVideoFormat_YUY2, Yuy2),
            (MFVideoFormat_MJPG, Mjpg),
            (MFVideoFormat_RGB32, Rgb32),
            (MFVideoFormat_ARGB32, Argb32),
            (MFVideoFormat_RGB24, Rgb24),
            (MFVideoFormat_I420, I420),
            (MFVideoFormat_YV12, Yv12),
            (MFVideoFormat_UYVY, Uyvy),
            (MFVideoFormat_L8, L8),
            (MFVideoFormat_H264, H264),
        ];
        for (guid, st) in cases {
            assert_eq!(VideoSubtype::from_guid(&guid), st);
            assert_eq!(st.to_guid(), Some(guid), "{st}");
        }
        assert_eq!(VideoSubtype::from_guid(&MFVideoFormat_IYUV), I420);
        assert_eq!(VideoSubtype::from_guid(&GUID::from_u128(0x12345678_1234_1234_1234_123456789abc)), Other(0));
        assert_eq!(Other(fourcc(b"HEVC")).to_string(), "HEVC");
        assert_eq!(Nv12.to_string(), "NV12");
    }

    #[test]
    fn spec_example_mjpg_1080p30_wins() {
        let list = [nf(0, Mjpg, 1920, 1080, 30, 1), nf(1, Yuy2, 640, 480, 30, 1), nf(2, Nv12, 1280, 720, 10, 1)];
        assert_eq!(pick(&list).unwrap().index, 0);
        assert_eq!(rank_formats(&list, &CapturePreference::default()), vec![0, 1, 2]);
    }

    #[test]
    fn frame_rate_beats_resolution_above_720p() {
        let list = [nf(0, Mjpg, 1920, 1080, 30, 1), nf(1, Mjpg, 1280, 720, 60, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        // ...but not beyond max_useful_fps: 1080p60 beats 720p120.
        let list = [nf(0, Mjpg, 1280, 720, 120, 1), nf(1, Mjpg, 1920, 1080, 60, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
    }

    #[test]
    fn full_rate_low_res_beats_slow_high_res() {
        let list = [nf(0, Yuy2, 1280, 720, 10, 1), nf(1, Yuy2, 640, 480, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
    }

    #[test]
    fn below_min_resolution_prefers_pixels() {
        let list = [nf(0, Yuy2, 320, 240, 60, 1), nf(1, Yuy2, 640, 480, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
    }

    #[test]
    fn caps_resolution_and_picks_smallest_oversize() {
        let list = [nf(0, Mjpg, 3840, 2160, 30, 1), nf(1, Mjpg, 1920, 1080, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        let list = [nf(0, Mjpg, 7680, 4320, 30, 1), nf(1, Mjpg, 3840, 2160, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
    }

    #[test]
    fn ntsc_rate_counts_as_30_and_raw_beats_mjpg() {
        let list = [nf(0, Mjpg, 1280, 720, 30, 1), nf(1, Yuy2, 1280, 720, 30000, 1001), nf(2, Nv12, 1280, 720, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 2);
        let list = [nf(0, Mjpg, 1280, 720, 30, 1), nf(1, Yuy2, 1280, 720, 30000, 1001)];
        assert_eq!(pick(&list).unwrap().index, 1);
    }

    #[test]
    fn typical_laptop_webcam() {
        // YUY2 only at low res / low rate at high res, MJPG at full rate.
        let list = [
            nf(0, Yuy2, 640, 480, 30, 1),
            nf(1, Yuy2, 1280, 720, 10, 1),
            nf(2, Yuy2, 1920, 1080, 5, 1),
            nf(3, Mjpg, 640, 480, 30, 1),
            nf(4, Mjpg, 1280, 720, 30, 1),
            nf(5, Mjpg, 1920, 1080, 30, 1),
        ];
        assert_eq!(pick(&list).unwrap().index, 5);
    }

    #[test]
    fn unusable_formats_skipped() {
        assert_eq!(pick(&[]), None);
        assert_eq!(pick(&[nf(0, Other(fourcc(b"HEVC")), 1920, 1080, 30, 1)]), None);
        assert_eq!(pick(&[nf(0, Nv12, 0, 0, 30, 1)]), None);
        let list = [nf(0, Other(fourcc(b"HEVC")), 1920, 1080, 30, 1), nf(1, Nv12, 640, 360, 15, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        // Unknown frame rate (den 0) still usable, ranked as 0 fps.
        let list = [nf(0, Nv12, 1280, 720, 0, 0), nf(1, Nv12, 1280, 720, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
    }

    #[test]
    fn output_candidate_order() {
        assert_eq!(output_candidates(Mjpg), vec![Nv12, Yuy2, Rgb32]);
        assert_eq!(output_candidates(Yuy2), vec![Yuy2, Nv12, Rgb32]);
        assert_eq!(output_candidates(Nv12), vec![Nv12, Yuy2, Rgb32]);
        assert_eq!(output_candidates(L8), vec![L8, Nv12, Yuy2, Rgb32]);
        assert_eq!(output_candidates(H264), vec![Nv12, Yuy2, Rgb32]);
    }
}
