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
///
/// The default picks the largest mode up to 1920x1080 that runs at 30 fps (a C920 gets
/// 1080p30, not 720p and not its 2304x1536 mode at 2 fps).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapturePreference {
    /// Maximum width worth processing (default 1920).
    pub max_width: u32,
    /// Maximum height worth processing (default 1080).
    pub max_height: u32,
    /// Frame rate a mode must reach to compete on resolution (default 30; 29.97 counts).
    pub min_fps: f64,
    /// Second-best frame rate, used when no mode reaches `min_fps` (default 24; 23.976 counts).
    pub fallback_fps: f64,
    /// Frame rates above this all count the same (default 60): among modes of the same size
    /// and pixel format the rate closest to it wins.
    pub max_useful_fps: f64,
}

impl Default for CapturePreference {
    fn default() -> Self {
        Self { max_width: 1920, max_height: 1080, min_fps: 30.0, fallback_fps: 24.0, max_useful_fps: 60.0 }
    }
}

/// Frame rates within 3% below a threshold count as reaching it (29.97 for 30, 23.976 for 24).
const RATE_TOLERANCE: f64 = 0.97;

/// Ranks native formats best-first and returns their positions in `formats`.
/// Formats we cannot use at all ([`VideoSubtype::is_usable`] false, zero size) are left out.
///
/// Ordering (each criterion only breaks ties of the previous ones):
/// 1. within `max_width x max_height` beats larger (larger ones: smaller is better);
/// 2. rate tier: reaches `min_fps` > reaches `fallback_fps` > slower;
/// 3. in the first two tiers: more pixels, then a higher frame rate (rounded, capped at
///    `max_useful_fps`); in the slow tier: frame rate first, then pixels;
/// 4. cheaper pixel format, uncompressed first (NV12 > YUY2 > other raw > RGB > MJPG > H.264);
/// 5. the rate nearest `max_useful_fps` (no faster than useful);
/// 6. original enumeration order.
pub fn rank_formats(formats: &[NativeFormat], pref: &CapturePreference) -> Vec<usize> {
    let mut keyed: Vec<_> = formats
        .iter()
        .enumerate()
        .filter(|(_, f)| f.subtype.is_usable() && f.width > 0 && f.height > 0)
        .map(|(i, f)| {
            let fps = f.fps();
            let pixels = f.width as i64 * f.height as i64;
            let in_cap = f.width <= pref.max_width && f.height <= pref.max_height;
            let tier = if fps >= pref.min_fps * RATE_TOLERANCE {
                2
            } else if fps >= pref.fallback_fps * RATE_TOLERANCE {
                1
            } else {
                0
            };
            let fps_q = fps.min(pref.max_useful_fps).round() as i64;
            let excess = (fps - pref.max_useful_fps).max(0.0).round() as i64;
            let px = if in_cap { pixels } else { -pixels };
            let (a, b) = if tier > 0 { (px, fps_q) } else { (fps_q, px) };
            let key = (in_cap, tier, a, b, f.subtype.cost_rank(), Reverse(excess), Reverse(i));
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
    fn resolution_wins_once_30_fps_is_reached() {
        let list = [nf(0, Mjpg, 1280, 720, 60, 1), nf(1, Mjpg, 1920, 1080, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        let list = [nf(0, Mjpg, 1280, 720, 120, 1), nf(1, Mjpg, 1920, 1080, 60, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        // Same size: the higher rate, up to max_useful_fps; beyond it, the useful one.
        let list = [nf(0, Nv12, 1920, 1080, 30, 1), nf(1, Nv12, 1920, 1080, 60, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        let capped = CapturePreference { max_useful_fps: 30.0, ..CapturePreference::default() };
        assert_eq!(choose_format(&list, &capped).unwrap().index, 0);
        // Capped at 30: the uncompressed 1080p30 beats MJPG 1080p60.
        let list = [nf(0, Mjpg, 1920, 1080, 60, 1), nf(1, Nv12, 1920, 1080, 30, 1)];
        assert_eq!(choose_format(&list, &capped).unwrap().index, 1);
    }

    #[test]
    fn full_rate_low_res_beats_slow_high_res() {
        let list = [nf(0, Yuy2, 1280, 720, 10, 1), nf(1, Yuy2, 640, 480, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        let list = [nf(0, Yuy2, 320, 240, 60, 1), nf(1, Yuy2, 640, 480, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
    }

    #[test]
    fn falls_back_to_24_fps_then_to_the_fastest() {
        // Nothing at 30: the largest mode at 24 (23.976 counts) beats a smaller 20 fps one.
        let list = [nf(0, Yuy2, 640, 480, 20, 1), nf(1, Yuy2, 1280, 720, 24000, 1001), nf(2, Yuy2, 960, 540, 25, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        // 30 fps at a small size still beats 24 fps at a large one.
        let list = [nf(0, Nv12, 1920, 1080, 24, 1), nf(1, Nv12, 640, 360, 30, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        // Nothing reaches 24: the fastest, then the largest.
        let list = [nf(0, Yuy2, 1920, 1080, 5, 1), nf(1, Yuy2, 1280, 720, 15, 1), nf(2, Yuy2, 640, 480, 15, 1)];
        assert_eq!(pick(&list).unwrap().index, 1);
        assert_eq!(rank_formats(&list, &CapturePreference::default()), vec![1, 2, 0]);
    }

    /// The Logitech C920's native list (as Media Foundation reports it, abridged to its shape):
    /// YUY2 only at low rates above 640x480, NV12 and MJPG at 30 fps at every size up to 1080p,
    /// H.264 too, and a 2304x1536 YUY2 mode at 2 fps.
    #[test]
    fn logitech_c920_gets_uncompressed_1080p30() {
        let sizes = [(640, 480), (160, 90), (160, 120), (176, 144), (320, 180), (320, 240), (352, 288), (432, 240), (640, 360), (800, 448), (800, 600), (864, 480), (960, 720), (1024, 576), (1280, 720), (1600, 896), (1920, 1080)];
        let mut list = Vec::new();
        let mut i = 0;
        let mut push = |list: &mut Vec<NativeFormat>, s, w, h, num, den| {
            list.push(nf(i, s, w, h, num, den));
            i += 1;
        };
        for &(w, h) in &sizes {
            let yuy2_fps = match w * h {
                p if p <= 640 * 480 => 30,
                p if p <= 960 * 720 => 15,
                p if p <= 1280 * 720 => 10,
                p if p <= 1600 * 896 => 7,
                _ => 5,
            };
            push(&mut list, Yuy2, w, h, yuy2_fps, 1);
        }
        push(&mut list, Yuy2, 2304, 1296, 2, 1);
        push(&mut list, Yuy2, 2304, 1536, 2, 1);
        for &(w, h) in &sizes {
            push(&mut list, Nv12, w, h, 30, 1);
        }
        for &(w, h) in &sizes {
            push(&mut list, Mjpg, w, h, 30, 1);
            push(&mut list, H264, w, h, 30, 1);
        }
        let best = pick(&list).unwrap();
        assert_eq!((best.subtype, best.width, best.height, best.fps()), (Nv12, 1920, 1080, 30.0), "{best}");
        // The next choices if the camera refuses it: the same mode as MJPG, then H.264.
        let ranked = rank_formats(&list, &CapturePreference::default());
        let next: Vec<String> = ranked[1..3].iter().map(|&i| list[i].to_string()).collect();
        assert_eq!(next, ["MJPG 1920x1080@30.00", "H264 1920x1080@30.00"]);
        // Without NV12 (some driver versions): MJPG 1080p30, not YUY2 1080p5 or 720p.
        let no_nv12: Vec<NativeFormat> = list.iter().copied().filter(|f| f.subtype != Nv12).collect();
        assert_eq!(pick(&no_nv12).unwrap().to_string(), "MJPG 1920x1080@30.00");
        // YUY2 only: 640x480 at 30 beats 1080p at 5.
        let yuy2: Vec<NativeFormat> = list.iter().copied().filter(|f| f.subtype == Yuy2).collect();
        assert_eq!(pick(&yuy2).unwrap().to_string(), "YUY2 640x480@30.00");
        // A tighter cap picks the largest mode inside it.
        let p720 = CapturePreference { max_width: 1280, max_height: 720, ..CapturePreference::default() };
        assert_eq!(choose_format(&list, &p720).unwrap().to_string(), "NV12 1280x720@30.00");
    }

    #[test]
    fn uncompressed_beats_mjpg_at_the_same_size_and_rate() {
        let list = [nf(0, Mjpg, 1920, 1080, 30, 1), nf(1, H264, 1920, 1080, 30, 1), nf(2, Yuy2, 1920, 1080, 30, 1), nf(3, Nv12, 1920, 1080, 30, 1)];
        assert_eq!(rank_formats(&list, &CapturePreference::default()), vec![3, 2, 0, 1]);
        // But not at the cost of resolution: MJPG 1080p30 beats NV12 720p30.
        let list = [nf(0, Nv12, 1280, 720, 30, 1), nf(1, Mjpg, 1920, 1080, 30, 1)];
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
