//! Text rasterization with GDI: `DrawTextW` in Segoe UI into a 32-bpp DIB section, white on
//! black with grayscale anti-aliasing, then reduced to an 8-bit coverage mask.
//!
//! The coverage mask is uploaded as an `R8Unorm` texture; the UI shader multiplies the
//! (premultiplied) tint colour by coverage, which is exactly premultiplied-alpha text without
//! storing three redundant channels.

use windows::Win32::Foundation::{COLORREF, RECT};
use windows::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS, CreateCompatibleDC,
    CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DRAW_TEXT_FORMAT, DT_CALCRECT,
    DT_CENTER, DT_NOPREFIX, DT_WORDBREAK, DeleteDC, DeleteObject, DrawTextW, FF_DONTCARE, FW_NORMAL, FW_SEMIBOLD,
    GdiFlush, HBITMAP, HDC, HFONT, HGDIOBJ, OUT_TT_PRECIS, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows::core::w;

use crate::ui::TextKey;

/// Rasterized text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextBitmap {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row-major coverage, `width * height` bytes.
    pub coverage: Vec<u8>,
}

/// Coverage from white-on-black BGRA pixels: the maximum of the colour channels (GDI does
/// not write alpha).
pub fn coverage_from_bgra(bgra: &[u8]) -> Vec<u8> {
    bgra.as_chunks::<4>().0.iter().map(|p| p[0].max(p[1]).max(p[2])).collect()
}

/// Horizontal padding added around measured text so anti-aliased edges are not clipped.
const PAD: i32 = 2;

struct DcGuard {
    dc: HDC,
    old_font: HGDIOBJ,
    font: HFONT,
    old_bmp: Option<HGDIOBJ>,
    bmp: Option<HBITMAP>,
}

impl Drop for DcGuard {
    fn drop(&mut self) {
        // SAFETY: restores the DC's original objects, then deletes the objects we created.
        unsafe {
            if let Some(old) = self.old_bmp {
                SelectObject(self.dc, old);
            }
            SelectObject(self.dc, self.old_font);
            if let Some(b) = self.bmp {
                let _ = DeleteObject(b.into());
            }
            let _ = DeleteObject(self.font.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

/// Renders `key` (multi-line, centred, wrapped at `max_width`). `None` if GDI fails or the
/// string is empty.
pub fn rasterize(key: &TextKey) -> Option<TextBitmap> {
    if key.text.trim().is_empty() {
        return None;
    }
    let mut wide: Vec<u16> = key.text.encode_utf16().collect();
    let format: DRAW_TEXT_FORMAT = DT_NOPREFIX | DT_WORDBREAK | DT_CENTER;
    // SAFETY: GDI objects are created, used and released on this thread; DcGuard restores and
    // deletes them on every exit path. The DIB pointer is only read after GdiFlush and before
    // the bitmap is deleted.
    unsafe {
        let dc = CreateCompatibleDC(None);
        if dc.is_invalid() {
            return None;
        }
        let weight = if key.bold { FW_SEMIBOLD.0 } else { FW_NORMAL.0 } as i32;
        let font = CreateFontW(
            -(key.size_px as i32),
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_TT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            ANTIALIASED_QUALITY,
            u32::from(DEFAULT_PITCH.0 | FF_DONTCARE.0),
            w!("Segoe UI"),
        );
        if font.is_invalid() {
            let _ = DeleteDC(dc);
            return None;
        }
        let old_font = SelectObject(dc, font.into());
        let mut guard = DcGuard { dc, old_font, font, old_bmp: None, bmp: None };

        let mut rc = RECT { left: 0, top: 0, right: key.max_width as i32, bottom: 0 };
        let h = DrawTextW(dc, &mut wide, &mut rc, format | DT_CALCRECT);
        if h <= 0 {
            return None;
        }
        let width = (rc.right - rc.left).clamp(1, 16384) + 2 * PAD;
        let height = (rc.bottom - rc.top).clamp(1, 16384);

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let bmp = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
        guard.bmp = Some(bmp);
        if bits.is_null() {
            return None;
        }
        let len = (width as usize) * (height as usize) * 4;
        std::ptr::write_bytes(bits.cast::<u8>(), 0, len);
        guard.old_bmp = Some(SelectObject(dc, bmp.into()));

        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, COLORREF(0x00FF_FFFF));
        let mut draw_rc = RECT { left: PAD, top: 0, right: width - PAD, bottom: height };
        DrawTextW(dc, &mut wide, &mut draw_rc, format);
        let _ = GdiFlush();

        let pixels = std::slice::from_raw_parts(bits.cast::<u8>(), len);
        let coverage = coverage_from_bgra(pixels);
        drop(guard);
        Some(TextBitmap { width: width as u32, height: height as u32, coverage })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_is_max_channel() {
        let px = [0, 0, 0, 0, 10, 200, 30, 0, 255, 255, 255, 7];
        assert_eq!(coverage_from_bgra(&px), vec![0, 200, 255]);
        assert!(coverage_from_bgra(&[1, 2, 3]).is_empty());
    }

    /// Memory-DC rasterization only: no window, no GPU.
    #[test]
    fn rasterizes_and_wraps_offscreen() {
        let key = TextKey::new("Hello", 20.0, false, 400.0);
        let bmp = rasterize(&key).expect("GDI text");
        assert!(bmp.width > 20 && bmp.height >= 18, "{}x{}", bmp.width, bmp.height);
        assert_eq!(bmp.coverage.len(), (bmp.width * bmp.height) as usize);
        assert!(bmp.coverage.iter().any(|&c| c > 200));
        assert!(bmp.coverage.iter().filter(|&&c| c == 0).count() > bmp.coverage.len() / 3);
        let long = TextKey::new("word ".repeat(40), 20.0, true, 200.0);
        let wrapped = rasterize(&long).unwrap();
        assert!(wrapped.width <= 200 + 2 * PAD as u32, "{}", wrapped.width);
        assert!(wrapped.height > 3 * bmp.height, "{}", wrapped.height);
        assert!(rasterize(&TextKey::new("  ", 20.0, false, 100.0)).is_none());
    }
}
