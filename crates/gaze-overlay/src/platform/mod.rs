//! Thin Win32 wrappers. Everything that touches user32/gdi32/shell32 lives here so the rest
//! of the crate stays testable.
//!
//! None of these functions are called from unit tests except the pure helpers
//! (`monitor::select_monitor`, `tray::icon_pixels`, `gdi_text::coverage_from_bgra`, ...); the
//! ones that create windows, register hotkeys or add tray icons are only exercised by the
//! `#[ignore]`d tests and at runtime.

pub mod console;
pub mod gdi_text;
pub mod hotkeys;
pub mod monitor;
pub mod settings_window;
pub mod shell;
pub mod single_instance;
pub mod timer;
pub mod tray;
pub mod window;

/// Cursor position in physical virtual-desktop pixels (the process is per-monitor-v2 DPI
/// aware). `None` if unavailable (e.g. secure desktop).
pub fn cursor_pos() -> Option<[i32; 2]> {
    let mut p = windows::Win32::Foundation::POINT::default();
    // SAFETY: valid out-pointer.
    unsafe { windows::Win32::UI::WindowsAndMessaging::GetCursorPos(&mut p) }.ok()?;
    Some([p.x, p.y])
}

/// Encodes a string as a NUL-terminated UTF-16 buffer.
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Copies `s` into a fixed UTF-16 buffer, truncating and always NUL-terminating.
pub fn copy_to_wide_buf(s: &str, buf: &mut [u16]) {
    if buf.is_empty() {
        return;
    }
    let max = buf.len() - 1;
    let mut n = 0;
    for (dst, src) in buf.iter_mut().zip(s.encode_utf16().take(max)) {
        *dst = src;
        n += 1;
    }
    for b in &mut buf[n..] {
        *b = 0;
    }
}

/// Decodes a NUL-terminated UTF-16 buffer.
pub fn from_wide_buf(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_helpers() {
        assert_eq!(wide("ab"), vec![97, 98, 0]);
        let mut buf = [7u16; 4];
        copy_to_wide_buf("hello", &mut buf);
        assert_eq!(buf, [104, 101, 108, 0]);
        assert_eq!(from_wide_buf(&buf), "hel");
        let mut buf = [7u16; 8];
        copy_to_wide_buf("hi", &mut buf);
        assert_eq!(from_wide_buf(&buf), "hi");
        assert!(buf[2..].iter().all(|&c| c == 0));
        copy_to_wide_buf("x", &mut []);
    }
}
