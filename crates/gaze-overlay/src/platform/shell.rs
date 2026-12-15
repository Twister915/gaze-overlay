//! Shell helpers: open a folder in Explorer, show a fatal error box, DPI awareness.

use std::path::Path;

use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW, SW_SHOWNORMAL};
use windows::core::{HSTRING, PCWSTR, w};

/// Per-monitor-v2 DPI awareness: all coordinates are physical pixels. Must run before any
/// window is created or monitor is queried.
pub fn set_dpi_awareness() {
    // SAFETY: plain FFI call at startup.
    if let Err(e) = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) } {
        // Fails with ACCESS_DENIED if a manifest already set it; harmless.
        tracing::debug!("SetProcessDpiAwarenessContext: {e}");
    }
}

/// Opens `dir` in Explorer (user-initiated from the tray menu).
pub fn open_folder(dir: &Path) {
    let _ = std::fs::create_dir_all(dir);
    let path = HSTRING::from(dir.as_os_str());
    // SAFETY: plain FFI call with valid strings.
    let r = unsafe { ShellExecuteW(None, w!("open"), &path, PCWSTR::null(), PCWSTR::null(), SW_SHOWNORMAL) };
    if r.0 as isize <= 32 {
        tracing::warn!("could not open {}", dir.display());
    }
}

/// Fatal startup error box. Only used when the app cannot start at all; it does not force
/// itself to the foreground (a background launch will just flash in the taskbar).
pub fn error_box(text: &str) {
    // SAFETY: plain FFI call with valid strings; no owner window.
    unsafe {
        MessageBoxW(None, &HSTRING::from(text), w!("gaze-overlay"), MB_OK | MB_ICONERROR);
    }
}
