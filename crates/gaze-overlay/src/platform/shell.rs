//! Shell helpers: open a folder in Explorer, show a fatal error box, DPI awareness.

use std::path::{Path, PathBuf};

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

/// The system folder picker (blocking: call it on its own thread, which it initialises for
/// COM). `None` when cancelled or unavailable.
pub fn pick_folder(title: &str, initial: Option<&Path>) -> Option<PathBuf> {
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize};
    use windows::Win32::UI::Shell::{FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog, IShellItem, SHCreateItemFromParsingName, SIGDN_FILESYSPATH};

    // SAFETY: COM initialisation of this (new, dedicated) thread; balanced below when it succeeded.
    let init = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) };
    let result = (|| -> windows::core::Result<Option<PathBuf>> {
        // SAFETY: standard IFileOpenDialog use on an STA thread; every string outlives its call
        // and the returned path buffer is freed with CoTaskMemFree as documented.
        unsafe {
            let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            dialog.SetOptions(dialog.GetOptions()? | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM)?;
            dialog.SetTitle(&HSTRING::from(title))?;
            if let Some(dir) = initial.filter(|d| d.is_dir())
                && let Ok(item) = SHCreateItemFromParsingName::<_, _, IShellItem>(&HSTRING::from(dir.as_os_str()), None)
            {
                let _ = dialog.SetFolder(&item);
            }
            if dialog.Show(None).is_err() {
                // Cancelled (ERROR_CANCELLED) or failed: nothing chosen.
                return Ok(None);
            }
            let item = dialog.GetResult()?;
            let name = item.GetDisplayName(SIGDN_FILESYSPATH)?;
            let path = name.to_string().ok().map(PathBuf::from);
            CoTaskMemFree(Some(name.0 as *const core::ffi::c_void));
            Ok(path)
        }
    })();
    if init.is_ok() {
        // SAFETY: balances the successful CoInitializeEx above on the same thread.
        unsafe { CoUninitialize() };
    }
    result.unwrap_or_else(|e| {
        tracing::warn!("folder picker failed: {e}");
        None
    })
}

/// Fatal startup error box. Only used when the app cannot start at all; it does not force
/// itself to the foreground (a background launch will just flash in the taskbar).
pub fn error_box(text: &str) {
    // SAFETY: plain FFI call with valid strings; no owner window.
    unsafe {
        MessageBoxW(None, &HSTRING::from(text), w!("gaze-overlay"), MB_OK | MB_ICONERROR);
    }
}
