//! Console attachment for a `windows`-subsystem binary, and a Ctrl+C handler that asks the
//! app to quit cleanly (so the tray icon is removed).

use std::sync::atomic::{AtomicIsize, Ordering};

use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole, SetConsoleCtrlHandler};
use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
use windows::core::BOOL;

static CLOSE_TARGET: AtomicIsize = AtomicIsize::new(0);

/// Attaches to the console of the parent process (if launched from a terminal) so `println!`
/// and the log reach it. Returns true if attached. Never creates a console window.
pub fn attach_parent_console() -> bool {
    // SAFETY: plain FFI call; failure just means there is no parent console.
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) }.is_ok()
}

unsafe extern "system" fn ctrl_handler(_ctrl_type: u32) -> BOOL {
    let target = CLOSE_TARGET.load(Ordering::Acquire);
    if target == 0 {
        return BOOL(0);
    }
    // SAFETY: PostMessageW is thread-safe (this runs on a console thread).
    let ok = unsafe { PostMessageW(Some(HWND(target as *mut core::ffi::c_void)), WM_CLOSE, WPARAM(0), LPARAM(0)) };
    BOOL(i32::from(ok.is_ok()))
}

/// On Ctrl+C / Ctrl+Break / console close, post `WM_CLOSE` to `hwnd` instead of killing the
/// process. Call only when a console is attached.
pub fn install_ctrl_handler(hwnd: HWND) {
    CLOSE_TARGET.store(hwnd.0 as isize, Ordering::Release);
    // SAFETY: registering a handler function with 'static lifetime.
    if let Err(e) = unsafe { SetConsoleCtrlHandler(Some(ctrl_handler), true) } {
        tracing::debug!("SetConsoleCtrlHandler failed: {e}");
    }
}

/// Stops redirecting Ctrl+C (before the window goes away).
pub fn clear_ctrl_target() {
    CLOSE_TARGET.store(0, Ordering::Release);
}
