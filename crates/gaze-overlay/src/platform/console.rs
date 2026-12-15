//! Console attachment for a `windows`-subsystem binary, and a Ctrl+C handler that asks the
//! app to quit cleanly (so the tray icon is removed).

use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::System::Console::{
    ATTACH_PARENT_PROCESS, AttachConsole, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT, SetConsoleCtrlHandler,
};
use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
use windows::core::BOOL;

static CLOSE_TARGET: AtomicIsize = AtomicIsize::new(0);

/// Longest the handler blocks waiting for the app's cleanup on a close/logoff/shutdown event.
/// Windows terminates the process after ~5 s regardless.
const CLEANUP_WAIT: Duration = Duration::from_millis(4000);

/// Attaches to the console of the parent process (if launched from a terminal) so `println!`
/// and the log reach it. Returns true if attached. Never creates a console window.
pub fn attach_parent_console() -> bool {
    // SAFETY: plain FFI call; failure just means there is no parent console.
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) }.is_ok()
}

/// Events after which Windows terminates the process as soon as the handler returns, so the
/// handler itself must wait for the app to clean up (Ctrl+C/Ctrl+Break do not terminate when
/// handled).
fn terminates_when_handled(ctrl_type: u32) -> bool {
    matches!(ctrl_type, CTRL_CLOSE_EVENT | CTRL_LOGOFF_EVENT | CTRL_SHUTDOWN_EVENT)
}

/// Polls `done` until it returns true or `timeout` passes. Returns whether it completed.
fn wait_until(timeout: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
}

unsafe extern "system" fn ctrl_handler(ctrl_type: u32) -> BOOL {
    let target = CLOSE_TARGET.load(Ordering::Acquire);
    if target == 0 {
        return BOOL(0);
    }
    // SAFETY: PostMessageW is thread-safe (this runs on a console thread).
    let ok = unsafe { PostMessageW(Some(HWND(target as *mut core::ffi::c_void)), WM_CLOSE, WPARAM(0), LPARAM(0)) };
    if ok.is_ok() && terminates_when_handled(ctrl_type) {
        // The app clears the target at the start of its shutdown and removes the tray icon
        // right after; returning earlier would kill the process first and leave a ghost icon.
        wait_until(CLEANUP_WAIT, || CLOSE_TARGET.load(Ordering::Acquire) == 0 && !super::tray::icon_live());
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT};

    #[test]
    fn only_terminating_events_wait_for_cleanup() {
        assert!(terminates_when_handled(CTRL_CLOSE_EVENT));
        assert!(terminates_when_handled(CTRL_LOGOFF_EVENT));
        assert!(terminates_when_handled(CTRL_SHUTDOWN_EVENT));
        assert!(!terminates_when_handled(CTRL_C_EVENT));
        assert!(!terminates_when_handled(CTRL_BREAK_EVENT));
    }

    #[test]
    fn wait_until_completes_or_times_out() {
        let mut n = 0;
        assert!(wait_until(Duration::from_secs(5), || {
            n += 1;
            n >= 3
        }));
        assert_eq!(n, 3);
        let t0 = Instant::now();
        assert!(!wait_until(Duration::from_millis(50), || false));
        assert!(t0.elapsed() >= Duration::from_millis(50) && t0.elapsed() < Duration::from_secs(2));
    }
}
