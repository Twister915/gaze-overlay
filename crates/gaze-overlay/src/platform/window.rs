//! The two windows the app uses, and the message pump.
//!
//! * **Overlay window**: borderless popup covering one monitor, rendered by wgpu through a
//!   DirectComposition visual. Extended styles:
//!   - `WS_EX_NOREDIRECTIONBITMAP`: no GDI redirection surface, so the only content is the
//!     composition swapchain (required for per-pixel alpha with DXGI-from-visual, and it means
//!     the window shows *nothing* until the first transparent frame is presented);
//!   - `WS_EX_LAYERED | WS_EX_TRANSPARENT`: the combination that makes a window invisible to
//!     hit-testing across processes (clicks go to the game). The layered attributes are set to
//!     a constant alpha of 255 so the window is shown at all;
//!   - `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST`: never takes focus, never in
//!     Alt-Tab or the taskbar, above the game.
//!
//!   `WM_NCHITTEST → HTTRANSPARENT` and `WM_MOUSEACTIVATE → MA_NOACTIVATE` as belt and braces.
//! * **Control window**: hidden tool window that owns the tray icon, the hotkeys and receives
//!   wake-ups from the backend, `TaskbarCreated` and `WM_DISPLAYCHANGE`. Keeping these off the
//!   overlay means the overlay can be destroyed and recreated (GPU recovery) without losing
//!   them.
//!
//! The window procedure never touches app state: it only queues [`WinEvent`]s in a
//! thread-local, which the main loop drains. This makes re-entrancy (e.g. `SetWindowPos`
//! synchronously sending messages) harmless and keeps the wndproc panic-free.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, HTTRANSPARENT, HWND_TOPMOST, LWA_ALPHA,
    MA_NOACTIVATE, MSG, PM_REMOVE, PeekMessageW, PostMessageW, RegisterClassExW, RegisterWindowMessageW, SW_HIDE,
    SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOOWNERZORDER, SWP_NOSIZE, SetLayeredWindowAttributes,
    SetWindowPos, ShowWindow, TranslateMessage, WM_APP, WM_CLOSE, WM_CONTEXTMENU, WM_DISPLAYCHANGE, WM_DPICHANGED,
    WM_ENDSESSION, WM_ERASEBKGND, WM_HOTKEY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_NCHITTEST, WM_QUERYENDSESSION, WM_QUIT,
    WM_RBUTTONUP, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows::Win32::UI::Shell::NIN_BALLOONUSERCLICK;
use windows::core::{PCWSTR, w};

use super::monitor::RectI;
use crate::backend::UiWaker;

/// Tray icon callback message.
pub const WM_APP_TRAY: u32 = WM_APP + 1;
/// Backend wake-up message.
pub const WM_APP_WAKE: u32 = WM_APP + 2;

const CLASS_NAME: PCWSTR = w!("GazeOverlayWindowClass");

/// Something the main loop must handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WinEvent {
    /// `WM_HOTKEY` with this id.
    Hotkey(i32),
    /// The tray icon was right-clicked (show the menu).
    TrayActivate,
    /// The tray icon was left-clicked: the menu, unless a double-click follows.
    TrayClick,
    /// The tray icon was double-clicked (open the settings).
    TrayDoubleClick,
    /// The tray notification was clicked (open the settings).
    BalloonClick,
    /// Display configuration or resolution changed.
    DisplayChanged,
    /// The overlay's DPI changed.
    DpiChanged,
    /// Someone asked us to close (WM_CLOSE, console Ctrl+C).
    CloseRequested,
    /// The session is ending.
    EndSession,
    /// Explorer restarted; re-add the tray icon.
    TaskbarCreated,
}

thread_local! {
    static EVENTS: RefCell<Vec<WinEvent>> = const { RefCell::new(Vec::new()) };
}

static TASKBAR_CREATED: AtomicU32 = AtomicU32::new(0);
/// The last tray message was a double-click (its button-up is not a click).
static AFTER_DOUBLE_CLICK: AtomicBool = AtomicBool::new(false);

fn push_event(ev: WinEvent) {
    EVENTS.with(|q| {
        // try_borrow_mut never fails in practice (the queue is only borrowed for a `take`), and
        // must not panic inside a window procedure.
        if let Ok(mut q) = q.try_borrow_mut() {
            q.push(ev);
        }
    });
}

/// Takes all queued window events.
pub fn take_events() -> Vec<WinEvent> {
    EVENTS.with(|q| q.try_borrow_mut().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default())
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_ERASEBKGND => LRESULT(1),
        WM_HOTKEY => {
            push_event(WinEvent::Hotkey(wparam.0 as i32));
            LRESULT(0)
        }
        WM_APP_TRAY => {
            let m = (lparam.0 & 0xFFFF) as u32;
            // A double-click arrives as down, up, double-click, up: the second up is not a click.
            if m == WM_LBUTTONDBLCLK {
                AFTER_DOUBLE_CLICK.store(true, Ordering::Relaxed);
                push_event(WinEvent::TrayDoubleClick);
            } else if m == WM_LBUTTONUP {
                if !AFTER_DOUBLE_CLICK.swap(false, Ordering::Relaxed) {
                    push_event(WinEvent::TrayClick);
                }
            } else if m == WM_RBUTTONUP || m == WM_CONTEXTMENU {
                push_event(WinEvent::TrayActivate);
            } else if m == NIN_BALLOONUSERCLICK {
                push_event(WinEvent::BalloonClick);
            }
            LRESULT(0)
        }
        // The wake message only needs to wake MsgWaitForMultipleObjectsEx; nothing to queue.
        WM_APP_WAKE => LRESULT(0),
        WM_DISPLAYCHANGE => {
            push_event(WinEvent::DisplayChanged);
            LRESULT(0)
        }
        WM_DPICHANGED => {
            // We size the window to the monitor ourselves; ignore the suggested rectangle.
            push_event(WinEvent::DpiChanged);
            LRESULT(0)
        }
        WM_CLOSE => {
            push_event(WinEvent::CloseRequested);
            LRESULT(0)
        }
        WM_QUERYENDSESSION => LRESULT(1),
        WM_ENDSESSION => {
            if wparam.0 != 0 {
                push_event(WinEvent::EndSession);
            }
            LRESULT(0)
        }
        m if m != 0 && m == TASKBAR_CREATED.load(Ordering::Relaxed) => {
            push_event(WinEvent::TaskbarCreated);
            LRESULT(0)
        }
        // SAFETY: forwarding the unmodified message to the default procedure.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn hinstance() -> windows::core::Result<HINSTANCE> {
    // SAFETY: GetModuleHandleW(None) returns the handle of the current executable.
    let m = unsafe { GetModuleHandleW(None) }?;
    Ok(HINSTANCE(m.0))
}

fn register_class() -> windows::core::Result<HINSTANCE> {
    use std::sync::OnceLock;
    static REGISTERED: OnceLock<bool> = OnceLock::new();
    let hinst = hinstance()?;
    let ok = *REGISTERED.get_or_init(|| {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wndproc),
            hInstance: hinst,
            lpszClassName: CLASS_NAME,
            // No cursor, no background brush, no icon: the overlay never paints with GDI.
            ..Default::default()
        };
        // SAFETY: `wc` is fully initialised and the class name is a static string.
        let atom = unsafe { RegisterClassExW(&wc) };
        // SAFETY: plain FFI call with a static string.
        let msg = unsafe { RegisterWindowMessageW(w!("TaskbarCreated")) };
        TASKBAR_CREATED.store(msg, Ordering::Relaxed);
        atom != 0
    });
    if ok { Ok(hinst) } else { Err(windows::core::Error::from_thread()) }
}

/// A window destroyed on drop.
#[derive(Debug)]
pub struct OwnedWindow {
    hwnd: HWND,
}

impl OwnedWindow {
    /// The handle.
    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// The handle as an integer (for `raw-window-handle` and cross-thread posting).
    pub fn raw(&self) -> isize {
        self.hwnd.0 as isize
    }
}

impl Drop for OwnedWindow {
    fn drop(&mut self) {
        // SAFETY: we created this window on this thread and destroy it exactly once.
        if let Err(e) = unsafe { DestroyWindow(self.hwnd) } {
            tracing::debug!("DestroyWindow failed: {e}");
        }
    }
}

/// Extended styles of the overlay window (see module docs).
pub const OVERLAY_EX_STYLE: u32 = WS_EX_NOREDIRECTIONBITMAP.0
    | WS_EX_LAYERED.0
    | WS_EX_TRANSPARENT.0
    | WS_EX_NOACTIVATE.0
    | WS_EX_TOOLWINDOW.0
    | WS_EX_TOPMOST.0;

/// The click-through part of [`OVERLAY_EX_STYLE`].
pub const CLICK_THROUGH_EX_STYLE: u32 = WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0;

/// Extended styles for the overlay. `click_through = false` (`[overlay] click_through`, a
/// diagnostic switch only) drops `WS_EX_LAYERED | WS_EX_TRANSPARENT`: the overlay then
/// swallows mouse input on its monitor.
pub fn overlay_ex_style(click_through: bool) -> u32 {
    if click_through { OVERLAY_EX_STYLE } else { OVERLAY_EX_STYLE & !CLICK_THROUGH_EX_STYLE }
}

/// Creates the overlay window, **hidden**, covering `rect`.
pub fn create_overlay_window(rect: RectI, click_through: bool) -> windows::core::Result<OwnedWindow> {
    let ex_style = overlay_ex_style(click_through);
    let hinst = register_class()?;
    // SAFETY: registered class, static strings, no parent; the window is created without
    // WS_VISIBLE so nothing is shown (and nothing is activated) until we explicitly show it.
    let hwnd = unsafe {
        CreateWindowExW(
            windows::Win32::UI::WindowsAndMessaging::WINDOW_EX_STYLE(ex_style),
            CLASS_NAME,
            w!("gaze-overlay"),
            WS_POPUP,
            rect.left,
            rect.top,
            rect.width() as i32,
            rect.height() as i32,
            None,
            None,
            Some(hinst),
            None,
        )
    }?;
    let win = OwnedWindow { hwnd };
    if ex_style & WS_EX_LAYERED.0 != 0 {
        // A layered window is invisible until its layered attributes are set. Constant alpha
        // 255: per-pixel alpha comes from the composition swapchain.
        // SAFETY: valid window handle owned by this thread, created with WS_EX_LAYERED.
        unsafe { SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA) }?;
    }
    Ok(win)
}

/// Creates the hidden control window.
pub fn create_control_window() -> windows::core::Result<OwnedWindow> {
    let hinst = register_class()?;
    // SAFETY: as above; never shown.
    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            CLASS_NAME,
            w!("gaze-overlay control"),
            WS_POPUP,
            0,
            0,
            0,
            0,
            None,
            None,
            Some(hinst),
            None,
        )
    }?;
    Ok(OwnedWindow { hwnd })
}

/// Moves/resizes the overlay to exactly `rect` and puts it at the top of the topmost band,
/// without activating it or changing its visibility.
pub fn fit_to_rect(win: &OwnedWindow, rect: RectI) {
    // SAFETY: valid window; SWP_NOACTIVATE keeps focus where it is.
    let r = unsafe {
        SetWindowPos(
            win.hwnd,
            Some(HWND_TOPMOST),
            rect.left,
            rect.top,
            rect.width() as i32,
            rect.height() as i32,
            SWP_NOACTIVATE | SWP_NOOWNERZORDER,
        )
    };
    if let Err(e) = r {
        tracing::warn!("SetWindowPos (fit) failed: {e}");
    }
}

/// Re-asserts topmost z-order (games re-raise themselves). Never activates.
pub fn reassert_topmost(win: &OwnedWindow) {
    // SAFETY: valid window; flags keep position, size and activation unchanged.
    let r = unsafe {
        SetWindowPos(win.hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER)
    };
    if let Err(e) = r {
        tracing::debug!("SetWindowPos (topmost) failed: {e}");
    }
}

/// Shows the window without activating it.
pub fn show_no_activate(win: &OwnedWindow) {
    // SAFETY: valid window; SW_SHOWNOACTIVATE does not change the foreground window.
    let _ = unsafe { ShowWindow(win.hwnd, SW_SHOWNOACTIVATE) };
    reassert_topmost(win);
}

/// Hides the window.
pub fn hide(win: &OwnedWindow) {
    // SAFETY: valid window.
    let _ = unsafe { ShowWindow(win.hwnd, SW_HIDE) };
}

/// Builds the waker the backend uses: posts [`WM_APP_WAKE`] to the control window.
pub fn make_waker(control: &OwnedWindow) -> UiWaker {
    let raw = control.raw();
    UiWaker::new(move || {
        // SAFETY: PostMessageW is thread-safe; if the window is gone it simply fails.
        let _ = unsafe { PostMessageW(Some(HWND(raw as *mut core::ffi::c_void)), WM_APP_WAKE, WPARAM(0), LPARAM(0)) };
    })
}

/// Dispatches all pending messages. Returns `false` if `WM_QUIT` was seen.
pub fn pump_messages() -> bool {
    let mut msg = MSG::default();
    // SAFETY: standard message loop on the thread that owns the windows.
    unsafe {
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            if msg.message == WM_QUIT {
                return false;
            }
            // Keyboard navigation of the settings window (it dispatches what it handles).
            if super::settings_window::pre_translate(&msg) {
                continue;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn click_through_switch_only_drops_layered_and_transparent() {
        assert_eq!(overlay_ex_style(true), OVERLAY_EX_STYLE);
        let off = overlay_ex_style(false);
        assert_eq!(off & (WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0), 0);
        assert_eq!(off | CLICK_THROUGH_EX_STYLE, OVERLAY_EX_STYLE);
        for keep in [WS_EX_NOREDIRECTIONBITMAP, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST] {
            assert_ne!(off & keep.0, 0);
        }
    }
}
