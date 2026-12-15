//! The settings window: a modeless native window with a tab control, built from
//! [`crate::settings_layout`]. This is only the view: it creates the controls, shows the page of
//! the selected tab, and reports what the user did as [`UiEvent`]s, queued in a thread-local
//! like the other windows' events (the window procedure never touches app state). The app
//! fills the controls from [`crate::settings_model::SettingsModel`] and applies the changes.
//!
//! * Created hidden; shown only by [`SettingsWindow::show`], which the app calls after the user
//!   asked for it (tray menu, tray double-click, notification click). Never topmost.
//! * Keyboard: [`pre_translate`] runs `IsDialogMessageW` for it (Tab / Shift+Tab, `&`
//!   mnemonics, Esc = `IDCANCEL` → hide, Enter = `IDOK`), plus Ctrl+Tab / Ctrl+Shift+Tab to
//!   switch tabs.
//! * DPI: per-monitor v2. Controls are placed in logical pixels scaled by the window's DPI;
//!   `WM_DPICHANGED` takes the suggested rectangle, then the app calls
//!   [`SettingsWindow::on_dpi_changed`] to re-create the font and re-place every control.
//! * Visual styles come from the common-controls v6 manifest that `build.rs` embeds.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    COLOR_BTNFACE, COLOR_WINDOW, COLOR_WINDOWTEXT, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontIndirectW, CreateSolidBrush, DeleteDC,
    DeleteObject, GetDC, GetPixel, GetSysColor, GetSysColorBrush, HBRUSH, HDC, HFONT, InvalidateRect, ReleaseDC, SelectObject, SetBkColor,
    SetTextColor,
};
use windows::Win32::UI::Controls::{
    HKM_GETHOTKEY, HKM_SETHOTKEY, HOTKEY_CLASSW, ICC_BAR_CLASSES, ICC_HOTKEY_CLASS, ICC_LISTVIEW_CLASSES, ICC_STANDARD_CLASSES, ICC_TAB_CLASSES,
    INITCOMMONCONTROLSEX, InitCommonControlsEx, LVCF_SUBITEM, LVCF_TEXT, LVCF_WIDTH, LVCOLUMNW, LVIF_TEXT, LVIS_FOCUSED, LVIS_SELECTED, LVITEMW,
    LVM_DELETEALLITEMS, LVM_ENSUREVISIBLE, LVM_GETNEXTITEM, LVM_INSERTCOLUMNW, LVM_INSERTITEMW, LVM_SETCOLUMNWIDTH, LVM_SETEXTENDEDLISTVIEWSTYLE,
    LVM_SETITEMSTATE, LVM_SETITEMTEXTW, LVN_ITEMCHANGED, LVNI_SELECTED, LVS_EX_FULLROWSELECT, LVS_REPORT, LVS_SHOWSELALWAYS, LVS_SINGLESEL, NMHDR,
    NMLISTVIEW, TBM_SETLINESIZE, TBM_SETPAGESIZE, TBM_SETPOS, TBM_SETRANGEMAX, TBM_SETRANGEMIN, TBS_HORZ, TBS_NOTICKS, TCIF_TEXT, TCITEMW,
    TCM_ADJUSTRECT, TCM_GETCURSEL, TCM_INSERTITEMW, TCM_SETCURSEL, TCN_SELCHANGE, TRACKBAR_CLASSW, WC_BUTTONW, WC_COMBOBOXW, WC_EDITW,
    WC_LISTVIEWW, WC_STATICW, WC_TABCONTROLW,
};
use windows::Win32::UI::HiDpi::{AdjustWindowRectExForDpi, GetDpiForWindow, SystemParametersInfoForDpi};
use windows::Win32::UI::Input::KeyboardAndMouse::{EnableWindow, GetFocus, GetKeyState, SetFocus, VK_CONTROL, VK_SHIFT, VK_TAB};
use windows::Win32::UI::WindowsAndMessaging::{
    BM_GETCHECK, BM_SETCHECK, BS_AUTOCHECKBOX, BS_PUSHBUTTON, CB_ADDSTRING, CB_GETCURSEL, CB_RESETCONTENT, CB_SETCURSEL, CBS_DROPDOWNLIST,
    CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyWindow, ES_AUTOHSCROLL, ES_NUMBER, ES_READONLY, GWL_STYLE, GetClientRect, GetDlgCtrlID,
    GetWindowLongW, GetWindowRect, WM_CTLCOLORBTN, WM_PRINT,
    GetWindowTextLengthW, GetWindowTextW, HICON, HMENU, ICON_BIG, ICON_SMALL, IDC_ARROW, IDCANCEL, IsChild, IsDialogMessageW, IsIconic,
    IsWindowVisible, LoadCursorW, MSG, NONCLIENTMETRICSW, RegisterClassExW, SPI_GETNONCLIENTMETRICS, SW_HIDE, SW_RESTORE, SW_SHOW,
    SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOZORDER, SendMessageW, SetForegroundWindow, SetWindowPos, SetWindowTextW, ShowWindow, WA_INACTIVE, WINDOW_EX_STYLE, WINDOW_STYLE, WM_ACTIVATE, WM_CLOSE, WM_COMMAND, WM_CTLCOLORSTATIC,
    WM_DPICHANGED, WM_HSCROLL, WM_KEYDOWN, WM_NOTIFY, WM_SETFONT, WM_SETICON, WNDCLASSEXW, WS_CAPTION, WS_CHILD, WS_CLIPCHILDREN,
    WS_CLIPSIBLINGS, WS_EX_APPWINDOW, WS_EX_CLIENTEDGE, WS_EX_CONTROLPARENT, WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE,
    WS_VSCROLL,
};
use windows::core::{HSTRING, PCWSTR, PWSTR, w};
use windows::Win32::Graphics::Gdi::{BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateDIBSection, DIB_RGB_COLORS, HBITMAP};
use windows::Win32::UI::WindowsAndMessaging::{IMAGE_BITMAP, STM_SETIMAGE, SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE, WDA_MONITOR, WDA_NONE};

use crate::settings_layout::{self, Item, Kind, Page, ids};
use crate::settings_model::SLIDER_STEPS;

/// Something the user did in the settings window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiEvent {
    /// `WM_COMMAND` from a control: its id and notification code (`IDOK` = 1 for Enter).
    Command {
        /// Control id.
        id: u16,
        /// Notification code (`BN_CLICKED`, `CBN_SELCHANGE`, `EN_CHANGE`, `EN_KILLFOCUS`).
        code: u16,
    },
    /// A slider moved (mouse or keyboard).
    Slider(u16),
    /// Another tab was selected.
    TabChanged,
    /// Another row of the Advanced table was selected.
    ListSelection,
    /// Close box, Alt+F4 or Esc: hide the window.
    Close,
    /// The window was activated (true) or deactivated.
    Activated(bool),
    /// The window moved to a monitor with another DPI.
    DpiChanged,
}

thread_local! {
    static EVENTS: RefCell<Vec<UiEvent>> = const { RefCell::new(Vec::new()) };
    /// The settings window and its tab control (0 = none), for [`pre_translate`].
    static DIALOG: Cell<isize> = const { Cell::new(0) };
    static TABS: Cell<isize> = const { Cell::new(0) };
    /// The control that had the focus when the window was deactivated.
    static LAST_FOCUS: Cell<isize> = const { Cell::new(0) };
    /// The tab page's colour and a solid brush of it (0 = not measured; owned by the window).
    static PAGE_BRUSH: Cell<(u32, isize)> = const { Cell::new((0, 0)) };
    /// Text controls showing a problem (drawn in [`ERROR_TEXT`]).
    static ERRORS: RefCell<HashSet<u16>> = RefCell::new(HashSet::new());
}

/// The colour of a status line that reports a problem (the dark red Windows uses for errors,
/// readable on light backgrounds).
const ERROR_TEXT: COLORREF = COLORREF(0x001C_2BC4);

fn push(ev: UiEvent) {
    EVENTS.with(|q| {
        // Never fails in practice (only borrowed for a `take`); must not panic in a window procedure.
        if let Ok(mut q) = q.try_borrow_mut() {
            q.push(ev);
        }
    });
}

/// Takes the queued events.
pub fn take_events() -> Vec<UiEvent> {
    EVENTS.with(|q| q.try_borrow_mut().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default())
}

fn hwnd_of(raw: isize) -> HWND {
    HWND(raw as *mut core::ffi::c_void)
}

/// Keyboard handling for the settings window, before `TranslateMessage`: Ctrl+Tab switches
/// tabs, everything else goes through `IsDialogMessageW`. True = handled (do not translate or
/// dispatch it again).
pub fn pre_translate(msg: &MSG) -> bool {
    let dlg = DIALOG.with(Cell::get);
    if dlg == 0 || msg.hwnd.0.is_null() {
        return false;
    }
    let dlg = hwnd_of(dlg);
    // SAFETY: plain queries on window handles; a stale handle just returns false.
    if msg.hwnd != dlg && !unsafe { IsChild(dlg, msg.hwnd) }.as_bool() {
        return false;
    }
    // SAFETY: plain key-state query.
    if msg.message == WM_KEYDOWN && msg.wParam.0 == usize::from(VK_TAB.0) && unsafe { GetKeyState(i32::from(VK_CONTROL.0)) } < 0 {
        // SAFETY: as above.
        let back = unsafe { GetKeyState(i32::from(VK_SHIFT.0)) } < 0;
        let tabs = hwnd_of(TABS.with(Cell::get));
        let n = Page::ALL.len() as isize;
        // SAFETY: tab-control messages to our own tab control (same thread).
        unsafe {
            let cur = SendMessageW(tabs, TCM_GETCURSEL, None, None).0.max(0);
            let next = (cur + if back { n - 1 } else { 1 }) % n;
            SendMessageW(tabs, TCM_SETCURSEL, Some(WPARAM(next as usize)), None);
        }
        push(UiEvent::TabChanged);
        return true;
    }
    // SAFETY: `msg` is a message just taken from this thread's queue for our window.
    unsafe { IsDialogMessageW(dlg, msg) }.as_bool()
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_COMMAND => {
            let id = (wparam.0 & 0xFFFF) as u16;
            let code = ((wparam.0 >> 16) & 0xFFFF) as u16;
            if i32::from(id) == IDCANCEL.0 {
                push(UiEvent::Close);
            } else {
                push(UiEvent::Command { id, code });
            }
            LRESULT(0)
        }
        WM_HSCROLL => {
            if lparam.0 != 0 {
                // SAFETY: for a trackbar, lParam is its window handle.
                let id = unsafe { GetDlgCtrlID(hwnd_of(lparam.0)) };
                push(UiEvent::Slider(id as u16));
            }
            LRESULT(0)
        }
        WM_NOTIFY => {
            if lparam.0 != 0 {
                // SAFETY: WM_NOTIFY's lParam points at an NMHDR (or a larger struct starting with one)
                // that is valid for the duration of the message.
                let hdr = unsafe { &*(lparam.0 as *const NMHDR) };
                if hdr.code == TCN_SELCHANGE {
                    push(UiEvent::TabChanged);
                } else if hdr.code == LVN_ITEMCHANGED {
                    // SAFETY: LVN_ITEMCHANGED comes with an NMLISTVIEW.
                    let lv = unsafe { &*(lparam.0 as *const NMLISTVIEW) };
                    if lv.uNewState & LVIS_SELECTED.0 != 0 && lv.uOldState & LVIS_SELECTED.0 == 0 {
                        push(UiEvent::ListSelection);
                    }
                }
            }
            LRESULT(0)
        }
        WM_CTLCOLORSTATIC | WM_CTLCOLORBTN => {
            // Labels, check boxes, sliders, read-only boxes and button corners sit on the tab
            // page: they take its colour (measured from the tab control, see `page_colour`).
            let (colour, brush) = PAGE_BRUSH.with(Cell::get);
            // SAFETY: lParam is the control's window; a plain query.
            let id = unsafe { GetDlgCtrlID(hwnd_of(lparam.0)) } as u16;
            let error = ERRORS.with(|e| e.try_borrow().is_ok_and(|e| e.contains(&id)));
            // SAFETY: wParam is the control's DC for this message; system colours are plain queries.
            unsafe {
                let dc = HDC(wparam.0 as *mut core::ffi::c_void);
                SetTextColor(dc, if error { ERROR_TEXT } else { COLORREF(GetSysColor(COLOR_WINDOWTEXT)) });
                if brush == 0 {
                    SetBkColor(HDC(wparam.0 as *mut core::ffi::c_void), COLORREF(GetSysColor(COLOR_WINDOW)));
                    LRESULT(GetSysColorBrush(COLOR_WINDOW).0 as isize)
                } else {
                    SetBkColor(HDC(wparam.0 as *mut core::ffi::c_void), COLORREF(colour));
                    LRESULT(brush)
                }
            }
        }
        WM_CLOSE => {
            push(UiEvent::Close);
            LRESULT(0)
        }
        WM_ACTIVATE => {
            let active = (wparam.0 & 0xFFFF) as u32 != WA_INACTIVE;
            if active {
                // Back to the control that had the focus (dialog behaviour).
                let last = LAST_FOCUS.with(Cell::get);
                // SAFETY: a stale handle makes IsChild false; SetFocus on our own child.
                if last != 0 && unsafe { IsChild(hwnd, hwnd_of(last)) }.as_bool() && unsafe { IsWindowVisible(hwnd_of(last)) }.as_bool() {
                    let _ = unsafe { SetFocus(Some(hwnd_of(last))) };
                }
            } else {
                // SAFETY: plain query.
                let f = unsafe { GetFocus() };
                // SAFETY: plain query.
                if !f.0.is_null() && unsafe { IsChild(hwnd, f) }.as_bool() {
                    LAST_FOCUS.with(|c| c.set(f.0 as isize));
                }
            }
            push(UiEvent::Activated(active));
            LRESULT(0)
        }
        WM_DPICHANGED => {
            if lparam.0 != 0 {
                // SAFETY: lParam points at the suggested window rectangle for the new DPI.
                let r = unsafe { *(lparam.0 as *const RECT) };
                // SAFETY: resizing our own window as the system suggests.
                let _ = unsafe { SetWindowPos(hwnd, None, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE) };
            }
            push(UiEvent::DpiChanged);
            LRESULT(0)
        }
        // SAFETY: forwarding the unmodified message to the default procedure.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

const CLASS_NAME: PCWSTR = w!("GazeOverlaySettingsWindow");
/// Window styles: a fixed-size window with a close and a minimize box.
const STYLE: WINDOW_STYLE = WINDOW_STYLE(WS_OVERLAPPED.0 | WS_CAPTION.0 | WS_SYSMENU.0 | WS_MINIMIZEBOX.0 | WS_CLIPCHILDREN.0);
const EX_STYLE: WINDOW_EX_STYLE = WINDOW_EX_STYLE(WS_EX_CONTROLPARENT.0 | WS_EX_APPWINDOW.0);
/// `SS_NOPREFIX`: show `&` in dynamic texts (paths) literally.
const SS_NOPREFIX: u32 = 0x80;
/// `SS_PATHELLIPSIS`: shorten a long path in the middle.
const SS_PATHELLIPSIS: u32 = 0x8000;
/// `SS_BITMAP | SS_CENTERIMAGE`: a static control showing a bitmap, which keeps its size.
const SS_BITMAP_CENTRED: u32 = 0x0E | 0x200;
/// `TBM_GETPOS` (`WM_USER`).
const TBM_GETPOS: u32 = 0x400;
/// Extra height of a drop-down list below its box, logical pixels.
const DROP_DOWN: i32 = 240;

fn hinstance() -> windows::core::Result<HINSTANCE> {
    // SAFETY: the handle of the current executable.
    let m = unsafe { windows::Win32::System::LibraryLoader::GetModuleHandleW(None) }?;
    Ok(HINSTANCE(m.0))
}

fn register_class() -> windows::core::Result<HINSTANCE> {
    use std::sync::OnceLock;
    static REGISTERED: OnceLock<bool> = OnceLock::new();
    let hinst = hinstance()?;
    let ok = *REGISTERED.get_or_init(|| {
        // SAFETY: loading a system cursor.
        let cursor = unsafe { LoadCursorW(None, IDC_ARROW) }.unwrap_or_default();
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wndproc),
            hInstance: hinst,
            hCursor: cursor,
            // COLOR_BTNFACE + 1 (the dialog colour), the documented way to name a system colour
            // brush here.
            hbrBackground: HBRUSH((COLOR_BTNFACE.0 + 1) as isize as *mut core::ffi::c_void),
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        // SAFETY: fully initialised class with a static name.
        unsafe { RegisterClassExW(&wc) != 0 }
    });
    if ok { Ok(hinst) } else { Err(windows::core::Error::from_thread()) }
}

fn init_common_controls() {
    let icc = INITCOMMONCONTROLSEX {
        dwSize: std::mem::size_of::<INITCOMMONCONTROLSEX>() as u32,
        dwICC: ICC_STANDARD_CLASSES | ICC_TAB_CLASSES | ICC_BAR_CLASSES | ICC_HOTKEY_CLASS | ICC_LISTVIEW_CLASSES,
    };
    // SAFETY: valid struct; registering control classes twice is harmless.
    if !unsafe { InitCommonControlsEx(&icc) }.as_bool() {
        tracing::warn!("InitCommonControlsEx failed; the settings window may lack some controls");
    }
}

/// The monitor under the cursor (else the primary): its work area and DPI.
fn cursor_monitor() -> (super::monitor::RectI, u32) {
    let monitors = super::monitor::enumerate_monitors();
    let at = super::cursor_pos();
    let m = at
        .and_then(|[x, y]| monitors.iter().find(|m| x >= m.rect.left && x < m.rect.right && y >= m.rect.top && y < m.rect.bottom))
        .or_else(|| monitors.iter().find(|m| m.primary))
        .or(monitors.first());
    m.map_or((super::monitor::RectI { left: 0, top: 0, right: 1280, bottom: 720 }, 96), |m| (m.work, m.dpi.max(96)))
}

/// Outer window size for the logical client size at `dpi`.
fn outer_size(dpi: u32) -> [i32; 2] {
    let c = settings_layout::scale([0, 0, settings_layout::CLIENT[0], settings_layout::CLIENT[1]], dpi);
    let mut r = RECT { left: 0, top: 0, right: c[2], bottom: c[3] };
    // SAFETY: valid RECT; plain computation.
    if unsafe { AdjustWindowRectExForDpi(&mut r, STYLE, false, EX_STYLE, dpi) }.is_err() {
        return [c[2] + 16, c[3] + 40];
    }
    [r.right - r.left, r.bottom - r.top]
}

/// The colour in the middle of the tab control's page area, as `COLORREF` bits (the window
/// colour if it cannot be measured).
fn page_colour(tabs: HWND) -> u32 {
    // SAFETY: GDI objects created and released here; WM_PRINT asks our own tab control to
    // draw itself (background and client area only) into the memory DC.
    unsafe {
        let fallback = GetSysColor(COLOR_WINDOW);
        let mut rc = RECT::default();
        if GetClientRect(tabs, &mut rc).is_err() || rc.right < 40 || rc.bottom < 80 {
            return fallback;
        }
        let screen = GetDC(None);
        let mem = CreateCompatibleDC(Some(screen));
        let bmp = CreateCompatibleBitmap(screen, rc.right, rc.bottom);
        let old = SelectObject(mem, bmp.into());
        // PRF_ERASEBKGND | PRF_CLIENT.
        SendMessageW(tabs, WM_PRINT, Some(WPARAM(mem.0 as usize)), Some(LPARAM(0x8 | 0x4)));
        let c = GetPixel(mem, rc.right / 2, rc.bottom * 2 / 3);
        SelectObject(mem, old);
        let _ = DeleteObject(bmp.into());
        let _ = DeleteDC(mem);
        ReleaseDC(None, screen);
        // CLR_INVALID when the point could not be read.
        if c.0 == 0xFFFF_FFFF { fallback } else { c.0 }
    }
}

/// The message font at `dpi`.
fn message_font(dpi: u32) -> HFONT {
    let mut ncm = NONCLIENTMETRICSW { cbSize: std::mem::size_of::<NONCLIENTMETRICSW>() as u32, ..Default::default() };
    // SAFETY: `ncm` is sized and outlives the call.
    let ok = unsafe {
        SystemParametersInfoForDpi(
            SPI_GETNONCLIENTMETRICS.0,
            ncm.cbSize,
            Some((&mut ncm as *mut NONCLIENTMETRICSW).cast()),
            0,
            dpi,
        )
    };
    if ok.is_err() {
        return HFONT::default();
    }
    // SAFETY: valid LOGFONTW from the system.
    unsafe { CreateFontIndirectW(&ncm.lfMessageFont) }
}

struct Control {
    item: Item,
    hwnd: HWND,
}

/// The settings window (see the module docs). Destroyed on drop.
pub struct SettingsWindow {
    hwnd: HWND,
    tabs: HWND,
    controls: Vec<Control>,
    index: HashMap<u16, usize>,
    /// Controls kept hidden on their page (e.g. the reset confirmation until asked).
    hidden: HashSet<u16>,
    /// Text last set, per control (to set only what changed: no flicker, no lost selection).
    texts: HashMap<u16, String>,
    combos: HashMap<u16, Vec<String>>,
    rows: Vec<[String; 4]>,
    font: HFONT,
    icon: HICON,
    dpi: u32,
    page: Page,
    /// The QR code shown, and the bitmap drawn of it at the current DPI.
    qr: Option<crate::qr::QrCode>,
    qr_bitmap: HBITMAP,
    /// The window is kept out of screen captures.
    capture_excluded: bool,
}

impl SettingsWindow {
    /// Creates the window, hidden, on the monitor under the cursor.
    pub fn create() -> windows::core::Result<Self> {
        Self::create_with(EX_STYLE, cursor_monitor())
    }

    /// Creates the window hidden, centred in `work` (a monitor's work area at `dpi`).
    fn create_with(ex_style: WINDOW_EX_STYLE, (work, dpi): (super::monitor::RectI, u32)) -> windows::core::Result<Self> {
        init_common_controls();
        let hinst = register_class()?;
        let [w, h] = outer_size(dpi);
        let x = work.left + (work.width() as i32 - w).max(0) / 2;
        let y = work.top + (work.height() as i32 - h).max(0) / 2;
        // SAFETY: registered class, static strings; created without WS_VISIBLE, so nothing is
        // shown or activated until `show`.
        let hwnd = unsafe { CreateWindowExW(ex_style, CLASS_NAME, w!("gaze-overlay settings"), STYLE, x, y, w, h, None, None, Some(hinst), None) }?;
        let mut win = Self {
            hwnd,
            tabs: HWND::default(),
            controls: Vec::new(),
            index: HashMap::new(),
            hidden: HashSet::new(),
            texts: HashMap::new(),
            combos: HashMap::new(),
            rows: Vec::new(),
            font: HFONT::default(),
            icon: HICON::default(),
            // SAFETY: our window.
            dpi: unsafe { GetDpiForWindow(hwnd) }.max(96),
            page: Page::Camera,
            qr: None,
            qr_bitmap: HBITMAP::default(),
            capture_excluded: false,
        };
        DIALOG.with(|c| c.set(hwnd.0 as isize));
        win.create_controls(hinst)?;
        if let Ok(icon) = super::tray::create_icon() {
            win.icon = icon;
            // SAFETY: our window; the icon lives until drop.
            unsafe {
                SendMessageW(hwnd, WM_SETICON, Some(WPARAM(ICON_SMALL as usize)), Some(LPARAM(icon.0 as isize)));
                SendMessageW(hwnd, WM_SETICON, Some(WPARAM(ICON_BIG as usize)), Some(LPARAM(icon.0 as isize)));
            }
        }
        win.relayout();
        win.apply_page();
        Ok(win)
    }

    fn create_controls(&mut self, hinst: HINSTANCE) -> windows::core::Result<()> {
        let child = WS_CHILD.0 | WS_CLIPSIBLINGS.0;
        // SAFETY: child windows of our window, static class names; ids are the HMENU values as
        // Win32 defines for child windows.
        unsafe {
            self.tabs = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                WC_TABCONTROLW,
                PCWSTR::null(),
                WINDOW_STYLE(child | WS_VISIBLE.0 | WS_TABSTOP.0),
                0,
                0,
                10,
                10,
                Some(self.hwnd),
                Some(HMENU(usize::from(ids::TABS) as *mut core::ffi::c_void)),
                Some(hinst),
                None,
            )?;
            TABS.with(|c| c.set(self.tabs.0 as isize));
            for (i, p) in Page::ALL.iter().enumerate() {
                let mut text = super::wide(p.title());
                let item = TCITEMW { mask: TCIF_TEXT, pszText: PWSTR(text.as_mut_ptr()), ..Default::default() };
                SendMessageW(self.tabs, TCM_INSERTITEMW, Some(WPARAM(i)), Some(LPARAM(&item as *const TCITEMW as isize)));
            }
        }
        for item in settings_layout::layout() {
            let (class, style, ex) = match item.kind {
                Kind::Label => (WC_STATICW, 0, 0),
                Kind::Text | Kind::Value => (WC_STATICW, SS_NOPREFIX, 0),
                Kind::Path => (WC_STATICW, SS_NOPREFIX | SS_PATHELLIPSIS, 0),
                Kind::Combo => (WC_COMBOBOXW, CBS_DROPDOWNLIST as u32 | WS_VSCROLL.0 | WS_TABSTOP.0, 0),
                Kind::Slider => (TRACKBAR_CLASSW, TBS_HORZ | TBS_NOTICKS | WS_TABSTOP.0, 0),
                Kind::Check => (WC_BUTTONW, BS_AUTOCHECKBOX as u32 | WS_TABSTOP.0, 0),
                Kind::Button => (WC_BUTTONW, BS_PUSHBUTTON as u32 | WS_TABSTOP.0, 0),
                Kind::Hotkey => (HOTKEY_CLASSW, WS_TABSTOP.0, WS_EX_CLIENTEDGE.0),
                Kind::Edit => (WC_EDITW, ES_AUTOHSCROLL as u32 | WS_TABSTOP.0, WS_EX_CLIENTEDGE.0),
                Kind::NumberEdit => (WC_EDITW, (ES_AUTOHSCROLL | ES_NUMBER) as u32 | WS_TABSTOP.0, WS_EX_CLIENTEDGE.0),
                Kind::ReadOnly => (WC_EDITW, (ES_AUTOHSCROLL | ES_READONLY) as u32 | WS_TABSTOP.0, WS_EX_CLIENTEDGE.0),
                Kind::List => (WC_LISTVIEWW, LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | WS_TABSTOP.0, WS_EX_CLIENTEDGE.0),
                Kind::Image => (WC_STATICW, SS_BITMAP_CENTRED, 0),
            };
            let text = HSTRING::from(item.text.as_str());
            // SAFETY: as above; created hidden (no WS_VISIBLE), shown per page.
            let hwnd = unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(ex),
                    class,
                    &text,
                    WINDOW_STYLE(child | style),
                    0,
                    0,
                    10,
                    10,
                    Some(self.hwnd),
                    Some(HMENU(usize::from(item.id) as *mut core::ffi::c_void)),
                    Some(hinst),
                    None,
                )
            }?;
            match item.kind {
                // SAFETY: trackbar messages to the control just created.
                Kind::Slider => unsafe {
                    SendMessageW(hwnd, TBM_SETRANGEMIN, Some(WPARAM(0)), Some(LPARAM(0)));
                    SendMessageW(hwnd, TBM_SETRANGEMAX, Some(WPARAM(1)), Some(LPARAM(SLIDER_STEPS as isize)));
                    SendMessageW(hwnd, TBM_SETPAGESIZE, Some(WPARAM(0)), Some(LPARAM(10)));
                    SendMessageW(hwnd, TBM_SETLINESIZE, Some(WPARAM(0)), Some(LPARAM(1)));
                },
                Kind::List => self.init_list(hwnd),
                _ => {}
            }
            self.index.insert(item.id, self.controls.len());
            self.controls.push(Control { item, hwnd });
        }
        // The tab control at the bottom of the z-order: drawn under the page's controls (it
        // clips them out) and last in the Tab order.
        // SAFETY: re-ordering our own child.
        unsafe {
            let _ = SetWindowPos(
                self.tabs,
                Some(windows::Win32::UI::WindowsAndMessaging::HWND_BOTTOM),
                0,
                0,
                0,
                0,
                windows::Win32::UI::WindowsAndMessaging::SWP_NOMOVE | windows::Win32::UI::WindowsAndMessaging::SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
        Ok(())
    }

    fn init_list(&self, list: HWND) {
        // SAFETY: list-view messages to our control; the column texts outlive each call.
        unsafe {
            SendMessageW(list, LVM_SETEXTENDEDLISTVIEWSTYLE, Some(WPARAM(LVS_EX_FULLROWSELECT as usize)), Some(LPARAM(LVS_EX_FULLROWSELECT as isize)));
            for (i, title) in ["Setting", "Value", "Default", "Applies"].iter().enumerate() {
                let mut text = super::wide(title);
                let col = LVCOLUMNW { mask: LVCF_TEXT | LVCF_WIDTH | LVCF_SUBITEM, cx: 100, pszText: PWSTR(text.as_mut_ptr()), iSubItem: i as i32, ..Default::default() };
                SendMessageW(list, LVM_INSERTCOLUMNW, Some(WPARAM(i)), Some(LPARAM(&col as *const LVCOLUMNW as isize)));
            }
        }
    }

    /// The window handle.
    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Visible (shown and not closed).
    pub fn is_visible(&self) -> bool {
        // SAFETY: plain query on our window.
        unsafe { IsWindowVisible(self.hwnd) }.as_bool()
    }

    /// The page shown.
    pub fn page(&self) -> Page {
        self.page
    }

    /// Shows the window (user request only): centred on the monitor under the cursor when it
    /// was hidden, restored when minimized, then brought to the front.
    pub fn show(&mut self) {
        if !self.is_visible() {
            let (work, _) = cursor_monitor();
            let [w, h] = outer_size(self.dpi);
            let x = work.left + (work.width() as i32 - w).max(0) / 2;
            let y = work.top + (work.height() as i32 - h).max(0) / 2;
            // SAFETY: moving our hidden window (may send WM_DPICHANGED, handled in the wndproc).
            let _ = unsafe { SetWindowPos(self.hwnd, None, x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE) };
            self.on_dpi_changed();
            // Centre again at the final size.
            let [w, h] = outer_size(self.dpi);
            let x = work.left + (work.width() as i32 - w).max(0) / 2;
            let y = work.top + (work.height() as i32 - h).max(0) / 2;
            // SAFETY: as above.
            let _ = unsafe { SetWindowPos(self.hwnd, None, x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE) };
            // SAFETY: showing our window at the user's request.
            let _ = unsafe { ShowWindow(self.hwnd, SW_SHOW) };
        // SAFETY: plain query.
        } else if unsafe { IsIconic(self.hwnd) }.as_bool() {
            // SAFETY: restoring our window at the user's request.
            let _ = unsafe { ShowWindow(self.hwnd, SW_RESTORE) };
        }
        // The user just clicked the tray icon or its menu, so this process may take the
        // foreground.
        // SAFETY: our window.
        let _ = unsafe { SetForegroundWindow(self.hwnd) };
        if self.focused().is_none() {
            self.focus_page();
        }
    }

    /// Hides the window (Esc, close box). The app keeps running.
    pub fn hide(&self) {
        // SAFETY: our window.
        let _ = unsafe { ShowWindow(self.hwnd, SW_HIDE) };
    }

    /// The window moved to another DPI (or might have): new font, every control re-placed.
    pub fn on_dpi_changed(&mut self) {
        // SAFETY: our window.
        let dpi = unsafe { GetDpiForWindow(self.hwnd) }.max(96);
        if dpi == self.dpi && !self.font.is_invalid() {
            return;
        }
        self.dpi = dpi;
        self.relayout();
        // The client size follows the layout exactly, whatever the suggested rectangle was.
        let mut r = RECT::default();
        // SAFETY: our window, valid out-pointer.
        if unsafe { GetWindowRect(self.hwnd, &mut r) }.is_ok() {
            let [w, h] = outer_size(dpi);
            // SAFETY: resizing our own window.
            let _ = unsafe { SetWindowPos(self.hwnd, None, r.left, r.top, w, h, SWP_NOZORDER | SWP_NOACTIVATE) };
        }
    }

    fn relayout(&mut self) {
        let old = self.font;
        self.font = message_font(self.dpi);
        let font = WPARAM(self.font.0 as usize);
        let tabs = settings_layout::scale(settings_layout::TABS_RECT, self.dpi);
        // SAFETY: placing and re-fonting our own children; the old font is deleted only after
        // no control uses it any more.
        unsafe {
            SendMessageW(self.tabs, WM_SETFONT, Some(font), Some(LPARAM(1)));
            let _ = SetWindowPos(self.tabs, None, tabs[0], tabs[1], tabs[2], tabs[3], SWP_NOZORDER | SWP_NOACTIVATE);
            for c in &self.controls {
                let mut r = settings_layout::scale(c.item.rect, self.dpi);
                if c.item.kind == Kind::Combo {
                    r[3] += settings_layout::scale([0, 0, 0, DROP_DOWN], self.dpi)[3];
                }
                SendMessageW(c.hwnd, WM_SETFONT, Some(font), Some(LPARAM(1)));
                let _ = SetWindowPos(c.hwnd, None, r[0], r[1], r[2], r[3], SWP_NOZORDER | SWP_NOACTIVATE);
                if c.item.kind == Kind::List {
                    let w = r[2] - settings_layout::scale([0, 0, 0, 24], self.dpi)[3];
                    for (i, share) in [0.36f32, 0.16, 0.16, 0.32].iter().enumerate() {
                        SendMessageW(c.hwnd, LVM_SETCOLUMNWIDTH, Some(WPARAM(i)), Some(LPARAM((w as f32 * share) as isize)));
                    }
                }
            }
            if !old.is_invalid() {
                let _ = DeleteObject(old.into());
            }
        }
        self.update_page_brush();
        self.check_tab_area();
        // The QR code is drawn in device pixels: again at the new size.
        self.draw_qr();
    }

    /// Measures the colour of the tab page (the visual style's, which is not a system colour)
    /// by rendering the tab control into a small bitmap, and keeps a brush of it for the
    /// controls on the page.
    fn update_page_brush(&mut self) {
        let colour = page_colour(self.tabs);
        let (old_colour, old_brush) = PAGE_BRUSH.with(Cell::get);
        if old_brush != 0 && old_colour == colour {
            return;
        }
        // SAFETY: a solid brush owned by this window; the old one is deleted after the new one
        // is in place (controls repaint with the new one).
        unsafe {
            let brush = CreateSolidBrush(COLORREF(colour));
            PAGE_BRUSH.with(|c| c.set((colour, brush.0 as isize)));
            if old_brush != 0 {
                let _ = DeleteObject(HBRUSH(old_brush as *mut core::ffi::c_void).into());
            }
        }
    }

    /// Logs when the tab headers would cover the first row (a much larger font than usual).
    fn check_tab_area(&self) {
        let mut r = RECT { left: 0, top: 0, right: 100, bottom: 100 };
        // SAFETY: TCM_ADJUSTRECT(FALSE) turns a window rect into the display area, in place.
        unsafe { SendMessageW(self.tabs, TCM_ADJUSTRECT, Some(WPARAM(0)), Some(LPARAM(&mut r as *mut RECT as isize))) };
        let header = r.top;
        let first = settings_layout::scale([0, 46 - settings_layout::TABS_RECT[1], 0, 0], self.dpi)[1];
        if header > first {
            tracing::warn!("settings window: tab headers are {header} px high at {} dpi, more than the {first} px the layout leaves", self.dpi);
        }
    }

    /// Switches to the tab the tab control now shows (after [`UiEvent::TabChanged`]).
    pub fn sync_page(&mut self) {
        // SAFETY: tab-control query on our control.
        let i = unsafe { SendMessageW(self.tabs, TCM_GETCURSEL, None, None) }.0;
        let page = usize::try_from(i).ok().and_then(|i| Page::ALL.get(i).copied()).unwrap_or(Page::Camera);
        if page != self.page {
            self.page = page;
            self.apply_page();
        }
    }

    /// Shows `page`.
    pub fn select_page(&mut self, page: Page) {
        // SAFETY: tab-control message to our control.
        unsafe { SendMessageW(self.tabs, TCM_SETCURSEL, Some(WPARAM(page.index())), None) };
        self.page = page;
        self.apply_page();
    }

    fn apply_page(&self) {
        // SAFETY: plain query.
        let focus = unsafe { GetFocus() };
        let mut focus_lost = false;
        for c in &self.controls {
            let show = c.item.page == self.page && !self.hidden.contains(&c.item.id);
            // SAFETY: showing/hiding our own children.
            unsafe {
                // The control's own WS_VISIBLE (IsWindowVisible is false for every child while
                // the window is hidden, so it would never hide the previous page's controls).
                let visible = GetWindowLongW(c.hwnd, GWL_STYLE) as u32 & WS_VISIBLE.0 != 0;
                if show != visible {
                    let _ = ShowWindow(c.hwnd, if show { SW_SHOWNOACTIVATE } else { SW_HIDE });
                    focus_lost |= !show && c.hwnd == focus;
                }
            }
        }
        if focus_lost {
            // SAFETY: focusing our own tab control.
            let _ = unsafe { SetFocus(Some(self.tabs)) };
        }
    }

    /// Focus on the first control of the page.
    pub fn focus_page(&self) {
        if let Some(c) = self.controls.iter().find(|c| c.item.page == self.page && c.item.kind.tab_stop() && !self.hidden.contains(&c.item.id)) {
            // SAFETY: focusing our own visible child.
            let _ = unsafe { SetFocus(Some(c.hwnd)) };
        }
    }

    /// Focus on control `id`.
    pub fn focus(&self, id: u16) {
        if let Some(h) = self.get(id) {
            // SAFETY: focusing our own child.
            let _ = unsafe { SetFocus(Some(h)) };
        }
    }

    /// The control with the keyboard focus.
    pub fn focused(&self) -> Option<u16> {
        // SAFETY: plain queries.
        let f = unsafe { GetFocus() };
        self.controls.iter().find(|c| c.hwnd == f).map(|c| c.item.id)
    }

    fn get(&self, id: u16) -> Option<HWND> {
        self.index.get(&id).map(|&i| self.controls[i].hwnd)
    }

    /// Keeps control `id` hidden (or shows it again) on its page.
    pub fn set_visible(&mut self, id: u16, visible: bool) {
        let changed = if visible { self.hidden.remove(&id) } else { self.hidden.insert(id) };
        if changed {
            self.apply_page();
        }
    }

    /// Shows the text of control `id` as a problem (dark red) or normally.
    pub fn set_error(&self, id: u16, error: bool) {
        let changed = ERRORS.with(|e| e.try_borrow_mut().is_ok_and(|mut e| if error { e.insert(id) } else { e.remove(&id) }));
        if changed && let Some(h) = self.get(id) {
            // SAFETY: repainting our own child.
            let _ = unsafe { InvalidateRect(Some(h), None, true) };
        }
    }

    /// Enables or disables control `id`.
    pub fn enable(&self, id: u16, on: bool) {
        if let Some(h) = self.get(id) {
            // SAFETY: our child.
            let _ = unsafe { EnableWindow(h, on) };
        }
    }

    /// Sets the text of a label, text, button, check box or edit box (only when it changed).
    pub fn set_text(&mut self, id: u16, text: &str) {
        if self.texts.get(&id).is_some_and(|t| t == text) {
            return;
        }
        if let Some(h) = self.get(id) {
            // SAFETY: our child; the string outlives the call.
            let _ = unsafe { SetWindowTextW(h, &HSTRING::from(text)) };
            self.texts.insert(id, text.to_string());
        }
    }

    /// The text of control `id` (edit boxes).
    pub fn text(&self, id: u16) -> String {
        let Some(h) = self.get(id) else { return String::new() };
        // SAFETY: our child; the buffer is sized from the reported length.
        unsafe {
            let n = GetWindowTextLengthW(h).max(0) as usize;
            let mut buf = vec![0u16; n + 1];
            let got = GetWindowTextW(h, &mut buf).max(0) as usize;
            String::from_utf16_lossy(&buf[..got.min(n)])
        }
    }

    /// Forgets the cached text of an edit box, so the next [`Self::set_text`] writes it.
    pub fn forget_text(&mut self, id: u16) {
        self.texts.remove(&id);
    }

    /// Fills a drop-down (only when the entries changed) and selects `selected`.
    pub fn set_combo(&mut self, id: u16, labels: &[String], selected: usize) {
        let Some(h) = self.get(id) else { return };
        // SAFETY: combo-box messages to our child; strings outlive each call.
        unsafe {
            if self.combos.get(&id).map(Vec::as_slice) != Some(labels) {
                SendMessageW(h, CB_RESETCONTENT, None, None);
                for l in labels {
                    let s = HSTRING::from(l.as_str());
                    SendMessageW(h, CB_ADDSTRING, None, Some(LPARAM(s.as_ptr() as isize)));
                }
                self.combos.insert(id, labels.to_vec());
            }
            if SendMessageW(h, CB_GETCURSEL, None, None).0 != selected as isize {
                SendMessageW(h, CB_SETCURSEL, Some(WPARAM(selected)), None);
            }
        }
    }

    /// The selected entry of a drop-down.
    pub fn combo_index(&self, id: u16) -> Option<usize> {
        let h = self.get(id)?;
        // SAFETY: combo-box query.
        usize::try_from(unsafe { SendMessageW(h, CB_GETCURSEL, None, None) }.0).ok()
    }

    /// Moves a slider.
    pub fn set_slider(&self, id: u16, pos: u32) {
        if let Some(h) = self.get(id)
            && self.slider(id) != pos
        {
            // SAFETY: trackbar message to our child (does not notify).
            unsafe { SendMessageW(h, TBM_SETPOS, Some(WPARAM(1)), Some(LPARAM(pos as isize))) };
        }
    }

    /// A slider's position.
    pub fn slider(&self, id: u16) -> u32 {
        // SAFETY: trackbar query.
        self.get(id).map_or(0, |h| unsafe { SendMessageW(h, TBM_GETPOS, None, None) }.0.clamp(0, SLIDER_STEPS as isize) as u32)
    }

    /// Ticks a check box.
    pub fn set_check(&self, id: u16, on: bool) {
        if let Some(h) = self.get(id)
            && self.checked(id) != on
        {
            // SAFETY: button message to our child (does not notify).
            unsafe { SendMessageW(h, BM_SETCHECK, Some(WPARAM(usize::from(on))), None) };
        }
    }

    /// A check box's state.
    pub fn checked(&self, id: u16) -> bool {
        // SAFETY: button query.
        self.get(id).is_some_and(|h| unsafe { SendMessageW(h, BM_GETCHECK, None, None) }.0 == 1)
    }

    /// Sets a hotkey control (`HKM_SETHOTKEY` code; 0 = empty), only when it differs.
    pub fn set_hotkey(&self, id: u16, code: u16) {
        if let Some(h) = self.get(id)
            && self.hotkey(id) != code
        {
            // SAFETY: hotkey-control message to our child.
            unsafe { SendMessageW(h, HKM_SETHOTKEY, Some(WPARAM(usize::from(code))), None) };
        }
    }

    /// A hotkey control's code (`HKM_GETHOTKEY`).
    pub fn hotkey(&self, id: u16) -> u16 {
        // SAFETY: hotkey-control query.
        self.get(id).map_or(0, |h| (unsafe { SendMessageW(h, HKM_GETHOTKEY, None, None) }.0 & 0xFFFF) as u16)
    }

    /// Shows `qr` in the picture control (or nothing), drawn at the window's DPI.
    pub fn set_qr(&mut self, qr: Option<&crate::qr::QrCode>) {
        if self.qr.as_ref() == qr {
            return;
        }
        self.qr = qr.cloned();
        self.draw_qr();
    }

    /// Draws [`Self::qr`] into a bitmap the size of the picture control: dark modules on white,
    /// whole device pixels per module, with at least the four-module quiet zone.
    fn draw_qr(&mut self) {
        let Some(h) = self.get(ids::PHONE_QR) else { return };
        let Some(i) = self.index.get(&ids::PHONE_QR).copied() else { return };
        let r = settings_layout::scale(self.controls[i].item.rect, self.dpi);
        let new = match &self.qr {
            Some(qr) => qr_bitmap(qr, r[2].max(1), r[3].max(1)),
            None => HBITMAP::default(),
        };
        // SAFETY: STM_SETIMAGE to our own static control; a 24-bit bitmap is used as given (no
        // copy), so the previous one, ours, is deleted once it is no longer selected.
        unsafe {
            SendMessageW(h, STM_SETIMAGE, Some(WPARAM(IMAGE_BITMAP.0 as usize)), Some(LPARAM(new.0 as isize)));
            if !self.qr_bitmap.is_invalid() {
                let _ = DeleteObject(self.qr_bitmap.into());
            }
        }
        self.qr_bitmap = new;
    }

    /// Paints the window and every control now, before returning (so that, for example, the
    /// pairing code is gone from the screen before captures may see the window again).
    pub fn repaint_now(&self) {
        use windows::Win32::Graphics::Gdi::{RDW_ALLCHILDREN, RDW_INVALIDATE, RDW_UPDATENOW, RedrawWindow};
        // SAFETY: our own window; synchronous WM_PAINT to it and its children.
        let _ = unsafe { RedrawWindow(Some(self.hwnd), None, None, RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN) };
    }

    /// Keeps the window out of screen captures, screen sharing and recordings (Windows 10
    /// version 2004 or later; older versions show it black instead), or not. True when the
    /// window is now excluded or blacked out.
    pub fn set_capture_excluded(&mut self, exclude: bool) -> bool {
        if exclude == self.capture_excluded {
            return exclude;
        }
        // SAFETY: our own top-level window.
        let ok = unsafe {
            if exclude {
                SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE).or_else(|_| SetWindowDisplayAffinity(self.hwnd, WDA_MONITOR)).is_ok()
            } else {
                SetWindowDisplayAffinity(self.hwnd, WDA_NONE).is_ok()
            }
        };
        if !ok {
            tracing::warn!("settings window: could not {} screen capture", if exclude { "exclude it from" } else { "allow" });
        }
        self.capture_excluded = exclude && ok;
        self.capture_excluded
    }

    /// Fills the Advanced table: only changed cells are written; the selection stays.
    pub fn set_rows(&mut self, rows: Vec<[String; 4]>) {
        let Some(list) = self.get(ids::ADV_LIST) else { return };
        // SAFETY: list-view messages to our child; each text buffer outlives its call.
        unsafe {
            if rows.len() != self.rows.len() {
                SendMessageW(list, LVM_DELETEALLITEMS, None, None);
                self.rows.clear();
                for (i, row) in rows.iter().enumerate() {
                    let mut text = super::wide(&row[0]);
                    let item = LVITEMW { mask: LVIF_TEXT, iItem: i as i32, iSubItem: 0, pszText: PWSTR(text.as_mut_ptr()), ..Default::default() };
                    SendMessageW(list, LVM_INSERTITEMW, None, Some(LPARAM(&item as *const LVITEMW as isize)));
                    self.rows.push([row[0].clone(), String::new(), String::new(), String::new()]);
                }
            }
            for (i, row) in rows.into_iter().enumerate() {
                for (col, cell) in row.into_iter().enumerate() {
                    if self.rows[i][col] == cell {
                        continue;
                    }
                    let mut text = super::wide(&cell);
                    let item = LVITEMW { iSubItem: col as i32, pszText: PWSTR(text.as_mut_ptr()), ..Default::default() };
                    SendMessageW(list, LVM_SETITEMTEXTW, Some(WPARAM(i)), Some(LPARAM(&item as *const LVITEMW as isize)));
                    self.rows[i][col] = cell;
                }
            }
        }
    }

    /// The selected row of the Advanced table.
    pub fn selected_row(&self) -> Option<usize> {
        let list = self.get(ids::ADV_LIST)?;
        // SAFETY: list-view query (start = -1: search from the beginning).
        let r = unsafe { SendMessageW(list, LVM_GETNEXTITEM, Some(WPARAM(usize::MAX)), Some(LPARAM(LVNI_SELECTED as isize))) }.0;
        usize::try_from(r).ok()
    }

    /// Selects a row of the Advanced table.
    pub fn select_row(&self, row: usize) {
        let Some(list) = self.get(ids::ADV_LIST) else { return };
        let state = windows::Win32::UI::Controls::LIST_VIEW_ITEM_STATE_FLAGS(LVIS_SELECTED.0 | LVIS_FOCUSED.0);
        let item = LVITEMW { state, stateMask: state, ..Default::default() };
        // SAFETY: list-view messages to our child; `item` outlives the call.
        unsafe {
            SendMessageW(list, LVM_SETITEMSTATE, Some(WPARAM(row)), Some(LPARAM(&item as *const LVITEMW as isize)));
            SendMessageW(list, LVM_ENSUREVISIBLE, Some(WPARAM(row)), Some(LPARAM(0)));
        }
    }
}

impl Drop for SettingsWindow {
    fn drop(&mut self) {
        DIALOG.with(|c| c.set(0));
        TABS.with(|c| c.set(0));
        LAST_FOCUS.with(|c| c.set(0));
        ERRORS.with(|e| e.borrow_mut().clear());
        let (_, brush) = PAGE_BRUSH.with(|c| c.replace((0, 0)));
        // SAFETY: our window (destroys its children) and the GDI objects we created; each once.
        unsafe {
            let _ = DestroyWindow(self.hwnd);
            if brush != 0 {
                let _ = DeleteObject(HBRUSH(brush as *mut core::ffi::c_void).into());
            }
            if !self.font.is_invalid() {
                let _ = DeleteObject(self.font.into());
            }
            if !self.icon.is_invalid() {
                let _ = DestroyIcon(self.icon);
            }
            if !self.qr_bitmap.is_invalid() {
                let _ = DeleteObject(self.qr_bitmap.into());
            }
        }
    }
}

/// The module size in device pixels for a `size`-module symbol in a `w` x `h` picture: whole
/// pixels, with the four-module quiet zone on every side.
pub fn qr_module_pixels(size: usize, w: i32, h: i32) -> i32 {
    (w.min(h) / (size as i32 + 8)).max(1)
}

/// A `w` x `h` 24-bit bitmap: white, with `qr` centred in it.
fn qr_bitmap(qr: &crate::qr::QrCode, w: i32, h: i32) -> HBITMAP {
    let size = qr.size();
    let m = qr_module_pixels(size, w, h);
    let side = m * size as i32;
    let (x0, y0) = ((w - side) / 2, (h - side) / 2);
    let stride = ((w * 3 + 3) & !3) as usize;
    let info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            // Negative: rows top-down.
            biHeight: -h,
            biPlanes: 1,
            biBitCount: 24,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
    // SAFETY: a DIB section of the size described; `bits` receives its pixel memory, which
    // holds `stride * h` bytes and is written only within that.
    unsafe {
        let Ok(bmp) = CreateDIBSection(None, &info, DIB_RGB_COLORS, &mut bits, None, 0) else { return HBITMAP::default() };
        if bits.is_null() {
            let _ = DeleteObject(bmp.into());
            return HBITMAP::default();
        }
        let pixels = std::slice::from_raw_parts_mut(bits.cast::<u8>(), stride * h as usize);
        pixels.fill(0xFF);
        for y in 0..h {
            let my = y - y0;
            if my < 0 || my >= side {
                continue;
            }
            let row = &mut pixels[y as usize * stride..y as usize * stride + w as usize * 3];
            for x in 0..side {
                if qr.dark((x / m) as usize, (my / m) as usize) {
                    let p = ((x0 + x) * 3) as usize;
                    row[p..p + 3].fill(0);
                }
            }
        }
        bmp
    }
}

#[cfg(test)]
#[path = "settings_snapshot.rs"]
mod snapshot;

#[cfg(test)]
mod tests {
    use super::*;

    /// The drawn pairing code reads back as the pairing string: the bitmap is read pixel by
    /// pixel (no window), sampled at module centres, and decoded by the QR tests' independent
    /// decoder. Only a real phone's camera shows that phones read it.
    #[test]
    fn drawn_qr_code_decodes() {
        use windows::Win32::Graphics::Gdi::GetDIBits;
        let text = "GZPAIR1;v=1;p=47474;a=192.168.1.20,10.0.0.5;k=LJNFUWS2LJNFUWS2LJNFUWS2LJNFUWS2LJNFUWS2LJNFUWS2LJNJBOHP";
        let qr = crate::qr::QrCode::encode(text.as_bytes()).unwrap();
        for side in [170, 255, 340] {
            let bmp = qr_bitmap(&qr, side, side);
            assert!(!bmp.is_invalid());
            let stride = ((side * 3 + 3) & !3) as usize;
            let mut pixels = vec![0u8; stride * side as usize];
            let mut info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: side,
                    biHeight: -side,
                    biPlanes: 1,
                    biBitCount: 24,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            // SAFETY: a screen DC for the conversion, our bitmap (not selected anywhere), a
            // buffer of the described size; everything released here.
            let lines = unsafe {
                let dc = GetDC(None);
                let n = GetDIBits(dc, bmp, 0, side as u32, Some(pixels.as_mut_ptr().cast()), &mut info, DIB_RGB_COLORS);
                ReleaseDC(None, dc);
                let _ = DeleteObject(bmp.into());
                n
            };
            assert_eq!(lines, side);
            let m = qr_module_pixels(qr.size(), side, side);
            let origin = (side - m * qr.size() as i32) / 2;
            assert!(origin >= 4 * m, "quiet zone at {side} px");
            let dark = |x: i32, y: i32| pixels[y as usize * stride + x as usize * 3] < 128;
            // The quiet zone is white.
            assert!((0..side).all(|i| !dark(i, origin - 1) && !dark(origin - 1, i)));
            let grid: Vec<Vec<bool>> = (0..qr.size() as i32).map(|r| (0..qr.size() as i32).map(|c| dark(origin + c * m + m / 2, origin + r * m + m / 2)).collect()).collect();
            let decoded = crate::qr::tests::decoder::decode(&grid).unwrap_or_else(|e| panic!("{side} px: {e}"));
            assert_eq!(decoded.data, text.as_bytes(), "{side} px");
        }
    }

    /// Creates the window hidden and checks that every control exists. Creates a (hidden)
    /// window, so it is not run by default.
    #[test]
    #[ignore = "creates a hidden window"]
    fn creates_hidden_with_every_control() {
        crate::platform::shell::set_dpi_awareness();
        let mut w = SettingsWindow::create().unwrap();
        assert!(!w.is_visible());
        assert_eq!(w.controls.len(), settings_layout::layout().len());
        for p in Page::ALL {
            w.select_page(p);
            assert_eq!(w.page(), p);
        }
        w.set_combo(ids::COLORMAP, &["a".into(), "b".into()], 1);
        assert_eq!(w.combo_index(ids::COLORMAP), Some(1));
        w.set_slider(ids::OPACITY, 150);
        assert_eq!(w.slider(ids::OPACITY), 150);
        w.set_hotkey(ids::HOTKEY[0], 0x0643);
        assert_eq!(w.hotkey(ids::HOTKEY[0]), 0x0643);
        w.set_rows(vec![["a".into(), "1".into(), "2".into(), "x".into()]; 3]);
        w.select_row(2);
        assert_eq!(w.selected_row(), Some(2));
        assert!(!w.is_visible(), "nothing showed it");
    }
}
