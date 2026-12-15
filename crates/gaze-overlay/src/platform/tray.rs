//! Notification-area icon with a context menu. The icon is generated in code.

use std::sync::atomic::{AtomicIsize, Ordering};

use windows::Win32::Foundation::{HWND, LPARAM, POINT, TRUE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS, DeleteObject, HBITMAP,
};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_INFO, NIIF_NOSOUND, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW, Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, DestroyIcon, DestroyMenu, GetCursorPos, GetSystemMetrics, HICON,
    ICONINFO, MF_CHECKED, MF_GRAYED, MF_SEPARATOR, MF_STRING, PostMessageW, SM_CXSMICON, SetForegroundWindow, SetMenuDefaultItem, TPM_NONOTIFY,
    TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenu, WM_NULL,
};
use windows::core::{HSTRING, PCWSTR};

use super::window::WM_APP_TRAY;

const TRAY_UID: u32 = 1;

/// Window that owns the live tray icon (0 if none), for [`emergency_remove`].
static TRAY_OWNER: AtomicIsize = AtomicIsize::new(0);

/// The tray icon. Removed on drop.
pub struct TrayIcon {
    hwnd: HWND,
    icon: HICON,
    tooltip: String,
    added: bool,
}

impl TrayIcon {
    /// Creates and adds the icon. If Explorer is not running the icon is added later on
    /// `TaskbarCreated` via [`TrayIcon::readd`].
    pub fn new(hwnd: HWND, tooltip: &str) -> windows::core::Result<Self> {
        let icon = create_icon()?;
        let mut t = Self { hwnd, icon, tooltip: tooltip.to_string(), added: false };
        t.add();
        Ok(t)
    }

    fn data(&self) -> NOTIFYICONDATAW {
        let mut d = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: self.hwnd,
            uID: TRAY_UID,
            uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage: WM_APP_TRAY,
            hIcon: self.icon,
            ..Default::default()
        };
        super::copy_to_wide_buf(&self.tooltip, &mut d.szTip);
        d
    }

    fn add(&mut self) {
        let d = self.data();
        // SAFETY: `d` is a fully initialised NOTIFYICONDATAW for our window.
        self.added = unsafe { Shell_NotifyIconW(NIM_ADD, &d) }.as_bool();
        if self.added {
            TRAY_OWNER.store(self.hwnd.0 as isize, Ordering::Release);
        } else {
            tracing::warn!("could not add the tray icon (will retry when the taskbar is recreated)");
        }
    }

    /// Re-adds the icon after Explorer restarted.
    pub fn readd(&mut self) {
        let d = self.data();
        // SAFETY: as in `add`; deleting a non-existent icon just fails.
        let _ = unsafe { Shell_NotifyIconW(NIM_DELETE, &d) };
        self.add();
    }

    /// Shows a notification from the icon (no sound). Clicking it sends
    /// `NIN_BALLOONUSERCLICK` to the window.
    pub fn notify(&mut self, title: &str, text: &str) {
        if !self.added {
            return;
        }
        let mut d = self.data();
        d.uFlags = NIF_INFO;
        d.dwInfoFlags = NIIF_INFO | NIIF_NOSOUND;
        super::copy_to_wide_buf(title, &mut d.szInfoTitle);
        super::copy_to_wide_buf(text, &mut d.szInfo);
        // SAFETY: as in `add`, modifying our own icon.
        if !unsafe { Shell_NotifyIconW(NIM_MODIFY, &d) }.as_bool() {
            tracing::debug!("could not show the tray notification");
        }
    }

    /// Updates the tooltip (max 127 characters).
    pub fn set_tooltip(&mut self, text: &str) {
        if self.tooltip == text {
            return;
        }
        self.tooltip = text.to_string();
        if self.added {
            let d = self.data();
            // SAFETY: as in `add`.
            let _ = unsafe { Shell_NotifyIconW(NIM_MODIFY, &d) };
        }
    }
}

impl Drop for TrayIcon {
    fn drop(&mut self) {
        let d = self.data();
        // SAFETY: removing our own icon and destroying the HICON we created.
        unsafe {
            let _ = Shell_NotifyIconW(NIM_DELETE, &d);
            let _ = DestroyIcon(self.icon);
        }
        TRAY_OWNER.store(0, Ordering::Release);
    }
}

/// True while a tray icon added by this process has not been removed yet.
pub(crate) fn icon_live() -> bool {
    TRAY_OWNER.load(Ordering::Acquire) != 0
}

/// Removes the tray icon without the `TrayIcon` value (panic hook). Safe to call twice.
pub fn emergency_remove() {
    let owner = TRAY_OWNER.swap(0, Ordering::AcqRel);
    if owner == 0 {
        return;
    }
    let d = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: HWND(owner as *mut core::ffi::c_void),
        uID: TRAY_UID,
        ..Default::default()
    };
    // SAFETY: NIM_DELETE only needs hWnd + uID; harmless if the icon is already gone.
    let _ = unsafe { Shell_NotifyIconW(NIM_DELETE, &d) };
}

/// Straight-alpha ARGB pixels (`0xAARRGGBB`, top-down) for a `size`×`size` icon: a warm "heat"
/// disc with a dark pupil and a small highlight.
pub fn icon_pixels(size: u32) -> Vec<u32> {
    let s = size.max(1) as f32;
    let c = s * 0.5;
    let r_outer = s * 0.47;
    let r_pupil = s * 0.17;
    let mut out = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let px = x as f32 + 0.5 - c;
            let py = y as f32 + 0.5 - c;
            let d = (px * px + py * py).sqrt();
            let cover = (r_outer - d + 0.5).clamp(0.0, 1.0);
            if cover <= 0.0 {
                out.push(0);
                continue;
            }
            // Radial gradient yellow (centre) -> red (edge).
            let t = (d / r_outer).clamp(0.0, 1.0);
            let mut r = 255.0;
            let mut g = 220.0 - 170.0 * t;
            let mut b = 60.0 - 50.0 * t;
            // Pupil.
            let pupil = (r_pupil - d + 0.5).clamp(0.0, 1.0);
            r += (30.0 - r) * pupil;
            g += (20.0 - g) * pupil;
            b += (30.0 - b) * pupil;
            // Highlight.
            let hx = px + s * 0.07;
            let hy = py + s * 0.07;
            let hl = (s * 0.05 - (hx * hx + hy * hy).sqrt() + 0.5).clamp(0.0, 1.0);
            r += (255.0 - r) * hl;
            g += (255.0 - g) * hl;
            b += (255.0 - b) * hl;
            let a = (cover * 255.0).round() as u32;
            out.push((a << 24) | ((r.round() as u32) << 16) | ((g.round() as u32) << 8) | (b.round() as u32));
        }
    }
    out
}

/// The app icon (tray, settings window), at the small-icon size. The caller destroys it.
pub(crate) fn create_icon() -> windows::core::Result<HICON> {
    // SAFETY: plain query.
    let size = unsafe { GetSystemMetrics(SM_CXSMICON) }.clamp(16, 64) as u32;
    let pixels = icon_pixels(size);
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: size as i32,
            biHeight: -(size as i32), // top-down
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
    // SAFETY: valid BITMAPINFO for a 32-bpp top-down DIB; `bits` receives its memory.
    let color: HBITMAP = unsafe { CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits, None, 0) }?;
    if bits.is_null() {
        // SAFETY: deleting the bitmap we just created.
        let _ = unsafe { DeleteObject(color.into()) };
        return Err(windows::core::Error::from_thread());
    }
    // SAFETY: the DIB section holds exactly size*size 32-bit pixels.
    unsafe { std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits.cast::<u32>(), pixels.len()) };
    let mask_bits = vec![0u8; (size.div_ceil(16) * 2 * size) as usize];
    // SAFETY: monochrome bitmap with word-aligned rows, all zero (alpha comes from the color DIB).
    let mask = unsafe { CreateBitmap(size as i32, size as i32, 1, 1, Some(mask_bits.as_ptr().cast())) };
    let info = ICONINFO { fIcon: TRUE, xHotspot: 0, yHotspot: 0, hbmMask: mask, hbmColor: color };
    // SAFETY: both bitmaps are valid; CreateIconIndirect copies them, so we delete ours after.
    let icon = unsafe { CreateIconIndirect(&info) };
    // SAFETY: deleting our own GDI objects.
    unsafe {
        let _ = DeleteObject(color.into());
        let _ = DeleteObject(mask.into());
    }
    icon
}

/// State used to build the tray menu.
#[derive(Debug, Clone)]
pub struct MenuState {
    /// Calibration running.
    pub calibrating: bool,
    /// Heatmap visible.
    pub heatmap: bool,
    /// Camera preview visible.
    pub preview: bool,
    /// Hotkey labels.
    pub calibrate_key: String,
    /// Hotkey label.
    pub recenter_key: String,
    /// A quick re-centre is possible (a calibration is in use, nothing running).
    pub can_recenter: bool,
    /// Hotkey label.
    pub heatmap_key: String,
    /// Hotkey label.
    pub preview_key: String,
    /// Hotkey label.
    pub quit_key: String,
}

/// A tray menu choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuCommand {
    /// Open the settings window.
    Settings,
    /// Start (or cancel) calibration.
    Calibrate,
    /// Quick re-centre of the calibration in use.
    Recenter,
    /// Forget the calibration and every calibration run (e.g. after moving the camera).
    ResetCalibration,
    /// Toggle the heatmap.
    ToggleHeatmap,
    /// Toggle the camera preview.
    TogglePreview,
    /// Open the config folder in Explorer.
    OpenConfigFolder,
    /// Quit.
    Quit,
}

impl MenuCommand {
    const ALL: [Self; 8] = [
        Self::Settings,
        Self::Calibrate,
        Self::Recenter,
        Self::ResetCalibration,
        Self::ToggleHeatmap,
        Self::TogglePreview,
        Self::OpenConfigFolder,
        Self::Quit,
    ];

    fn id(self) -> usize {
        self as usize + 1
    }

    fn from_id(id: i32) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.id() as i32 == id)
    }
}

/// Shows the context menu at the cursor and returns the choice. Runs a modal loop.
pub fn show_menu(hwnd: HWND, s: &MenuState) -> Option<MenuCommand> {
    // SAFETY: standard popup-menu sequence on the owning thread; the menu is destroyed below.
    unsafe {
        let menu = CreatePopupMenu().ok()?;
        let item = |cmd: MenuCommand, text: String, checked: bool| {
            let flags = if checked { MF_STRING | MF_CHECKED } else { MF_STRING };
            let _ = AppendMenuW(menu, flags, cmd.id(), &HSTRING::from(text));
        };
        item(MenuCommand::Settings, "Settings…".to_string(), false);
        let _ = SetMenuDefaultItem(menu, MenuCommand::Settings.id() as u32, 0);
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let cal = if s.calibrating { "Cancel calibration" } else { "Calibrate" };
        item(MenuCommand::Calibrate, format!("{cal}\t{}", s.calibrate_key), false);
        let recenter = format!("Quick re-centre\t{}", s.recenter_key);
        let flags = if s.can_recenter { MF_STRING } else { MF_STRING | MF_GRAYED };
        let _ = AppendMenuW(menu, flags, MenuCommand::Recenter.id(), &HSTRING::from(recenter));
        item(MenuCommand::ResetCalibration, "Reset calibration".to_string(), false);
        item(MenuCommand::ToggleHeatmap, format!("Show heatmap\t{}", s.heatmap_key), s.heatmap);
        item(MenuCommand::TogglePreview, format!("Camera preview\t{}", s.preview_key), s.preview);
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        item(MenuCommand::OpenConfigFolder, "Open config folder".to_string(), false);
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        item(MenuCommand::Quit, format!("Quit\t{}", s.quit_key), false);

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        // Required so the menu closes when the user clicks elsewhere. The user just clicked the
        // tray (the taskbar has focus), so this does not take focus from the game.
        let _ = SetForegroundWindow(hwnd);
        let cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, pt.x, pt.y, None, hwnd, None);
        let _ = PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0));
        let _ = DestroyMenu(menu);
        MenuCommand::from_id(cmd.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icon_pixels_shape() {
        for size in [16u32, 20, 24, 32] {
            let p = icon_pixels(size);
            assert_eq!(p.len(), (size * size) as usize);
            // Corners transparent, centre opaque and dark (pupil).
            assert_eq!(p[0], 0);
            assert_eq!(p[(size * size - 1) as usize], 0);
            let c = p[(size / 2 * size + size / 2) as usize];
            assert_eq!(c >> 24, 255);
            assert!(((c >> 16) & 0xFF) < 128, "pupil should be dark: {c:#x}");
            // Somewhere on the ring is bright/orange.
            let ring = p[(size / 2 * size + size / 10 + 1) as usize];
            assert!(ring >> 24 > 0 && ((ring >> 16) & 0xFF) > 200, "{ring:#x}");
        }
    }

    #[test]
    fn menu_ids_round_trip() {
        for c in MenuCommand::ALL {
            assert_eq!(MenuCommand::from_id(c.id() as i32), Some(c));
        }
        assert_eq!(MenuCommand::from_id(0), None);
        assert_eq!(MenuCommand::from_id(99), None);
    }
}
