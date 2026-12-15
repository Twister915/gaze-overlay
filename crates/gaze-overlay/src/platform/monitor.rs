//! Monitor enumeration (physical pixels; the process is per-monitor-v2 DPI aware) and the pure
//! selection logic.

use windows::Win32::Foundation::{LPARAM, RECT, TRUE};
use windows::Win32::Graphics::Gdi::{EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO, MONITORINFOEXW};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::MONITORINFOF_PRIMARY;
use windows::core::BOOL;

use crate::backend::TargetMonitor;
use crate::config::MonitorSelect;

/// Integer rectangle (`right`/`bottom` exclusive), virtual-desktop physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RectI {
    /// Left.
    pub left: i32,
    /// Top.
    pub top: i32,
    /// Right (exclusive).
    pub right: i32,
    /// Bottom (exclusive).
    pub bottom: i32,
}

impl RectI {
    /// Width (0 if inverted).
    pub fn width(&self) -> u32 {
        (i64::from(self.right) - i64::from(self.left)).max(0) as u32
    }

    /// Height (0 if inverted).
    pub fn height(&self) -> u32 {
        (i64::from(self.bottom) - i64::from(self.top)).max(0) as u32
    }

    /// True if it has no area.
    pub fn is_empty(&self) -> bool {
        self.width() == 0 || self.height() == 0
    }
}

impl From<RECT> for RectI {
    fn from(r: RECT) -> Self {
        Self { left: r.left, top: r.top, right: r.right, bottom: r.bottom }
    }
}

/// One display.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorInfo {
    /// Raw `HMONITOR` value (valid until the display configuration changes).
    pub handle: isize,
    /// Full monitor rectangle.
    pub rect: RectI,
    /// Work area (excluding the taskbar).
    pub work: RectI,
    /// Primary display.
    pub primary: bool,
    /// GDI device name, e.g. `\\.\DISPLAY1`.
    pub device: String,
    /// Effective DPI (96 = 100%).
    pub dpi: u32,
}

impl MonitorInfo {
    /// DPI scale factor (1.0 at 96 DPI).
    pub fn scale(&self) -> f32 {
        self.dpi.max(1) as f32 / 96.0
    }

    /// Geometry for the backend.
    pub fn target(&self) -> TargetMonitor {
        TargetMonitor { left: self.rect.left, top: self.rect.top, width: self.rect.width(), height: self.rect.height(), dpi: self.dpi }
    }
}

/// Sorts monitors left-to-right, then top-to-bottom (the index order users see).
pub fn sort_monitors(list: &mut [MonitorInfo]) {
    list.sort_by_key(|m| (m.rect.left, m.rect.top));
}

/// Picks the configured monitor. Returns the index and an optional warning (when the index is
/// out of range and the primary was used instead). `None` only if `list` is empty.
pub fn select_monitor(list: &[MonitorInfo], sel: MonitorSelect) -> Option<(usize, Option<String>)> {
    let primary = || list.iter().position(|m| m.primary).unwrap_or(0);
    if list.is_empty() {
        return None;
    }
    Some(match sel {
        MonitorSelect::Primary => (primary(), None),
        MonitorSelect::Index(i) if i < list.len() => (i, None),
        MonitorSelect::Index(i) => (
            primary(),
            Some(format!("monitor {i} does not exist ({} found); using the primary monitor", list.len())),
        ),
    })
}

/// Formats the list for `--list-monitors`.
pub fn describe_monitors(list: &[MonitorInfo]) -> String {
    let mut s = String::new();
    if list.is_empty() {
        s.push_str("No monitors found.\n");
    }
    for (i, m) in list.iter().enumerate() {
        s.push_str(&format!(
            "{i}: {}x{} at ({}, {}), {}% scaling, {}{}\n",
            m.rect.width(),
            m.rect.height(),
            m.rect.left,
            m.rect.top,
            (m.dpi * 100 + 48) / 96,
            m.device,
            if m.primary { "  [primary]" } else { "" }
        ));
    }
    s
}

unsafe extern "system" fn enum_proc(hmon: HMONITOR, _hdc: HDC, _rect: *mut RECT, data: LPARAM) -> BOOL {
    // SAFETY: `data` is the address of the `Vec<HMONITOR>` owned by `enumerate_monitors`, which
    // outlives the synchronous EnumDisplayMonitors call.
    let v = unsafe { &mut *(data.0 as *mut Vec<HMONITOR>) };
    v.push(hmon);
    TRUE
}

/// Enumerates all monitors, sorted with [`sort_monitors`].
pub fn enumerate_monitors() -> Vec<MonitorInfo> {
    let mut handles: Vec<HMONITOR> = Vec::new();
    // SAFETY: the callback only pushes into `handles`, passed by pointer for the duration of
    // the call.
    let ok = unsafe { EnumDisplayMonitors(None, None, Some(enum_proc), LPARAM(&mut handles as *mut Vec<HMONITOR> as isize)) };
    if !ok.as_bool() {
        tracing::warn!("EnumDisplayMonitors failed");
    }
    let mut out = Vec::new();
    for h in handles {
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: `info` is a properly sized MONITORINFOEXW with cbSize set, as the API requires
        // when passing the extended struct through the MONITORINFO pointer.
        let ok = unsafe { GetMonitorInfoW(h, &mut info as *mut MONITORINFOEXW as *mut MONITORINFO) };
        if !ok.as_bool() {
            continue;
        }
        let (mut dx, mut dy) = (96u32, 96u32);
        // SAFETY: valid HMONITOR from enumeration and valid out-pointers.
        if unsafe { GetDpiForMonitor(h, MDT_EFFECTIVE_DPI, &mut dx, &mut dy) }.is_err() {
            dx = 96;
        }
        out.push(MonitorInfo {
            handle: h.0 as isize,
            rect: info.monitorInfo.rcMonitor.into(),
            work: info.monitorInfo.rcWork.into(),
            primary: info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY != 0,
            device: super::from_wide_buf(&info.szDevice),
            dpi: dx,
        });
    }
    sort_monitors(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mon(left: i32, top: i32, w: i32, h: i32, primary: bool) -> MonitorInfo {
        MonitorInfo {
            handle: 0,
            rect: RectI { left, top, right: left + w, bottom: top + h },
            work: RectI::default(),
            primary,
            device: format!("D{left}"),
            dpi: 96,
        }
    }

    #[test]
    fn rect_maths() {
        let r = RectI { left: -1920, top: -200, right: 0, bottom: 880 };
        assert_eq!((r.width(), r.height()), (1920, 1080));
        assert!(!r.is_empty());
        let bad = RectI { left: 10, top: 0, right: 5, bottom: 10 };
        assert_eq!(bad.width(), 0);
        assert!(bad.is_empty());
        let extreme = RectI { left: i32::MIN, top: 0, right: i32::MAX, bottom: 1 };
        assert_eq!(extreme.width(), u32::MAX);
    }

    #[test]
    fn sorting_and_selection() {
        let mut list = vec![mon(1920, 0, 2560, 1440, false), mon(0, 0, 1920, 1080, true), mon(-1280, 100, 1280, 1024, false)];
        sort_monitors(&mut list);
        assert_eq!(list.iter().map(|m| m.rect.left).collect::<Vec<_>>(), vec![-1280, 0, 1920]);
        assert_eq!(select_monitor(&list, MonitorSelect::Primary), Some((1, None)));
        assert_eq!(select_monitor(&list, MonitorSelect::Index(2)), Some((2, None)));
        let (i, w) = select_monitor(&list, MonitorSelect::Index(7)).unwrap();
        assert_eq!(i, 1);
        assert!(w.unwrap().contains("monitor 7"));
        assert_eq!(select_monitor(&[], MonitorSelect::Primary), None);
        // No primary flagged (should not happen): first.
        let list2 = vec![mon(0, 0, 10, 10, false)];
        assert_eq!(select_monitor(&list2, MonitorSelect::Primary), Some((0, None)));
    }

    #[test]
    fn target_and_scale() {
        let mut m = mon(-1920, 0, 1920, 1080, false);
        m.dpi = 144;
        assert_eq!(m.scale(), 1.5);
        let t = m.target();
        assert_eq!((t.left, t.top, t.width, t.height, t.dpi), (-1920, 0, 1920, 1080, 144));
        let text = describe_monitors(&[m]);
        assert!(text.contains("1920x1080 at (-1920, 0), 150% scaling"), "{text}");
    }
}
