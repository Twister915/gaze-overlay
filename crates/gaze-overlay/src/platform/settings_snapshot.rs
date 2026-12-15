//! Snapshots of the settings window, for looking at it without ever showing it: the window is
//! created hidden (a tool window that never activates, so it is never on the taskbar either),
//! filled with a representative state, and every tab is rendered into a memory bitmap and
//! written as a PNG. Run on request only:
//!
//! ```text
//! set GAZE_SNAPSHOT_DIR=<folder>
//! cargo test -p gaze-overlay --lib settings_snapshot -- --ignored
//! ```
//!
//! Touches nothing of the app's own: the settings come from text (written to the snapshot
//! folder as `config.toml` only so the About tab names a real file), no hotkey is registered,
//! no tray icon is added, no camera is opened.

use std::path::{Path, PathBuf};

use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, COLOR_BTNFACE, CreateCompatibleBitmap, CreateCompatibleDC, CreateSolidBrush, DIB_RGB_COLORS,
    DT_END_ELLIPSIS, DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW, FillRect, FrameRect, GetDC, GetDIBits,
    GetSysColorBrush, HDC, HGDIOBJ, MapWindowPoints, ReleaseDC, SelectObject, SetBkMode, SetTextColor, SetViewportOrgEx, TRANSPARENT,
};
use windows::Win32::Foundation::COLORREF;
use windows::Win32::UI::WindowsAndMessaging::{CB_GETLBTEXT, CB_GETLBTEXTLEN, GetClassNameW, WM_GETFONT};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, DPI_AWARENESS_CONTEXT_UNAWARE, SetThreadDpiAwarenessContext,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GW_CHILD, GW_HWNDLAST, GW_HWNDPREV, GWL_STYLE, GetClientRect, GetWindow, GetWindowLongW, GetWindowRect, WM_PRINT, WS_EX_CONTROLPARENT,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
};

use super::*;
use crate::backend::{BackendInfo, CalibrationGrade, CalibrationSummary};
use crate::settings_model::SettingsModel;
use crate::settings_view::{ViewInputs, build};

/// `WM_PRINT` flags: non-client area, client area, background, children.
const PRF_NONCLIENT: isize = 0x2;
const PRF_CLIENT: isize = 0x4;
const PRF_ERASEBKGND: isize = 0x8;
const PRF_CHILDREN: isize = 0x10;

/// A captured image, 8-bit RGB, top row first.
struct Image {
    w: u32,
    h: u32,
    rgb: Vec<u8>,
}

impl Image {
    /// Share of pixels that differ from the top-left one (0 = blank).
    fn ink(&self) -> f64 {
        let first = &self.rgb[..3];
        let differ = self.rgb.as_chunks::<3>().0.iter().filter(|p| p.as_slice() != first).count();
        differ as f64 / f64::from(self.w * self.h).max(1.0)
    }
}

/// Reads the bitmap selected out of `dc` into RGB.
fn read_bitmap(dc: HDC, bmp: windows::Win32::Graphics::Gdi::HBITMAP, w: i32, h: i32) -> Image {
    let mut bi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            biHeight: -h,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut bgra = vec![0u8; (w * h * 4) as usize];
    // SAFETY: `bgra` holds h rows of w 32-bit pixels, as `bi` describes; the bitmap is not
    // selected into a DC at this point.
    unsafe { GetDIBits(dc, bmp, 0, h as u32, Some(bgra.as_mut_ptr().cast()), &mut bi, DIB_RGB_COLORS) };
    let rgb = bgra.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0]]).collect();
    Image { w: w as u32, h: h as u32, rgb }
}

/// Renders the client area into a memory bitmap: the window's background, then every child
/// with `WM_PRINT`, bottom of the z-order first. (`PrintWindow` returns a blank image for a
/// window that was never shown, with or without `PW_RENDERFULLCONTENT`.)
fn capture(hwnd: HWND) -> Image {
    let mut rc = RECT::default();
    // SAFETY: plain queries and GDI calls on objects created and released here; `hwnd` is our
    // hidden window and its children.
    unsafe {
        let _ = GetClientRect(hwnd, &mut rc);
        let (w, h) = (rc.right.max(1), rc.bottom.max(1));
        let screen = GetDC(None);
        let mem = CreateCompatibleDC(Some(screen));
        let bmp = CreateCompatibleBitmap(screen, w, h);
        let old = SelectObject(mem, bmp.into());
        FillRect(mem, &rc, GetSysColorBrush(COLOR_BTNFACE));
        let mut child = GetWindow(hwnd, GW_CHILD).and_then(|c| GetWindow(c, GW_HWNDLAST)).ok();
        while let Some(c) = child {
            let style = GetWindowLongW(c, GWL_STYLE) as u32;
            if style & WS_VISIBLE.0 != 0 {
                let mut r = RECT::default();
                let _ = GetWindowRect(c, &mut r);
                let mut pts = [POINT { x: r.left, y: r.top }];
                MapWindowPoints(None, Some(hwnd), &mut pts);
                let _ = SetViewportOrgEx(mem, pts[0].x, pts[0].y, None);
                SendMessageW(c, WM_PRINT, Some(WPARAM(mem.0 as usize)), Some(LPARAM(PRF_NONCLIENT | PRF_CLIENT | PRF_ERASEBKGND | PRF_CHILDREN)));
                annotate_unprintable(c, mem, r.right - r.left, r.bottom - r.top);
            }
            child = GetWindow(c, GW_HWNDPREV).ok();
        }
        let _ = SetViewportOrgEx(mem, 0, 0, None);
        SelectObject(mem, old);
        let img = read_bitmap(mem, bmp, w, h);
        let _ = DeleteObject(bmp.into());
        let _ = DeleteDC(mem);
        ReleaseDC(None, screen);
        img
    }
}

/// Drop-downs and hotkey boxes do not draw themselves for `WM_PRINT` (neither does `WM_PAINT`
/// with a DC): the snapshot marks where they are with a magenta frame and writes the value they
/// hold (queried from the control) in magenta, so the image shows what they would contain
/// without pretending to be their real look.
///
/// # Safety
/// `c` is a live child window; `dc` has its viewport origin at the control's top-left.
unsafe fn annotate_unprintable(c: HWND, dc: HDC, w: i32, h: i32) {
    let mut class = [0u16; 64];
    // SAFETY: (all below) queries and drawing on our own control and memory DC; every buffer
    // outlives its call.
    unsafe {
        let n = GetClassNameW(c, &mut class).max(0) as usize;
        let class = String::from_utf16_lossy(&class[..n]);
        let text = if class.eq_ignore_ascii_case("ComboBox") {
            let i = SendMessageW(c, CB_GETCURSEL, None, None).0;
            if i < 0 {
                "(nothing selected)".to_string()
            } else {
                let len = SendMessageW(c, CB_GETLBTEXTLEN, Some(WPARAM(i as usize)), None).0.max(0) as usize;
                let mut buf = vec![0u16; len + 1];
                SendMessageW(c, CB_GETLBTEXT, Some(WPARAM(i as usize)), Some(LPARAM(buf.as_mut_ptr() as isize)));
                String::from_utf16_lossy(&buf[..len])
            }
        } else if class.eq_ignore_ascii_case("msctls_hotkey32") {
            let code = (SendMessageW(c, HKM_GETHOTKEY, None, None).0 & 0xFFFF) as u16;
            crate::settings_model::hotkey_text(code).map_or_else(|_| "(empty)".into(), |t| t.trim_matches('"').to_string())
        } else if class.eq_ignore_ascii_case("Edit") {
            // The text is captured; the themed border is not.
            String::new()
        } else {
            return;
        };
        let magenta = COLORREF(0x00FF_00FF);
        let brush = CreateSolidBrush(magenta);
        let rc = RECT { left: 0, top: 0, right: w, bottom: h };
        FrameRect(dc, &rc, brush);
        let _ = DeleteObject(brush.into());
        if text.is_empty() {
            return;
        }
        let font = SendMessageW(c, WM_GETFONT, None, None).0;
        let old = SelectObject(dc, HGDIOBJ(font as *mut core::ffi::c_void));
        let old_colour = SetTextColor(dc, magenta);
        let old_mode = SetBkMode(dc, TRANSPARENT);
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        let mut tr = RECT { left: 6, top: 0, right: w - 4, bottom: h };
        DrawTextW(dc, &mut wide, &mut tr, DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX);
        // The next control draws into the same DC.
        SetTextColor(dc, old_colour);
        SetBkMode(dc, windows::Win32::Graphics::Gdi::BACKGROUND_MODE(old_mode as u32));
        SelectObject(dc, old);
    }
}

// ---- PNG (stored deflate blocks: no compression, no dependency) ------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (n, t) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    !data.iter().fold(!0u32, |c, &b| table[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8))
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn png(img: &Image) -> Vec<u8> {
    let mut raw = Vec::with_capacity((img.w * 3 + 1) as usize * img.h as usize);
    for row in img.rgb.chunks_exact(img.w as usize * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        z.extend_from_slice(&(b.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(b.len() as u16)).to_le_bytes());
        z.extend_from_slice(b);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&img.w.to_be_bytes());
    ihdr.extend_from_slice(&img.h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

// ---- the representative state ----------------------------------------------------------------

const CAMERAS: [&str; 2] = ["Logitech HD Pro Webcam C920", "Integrated Camera"];

fn model() -> SettingsModel {
    let mut m = SettingsModel::new(crate::config::default_config_text(), Vec::new(), false);
    let set = |m: &mut SettingsModel, s: &str, k: &str, v: &str| m.set(s, k, Some(v.to_string())).unwrap_or_else(|e| panic!("{s}.{k}: {e}"));
    set(&mut m, "camera", "device", &crate::config::toml_string(CAMERAS[0]));
    set(&mut m, "phone", "enabled", "true");
    set(
        &mut m,
        "debug",
        "record_dir",
        &crate::config::toml_string(r"C:\Users\Public\Documents\Gaze overlay recordings\Calibration sessions for the tracking diagnosis\December 2026"),
    );
    m
}

fn landmark_info() -> BackendInfo {
    BackendInfo {
        camera: Some(CAMERAS[0].into()),
        mode: Some("1920x1080 NV12".into()),
        fps: Some(29.97),
        tracker: Some("landmarks".into()),
        tracker_note: None,
        calibrated: Some(true),
        runs: Some(4),
        keeps_runs: true,
        head_movement: true,
        touch_up: true,
        posture_model: Some("steady"),
        comparison: Some(crate::phone::compare::Comparison {
            held_out: crate::phone::compare::Figures { webcam: 0.1495, iphone: 0.0612, measurements: 26, dots: 13, runs: 2 },
            run_out: Some(crate::phone::compare::Figures { webcam: 0.2215, iphone: 0.0811, measurements: 26, dots: 13, runs: 2 }),
            seconds: 0.4,
        }),
        phone: Some(phone_state()),
        ..BackendInfo::default()
    }
}

fn phone_state() -> crate::phone::worker::PhoneState {
    use crate::phone::worker::{CalibrationFacts, PhoneDevice, PhoneState};
    PhoneState {
        enabled: true,
        paired: true,
        listening: Some("0.0.0.0:47474".parse().unwrap()),
        device: Some(PhoneDevice { model: Some("iPhone 17 Pro".into()), os: Some("26.1".into()), app: Some("1.0".into()), peer: "192.168.1.31:50000".parse().unwrap() }),
        last_frame: Some(99.9),
        fps: Some(60.0),
        face: true,
        calibration: Some(CalibrationFacts { held_out: 0.0512, nested: true, run_out: Some(0.0704), runs: 2, model: "eyes+head", offset: false }),
        ..PhoneState::default()
    }
}

/// A pairing code for the snapshot (a fixed, made-up key).
fn pairing_code_example(addresses: &[std::net::IpAddr]) -> crate::settings_view::PhoneCode {
    use gaze_phone::pairing::{PairingInfo, group_code, pairing_code};
    let key = gaze_phone::keys::PairingKey::from_bytes([0x5A; gaze_phone::keys::PAIRING_KEY_LEN]);
    let info = PairingInfo { versions: vec![1], port: 47474, addresses: addresses.to_vec(), key: key.clone() };
    let qr = crate::qr::QrCode::encode(info.to_pairing_string().unwrap().as_bytes()).unwrap();
    crate::settings_view::PhoneCode { qr, code: group_code(&pairing_code(&key).unwrap()), port: 47474, addresses: addresses.to_vec(), capture_excluded: true }
}

fn fallback_info() -> BackendInfo {
    BackendInfo {
        tracker: Some("classical (fallback)".into()),
        tracker_note: Some("Using the classical eye tracker: the landmark model file was not found (see the log).".into()),
        runs: None,
        keeps_runs: false,
        head_movement: false,
        touch_up: false,
        posture_model: None,
        ..landmark_info()
    }
}

struct Shot {
    name: String,
    page: Page,
    info: BackendInfo,
    confirm_reset: bool,
    /// The pairing code is shown.
    code: bool,
}

fn shots() -> Vec<Shot> {
    let mut v: Vec<Shot> = Page::ALL
        .iter()
        .map(|&p| Shot {
            name: format!("{}-{}", p.index() + 1, p.title().to_lowercase().replace(' ', "-")),
            page: p,
            info: landmark_info(),
            confirm_reset: false,
            code: false,
        })
        .collect();
    v.push(Shot { name: "3b-tracking-fallback".into(), page: Page::Tracking, info: fallback_info(), confirm_reset: false, code: false });
    v.push(Shot { name: "4b-calibration-confirm-reset".into(), page: Page::Calibration, info: landmark_info(), confirm_reset: true, code: false });
    v.push(Shot { name: "5b-iphone-pairing-code".into(), page: Page::Iphone, info: landmark_info(), confirm_reset: false, code: true });
    v
}

/// Where the window goes for `dpi`, and the thread DPI context to create it in: a monitor at
/// that DPI (per-monitor aware); for 96 dpi without such a monitor, DPI-unaware (the system
/// then gives the window 96 dpi wherever it is).
fn placement(dpi: u32) -> Option<((super::super::monitor::RectI, u32), DPI_AWARENESS_CONTEXT)> {
    let monitors = super::super::monitor::enumerate_monitors();
    if let Some(m) = monitors.iter().find(|m| m.dpi == dpi) {
        return Some(((m.work, dpi), DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2));
    }
    let primary = monitors.iter().find(|m| m.primary).or(monitors.first())?;
    (dpi == 96).then_some(((primary.work, 96), DPI_AWARENESS_CONTEXT_UNAWARE))
}

fn out_dir() -> PathBuf {
    std::env::var_os("GAZE_SNAPSHOT_DIR").map_or_else(|| std::env::temp_dir().join("gaze-overlay-settings-shots"), PathBuf::from)
}

fn render_all(dir: &Path, dpi: u32, report: &mut Vec<String>) {
    let Some((place, context)) = placement(dpi) else {
        report.push(format!("{dpi} dpi: no monitor at that DPI; skipped"));
        return;
    };
    // SAFETY: changes this test thread's DPI context only; restored below.
    let previous = unsafe { SetThreadDpiAwarenessContext(context) };
    let ex = WINDOW_EX_STYLE(WS_EX_CONTROLPARENT.0 | WS_EX_TOOLWINDOW.0 | WS_EX_NOACTIVATE.0);
    let mut w = SettingsWindow::create_with(ex, place).expect("create the settings window");
    assert!(!w.is_visible());
    report.push(format!("{dpi} dpi: window dpi {}, font {:?}", w.dpi, w.font.0));
    let config_path = dir.join("config.toml");
    let m = model();
    std::fs::write(&config_path, m.disk_text()).expect("write the snapshot config");
    let log_path = dir.join("gaze-overlay.log");
    let monitors = vec!["2560x1440, 150%, primary".to_string(), "1920x1080, 100%".to_string()];
    let cameras: Vec<String> = CAMERAS.iter().map(|s| s.to_string()).collect();
    let errors: [Option<String>; crate::settings_model::HOTKEY_COUNT] = [None, None, Some("Hot key is already registered.".into()), None, None];
    let input: [Option<String>; crate::settings_model::HOTKEY_COUNT] = Default::default();
    let last = CalibrationSummary { mean_error: 0.045, grade: CalibrationGrade::Good, points_used: 12, points_total: 13, notes: Vec::new(), touch_up: None, run_out_error: None };
    let adv_row = crate::config::KEYS.iter().position(|k| k.section == "heatmap" && k.key == "uncertainty_dimming");
    let test_text = "Logitech HD Pro Webcam C920: 1920x1080 NV12 at 30 fps, opened in 0.8 s.\r\nMeasured 29.9 fps (0 frames skipped by the \
                     camera). Brightness 112 of 255. Face found in 58 of 60 checks.";
    let addresses: Vec<std::net::IpAddr> = vec!["192.168.1.20".parse().unwrap(), "10.0.0.5".parse().unwrap()];
    let code = pairing_code_example(&addresses);
    for shot in shots() {
        let view = build(&ViewInputs {
            model: &m,
            info: &shot.info,
            status: "Tracking".into(),
            cameras: &cameras,
            monitors: &monitors,
            calibrating: false,
            last_calibration: Some(&last),
            camera_test_running: false,
            camera_test_text: test_text,
            rec_folder: crate::settings_model::recording_mode(m.config()).1.unwrap_or_default(),
            rec_status: "",
            confirm_reset: shot.confirm_reset,
            adv_row,
            adv_status: "",
            adv_error: false,
            hotkey_errors: &errors,
            hotkey_input: &input,
            hotkeys_suspended: true,
            heat_enabled: true,
            preview_enabled: false,
            config_path: &config_path,
            log_path: Some(&log_path),
            data_dir: dir.to_path_buf(),
            phone_code: shot.code.then_some(&code),
            phone_message: "",
            phone_error: false,
            addresses: &addresses,
            now: 100.0,
        });
        view.apply(&mut w);
        if let Some(r) = adv_row {
            // As the presenter does on a selection.
            w.select_row(r);
            let k = &crate::config::KEYS[r];
            w.set_text(ids::ADV_VALUE, &m.value(k.section, k.key));
        }
        w.select_page(shot.page);
        let img = capture(w.hwnd);
        let path = dir.join(format!("{}-{dpi}dpi.png", shot.name));
        std::fs::write(&path, png(&img)).expect("write the image");
        report.push(format!("{} ({}x{}, {:.1}% ink)", path.display(), img.w, img.h, img.ink() * 100.0));
    }
    assert!(!w.is_visible(), "nothing showed it");
    drop(w);
    // SAFETY: restores the thread's previous DPI context.
    unsafe { SetThreadDpiAwarenessContext(previous) };
}

#[test]
#[ignore = "creates hidden windows and writes images; run on request"]
fn settings_snapshot() {
    crate::platform::shell::set_dpi_awareness();
    let dir = out_dir();
    std::fs::create_dir_all(&dir).expect("snapshot folder");
    let mut report = Vec::new();
    for m in super::super::monitor::enumerate_monitors() {
        report.push(format!("monitor {} {}x{} at {} dpi{}", m.device, m.rect.width(), m.rect.height(), m.dpi, if m.primary { " (primary)" } else { "" }));
    }
    for dpi in [96, 144] {
        render_all(&dir, dpi, &mut report);
    }
    println!("{}", report.join("\n"));
}

#[test]
fn png_is_well_formed() {
    let img = Image { w: 2, h: 2, rgb: vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255] };
    let p = png(&img);
    assert_eq!(&p[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(crc32(b"IEND"), 0xAE42_6082);
    assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    assert!(p.ends_with(&[0xAE, 0x42, 0x60, 0x82]));
}
