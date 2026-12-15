//! The settings window's pages and where each control goes, in logical (96 dpi) pixels. Pure
//! data, so the layout is tested (no overlaps, everything inside the window at any scale,
//! unique ids, one mnemonic per letter on each page); the Win32 view
//! ([`crate::platform::settings_window`]) creates the controls from it and scales the
//! rectangles by the window's DPI.
//!
//! Every page is a column of rows: a label on the left (its `&` mnemonic moves the focus to
//! the control after it), the control on the right. Tab order is the order of [`layout`].

/// The pages (tabs), in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Page {
    /// Camera choice, mode in use, test.
    Camera,
    /// Monitor, look of the heatmap, overlay and preview switches.
    Display,
    /// Tracker choice, smoothing, confidence.
    Tracking,
    /// State, calibrate, reset.
    Calibration,
    /// The optional iPhone input: on/off, source, pairing.
    Iphone,
    /// The four global hotkeys.
    Hotkeys,
    /// Recording calibrations.
    Recording,
    /// Gaze follows the mouse.
    Demo,
    /// Every remaining key.
    Advanced,
    /// Version, allocator, log.
    About,
}

impl Page {
    /// All pages in tab order.
    pub const ALL: [Page; 10] = [
        Page::Camera,
        Page::Display,
        Page::Tracking,
        Page::Calibration,
        Page::Iphone,
        Page::Hotkeys,
        Page::Recording,
        Page::Demo,
        Page::Advanced,
        Page::About,
    ];

    /// The tab's title.
    pub fn title(self) -> &'static str {
        match self {
            Page::Camera => "Camera",
            Page::Display => "Display",
            Page::Tracking => "Tracking",
            Page::Calibration => "Calibration",
            Page::Iphone => "iPhone",
            Page::Hotkeys => "Hotkeys",
            Page::Recording => "Recording",
            Page::Demo => "Demo mode",
            Page::Advanced => "Advanced",
            Page::About => "About",
        }
    }

    /// Index in [`Page::ALL`].
    pub fn index(self) -> usize {
        Page::ALL.iter().position(|p| *p == self).unwrap_or(0)
    }
}

/// What a control is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A fixed label (may carry the mnemonic of the control after it).
    Label,
    /// Text the app updates (state, results, help), possibly several lines.
    Text,
    /// A drop-down list.
    Combo,
    /// A horizontal slider.
    Slider,
    /// The value shown next to a slider.
    Value,
    /// A check box.
    Check,
    /// A push button.
    Button,
    /// A hotkey capture control.
    Hotkey,
    /// A one-line text box.
    Edit,
    /// A one-line text box for whole numbers.
    NumberEdit,
    /// A read-only one-line text box (selectable).
    ReadOnly,
    /// A file or folder path, shortened in the middle to fit.
    Path,
    /// The Advanced page's table.
    List,
    /// A picture the app draws (the pairing QR code).
    Image,
}

impl Kind {
    /// Reached with Tab.
    pub fn tab_stop(self) -> bool {
        !matches!(self, Kind::Label | Kind::Text | Kind::Value | Kind::Path | Kind::Image)
    }
}

/// One control.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// Control id (`WM_COMMAND`'s id).
    pub id: u16,
    /// The page it is on.
    pub page: Page,
    /// What it is.
    pub kind: Kind,
    /// Its initial text (labels, buttons, check boxes).
    pub text: String,
    /// `[x, y, width, height]` in logical pixels, in the window's client area.
    pub rect: [i32; 4],
}

/// Control ids. Labels get ids from [`ids::FIRST_LABEL`] on.
pub mod ids {
    /// The tab control.
    pub const TABS: u16 = 10;

    /// Camera drop-down.
    pub const CAMERA: u16 = 100;
    /// Camera in use (text).
    pub const CAMERA_IN_USE: u16 = 101;
    /// "Test camera".
    pub const CAMERA_TEST: u16 = 102;
    /// Test result (text).
    pub const CAMERA_TEST_RESULT: u16 = 103;
    /// Note under the camera choice.
    pub const CAMERA_NOTE: u16 = 104;

    /// Monitor drop-down.
    pub const MONITOR: u16 = 200;
    /// Opacity slider and value.
    pub const OPACITY: u16 = 201;
    /// .
    pub const OPACITY_VALUE: u16 = 202;
    /// Colour map drop-down.
    pub const COLORMAP: u16 = 203;
    /// Decay slider and value.
    pub const DECAY: u16 = 204;
    /// .
    pub const DECAY_VALUE: u16 = 205;
    /// Uncertainty dimming slider and value.
    pub const DIMMING: u16 = 206;
    /// .
    pub const DIMMING_VALUE: u16 = 207;
    /// Blob size (covariance scale) slider and value.
    pub const BLOB: u16 = 208;
    /// .
    pub const BLOB_VALUE: u16 = 209;
    /// Gaze ring check box.
    pub const RING: u16 = 210;
    /// Heatmap on/off check box (session).
    pub const HEATMAP_ON: u16 = 211;
    /// Camera preview check box (session).
    pub const PREVIEW_ON: u16 = 212;
    /// Note on the session switches.
    pub const DISPLAY_NOTE: u16 = 213;

    /// Tracker drop-down.
    pub const TRACKER: u16 = 300;
    /// Tracker in use (text).
    pub const TRACKER_IN_USE: u16 = 301;
    /// Smoothing slider and value.
    pub const SMOOTHING: u16 = 302;
    /// .
    pub const SMOOTHING_VALUE: u16 = 303;
    /// Minimum confidence slider and value.
    pub const CONFIDENCE: u16 = 304;
    /// .
    pub const CONFIDENCE_VALUE: u16 = 305;
    /// Note on restarts.
    pub const TRACKING_NOTE: u16 = 306;
    /// Head-movement (posture model) drop-down.
    pub const POSTURE: u16 = 307;

    /// Calibration state (text).
    pub const CAL_STATE: u16 = 400;
    /// Calibrate / add another run.
    pub const CAL_START: u16 = 401;
    /// Reset calibration…
    pub const CAL_RESET: u16 = 402;
    /// The confirmation question (text).
    pub const CAL_CONFIRM_TEXT: u16 = 403;
    /// Confirm the reset.
    pub const CAL_CONFIRM_YES: u16 = 404;
    /// Keep the calibration.
    pub const CAL_CONFIRM_NO: u16 = 405;
    /// "Moved the camera?" guidance (text).
    pub const CAL_GUIDANCE: u16 = 406;
    /// Dots per calibration drop-down.
    pub const CAL_POINTS: u16 = 407;
    /// What a calibration is (text).
    pub const CAL_INTRO: u16 = 408;
    /// Quick re-centre.
    pub const CAL_RECENTER: u16 = 409;
    /// Head-movement step slider and value.
    pub const CAL_HEAD: u16 = 410;
    /// .
    pub const CAL_HEAD_VALUE: u16 = 411;

    /// Hotkey controls, by [`crate::settings_model::HOTKEYS`] index: control, "Default"
    /// button, status text.
    pub const HOTKEY: [u16; 5] = [500, 510, 520, 530, 540];
    /// .
    pub const HOTKEY_DEFAULT: [u16; 5] = [501, 511, 521, 531, 541];
    /// .
    pub const HOTKEY_STATUS: [u16; 5] = [502, 512, 522, 532, 542];
    /// Note on the page.
    pub const HOTKEY_NOTE: u16 = 590;

    /// Recording mode drop-down.
    pub const REC_MODE: u16 = 600;
    /// Folder (read-only text box).
    pub const REC_FOLDER: u16 = 601;
    /// "Browse…".
    pub const REC_BROWSE: u16 = 602;
    /// "Open folder".
    pub const REC_OPEN: u16 = 603;
    /// Size cap (MB).
    pub const REC_CAP: u16 = 604;
    /// Privacy note.
    pub const REC_PRIVACY: u16 = 605;
    /// Status / error line.
    pub const REC_STATUS: u16 = 606;

    /// Demo mode check box.
    pub const DEMO: u16 = 700;
    /// Note.
    pub const DEMO_NOTE: u16 = 701;

    /// The table of keys.
    pub const ADV_LIST: u16 = 800;
    /// Help of the selected key (text).
    pub const ADV_HELP: u16 = 801;
    /// Value box.
    pub const ADV_VALUE: u16 = 802;
    /// "Set".
    pub const ADV_SET: u16 = 803;
    /// "Reset to default".
    pub const ADV_RESET: u16 = 804;
    /// Status / error line.
    pub const ADV_STATUS: u16 = 805;

    /// Version etc. (text).
    pub const ABOUT_TEXT: u16 = 900;
    /// "Open log folder".
    pub const ABOUT_LOG: u16 = 901;
    /// "Open config folder".
    pub const ABOUT_CONFIG: u16 = 902;

    /// "Use an iPhone" check box.
    pub const PHONE_ON: u16 = 1000;
    /// Gaze source drop-down.
    pub const PHONE_SOURCE: u16 = 1001;
    /// UDP port.
    pub const PHONE_PORT: u16 = 1002;
    /// Connection, addresses, calibrations (text).
    pub const PHONE_STATUS: u16 = 1003;
    /// "Show pairing code…".
    pub const PHONE_SHOW: u16 = 1004;
    /// "Hide code".
    pub const PHONE_HIDE: u16 = 1005;
    /// "Unpair".
    pub const PHONE_UNPAIR: u16 = 1006;
    /// The pairing QR code (picture).
    pub const PHONE_QR: u16 = 1007;
    /// The pairing code as text, or why it is hidden.
    pub const PHONE_CODE: u16 = 1008;
    /// Set-up and placement note.
    pub const PHONE_NOTE: u16 = 1009;

    /// The first label id.
    pub const FIRST_LABEL: u16 = 2000;
}

/// Client area size.
pub const CLIENT: [i32; 2] = [720, 488];
/// The tab control's rectangle.
pub const TABS_RECT: [i32; 4] = [8, 8, 704, 472];
/// Where page content starts (below the tab headers) and its margins.
const TOP: i32 = 46;
const LEFT: i32 = 24;
const RIGHT: i32 = 696;
const LABEL_W: i32 = 176;
const CTRL_X: i32 = LEFT + LABEL_W;
const CTRL_W: i32 = RIGHT - CTRL_X;
/// The bottom of the page area.
pub const PAGE_BOTTOM: i32 = TABS_RECT[1] + TABS_RECT[3] - 10;
/// Side of the pairing QR code's picture, logical pixels.
pub const QR_SIDE: i32 = 170;
/// Height of a line of text (the message font, Segoe UI 9 pt, needs 16 logical pixels; 15 cut
/// the descenders of the third line at 150 %).
pub const LINE: i32 = 16;

struct Builder {
    page: Page,
    y: i32,
    label_id: u16,
    items: Vec<Item>,
}

impl Builder {
    fn add(&mut self, id: u16, kind: Kind, text: &str, rect: [i32; 4]) {
        self.items.push(Item { id, page: self.page, kind, text: text.to_string(), rect });
    }

    fn label(&mut self, text: &str, rect: [i32; 4]) {
        let id = self.label_id;
        self.label_id += 1;
        self.add(id, Kind::Label, text, rect);
    }

    fn page(&mut self, page: Page) {
        self.page = page;
        self.y = TOP;
    }

    /// Label, then a control of `kind` `w` wide (the rest of the row when 0).
    fn row(&mut self, label: &str, id: u16, kind: Kind, w: i32) {
        let h = if kind == Kind::Slider { 26 } else { 23 };
        self.label(label, [LEFT, self.y + 4, LABEL_W - 8, LINE + 1]);
        self.add(id, kind, "", [CTRL_X, self.y, if w == 0 { CTRL_W } else { w }, h]);
        self.y += h + 7;
    }

    fn slider(&mut self, label: &str, id: u16, value_id: u16) {
        self.label(label, [LEFT, self.y + 5, LABEL_W - 8, LINE + 1]);
        self.add(id, Kind::Slider, "", [CTRL_X, self.y, CTRL_W - 96, 26]);
        self.add(value_id, Kind::Value, "", [RIGHT - 88, self.y + 5, 88, LINE + 1]);
        self.y += 33;
    }

    fn check(&mut self, id: u16, text: &str) {
        self.add(id, Kind::Check, text, [LEFT, self.y, RIGHT - LEFT, 20]);
        self.y += 26;
    }

    /// Buttons in a row from `x`, each `w` wide.
    fn buttons(&mut self, x: i32, buttons: &[(u16, &str, i32)]) {
        let mut x = x;
        for &(id, text, w) in buttons {
            self.add(id, Kind::Button, text, [x, self.y, w, 25]);
            x += w + 8;
        }
        self.y += 33;
    }

    /// Text of `lines` lines from `x` to the right margin.
    fn text(&mut self, id: u16, x: i32, lines: i32) {
        self.add(id, Kind::Text, "", [x, self.y, RIGHT - x, lines * LINE + 2]);
        self.y += lines * LINE + 10;
    }

    fn gap(&mut self, h: i32) {
        self.y += h;
    }
}

/// Every control of the window except the tab control, page by page, in tab order.
pub fn layout() -> Vec<Item> {
    use ids::*;
    let mut b = Builder { page: Page::Camera, y: TOP, label_id: FIRST_LABEL, items: Vec::new() };

    b.page(Page::Camera);
    b.row("&Camera:", CAMERA, Kind::Combo, 0);
    b.text(CAMERA_IN_USE, CTRL_X, 2);
    b.buttons(CTRL_X, &[(CAMERA_TEST, "&Test camera", 120)]);
    b.text(CAMERA_TEST_RESULT, CTRL_X, 4);
    b.text(CAMERA_NOTE, LEFT, 3);

    b.page(Page::Display);
    b.row("&Monitor:", MONITOR, Kind::Combo, 0);
    b.slider("&Opacity:", OPACITY, OPACITY_VALUE);
    b.row("Colour m&ap:", COLORMAP, Kind::Combo, 200);
    b.slider("How long heat &lingers:", DECAY, DECAY_VALUE);
    b.slider("&Fade unsure spots:", DIMMING, DIMMING_VALUE);
    b.slider("&Spot size:", BLOB, BLOB_VALUE);
    b.check(RING, "Show the &gaze ring");
    b.check(HEATMAP_ON, "Show the &heatmap (overlay on)");
    b.check(PREVIEW_ON, "Show the camera &preview");
    b.text(DISPLAY_NOTE, LEFT, 3);

    b.page(Page::Tracking);
    b.row("&Tracker:", TRACKER, Kind::Combo, 320);
    b.text(TRACKER_IN_USE, CTRL_X, 3);
    b.slider("&Smoothing:", SMOOTHING, SMOOTHING_VALUE);
    b.slider("Hide &unsure estimates:", CONFIDENCE, CONFIDENCE_VALUE);
    b.row("When I &move my head:", POSTURE, Kind::Combo, 320);
    b.text(TRACKING_NOTE, LEFT, 6);

    b.page(Page::Calibration);
    b.text(CAL_INTRO, LEFT, 3);
    b.text(CAL_STATE, LEFT, 3);
    b.buttons(LEFT, &[(CAL_START, "&Calibrate", 150), (CAL_RECENTER, "&Quick re-centre", 150), (CAL_RESET, "&Reset calibration…", 150)]);
    b.row("&Dots per calibration:", CAL_POINTS, Kind::Combo, 120);
    b.slider("&Head-movement step:", CAL_HEAD, CAL_HEAD_VALUE);
    b.gap(4);
    b.text(CAL_GUIDANCE, LEFT, 5);
    // The reset question, shown only after "Reset calibration…".
    b.text(CAL_CONFIRM_TEXT, LEFT, 2);
    b.buttons(LEFT, &[(CAL_CONFIRM_YES, "&Yes, forget it", 150), (CAL_CONFIRM_NO, "&Keep it", 150)]);

    b.page(Page::Iphone);
    b.check(PHONE_ON, "&Use an iPhone for gaze (listens on the local network only while this is on)");
    let y = b.y;
    b.label("Gaze &source:", [LEFT, y + 4, LABEL_W - 8, LINE + 1]);
    b.add(PHONE_SOURCE, Kind::Combo, "", [CTRL_X, y, 220, 23]);
    b.label("&Port (UDP):", [CTRL_X + 236, y + 4, 86, LINE + 1]);
    b.add(PHONE_PORT, Kind::NumberEdit, "", [CTRL_X + 326, y, 80, 23]);
    b.y += 30;
    b.text(PHONE_STATUS, LEFT, 4);
    b.buttons(LEFT, &[(PHONE_SHOW, "Show pairing &code…", 170), (PHONE_HIDE, "&Hide code", 110), (PHONE_UNPAIR, "U&npair", 110)]);
    // The code: hidden until asked for; the picture is redrawn at each DPI.
    b.add(PHONE_QR, Kind::Image, "", [LEFT, b.y, QR_SIDE, QR_SIDE]);
    b.add(PHONE_CODE, Kind::Text, "", [LEFT + QR_SIDE + 12, b.y, RIGHT - LEFT - QR_SIDE - 12, QR_SIDE]);
    b.y += QR_SIDE + 6;
    b.text(PHONE_NOTE, LEFT, 5);

    b.page(Page::Hotkeys);
    for (i, (_, label)) in crate::settings_model::HOTKEYS.iter().enumerate() {
        let y = b.y;
        b.label(&format!("{label}:"), [LEFT, y + 4, LABEL_W - 8, LINE + 1]);
        b.add(HOTKEY[i], Kind::Hotkey, "", [CTRL_X, y, 180, 23]);
        b.add(HOTKEY_DEFAULT[i], Kind::Button, "Default", [CTRL_X + 188, y - 1, 76, 25]);
        // A problem with the combination, on its own line under the box.
        b.add(HOTKEY_STATUS[i], Kind::Text, "", [CTRL_X, y + 27, RIGHT - CTRL_X, LINE + 1]);
        b.y += 52;
    }
    b.text(HOTKEY_NOTE, LEFT, 5);

    b.page(Page::Recording);
    b.row("&Recording:", REC_MODE, Kind::Combo, 0);
    // The folder as text, shortened in the middle when long ("C:\Users\…\December 2026").
    b.label("Folder:", [LEFT, b.y + 4, LABEL_W - 8, LINE + 1]);
    b.add(REC_FOLDER, Kind::Path, "", [CTRL_X, b.y + 4, CTRL_W, LINE + 1]);
    b.y += 27;
    b.buttons(CTRL_X, &[(REC_BROWSE, "&Browse…", 110), (REC_OPEN, "&Open folder", 110)]);
    b.row("Size &cap (MB):", REC_CAP, Kind::NumberEdit, 100);
    b.text(REC_STATUS, CTRL_X, 2);
    b.text(REC_PRIVACY, LEFT, 5);

    b.page(Page::Demo);
    b.check(DEMO, "&Demo mode: the gaze follows the mouse (no camera)");
    b.text(DEMO_NOTE, LEFT, 4);

    b.page(Page::Advanced);
    b.add(ADV_LIST, Kind::List, "", [LEFT, b.y, RIGHT - LEFT, 226]);
    b.y += 232;
    b.text(ADV_HELP, LEFT, 4);
    let y = b.y;
    b.label("&Value:", [LEFT, y + 4, 60, LINE + 1]);
    b.add(ADV_VALUE, Kind::Edit, "", [LEFT + 64, y, 250, 23]);
    b.add(ADV_SET, Kind::Button, "&Set", [LEFT + 322, y - 1, 80, 25]);
    b.add(ADV_RESET, Kind::Button, "Reset to &default", [LEFT + 410, y - 1, RIGHT - LEFT - 410, 25]);
    b.y += 31;
    b.text(ADV_STATUS, LEFT, 2);

    b.page(Page::About);
    b.text(ABOUT_TEXT, LEFT, 9);
    b.buttons(LEFT, &[(ABOUT_LOG, "Open &log folder", 150), (ABOUT_CONFIG, "Open &config folder", 150)]);
    b.items
}

/// `rect` (logical) at `dpi`.
pub fn scale(rect: [i32; 4], dpi: u32) -> [i32; 4] {
    let s = |v: i32| (i64::from(v) * i64::from(dpi) / 96) as i32;
    [s(rect[0]), s(rect[1]), s(rect[2]), s(rect[3])]
}

/// The mnemonic letter of a label (`&x`, `&&` is a literal `&`), lower case.
pub fn mnemonic(text: &str) -> Option<char> {
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '&' {
            match chars.next() {
                Some('&') => {}
                Some(m) => return Some(m.to_ascii_lowercase()),
                None => return None,
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    fn overlaps(a: [i32; 4], b: [i32; 4]) -> bool {
        a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]
    }

    #[test]
    fn ids_are_unique_and_known() {
        let items = layout();
        let mut seen = HashSet::new();
        for i in &items {
            assert!(seen.insert(i.id), "duplicate id {}", i.id);
            assert_ne!(i.id, ids::TABS);
            // Fixed ids for everything the app talks to; labels only from FIRST_LABEL.
            assert_eq!(i.kind == Kind::Label, i.id >= ids::FIRST_LABEL, "{i:?}");
        }
        for p in Page::ALL {
            assert!(items.iter().any(|i| i.page == p && i.kind.tab_stop()), "{p:?} has nothing to tab to");
            assert_eq!(Page::ALL[p.index()], p);
        }
    }

    #[test]
    fn nothing_overlaps_and_everything_fits_at_any_scale() {
        let items = layout();
        for dpi in [96, 120, 144, 168, 192, 288] {
            let client = scale([0, 0, CLIENT[0], CLIENT[1]], dpi);
            let page_bottom = PAGE_BOTTOM * dpi as i32 / 96;
            for p in Page::ALL {
                let on: Vec<&Item> = items.iter().filter(|i| i.page == p).collect();
                for (n, a) in on.iter().enumerate() {
                    let r = scale(a.rect, dpi);
                    assert!(r[2] > 0 && r[3] > 0, "{a:?}");
                    assert!(r[0] >= 0 && r[1] >= 0 && r[0] + r[2] <= client[2] && r[1] + r[3] <= page_bottom, "{a:?} at {dpi} dpi leaves the page");
                    for b in &on[n + 1..] {
                        assert!(!overlaps(r, scale(b.rect, dpi)), "{a:?} overlaps {b:?} at {dpi} dpi");
                    }
                }
            }
        }
    }

    #[test]
    fn one_mnemonic_per_letter_on_each_page() {
        let items = layout();
        for p in Page::ALL {
            let mut seen: HashMap<char, &str> = HashMap::new();
            for i in items.iter().filter(|i| i.page == p && matches!(i.kind, Kind::Label | Kind::Button | Kind::Check)) {
                if let Some(m) = mnemonic(&i.text) {
                    assert!(seen.insert(m, &i.text).is_none(), "{p:?}: '{m}' in {:?} and {:?}", seen[&m], i.text);
                }
            }
        }
        assert_eq!((mnemonic("&Opacity:"), mnemonic("Colour m&ap"), mnemonic("A && B"), mnemonic("x&")), (Some('o'), Some('a'), None, None));
    }

    #[test]
    fn every_label_with_a_mnemonic_is_followed_by_a_control() {
        let items = layout();
        for (n, i) in items.iter().enumerate() {
            if i.kind == Kind::Label && mnemonic(&i.text).is_some() {
                let next = items.get(n + 1).unwrap_or_else(|| panic!("{i:?} is last"));
                assert!(next.page == i.page && next.kind.tab_stop(), "{i:?} is followed by {next:?}");
            }
        }
    }
}
