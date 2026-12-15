//! Hotkey strings such as `"Ctrl+Alt+C"`: parsing, formatting and the Win32 virtual-key table.
//!
//! This module is pure (no Win32 calls) so it can be unit-tested; registration lives in
//! [`crate::platform::hotkeys`]. Modifier bit values equal the Win32 `MOD_*` constants and key
//! codes equal Win32 virtual-key codes, so a [`Hotkey`] can be passed straight to
//! `RegisterHotKey`.

use std::fmt;
use std::str::FromStr;

/// Modifier set; bit values match Win32 `MOD_ALT`/`MOD_CONTROL`/`MOD_SHIFT`/`MOD_WIN`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Modifiers(pub u32);

impl Modifiers {
    /// No modifiers.
    pub const NONE: Self = Self(0);
    /// Alt (`MOD_ALT`).
    pub const ALT: Self = Self(0x1);
    /// Ctrl (`MOD_CONTROL`).
    pub const CTRL: Self = Self(0x2);
    /// Shift (`MOD_SHIFT`).
    pub const SHIFT: Self = Self(0x4);
    /// Windows key (`MOD_WIN`).
    pub const WIN: Self = Self(0x8);

    /// True if every bit of `other` is set in `self`.
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// True if no modifier is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for Modifiers {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// A global hotkey: modifiers plus one Win32 virtual-key code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Hotkey {
    /// Modifier keys.
    pub modifiers: Modifiers,
    /// Win32 virtual-key code (`VK_*`).
    pub vk: u32,
}

impl Hotkey {
    /// Builds a hotkey from parts.
    pub const fn new(modifiers: Modifiers, vk: u32) -> Self {
        Self { modifiers, vk }
    }

    /// The bare Escape key (used only while calibrating).
    pub const ESCAPE: Self = Self::new(Modifiers::NONE, 0x1B);
}

/// Why a hotkey string could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HotkeyParseError {
    /// The string was empty or only separators.
    #[error("hotkey is empty")]
    Empty,
    /// A part was not a known modifier or key name.
    #[error("unknown key `{0}`")]
    UnknownKey(String),
    /// A modifier appeared twice.
    #[error("modifier `{0}` given twice")]
    DuplicateModifier(String),
    /// More than one non-modifier key.
    #[error("more than one key (`{0}` and `{1}`); use modifiers plus exactly one key")]
    MultipleKeys(String, String),
    /// Only modifiers, no key.
    #[error("no key given, only modifiers")]
    NoKey,
    /// An empty part such as in `"Ctrl++C"`.
    #[error("empty key name (check the `+` separators)")]
    EmptyPart,
}

impl FromStr for Hotkey {
    type Err = HotkeyParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_hotkey(s)
    }
}

/// Parses strings like `"Ctrl+Alt+C"`, `"ctrl + shift + f9"`, `"Win+Space"`.
///
/// Case-insensitive; parts separated by `+`; surrounding whitespace ignored. Exactly one
/// non-modifier key is required.
pub fn parse_hotkey(s: &str) -> Result<Hotkey, HotkeyParseError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(HotkeyParseError::Empty);
    }
    let mut modifiers = Modifiers::NONE;
    let mut key: Option<(u32, String)> = None;
    for raw in trimmed.split('+') {
        let part = raw.trim();
        if part.is_empty() {
            return Err(HotkeyParseError::EmptyPart);
        }
        if let Some(m) = modifier_from_name(part) {
            if modifiers.contains(m) {
                return Err(HotkeyParseError::DuplicateModifier(part.to_string()));
            }
            modifiers = modifiers | m;
            continue;
        }
        let Some(vk) = key_from_name(part) else {
            return Err(HotkeyParseError::UnknownKey(part.to_string()));
        };
        if let Some((_, prev)) = &key {
            return Err(HotkeyParseError::MultipleKeys(prev.clone(), part.to_string()));
        }
        key = Some((vk, part.to_string()));
    }
    match key {
        Some((vk, _)) => Ok(Hotkey { modifiers, vk }),
        None => Err(HotkeyParseError::NoKey),
    }
}

fn modifier_from_name(name: &str) -> Option<Modifiers> {
    match name.to_ascii_lowercase().as_str() {
        "ctrl" | "control" | "ctl" => Some(Modifiers::CTRL),
        "alt" => Some(Modifiers::ALT),
        "shift" => Some(Modifiers::SHIFT),
        "win" | "windows" | "super" | "meta" => Some(Modifiers::WIN),
        _ => None,
    }
}

/// Named keys (lower-case name, virtual-key code). Letters, digits and F-keys are handled
/// separately in [`key_from_name`].
const NAMED_KEYS: &[(&str, u32)] = &[
    ("esc", 0x1B),
    ("escape", 0x1B),
    ("space", 0x20),
    ("tab", 0x09),
    ("enter", 0x0D),
    ("return", 0x0D),
    ("backspace", 0x08),
    ("insert", 0x2D),
    ("ins", 0x2D),
    ("delete", 0x2E),
    ("del", 0x2E),
    ("home", 0x24),
    ("end", 0x23),
    ("pageup", 0x21),
    ("pgup", 0x21),
    ("pagedown", 0x22),
    ("pgdn", 0x22),
    ("up", 0x26),
    ("down", 0x28),
    ("left", 0x25),
    ("right", 0x27),
    ("pause", 0x13),
    ("scrolllock", 0x91),
    ("printscreen", 0x2C),
    ("numpad0", 0x60),
    ("numpad1", 0x61),
    ("numpad2", 0x62),
    ("numpad3", 0x63),
    ("numpad4", 0x64),
    ("numpad5", 0x65),
    ("numpad6", 0x66),
    ("numpad7", 0x67),
    ("numpad8", 0x68),
    ("numpad9", 0x69),
    ("multiply", 0x6A),
    ("add", 0x6B),
    ("subtract", 0x6D),
    ("decimal", 0x6E),
    ("divide", 0x6F),
];

/// Canonical display names for [`fmt::Display`]; first match wins.
const DISPLAY_NAMES: &[(u32, &str)] = &[
    (0x1B, "Esc"),
    (0x20, "Space"),
    (0x09, "Tab"),
    (0x0D, "Enter"),
    (0x08, "Backspace"),
    (0x2D, "Insert"),
    (0x2E, "Delete"),
    (0x24, "Home"),
    (0x23, "End"),
    (0x21, "PageUp"),
    (0x22, "PageDown"),
    (0x26, "Up"),
    (0x28, "Down"),
    (0x25, "Left"),
    (0x27, "Right"),
    (0x13, "Pause"),
    (0x91, "ScrollLock"),
    (0x2C, "PrintScreen"),
    (0x6A, "Multiply"),
    (0x6B, "Add"),
    (0x6D, "Subtract"),
    (0x6E, "Decimal"),
    (0x6F, "Divide"),
];

/// Maps a key name (case-insensitive) to its virtual-key code.
pub fn key_from_name(name: &str) -> Option<u32> {
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    if bytes.len() == 1 {
        let c = bytes[0];
        if c.is_ascii_lowercase() {
            return Some(u32::from(c.to_ascii_uppercase()));
        }
        if c.is_ascii_digit() {
            return Some(u32::from(c));
        }
    }
    if let Some(n) = lower.strip_prefix('f')
        && let Ok(n) = n.parse::<u32>()
        && (1..=24).contains(&n)
    {
        return Some(0x70 + n - 1);
    }
    NAMED_KEYS
        .iter()
        .find(|(n, _)| *n == lower)
        .map(|&(_, vk)| vk)
}

/// Canonical name for a virtual-key code (inverse of [`key_from_name`]).
pub fn key_name(vk: u32) -> String {
    match vk {
        0x41..=0x5A | 0x30..=0x39 => char::from_u32(vk).map(String::from).unwrap_or_default(),
        0x70..=0x87 => format!("F{}", vk - 0x70 + 1),
        0x60..=0x69 => format!("Numpad{}", vk - 0x60),
        _ => DISPLAY_NAMES
            .iter()
            .find(|&&(code, _)| code == vk)
            .map(|&(_, n)| n.to_string())
            .unwrap_or_else(|| format!("VK{vk:#04X}")),
    }
}

impl fmt::Display for Hotkey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let m = self.modifiers;
        for (bit, name) in [
            (Modifiers::CTRL, "Ctrl"),
            (Modifiers::ALT, "Alt"),
            (Modifiers::SHIFT, "Shift"),
            (Modifiers::WIN, "Win"),
        ] {
            if m.contains(bit) {
                write!(f, "{name}+")?;
            }
        }
        f.write_str(&key_name(self.vk))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_bits_match_win32() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN};
        assert_eq!(Modifiers::ALT.0, MOD_ALT.0);
        assert_eq!(Modifiers::CTRL.0, MOD_CONTROL.0);
        assert_eq!(Modifiers::SHIFT.0, MOD_SHIFT.0);
        assert_eq!(Modifiers::WIN.0, MOD_WIN.0);
    }

    #[test]
    fn vk_codes_match_win32() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{VK_ESCAPE, VK_F1, VK_SPACE};
        assert_eq!(key_from_name("esc"), Some(u32::from(VK_ESCAPE.0)));
        assert_eq!(key_from_name("F1"), Some(u32::from(VK_F1.0)));
        assert_eq!(key_from_name("space"), Some(u32::from(VK_SPACE.0)));
        assert_eq!(Hotkey::ESCAPE.vk, u32::from(VK_ESCAPE.0));
    }

    #[test]
    fn parses_defaults() {
        let h: Hotkey = "Ctrl+Alt+C".parse().unwrap();
        assert_eq!(h.modifiers, Modifiers::CTRL | Modifiers::ALT);
        assert_eq!(h.vk, u32::from(b'C'));
        assert_eq!(h.to_string(), "Ctrl+Alt+C");
        for (s, vk) in [("Ctrl+Alt+H", b'H'), ("Ctrl+Alt+P", b'P'), ("Ctrl+Alt+Q", b'Q')] {
            assert_eq!(parse_hotkey(s).unwrap().vk, u32::from(vk));
        }
    }

    #[test]
    fn case_whitespace_and_aliases() {
        let a = parse_hotkey("  control + SHIFT +  f9 ").unwrap();
        assert_eq!(a.modifiers, Modifiers::CTRL | Modifiers::SHIFT);
        assert_eq!(a.vk, 0x78);
        assert_eq!(a.to_string(), "Ctrl+Shift+F9");
        let b = parse_hotkey("win+space").unwrap();
        assert_eq!(b.to_string(), "Win+Space");
        // Modifier order in the input does not matter; display is canonical.
        assert_eq!(parse_hotkey("Alt+Ctrl+7").unwrap().to_string(), "Ctrl+Alt+7");
        assert_eq!(parse_hotkey("Esc").unwrap(), Hotkey::ESCAPE);
        assert_eq!(parse_hotkey("ctrl+numpad5").unwrap().to_string(), "Ctrl+Numpad5");
        assert_eq!(parse_hotkey("ctrl+F24").unwrap().vk, 0x87);
    }

    #[test]
    fn errors() {
        assert_eq!(parse_hotkey(""), Err(HotkeyParseError::Empty));
        assert_eq!(parse_hotkey("   "), Err(HotkeyParseError::Empty));
        assert_eq!(parse_hotkey("Ctrl+Alt"), Err(HotkeyParseError::NoKey));
        assert_eq!(parse_hotkey("Ctrl++C"), Err(HotkeyParseError::EmptyPart));
        assert_eq!(parse_hotkey("Ctrl+"), Err(HotkeyParseError::EmptyPart));
        assert!(matches!(parse_hotkey("Ctrl+Ctrl+C"), Err(HotkeyParseError::DuplicateModifier(_))));
        assert!(matches!(parse_hotkey("Ctrl+C+D"), Err(HotkeyParseError::MultipleKeys(_, _))));
        assert!(matches!(parse_hotkey("Ctrl+Banana"), Err(HotkeyParseError::UnknownKey(k)) if k == "Banana"));
        assert!(matches!(parse_hotkey("Ctrl+F25"), Err(HotkeyParseError::UnknownKey(_))));
        assert!(matches!(parse_hotkey("Ctrl+F0"), Err(HotkeyParseError::UnknownKey(_))));
    }

    #[test]
    fn display_round_trips() {
        for s in ["Ctrl+Alt+C", "Shift+F12", "Ctrl+Win+PageDown", "Alt+Numpad0", "Ctrl+Shift+Alt+Win+9", "Esc"] {
            let h = parse_hotkey(s).unwrap();
            assert_eq!(parse_hotkey(&h.to_string()).unwrap(), h, "{s}");
        }
    }
}
