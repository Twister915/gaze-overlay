//! Global hotkeys via `RegisterHotKey`. Everything registered is unregistered on drop.

use windows::Win32::Foundation::HWND;
use windows::Win32::UI::Input::KeyboardAndMouse::{HOT_KEY_MODIFIERS, MOD_NOREPEAT, RegisterHotKey, UnregisterHotKey};

use crate::hotkey::Hotkey;

/// Hotkey ids (the `wParam` of `WM_HOTKEY`).
pub mod ids {
    /// Start/cancel calibration.
    pub const CALIBRATE: i32 = 1;
    /// Toggle heatmap.
    pub const TOGGLE_HEATMAP: i32 = 2;
    /// Toggle camera preview.
    pub const TOGGLE_PREVIEW: i32 = 3;
    /// Quit.
    pub const QUIT: i32 = 4;
    /// Quick re-centre.
    pub const RECENTER: i32 = 5;
    /// Esc, only while calibrating.
    pub const CANCEL: i32 = 10;
}

/// Owns registered hotkeys for one window.
#[derive(Debug)]
pub struct HotkeyRegistry {
    hwnd: HWND,
    registered: Vec<i32>,
}

impl HotkeyRegistry {
    /// Registry for hotkeys delivered to `hwnd`.
    pub fn new(hwnd: HWND) -> Self {
        Self { hwnd, registered: Vec::new() }
    }

    /// Registers `hotkey` under `id`. Fails (with the OS message) if another app owns it.
    pub fn register(&mut self, id: i32, hotkey: Hotkey) -> Result<(), String> {
        self.unregister(id);
        let mods = HOT_KEY_MODIFIERS(hotkey.modifiers.0 | MOD_NOREPEAT.0);
        // SAFETY: valid window owned by this thread; the id is unique within it.
        match unsafe { RegisterHotKey(Some(self.hwnd), id, mods, hotkey.vk) } {
            Ok(()) => {
                self.registered.push(id);
                Ok(())
            }
            Err(e) => Err(e.message()),
        }
    }

    /// Unregisters `id` if registered.
    pub fn unregister(&mut self, id: i32) {
        if let Some(pos) = self.registered.iter().position(|&r| r == id) {
            self.registered.swap_remove(pos);
            // SAFETY: unregistering a hotkey we registered on this window.
            let _ = unsafe { UnregisterHotKey(Some(self.hwnd), id) };
        }
    }

    /// True if `id` is currently registered.
    pub fn is_registered(&self, id: i32) -> bool {
        self.registered.contains(&id)
    }
}

impl Drop for HotkeyRegistry {
    fn drop(&mut self) {
        for id in std::mem::take(&mut self.registered) {
            // SAFETY: as in `unregister`.
            let _ = unsafe { UnregisterHotKey(Some(self.hwnd), id) };
        }
    }
}
