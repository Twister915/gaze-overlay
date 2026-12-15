//! Single-instance guard using a named mutex in the session namespace.

use windows::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE};
use windows::Win32::System::Threading::CreateMutexW;
use windows::core::w;

/// Held for the process lifetime; releasing it lets another instance start.
#[derive(Debug)]
pub struct SingleInstance(HANDLE);

impl SingleInstance {
    /// `Ok(Some)` if we are the only instance, `Ok(None)` if another one is running.
    pub fn acquire() -> windows::core::Result<Option<Self>> {
        // SAFETY: creating/opening a named mutex; GetLastError is read immediately after.
        unsafe {
            let h = CreateMutexW(None, false, w!("Local\\gaze-overlay.single-instance.v1"))?;
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = CloseHandle(h);
                return Ok(None);
            }
            Ok(Some(Self(h)))
        }
    }
}

impl Drop for SingleInstance {
    fn drop(&mut self) {
        // SAFETY: closing the handle we own.
        let _ = unsafe { CloseHandle(self.0) };
    }
}
