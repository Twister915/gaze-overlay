//! Frame pacing: a high-resolution waitable timer combined with the message queue, so the loop
//! sleeps until either a message arrives or the next frame is due. Never busy-waits.

use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE, SetWaitableTimer, TIMER_ALL_ACCESS,
};
use windows::Win32::UI::WindowsAndMessaging::{MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, QS_ALLINPUT};
use windows::core::PCWSTR;

/// A waitable timer (high resolution when available, ~1 ms instead of ~15.6 ms).
#[derive(Debug)]
pub struct WaitTimer {
    handle: HANDLE,
}

impl WaitTimer {
    /// Creates the timer; falls back to a normal-resolution timer on older Windows.
    pub fn new() -> windows::core::Result<Self> {
        // SAFETY: creating an unnamed timer object we own.
        let handle = unsafe {
            CreateWaitableTimerExW(None, PCWSTR::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0)
                .or_else(|_| CreateWaitableTimerExW(None, PCWSTR::null(), 0, TIMER_ALL_ACCESS.0))
        }?;
        Ok(Self { handle })
    }

    fn arm(&self, after: Duration) -> bool {
        // Negative = relative, in 100 ns units. At least 100 µs so it never fires "in the past".
        let ticks = (after.as_nanos() / 100).clamp(1_000, i64::MAX as u128) as i64;
        let due = -ticks;
        // SAFETY: valid timer handle; no completion routine.
        unsafe { SetWaitableTimer(self.handle, &due, 0, None, None, false) }.is_ok()
    }
}

impl Drop for WaitTimer {
    fn drop(&mut self) {
        // SAFETY: closing our own handle.
        let _ = unsafe { CloseHandle(self.handle) };
    }
}

/// Sleeps until a message is available or `timeout` elapses (`None` = only messages).
pub fn wait(timer: Option<&WaitTimer>, timeout: Option<Duration>) {
    // SAFETY: waits on our own timer handle and/or the thread's message queue.
    unsafe {
        match (timeout, timer) {
            (None, _) => {
                MsgWaitForMultipleObjectsEx(None, INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            }
            (Some(d), Some(t)) if t.arm(d) => {
                // Safety-net timeout in case the timer misbehaves: never sleep much past `d`.
                let ms = (d.as_millis() as u64 + 20).min(u64::from(u32::MAX - 1)) as u32;
                MsgWaitForMultipleObjectsEx(Some(&[t.handle]), ms, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            }
            (Some(d), _) => {
                let ms = d.as_millis().clamp(1, u128::from(u32::MAX - 1)) as u32;
                MsgWaitForMultipleObjectsEx(None, ms, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            }
        }
    }
}
