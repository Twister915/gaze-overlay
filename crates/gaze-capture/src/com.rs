//! RAII guards for COM apartments, the MTA usage cookie and Media Foundation startup.

use std::marker::PhantomData;

use tracing::{debug, warn};
use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
use windows::Win32::Media::MediaFoundation::{MF_VERSION, MFSTARTUP_NOSOCKET, MFShutdown, MFStartup};
use windows::Win32::System::Com::{
    CO_MTA_USAGE_COOKIE, COINIT_MULTITHREADED, CoDecrementMTAUsage, CoIncrementMTAUsage, CoInitializeEx,
    CoUninitialize,
};

use crate::error::{CaptureError, win_err};

/// Per-thread `CoInitializeEx(COINIT_MULTITHREADED)` guard. `!Send`: it must be dropped on the
/// thread that created it, because `CoUninitialize` is per-thread.
///
/// If the thread already belongs to a single-threaded apartment (`RPC_E_CHANGED_MODE`), the
/// guard does not own an initialisation and does nothing on drop; the caller keeps using COM in
/// that STA. That is safe for what this crate does on a caller's thread (synchronous device
/// enumeration whose objects are released before returning) because Media Foundation objects
/// are free-threaded and nothing is marshalled.
pub(crate) struct ComApartment {
    owns: bool,
    _not_send: PhantomData<*const ()>,
}

impl ComApartment {
    pub(crate) fn init_mta() -> Result<Self, CaptureError> {
        // SAFETY: plain COM initialisation of the current thread; balanced in Drop when it succeeds.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr.is_ok() {
            // S_OK or S_FALSE (already MTA): both must be balanced by CoUninitialize.
            Ok(Self { owns: true, _not_send: PhantomData })
        } else if hr == RPC_E_CHANGED_MODE {
            debug!("thread is already in a single-threaded COM apartment; using it as is");
            Ok(Self { owns: false, _not_send: PhantomData })
        } else {
            Err(win_err("CoInitializeEx")(windows::core::Error::from_hresult(hr)))
        }
    }
}

impl Drop for ComApartment {
    fn drop(&mut self) {
        if self.owns {
            // SAFETY: balances the successful CoInitializeEx made on this same thread (guard is !Send).
            unsafe { CoUninitialize() };
        }
    }
}

/// `CoIncrementMTAUsage` guard: keeps the process MTA alive so that threads which never called
/// `CoInitializeEx` can still use free-threaded / agile COM objects (they run in the implicit
/// MTA). Not tied to a thread, so it is `Send + Sync`.
pub(crate) struct MtaUsage(CO_MTA_USAGE_COOKIE);

// SAFETY: the cookie is an opaque token; CoDecrementMTAUsage may be called from any thread.
unsafe impl Send for MtaUsage {}
// SAFETY: the guard exposes no operations through `&self`.
unsafe impl Sync for MtaUsage {}

impl MtaUsage {
    pub(crate) fn acquire() -> Result<Self, CaptureError> {
        // SAFETY: no preconditions; the returned cookie is released exactly once in Drop.
        let cookie = unsafe { CoIncrementMTAUsage() }.map_err(win_err("CoIncrementMTAUsage"))?;
        Ok(Self(cookie))
    }
}

impl Drop for MtaUsage {
    fn drop(&mut self) {
        // SAFETY: the cookie came from CoIncrementMTAUsage and is released once.
        if let Err(e) = unsafe { CoDecrementMTAUsage(self.0) } {
            warn!("CoDecrementMTAUsage failed: {e}");
        }
    }
}

/// `MFStartup` / `MFShutdown` guard. Media Foundation reference-counts these process-wide, so
/// several guards (on any threads) may coexist.
pub(crate) struct MfRuntime(());

impl MfRuntime {
    pub(crate) fn start() -> Result<Self, CaptureError> {
        // SAFETY: requires COM initialised on this thread (callers hold a ComApartment);
        // balanced by MFShutdown in Drop.
        unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET) }.map_err(win_err("MFStartup"))?;
        Ok(Self(()))
    }
}

impl Drop for MfRuntime {
    fn drop(&mut self) {
        // SAFETY: balances the successful MFStartup above.
        if let Err(e) = unsafe { MFShutdown() } {
            warn!("MFShutdown failed: {e}");
        }
    }
}
