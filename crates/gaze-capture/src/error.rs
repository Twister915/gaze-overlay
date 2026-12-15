//! Error types and the deliberate HRESULT -> [`CaptureError`] mapping.

use std::time::Duration;

use windows::Win32::Foundation::{
    E_ACCESSDENIED, ERROR_ACCESS_DENIED, ERROR_BUSY, ERROR_DEV_NOT_EXIST, ERROR_DEVICE_IN_USE,
    ERROR_DEVICE_NOT_CONNECTED, ERROR_DEVICE_REMOVED, ERROR_FILE_NOT_FOUND, ERROR_GEN_FAILURE,
    ERROR_NO_SUCH_DEVICE, ERROR_NOT_READY, ERROR_SEM_TIMEOUT, ERROR_SHARING_VIOLATION,
    ERROR_TIMEOUT, WAIT_TIMEOUT,
};
use windows::Win32::Media::MediaFoundation::{
    MF_E_END_OF_STREAM, MF_E_HW_MFT_FAILED_START_STREAMING, MF_E_INVALIDMEDIATYPE,
    MF_E_NO_CAPTURE_DEVICES_AVAILABLE, MF_E_NO_MORE_TYPES, MF_E_SHUTDOWN,
    MF_E_TOPO_CODEC_NOT_FOUND, MF_E_UNSUPPORTED_CAPTURE_DEVICE_PRESENT,
    MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED, MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED,
};
use windows::core::HRESULT;

/// Where Windows 11 keeps the switches that make Media Foundation return `E_ACCESSDENIED`.
pub const CAMERA_PRIVACY_SETTING: &str = "Settings > Privacy & security > Camera: turn on \
     \"Camera access\" and \"Let desktop apps access your camera\" (also check for a hardware \
     camera privacy shutter / camera-off key and that the camera is enabled in Device Manager)";

/// Errors from the pure pixel-format conversion functions in [`crate::convert`].
///
/// These are returned instead of panicking or reading out of bounds when a buffer, stride or
/// size does not describe a valid image.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConvertError {
    /// Width or height is zero, or the byte size of a row overflows `usize`.
    #[error("invalid image dimensions {width}x{height}")]
    InvalidDimensions {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
    },
    /// `|stride|` is smaller than the number of bytes one row of pixels occupies.
    #[error("row stride {stride} is smaller than the {row_bytes} bytes one row needs")]
    InvalidStride {
        /// The signed stride that was given.
        stride: isize,
        /// Bytes one row of pixels occupies in this format.
        row_bytes: usize,
    },
    /// The layout places a row before the start of the buffer (bad offset for a negative stride).
    #[error("row layout (offset {offset}, stride {stride}) starts before the buffer")]
    InvalidOffset {
        /// Byte offset of the top row.
        offset: usize,
        /// The signed stride that was given.
        stride: isize,
    },
    /// The buffer ends before the last byte the layout says it contains.
    #[error("buffer too small: need {needed} bytes, got {actual}")]
    BufferTooSmall {
        /// Bytes required by the layout.
        needed: usize,
        /// Bytes actually available.
        actual: usize,
    },
}

/// Errors produced by gaze-capture.
///
/// The variants are chosen so the integrator can react without parsing messages:
/// [`CaptureError::is_retryable`] tells whether re-opening the camera after a pause (e.g. every
/// 2 s) can reasonably succeed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CaptureError {
    /// Media Foundation enumerated no video capture devices.
    #[error("no camera found: Windows reports no video capture devices")]
    NoCamera,

    /// Cameras exist, but none matches the requested name / index / id.
    #[error("no camera matches {requested}; available cameras: {available:?}")]
    DeviceNotFound {
        /// Human-readable description of the request.
        requested: String,
        /// Friendly names of the cameras that do exist, in enumeration order.
        available: Vec<String>,
    },

    /// Windows denied camera access (privacy settings, policy, or a privacy shutter).
    #[error("camera access denied by Windows (HRESULT {hresult:#010x}). Fix: {}", CAMERA_PRIVACY_SETTING)]
    AccessDenied {
        /// The HRESULT that was returned.
        hresult: u32,
    },

    /// The camera is held by another application in a way that prevents us from streaming
    /// (exclusive use, or the requested format conflicts with the format another app is using).
    #[error("camera is in use by another application or cannot be shared ({context}, HRESULT {hresult:#010x}: {message})")]
    DeviceInUse {
        /// What we were doing.
        context: &'static str,
        /// The HRESULT that was returned.
        hresult: u32,
        /// System message for the HRESULT.
        message: String,
    },

    /// The camera disappeared or stopped streaming (unplugged, driver reset, end of stream,
    /// preempted). Re-open it to retry.
    #[error("camera lost ({context}): {message}")]
    DeviceLost {
        /// What we were doing.
        context: &'static str,
        /// The HRESULT, if one was available.
        hresult: Option<u32>,
        /// Description.
        message: String,
    },

    /// The camera offers no format this crate can obtain luminance from, or a conversion failed
    /// repeatedly.
    #[error("unsupported camera format: {0}")]
    UnsupportedFormat(String),

    /// An operation did not finish in time.
    #[error("timed out after {after:?} waiting for {what}")]
    Timeout {
        /// What we were waiting for.
        what: &'static str,
        /// How long we waited.
        after: Duration,
    },

    /// The capture was stopped (camera dropped or [`crate::StopHandle::stop`] called).
    #[error("capture stopped")]
    Stopped,

    /// `Windows.Media.FaceAnalysis.FaceDetector` is not available on this system.
    #[error("face detection is not supported on this system: {0}")]
    FaceDetectionUnsupported(String),

    /// A pixel-format conversion failed.
    #[error(transparent)]
    Convert(#[from] ConvertError),

    /// Any other Windows error, with the operation that failed.
    #[error("{context}: Windows error {hresult:#010x}: {message}")]
    Windows {
        /// What we were doing.
        context: &'static str,
        /// The HRESULT, as unsigned hex-friendly value.
        hresult: u32,
        /// System message for the HRESULT.
        message: String,
    },

    /// Internal failure that is not a Windows error (e.g. thread spawn failed).
    #[error("internal error: {0}")]
    Internal(String),
}

impl CaptureError {
    /// `true` if opening the camera again after a short pause (≈2 s) may succeed: the device was
    /// lost, is busy, timed out, or is not plugged in yet.
    ///
    /// Not retryable: access denied (needs the user to change a setting), unsupported format,
    /// no matching device name/index, face detection unsupported, explicit stop.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            CaptureError::NoCamera
                | CaptureError::DeviceInUse { .. }
                | CaptureError::DeviceLost { .. }
                | CaptureError::Timeout { .. }
        )
    }

    /// The HRESULT behind this error, if there was one.
    pub fn hresult(&self) -> Option<u32> {
        match self {
            CaptureError::AccessDenied { hresult }
            | CaptureError::DeviceInUse { hresult, .. }
            | CaptureError::Windows { hresult, .. } => Some(*hresult),
            CaptureError::DeviceLost { hresult, .. } => *hresult,
            _ => None,
        }
    }
}

const fn win32(e: u32) -> HRESULT {
    HRESULT::from_win32(e)
}

/// HRESULTs meaning "another app holds the camera / it cannot be shared in this format".
const IN_USE: &[HRESULT] = &[
    win32(ERROR_SHARING_VIOLATION.0),
    win32(ERROR_DEVICE_IN_USE.0),
    win32(ERROR_BUSY.0),
    // Classic MF failure when the device cannot start streaming because it is busy.
    MF_E_HW_MFT_FAILED_START_STREAMING,
    // Another application took exclusive control while we were streaming.
    MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED,
];

/// HRESULTs meaning "the device went away or stopped".
const LOST: &[HRESULT] = &[
    MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED,
    MF_E_SHUTDOWN,
    MF_E_END_OF_STREAM,
    win32(ERROR_DEVICE_NOT_CONNECTED.0),
    win32(ERROR_DEVICE_REMOVED.0),
    win32(ERROR_DEV_NOT_EXIST.0),
    win32(ERROR_NO_SUCH_DEVICE.0),
    win32(ERROR_GEN_FAILURE.0),
    win32(ERROR_NOT_READY.0),
    // A stale symbolic link (device unplugged between enumeration and activation).
    win32(ERROR_FILE_NOT_FOUND.0),
];

const DENIED: &[HRESULT] = &[E_ACCESSDENIED, win32(ERROR_ACCESS_DENIED.0)];

const UNSUPPORTED: &[HRESULT] = &[
    MF_E_INVALIDMEDIATYPE,
    MF_E_TOPO_CODEC_NOT_FOUND,
    MF_E_NO_MORE_TYPES,
    MF_E_UNSUPPORTED_CAPTURE_DEVICE_PRESENT,
];

const TIMEOUT: &[HRESULT] = &[
    win32(ERROR_TIMEOUT.0),
    win32(WAIT_TIMEOUT.0),
    win32(ERROR_SEM_TIMEOUT.0),
];

/// Maps an HRESULT to a [`CaptureError`] (pure; unit-tested).
pub(crate) fn error_from_hresult(hr: HRESULT, context: &'static str, message: String) -> CaptureError {
    let hresult = hr.0 as u32;
    if DENIED.contains(&hr) {
        CaptureError::AccessDenied { hresult }
    } else if IN_USE.contains(&hr) {
        CaptureError::DeviceInUse { context, hresult, message }
    } else if LOST.contains(&hr) {
        CaptureError::DeviceLost { context, hresult: Some(hresult), message }
    } else if UNSUPPORTED.contains(&hr) {
        CaptureError::UnsupportedFormat(format!("{context}: {message} (HRESULT {hresult:#010x})"))
    } else if TIMEOUT.contains(&hr) {
        CaptureError::Timeout { what: context, after: Duration::ZERO }
    } else if hr == MF_E_NO_CAPTURE_DEVICES_AVAILABLE {
        CaptureError::NoCamera
    } else {
        CaptureError::Windows { context, hresult, message }
    }
}

/// Converts a `windows` error into a [`CaptureError`], recording what we were doing.
pub(crate) fn win_err(context: &'static str) -> impl FnOnce(windows::core::Error) -> CaptureError {
    move |e| error_from_hresult(e.code(), context, e.message())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(hr: u32) -> CaptureError {
        error_from_hresult(HRESULT(hr as i32), "test", String::from("msg"))
    }

    #[test]
    fn access_denied_variants() {
        assert_eq!(map(0x8007_0005), CaptureError::AccessDenied { hresult: 0x8007_0005 });
        assert!(!map(0x8007_0005).is_retryable());
        assert!(map(0x8007_0005).to_string().contains("Let desktop apps access your camera"));
    }

    #[test]
    fn in_use_variants() {
        // ERROR_SHARING_VIOLATION, ERROR_DEVICE_IN_USE, ERROR_BUSY,
        // MF_E_HW_MFT_FAILED_START_STREAMING, MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED.
        for hr in [0x8007_0020, 0x8007_0964, 0x8007_00AA, 0xC00D_3704, 0xC00D_3EA3] {
            let e = map(hr);
            assert!(matches!(e, CaptureError::DeviceInUse { hresult, .. } if hresult == hr), "{hr:#x} -> {e:?}");
            assert!(e.is_retryable());
        }
    }

    #[test]
    fn lost_variants() {
        // MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED, MF_E_SHUTDOWN, MF_E_END_OF_STREAM,
        // ERROR_DEVICE_NOT_CONNECTED, ERROR_DEVICE_REMOVED, ERROR_GEN_FAILURE, ERROR_FILE_NOT_FOUND.
        for hr in [0xC00D_3EA2, 0xC00D_3E85, 0xC00D_3E84, 0x8007_048F, 0x8007_0651, 0x8007_001F, 0x8007_0002] {
            let e = map(hr);
            assert!(matches!(e, CaptureError::DeviceLost { hresult: Some(h), .. } if h == hr), "{hr:#x} -> {e:?}");
            assert!(e.is_retryable());
            assert_eq!(e.hresult(), Some(hr));
        }
    }

    #[test]
    fn unsupported_timeout_nocamera_other() {
        assert!(matches!(map(0xC00D_36B4), CaptureError::UnsupportedFormat(_)));
        assert!(matches!(map(0xC00D_5212), CaptureError::UnsupportedFormat(_)));
        assert!(matches!(map(0x8007_05B4), CaptureError::Timeout { .. }));
        assert!(matches!(map(0x8007_0102), CaptureError::Timeout { .. }));
        assert_eq!(map(0xC00D_ABE0), CaptureError::NoCamera);
        let e = map(0x8000_4005); // E_FAIL
        assert!(matches!(e, CaptureError::Windows { hresult: 0x8000_4005, .. }));
        assert!(!e.is_retryable());
        assert!(e.to_string().contains("0x80004005"), "{e}");
    }

    #[test]
    fn constants_match_documented_values() {
        // Guards against typos in the windows-crate constant names used above.
        assert_eq!(E_ACCESSDENIED.0 as u32, 0x8007_0005);
        assert_eq!(MF_E_HW_MFT_FAILED_START_STREAMING.0 as u32, 0xC00D_3704);
        assert_eq!(MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED.0 as u32, 0xC00D_3EA2);
        assert_eq!(MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED.0 as u32, 0xC00D_3EA3);
        assert_eq!(win32(ERROR_SHARING_VIOLATION.0).0 as u32, 0x8007_0020);
    }
}
