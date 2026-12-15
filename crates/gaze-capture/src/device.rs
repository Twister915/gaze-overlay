//! Camera enumeration through Media Foundation (`MFEnumDeviceSources`).

use std::fmt;

use windows::Win32::Media::MediaFoundation::{
    IMFActivate, IMFAttributes, MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
    MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK,
    MFCreateAttributes, MFEnumDeviceSources,
};
use windows::Win32::System::Com::CoTaskMemFree;
use windows::core::GUID;

use crate::com::{ComApartment, MfRuntime};
use crate::error::{CaptureError, win_err};

/// A video capture device as enumerated by Media Foundation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraDevice {
    /// Position in enumeration order (changes when devices are plugged in or out).
    pub index: usize,
    /// Friendly name, e.g. "Logitech BRIO".
    pub name: String,
    /// Device interface symbolic link: a stable id for this camera while it stays plugged into
    /// the same port. Use it with [`DeviceSelector::SymbolicLink`] to reopen the same device.
    pub symbolic_link: String,
}

impl CameraDevice {
    /// Heuristic: the name looks like a virtual camera (OBS, NVIDIA Broadcast, Snap, ...).
    /// Purely informational; selection never skips devices on its own.
    pub fn looks_virtual(&self) -> bool {
        let n = self.name.to_ascii_lowercase();
        ["virtual", "obs", "broadcast", "snap camera", "xsplit", "mmhmm", "droidcam", "epoccam", "newtek"]
            .iter()
            .any(|k| n.contains(k))
    }
}

impl fmt::Display for CameraDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{} \"{}\"", self.index, self.name)
    }
}

/// Which camera to open.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DeviceSelector {
    /// The first enumerated camera.
    #[default]
    First,
    /// The camera at this enumeration index.
    Index(usize),
    /// The first camera whose friendly name contains this text (case-insensitive).
    NameContains(String),
    /// The camera with exactly this symbolic link (case-insensitive).
    SymbolicLink(String),
}

impl fmt::Display for DeviceSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceSelector::First => f.write_str("the first camera"),
            DeviceSelector::Index(i) => write!(f, "camera index {i}"),
            DeviceSelector::NameContains(s) => write!(f, "a camera named like {s:?}"),
            DeviceSelector::SymbolicLink(s) => write!(f, "camera id {s:?}"),
        }
    }
}

/// Picks a device from a list (pure). Errors: [`CaptureError::NoCamera`] for an empty list,
/// [`CaptureError::DeviceNotFound`] when nothing matches.
pub fn select_device(devices: &[CameraDevice], selector: &DeviceSelector) -> Result<usize, CaptureError> {
    if devices.is_empty() {
        return Err(CaptureError::NoCamera);
    }
    let found = match selector {
        DeviceSelector::First => Some(0),
        DeviceSelector::Index(i) => (*i < devices.len()).then_some(*i),
        DeviceSelector::NameContains(s) => {
            let needle = s.to_lowercase();
            devices.iter().position(|d| d.name.to_lowercase().contains(&needle))
        }
        DeviceSelector::SymbolicLink(s) => devices.iter().position(|d| d.symbolic_link.eq_ignore_ascii_case(s)),
    };
    found.ok_or_else(|| CaptureError::DeviceNotFound {
        requested: selector.to_string(),
        available: devices.iter().map(|d| d.name.clone()).collect(),
    })
}

/// Lists video capture devices (friendly name + symbolic link) without opening any of them.
///
/// Initialises COM (MTA) and Media Foundation on the calling thread for the duration of the
/// call; if the thread is already an STA, that apartment is used as is. Safe to call from any
/// thread. An empty list is `Ok(vec![])`, not an error.
pub fn list_cameras() -> Result<Vec<CameraDevice>, CaptureError> {
    let _com = ComApartment::init_mta()?;
    let _mf = MfRuntime::start()?;
    Ok(enumerate()?.into_iter().map(|(d, _)| d).collect())
}

/// Enumerates devices and keeps their activation objects. Caller must have COM + MF started.
pub(crate) fn enumerate() -> Result<Vec<(CameraDevice, IMFActivate)>, CaptureError> {
    let mut attrs: Option<IMFAttributes> = None;
    // SAFETY: valid out-pointer; MF fills it with an AddRef'd interface on success.
    unsafe { MFCreateAttributes(&mut attrs, 1) }.map_err(win_err("MFCreateAttributes"))?;
    let attrs = attrs.ok_or_else(|| CaptureError::Internal("MFCreateAttributes returned null".into()))?;
    // SAFETY: both GUID pointers reference live statics.
    unsafe { attrs.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID) }
        .map_err(win_err("selecting video capture devices"))?;

    let activates = ActivateArray::enumerate(&attrs)?;
    let mut out = Vec::with_capacity(activates.len());
    for (index, activate) in activates.into_vec().into_iter().enumerate() {
        let name = get_string(&activate, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME).unwrap_or_else(|| format!("Camera {index}"));
        let symbolic_link = get_string(&activate, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK).unwrap_or_default();
        out.push((CameraDevice { index, name, symbolic_link }, activate));
    }
    Ok(out)
}

/// Reads a string attribute without CoTaskMem allocations.
fn get_string(attrs: &IMFAttributes, key: &GUID) -> Option<String> {
    // SAFETY: key points to a live GUID; the buffer passed to GetString is sized from
    // GetStringLength + 1 for the terminator, as the API requires.
    unsafe {
        let len = attrs.GetStringLength(key).ok()? as usize;
        let mut buf = vec![0u16; len + 1];
        attrs.GetString(key, &mut buf, None).ok()?;
        Some(String::from_utf16_lossy(&buf[..len]))
    }
}

/// Owns the CoTaskMem array returned by `MFEnumDeviceSources` and the references in it.
struct ActivateArray {
    ptr: *mut Option<IMFActivate>,
    len: usize,
}

impl ActivateArray {
    fn enumerate(attrs: &IMFAttributes) -> Result<Self, CaptureError> {
        let mut ptr: *mut Option<IMFActivate> = std::ptr::null_mut();
        let mut count = 0u32;
        // SAFETY: valid out-pointers; on success MF returns a CoTaskMemAlloc'd array of `count`
        // AddRef'd IMFActivate pointers, which `Self` releases and frees.
        unsafe { MFEnumDeviceSources(attrs, &mut ptr, &mut count) }.map_err(win_err("MFEnumDeviceSources"))?;
        Ok(Self { ptr, len: if ptr.is_null() { 0 } else { count as usize } })
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Moves the interface references out (the array itself is freed on drop).
    fn into_vec(mut self) -> Vec<IMFActivate> {
        let mut v = Vec::with_capacity(self.len);
        for i in 0..self.len {
            // SAFETY: i < len and the array holds `len` initialised Option<IMFActivate> slots
            // (same layout as a nullable interface pointer); take() leaves None so Drop does not
            // release them twice.
            if let Some(a) = unsafe { (*self.ptr.add(i)).take() } {
                v.push(a);
            }
        }
        self.len = 0;
        v
    }
}

impl Drop for ActivateArray {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        for i in 0..self.len {
            // SAFETY: as in into_vec; dropping the Option releases any reference not moved out.
            drop(unsafe { (*self.ptr.add(i)).take() });
        }
        // SAFETY: the array was allocated by MF with CoTaskMemAlloc and is freed exactly once.
        unsafe { CoTaskMemFree(Some(self.ptr as *const _)) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn devs() -> Vec<CameraDevice> {
        ["Integrated Camera", "Logitech BRIO", "OBS Virtual Camera"]
            .iter()
            .enumerate()
            .map(|(i, n)| CameraDevice { index: i, name: n.to_string(), symbolic_link: format!("\\\\?\\usb#vid_{i}") })
            .collect()
    }

    #[test]
    fn selection() {
        let d = devs();
        assert_eq!(select_device(&d, &DeviceSelector::First).unwrap(), 0);
        assert_eq!(select_device(&d, &DeviceSelector::Index(2)).unwrap(), 2);
        assert_eq!(select_device(&d, &DeviceSelector::NameContains("brio".into())).unwrap(), 1);
        assert_eq!(select_device(&d, &DeviceSelector::SymbolicLink("\\\\?\\USB#VID_1".into())).unwrap(), 1);
        match select_device(&d, &DeviceSelector::Index(3)) {
            Err(CaptureError::DeviceNotFound { available, .. }) => assert_eq!(available.len(), 3),
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            select_device(&d, &DeviceSelector::NameContains("razer".into())),
            Err(CaptureError::DeviceNotFound { .. })
        ));
        assert_eq!(select_device(&[], &DeviceSelector::First), Err(CaptureError::NoCamera));
    }

    #[test]
    fn virtual_heuristic() {
        let d = devs();
        assert!(!d[0].looks_virtual());
        assert!(!d[1].looks_virtual());
        assert!(d[2].looks_virtual());
    }
}
