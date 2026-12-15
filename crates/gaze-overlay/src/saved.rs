//! The saved calibration file: a small header recording what the calibration is valid for
//! (camera, capture size, monitor size) wrapped around gaze-core's own calibration blob.
//!
//! ```text
//! "GZOVCAL1"              8 bytes magic
//! version                 u32 LE (= 1)
//! camera name length      u32 LE, then that many UTF-8 bytes
//! frame width, height     u32 LE ×2   (camera frame size the calibration was fitted on)
//! monitor width, height   u32 LE ×2   (physical pixels of the monitor it maps onto)
//! blob length             u32 LE, then gaze_core::Calibration::to_bytes()
//! ```
//!
//! Written atomically (temp file + rename) so a crash never leaves a half-written file.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// File magic.
pub const MAGIC: &[u8; 8] = b"GZOVCAL1";
/// Header format version.
pub const VERSION: u32 = 1;
/// File name inside the app data folder.
pub const FILE_NAME: &str = "calibration.bin";

/// What a calibration is valid for. A saved calibration is only used when all three match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationContext {
    /// Camera friendly name.
    pub camera: String,
    /// Camera frame size `[w, h]`.
    pub frame_size: [u32; 2],
    /// Target monitor size `[w, h]` in physical pixels.
    pub monitor_size: [u32; 2],
}

impl std::fmt::Display for CalibrationContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "camera \"{}\" at {}x{}, monitor {}x{}",
            self.camera, self.frame_size[0], self.frame_size[1], self.monitor_size[0], self.monitor_size[1]
        )
    }
}

/// Why a saved file could not be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HeaderError {
    /// Not one of our files.
    #[error("not a gaze-overlay calibration file")]
    BadMagic,
    /// Written by another version.
    #[error("calibration file version {0} is not supported (expected {VERSION})")]
    Version(u32),
    /// Ends early or has trailing garbage.
    #[error("calibration file is truncated or corrupt")]
    Truncated,
    /// Camera name is not UTF-8.
    #[error("calibration file has an invalid camera name")]
    BadName,
}

/// Encodes `blob` with its context.
pub fn encode(ctx: &CalibrationContext, blob: &[u8]) -> Vec<u8> {
    let name = ctx.camera.as_bytes();
    let mut out = Vec::with_capacity(8 + 4 * 7 + name.len() + blob.len());
    out.extend_from_slice(MAGIC);
    let put = |v: u32, out: &mut Vec<u8>| out.extend_from_slice(&v.to_le_bytes());
    put(VERSION, &mut out);
    put(name.len() as u32, &mut out);
    out.extend_from_slice(name);
    for v in [ctx.frame_size[0], ctx.frame_size[1], ctx.monitor_size[0], ctx.monitor_size[1]] {
        put(v, &mut out);
    }
    put(blob.len() as u32, &mut out);
    out.extend_from_slice(blob);
    out
}

/// Splits a file into its context and gaze-core blob.
pub fn decode(data: &[u8]) -> Result<(CalibrationContext, &[u8]), HeaderError> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], HeaderError> {
            if self.0.len() < n {
                return Err(HeaderError::Truncated);
            }
            let (a, b) = self.0.split_at(n);
            self.0 = b;
            Ok(a)
        }
        fn u32(&mut self) -> Result<u32, HeaderError> {
            let b = self.take(4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
    }
    let mut r = Reader(data);
    if r.take(8).map_err(|_| HeaderError::BadMagic)? != MAGIC {
        return Err(HeaderError::BadMagic);
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(HeaderError::Version(version));
    }
    let n = r.u32()? as usize;
    let camera = std::str::from_utf8(r.take(n)?).map_err(|_| HeaderError::BadName)?.to_string();
    let frame_size = [r.u32()?, r.u32()?];
    let monitor_size = [r.u32()?, r.u32()?];
    let len = r.u32()? as usize;
    let blob = r.take(len)?;
    if !r.0.is_empty() {
        return Err(HeaderError::Truncated);
    }
    Ok((CalibrationContext { camera, frame_size, monitor_size }, blob))
}

/// `%APPDATA%\gaze-overlay\calibration.bin`.
pub fn default_path() -> PathBuf {
    crate::config::app_data_dir().join(FILE_NAME)
}

/// Writes `bytes` to `path` atomically: a sibling temp file is written and flushed, then
/// renamed over the target (`std::fs::rename` replaces an existing file on Windows).
pub fn save_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let result = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> CalibrationContext {
        CalibrationContext { camera: "Logitech BRIO \u{e9}".into(), frame_size: [1280, 720], monitor_size: [2560, 1440] }
    }

    #[test]
    fn round_trip() {
        let blob = [1u8, 2, 3, 4, 5];
        let bytes = encode(&ctx(), &blob);
        let (c, b) = decode(&bytes).unwrap();
        assert_eq!(c, ctx());
        assert_eq!(b, &blob);
        let empty = encode(&CalibrationContext { camera: String::new(), ..ctx() }, &[]);
        let (c, b) = decode(&empty).unwrap();
        assert!(c.camera.is_empty() && b.is_empty());
    }

    #[test]
    fn rejects_bad_files() {
        let bytes = encode(&ctx(), &[9; 16]);
        assert_eq!(decode(b"nope"), Err(HeaderError::BadMagic));
        assert_eq!(decode(b"GZOVCAL2xxxxxxxx"), Err(HeaderError::BadMagic));
        for n in [8, 12, 20, bytes.len() - 1] {
            assert_eq!(decode(&bytes[..n]), Err(HeaderError::Truncated), "cut at {n}");
        }
        let mut long = bytes.clone();
        long.push(0);
        assert_eq!(decode(&long), Err(HeaderError::Truncated));
        let mut v2 = bytes.clone();
        v2[8] = 2;
        assert_eq!(decode(&v2), Err(HeaderError::Version(2)));
        let mut bad_name = bytes;
        bad_name[16] = 0xFF;
        assert_eq!(decode(&bad_name), Err(HeaderError::BadName));
    }

    #[test]
    fn atomic_save_replaces_and_leaves_no_temp() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-saved-test-{}", std::process::id()));
        let path = dir.join(FILE_NAME);
        save_atomic(&path, b"first").unwrap();
        save_atomic(&path, b"second, longer").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second, longer");
        let names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names.len(), 1, "{names:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
