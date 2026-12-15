//! The saved calibration file: a small header recording what the calibration is valid for
//! (tracker, camera, capture size, monitor size) wrapped around the tracker's own calibration
//! blob.
//!
//! ```text
//! "GZOVCAL1"              8 bytes magic
//! version                 u32 LE (= 2; 1 is still read)
//! tracker                 u32 LE (EngineKind::code: 1 classical, 2 landmarks); absent in
//!                         version 1, whose files are all classical
//! camera name length      u32 LE, then that many UTF-8 bytes
//! frame width, height     u32 LE ×2   (camera frame size the calibration was fitted on)
//! monitor width, height   u32 LE ×2   (physical pixels of the monitor it maps onto)
//! blob length             u32 LE, then the tracker's calibration bytes
//!                         (gaze_core::Calibration::to_bytes for the classical tracker)
//! ```
//!
//! Written atomically (temp file + rename) so a crash never leaves a half-written file.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::engine::EngineKind;

/// File magic.
pub const MAGIC: &[u8; 8] = b"GZOVCAL1";
/// Header format version written.
pub const VERSION: u32 = 2;
/// The first version, without the tracker field (read as classical).
pub const VERSION_1: u32 = 1;
/// File name inside the app data folder.
pub const FILE_NAME: &str = "calibration.bin";

/// What a calibration is valid for. A saved calibration is only used when all four match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationContext {
    /// The tracker that fitted it (one tracker's calibration means nothing to the other).
    pub engine: EngineKind,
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
            "{} tracker, camera \"{}\" at {}x{}, monitor {}x{}",
            self.engine, self.camera, self.frame_size[0], self.frame_size[1], self.monitor_size[0], self.monitor_size[1]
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
    #[error("calibration file version {0} is not supported (expected {VERSION_1} or {VERSION})")]
    Version(u32),
    /// Made by a tracker this version does not know.
    #[error("calibration file is for an unknown tracker (code {0})")]
    UnknownTracker(u32),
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
    let mut out = Vec::with_capacity(8 + 4 * 8 + name.len() + blob.len());
    out.extend_from_slice(MAGIC);
    let put = |v: u32, out: &mut Vec<u8>| out.extend_from_slice(&v.to_le_bytes());
    put(VERSION, &mut out);
    put(ctx.engine.code(), &mut out);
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
    let engine = match version {
        VERSION_1 => EngineKind::Classical,
        VERSION => {
            let code = r.u32()?;
            EngineKind::from_code(code).ok_or(HeaderError::UnknownTracker(code))?
        }
        v => return Err(HeaderError::Version(v)),
    };
    let n = r.u32()? as usize;
    let camera = std::str::from_utf8(r.take(n)?).map_err(|_| HeaderError::BadName)?.to_string();
    let frame_size = [r.u32()?, r.u32()?];
    let monitor_size = [r.u32()?, r.u32()?];
    let len = r.u32()? as usize;
    let blob = r.take(len)?;
    if !r.0.is_empty() {
        return Err(HeaderError::Truncated);
    }
    Ok((CalibrationContext { engine, camera, frame_size, monitor_size }, blob))
}

/// `%APPDATA%\gaze-overlay\calibration.bin`.
pub fn default_path() -> PathBuf {
    crate::config::app_data_dir().join(FILE_NAME)
}

/// The pooled calibration runs (landmark tracker), beside the calibration: same header, the
/// engine's pool bytes as the blob.
pub const SAMPLES_FILE_NAME: &str = "calibration-samples.bin";
/// The pool replaced by a new set (an automatic fresh start after the camera moved, or a first
/// run for another camera or screen), kept once.
pub const SAMPLES_BACKUP_FILE_NAME: &str = "calibration-samples.previous.bin";

/// `calibration-samples.bin` beside the calibration file at `calibration`.
pub fn samples_path(calibration: &Path) -> PathBuf {
    calibration.with_file_name(SAMPLES_FILE_NAME)
}

/// `calibration-samples.previous.bin` beside the calibration file at `calibration`.
pub fn samples_backup_path(calibration: &Path) -> PathBuf {
    calibration.with_file_name(SAMPLES_BACKUP_FILE_NAME)
}

/// "Reset calibration" on disk: deletes the calibration and the pooled runs beside it when they
/// belong to `engine` (a file of the other tracker, or one that cannot be read, is left alone;
/// a backup of runs is kept). Returns the files deleted.
pub fn reset_files(calibration: &Path, engine: EngineKind) -> io::Result<Vec<PathBuf>> {
    let mut removed = Vec::new();
    for path in [calibration.to_path_buf(), samples_path(calibration)] {
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if decode(&bytes).is_ok_and(|(ctx, _)| ctx.engine == engine) {
            std::fs::remove_file(&path)?;
            removed.push(path);
        }
    }
    Ok(removed)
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
        CalibrationContext { engine: EngineKind::Classical, camera: "Logitech BRIO \u{e9}".into(), frame_size: [1280, 720], monitor_size: [2560, 1440] }
    }

    /// A file as version 1 wrote it (no tracker field).
    fn encode_v1(ctx: &CalibrationContext, blob: &[u8]) -> Vec<u8> {
        let v2 = encode(ctx, blob);
        let mut v1 = v2[..8].to_vec();
        v1.extend_from_slice(&VERSION_1.to_le_bytes());
        v1.extend_from_slice(&v2[16..]);
        v1
    }

    #[test]
    fn round_trip() {
        let blob = [1u8, 2, 3, 4, 5];
        for engine in EngineKind::ALL {
            let c0 = CalibrationContext { engine, ..ctx() };
            let bytes = encode(&c0, &blob);
            assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), VERSION);
            let (c, b) = decode(&bytes).unwrap();
            assert_eq!(c, c0);
            assert_eq!(b, &blob);
        }
        let empty = encode(&CalibrationContext { camera: String::new(), ..ctx() }, &[]);
        let (c, b) = decode(&empty).unwrap();
        assert!(c.camera.is_empty() && b.is_empty());
        assert!(ctx().to_string().starts_with("classical tracker, camera \"Logitech BRIO"), "{}", ctx());
    }

    /// Files saved before the tracker was recorded were all made by the classical tracker.
    #[test]
    fn version_1_files_load_as_classical() {
        let blob = [7u8; 9];
        let old = encode_v1(&ctx(), &blob);
        assert_eq!(old.len() + 4, encode(&ctx(), &blob).len());
        let (c, b) = decode(&old).unwrap();
        assert_eq!((c, b), (ctx(), &blob[..]));
        // Version 1 had no tracker field, so a landmark context cannot even be expressed in it.
        let lm = CalibrationContext { engine: EngineKind::Landmarks, ..ctx() };
        assert_eq!(decode(&encode_v1(&lm, &blob)).unwrap().0.engine, EngineKind::Classical);
    }

    #[test]
    fn rejects_bad_files() {
        let bytes = encode(&ctx(), &[9; 16]);
        assert_eq!(decode(b"nope"), Err(HeaderError::BadMagic));
        assert_eq!(decode(b"GZOVCAL2xxxxxxxx"), Err(HeaderError::BadMagic));
        for n in [8, 12, 16, 20, 24, bytes.len() - 1] {
            assert_eq!(decode(&bytes[..n]), Err(HeaderError::Truncated), "cut at {n}");
        }
        let mut long = bytes.clone();
        long.push(0);
        assert_eq!(decode(&long), Err(HeaderError::Truncated));
        for v in [0, 3, 99] {
            let mut other = bytes.clone();
            other[8] = v;
            assert_eq!(decode(&other), Err(HeaderError::Version(u32::from(v))));
        }
        let mut tracker = bytes.clone();
        tracker[12] = 9;
        assert_eq!(decode(&tracker), Err(HeaderError::UnknownTracker(9)));
        let mut bad_name = bytes;
        bad_name[20] = 0xFF;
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

    #[test]
    fn reset_removes_only_the_trackers_files() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-reset-test-{}", std::process::id()));
        let cal = dir.join(FILE_NAME);
        let landmarks = CalibrationContext { engine: EngineKind::Landmarks, ..ctx() };
        save_atomic(&cal, &encode(&ctx(), b"classical")).unwrap();
        save_atomic(&samples_path(&cal), &encode(&landmarks, b"runs")).unwrap();
        save_atomic(&samples_backup_path(&cal), &encode(&landmarks, b"old runs")).unwrap();
        assert_eq!(samples_path(&cal), dir.join(SAMPLES_FILE_NAME));
        // The landmark reset leaves the classical calibration and the backup alone.
        assert_eq!(reset_files(&cal, EngineKind::Landmarks).unwrap(), [samples_path(&cal)]);
        assert!(cal.exists() && samples_backup_path(&cal).exists() && !samples_path(&cal).exists());
        assert_eq!(reset_files(&cal, EngineKind::Classical).unwrap(), std::slice::from_ref(&cal));
        assert!(reset_files(&cal, EngineKind::Classical).unwrap().is_empty(), "nothing left to remove");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
