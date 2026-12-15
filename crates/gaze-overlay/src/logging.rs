//! Logging: `tracing` to a size-rotated file in the app-data folder, and to the console when
//! one is attached. Also the panic hook.
//!
//! Level: `GAZE_LOG` = error|warn|info|debug|trace (default info).

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Rotate when the log exceeds this size; one previous file (`.log.1`) is kept.
pub const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;

/// Log file name.
pub const LOG_FILE_NAME: &str = "gaze-overlay.log";

/// Parses a level name (`GAZE_LOG`).
pub fn parse_level(s: &str) -> Option<tracing::Level> {
    match s.trim().to_ascii_lowercase().as_str() {
        "error" => Some(tracing::Level::ERROR),
        "warn" | "warning" => Some(tracing::Level::WARN),
        "info" => Some(tracing::Level::INFO),
        "debug" => Some(tracing::Level::DEBUG),
        "trace" => Some(tracing::Level::TRACE),
        _ => None,
    }
}

/// An append-only file that rotates itself to `<name>.1` past `max_bytes`.
#[derive(Debug)]
pub struct RotatingFile {
    path: PathBuf,
    file: Option<File>,
    written: u64,
    max_bytes: u64,
}

impl RotatingFile {
    /// Opens (appending) or creates `path`, rotating first if it is already too large.
    pub fn open(path: &Path, max_bytes: u64) -> io::Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = Self { path: path.to_path_buf(), file: None, written: 0, max_bytes };
        let existing = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        if existing >= max_bytes {
            f.rotate()?;
        } else {
            f.file = Some(OpenOptions::new().create(true).append(true).open(path)?);
            f.written = existing;
        }
        Ok(f)
    }

    fn backup_path(&self) -> PathBuf {
        let mut s = self.path.clone().into_os_string();
        s.push(".1");
        PathBuf::from(s)
    }

    fn rotate(&mut self) -> io::Result<()> {
        self.file = None;
        let backup = self.backup_path();
        let _ = std::fs::remove_file(&backup);
        let _ = std::fs::rename(&self.path, &backup);
        self.file = Some(OpenOptions::new().create(true).write(true).truncate(true).open(&self.path)?);
        self.written = 0;
        Ok(())
    }
}

impl Write for RotatingFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.written > 0 && self.written + buf.len() as u64 > self.max_bytes {
            self.rotate()?;
        }
        let f = self.file.as_mut().ok_or_else(|| io::Error::other("log file closed"))?;
        let n = f.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        match self.file.as_mut() {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}

/// `MakeWriter` that tees each event to the file and (optionally) stderr.
#[derive(Clone)]
struct Tee {
    file: Option<Arc<Mutex<RotatingFile>>>,
    console: bool,
}

struct TeeWriter {
    tee: Tee,
    buf: Vec<u8>,
}

impl Write for TeeWriter {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for TeeWriter {
    fn drop(&mut self) {
        // One event per writer: emit it atomically.
        if let Some(f) = &self.tee.file
            && let Ok(mut f) = f.lock()
        {
            let _ = f.write_all(&self.buf);
        }
        if self.tee.console {
            let _ = io::stderr().write_all(&self.buf);
        }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Tee {
    type Writer = TeeWriter;
    fn make_writer(&'a self) -> Self::Writer {
        TeeWriter { tee: self.clone(), buf: Vec::with_capacity(256) }
    }
}

/// Installs the global subscriber. Returns the log file path, or `None` if the file could not
/// be opened (console-only logging then). Safe to call once.
pub fn init(dir: &Path, console: bool) -> Option<PathBuf> {
    let level = std::env::var("GAZE_LOG").ok().as_deref().and_then(parse_level).unwrap_or(tracing::Level::INFO);
    let path = dir.join(LOG_FILE_NAME);
    let file = match RotatingFile::open(&path, MAX_LOG_BYTES) {
        Ok(f) => Some(Arc::new(Mutex::new(f))),
        Err(e) => {
            if console {
                eprintln!("gaze-overlay: cannot open log file {}: {e}", path.display());
            }
            None
        }
    };
    let opened = file.is_some();
    let tee = Tee { file, console };
    let _ = tracing_subscriber::fmt().with_writer(tee).with_ansi(false).with_target(false).with_max_level(level).try_init();
    opened.then_some(path)
}

/// Logs panics (with location) before the default hook runs, and calls `cleanup` (e.g. remove
/// the tray icon) so a crash does not leave a ghost icon behind.
pub fn install_panic_hook(cleanup: fn()) {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "<non-string panic>".to_string());
        let loc = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        tracing::error!("PANIC at {loc}: {msg}");
        cleanup();
        default(info);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels() {
        assert_eq!(parse_level("DEBUG"), Some(tracing::Level::DEBUG));
        assert_eq!(parse_level(" warning "), Some(tracing::Level::WARN));
        assert_eq!(parse_level("loud"), None);
    }

    #[test]
    fn rotation() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-log-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("t.log");
        let mut f = RotatingFile::open(&path, 100).unwrap();
        f.write_all(&[b'a'; 60]).unwrap();
        f.write_all(&[b'b'; 60]).unwrap(); // exceeds: rotates first
        f.flush().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), vec![b'b'; 60]);
        let backup = dir.join("t.log.1");
        assert_eq!(std::fs::read(&backup).unwrap(), vec![b'a'; 60]);
        drop(f);
        // Reopen appends; an oversized file is rotated on open.
        let mut f = RotatingFile::open(&path, 100).unwrap();
        f.write_all(b"c").unwrap();
        drop(f);
        assert_eq!(std::fs::read(&path).unwrap().len(), 61);
        let mut f = RotatingFile::open(&path, 50).unwrap();
        f.write_all(b"d").unwrap();
        drop(f);
        assert_eq!(std::fs::read(&path).unwrap(), b"d");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
