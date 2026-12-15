//! Command-line parsing (pure; no Win32).

use std::path::PathBuf;

/// What the process should do.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Command {
    /// Run the overlay (default).
    #[default]
    Run,
    /// Print help and exit.
    Help,
    /// Print the version and exit.
    Version,
    /// Print the monitors and exit.
    ListMonitors,
    /// Print the cameras and exit (needs the camera integration).
    ListCameras,
    /// Run a camera diagnostic and exit (needs the camera integration).
    CameraTest,
}

/// Parsed command line.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Cli {
    /// Action.
    pub command: Command,
    /// Use the simulated (mouse-driven) gaze source.
    pub simulate: bool,
    /// Config file override.
    pub config: Option<PathBuf>,
    /// `--record <DIR>`: record calibrations for offline diagnosis (overrides `[debug] record_dir`).
    pub record: Option<PathBuf>,
    /// `--record-raw <DIR>`: save every camera frame (luma and chroma) of each calibration run
    /// into DIR (overrides `[debug] record_raw_dir`; takes precedence over `--record`).
    pub record_raw: Option<PathBuf>,
    /// `--save-frame <FILE>`: with `--camera-test`, save the first frame (and the last one with a
    /// face, `-face` suffix) as PGM.
    pub save_frame: Option<PathBuf>,
}

/// Usage text.
pub const HELP: &str = "\
gaze-overlay - webcam gaze heatmap overlay (transparent, click-through, always on top)

USAGE:
    gaze-overlay [OPTIONS]

OPTIONS:
    --simulate          Gaze follows the mouse cursor (no camera needed)
    --config <PATH>     Use this config file instead of %APPDATA%\\gaze-overlay\\config.toml
    --list-monitors     Print monitor indices for [overlay] monitor = N, then exit
    --list-cameras      Print available cameras, then exit
    --camera-test       Run a ~5-second camera + face-detection check, then exit
    --save-frame <FILE> With --camera-test: also save a camera frame as FILE (PGM image)
    --record <DIR>      Record each calibration and the 30 s after it into DIR
                        (CSV + PGM frames) for offline diagnosis
    --record-raw <DIR>  Save EVERY camera frame of each calibration run (gray + colour
                        planes, CSV, metadata) into a new folder in DIR; the run never
                        stops early. Capped at 2.5 GB per run. For offline replay.
    -h, --help          Print this help
    -V, --version       Print the version

HOTKEYS (defaults, see config.toml):
    Ctrl+Alt+C  calibrate (again to cancel; Esc also cancels while calibrating)
    Ctrl+Alt+H  show/hide heatmap
    Ctrl+Alt+P  show/hide camera preview
    Ctrl+Alt+Q  quit

Logs: %APPDATA%\\gaze-overlay\\gaze-overlay.log (set GAZE_LOG=debug for more detail).
";

/// Parses arguments (without the program name).
pub fn parse_args<I, S>(args: I) -> Result<Cli, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    fn set_command(cli: &mut Cli, c: Command, flag: &str) -> Result<(), String> {
        if cli.command != Command::Run && cli.command != c {
            return Err(format!("{flag} cannot be combined with another command"));
        }
        cli.command = c;
        Ok(())
    }
    fn path_arg(flag: &str, value: Option<String>) -> Result<PathBuf, String> {
        match value {
            Some(v) if !v.is_empty() && !v.starts_with("--") => Ok(PathBuf::from(v)),
            Some(v) if !v.is_empty() => Err(format!("{flag} needs a path, found `{v}`")),
            _ => Err(format!("{flag} needs a path")),
        }
    }
    let mut cli = Cli::default();
    let mut it = args.into_iter().map(Into::into);
    while let Some(arg) = it.next() {
        if let Some((flag, value)) = arg.split_once('=')
            && matches!(flag, "--record" | "--record-raw" | "--save-frame")
        {
            let p = path_arg(flag, Some(value.to_string()))?;
            match flag {
                "--record" => cli.record = Some(p),
                "--record-raw" => cli.record_raw = Some(p),
                _ => cli.save_frame = Some(p),
            }
            continue;
        }
        match arg.as_str() {
            "--record" => cli.record = Some(path_arg("--record", it.next())?),
            "--record-raw" => cli.record_raw = Some(path_arg("--record-raw", it.next())?),
            "--save-frame" => cli.save_frame = Some(path_arg("--save-frame", it.next())?),
            "-h" | "--help" | "/?" => set_command(&mut cli, Command::Help, &arg)?,
            "-V" | "--version" => set_command(&mut cli, Command::Version, &arg)?,
            "--list-monitors" => set_command(&mut cli, Command::ListMonitors, &arg)?,
            "--list-cameras" => set_command(&mut cli, Command::ListCameras, &arg)?,
            "--camera-test" => set_command(&mut cli, Command::CameraTest, &arg)?,
            "--simulate" => cli.simulate = true,
            "--config" => {
                let path = it.next().ok_or_else(|| "--config needs a path".to_string())?;
                if path.starts_with("--") {
                    return Err(format!("--config needs a path, found `{path}`"));
                }
                cli.config = Some(PathBuf::from(path));
            }
            other => {
                if let Some(path) = other.strip_prefix("--config=") {
                    if path.is_empty() {
                        return Err("--config needs a path".to_string());
                    }
                    cli.config = Some(PathBuf::from(path));
                } else {
                    return Err(format!("unknown argument `{other}` (see --help)"));
                }
            }
        }
    }
    Ok(cli)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_run() {
        assert_eq!(parse_args(Vec::<String>::new()).unwrap(), Cli::default());
    }

    #[test]
    fn flags() {
        let c = parse_args(["--simulate", "--config", "C:\\x\\c.toml"]).unwrap();
        assert!(c.simulate);
        assert_eq!(c.command, Command::Run);
        assert_eq!(c.config, Some(PathBuf::from("C:\\x\\c.toml")));
        let c = parse_args(["--config=foo.toml", "--list-monitors"]).unwrap();
        assert_eq!(c.command, Command::ListMonitors);
        assert_eq!(c.config, Some(PathBuf::from("foo.toml")));
        assert_eq!(parse_args(["-h"]).unwrap().command, Command::Help);
        assert_eq!(parse_args(["--list-cameras"]).unwrap().command, Command::ListCameras);
        assert_eq!(parse_args(["--camera-test", "--simulate"]).unwrap().command, Command::CameraTest);
        assert_eq!(parse_args(["--version"]).unwrap().command, Command::Version);
        let c = parse_args(["--record", "C:\\rec dir"]).unwrap();
        assert_eq!((c.command, c.record), (Command::Run, Some(PathBuf::from("C:\\rec dir"))));
        let c = parse_args(["--camera-test", "--save-frame=f.pgm"]).unwrap();
        assert_eq!((c.command, c.save_frame), (Command::CameraTest, Some(PathBuf::from("f.pgm"))));
        assert_eq!(parse_args(["--record=x"]).unwrap().record, Some(PathBuf::from("x")));
        assert!(parse_args(["--record"]).is_err());
        assert!(parse_args(["--record", "--simulate"]).is_err());
        assert!(parse_args(["--save-frame="]).is_err());
        let c = parse_args(["--record-raw", "D:\\raw frames"]).unwrap();
        assert_eq!((c.command, c.record_raw, c.record), (Command::Run, Some(PathBuf::from("D:\\raw frames")), None));
        assert_eq!(parse_args(["--record-raw=D:\\r"]).unwrap().record_raw, Some(PathBuf::from("D:\\r")));
        assert!(parse_args(["--record-raw"]).is_err());
        assert!(parse_args(["--record-raw", "--simulate"]).is_err());
        assert!(parse_args(["--record-raw="]).is_err());
        assert!(HELP.contains("--record-raw <DIR>"));
    }

    #[test]
    fn errors() {
        assert!(parse_args(["--bogus"]).is_err());
        assert!(parse_args(["--config"]).is_err());
        assert!(parse_args(["--config", "--simulate"]).is_err());
        assert!(parse_args(["--config="]).is_err());
        assert!(parse_args(["--list-monitors", "--list-cameras"]).is_err());
        // Repeating the same command is harmless.
        assert!(parse_args(["--help", "--help"]).is_ok());
    }
}
