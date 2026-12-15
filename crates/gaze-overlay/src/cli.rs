//! Command-line parsing (pure; no Win32), with clap's derive API.
//!
//! [`parse_args`] never prints or exits: help, version and usage errors come back as a
//! [`clap::Error`] for [`crate::run`] to show once the parent console is attached (or in a
//! message box when there is none), with [`clap::Error::exit_code`] (0 for help and version,
//! 2 for usage errors).

use std::ffi::OsString;
use std::path::PathBuf;

use clap::{ArgGroup, CommandFactory, Parser};

/// What the process should do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Command {
    /// Run the overlay (default).
    #[default]
    Run,
    /// Print the monitors and exit.
    ListMonitors,
    /// Print the cameras and exit (needs the camera integration).
    ListCameras,
    /// Run a camera diagnostic and exit (needs the camera integration).
    CameraTest,
    /// Forget the calibration and the calibration runs of the tracker in use, then exit.
    ResetCalibration,
}

/// Shown after the options in `--help`.
const NOTES: &str = "\
Hotkeys (defaults; change them in the settings window):
  Ctrl+Alt+C  calibrate (again to cancel; Esc also cancels while calibrating)
  Ctrl+Alt+R  quick re-centre (three dots; landmark tracker)
  Ctrl+Alt+H  show/hide heatmap
  Ctrl+Alt+P  show/hide camera preview
  Ctrl+Alt+Q  quit

Files:
  Config:      %APPDATA%\\gaze-overlay\\config.toml (created on first start; the settings
               window writes it; every key documented in it)
  Calibration: %APPDATA%\\gaze-overlay\\calibration.bin, and calibration-samples.bin
               (the eye tracker's calibration runs; tray menu: Reset calibration)
  Log:         %APPDATA%\\gaze-overlay\\gaze-overlay.log (set GAZE_LOG=debug for more)
  Eye model:   models\\face_landmark_detector.winml.onnx next to gaze-overlay.exe";

/// Parsed command line. Version and description come from the crate's Cargo metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, Parser)]
#[command(
    name = "gaze-overlay",
    version,
    about,
    long_about = "Webcam gaze heatmap overlay: transparent, click-through and always on top.\n\
                  Without options it runs in the tray and draws where you look. Double-click\n\
                  the tray icon for the settings window; the options below are for developers.",
    after_help = NOTES,
    group = ArgGroup::new("action").args(["list_monitors", "list_cameras", "camera_test", "reset_calibration"]).multiple(false),
)]
pub struct Cli {
    /// Gaze follows the mouse cursor (no camera needed)
    #[arg(
        long,
        conflicts_with_all = ["record", "record_raw", "list_cameras", "camera_test"],
        long_help = "Gaze follows the mouse cursor, no camera needed: checks the overlay and a\n\
                     screen share. Cannot be combined with the camera commands or the recording\n\
                     options."
    )]
    pub simulate: bool,

    /// Use this config file instead of %APPDATA%\gaze-overlay\config.toml
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Record each calibration and the 30 s after it into DIR (CSV + PGM frames)
    #[arg(
        long,
        value_name = "DIR",
        conflicts_with = "record_raw",
        long_help = "Record each calibration and the 30 s after it into a new folder in DIR: a\n\
                     CSV of per-frame tracking data plus every Nth camera frame as a PGM image,\n\
                     for offline diagnosis. Overrides [debug] record_dir."
    )]
    pub record: Option<PathBuf>,

    /// Save EVERY camera frame of each calibration run into DIR, for offline replay
    #[arg(
        long,
        value_name = "DIR",
        long_help = "Save EVERY camera frame of each calibration run (gray image and colour\n\
                     planes as PGM, a CSV row per frame, metadata) into a new folder in DIR; the\n\
                     run never stops early. Capped at 4 GB per run ([debug] record_raw_max_mb).\n\
                     For offline replay. Overrides [debug] record_raw_dir. Cannot be combined\n\
                     with --record."
    )]
    pub record_raw: Option<PathBuf>,

    /// Print monitor indices for [overlay] monitor = N, then exit
    #[arg(long)]
    pub list_monitors: bool,

    /// Print available cameras, then exit
    #[arg(long)]
    pub list_cameras: bool,

    /// Run a ~5-second camera + face-detection check, then exit
    #[arg(
        long,
        long_help = "Run a camera and face-detection check, then exit: opens the camera, lets it\n\
                     settle for 1.5 s and measures for 3 s. Reports the camera and format chosen,\n\
                     the frame rate on the camera's own clock, how often a face was found and the\n\
                     brightness, then the camera's native formats."
    )]
    pub camera_test: bool,

    /// With --camera-test: also save a camera frame as FILE (PGM image)
    #[arg(
        long,
        value_name = "FILE",
        requires = "camera_test",
        long_help = "With --camera-test: also save the first camera frame as FILE (PGM image),\n\
                     and the last one with a face next to it with a -face suffix."
    )]
    pub save_frame: Option<PathBuf>,

    /// Forget the calibration (all calibration runs) of the tracker in use, then exit
    #[arg(
        long,
        conflicts_with_all = ["simulate", "record", "record_raw"],
        long_help = "Forget the calibration of the tracker in use, then exit: deletes its\n\
                     calibration.bin and calibration-samples.bin (every calibration run), and the\n\
                     iPhone calibration (phone-calibration.bin; the iPhone pairing stays). The tray\n\
                     menu's Reset calibration does the same while running. Use it after moving the\n\
                     camera, then calibrate again."
    )]
    pub reset_calibration: bool,
}

impl Cli {
    /// The action the flags ask for.
    pub fn action(&self) -> Command {
        if self.reset_calibration {
            Command::ResetCalibration
        } else if self.list_monitors {
            Command::ListMonitors
        } else if self.list_cameras {
            Command::ListCameras
        } else if self.camera_test {
            Command::CameraTest
        } else {
            Command::Run
        }
    }
}

/// Parses arguments (without the program name). `/?` is accepted as `--help`. Help and
/// version requests are errors of kind `DisplayHelp` / `DisplayVersion` (see the module docs).
pub fn parse_args<I, S>(args: I) -> Result<Cli, clap::Error>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let args = args.into_iter().map(Into::into).map(|a| if a == "/?" { OsString::from("--help") } else { a });
    Cli::try_parse_from(std::iter::once(OsString::from("gaze-overlay")).chain(args))
}

/// The full `--help` text (as printed for `--help`; `-h` prints the short form).
pub fn long_help() -> String {
    Cli::command().render_long_help().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;

    fn kind(args: &[&str]) -> ErrorKind {
        parse_args(args).expect_err("an error").kind()
    }

    #[test]
    fn definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn defaults_to_run() {
        let c = parse_args(Vec::<String>::new()).unwrap();
        assert_eq!(c, Cli::default());
        assert_eq!(c.action(), Command::Run);
    }

    #[test]
    fn flags() {
        let c = parse_args(["--simulate", "--config", "C:\\x\\c.toml"]).unwrap();
        assert!(c.simulate);
        assert_eq!(c.action(), Command::Run);
        assert_eq!(c.config, Some(PathBuf::from("C:\\x\\c.toml")));
        let c = parse_args(["--config=foo.toml", "--list-monitors"]).unwrap();
        assert_eq!(c.action(), Command::ListMonitors);
        assert_eq!(c.config, Some(PathBuf::from("foo.toml")));
        assert_eq!(parse_args(["--list-cameras"]).unwrap().action(), Command::ListCameras);
        assert_eq!(parse_args(["--camera-test"]).unwrap().action(), Command::CameraTest);
        let c = parse_args(["--record", "C:\\rec dir"]).unwrap();
        assert_eq!((c.action(), c.record), (Command::Run, Some(PathBuf::from("C:\\rec dir"))));
        let c = parse_args(["--camera-test", "--save-frame=f.pgm"]).unwrap();
        assert_eq!((c.action(), c.save_frame), (Command::CameraTest, Some(PathBuf::from("f.pgm"))));
        assert_eq!(parse_args(["--record=x"]).unwrap().record, Some(PathBuf::from("x")));
        let c = parse_args(["--record-raw", "D:\\raw frames"]).unwrap();
        assert_eq!((c.action(), c.record_raw, c.record), (Command::Run, Some(PathBuf::from("D:\\raw frames")), None));
        assert_eq!(parse_args(["--record-raw=D:\\r"]).unwrap().record_raw, Some(PathBuf::from("D:\\r")));
        // The monitor list is harmless with the simulator.
        assert_eq!(parse_args(["--simulate", "--list-monitors"]).unwrap().action(), Command::ListMonitors);
        let c = parse_args(["--reset-calibration", "--config", "c.toml"]).unwrap();
        assert_eq!((c.action(), c.config), (Command::ResetCalibration, Some(PathBuf::from("c.toml"))));
    }

    #[test]
    fn help_and_version_are_not_failures() {
        for args in [&["-h"][..], &["--help"], &["/?"], &["--simulate", "--help"]] {
            let e = parse_args(args).expect_err("help");
            assert_eq!((e.kind(), e.exit_code()), (ErrorKind::DisplayHelp, 0), "{args:?}");
        }
        let e = parse_args(["--version"]).expect_err("version");
        assert_eq!((e.kind(), e.exit_code()), (ErrorKind::DisplayVersion, 0));
        assert_eq!(e.render().to_string().trim(), format!("gaze-overlay {}", env!("CARGO_PKG_VERSION")));
        assert_eq!(kind(&["-V"]), ErrorKind::DisplayVersion);
    }

    #[test]
    fn missing_or_bad_values() {
        for args in [
            &["--record"][..],
            &["--record", "--simulate"],
            &["--record="],
            &["--save-frame="],
            &["--record-raw"],
            &["--record-raw", "--simulate"],
            &["--record-raw="],
            &["--config"],
            &["--config", "--simulate"],
            &["--config="],
        ] {
            let e = parse_args(args).expect_err("a usage error");
            assert_eq!(e.exit_code(), 2, "{args:?}");
        }
    }

    #[test]
    fn relationships() {
        // One action at a time.
        assert_eq!(kind(&["--list-monitors", "--list-cameras"]), ErrorKind::ArgumentConflict);
        assert_eq!(kind(&["--camera-test", "--list-monitors"]), ErrorKind::ArgumentConflict);
        assert_eq!(kind(&["--reset-calibration", "--camera-test"]), ErrorKind::ArgumentConflict);
        // Resetting runs nothing: no simulator, nothing to record.
        for other in [&["--simulate"][..], &["--record", "d"], &["--record-raw", "d"]] {
            let args: Vec<&str> = [&["--reset-calibration"][..], other].concat();
            assert_eq!(kind(&args), ErrorKind::ArgumentConflict, "{args:?}");
        }
        // --save-frame only means something with --camera-test.
        assert_eq!(kind(&["--save-frame", "f.pgm"]), ErrorKind::MissingRequiredArgument);
        // The two recordings exclude each other (the config file may still set both; raw wins).
        assert_eq!(kind(&["--record", "a", "--record-raw", "b"]), ErrorKind::ArgumentConflict);
        // The simulator has no camera: no camera commands, nothing to record.
        for other in [&["--camera-test"][..], &["--list-cameras"], &["--record", "d"], &["--record-raw", "d"]] {
            let args: Vec<&str> = [&["--simulate"][..], other].concat();
            assert_eq!(kind(&args), ErrorKind::ArgumentConflict, "{args:?}");
        }
    }

    #[test]
    fn unknown_flags_get_a_suggestion() {
        let e = parse_args(["--simulat"]).expect_err("unknown");
        assert_eq!((e.kind(), e.exit_code()), (ErrorKind::UnknownArgument, 2));
        let text = e.render().to_string();
        assert!(text.contains("--simulate"), "{text}");
        assert!(text.contains("--help"), "{text}");
        assert_eq!(kind(&["--bogus"]), ErrorKind::UnknownArgument);
        assert_eq!(kind(&["stray"]), ErrorKind::UnknownArgument);
    }

    #[test]
    fn help_text_says_what_each_mode_does() {
        let h = long_help();
        for s in ["--record-raw <DIR>", "--save-frame <FILE>", "--config <PATH>", "Ctrl+Alt+C", "gaze-overlay.log", "config.toml", "4 GB"] {
            assert!(h.contains(s), "{s} missing from:\n{h}");
        }
        // No terminal colour codes, and no line a terminal would have to wrap (clap does not
        // wrap without its `wrap_help` feature).
        assert!(!h.contains('\u{1b}'));
        for l in h.lines() {
            assert!(l.chars().count() <= 100, "too long: {l}");
        }
    }

    /// The development notes' command-line section is the real `--help` text.
    #[test]
    fn readme_shows_the_real_help() {
        let readme =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/development.md")).expect("docs/development.md");
        let readme = readme.replace("\r\n", "\n");
        let help = long_help();
        let help = help.trim_end();
        assert!(
            readme.contains(&format!("```text\n{help}\n```")),
            "docs/development.md's \"Command line\" block differs from `gaze-overlay --help`; replace it with:\n```text\n{help}\n```"
        );
    }
}
