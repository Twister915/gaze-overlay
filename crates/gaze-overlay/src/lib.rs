//! `gaze-overlay`: a transparent, click-through, always-on-top gaze heatmap overlay for
//! Windows, rendered with wgpu (DX12, DirectComposition, premultiplied alpha).
//!
//! The binary (`src/main.rs`) only calls [`run`]. The camera pipeline plugs in through
//! [`Integration::make_backend`] returning a [`GazeBackend`] (see [`backend`] for the full
//! contract).
//!
//! # Module map
//!
//! * [`app`] — UI-thread loop: windows, renderer, backend, tray, hotkeys, calibration wiring.
//! * [`backend`] — the [`GazeBackend`] seam and its data types.
//! * [`camera_backend`] — the real backend: webcam + face detector + [`pipeline`] on a worker thread.
//! * [`pipeline`] — pure frame-in/events-out tracking and calibration core (unit-tested).
//! * [`engine`] — the tracker seam ([`engine::GazeEngine`]) and the `[tracking] engine` choice;
//!   [`engine_classical`] puts gaze-core behind it.
//! * [`saved`], [`status`], [`messages`], [`recorder`], [`raw_recorder`] — calibration file,
//!   status debouncing, user-facing texts, session recording, raw (every-frame) recording.
//! * [`simulate`] — `--simulate` backend (mouse-driven).
//! * [`calibration`] — pure calibration state machine and target layout.
//! * [`heatmap`] — covariance → Gaussian splats, decay, density bound.
//! * [`ui`] — draw-list construction (banners, calibration, gaze ring, preview).
//! * [`gpu`] — wgpu renderer, scene, shaders (`gpu/shaders/*.wgsl`).
//! * [`platform`] — Win32 wrappers (windows, tray, hotkeys, monitors, GDI text, timers).
//! * [`config`], [`hotkey`], [`cli`], [`colormap`], [`logging`].

pub mod app;
pub mod backend;
pub mod calibration;
pub mod camera_backend;
pub mod cli;
pub mod colormap;
pub mod config;
pub mod config_edit;
pub mod engine;
pub mod engine_classical;
pub mod engine_landmarks;
#[cfg(test)]
mod engine_landmarks_session_tests;
pub mod frame_rate;
pub mod gpu;
pub mod heatmap;
pub mod hotkey;
pub mod landmark_pool;
pub mod logging;
pub mod messages;
pub mod phone;
pub mod pipeline;
#[cfg(test)]
mod pipeline_tests;
pub mod platform;
pub mod qr;
pub mod raw_recorder;
pub mod recorder;
pub mod saved;
pub mod settings_layout;
pub mod settings_model;
pub mod settings_view;
pub mod setup_watch;
pub mod simulate;
pub mod status;
pub mod toml_lite;
pub mod ui;

use std::process::ExitCode;

pub use backend::{
    BackendStatus, BackendUpdate, CalibrationGrade, CalibrationStage, CalibrationSummary, GazeBackend, MarkerColor, PreviewFrame,
    PreviewMarker, ShellClock, TargetMonitor, UiWaker, UnavailableBackend,
};
pub use camera_backend::{CameraBackend, CameraSettings};
pub use config::Config;
pub use simulate::SimulatedBackend;

/// How the shell obtains its gaze source and serves the camera CLI commands.
/// [`DefaultIntegration`] is the real thing (webcam, or the simulator with `--simulate`);
/// tests or experiments can supply their own.
pub trait Integration {
    /// Creates the backend (called once, before any window exists). `simulate` is the
    /// `--simulate` flag; `config` is the loaded config (`[camera]`, `[tracking]`, `[debug]`,
    /// `[simulate]` sections are for the backend; `--record` is already in `config.debug`).
    fn make_backend(&self, simulate: bool, config: &Config) -> Box<dyn GazeBackend>;

    /// `--list-cameras`: human-readable camera names, in index order.
    fn list_cameras(&self) -> Result<Vec<String>, String>;

    /// `--camera-test`: run a diagnostic and print results to stdout. `save_frame`: also save
    /// a frame as PGM there.
    fn camera_test(&self, config: &Config, save_frame: Option<&std::path::Path>) -> ExitCode;

    /// The settings window's "Test camera": a job that opens the configured camera, measures
    /// it for a few seconds and returns a short report (or why it failed). The shell runs it on
    /// its own thread while the backend is stopped, so the camera is free. Default: none.
    fn camera_test_job(&self, config: &Config) -> CameraTestJob {
        let _ = config;
        Box::new(|| Err("Camera test is not available here.".to_string()))
    }
}

/// See [`Integration::camera_test_job`].
pub type CameraTestJob = Box<dyn FnOnce() -> Result<String, String> + Send>;

/// The settings window's short camera test report.
fn camera_test_summary(r: &gaze_capture::DiagnosticsReport) -> String {
    let mut s = format!(
        "{}: {}, opened in {:.1} s.\r\nMeasured {:.1} fps ({} frames skipped by the camera). Brightness {:.0} of 255.",
        r.camera.device.name,
        r.camera.format,
        r.open_time.as_secs_f64(),
        r.measured_fps,
        r.frames_skipped,
        r.mean_brightness
    );
    match &r.face_detection {
        gaze_capture::FaceDetectionStatus::Available(_) => {
            s.push_str(&format!(" Face found in {} of {} checks.", r.frames_with_face, r.frames_checked_for_face));
        }
        gaze_capture::FaceDetectionStatus::Unavailable(e) => s.push_str(&format!(" Face detection unavailable: {e}.")),
        gaze_capture::FaceDetectionStatus::Skipped => {}
    }
    s
}

/// The product: webcam backend by default, the mouse simulator with `--simulate`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultIntegration;

impl Integration for DefaultIntegration {
    fn make_backend(&self, simulate: bool, config: &Config) -> Box<dyn GazeBackend> {
        if simulate {
            Box::new(SimulatedBackend::new(config.simulate.clone()))
        } else {
            // The iPhone input sits beside the webcam; it opens no socket while it is off.
            let webcam: Box<dyn GazeBackend> = Box::new(CameraBackend::new(CameraSettings::from_config(config)));
            Box::new(phone::backend::CombinedBackend::new(
                webcam,
                phone::worker::PhoneEnvironment::from_config(config),
                phone::worker::PhoneSettings::from_config(config),
                config.hotkeys.calibrate.to_string(),
                f64::from(config.calibration.compute_timeout_seconds),
            ))
        }
    }

    fn list_cameras(&self) -> Result<Vec<String>, String> {
        let list = gaze_capture::list_cameras().map_err(|e| format!("cannot list cameras: {e}"))?;
        Ok(list.into_iter().map(|d| d.name).collect())
    }

    fn camera_test(&self, config: &Config, save_frame: Option<&std::path::Path>) -> ExitCode {
        let request = camera_backend::camera_request(&config.camera);
        println!("Testing camera \"{}\" (automatic mode: the largest up to 1920x1080 at 30 fps)...", config.camera.device);
        let options = gaze_capture::DiagnosticsOptions {
            request: gaze_capture::CameraRequest { open_timeout: std::time::Duration::from_secs(10), ..request },
            save_frames: save_frame.map(std::path::Path::to_path_buf),
            ..gaze_capture::DiagnosticsOptions::default()
        };
        match gaze_capture::capture_diagnostics(&options) {
            Ok(report) => {
                println!("{report}");
                if let Some(p) = save_frame {
                    println!("Saved a frame to {}", p.display());
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                let (status, _) = messages::camera_error_status(&e);
                eprintln!("Camera test failed: {e}\n{}", status.describe());
                ExitCode::FAILURE
            }
        }
    }

    fn camera_test_job(&self, config: &Config) -> CameraTestJob {
        let request = camera_backend::camera_request(&config.camera);
        Box::new(move || {
            let options = gaze_capture::DiagnosticsOptions {
                request: gaze_capture::CameraRequest { open_timeout: std::time::Duration::from_secs(10), ..request },
                frames: 30,
                warmup: std::time::Duration::from_secs(1),
                measure_for: std::time::Duration::from_secs(2),
                ..gaze_capture::DiagnosticsOptions::default()
            };
            match gaze_capture::capture_diagnostics(&options) {
                Ok(report) => {
                    tracing::info!("camera test (settings window):\n{report}");
                    Ok(camera_test_summary(&report))
                }
                Err(e) => {
                    let (status, _) = messages::camera_error_status(&e);
                    tracing::warn!("camera test (settings window) failed: {e}");
                    Err(format!("Camera test failed: {e}\r\n{}", status.describe()))
                }
            }
        })
    }
}

static ALLOCATOR_NAME: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// Names the binary's global allocator for the startup log line (the library cannot see the
/// `#[global_allocator]` of the binary). Call before [`run`]; without it the log says "system".
pub fn set_allocator_name(name: &'static str) {
    let _ = ALLOCATOR_NAME.set(name);
}

/// The allocator named with [`set_allocator_name`] ("system" without one).
pub fn allocator_name() -> &'static str {
    ALLOCATOR_NAME.get().copied().unwrap_or("system")
}

/// Shows what the command-line parser returned instead of a command line: help or version text
/// (exit code 0) or a usage error (2). On the console it is printed (help and version to
/// stdout, errors to stderr). Without one (started by double-click or a shortcut) a usage error
/// goes to a message box, so it cannot vanish; help and version have nowhere to go then.
fn report_cli_message(e: &clap::Error, console: bool) -> ExitCode {
    let text = e.render().to_string();
    let code = ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(2));
    if !e.use_stderr() {
        if console {
            print!("{text}");
        }
        return code;
    }
    if console {
        eprint!("{text}");
    } else {
        platform::shell::error_box(&format!("{}\n\nRun it from a terminal with --help for usage.", text.trim_end()));
    }
    code
}

/// `--reset-calibration`: deletes the saved calibration and calibration runs of the tracker the
/// config selects (as the running program would choose it, see [`engine::expected_engine`]),
/// and the iPhone calibration (not the pairing).
/// Refused while gaze-overlay runs, since it would write its runs back; its tray menu does it.
fn reset_calibration_files(config: &Config) -> ExitCode {
    match platform::single_instance::SingleInstance::acquire() {
        Ok(Some(_guard)) => {}
        Ok(None) => {
            eprintln!("gaze-overlay is running: use Reset calibration in its tray menu instead.");
            return ExitCode::FAILURE;
        }
        Err(e) => tracing::warn!("single-instance check failed ({e}); resetting anyway"),
    }
    let model = config.tracking.landmark_model.clone();
    let kind = engine::expected_engine(config.tracking.engine, engine::landmark_loader().is_some(), || {
        engine::find_model_here(model.as_deref()).found.is_some()
    });
    let path = saved::default_path();
    // The iPhone calibration goes too; the iPhone pairing stays.
    let phone_files = phone::store::PhoneFiles::default_location();
    let phone = phone_files.delete_calibration().map(|removed| removed.then(|| phone_files.calibration()));
    match saved::reset_files(&path, kind).and_then(|mut removed| {
        removed.extend(phone?);
        Ok(removed)
    }) {
        Ok(removed) => {
            tracing::info!("--reset-calibration: {} tracker, removed {removed:?}", kind);
            if removed.is_empty() {
                println!("No saved calibration for the {kind} eye tracker; nothing to reset.");
            } else {
                for p in &removed {
                    println!("Removed {}", p.display());
                }
                println!("Calibration reset for the {kind} eye tracker. Start gaze-overlay and calibrate.");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            tracing::error!("--reset-calibration failed: {e}");
            eprintln!("gaze-overlay: could not reset the calibration in {}: {e}", path.parent().map_or_else(String::new, |p| p.display().to_string()));
            ExitCode::FAILURE
        }
    }
}

/// Reports a fatal startup error on every available channel.
fn fatal(msg: &str, console: bool) -> ExitCode {
    tracing::error!("{msg}");
    if console {
        eprintln!("gaze-overlay: {msg}");
    } else {
        platform::shell::error_box(msg);
    }
    ExitCode::FAILURE
}

/// Entry point: parses the command line, sets up logging/config and runs the overlay.
pub fn run(integration: &dyn Integration) -> ExitCode {
    let console = platform::console::attach_parent_console();
    // Parsed only now that the console is attached: clap neither prints nor exits by itself.
    let cli = match cli::parse_args(std::env::args_os().skip(1)) {
        Ok(c) => c,
        Err(e) => return report_cli_message(&e, console),
    };
    let action = cli.action();

    // Before any monitor query or window: all coordinates are physical pixels.
    platform::shell::set_dpi_awareness();

    if action == cli::Command::ListMonitors {
        print!("{}", platform::monitor::describe_monitors(&platform::monitor::enumerate_monitors()));
        return ExitCode::SUCCESS;
    }

    let config_path = cli.config.clone().unwrap_or_else(config::default_config_path);
    let log_dir = config::app_data_dir();
    let log_path = logging::init(&log_dir, console);
    logging::install_panic_hook(platform::tray::emergency_remove);
    tracing::info!("gaze-overlay {} starting (simulate={})", env!("CARGO_PKG_VERSION"), cli.simulate);
    tracing::info!("memory allocator: {}", allocator_name());

    let mut loaded = config::load_or_create(&config_path);
    for note in &loaded.notes {
        tracing::info!("{note}");
    }
    // Command-line settings: in force for this session, never written to config.toml.
    let mut overrides = Vec::new();
    if let Some(dir) = &cli.record {
        tracing::info!("recording calibrations to {}", dir.display());
        loaded.config.debug.record_dir = Some(dir.clone());
        overrides.push(config_edit::KeyEdit::set("debug", "record_dir", config::toml_string(&dir.display().to_string()), "\"\""));
    }
    if let Some(dir) = &cli.record_raw {
        tracing::info!("raw recording of calibrations to {}", dir.display());
        loaded.config.debug.record_raw_dir = Some(dir.clone());
        overrides.push(config_edit::KeyEdit::set("debug", "record_raw_dir", config::toml_string(&dir.display().to_string()), "\"\""));
    }
    if cli.simulate && loaded.config.debug.record_raw_dir.is_some() {
        tracing::warn!("raw recording needs the camera; it is off with --simulate");
    }

    match action {
        cli::Command::ListCameras => {
            return match integration.list_cameras() {
                Ok(list) if list.is_empty() => {
                    println!("No cameras found.");
                    ExitCode::SUCCESS
                }
                Ok(list) => {
                    for (i, name) in list.iter().enumerate() {
                        println!("{i}: {name}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("gaze-overlay: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        cli::Command::CameraTest => return integration.camera_test(&loaded.config, cli.save_frame.as_deref()),
        cli::Command::ResetCalibration => return reset_calibration_files(&loaded.config),
        _ => {}
    }

    let _instance = match platform::single_instance::SingleInstance::acquire() {
        Ok(Some(guard)) => guard,
        Ok(None) => {
            tracing::warn!("another instance is already running");
            if console {
                eprintln!("gaze-overlay is already running (see the tray icon).");
            }
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            tracing::warn!("single-instance check failed ({e}); continuing");
            // Hold nothing; better to run than to refuse.
            let info = app::StartupInfo { loaded, overrides, simulate: cli.simulate, console, log_path };
            return run_app(integration, info);
        }
    };
    let info = app::StartupInfo { loaded, overrides, simulate: cli.simulate, console, log_path };
    run_app(integration, info)
}

fn run_app(integration: &dyn Integration, info: app::StartupInfo) -> ExitCode {
    let console = info.console;
    match app::App::new(info, integration) {
        Ok(app) => app.run(),
        Err(e) => fatal(&format!("cannot start the overlay: {e}"), console),
    }
}
