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
pub mod engine;
pub mod engine_classical;
pub mod frame_rate;
pub mod gpu;
pub mod heatmap;
pub mod hotkey;
pub mod logging;
pub mod messages;
pub mod pipeline;
#[cfg(test)]
mod pipeline_tests;
pub mod platform;
pub mod raw_recorder;
pub mod recorder;
pub mod saved;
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
}

/// The product: webcam backend by default, the mouse simulator with `--simulate`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultIntegration;

impl Integration for DefaultIntegration {
    fn make_backend(&self, simulate: bool, config: &Config) -> Box<dyn GazeBackend> {
        if simulate {
            Box::new(SimulatedBackend::new(config.simulate.clone()))
        } else {
            Box::new(CameraBackend::new(CameraSettings::from_config(config)))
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
    let cli = match cli::parse_args(std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned())) {
        Ok(c) => c,
        Err(e) => {
            if console {
                eprintln!("gaze-overlay: {e}\n\n{}", cli::HELP);
            } else {
                platform::shell::error_box(&format!("{e}\n\nRun from a terminal with --help for usage."));
            }
            return ExitCode::from(2);
        }
    };
    match cli.command {
        cli::Command::Help => {
            println!("{}", cli::HELP);
            return ExitCode::SUCCESS;
        }
        cli::Command::Version => {
            println!("gaze-overlay {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        _ => {}
    }

    // Before any monitor query or window: all coordinates are physical pixels.
    platform::shell::set_dpi_awareness();

    if cli.command == cli::Command::ListMonitors {
        print!("{}", platform::monitor::describe_monitors(&platform::monitor::enumerate_monitors()));
        return ExitCode::SUCCESS;
    }

    let config_path = cli.config.clone().unwrap_or_else(config::default_config_path);
    let log_dir = config::app_data_dir();
    let log_path = logging::init(&log_dir, console);
    logging::install_panic_hook(platform::tray::emergency_remove);
    tracing::info!("gaze-overlay {} starting (simulate={})", env!("CARGO_PKG_VERSION"), cli.simulate);

    let mut loaded = config::load_or_create(&config_path);
    for note in &loaded.notes {
        tracing::info!("{note}");
    }
    if let Some(dir) = &cli.record {
        tracing::info!("recording calibrations to {}", dir.display());
        loaded.config.debug.record_dir = Some(dir.clone());
    }
    if let Some(dir) = &cli.record_raw {
        tracing::info!("raw recording of calibrations to {}", dir.display());
        loaded.config.debug.record_raw_dir = Some(dir.clone());
    }
    if cli.simulate && loaded.config.debug.record_raw_dir.is_some() {
        tracing::warn!("raw recording needs the camera; it is off with --simulate");
    }

    match cli.command {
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
            return run_app(integration, cli.simulate, console, loaded, log_path);
        }
    };
    run_app(integration, cli.simulate, console, loaded, log_path)
}

fn run_app(integration: &dyn Integration, simulate: bool, console: bool, loaded: config::LoadedConfig, log_path: Option<std::path::PathBuf>) -> ExitCode {
    let backend = integration.make_backend(simulate, &loaded.config);
    let info = app::StartupInfo { loaded, simulate, console, log_path };
    match app::App::new(info, backend) {
        Ok(app) => app.run(),
        Err(e) => fatal(&format!("cannot start the overlay: {e}"), console),
    }
}
