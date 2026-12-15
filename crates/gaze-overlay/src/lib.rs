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
pub mod cli;
pub mod colormap;
pub mod config;
pub mod gpu;
pub mod heatmap;
pub mod hotkey;
pub mod logging;
pub mod platform;
pub mod simulate;
pub mod toml_lite;
pub mod ui;

// Not used by the shell yet: the integrator wires the real camera pipeline through
// `Integration::make_backend` using these crates, then removes the placeholder lines.
use gaze_capture as _;
use gaze_core as _;

use std::process::ExitCode;

pub use backend::{
    BackendStatus, BackendUpdate, CalibrationGrade, CalibrationSummary, GazeBackend, MarkerColor, PreviewFrame, PreviewMarker,
    TargetMonitor, UiWaker, UnavailableBackend,
};
pub use config::Config;
pub use simulate::SimulatedBackend;

/// How the shell obtains its gaze source and serves the camera CLI commands. Implemented by
/// whoever integrates the camera pipeline; [`DefaultIntegration`] has only the simulator.
pub trait Integration {
    /// Creates the backend (called once, before any window exists). `simulate` is the
    /// `--simulate` flag; `config` is the loaded config (`[camera]`, `[tracking]`,
    /// `[simulate]` sections are for the backend).
    fn make_backend(&self, simulate: bool, config: &Config) -> Box<dyn GazeBackend>;

    /// `--list-cameras`: human-readable camera names.
    fn list_cameras(&self) -> Result<Vec<String>, String> {
        Err("camera support is not integrated yet".to_string())
    }

    /// `--camera-test`: run a diagnostic and print results to stdout.
    fn camera_test(&self, _config: &Config) -> ExitCode {
        eprintln!("camera support is not integrated yet");
        ExitCode::FAILURE
    }
}

/// Integration with the simulator only; without `--simulate` the overlay runs with an
/// [`UnavailableBackend`] that reports the missing camera pipeline.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultIntegration;

impl Integration for DefaultIntegration {
    fn make_backend(&self, simulate: bool, config: &Config) -> Box<dyn GazeBackend> {
        if simulate {
            Box::new(SimulatedBackend::new(config.simulate.clone()))
        } else {
            Box::new(UnavailableBackend::new("camera pipeline not integrated yet - run with --simulate"))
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

    let loaded = config::load_or_create(&config_path);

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
        cli::Command::CameraTest => return integration.camera_test(&loaded.config),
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
