// No console window when launched normally; `--help`/`--list-monitors` attach to the parent
// terminal's console instead (see `platform::console`).
#![cfg_attr(not(test), windows_subsystem = "windows")]

fn main() -> std::process::ExitCode {
    // The camera integrator replaces `DefaultIntegration` with an `Integration` whose
    // `make_backend` returns the real `GazeBackend` (see `gaze_overlay::backend`).
    gaze_overlay::run(&gaze_overlay::DefaultIntegration)
}
