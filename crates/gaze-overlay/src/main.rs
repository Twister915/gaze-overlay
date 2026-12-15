// No console window when launched normally; `--help`/`--list-monitors` attach to the parent
// terminal's console instead (see `platform::console`).
#![cfg_attr(not(test), windows_subsystem = "windows")]

// The app's allocator: mimalloc, statically linked. Set here (not in the library) so the
// library crates' tests keep the system allocator.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> std::process::ExitCode {
    gaze_overlay::set_allocator_name("mimalloc");
    // The camera integrator replaces `DefaultIntegration` with an `Integration` whose
    // `make_backend` returns the real `GazeBackend` (see `gaze_overlay::backend`).
    gaze_overlay::run(&gaze_overlay::DefaultIntegration)
}
