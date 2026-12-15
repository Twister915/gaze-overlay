# gaze-overlay

A Windows webcam eye tracker that draws where you are looking as a heatmap. The heatmap
sits in a transparent, click-through, always-on-top window over your game, so people
watching your screen share can see it.

**Set your expectations.** A normal webcam sees only a few pixels of eye movement for the
whole screen. Even after a good calibration the estimate is coarse:

- At best it is off by a few degrees, which is roughly 1/20 to 1/10 of the screen.
- It is worst at the bottom of the screen, where your eyelids cover the iris.
- It gets worse when you move your head a lot after calibrating.

That is why the overlay draws a soft probability blob, not a crosshair. It shows the
area you are looking at, not the exact pixel.

## Requirements

- Windows 10 or 11, and a GPU with DirectX 12.
- A webcam, ideally 720p, at about eye level, with your face lit from the front.
- Windows face detection (`Windows.Media.FaceAnalysis`). Windows "N" editions need the
  Media Feature Pack. Without it the app assumes your face is in the middle of the frame.
- To build: Rust (edition 2024; developed on nightly 1.102).

Build the release binary:

```
cargo build --release -p gaze-overlay
```

The output is `target\release\gaze-overlay.exe`, a single file with no installer. To build
at low priority while something else is running, use
`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lowprio.ps1 build --release -p gaze-overlay`.

## First run and calibration

1. Start `gaze-overlay.exe`. A tray icon appears.
   - A first run creates `%APPDATA%\gaze-overlay\config.toml`.
   - The camera turns on and the banner says **Not calibrated yet**.
2. Sit as you normally play, about an arm's length from the screen. Press **Ctrl+Alt+C**.
3. Read the short intro card. Then follow the dot with your eyes. Keep your head roughly
   still.
   - There are 13 dots and each one shrinks while it is measured.
   - The first dot is in the centre. The app learns your head position there, so look
     straight at it.
4. A result card shows a grade and the typical error, for example "about 1/25 of the screen".
   - For a Fair or Poor grade, the card says what to improve. Fix it and press Ctrl+Alt+C
     again.
   - Press Esc or Ctrl+Alt+C at any time to cancel. Your previous calibration is kept.

The calibration is saved to `%APPDATA%\gaze-overlay\calibration.bin` and loaded on the next
start. It only applies to the same camera, camera resolution and monitor resolution. If
any of those change, calibrate again. Also calibrate again after big changes in lighting,
seating, or glasses.

## Showing it on Discord

- In Discord's "Share your screen" dialog, pick the **Screens** tab and choose the **whole
  monitor**. Do not pick the game's window: a window share does not include the overlay.
- Run the game in **borderless windowed** (or windowed) mode. Exclusive fullscreen hides
  every overlay, including this one.
- If Discord (or OBS) is using your webcam for video, this app cannot open it. Turn your
  camera off there.

## Controls

| Hotkey | Action |
|---|---|
| Ctrl+Alt+C | Calibrate. Press again or Esc to cancel. |
| Ctrl+Alt+H | Show/hide the heatmap. Hiding it turns the camera off. |
| Ctrl+Alt+P | Camera preview, with the face box, eye regions, pupils and a quality readout. |
| Ctrl+Alt+Q | Quit. |

- **Tray menu:** right-click the icon for Calibrate, Show heatmap, Camera preview, Open config
  folder and Quit.
- **Tray tooltip:** always shows the current state, such as Tracking, No face in view, Needs
  calibration, Paused (camera off), or a camera problem.
- **Camera use:** the camera is only on while something needs it: the heatmap, the preview,
  or a calibration.

## Configuration

Edit `%APPDATA%\gaze-overlay\config.toml` and restart the app. Every key is documented in
the file. Invalid values fall back to the default with a warning. The most useful keys:

- **`[overlay]`**
  - `monitor`: which screen to cover (see `--list-monitors`).
  - `opacity` and `colormap`: how the heatmap looks.
  - `show_gaze_ring`: also draw a small ring at the current gaze point.
- **`[heatmap]`**
  - `decay_seconds`: how long heat lingers.
  - `min_sigma` / `max_sigma`: blob size limits.
- **`[camera]`**
  - `device`: `"default"`, an index from `--list-cameras`, or part of the camera's name.
  - `width`, `height` and `fps`: the preferred mode (default 1280x720 at 30).
- **`[tracking]`**
  - `smoothing`: how much the gaze point is smoothed.
  - `min_confidence`: hide low-confidence estimates.
  - `covariance_scale`: makes the blobs wider or narrower.
  - `face_detect_hz`: how often Windows face detection runs.
  - Plus low-level tracker thresholds, explained in the file.
- **`[debug]`**
  - `record_dir`: record calibrations for diagnosis (see Troubleshooting).
- **`[hotkeys]`**: change any of the hotkeys.

The log is `%APPDATA%\gaze-overlay\gaze-overlay.log`. Set `GAZE_LOG=debug` for more detail.

### Command line

```
gaze-overlay [--simulate] [--config <PATH>] [--record <DIR>]
gaze-overlay --list-monitors | --list-cameras | --camera-test [--save-frame <FILE.pgm>]
```

- **`--simulate`:** gaze follows the mouse, with no camera. Use it to check the overlay and
  your Discord setup.
- **`--record <DIR>`:** for this run, record each calibration and the 30 s after it.
- **`--camera-test`:** opens the camera for about 2 seconds, runs face detection, and prints
  the frame rate, brightness and face results.

## Troubleshooting

### The overlay doesn't show

- Run the game borderless-windowed, not exclusive fullscreen.
- Check `[overlay] monitor` against `--list-monitors`.
- Try `--simulate`. If a blob follows the mouse, the overlay works and the problem is
  tracking.
- In Discord, share the whole screen, not the game window.

### "Camera is busy in another app"

Discord, OBS, Teams or a browser tab is using the webcam. Turn the video off there. The app
retries every 2 seconds.

### "Windows is blocking the camera"

Go to Settings > Privacy & security > Camera and allow **desktop apps** to use the camera.

### Poor accuracy

- Light your face from the front, and don't sit with a bright window behind you.
- Sit closer, and put the camera at eye level, centred above the screen.
- Avoid glare on glasses.
- Calibrate again whenever you change position.
- Open the preview (Ctrl+Alt+P) and check that the green face box and both yellow eye boxes
  sit on your face. If the eye boxes are off, adjust `face_box_eye_y` and `face_box_eye_dx`
  in `[tracking]`.

### Recording a session for diagnosis

Run with `--record C:\gaze-rec`, or set `[debug] record_dir`, then calibrate. Each
calibration creates a folder that contains:

- `frames.csv`: one row per camera frame, with a header. It holds the target, tracking
  state, quality numbers, eye features, the raw gaze and the emitted estimate.
- Every Nth camera frame as a `.pgm` image.
- `session.txt`: the settings used.

Recording continues for 30 s after the calibration ends. Total disk use is capped by
`record_max_mb` (default 500 MB).

## How it works

A worker thread, running just below normal priority, does the tracking:

1. It reads grayscale frames from the webcam through Media Foundation (`gaze-capture`).
2. It finds the face with the built-in Windows face detector about 6 times a second, and
   immediately whenever tracking is lost.
3. `gaze-core` follows a skin patch between the eyes. It locates both irises to sub-pixel
   precision and turns their offset from that anchor into head-compensated features.
4. A per-user ridge regression, fitted during the 13-dot calibration, maps the features to
   a screen position. A Kalman filter smooths the result, and a covariance tells the overlay
   how wide to draw the blob.
5. The UI thread splats each estimate as a Gaussian into a decaying heat buffer and composites
   it with wgpu (DirectX 12, DirectComposition, premultiplied alpha). The window is
   transparent to clicks and never takes focus.

Dependencies are kept minimal:

- `wgpu`: rendering.
- `windows`: Win32 and WinRT (Media Foundation camera capture, the WinRT face detector,
  the layered/click-through window, tray icon, hotkeys, monitors, GDI text, waitable timers,
  thread priority). It is pinned to the exact version `wgpu` already uses, so it adds no
  crate to the build.
- `thiserror`: error types.
- `tracing` and `tracing-subscriber`: logging.
- `toml`: parsing the config file only.

## What has and hasn't been tested

The whole tracking and calibration chain has only been validated on **synthetic** faces
(`gaze_core::synth`), not on a real person. Here is the coverage:

- A headless end-to-end test runs the real calibration flow (intro, 13 dots, fit) through
  the pipeline. It checks:
  - accuracy on held-out gaze points;
  - reloading the saved file;
  - rejection of a mismatched file;
  - that a cancelled or failed calibration keeps the previous one.
- Camera capture, face detection and the GPU overlay have unit tests where possible.
- Real hardware (camera, GPU, window) is only covered by `#[ignore]`d tests that must be run
  by hand.

Expect the first real sessions to need tuning in `[tracking]`.

## First live run checklist

Close the game first, and run each step from a terminal in the repo:

1. `target\release\gaze-overlay.exe --list-monitors`: check the monitor indices.
2. `target\release\gaze-overlay.exe --simulate`:
   - a blob should follow the mouse;
   - clicks should pass through;
   - the game and Discord screen share should show it;
   - quit with Ctrl+Alt+Q.
3. GPU tests:
   `cargo test -p gaze-overlay --lib gpu::gpu_tests -- --ignored --test-threads=1`
   (`offscreen_heatmap_render_pixels`, `hidden_window_surface_offers_premultiplied_alpha`).
4. `target\release\gaze-overlay.exe --list-cameras`: your webcam should be listed.
5. `target\release\gaze-overlay.exe --camera-test --save-frame test.pgm`:
   - check the frame rate, the brightness, and that a face was found;
   - open `test.pgm` and `test-face.pgm`.
6. Camera tests:
   `cargo test -p gaze-capture --test hardware -- --ignored --nocapture --test-threads=1`.
7. A real calibration, recorded:
   1. `target\release\gaze-overlay.exe --record C:\gaze-rec`.
   2. Open the preview with Ctrl+Alt+P and check the face and eye boxes.
   3. Calibrate with Ctrl+Alt+C.
   4. Look at the screen corners and check the blob follows.
   5. Keep the recording folder if anything looks wrong.
