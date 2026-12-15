# gaze-overlay

A Windows webcam eye tracker that draws where you are looking as a heatmap. The heatmap
sits in a transparent, click-through, always-on-top window over your game, so people
watching your screen share can see it.

**Set your expectations.** A normal webcam sees only a few pixels of eye movement for the
whole screen. Even after a good calibration the estimate is coarse:

- At best it is off by a few degrees, which is roughly 1/20 to 1/10 of the screen.
- It is worst at the bottom of the screen, where your eyelids cover the iris.
- It gets worse when you move your head a lot after calibrating, and much worse if your
  head was perfectly still during the calibration (see below).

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
3. Read the short intro card. Then follow the dot with your eyes, and let your head turn
   toward each dot a little, the way it naturally does while you play. Stay at your normal
   distance.
   - Don't hold your head perfectly still. The calibration learns how head movement shifts
     the gaze from the small head turns you make while following the dots. Without them,
     the gaze drifts as soon as you move your head later.
   - There are 13 dots and each one shrinks while it is measured.
   - The first dot is in the centre. The app learns your head position there, so look
     straight at it. Until it has found your eyes, the dot pulses without filling and the
     line below it says "Finding your eyes... keep looking at the dot". It starts filling as
     soon as your eyes are found. If they are not found within 10 seconds
     (`[calibration] reference_timeout_seconds`), the calibration stops with "Couldn't find
     your eyes"; open the preview (Ctrl+Alt+P) to see what the camera sees.
4. A result card shows a grade and the typical error, for example "about 1/25 of the screen".
   The error is measured on dots left out of the fit, so it is a realistic estimate rather
   than a best case.
   - For a Fair or Poor grade, the card says what to improve. Fix it and press Ctrl+Alt+C
     again.
   - Press Esc or Ctrl+Alt+C at any time to cancel. Your previous calibration is kept.

The calibration is saved to `%APPDATA%\gaze-overlay\calibration.bin` and loaded on the next
start. It only applies to the same eye tracker (see "Eye tracker" below), camera, camera
resolution and monitor resolution. If any of those change, calibrate again: the app shows the
usual "Not calibrated yet" banner and the log says why. Also calibrate again after big changes
in lighting, seating, or glasses. Calibrations saved by earlier versions count as made by the
classical tracker.

A calibration made before the camera mode became automatic (at 1280x720) does not match the
new 1080p frames. The app then shows the usual "Not calibrated yet" banner and logs why.
Calibrate once more.

### Camera mode

The app picks the camera mode itself:

1. It takes the largest mode up to 1920x1080 that runs at 30 fps. A Logitech C920 gets
   1080p at 30, not 720p and not its 2304x1536 mode at 2 fps.
2. If no mode reaches 30 fps, it takes the largest one at 24 fps or more. Failing that, it
   takes the fastest.
3. At the same size and rate, an uncompressed format (NV12, then YUY2) beats MJPG. MJPG costs
   CPU to decode and adds blocky artifacts around the eyes.

The log says which mode was opened. A few seconds later it reports the frame rate the camera
actually delivers, measured on the camera's own clock, and again whenever that rate changes
noticeably. The preview readout starts with the size and that rate, for example
`1920x1080 30 fps`.

Many webcams halve their frame rate in dim light because they need longer exposures. If the
rate stays below 24 fps for 5 seconds, the log has a warning. More light on your face usually
brings it back to 30.

Older config files may still contain `[camera] width`, `height` and `fps`. They are ignored,
with one line in the log, and you can delete them.

### Eye tracker

The app has room for two eye trackers, chosen with `[tracking] engine`:

- **`"landmarks"`** follows a face-landmark model (MediaPipe Face Mesh through Windows ML)
  and copes better when you turn your head toward the dots. It needs the model file, by default
  `models\face_landmark_detector.winml.onnx` in the app's folder (or in the current folder);
  `[tracking] landmark_model` points elsewhere. **This build does not include it yet.**
- **`"classical"`** is the original tracker: a head anchor between the eyes, pupil fits and a
  nose-based head-rotation correction. It needs no model file.
- **`"auto"`** (the default) uses the landmark tracker when its model is found and loads, and
  the classical one otherwise. In this build that is always the classical one, without a
  banner.

If `"landmarks"` is set but cannot run (not in the build, model missing, or model fails to
load), the app uses the classical tracker, shows a short banner, and logs the reason. The log
and the camera preview readout always name the tracker in use, for example
`1920x1080 30 fps · classical · anchor 0.91 …`. Each tracker needs its own calibration.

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
| Ctrl+Alt+P | Camera preview, with the face box, eye regions, pupils and a readout of the capture size, measured frame rate and tracking quality. It sits in the bottom-right corner above the taskbar, a quarter of the screen height tall (`[overlay] preview_height`). |
| Ctrl+Alt+Q | Quit. |

- **Tray menu:** right-click the icon for Calibrate, Show heatmap, Camera preview, Open config
  folder and Quit.
- **Tray tooltip:** always shows the current state, such as Tracking, No face in view, Needs
  calibration, Paused (camera off), or a camera problem.
- **Camera use:** the camera is only on while something needs it: the heatmap, the preview,
  or a calibration.

## Configuration

Edit `%APPDATA%\gaze-overlay\config.toml` and restart the app. Every key is documented in
the file. Invalid values fall back to the default with a warning.

Only the settings you are expected to choose are set in a new file: the monitor, opacity,
colormap, hotkeys, camera and eye tracker. Every other key is listed commented out with its
current default, for example `# face_box_eye_y = 0.425`. A commented-out key follows the
app's built-in default, which an update may improve. To change one, delete the `#` and the
space after it. The most useful keys:

- **`[overlay]`**
  - `monitor`: which screen to cover (see `--list-monitors`).
  - `opacity` and `colormap`: how the heatmap looks.
  - `show_gaze_ring`: also draw a small ring at the current gaze point.
  - `preview_height`: camera preview height as a fraction of the screen height (default
    0.25, range 0.1 to 0.6). It is never wider than 45% of the screen.
- **`[heatmap]`**
  - `decay_seconds`: how long heat lingers.
  - `fixation_seconds`: how long a steady look takes to reach the warm part of the colour
    map (default 1 s). A 1 s fixation shows at 75% of the colour scale, a 0.2 s glance at
    about 40%, and a long stare approaches the hot end without flattening to white. Lower it
    for a hotter map, raise it for a cooler one. The colour no longer depends on `intensity`,
    which now only affects where the faint edge fades out (with `threshold`).
  - `min_sigma` / `max_sigma`: blob size limits.
- **`[camera]`**
  - `device`: `"default"`, an index from `--list-cameras`, or part of the camera's name.
  - The capture mode is not a setting. See "Camera mode" below.
- **`[tracking]`**
  - `engine`: `"auto"`, `"landmarks"` or `"classical"` (see "Eye tracker" above).
  - `landmark_model`: path of the landmark model file; empty means the default location.
  - `smoothing`: how much the gaze point is smoothed.
  - `min_confidence`: hide low-confidence estimates.
  - `covariance_scale`: makes the blobs wider or narrower.
  - `face_detect_hz`: how often Windows face detection runs.
  - `parallax_gain`, `max_parallax_shift` and `use_parallax`: the head-rotation correction
    (see "Gaze jitters or swims when you move your head" below).
  - Plus low-level thresholds of the classical tracker, explained in the file.
- **`[calibration]`**
  - `reference_timeout_seconds`: how long the first dot waits for your eyes (default 10 s).
- **`[debug]`**
  - `record_dir`: record calibrations for diagnosis (see Troubleshooting).
  - `record_raw_dir` and `record_raw_max_mb`: save every camera frame of each calibration
    (see "Raw recording" under Troubleshooting).
- **`[hotkeys]`**: change any of the hotkeys.

The log is `%APPDATA%\gaze-overlay\gaze-overlay.log`. Set `GAZE_LOG=debug` for more detail.

New keys added in an update take their defaults without any warning, so an existing
`config.toml` keeps working. It does not show the new keys, though. To get every new key
documented in the file, rename the old file and restart.

Files written by earlier versions set every key, which used to freeze the defaults of that
day. When the app loads such a file (it lacks the new file's first line), a tuning key that
still holds exactly a value an earlier version wrote there is treated as unset and follows the
current default. For example, `face_box_eye_y = 0.36` becomes 0.425. A value you changed is
kept. The log lists the affected keys, and any default that changed, in one line at every
start. Delete or rename the old file to stop it.

### Command line

```
gaze-overlay [--simulate] [--config <PATH>] [--record <DIR>] [--record-raw <DIR>]
gaze-overlay --list-monitors | --list-cameras | --camera-test [--save-frame <FILE.pgm>]
```

- **`--simulate`:** gaze follows the mouse, with no camera. Use it to check the overlay and
  your Discord setup.
- **`--record <DIR>`:** for this run, record each calibration and the 30 s after it.
- **`--record-raw <DIR>`:** for this run, save every camera frame of each calibration,
  colour included (see "Raw recording" below). It takes precedence over `--record`.
- **`--camera-test`:** opens the camera, lets it settle for 1.5 s, then measures for 3 s
  (longer if few frames arrive). The answers come first:
  - the camera and the format it chose;
  - the frame rate on the camera's own clock, after start-up;
  - how often a face was found, and the brightness.

  The camera's full list of native formats follows under "Details", one line per pixel
  format.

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
- During calibration, let your head turn toward the dots a little instead of holding it
  still.
- Open the preview (Ctrl+Alt+P) and check that the green face box and both yellow eye boxes
  sit on your face. If the eye boxes are off, adjust `face_box_eye_y` and `face_box_eye_dx`
  in `[tracking]` (classical tracker; remove the `#` in front of them first).

### Gaze jitters or swims when you move your head

The tracker corrects for head rotation by watching your nose. That correction is strong: a
small error in where it sees the nose moves the gaze point a lot. On a real webcam the nose
is expected to be much noisier than on the synthetic faces it was tuned on, so this is the
first thing to adjust. All three keys are in `[tracking]`:

- Lower `parallax_gain`, for example to `0.5`. `1.0` is the full correction and `0.0` turns it
  off. This takes effect on restart, without recalibrating.
- If that is not enough, set `use_parallax = false`, restart and calibrate again. This
  ignores head rotation completely. The gaze then stays steadier, but it shifts when you turn
  your head.
- `max_parallax_shift` (default `1.0`, a fraction of the screen) caps how far the correction
  may move the gaze. Turning toward a screen corner needs about `0.5`, so lowering it to that
  limits the damage of a badly tracked nose without changing normal use.

### Recording a session for diagnosis

Run with `--record C:\gaze-rec`, or set `[debug] record_dir`, then calibrate. Each
calibration creates a folder that contains:

- `frames.csv`: one row per camera frame, with a header. It holds the target, tracking
  state, quality numbers, eye features, the raw gaze and the emitted estimate.
- Every Nth camera frame as a `.pgm` image.
- `session.txt`: the settings used.

Recording continues for 30 s after the calibration ends. Total disk use is capped by
`record_max_mb` (default 500 MB).

### Raw recording

Run with `--record-raw D:\gaze-raw`, or set `[debug] record_raw_dir`, then calibrate. This
is meant for offline replay and tuning. It differs from `--record` in four ways:

- Every frame is saved, from the intro card to the result card.
- A calibration never stops early in this mode. All 13 dots are shown even if your eyes are
  not found, so the data is complete. The result card may then say the fit failed.
- The camera's colour planes are saved too.
- A banner at startup and a small red-edged tag in the top-left corner during calibration
  say that recording is on, and where. The log ends each run with
  `raw recording finished: ... folder <path>`.

Each calibration creates a `gaze-raw-<UTC date and time>` folder that contains:

- `frame-NNNNNN.pgm`: the gray (luma, Y) image at full resolution. `NNNNNN` is the camera
  frame number.
- `frame-NNNNNN.u.pgm` and `frame-NNNNNN.v.pgm`: the colour planes (Cb and Cr) at half width
  and half height, rounded up. Each value is the camera's raw value, where 128 means no
  colour, and each sample covers a 2x2 block of luma pixels. They are missing for cameras
  that deliver RGB.
- `frames.csv`: one row per saved frame. It has the same columns as the `--record` CSV, plus:
  - `phase`: intro, travel, wait_reference, collect or computing;
  - the dot shown (`dot_index`, `dot_x`, `dot_y`);
  - the arrival time and the camera's own timestamp;
  - frames dropped by the tracker and by the disk queue;
  - whether face detection ran on this frame;
  - the colour file names.
- `metadata.txt`, which records:
  - the camera, its format, the frame size and the monitor size;
  - the dot order and timings, and a timeline of what the screen showed when;
  - this file layout;
  - the totals (frames saved and dropped, bytes, why the recording stopped).

Frames are written on a separate thread, so a slow disk never stalls tracking.

- **Size:** at 1920x1080 a frame with its colour planes is 3.1 MB. At 30 fps that is about
  93 MB/s, or about 2.8 GB for a 30-second run.
- **A slow disk:** at most about 1 second of frames (96 MB) waits in memory. Beyond that,
  frames are dropped and counted, in the CSV and in `metadata.txt`. A disk that sustains
  100 MB/s, such as any SSD, keeps up.
- **Cap:** each run is capped at `record_raw_max_mb`, default 4000 MB (about 45 s at 1080p).
  Recording stops cleanly at the cap and says so in the log.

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

- **Accuracy on synthetic faces:** across 20 seeds (10 at 480p, 10 at 720p) with a head
  that sways and turns toward what it looks at, the error on held-out gaze points averages
  about 6% of the screen, and the worst seed stays under 9%. These are numbers for rendered
  faces, not a prediction for a real webcam. Real video is noisier, so expect worse.
- Headless end-to-end tests run the real calibration flow (intro, 13 dots, fit) through
  the pipeline and the camera thread's command handling. They check:
  - accuracy on held-out gaze points;
  - reloading the saved file;
  - rejection of a mismatched file;
  - that a cancelled or failed calibration keeps the previous one;
  - that a fit finishing after the result card gave up waiting is thrown away.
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
   3. Calibrate with Ctrl+Alt+C, letting your head turn a little toward each dot.
   4. Look at the screen corners and check the blob follows.
   5. Keep your eyes on one point and turn your head slowly. If the blob jitters or wanders,
      lower `parallax_gain` (see "Gaze jitters or swims when you move your head").
   6. Keep the recording folder and `gaze-overlay.log` if anything looks wrong. The log has
      the calibration's error both ways ("held-out (LOTO)" and "nested").
