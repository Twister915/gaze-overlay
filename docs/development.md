# gaze-overlay development notes

The configuration file and command line, recordings for diagnosis, how the tracker works, its
dependencies, what has and has not been tested, and a checklist for a first live run. For
requirements, building, calibration, the settings window and troubleshooting, see the
[user guide](guide.md). Back to the [README](../README.md).

## Configuration file and command line (developer route)

Everything in the settings window is also a key in `%APPDATA%\gaze-overlay\config.toml`, and
editing the file directly still works (restart the app afterwards). Every key is documented in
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
  - `uncertainty_dimming` ("Dim uncertain estimates" in the settings window, default 0.33):
    how much fainter an uncertain estimate is drawn. An uncertain estimate is always drawn as a
    wider blob; 0 means that is all, 1 means the same heat is spread over the wider blob, so
    it gets much fainter. Before this setting the behaviour was 1, which made the landmark
    tracker's heatmap almost invisible: its live blobs are about 2.4 times the minimum size
    in each direction, so a 1 s look reached only 0.17 of the colour scale and a long stare
    0.39, mostly below the visibility threshold. At 0.33 those are 0.56 and 0.79 (the
    smallest blob: 0.76 and 0.90, the largest: 0.40 and 0.67). When a calibration is
    installed the log gives the blob size the tracker produces (`gaze blob sigma ... px`).
  - `min_sigma` / `max_sigma`: blob size limits.
- **`[camera]`**
  - `device`: `"default"`, an index from `--list-cameras`, or part of the camera's name.
  - The capture mode is not a setting. See [Camera mode](guide.md#camera-mode) in the guide.
- **`[tracking]`**
  - `engine`: `"auto"`, `"landmarks"` or `"classical"` (see [Eye tracker](guide.md#eye-tracker) in the guide).
  - `landmark_model`: path of the landmark model file; empty means the default location.
  - `posture_model`: `"steady"` (default) or `"sharp"` (see
    [Head movement setting](guide.md#head-movement-setting) in the guide).
  - `smoothing`: how much the gaze point is smoothed.
  - `min_confidence`: hide low-confidence estimates.
  - `covariance_scale`: makes the blobs wider or narrower.
  - `face_detect_hz`: how often Windows face detection runs (the landmark tracker needs it
    only to find the face).
  - `use_parallax`: whether the calibration uses head rotation (both trackers).
  - `parallax_gain` and `max_parallax_shift`: the classical tracker's head-rotation
    correction (see
    [Gaze jitters or swims when you move your head](guide.md#gaze-jitters-or-swims-when-you-move-your-head)
    in the guide).
  - `calibration_min_confidence` and `calibration_min_points` apply to both trackers.
    `calibration_max_error` applies to the classical one only: the landmark tracker refuses a
    calibration only when it is no better than a guess, and grades the rest.
  - Plus low-level thresholds of the classical tracker, explained in the file and marked
    "classical engine only" there: `anchor_lost_ncc`, `anchor_good_ncc`, `min_eye_quality`,
    `blink_ratio`, `reference_frames`, `face_box_eye_y` and `face_box_eye_dx`. The landmark
    tracker uses its own values for these.
- **`[calibration]`**
  - `reference_timeout_seconds`: how long the first dot waits for your eyes (default 10 s).
  - `head_movement_seconds`: the last step of a landmark calibration (default 10 s, 0 = off).
- **`[debug]`**
  - `record_dir`: record calibrations for diagnosis (see
    [Recording a session for diagnosis](#recording-a-session-for-diagnosis) below).
  - `record_raw_dir` and `record_raw_max_mb`: save every camera frame of each calibration
    (see [Raw recording](#raw-recording) below).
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

Run it from a terminal (Command Prompt or PowerShell): the output appears there. This is
the output of `gaze-overlay --help` (`-h` gives a shorter summary, `/?` works too):

```text
Webcam gaze heatmap overlay: transparent, click-through and always on top.
Without options it runs in the tray and draws where you look. Double-click
the tray icon for the settings window; the options below are for developers.

Usage: gaze-overlay [OPTIONS]

Options:
      --simulate
          Gaze follows the mouse cursor, no camera needed: checks the overlay and a
          screen share. Cannot be combined with the camera commands or the recording
          options.

      --config <PATH>
          Use this config file instead of %APPDATA%\gaze-overlay\config.toml

      --record <DIR>
          Record each calibration and the 30 s after it into a new folder in DIR: a
          CSV of per-frame tracking data plus every Nth camera frame as a PGM image,
          for offline diagnosis. Overrides [debug] record_dir.

      --record-raw <DIR>
          Save EVERY camera frame of each calibration run (gray image and colour
          planes as PGM, a CSV row per frame, metadata) into a new folder in DIR; the
          run never stops early. Capped at 4 GB per run ([debug] record_raw_max_mb).
          For offline replay. Overrides [debug] record_raw_dir. Cannot be combined
          with --record.

      --list-monitors
          Print monitor indices for [overlay] monitor = N, then exit

      --list-cameras
          Print available cameras, then exit

      --camera-test
          Run a camera and face-detection check, then exit: opens the camera, lets it
          settle for 1.5 s and measures for 3 s. Reports the camera and format chosen,
          the frame rate on the camera's own clock, how often a face was found and the
          brightness, then the camera's native formats.

      --save-frame <FILE>
          With --camera-test: also save the first camera frame as FILE (PGM image),
          and the last one with a face next to it with a -face suffix.

      --reset-calibration
          Forget the calibration of the tracker in use, then exit: deletes its
          calibration.bin and calibration-samples.bin (every calibration run). The tray
          menu's Reset calibration does the same while running. Use it after moving the
          camera, then calibrate again.

  -h, --help
          Print help (see a summary with '-h')

  -V, --version
          Print version

Hotkeys (defaults; change them in the settings window):
  Ctrl+Alt+C  calibrate (again to cancel; Esc also cancels while calibrating)
  Ctrl+Alt+R  quick re-centre (three dots; landmark tracker)
  Ctrl+Alt+H  show/hide heatmap
  Ctrl+Alt+P  show/hide camera preview
  Ctrl+Alt+Q  quit

Files:
  Config:      %APPDATA%\gaze-overlay\config.toml (created on first start; the settings
               window writes it; every key documented in it)
  Calibration: %APPDATA%\gaze-overlay\calibration.bin, and calibration-samples.bin
               (the eye tracker's calibration runs; tray menu: Reset calibration)
  Log:         %APPDATA%\gaze-overlay\gaze-overlay.log (set GAZE_LOG=debug for more)
  Eye model:   models\face_landmark_detector.winml.onnx next to gaze-overlay.exe
```

A mistyped option is refused with a suggestion (exit code 2), for example `--simulat`
suggests `--simulate`. Started without a terminal, for example from a shortcut, the app
shows the same message in a message box. Combinations that cannot work are refused too:
two of `--list-monitors`, `--list-cameras`, `--camera-test` and `--reset-calibration`;
`--save-frame` without `--camera-test`; `--record` with `--record-raw`; `--simulate` with
the camera commands or a recording option; and `--reset-calibration` with `--simulate` or a
recording option. The config file may still set both `record_dir` and
`record_raw_dir`; the raw recording then wins, as before.

`--camera-test` lists the camera's native formats under "Details", one line per pixel
format, after the answers.

Three things exist only here, for developers: that full format listing, `--save-frame` and
`--config <PATH>`. Everything else has a control in the settings window: `--simulate` is the
Demo mode tab, `--record` and `--record-raw` the Recording tab, `--list-monitors` and
`--list-cameras` the drop-downs on the Display and Camera tabs, `--camera-test` the Test
camera button, `--reset-calibration` the Reset calibration button.

`--reset-calibration` resets the tracker the config selects (the landmark tracker when its
model is found, unless `[tracking] engine = "classical"`) and leaves the other tracker's
calibration alone. It refuses while gaze-overlay is running; use the tray menu then.

## Recordings for diagnosis

### Recording a session for diagnosis

Run with `--record C:\gaze-rec`, or set `[debug] record_dir`, then calibrate. Each
calibration creates a folder that contains:

- `frames.csv`: one row per camera frame, with a header. It holds the target, tracking
  state, quality numbers, eye features, the raw gaze and the emitted estimate. After
  `frame_file` come `engine` (the tracker) and the landmark tracker's columns: `lm_presence`,
  the iris offset per eye (`lm_iris_h_l`, `lm_iris_v_l`, `lm_iris_h_r`, `lm_iris_v_r`, in eye
  widths), `lm_iris_conf_l` and `lm_iris_conf_r`, `lm_open_l` and `lm_open_r`, `lm_yaw`,
  `lm_pitch` and `lm_roll` (radians), `lm_eye_span` (pixels between the outer eye corners) and
  `lm_head_x`, `lm_head_y` (fractions of the frame). `_l` is the eye on the image's left. With
  the classical tracker the `lm_` columns are empty. With the landmark tracker the classical
  feature and match columns (`anchor_ncc`, `nose_ncc`, `eye_quality_*`, `eye_offset_*` and
  so on) are empty.
- Every Nth camera frame as a `.pgm` image.
- `session.txt`: the settings used, including the tracker.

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
  - `phase`: intro, travel, wait_reference, collect, posture (the last step; the dot columns
    hold the dot looked at while the head moves), touchup (a quick re-centre's dots, recorded
    in a folder of their own) or computing;
  - the dot shown (`dot_index`, `dot_x`, `dot_y`);
  - the arrival time and the camera's own timestamp;
  - frames dropped by the tracker and by the disk queue;
  - whether face detection ran on this frame;
  - the colour file names.
- `metadata.txt`, which records:
  - the tracker, the camera, its format, the frame size and the monitor size;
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

   With the landmark tracker, `gaze-landmarks` replaces steps 3 and 4: a face-mesh model
   (Windows ML) gives eyelids, irises and head pose; the tracker follows the face from its own
   previous mesh, so Windows face detection runs only to find the face and once a second as a
   check. Its own calibration fit maps those measurements (and the look of each eye) to the
   screen, fitted on all calibration runs of the same set-up together.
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
- `clap`: command-line parsing (without colour output).
- `mimalloc`: the app's memory allocator (the log names it at startup). Its C source is
  compiled during `cargo build` with the MSVC compiler the Rust toolchain already uses (through
  the `cc` crate) and linked into the exe statically, so there is no extra DLL. It applies to
  the app only, not to the libraries' tests.

## What has and hasn't been tested

Note: the list below dates from before the landmark tracker was added and describes the
classical tracker's chain. The landmark tracker (used by default when its model loads) has also been measured on
real webcam recordings, all from one set-up; the measured figures in the
[user guide](guide.md), for example under
[Calibrating more than once](guide.md#calibrating-more-than-once-landmark-tracker) and
[Quick re-centre](guide.md#quick-re-centre), come from those recordings. The newest features
(the head-movement step at the end of a calibration, quick re-centre, the moved-camera warning
and the settings window, which is checked by rendering it off screen) pass their automated
tests but have had little live use.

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
      lower `parallax_gain` (see
      [Gaze jitters or swims when you move your head](guide.md#gaze-jitters-or-swims-when-you-move-your-head)).
   6. Keep the recording folder and `gaze-overlay.log` if anything looks wrong. The log has
      the calibration's error both ways ("held-out (LOTO)" and "nested").
