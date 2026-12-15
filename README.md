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

The output is `target\release\gaze-overlay.exe`, a single file with no installer. It links the
C runtime statically (`.cargo\config.toml` sets `-C target-feature=+crt-static` for
`x86_64-pc-windows-msvc`, which the C code of the mimalloc allocator follows too), so it runs
without the Visual C++ Redistributable: it imports only DLLs that ship with Windows. To build
at low priority while something else is running, use
`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lowprio.ps1 build --release -p gaze-overlay`.

## First run and calibration

1. Start `gaze-overlay.exe`. A tray icon appears.
   - A first run creates `%APPDATA%\gaze-overlay\config.toml` and shows a notification
     saying where the app is. **Double-click the tray icon (or click the notification) for the
     settings window**, where everything can be changed; see "Settings" below.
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
   - **The last step** (landmark tracker): the dot goes back to the centre and the screen says
     "Keep looking at the dot. Slowly turn your head, nod, lean closer and back." A ring
     fills over about 10 seconds and the line below counts down. Keep your eyes on the dot
     and move your head the way you do while playing: turn it, nod, lean in and back. This
     teaches the tracker what head movement alone does to the eyes' image, so later head
     movements move the heatmap less. If you hardly moved, the result card says "Next time
     move your head more during the last step." (the calibration is still used). The length
     is `[calibration] head_movement_seconds` (Settings, Calibration tab: "Head-movement
     step"; 0 = off).
4. A result card shows a grade and the typical error, for example "about 1/25 of the screen".
   The error is measured on dots left out of the fit, so it is a realistic estimate rather
   than a best case.
   - For a Fair or Poor grade, the card says what to improve. Fix it and press Ctrl+Alt+C
     again.
   - Press Esc or Ctrl+Alt+C at any time to cancel. Your previous calibration is kept.

### Calibrating more than once (landmark tracker)

With the landmark tracker (see "Eye tracker" below), every calibration is **added** to the
earlier ones instead of replacing them. The result card says what was combined:

- The first calibration says **"Started fresh (1 run)."** and suggests: "Calibrate once more
  (Ctrl+Alt+C): two runs were about a quarter more accurate than one in tests, mostly up and
  down."
- The next one says **"Added to 1 earlier run (2 in total)."** and reminds you: "Moved the
  camera since? Press Ctrl+Alt+R for a quick re-centre; if that is not enough, use Reset
  calibration in the tray menu, then press Ctrl+Alt+C."
- Up to 6 runs are kept; a seventh drops the oldest.

Two runs from the same camera position predict a new sitting about a quarter better than one
(measured: 0.126 of the screen instead of 0.170), mostly in the vertical direction. Runs from
different camera positions do not mix: pooled they are two to three times worse.

### Quick re-centre

When the heatmap sits a bit off everywhere, for example after the camera was nudged, press
**Ctrl+Alt+R** (also in the tray menu and the settings window's Calibration tab). Three dots
follow, about a second each: the centre, then the top-left and bottom-right areas. Look at
each one. The card then says, for example, **"Was off by about 1/6 of the screen; now about
1/10."** and the correction is used and saved at once. The "now" is never quoted better than
the calibration's own typical error, since the correction was fitted on those same dots.

- If the dots were off by more than twice the calibration's typical error (at least 1/10 of
  the screen), usually because the camera moved, the card says **"Roughly re-centred"**, quotes
  no "now", and advises recalibrating: measured on recordings, a re-centre after a camera move
  (off by about half the screen before) still left 0.17-0.25 of the screen, about twice the
  error of a fresh calibration, although the three dots themselves looked much better.

- If the dots were no further off than the calibration usually is, the card says
  **"Calibration is fine"** and nothing changes (an earlier correction is removed).
- If your eyes were not found well enough, it says so and nothing changes.
- If the dots ask for more than shifting or slightly stretching the estimate (for example a
  large stretch or a mirror image), it says "Couldn't use this re-centre" and nothing
  changes: try again looking straight at each dot, or recalibrate if the camera moved.
- The correction stays until the next full calibration or Reset calibration. Changing the
  head movement setting (below) refits the calibration and drops it too.
- It needs a calibration of the landmark tracker; Esc cancels it.

### After moving the camera

The landmark tracker keeps a small picture of what the camera sees around you with each
calibration run (the background's structure and your usual head pose). About once a second it
compares the live view with the one the calibration was made with. When they have clearly
differed for several seconds, a banner says **"The camera looks like it has moved since
calibration — run a quick re-centre (Ctrl+Alt+R) or recalibrate (Ctrl+Alt+C)"**, once per
change; when the check is unsure, it only writes to the log.

- **Nudged a little:** a quick re-centre is usually enough.
- **Moved a lot, or sitting very differently:** right-click the tray icon, choose **Reset
  calibration**, then calibrate again. That forgets the calibration and every run of the
  tracker in use; the "Not calibrated yet" banner follows. `gaze-overlay --reset-calibration`
  does the same without starting the overlay.

The app also checks each new run against the earlier ones. It tries the earlier runs'
calibration on the new run's dots and compares the camera's view with theirs. It starts a
fresh set with the new run only on a clear signal: the earlier runs predict the new run poorly
(more than twice its own error, and more than 1/10 of the screen worse) and the camera's view
does not say the set-up is the same, or the views clearly differ when there is no error
comparison to go on. The card then says "Camera or seating looks different from earlier
calibrations, so this one started fresh (1 run)." When in doubt it keeps adding, so after a
camera move you are sure about, use Reset calibration yourself. The replaced runs are kept
once, in `calibration-samples.previous.bin`. Every calibration logs the numbers and both
signals behind the decision (lines starting with `calibration runs:`).

### Head movement setting

Settings, Tracking tab, **When I move my head** (`[tracking] posture_model`):

- **Steadier (recommended)** (`"steady"`, the default): the heatmap moves less when you lean
  back, sit lower or nod.
- **Sharper when sitting still** (`"sharp"`): a little more precise while you sit as you did
  when calibrating, but leaning or nodding moves the estimate more.

Changing it applies at once: the calibration is recomputed from its saved runs, without
calibrating again, and the log has the error before and after. At start-up, a calibration made
with the other setting is recomputed the same way and saved (one log line); without saved runs
it is kept as it is until the next calibration. The Calibration tab says which setting the
calibration in use was made with.

The runs are stored beside the calibration in `calibration-samples.bin` (a few MB for six
runs). Like the calibration, they apply only to the same tracker, camera, camera resolution
and monitor resolution; for anything else a new set starts, and the log says why. The
classical tracker keeps no runs: each of its calibrations replaces the previous one.

### Where the calibration is kept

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

The app has two eye trackers, chosen with `[tracking] engine`:

- **`"landmarks"`** follows a face-landmark model (MediaPipe Face Mesh, run by the Windows ML
  built into Windows): eyelid outlines, iris and head pose from a 3D face mesh. It copes
  better when you turn your head toward the dots. It needs the model file.
- **`"classical"`** is the original tracker: a head anchor between the eyes, pupil fits and a
  nose-based head-rotation correction. It needs no model file.
- **`"auto"`** (the default) uses the landmark tracker when its model is found and loads, and
  the classical one otherwise, with a short banner saying why.

**Where the model goes.** Ship the model next to the program, in a `models` folder:

```
gaze-overlay.exe
models\face_landmark_detector.winml.onnx
```

The app looks for `models\face_landmark_detector.winml.onnx` in the app's folder, then in the
current folder, then in up to four folders above the app's. That last step lets a development
build in `target\release\` find `models\` at the repository root. `[tracking] landmark_model`
points elsewhere; a relative path is looked up the same way. The log names the file used.

If the landmark tracker cannot run (model missing, or it fails to load), the app uses the
classical tracker, shows a short banner, and logs the reason. It never switches trackers while
running. If the model keeps failing on every frame for about two seconds, the app shows an
error. The log and the camera preview readout always name the tracker in use, for example
`1920x1080 30 fps · landmarks · presence 0.99 …`. Each tracker needs its own calibration.

With the landmark tracker the camera preview shows:

- the model's face crop as a white outline;
- each eye's lid outline and corners, yellow when the eye is used and red when it is not
  (closed, or not found well enough);
- the iris as a cyan ring with its centre;
- the points the head pose comes from (nose, forehead, chin, cheeks) in green.

The readout gives the face presence score, each iris's confidence, the head's yaw and pitch,
and the overall confidence.

The landmark tracker follows the face from frame to frame by itself. Windows face detection
then runs only about once a second as a check. It runs at `face_detect_hz` while the face is
being found.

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
| Ctrl+Alt+R | Quick re-centre: three dots reduce an offset of the calibration in use (landmark tracker). Press again or Esc to cancel. |
| Ctrl+Alt+H | Show/hide the heatmap. Hiding it turns the camera off. |
| Ctrl+Alt+P | Camera preview, with the face box, eye regions, pupils and a readout of the capture size, measured frame rate and tracking quality. It sits in the bottom-right corner above the taskbar, a quarter of the screen height tall (`[overlay] preview_height`). |
| Ctrl+Alt+Q | Quit. |

- **Tray icon:** double-click it for the settings window. Click or right-click it for the
  menu: Settings…, Calibrate, Quick re-centre, Reset calibration, Show heatmap, Camera preview, Open config
  folder and Quit. Reset calibration forgets the calibration and every calibration run of the
  tracker in use (do it after moving the camera); it has no hotkey.
- **Tray tooltip:** always shows the current state, such as Tracking, No face in view, Needs
  calibration, Paused (camera off), or a camera problem.
- **Camera use:** the camera is only on while something needs it: the heatmap, the preview,
  or a calibration.

## Settings

The settings window is the way to configure the app. Open it with **Settings…** in the tray
menu or by double-clicking the tray icon. It never opens or takes the focus on its own, and
closing it (close box or Esc) only hides it: the app keeps running and the overlay keeps
drawing while it is open. Changes apply as you make them and are saved to `config.toml` a
moment later (or when the window closes). There is no OK or Cancel.

| Tab | What is there | When it applies |
|---|---|---|
| Camera | Which camera ("Default" or one from the list), the mode and measured frame rate in use, **Test camera** (opens the camera for a few seconds and shows the format, frame rate, brightness and how often a face was found) | Camera: restarts tracking. The test pauses tracking while it runs. |
| Display | Monitor, opacity, colour map, how long heat lingers, dim uncertain estimates, blob size, gaze ring; show the heatmap and the camera preview | At once, with the overlay showing the result. Heatmap and preview are switches for this session, like their hotkeys. |
| Tracking | Tracker (Automatic, Landmark model, Classical) with the one in use and why, if it is not the one chosen; smoothing; minimum confidence; **When I move my head** (Steadier / Sharper when sitting still) | Tracker: restarts tracking. Smoothing, confidence and head movement: at once (head movement recomputes the calibration from its saved runs). |
| Calibration | State (tracker, runs combined, the head movement setting it was made with, the last result's error and grade), **Calibrate** / **Add another run**, **Quick re-centre**, **Reset calibration…** with a confirmation, dots per calibration, the head-movement step's length (off to skip it), and when to re-centre or reset | At once (dots and the last step from the next calibration). |
| Hotkeys | The five hotkeys: click a box and press the combination (Ctrl, Alt or Shift with a key). A combination used twice or taken by another app is reported next to its box. **Default** puts one back. | At once. The hotkeys pause while this tab is in front, so pressing one there does not trigger it. |
| Recording | Off, session data, or every frame; the folder (a folder picker) and **Open folder**; the size cap. Recordings contain webcam images of your face; they stay on this PC. | Restarts tracking. |
| Demo mode | The gaze point follows the mouse (no camera), as `--simulate` does | At once (restarts tracking). For this session only. |
| Advanced | Every key of `config.toml` with its value, default and when it applies, generated from the same table the file parser uses. Select one for its help, type a value and press **Set** (or Enter), or **Reset to default**. Keys of only one tracker, of demo mode or of recording say so. | As listed in the table. |
| About | Version, memory allocator, the settings, log and calibration locations, **Open log folder** and **Open config folder** | |

The window is a native Windows window with the system's look, follows the monitor's scaling
(it is laid out for 100% to 300%), opens on the monitor under the mouse, and works fully from
the keyboard: Tab and Shift+Tab move between controls, Ctrl+Tab and Ctrl+Shift+Tab switch
tabs, Alt plus an underlined letter jumps to a control, Esc closes.

**How it saves.** Only the line of the setting you changed is touched: comments, the order,
keys the app does not know and the file's line endings stay as they are. A setting you put
back to its default is written commented out again (`# key = default`), so it follows the
app's default from then on. The file is written to a temporary file first and then replaces
`config.toml`, so it is never half written. If `config.toml` was edited by hand while the app
ran, your edits are read first and kept, and they apply too. A file from an older version is
first brought to the current layout (its first line is added, and values the old version
wrote are commented out; nothing changes in what the file means). A value the parser refuses
is refused in the window too, with the parser's message, and nothing is written. If
`config.toml` is not valid TOML, the window says so and changes nothing until the file is
fixed. Settings given on the command line (`--record`, `--record-raw`) apply for that session
only and are never written; choosing a recording setting in the window replaces them.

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
  - The capture mode is not a setting. See "Camera mode" below.
- **`[tracking]`**
  - `engine`: `"auto"`, `"landmarks"` or `"classical"` (see "Eye tracker" above).
  - `landmark_model`: path of the landmark model file; empty means the default location.
  - `posture_model`: `"steady"` (default) or `"sharp"` (see "Head movement setting" above).
  - `smoothing`: how much the gaze point is smoothed.
  - `min_confidence`: hide low-confidence estimates.
  - `covariance_scale`: makes the blobs wider or narrower.
  - `face_detect_hz`: how often Windows face detection runs (the landmark tracker needs it
    only to find the face).
  - `use_parallax`: whether the calibration uses head rotation (both trackers).
  - `parallax_gain` and `max_parallax_shift`: the classical tracker's head-rotation
    correction (see "Gaze jitters or swims when you move your head" below).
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
- Calibrate again whenever you change position. With the landmark tracker, calibrations add
  up: calibrate twice at the same position for the best result, and after moving the camera
  or your seat use **Reset calibration** in the tray menu first, so the old runs don't drag
  the new ones off.
- During calibration, let your head turn toward the dots a little instead of holding it
  still.
- Open the preview (Ctrl+Alt+P) and check that the green face box and both yellow eye boxes
  sit on your face. If the eye boxes are off, adjust `face_box_eye_y` and `face_box_eye_dx`
  in `[tracking]` (classical tracker; remove the `#` in front of them first). With the
  landmark tracker, check that the lid outlines and iris rings sit on your eyes.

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
- `mimalloc`: the app's memory allocator (the log names it at startup). Its C source is
  compiled during `cargo build` with the MSVC compiler the Rust toolchain already uses (through
  the `cc` crate) and linked into the exe statically, so there is no extra DLL. It applies to
  the app only, not to the libraries' tests.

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
