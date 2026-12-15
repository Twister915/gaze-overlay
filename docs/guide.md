# gaze-overlay user guide

How to build, start, calibrate and use gaze-overlay, every setting, showing it on Discord, and
troubleshooting. For the configuration file, the command line, recordings, how the tracker
works and what has been tested, see the [development notes](development.md). Back to the
[README](../README.md).

## What to expect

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

## iPhone input (optional)

An iPhone with a TrueDepth (Face ID) camera can measure your face for the app, using Apple's
face tracking, which also measures depth. It needs gaze-overlay's own iPhone app (in `ios/` in
the repository), the phone and the PC on the same local network, and a pairing. It is off by
default, and the webcam stays the default source. Whether the iPhone is more accurate than
your webcam is **not known**: calibrating measures both on the same dots so you can compare
them on your own set-up.

**What it does on the network.** With the iPhone input off, the app opens no network socket.
With it on and a phone paired, it listens on one UDP port (47474 unless you change it) while
the heatmap needs gaze, a calibration runs, or the iPhone tab of the settings window is open.
It accepts packets only from local addresses, and only ones encrypted and signed with the
pairing key; everything else is dropped without an answer. The phone sends measurements
(head and eye positions, eye-movement values, a tracked flag and times), never pictures. The
pairing key is saved in `%APPDATA%\gaze-overlay\phone-pairing.bin`, encrypted for your
Windows account.

### Pairing

1. Open the settings window and the **iPhone** tab. Tick **Use an iPhone for gaze**.
2. The first time the app listens, Windows Firewall may ask whether to allow it. Allow
   **private networks** only. If your home network is set to Public in Windows, set it to
   Private (Settings, Network & internet) rather than allowing public networks.
3. Make sure nobody else can see your screen: stop any screen share or stream first.
4. Press **Show pairing code…**. A QR code appears with the same information as text: this
   PC's addresses, the port, and a pairing code in groups. While it is shown, Windows is asked
   to keep the settings window out of screen sharing and recording; the text beside the code
   says whether that worked. The code is never drawn on the overlay.
5. In the iPhone app, scan the QR code. If scanning does not work, use the app's manual entry
   and type the address, the port and the whole code.
6. Press **Hide code**. The code also hides itself after two minutes, when you switch tabs and
   when the window closes.

The status line then shows the phone's model, its frame rate and whether it sees your face.
Every code shown is a new pairing: once a phone is paired the button reads **New pairing
code…**, and pressing it replaces the pairing key, so the paired phone is told and has to scan
the new code. That is also what to do if the code may have been seen by someone else (on a
screen share, for example): the old code stops working. **Unpair** deletes the pairing key: a
connected phone is told, and it can no longer connect until you pair again. Changing the port
also needs a new pairing.

### Where to put the phone

A starting point, not a tested recommendation: the phone in **landscape**, centred just
**below the screen**, with the **camera end towards the middle** of the screen, about
**50–70 cm** from your eyes, tilted up so it faces you. Not flat on the desk and not down at
keyboard level, where it looks up your nose and your eyelids hide your eyes. The iPhone app's
placement view shows whether your face is framed. Other positions may work better for you;
the calibration result tells you.

Once calibrated, leave the phone where it is. If it is turned or tilted afterwards (the app
compares the phone's sense of gravity with the one at calibration), a banner asks you to put
it back or calibrate again. It cannot notice the phone sliding without turning.

### Calibrating both

With the iPhone input on and the phone connected, press **Ctrl+Alt+C** as usual. The same dots
calibrate the webcam and the iPhone at the same time. Each source is fitted on its own and
reports its own figures:

- the **held-out error**: the typical error on dots left out of the fit;
- the **leave-one-run-out error**, once there are two or more runs: the typical error of the
  rest of the runs on the run left out, which says more about how it holds up at a later
  sitting.

Both are fractions of the screen (0.1 is a tenth of the screen). The two sources' own figures
are not directly comparable, because each source scores the dots it could use. When both
calibrate, the app therefore also compares them **like for like**: only the dots and runs that
both sources recorded, scored the same way for both (each dot left out in turn, or each run
left out in turn, with every choice the fit makes redone without it), and averaged the same
way. The result card shows this comparison instead of the separate figures, starting with
"Same dots for both", and says how many dots and runs it covers. It is left out, and the card
says why, when fewer than 6 dot positions have usable data from both, when it could not finish
before the result was due, or with the classical eye tracker. The leave-one-run-out part needs
two runs that both sources recorded, so calibrate twice or more from the same spot before
deciding. The iPhone tab shows the iPhone calibration's own errors and the last like-for-like
comparison made since the app started. The log has both.

A calibration with the iPhone never makes you wait longer than the webcam's calibration may
take (`calibration.compute_timeout_seconds`, on the Advanced tab): if the iPhone part is not ready by
then, the card gives the webcam result and says the iPhone part did not finish in time. If you
cancel while the iPhone part is still running, a banner says that the webcam calibration had
already finished and was kept.

**Gaze source** on the iPhone tab chooses which one draws the heatmap: **Webcam** (the
default) or **iPhone**. The app never switches on its own: if the chosen source has no data
(the phone stopped sending, say), the banner says so and the heatmap waits. With the iPhone
chosen, a calibration that the webcam cannot complete still calibrates the iPhone, and Quick
re-centre corrects the iPhone calibration.

The iPhone calibration is saved in `%APPDATA%\gaze-overlay\phone-calibration.bin`, apart from
the webcam's files. Up to five runs are combined; runs made with the phone turned differently
are set aside. **Reset calibration** clears both calibrations but keeps the pairing.

If raw recording is on (Recording tab, every frame), the iPhone's values during each
calibration are saved too, as `phone.csv` in a `gaze-phone-…` folder in the recording folder.
With recording off, nothing of the iPhone's is saved apart from the calibration.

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
  tracker in use, and the iPhone calibration (do it after moving the camera); it keeps the
  iPhone pairing and has no hotkey.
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
| iPhone | **Use an iPhone for gaze** (off by default), **Gaze source** (Webcam or iPhone), the UDP port; the connection, this PC's addresses and both calibrations' errors; **Show pairing code…** (**New pairing code…** once paired), **Hide code** and **Unpair**; where to put the phone. See "iPhone input" above. | At once. The port: the listener restarts, and the phone must be paired again. |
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

## Troubleshooting

### The overlay doesn't show

- Run the game borderless-windowed, not exclusive fullscreen.
- Check `[overlay] monitor` against `--list-monitors` (see
  [Command line](development.md#command-line)), or pick the monitor on the Display tab.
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

### The iPhone does not connect

- Look at the iPhone tab's status line. "Waiting for the iPhone" means the PC is listening
  but nothing valid has arrived.
- The phone and the PC must be on the same local network. Guest Wi-Fi networks often keep
  devices from reaching each other.
- Windows Firewall: if you refused the prompt, or the network is set to Public, the phone's
  packets never reach the app. Allow gaze-overlay on private networks (Windows Security,
  Firewall & network protection, Allow an app through firewall) and set your home network to
  Private.
- "UDP port … is in use": another program has the port. Choose another port on the iPhone tab
  and pair again.
- After **Unpair**, after changing the port, or if the PC's address changed, pair again.
- "Stopped sending": the iPhone app was closed or went to the background, or the phone locked.

### Recording a session for diagnosis

To record calibrations (tracking data and camera frames) for offline diagnosis, see
[Recordings for diagnosis](development.md#recordings-for-diagnosis) in the development notes.
