# gaze-overlay

**Show your stream where you are looking.**

gaze-overlay turns an ordinary webcam into an eye tracker for Windows. It draws your gaze as
a soft heatmap on top of your game, so people watching your screen share can follow your
eyes. No special hardware, no account, nothing goes to the internet.

## Who it is for, and what it looks like

Streamers, mainly. You play a game and share your whole screen, on Discord for example, and
viewers see a glow over the part of the screen you are looking at.

The glow is a soft patch of colour: with the default colours, dark purple at the edges and
orange to pale yellow where you have looked longest. It follows your eyes, and where you
looked a moment ago fades over a couple of seconds. A small ring marks the latest estimate.
The patch is broad, not a dot, and it widens when the tracker is less sure.

The overlay is **click-through**: your clicks go to the game underneath, and it never takes
the keyboard focus. Apart from the heatmap, the app lives in a tray icon.

## What you need

- Windows 10 or 11, and a GPU with DirectX 12.
- A webcam (ideally 720p) at about eye level, with your face lit from the front.
- Windows face detection. Windows "N" editions need the Media Feature Pack for it.
- To build it: git and [Rust](https://rustup.rs) with the MSVC toolchain (the usual one on
  Windows; it needs Microsoft's C++ build tools). The project uses the 2024 edition and was
  developed on nightly Rust 1.102.

## Getting it running

There are no prebuilt downloads. Build it from source:

```
git clone https://github.com/Twister915/gaze-overlay
cd gaze-overlay
cargo build --release -p gaze-overlay
target\release\gaze-overlay.exe
```

The result is a single exe with no installer and no Visual C++ runtime to install. It finds
the face model in the repository's `models` folder. To run it from somewhere else, put
`models\face_landmark_detector.winml.onnx` in a `models` folder next to the exe.

## Calibrate, then play

**Calibration** teaches the app what your eyes look like when you look at known points.

1. Start the app. A tray icon appears and a banner says **Not calibrated yet**.
2. Sit the way you normally play and press **Ctrl+Alt+C**.
3. Follow 13 dots with your eyes, letting your head turn toward each one a little.
4. For the last step, keep looking at the centre dot for about 10 seconds while you slowly turn
   your head, nod, and lean in and back.
5. A card shows a grade and the typical error, measured on dots left out of the fit.

Calibrate a second time from the same spot: runs add up, and two were about a quarter more
accurate than one in tests. The calibration is saved for next time. If the camera gets
nudged, press **Ctrl+Alt+R** for a three-dot quick re-centre; if it moved a lot, choose
**Reset calibration** in the tray menu and calibrate again. The app warns you when the camera
looks like it has moved.

**On Discord**, share the whole monitor (the **Screens** tab), not the game window, and run the
game borderless windowed: a window share or exclusive fullscreen hides the overlay. Turn your
camera off in Discord, or gaze-overlay cannot open it.

| Hotkey | What it does |
|---|---|
| Ctrl+Alt+C | Calibrate (press again, or Esc, to cancel) |
| Ctrl+Alt+R | Quick re-centre |
| Ctrl+Alt+H | Show or hide the heatmap (hiding it turns the camera off) |
| Ctrl+Alt+P | Show or hide the camera preview |
| Ctrl+Alt+Q | Quit |

Double-click the tray icon for the settings window, where the hotkeys can be changed too.

## Features

- Transparent, click-through, always-on-top heatmap on the monitor you choose, with three
  colour maps and adjustable opacity and fade time.
- A face-landmark model (MediaPipe Face Mesh) run by the machine-learning runtime built into
  Windows, with a fallback to the app's original tracker if the model cannot load.
- A native settings window covering every option (Camera, Display, Tracking, Calibration,
  iPhone, Hotkeys, Recording, Demo mode, Advanced, About), applied as you change it.
- Optional iPhone input (off by default): a paired iPhone running gaze-overlay's iPhone app
  sends its face tracking over your local network. Calibrating measures the webcam and the
  iPhone on the same dots and compares them like for like; you choose which one draws the
  heatmap. Whether the iPhone is more accurate than your webcam is not known yet: the
  comparison is there to measure it.
- Demo mode: the heatmap follows the mouse, to check the overlay and your share without a
  camera.
- The camera is on only while the heatmap, the preview or a calibration needs it.

## Limits

- **Area, not pixel.** A webcam sees only a few pixels of eye movement across the whole
  screen. On recordings from one person's set-up (one Logitech C920 webcam, one 4K monitor), a
  calibration's error on dots left out of the fit was about 1/10 to 1/6 of the screen. At a
  later sitting, one calibration was off by about 1/6 on average and two by about 1/8. Yours
  may be better or worse; the result card tells you.
- It is worst at the bottom of the screen, where your eyelids cover the iris.
- Moving the camera means calibrating again. A quick re-centre after a real camera move still
  left about twice the error of a fresh calibration.
- Head movement still shifts the estimate somewhat.
- The newest features (the head-movement step, quick re-centre, the moved-camera warning and
  the settings window) pass automated tests but have had little live use.
- The face model has only been checked with the machine-learning runtime in Windows 11.

## Privacy

- Everything runs on your PC. The app makes no internet connections. Its only networking is
  the optional iPhone input, off by default: while it is on and paired, the app listens on one
  UDP port on your local network for the paired iPhone, and only while gaze is needed or the
  iPhone tab of the settings window is open. That stream is authenticated and encrypted with
  the key from pairing; anything else that arrives is dropped. With the iPhone input off, no
  network socket is opened.
- The iPhone pairing key is saved in `%APPDATA%\gaze-overlay\phone-pairing.bin`, encrypted
  for your Windows account. **Unpair** on the iPhone tab deletes it.
- Camera frames are processed in memory and not saved, unless you turn on recording or ask the
  command-line camera test to save one.
- Its files are in `%APPDATA%\gaze-overlay`: settings (`config.toml`), a log
  (`gaze-overlay.log`) and the calibration (`calibration.bin`, `calibration-samples.bin`). The
  calibration holds measurements from calibrating, including small low-resolution patches of
  your eye area and a coarse map of edges in your background (to notice a moved camera), but
  no full camera pictures. To remove everything, quit the app and delete the folder.
- Recording is off by default. Turned on (Recording tab), it saves webcam images of your face
  to a folder you choose on this PC.
- The camera preview is drawn on the overlay, so a whole-screen share shows your camera image
  while the preview is open.

## More

- [User guide](docs/guide.md): calibration in detail, every setting, troubleshooting.
- [Development notes](docs/development.md): config file, command line, recordings, how it
  works, what has and hasn't been tested.
- [models/README.md](models/README.md): the face model's source and conversion. It is
  MediaPipe Face Mesh in Qualcomm AI Hub's ONNX export (release v0.68.0), and that file
  records its licence as Apache License 2.0.
