# gaze-overlay

Work in progress. A Windows-only webcam eye-tracking overlay: it reads the webcam,
estimates where on the screen you are looking, and draws a probability heatmap in a
transparent, click-through, always-on-top window over a game so viewers can see it
when you share your screen.

Build/test at low priority: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lowprio.ps1 check --workspace`
