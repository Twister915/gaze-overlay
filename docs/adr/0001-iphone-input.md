# ADR 0001: iPhone face tracking as an input, with our own app and protocol

- Status: accepted
- Date: 2026-12-15

## Context

gaze-overlay estimates where on the monitor the user is looking from an ordinary webcam. On
the one set-up measured so far, the error on calibration dots left out of the fit is about
10% to 16% of the screen, and it varies from one sitting to the next.

One measured cause is that a flat image confuses head tilt with the eyes moving up or down.
A phone with Face ID has a depth camera, and Apple's ARKit reports the head's position and
rotation and a direction for each eye. That could separate the two. Whether it makes the
heatmap more accurate in practice is not known, and this work has to measure it.

## Decision

1. **We write our own iPhone app.** It lives in `ios/` and uses only Apple's frameworks:
   Swift, SwiftUI, ARKit, Network and CryptoKit. No third-party packages.
2. **We define our own protocol.** `docs/phone-protocol.md` is the source of truth for both
   ends. Both implementations must pass the same test vectors.
3. **Local network only.** The phone sends straight to the PC by unicast. There is no server,
   relay, account, analytics or internet access, and both ends refuse addresses that are not
   local.
4. **The two ends are paired.** The PC shows a QR code holding its address and a random key.
   Every packet is encrypted and authenticated with the operating systems' own cryptography.
5. **The first version sends measurements, not pictures.** It sends head and eye transforms,
   blendshapes, a tracked flag and capture times. No camera images leave the phone or are
   saved on it. The format leaves room for eye images and depth later.
6. **The phone only measures.** Calibration, the gaze model and the heatmap stay on the PC.
7. **The webcam stays the default.** iPhone input is off until the user turns it on. With it
   on, one calibration collects both sources on the same dots and shows both errors, and the
   user picks which one drives the heatmap.

## Alternatives considered

- **iPhone as a plain webcam.** Rejected: higher resolution gave no accuracy gain on our
  recordings, and it would not provide depth.
- **An existing face-streaming app and its protocol.** Rejected: we want to own the whole
  stack, including what is sent, how it is secured and when it changes.
- **A dedicated infrared eye tracker.** Probably the most accurate option, but it is extra
  hardware to buy. It is outside this decision.

## Requirements for the iPhone app

- Runs on an iPhone 17 Pro. It must say so clearly if a device cannot do face tracking.
- Works in portrait and in both landscape directions, because where the phone fits depends on
  the desk.
- Scans the PC's QR code to pair, stores the key in the Keychain, and can unpair.
- Shows whether the face is tracked, whether the PC is answering, and the send rate.
- Has a placement view to check framing, and a dark screen for use while playing.
- Keeps the screen awake while streaming, and stops the camera when streaming stops or the
  app leaves the foreground.
- Reacts sensibly to heat: shows a warning and lowers the rate instead of failing.
- Asks for camera and local network access with a plain explanation, and explains how to fix a
  refusal.
- Can be signed with a free Apple ID. It uses no entitlement that needs Apple's approval,
  which rules out multicast and broadcast.

## Consequences

- The app has to be built in Xcode on a Mac. With a free Apple ID it must be reinstalled every
  seven days.
- The phone has to stay in the foreground, near the monitor and on power while playing.
- The PC app gains a network listener, so the README's statement that it has no networking
  must change. The listener is open only while iPhone input is on.
- We still depend on ARKit for the face measurements. Apps cannot read the raw infrared
  camera.
- The protocol has two implementations to keep in step, which is what the shared test vectors
  are for.

## How we will judge it

Calibrate the webcam and the phone at the same time, twice, then compare:

- the error on dots left out of the fit;
- the error when one run predicts the other;
- how far the estimate moves when the user looks at one spot and nods.

If the phone is not clearly better on these, the next step is sending eye images from the
phone, or stopping.
