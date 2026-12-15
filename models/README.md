# Models

Data files loaded by `crates/gaze-landmarks` through Windows' in-box ML runtime
(`Windows.AI.MachineLearning`). Nothing here is executable; nothing here was produced by running
downloaded code.

## MediaPipe Face Mesh (468 landmarks), Qualcomm AI Hub ONNX export

| File | Bytes | SHA-256 | Origin |
|---|---|---|---|
| `face_landmark_detector.onnx` | 299 964 | `5EEAC9A0871CCFBCF7FE1102E992800A45A0CC685D516C47D7F38E95284433D3` | published, unmodified (graph; weights in `.data`) |
| `face_landmark_detector.data` | 2 396 848 | `7B4BE428F66B16768AECB31954848EC9512EB444F13EAF6FC4690ACC981D9732` | published, unmodified (external weights) |
| `face_landmark_detector.qaihm-metadata.json` | 3 038 | `27D4905775E652F05AA6C7382C5D20CC8449F379522301B5A81A36E60EF73765` | the archive's `metadata.json`, renamed |
| `face_landmark_detector.winml.onnx` | 2 693 702 | `6FF44A886697F794A73D489F0BB73CCDB463ED22418C8B16A6C98C8F95C42D11` | **derived here** (see below); this is the file the app loads |

### Source

- Publisher: Qualcomm (official `qualcomm` organisation, Qualcomm AI Hub), model "MediaPipe-Face-Detection",
  release **v0.68.0**, ONNX float export.
- Model card: <https://huggingface.co/qualcomm/MediaPipe-Face-Detection>
- Archive downloaded over HTTPS:
  <https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/mediapipe_face/releases/v0.68.0/mediapipe_face-onnx-float.zip>
  (2 605 605 bytes, SHA-256 `06FFE2FA298F66DDA229E814614EA13225D68A7D716032E892791C5EF5210308`).
  The archive also holds the BlazeFace detector (`face_detector.*`); it was not kept, because the
  app already gets face boxes from Windows' face detector.

### Licence

- The Hugging Face repository is tagged `license: apache-2.0` from release v0.61 onwards. Its LICENSE
  file points to the original trained model's licence:
  <https://github.com/zmurez/MediaPipePyTorch/blob/master/LICENSE>, which says the weights are a
  conversion of Google's MediaPipe TFLite models "licensed under the same terms as MediaPipe
  (Apache License 2.0)".
- Google MediaPipe: Apache License 2.0, <https://github.com/google/mediapipe/blob/master/LICENSE>.
- Apache-2.0 text: <https://www.apache.org/licenses/LICENSE-2.0>.
- Caution: releases of that repository **before** v0.61 were published under "license: other"
  (Qualcomm AI Hub proprietary deployment licence). Only fetch v0.61 or later.

### Model contract (from the graph and `metadata.json`)

- Input `image`: float32 `[1, 3, 192, 192]`, RGB, values in `[0, 1]`, NCHW.
- Output `scores`: float32 `[1]`, face presence after sigmoid.
- Output `landmarks`: float32 `[1, 468, 3]`, x/y normalised to the crop (0..1), z in the same
  scale relative to the face centre.
- Ops: Add, Conv, Div, MaxPool, Pad, PRelu, Reshape, Sigmoid. 2.69 MB of float32 weights.

### Why there is a derived file

The release is ONNX IR version 10 / opset 21 with its weights in an external `.data` file. The
in-box runtime on Windows 11 26200 (`Windows.AI.MachineLearning.dll` 1.17, ONNX Runtime 1.17
inside) refuses it:

- "Unsupported model IR version: 10, max supported IR version: 9";
- external weights fail on CPU ("model_path must not be empty") and on DirectML (0x80004005),
  because WinML hands ORT the bytes but not the file path.

`face_landmark_detector.winml.onnx` was produced by the crate's own Rust code, with no downloaded
tooling:

```
cargo run -p gaze-landmarks --example prepare_model -- models/face_landmark_detector.onnx models/face_landmark_detector.winml.onnx
```

The tool parses the protobuf, copies each external initializer's bytes into `raw_data` (weights
byte-identical), sets the IR version to 9 and the default-domain opset import to 20, and changes
nothing else. Lowering opset 21 to 20 is only done when every op in the graph is in a list whose
opset-21 changes are type-only (all eight ops above are). The tool refuses any graph that falls
outside these conditions. Running it again on the same inputs reproduces the SHA-256 above.

Microsoft's ONNX-version page (<https://learn.microsoft.com/en-us/windows/ai/windows-ml/onnx-versions>)
still lists opsets 7-12 for Windows 11. That page is out of date: the runtime observed on this
machine accepts IR <= 9, and presumably opset <= 20 (ONNX 1.15 inside ORT 1.17).
