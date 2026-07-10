# Face Access Control System

Real-time optical access control system using deep learning for face detection,
liveness verification and face recognition. Built entirely in **C++17** with
**OpenCV DNN** as the sole inference backend.

---

## Pipeline

```
Camera -> RetinaFace -> MiniFASNet -> Face Alignment -> ArcFace -> Access Decision
(detect)  (liveness)   (112x112 warp)   (embed 512-d)    (match + threshold)

Access Decision writes to:
  - SQLite log        (grant / deny / spoof / unknown)
  - AlertManager      (debounced notifications for spoof / denial / tailgating)
```

---

## Features

- **Face detection** - RetinaFace (det_10g) with 5-point landmark output, custom anchor decoding and NMS
- **Liveness detection** - MiniFASNet V1SE + V2 ensemble, resistant to printed photos and phone/tablet screens
- **Face recognition** - ArcFace R50, 512-dimensional L2-normalised embeddings, cosine similarity matching
- **Multi-face support** - independent decision per detected face
- **Tailgating prevention** - access is locked for everyone if more than one face is close to the camera
- **Debounced security alerts** - sustained denial (3s) or spoof (1.5s) required before alerting, eliminating false positives while a legitimate user is still approaching; system tray notification + dedicated `alerts.log` audit trail
- **Enrolment** - 3-second capture session, automatic outlier filtering, up to 5 embeddings per user
- **Persistent storage** - SQLite database (users, embeddings as BLOB, access log), CSV export
- **Qt6 GUI** - dark-themed window with live camera feed, user list, access log table and configurable thresholds
- **Performance throttling** - full DNN pipeline runs every 3rd frame with cached overlay in between, **+88% measured frame rate** on CPU-only inference

---

## Requirements

| Dependency | Version  | Purpose                          |
|------------|----------|-----------------------------------|
| CMake      | ≥ 3.16   | Build system                     |
| C++        | 17       | Language standard                |
| OpenCV     | ≥ 4.5.4  | DNN inference, image processing  |
| SQLite3    | ≥ 3.x    | User database                    |
| Qt         | 6.x      | GUI                               |

### Installing dependencies

**Ubuntu / Debian**
```bash
sudo apt install cmake libopencv-dev libsqlite3-dev qt6-base-dev
```

**Arch Linux**
```bash
sudo pacman -S cmake opencv sqlite qt6-base
```

**macOS (Homebrew)**
```bash
brew install cmake opencv sqlite qt6
```

**Windows (vcpkg)**
```powershell
vcpkg install opencv sqlite3 qt6
```

---

## Models

Four ONNX model files are required in the `models/` directory (not included in
this repository due to size).

```
models/
├── retinaface.onnx         InsightFace det_10g
├── arcface.onnx            InsightFace w600k_r50
├── antispoofing_v1.onnx    MiniFASNetV1SE (4_0_0_80x80)
└── antispoofing_v2.onnx    MiniFASNetV2   (2.7_80x80)
```

---

## Building

```bash
git clone https://github.com/bapukss/face-access-control-system.git
cd face-access-control-system

mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

./FaceAccessControl          # default camera (index 0)
```

---

## Usage

### Access control mode (default)

The application starts in access control mode. Detected faces are classified
as **GRANTED**, **DENIED**, **SPOOF**, or **UNKNOWN**, shown as a colour-coded
box with label above each face.

| Colour     | Meaning                                     |
|------------|----------------------------------------------|
| Green    | Identity matched, access granted             |
| Orange   | Identity found but below accept threshold    |
| Red      | Spoof attack detected                        |
| Grey     | Unknown person (no match above threshold)    |

A red banner appears at the bottom of the frame - without blocking the face
being scanned - when a security-relevant event is confirmed by the debounce
logic: spoof attempt, sustained unauthorized access attempt, or tailgating.

### Enrolling a new user

1. Click **Enroll New** in the right panel
2. Enter the user's name in the dialog
3. Look at the camera - a 3-second countdown appears
4. After capture, the user is added to the list with up to 5 embeddings

### Deleting a user

Select the user in the list and click **Delete** (confirmation required).
All their embeddings and access log entries are removed via `ON DELETE CASCADE`.

### Adjusting thresholds

Use the **Accept threshold** and **Reject threshold** spinboxes in the right panel.
Changes take effect immediately on the next pipeline tick.

| Threshold | Effect                                                  |
|-----------|-----------------------------------------------------------|
| Accept ↑  | Stricter - fewer false acceptances, more false denials    |
| Accept ↓  | Looser - more false acceptances, fewer false denials       |
| Reject ↑  | Wider "uncertain" zone between Denied and Unknown          |

See [Threshold Calibration](#threshold-calibration) below for guidance.

### Exporting the access log

Click **Export CSV…** in the access log panel to save the full event history
(all granted/denied/spoof/unknown events, not just the ones shown in the table)
to a timestamped CSV file.

---

## Threshold calibration

Default values (`accept=0.70`, `reject=0.30`) work well under good indoor
lighting. To calibrate for your specific camera and environment:

1. **Enrol yourself** with `Enroll New`
2. **Run --calibrate mode:**
   ```bash
   ./FaceAccessControl --calibrate
   ```
   The application runs the full pipeline without making access decisions.
   Every frame prints the raw similarity score for each detected face against
   every enrolled user to stdout.
3. **Collect samples** of yourself (genuine) and of a photo/other person (impostor)
4. **Plot the score distributions** - the accept threshold should sit between
   the two distributions

---

## Architecture

```
src/
├── camera/          Camera.h/.cpp           - cv::VideoCapture wrapper
├── detection/       FaceDetector.h/.cpp     - RetinaFace decoder + NMS
├── alignment/       FaceAligner.h/.cpp      - affine warp to 112×112 template
├── antispoofing/    AntiSpoofing.h/.cpp     - MiniFASNet V1SE + V2 ensemble
├── recognition/     FaceRecognizer.h/.cpp   - ArcFace R50 embedding
├── database/        Database.h/.cpp         - SQLite CRUD + embedding BLOB
├── decision/        AccessDecision.h/.cpp   - threshold-based matching logic
├── enrolment/       Enroller.h/.cpp         - capture state machine
├── alerts/          AlertManager.h/.cpp     - debounced alerting + audit log
├── gui/             MainWindow.h/.cpp       - Qt6 main window
└── main.cpp                                 - QApplication entry point
```

Each module has a single responsibility and communicates through well-defined
interfaces. The DNN pipeline is throttled to run every 3rd frame (measured
+88% frame rate on CPU-only inference), with cached results drawn on
intermediate frames.


---

## Author
Developed by **Bartosz Starzyński**
