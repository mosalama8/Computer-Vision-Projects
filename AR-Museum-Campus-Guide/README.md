# AR Museum & Campus Exhibit Guide

A marker-based augmented reality prototype built with Python and OpenCV. The project detects a known planar ArUco marker through a camera, estimates its 3D pose, and uses that pose to place an information panel over the marker in the camera view.


## Overview

The project explores a lightweight AR guide for museum exhibits and campus locations. Instead of requiring image recognition or a large machine-learning model, it uses a printed visual marker as a known reference.

The workflow is:

1. Generate or print a marker from the configured ArUco dictionary.
2. Calibrate the camera to estimate its intrinsic parameters and lens distortion.
3. Detect the marker in the live camera feed.
4. Estimate the marker's rotation and translation relative to the camera.
5. Project coordinate axes and exhibit information onto the camera frame.
6. Smooth pose updates to reduce visible jitter.

## Features

- ArUco marker generation using OpenCV.
- Marker detection from a live camera feed.
- Camera calibration support using a checkerboard.
- 3D pose estimation using OpenCV pose-estimation functions.
- Projection of coordinate axes and an information panel onto the image.
- Basic pose smoothing to make the overlay more stable.
- Exhibit content mapped to marker IDs through a JSON configuration file.

## Technology

- **Python**
- **OpenCV** (`opencv-contrib-python`, including the ArUco module)
- **NumPy**
- **JSON** configuration files

## Project structure

```text
AR-Museum-Campus-Guide/
├── app/
│   ├── main.py
│   ├── camera.py
│   ├── common.py
│   ├── detector.py
│   ├── calibration.py
│   ├── pose_estimation.py
│   ├── overlay.py
│   └── tracking.py
├── config/
│   ├── settings.json
│   └── exhibits.json
├── markers/
│   └── generated/
├── calibration/
├── data/
├── docs/
├── scripts/
│   ├── generate_marker.py
│   └── calibrate_camera.py
├── tests/
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone <YOUR-REPOSITORY-URL>
cd AR-Museum-Campus-Guide
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Generate a marker

Generate marker ID `0`:

```bash
python scripts/generate_marker.py --id 0
```

The generated image is saved under:

```text
markers/generated/aruco_0.png
```

The current configuration uses:

- ArUco dictionary: `DICT_4X4_50`
- Marker ID: `0` (for the initial marker)
- Physical marker side length: `0.10 m` (10 cm)

Print the marker at its intended physical size. Disable printer options such as *Fit to page* and measure the black marker square after printing. The physical size entered in the configuration must match the printed marker size for meaningful pose estimates.

## Camera calibration

The application requires a camera calibration file before the live AR pipeline can start. The configured output path is:

```text
calibration/camera_calibration.npz
```

The current checkerboard settings in `config/settings.json` are:

| Setting | Value |
|---|---:|
| Internal corners | 9 × 6 |
| Checkerboard squares | 10 × 7 |
| Square side length | 25 mm |
| Requested camera frame size | 1280 × 720 |

The number of **internal corners** is not the same as the number of printed squares. A checkerboard with 9 × 6 internal corners has 10 × 7 squares.

Capture multiple checkerboard images with the same camera that will be used for the AR demonstration. Vary the board's position, distance, and angle so that the calibration images cover different parts of the camera frame. Keep the checkerboard fully visible and in focus.

Use the calibration script included in `scripts/` and follow its command-line options:

```bash
python scripts/calibrate_camera.py --help
```

Save the resulting calibration file to the path configured by `calibration_file` in `config/settings.json`. Do not create or substitute a dummy calibration file: the application needs real camera calibration data.

## Run the application

After the calibration file has been generated successfully, run:

```bash
python -m app.main
```

The application opens a camera window and displays detected markers, pose axes, and configured exhibit information. Press `q` while the camera window is active to quit.

If the camera does not open, check that it is connected, is not being used exclusively by another application, and that `camera_index` in `config/settings.json` is correct.

## Configure exhibit information

Exhibit information is stored in:

```text
config/exhibits.json
```

The application looks up exhibit content by the detected marker ID. Update the JSON entries to match the marker IDs you use. Keep the JSON valid, and ensure each marker ID is represented as a string key.

Example structure:

```json
{
  "0": {
    "title": "Exhibit Title",
    "description": "A short description of the exhibit.",
    "details": [
      "First information point",
      "Second information point"
    ]
  }
}
```

Use the exact field names expected by `app/overlay.py` if you modify the exhibit schema.

## Configuration

Main settings are stored in `config/settings.json`.

| Parameter | Current value | Purpose |
|---|---:|---|
| `camera_index` | `0` | Camera device index |
| `camera_width` | `1280` | Requested camera width |
| `camera_height` | `720` | Requested camera height |
| `aruco_dictionary` | `DICT_4X4_50` | ArUco marker dictionary |
| `marker_size_m` | `0.10` | Physical marker side length in metres |
| `calibration_file` | `calibration/camera_calibration.npz` | Calibration data location |
| `smoothing_alpha` | `0.35` | Pose smoothing factor |
| `lost_detection_grace_frames` | `5` | Frames tolerated after marker loss |
| `checkerboard_inner_corners` | `[9, 6]` | Checkerboard internal-corner layout |
| `checkerboard_square_size_mm` | `25.0` | Checkerboard square size in millimetres |

## Testing and verification

The repository includes a pose-estimation test under `tests/`. Run the available tests with:

```bash
python -m pytest
```

If `pytest` is not installed, install it in the active virtual environment:

```bash
pip install pytest
```

Record test results using the actual output from your machine. A successful marker-generation command does not, by itself, verify camera calibration, marker detection, pose estimation, or the live overlay.

## License

Add the license selected for this repository. If no license has been chosen, the project remains without an explicit open-source license.
