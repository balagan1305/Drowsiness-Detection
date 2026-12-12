# DRIVEGUARD AI — Real-Time Driver Drowsiness Detection

A computer vision-based driver drowsiness monitoring prototype using Python, OpenCV and MediaPipe.

## Project Overview

DRIVEGUARD AI is a real-time driver drowsiness detection prototype designed to monitor facial behaviour through a webcam.

The system tracks facial landmarks, calculates the Eye Aspect Ratio (EAR) to identify prolonged eye closure, and uses the Mouth Aspect Ratio (MAR) to detect sustained mouth opening that may indicate yawning.

When prolonged eye closure is detected, the application displays a visual warning and plays a repeating audio alert. The alert stops when the eyes reopen.

This project explores how computer vision can contribute to driver-awareness monitoring systems.

## Features

- Real-time webcam monitoring.
- Facial landmark detection using MediaPipe Face Landmarker.
- Left and right eye landmark tracking.
- Eye Aspect Ratio (EAR) calculation.
- Time-based prolonged eye closure detection.
- Mouth Aspect Ratio (MAR) calculation.
- Sustained mouth opening and yawn detection.
- Yawn counting with session persistence during temporary face tracking loss.
- Visual drowsiness warnings.
- Repeating audio alerts.
- Automatic alert stopping when eyes reopen.
- Face tracking recovery.
- Live FPS monitoring.
- Modular Python architecture.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Webcam access and image processing |
| MediaPipe | Facial landmark detection |
| NumPy | Numerical processing |
| SciPy | Euclidean distance calculations |
| SoundDevice | Audio alert generation |
| Threading | Background audio alert execution |

## Project Structure

```text
Drowsiness-Detection/
│
├── assets/
│   └── models/
│       └── face_landmarker.task
│
├── backups/
│   └── Drowsiness_Detection_legacy.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── outputs/
│   ├── evaluation/
│   │   └── manual_test_report.md
│   └── screenshots/
│
├── screenshots/
│
├── src/
│   ├── main.py
│   ├── camera.py
│   ├── face_detection.py
│   ├── eye_tracking.py
│   ├── ear_calculation.py
│   ├── drowsiness_detection.py
│   ├── yawn_detection.py
│   └── alert_system.py
│
├── tests/
├── docs/
├── Drowsiness_Detection.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/balagan1305/driveguard-ai.git
cd driveguard-ai
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m src.main
```

Ensure that your webcam is connected and that the application has camera permission.

### 5. Exit the Application

Press **Q** in the webcam window to close the application.

## How It Works

### Eye-Based Drowsiness Detection

1. Captures live video frames through the webcam.
2. Detects facial landmarks using MediaPipe Face Landmarker.
3. Extracts six landmark points for each eye.
4. Calculates EAR using Euclidean distances.
5. Monitors eye closure using a configurable EAR threshold and elapsed time.
6. Triggers a visual warning and audio alert when prolonged closure is detected.
7. Stops the alert when the eyes reopen.

### Yawn Detection

1. Extracts eight mouth landmark points.
2. Calculates Mouth Aspect Ratio (MAR).
3. Monitors sustained mouth opening.
4. Identifies possible yawning behaviour.
5. Increments the yawn counter once per detected sustained opening.

## Detection Configuration

| Parameter | Value |
|---|---:|
| EAR threshold | 0.23 |
| Eye closure duration | 1.5 seconds |
| MAR threshold | 0.75 |
| Yawn duration | 1.5 seconds |
| Audio frequency | 800 Hz |
| Audio duration | 0.2 seconds |
| Audio volume | 0.2 |

These values are initial prototype settings and may require calibration for different users and environments.

## Testing and Evaluation

Manual functional testing has been performed on the developer's webcam.

Tested functionality includes:

- Webcam initialization and facial landmark detection.
- Normal blinking and prolonged eye closure.
- Visual warning and audio alert activation.
- Alert stopping after eye reopening.
- Mouth tracking and yawn counting.
- Recovery after temporary face tracking loss.
- Moderate head movement and partial mouth occlusion.
- Live FPS display.

The manual test report is available at:

`outputs/evaluation/manual_test_report.md`

Formal accuracy, precision, recall, F1-score and multi-participant evaluation are pending.

## Limitations

- Performance depends on webcam quality, lighting and face visibility.
- Glasses and facial occlusion may affect landmark tracking.
- Sustained mouth opening can also occur during speech.
- Detection thresholds may require individual calibration.
- Manual testing does not establish real-world reliability.
- The current prototype does not control vehicle steering, braking or other vehicle functions.

## Future Enhancements

- More extensive testing across different participants and lighting conditions.
- Quantitative performance evaluation.
- Head-pose estimation.
- Blink frequency and behavioural analysis.
- Improved detection using machine learning.
- More robust alert and monitoring interface.

## Safety Disclaimer

DRIVEGUARD AI is an educational computer vision prototype. It is not a certified automotive driver-monitoring system, medical device or vehicle-control system.

It must not be relied upon to prevent accidents, guarantee driver wakefulness or replace safe driving practices.

## Author

**SRI DEVI BALAGAN**

- GitHub: https://github.com/balagan1305
- LinkedIn: https://linkedin.com/in/sri-devi-balagan