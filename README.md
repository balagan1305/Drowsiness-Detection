# DRIVEGUARD AI 🚗
### Real-Time Driver Drowsiness Detection Using Computer Vision

DRIVEGUARD AI is a computer vision-based driver monitoring prototype that detects behavioural signs associated with drowsiness using a webcam.

The system analyses facial landmarks, eye closure duration, and mouth movement to identify possible drowsiness and yawning. It provides visual warnings and audio alerts through the desktop application.

The project also includes a Streamlit dashboard with an experimental browser-based live camera interface and performance metrics.

---

## Project Highlights

- Real-time facial landmark detection using MediaPipe.
- Eye Aspect Ratio (EAR)-based drowsiness detection.
- Mouth Aspect Ratio (MAR)-based yawn detection.
- Duration-based detection to avoid triggering on normal blinks.
- Visual warnings and repeating audio alerts.
- Automatic alert stopping when eyes reopen.
- Yawn counting and face-tracking recovery.

- Blink-frequency analysis using a rolling 60-second window.

- Head-pose estimation (pitch, yaw and roll).

- Live dashboard metrics: EAR, MAR, blink count, yawn count and processing FPS.
- Live FPS monitoring.
- Streamlit monitoring dashboard.
- Automated unit tests and performance benchmarking.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| OpenCV | Webcam processing |
| MediaPipe | Facial landmark detection |
| NumPy | Numerical operations |
| SciPy | Distance calculations |
| SoundDevice | Audio alerts |
| Streamlit | Monitoring dashboard |
| Streamlit-WebRTC | Browser-based video processing |
| Pytest | Automated testing |

## Project Architecture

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
├── dashboard/
│   └── app.py
│
├── outputs/
│   └── evaluation/
│       ├── manual_test_report.md
│       ├── automated_test_report.md
│       ├── performance_benchmark.py
│       ├── performance_benchmark_v1.py
│       ├── performance_results.json
│       └── performance_results_detailed.json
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
│   ├── test_alert_system.py
│   ├── test_drowsiness_detection.py
│   ├── test_ear_calculation.py
│   └── test_yawn_detection.py
│
├── Drowsiness_Detection.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/balagan1305/Driveguard-AI.git
cd Driveguard-AI
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Ensure the MediaPipe Face Landmarker model is available at:

```text
assets/models/face_landmarker.task
```

### 4. Run the desktop application

```bash
python -m src.main
```

Allow webcam access when prompted. Press **Q** to exit.

### 5. Run the Streamlit dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open the displayed local URL in your browser. Allow camera permission and select **START** to attempt live monitoring.

*Note: The browser-based WebRTC camera connection is experimental and still undergoing verification.*

## How It Works

### 1. Facial Landmark Detection

MediaPipe Face Landmarker identifies facial landmarks from webcam frames. The eye and mouth regions are extracted for analysis.

### 2. Eye Aspect Ratio (EAR)

EAR measures the relationship between vertical and horizontal eye distances.

\[
EAR = \frac{d_1+d_2}{2d_h}
\]

A reduction in EAR indicates eye closure. The system monitors how long the eyes remain closed rather than triggering on every normal blink.

### 3. Drowsiness Detection

When the average EAR remains below the configured threshold for the specified duration, the system identifies possible drowsiness.

The desktop application activates a visual warning and repeating audio alert. The alert stops when the eyes reopen.

### 4. Mouth Aspect Ratio (MAR)

MAR measures mouth opening using facial landmark distances.

Sustained mouth opening beyond the configured threshold is classified as a possible yawn. A counter records detected yawns.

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

These are initial prototype settings and may require calibration for different users and environments.

## Testing and Evaluation

### Automated Testing

The project includes unit tests for:

- EAR calculation.
- Drowsiness detection.
- Yawn detection.
- Alert system behaviour.

**22 automated unit tests passed** during the recorded test run.

The detailed report is available at:

`outputs/evaluation/automated_test_report.md`

### Manual Functional Testing

Tested functionality includes:

- Webcam initialization.
- Facial and eye landmark detection.
- Normal blinking and prolonged eye closure.
- Visual warning and audio alert activation.
- Alert stopping after eye reopening.
- Yawn detection and counting.
- Recovery after temporary face tracking loss.
- Moderate head movement and partial mouth occlusion.
- Live FPS display.

See `outputs/evaluation/manual_test_report.md`.

### Performance Benchmark

A 60-second benchmark was conducted to measure the detection pipeline.

| Metric | Result |
|---|---:|
| Test duration | 60.01 seconds |
| Total frames | 1,800 |
| Face detection rate | 96.83% |
| Average FPS | 29.99 |
| Average detection pipeline latency | 11.32 ms |
| Average total frame cycle latency | 33.34 ms |
| P95 total frame cycle latency | 34.81 ms |

**Interpretation:** These results describe one benchmark run on the development setup. Face detection rate is not equivalent to drowsiness classification accuracy. The benchmark does not establish real-world safety or reliability.

Detailed results are available in:

- `outputs/evaluation/performance_results.json`
- `outputs/evaluation/performance_results_detailed.json`

## Limitations

- Performance depends on webcam quality and lighting conditions.
- Glasses, facial occlusion, and head movement may affect landmark detection.
- Speech can sometimes resemble sustained mouth opening.
- Detection thresholds may require individual calibration.
- Multi-participant and extensive real-world testing remain pending.
- Browser-based camera integration is still being verified.
- The prototype does not control vehicle steering, braking, or other functions.

## Future Enhancements

- Extensive testing across participants and lighting conditions.
- Quantitative detection evaluation.
- Head-pose estimation.
- Blink-frequency analysis.
- Machine learning-based detection enhancement.
- Improved real-time monitoring interface.

## Safety Disclaimer

DRIVEGUARD AI is an educational computer vision research prototype. It is not a certified automotive driver-monitoring system, medical device, or vehicle-control system.

It cannot guarantee driver wakefulness or prevent accidents. It must never replace safe driving practices or certified vehicle safety systems.

---

## Author

**SRI DEVI BALAGAN**

- GitHub: https://github.com/balagan1305
- LinkedIn: https://linkedin.com/in/sri-devi-balagan-m-0662a22b4/