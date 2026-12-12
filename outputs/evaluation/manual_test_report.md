# DRIVEGUARD AI — Manual Testing Report

## 1. Project Overview

DRIVEGUARD AI is a computer-vision-based driver drowsiness monitoring prototype developed using Python, OpenCV and MediaPipe.

The system monitors facial landmarks, estimates eye closure using Eye Aspect Ratio (EAR), identifies sustained mouth opening using Mouth Aspect Ratio (MAR), and provides an audio warning when prolonged eye closure is detected.

## 2. Test Environment

| Component | Configuration |
|---|---|
| Device | MacBook Air M1 |
| Operating System | macOS |
| Programming Language | Python 3.14.3 |
| Computer Vision | OpenCV 5.1.0.95 |
| Face Landmark Detection | MediaPipe 1.3.0 |
| Numerical Processing | NumPy 2.5.5 |
| Audio | SoundDevice 0.5.6 |
| Input | Built-in webcam |

## 3. Functional Test Results

| Test ID | Test Scenario | Expected Behaviour | Observed Result | Status |
|---|---|---|---|---|
| TC-01 | Webcam initialization | Camera opens and captures frames | Camera opened successfully | PASS |
| TC-02 | Face detection | Detect facial landmarks | Face and eye landmarks detected | PASS |
| TC-03 | Normal blinking | No drowsiness warning | No false warning observed during manual test | PASS |
| TC-04 | Prolonged eye closure | Trigger warning after configured duration | Warning appeared after sustained closure | PASS |
| TC-05 | Eye reopening | Stop warning and audio | Warning disappeared and beep stopped | PASS |
| TC-06 | Audio alert | Play audible warning | Beep successfully heard | PASS |
| TC-07 | Mouth tracking | Extract mouth landmarks and calculate MAR | Mouth tracking worked | PASS |
| TC-08 | Yawn detection | Detect sustained mouth opening | Yawn detection triggered | PASS |
| TC-09 | Yawn counting | Increment count once per sustained opening | Count incremented correctly | PASS |
| TC-10 | Face tracking loss | Recover when face returns | Detection recovered after face returned | PASS |
| TC-11 | Yawn count persistence | Preserve count during temporary face tracking loss | Count remained unchanged | PASS |
| TC-12 | Head movement | Maintain tracking during moderate head movement | Tracking worked during tested movements | PASS |
| TC-13 | Partial mouth occlusion | Recover tracking after obstruction is removed | Tracking recovered | PASS |
| TC-14 | FPS monitoring | Display live processing FPS | FPS counter displayed successfully | PASS |

## 4. Detection Configuration

| Parameter | Configured Value |
|---|---:|
| EAR threshold | 0.23 |
| Eye closure duration | 1.5 seconds |
| MAR threshold | 0.75 |
| Yawn duration | 1.5 seconds |
| Audio frequency | 800 Hz |
| Audio duration | 0.2 seconds |
| Audio volume | 0.2 |

These are initial prototype settings and may require calibration across different users and conditions.

## 5. Evaluation Limitations

- Testing has been performed manually using the developer's webcam.
- Formal accuracy, precision, recall and F1-score have not yet been measured.
- Performance across multiple participants has not yet been evaluated.
- Lighting conditions, glasses and different camera positions require broader testing.
- Sustained mouth opening may also occur during speech; MAR-based detection cannot conclusively identify every true yawn.
- FPS observations are not yet a formal benchmark.

## 6. Overall Result

The current prototype successfully demonstrates face landmark tracking, eye closure monitoring, sustained mouth opening detection, yawn counting, visual warnings, audio alerts and live FPS display in the tested environment.

Further quantitative evaluation and testing under varied real-world conditions are required before making reliability or safety claims.

**Project Status:** Functional prototype — manual testing completed; formal evaluation pending.

**Safety Note:** DRIVEGUARD AI is an educational prototype, not a certified driver-monitoring or vehicle-control system. It must not be relied upon to prevent accidents or replace safe driving practices.
