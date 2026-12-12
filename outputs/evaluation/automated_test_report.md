
# DRIVEGUARD AI — Automated Testing Report

## 1. Project Overview

DRIVEGUARD AI is a real-time driver drowsiness detection prototype built using Python, OpenCV and MediaPipe.

This report documents automated unit testing of four core software modules.

## 2. Testing Environment

- Operating System: macOS
- Hardware: MacBook Air M1
- Python Version: 3.14.3
- Testing Framework: Python unittest
- Test Execution Command:

```bash
python -m unittest discover -s tests -v
```

## 3. Test Summary

| Module | Tests Executed | Passed | Failed |
|---|---:|---:|---:|
| EAR Calculation | 4 | 4 | 0 |
| Drowsiness Detection | 5 | 5 | 0 |
| Yawn Detection | 8 | 8 | 0 |
| Alert System | 5 | 5 | 0 |
| **Total** | **22** | **22** | **0** |

## 4. Test Execution Results

### 4.1 EAR Calculation

- Verified EAR calculation.
- Verified average EAR for both eyes.
- Tested invalid landmark count.
- Tested zero horizontal distance handling.

Result: 4/4 PASS

### 4.2 Drowsiness Detection

- Verified normal eye state.
- Tested short eye closure.
- Tested prolonged eye closure.
- Verified alert reset after reopening eyes.
- Tested repeated detection cycles.

Result: 5/5 PASS

### 4.3 Yawn Detection

- Verified normal mouth state.
- Tested short mouth opening.
- Tested sustained mouth opening.
- Verified yawn count increments.
- Verified tracking reset preserves count.
- Verified full reset clears count.
- Tested MAR calculation.
- Tested invalid mouth landmark count.

Result: 8/8 PASS

### 4.4 Alert System

- Verified initial inactive state.
- Tested alert activation.
- Tested repeated start behaviour.
- Tested alert stopping.
- Tested restarting after stopping.

Result: 5/5 PASS

Audio playback was mocked during automated testing to avoid dependence on physical audio hardware.

## 5. Overall Results

- Total automated tests: 22
- Passed: 22
- Failed: 0
- Execution time: 2.049 seconds
- Overall result: SUCCESS

All 22 automated tests passed in a single test suite execution.

## 6. Testing Limitations

- Unit tests verify component-level software behaviour, not real-world detection accuracy.
- No formal precision, recall or F1-score measurements have been established.
- Real-world false alarm rates remain to be evaluated.
- Performance under different lighting conditions, glasses and participant variations requires further testing.
- FPS and detection latency require separate benchmarking.

## 7. Next Steps

1. Measure real-time FPS under consistent conditions.
2. Evaluate drowsiness detection latency.
3. Conduct controlled false-alarm testing.
4. Evaluate robustness under different environmental conditions.
5. Compare the rule-based baseline with a machine-learning approach.

## 8. Conclusion

DRIVEGUARD AI successfully passed all 22 automated unit tests across its four core modules.

These results establish a tested software baseline for further performance evaluation and development.

**Note:** DRIVEGUARD AI is an educational prototype. It is not a certified driver-monitoring or vehicle-control system and must not be relied upon to prevent accidents.
