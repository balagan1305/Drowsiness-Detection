import cv2
import time
import json
import math
import statistics
from pathlib import Path

from src.camera import Camera
from src.face_detection import FaceDetector
from src.eye_tracking import EyeTracker
from src.ear_calculation import EARCalculator
from src.drowsiness_detection import DrowsinessDetector
from src.yawn_detection import YawnDetector


def calculate_metrics(values):
    sorted_values = sorted(values)
    count = len(sorted_values)

    p95_index = max(0, math.ceil(0.95 * count) - 1)

    return {
        "average_ms": round(statistics.mean(values) * 1000, 2),
        "median_ms": round(statistics.median(values) * 1000, 2),
        "p95_ms": round(sorted_values[p95_index] * 1000, 2),
        "minimum_ms": round(min(values) * 1000, 2),
        "maximum_ms": round(max(values) * 1000, 2),
    }


def main():
    duration_seconds = 60

    camera = Camera()
    face_detector = FaceDetector()
    eye_tracker = EyeTracker()
    ear_calculator = EARCalculator()

    drowsiness_detector = DrowsinessDetector(
        ear_threshold=0.23,
        closure_duration=1.5
    )

    yawn_detector = YawnDetector(
        mar_threshold=0.75,
        yawn_duration=1.5
    )

    camera_times = []
    pipeline_times = []
    cycle_times = []

    total_frames = 0
    face_detected_frames = 0
    benchmark_completed = False

    try:
        camera.start()

        print("DRIVEGUARD AI - Detailed Performance Benchmark")
        print(f"Test duration: {duration_seconds} seconds")
        print("Keep your face visible during the test.")
        print("No audio alerts will be played.")
        print("-" * 50)

        start_time = time.perf_counter()
        end_time = start_time + duration_seconds

        while time.perf_counter() < end_time:
            cycle_start = time.perf_counter()

            capture_start = time.perf_counter()
            success, frame = camera.read_frame()
            capture_end = time.perf_counter()

            if not success:
                raise RuntimeError("Camera frame could not be captured.")

            pipeline_start = time.perf_counter()

            face_landmarks = face_detector.detect(frame)

            if face_landmarks is not None:
                face_detected_frames += 1

                height, width = frame.shape[:2]

                left_eye, right_eye = eye_tracker.get_eye_points(
                    face_landmarks, width, height
                )

                _, _, average_ear = ear_calculator.calculate_average(
                    left_eye, right_eye
                )

                drowsiness_detector.detect(average_ear)

                mouth_points = eye_tracker.get_mouth_points(
                    face_landmarks, width, height
                )

                mar = YawnDetector.calculate_mar(mouth_points)
                yawn_detector.detect(mar)

            pipeline_end = time.perf_counter()
            cycle_end = time.perf_counter()

            camera_times.append(capture_end - capture_start)
            pipeline_times.append(pipeline_end - pipeline_start)
            cycle_times.append(cycle_end - cycle_start)

            total_frames += 1

            if total_frames % 100 == 0:
                elapsed = cycle_end - start_time
                print(
                    f"Frames: {total_frames} | "
                    f"Elapsed: {elapsed:.1f}s"
                )

        benchmark_end = time.perf_counter()
        benchmark_completed = True

    except Exception as error:
        print(f"\nBenchmark failed: {error}")

    finally:
        camera.release()
        face_detector.close()
        cv2.destroyAllWindows()

    if not benchmark_completed or not cycle_times:
        print("\nBenchmark did not complete. Results were not saved.")
        return

    actual_duration = benchmark_end - start_time

    results = {
        "test_duration_seconds": round(actual_duration, 2),
        "total_frames": total_frames,
        "face_detected_frames": face_detected_frames,
        "face_detection_percentage": round(
            face_detected_frames / total_frames * 100, 2
        ),
        "average_fps": round(total_frames / actual_duration, 2),
        "camera_capture_latency": calculate_metrics(camera_times),
        "detection_pipeline_latency": calculate_metrics(pipeline_times),
        "total_frame_cycle_latency": calculate_metrics(cycle_times),
    }

    print("\n" + "=" * 50)
    print("DETAILED BENCHMARK RESULTS")
    print("=" * 50)

    print(json.dumps(results, indent=4))

    output_path = Path(
        "outputs/evaluation/performance_results_detailed.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()