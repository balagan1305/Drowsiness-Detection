
import cv2
import time
import json
import statistics
from pathlib import Path

from src.camera import Camera
from src.face_detection import FaceDetector
from src.eye_tracking import EyeTracker
from src.ear_calculation import EARCalculator
from src.drowsiness_detection import DrowsinessDetector
from src.yawn_detection import YawnDetector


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

    frame_times = []
    total_frames = 0
    face_detected_frames = 0

    try:
        camera.start()

        print("DRIVEGUARD AI Performance Benchmark")
        print("-----------------------------------")
        print(f"Test duration: {duration_seconds} seconds")
        print("Keep your face visible and look naturally at the camera.")
        print("Audio alerts are disabled during this benchmark.")
        print("Benchmark running...\n")

        start_time = time.perf_counter()
        end_time = start_time + duration_seconds

        while time.perf_counter() < end_time:

            frame_start = time.perf_counter()

            success, frame = camera.read_frame()

            if not success:
                print("Camera frame capture failed.")
                break

            height, width = frame.shape[:2]

            face_landmarks = face_detector.detect(frame)

            if face_landmarks is not None:

                face_detected_frames += 1

                left_eye, right_eye = eye_tracker.get_eye_points(
                    face_landmarks,
                    width,
                    height
                )

                _, _, average_ear = (
                    ear_calculator.calculate_average(
                        left_eye,
                        right_eye
                    )
                )

                drowsiness_detector.detect(average_ear)

                mouth_points = eye_tracker.get_mouth_points(
                    face_landmarks,
                    width,
                    height
                )

                mar = YawnDetector.calculate_mar(mouth_points)

                yawn_detector.detect(mar)

            frame_end = time.perf_counter()

            processing_time = frame_end - frame_start

            frame_times.append(processing_time)
            total_frames += 1

            if total_frames % 100 == 0:
                elapsed = time.perf_counter() - start_time
                print(
                    f"Frames: {total_frames} | "
                    f"Elapsed: {elapsed:.1f}s"
                )

    except Exception as error:
        print(f"\nBenchmark error: {error}")

    finally:
        camera.release()
        face_detector.close()
        cv2.destroyAllWindows()

    if not frame_times:
        print("No frames were processed. Benchmark failed.")
        return

    actual_duration = time.perf_counter() - start_time

    average_latency = statistics.mean(frame_times)
    median_latency = statistics.median(frame_times)

    sorted_times = sorted(frame_times)
    p95_index = min(
        len(sorted_times) - 1,
        int(0.95 * len(sorted_times))
    )
    p95_latency = sorted_times[p95_index]

    average_fps = total_frames / actual_duration

    results = {
        "test_duration_seconds": round(actual_duration, 2),
        "total_frames": total_frames,
        "face_detected_frames": face_detected_frames,
        "face_detection_percentage": round(
            face_detected_frames / total_frames * 100, 2
        ),
        "average_fps": round(average_fps, 2),
        "average_latency_ms": round(average_latency * 1000, 2),
        "median_latency_ms": round(median_latency * 1000, 2),
        "p95_latency_ms": round(p95_latency * 1000, 2),
        "minimum_latency_ms": round(min(frame_times) * 1000, 2),
        "maximum_latency_ms": round(max(frame_times) * 1000, 2)
    }

    output_path = Path("outputs/evaluation/performance_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nBenchmark Results")
    print("-----------------")

    for key, value in results.items():
        print(f"{key}: {value}")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
