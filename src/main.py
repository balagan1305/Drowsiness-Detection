import cv2
import time

from src.camera import Camera
from src.face_detection import FaceDetector
from src.eye_tracking import EyeTracker
from src.ear_calculation import EARCalculator
from src.drowsiness_detection import DrowsinessDetector
from src.yawn_detection import YawnDetector
from src.alert_system import AlertSystem
from src.head_pose import HeadPoseEstimator

def main():

    camera = Camera()
    face_detector = FaceDetector()
    eye_tracker = EyeTracker()
    head_pose_estimator = HeadPoseEstimator()
    ear_calculator = EARCalculator()

    drowsiness_detector = DrowsinessDetector(
        ear_threshold=0.23,
        closure_duration=1.5
    )

    yawn_detector = YawnDetector(
        mar_threshold=0.75,
        yawn_duration=1.5
    )

    alert_system = AlertSystem(
        frequency=800,
        duration=0.2,
        volume=0.2
    )
    # FPS monitoring
    previous_frame_time = time.monotonic()
    fps = 0.0

    try:

        camera.start()

        print("DRIVEGUARD AI started!")
        print("Press Q to quit.")

        while True:

            success, frame = camera.read_frame()

            if not success:
                print("Unable to capture webcam frame.")
                break

            height, width = frame.shape[:2]

            face_landmarks = face_detector.detect(frame)

            if face_landmarks is None:

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2
                )

                alert_system.stop()
                drowsiness_detector.reset()
                yawn_detector.reset_tracking()

            else:

                # Extract eye landmarks
                left_eye, right_eye = eye_tracker.get_eye_points(
                    face_landmarks,
                    width,
                    height
                )

                # Calculate EAR
                left_ear, right_ear, average_ear = (
                    ear_calculator.calculate_average(
                        left_eye,
                        right_eye
                    )
                )

                result = drowsiness_detector.detect(average_ear)
                # Estimate head pose
                head_pose = head_pose_estimator.estimate(
                    face_landmarks,
                    width,
                    height
                )
                # Extract mouth landmarks
                mouth_points = eye_tracker.get_mouth_points(
                    face_landmarks,
                    width,
                    height
                )

                # Calculate MAR and detect yawning
                mar = YawnDetector.calculate_mar(mouth_points)
                yawn_result = yawn_detector.detect(mar)

                # Draw eye landmarks
                for point in left_eye:
                    cv2.circle(
                        frame, tuple(point), 2, (0, 255, 0), -1
                    )

                for point in right_eye:
                    cv2.circle(
                        frame, tuple(point), 2, (0, 255, 0), -1
                    )

                # Draw mouth landmarks
                for point in mouth_points:
                    cv2.circle(
                        frame, tuple(point), 2, (255, 0, 255), -1
                    )

                # Display EAR
                cv2.putText(
                    frame,
                    f"EAR: {average_ear:.3f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Display MAR
                cv2.putText(
                    frame,
                    f"MAR: {mar:.3f}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Display mouth status
                mouth_status = (
                    "MOUTH OPEN"
                    if yawn_result["mouth_open"]
                    else "MOUTH CLOSED"
                )

                cv2.putText(
                    frame,
                    mouth_status,
                    (20, 190),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )
                # Display head orientation
                if head_pose is not None:
                    cv2.putText(
                        frame,
                        f"PITCH: {head_pose['pitch']:.1f}",
                        (20, 370),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"YAW: {head_pose['yaw']:.1f}",
                        (20, 400),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"ROLL: {head_pose['roll']:.1f}",
                        (20, 430),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )
                # Eye closure detection
                if result["is_drowsy"]:

                    cv2.putText(
                        frame,
                        "DROWSINESS DETECTED - WAKE UP!",
                        (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                    alert_system.start()

                else:

                    alert_system.stop()

                    status = (
                        "EYES CLOSED"
                        if result["eyes_closed"]
                        else "ALERT"
                    )

                    cv2.putText(
                        frame,
                        status,
                        (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                # Yawning detection
                if yawn_result["is_yawning"]:

                    cv2.putText(
                        frame,
                        "YAWNING DETECTED",
                        (20, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2
                    )

                # Display total yawn count
                cv2.putText(
                    frame,
                    f"TOTAL YAWNS: {yawn_result['yawn_count']}",
                    (20, 230),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )
            # Calculate smoothed FPS
            current_frame_time = time.monotonic()
            elapsed_time = current_frame_time - previous_frame_time

            if elapsed_time > 0:
                instant_fps = 1.0 / elapsed_time

                if fps == 0.0:
                    fps = instant_fps
                else:
                    fps = (0.9 * fps) + (0.1 * instant_fps)

            previous_frame_time = current_frame_time

            # Display blink statistics
            if face_landmarks is not None:
                cv2.putText(
                    frame,
                    f"TOTAL BLINKS: {result['blink_count']}",
                    (20, 270),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"BLINKS / MIN: {result['blink_frequency_per_minute']}",
                    (20, 300),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

            # Display FPS
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 330),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
            cv2.imshow("DRIVEGUARD AI", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        alert_system.close()
        camera.release()
        face_detector.close()
        cv2.destroyAllWindows()

        print("DRIVEGUARD AI stopped safely.")


if __name__ == "__main__":
    main()
