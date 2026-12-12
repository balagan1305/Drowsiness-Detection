
import mediapipe as mp


class FaceDetector:
    """Detect facial landmarks using MediaPipe Face Landmarker."""

    def __init__(self, model_path="assets/models/face_landmarker.task"):

        self.mp = mp

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1
        )

        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        )

        self.last_timestamp_ms = -1

    def detect(self, frame):
        """Detect facial landmarks from an OpenCV BGR frame."""

        rgb_frame = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=__import__("cv2").cvtColor(
                frame, __import__("cv2").COLOR_BGR2RGB
            )
        )

        timestamp_ms = max(
            self.last_timestamp_ms + 1,
            __import__("time").monotonic_ns() // 1_000_000
        )

        self.last_timestamp_ms = timestamp_ms

        results = self.detector.detect_for_video(
            rgb_frame,
            timestamp_ms
        )

        if not results.face_landmarks:
            return None

        return results.face_landmarks[0]

    def close(self):
        """Release MediaPipe resources."""
        self.detector.close()
