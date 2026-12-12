import cv2
import numpy as np


class HeadPoseEstimator:
    """Estimate head orientation using MediaPipe facial landmarks."""

    LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

    def __init__(self):
        self.model_points = np.array([
            [0.0, 0.0, 0.0],          # Nose tip
            [0.0, -330.0, -65.0],     # Chin
            [-225.0, 170.0, -135.0],  # Left eye
            [225.0, 170.0, -135.0],   # Right eye
            [-150.0, -150.0, -125.0], # Left mouth
            [150.0, -150.0, -125.0]   # Right mouth
        ], dtype=np.float64)

    def estimate(self, face_landmarks, frame_width, frame_height):
        """Return pitch, yaw and roll in degrees."""

        image_points = np.array([
            [
                face_landmarks[index].x * frame_width,
                face_landmarks[index].y * frame_height
            ]
            for index in self.LANDMARK_INDICES
        ], dtype=np.float64)

        focal_length = frame_width
        center = (
            frame_width / 2,
            frame_height / 2
        )

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion_coefficients = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points,
            image_points,
            camera_matrix,
            distortion_coefficients,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        angles = cv2.RQDecomp3x3(rotation_matrix)[0]

        pitch, yaw, roll = angles

        return {
            "pitch": round(float(pitch), 2),
            "yaw": round(float(yaw), 2),
            "roll": round(float(roll), 2)
        }
