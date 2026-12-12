import numpy as np


# MediaPipe eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# MediaPipe mouth landmark indices
MOUTH = [78, 308, 13, 14, 82, 87, 312, 317]


class EyeTracker:
    """Extract eye and mouth landmarks from a detected face."""

    def get_eye_points(self, face_landmarks, frame_width, frame_height):

        left_eye = self._extract_points(
            face_landmarks, LEFT_EYE, frame_width, frame_height
        )

        right_eye = self._extract_points(
            face_landmarks, RIGHT_EYE, frame_width, frame_height
        )

        return left_eye, right_eye

    def get_mouth_points(self, face_landmarks, frame_width, frame_height):

        mouth = self._extract_points(
            face_landmarks, MOUTH, frame_width, frame_height
        )

        return mouth

    @staticmethod
    def _extract_points(landmarks, indices, width, height):

        points = []

        for index in indices:

            landmark = landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append([x, y])

        return np.array(points, dtype=np.int32)