import unittest
from unittest.mock import patch
import numpy as np

from src.head_pose import HeadPoseEstimator


class TestHeadPoseEstimator(unittest.TestCase):

    def setUp(self):
        self.estimator = HeadPoseEstimator()

        # Create 468 mock MediaPipe landmarks.
        self.landmarks = [
            type("Landmark", (), {"x": 0.5, "y": 0.5, "z": 0.0})()
            for _ in range(468)
        ]

    @patch("src.head_pose.cv2.solvePnP")
    @patch("src.head_pose.cv2.RQDecomp3x3")
    @patch("src.head_pose.cv2.Rodrigues")
    def test_successful_estimation(
        self, mock_rodrigues, mock_decomp, mock_solve
    ):
        mock_solve.return_value = (
            True,
            np.zeros((3, 1)),
            np.zeros((3, 1))
        )

        mock_rodrigues.return_value = (
            np.eye(3),
            None
        )

        mock_decomp.return_value = (
            (10.0, 20.0, 5.0),
            None,
            None,
            None,
            None
        )

        result = self.estimator.estimate(
            self.landmarks, 640, 480
        )

        self.assertEqual(
            set(result.keys()),
            {"pitch", "yaw", "roll"}
        )

        self.assertEqual(result["pitch"], 10.0)
        self.assertEqual(result["yaw"], 20.0)
        self.assertEqual(result["roll"], 5.0)

    @patch("src.head_pose.cv2.solvePnP")
    def test_failed_estimation(self, mock_solve):
        mock_solve.return_value = (
            False,
            None,
            None
        )

        result = self.estimator.estimate(
            self.landmarks, 640, 480
        )

        self.assertIsNone(result)

    def test_model_points_shape(self):
        self.assertEqual(
            self.estimator.model_points.shape,
            (6, 3)
        )

    def test_landmark_indices_count(self):
        self.assertEqual(
            len(self.estimator.LANDMARK_INDICES),
            6
        )


if __name__ == "__main__":
    unittest.main()
