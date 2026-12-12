
import time
import unittest
import numpy as np

from src.yawn_detection import YawnDetector


class TestYawnDetector(unittest.TestCase):

    def setUp(self):
        self.detector = YawnDetector(
            mar_threshold=0.75,
            yawn_duration=0.2
        )

    def test_normal_mouth_state(self):
        result = self.detector.detect(0.40)
        self.assertFalse(result["is_yawning"])

    def test_short_mouth_opening(self):
        result = self.detector.detect(0.90)
        self.assertFalse(result["is_yawning"])

    def test_sustained_mouth_opening(self):
        self.detector.detect(0.90)
        time.sleep(0.25)

        result = self.detector.detect(0.90)

        self.assertTrue(result["is_yawning"])
        self.assertEqual(result["yawn_count"], 1)

    def test_yawn_count_increments(self):
        self.detector.detect(0.90)
        time.sleep(0.25)
        self.detector.detect(0.90)

        self.detector.detect(0.40)
        self.detector.detect(0.90)
        time.sleep(0.25)

        result = self.detector.detect(0.90)

        self.assertEqual(result["yawn_count"], 2)

    def test_tracking_reset_preserves_count(self):
        self.detector.detect(0.90)
        time.sleep(0.25)
        self.detector.detect(0.90)

        self.detector.reset_tracking()

        result = self.detector.detect(0.40)

        self.assertEqual(result["yawn_count"], 1)
        self.assertFalse(result["is_yawning"])

    def test_full_reset_clears_count(self):
        self.detector.detect(0.90)
        time.sleep(0.25)
        self.detector.detect(0.90)

        self.detector.reset()

        self.assertEqual(self.detector.yawn_count, 0)
        self.assertFalse(self.detector.is_yawning)

    def test_mar_calculation(self):
        mouth_points = np.array([
            [0, 0],
            [10, 0],
            [2, 3],
            [2, -3],
            [5, 3],
            [5, -3],
            [8, 3],
            [8, -3]
        ])

        mar = YawnDetector.calculate_mar(mouth_points)

        self.assertAlmostEqual(mar, 0.6)

    def test_invalid_mouth_landmark_count(self):
        with self.assertRaises(ValueError):
            YawnDetector.calculate_mar(np.zeros((6, 2)))


if __name__ == "__main__":
    unittest.main()
