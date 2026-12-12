import unittest
import numpy as np

from src.ear_calculation import EARCalculator


class TestEARCalculator(unittest.TestCase):

    def setUp(self):
        self.eye_points = np.array([
            [0, 0],
            [1, 1],
            [3, 1],
            [4, 0],
            [3, -1],
            [1, -1]
        ])

    def test_ear_calculation(self):
        ear = EARCalculator.calculate(self.eye_points)
        self.assertAlmostEqual(ear, 0.5)

    def test_average_ear(self):
        left, right, average = EARCalculator.calculate_average(
            self.eye_points,
            self.eye_points
        )

        self.assertAlmostEqual(left, 0.5)
        self.assertAlmostEqual(right, 0.5)
        self.assertAlmostEqual(average, 0.5)

    def test_invalid_landmark_count(self):
        with self.assertRaises(ValueError):
            EARCalculator.calculate(self.eye_points[:4])

    def test_zero_horizontal_distance(self):
        invalid_eye = np.array([
            [1, 0],
            [1, 1],
            [1, 2],
            [1, 0],
            [1, -1],
            [1, -2]
        ])

        with self.assertRaises(ValueError):
            EARCalculator.calculate(invalid_eye)


if __name__ == "__main__":
    unittest.main()