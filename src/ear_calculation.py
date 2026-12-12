
import numpy as np
from scipy.spatial.distance import euclidean


class EARCalculator:
    """Calculate Eye Aspect Ratio (EAR) from six eye landmarks."""

    @staticmethod
    def calculate(eye_points):
        """
        Calculate EAR using six eye landmark coordinates.

        EAR = (vertical distance 1 + vertical distance 2)
              / (2 * horizontal distance)
        """

        if len(eye_points) != 6:
            raise ValueError("EAR calculation requires exactly 6 eye points.")

        # Vertical distances
        vertical_1 = euclidean(eye_points[1], eye_points[5])
        vertical_2 = euclidean(eye_points[2], eye_points[4])

        # Horizontal distance
        horizontal = euclidean(eye_points[0], eye_points[3])

        if horizontal == 0:
            raise ValueError("Horizontal eye distance cannot be zero.")

        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

        return float(ear)

    @staticmethod
    def calculate_average(left_eye, right_eye):
        """Calculate average EAR for both eyes."""

        left_ear = EARCalculator.calculate(left_eye)
        right_ear = EARCalculator.calculate(right_eye)

        average_ear = (left_ear + right_ear) / 2.0

        return left_ear, right_ear, average_ear
