
import time
import unittest

from src.drowsiness_detection import DrowsinessDetector


class TestDrowsinessDetector(unittest.TestCase):

    def setUp(self):
        self.detector = DrowsinessDetector(
            ear_threshold=0.23,
            closure_duration=0.2
        )

    def test_normal_eye_state(self):
        result = self.detector.detect(0.30)
        self.assertFalse(result["is_drowsy"])

    def test_short_eye_closure(self):
        result = self.detector.detect(0.15)
        self.assertFalse(result["is_drowsy"])

    def test_prolonged_eye_closure(self):
        self.detector.detect(0.15)
        time.sleep(0.25)

        result = self.detector.detect(0.15)
        self.assertTrue(result["is_drowsy"])

    def test_reopening_eyes_resets_alert(self):
        self.detector.detect(0.15)
        time.sleep(0.25)

        self.detector.detect(0.15)
        result = self.detector.detect(0.30)

        self.assertFalse(result["is_drowsy"])
        self.assertFalse(result["eyes_closed"])

    def test_repeated_detection_cycles(self):
        self.detector.detect(0.15)
        time.sleep(0.25)
        self.assertTrue(self.detector.detect(0.15)["is_drowsy"])

        self.detector.detect(0.30)
        self.assertFalse(self.detector.detect(0.15)["is_drowsy"])


if __name__ == "__main__":
    unittest.main()
