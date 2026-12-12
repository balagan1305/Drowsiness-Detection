import time
import unittest
from unittest.mock import patch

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

    @patch("src.drowsiness_detection.time.monotonic")
    def test_normal_blink_increments_count(self, mock_time):
        mock_time.side_effect = [1.0, 1.15]

        self.detector.detect(0.15)
        result = self.detector.detect(0.30)

        self.assertEqual(result["blink_count"], 1)
        self.assertEqual(result["blink_frequency_per_minute"], 1)

    @patch("src.drowsiness_detection.time.monotonic")
    def test_prolonged_closure_not_counted_as_blink(self, mock_time):
        mock_time.side_effect = [1.0, 1.25]

        self.detector.detect(0.15)
        result = self.detector.detect(0.30)

        self.assertEqual(result["blink_count"], 0)

    @patch("src.drowsiness_detection.time.monotonic")
    def test_blink_frequency_uses_rolling_60_seconds(self, mock_time):
        mock_time.side_effect = [1.0, 1.15, 2.0, 2.15, 62.0]

        self.detector.detect(0.15)
        self.detector.detect(0.30)
        self.detector.detect(0.15)
        self.detector.detect(0.30)

        result = self.detector.detect(0.30)

        self.assertEqual(result["blink_count"], 2)
        self.assertEqual(result["blink_frequency_per_minute"], 1)

    @patch("src.drowsiness_detection.time.monotonic")
    def test_reset_preserves_blink_history(self, mock_time):
        mock_time.side_effect = [1.0, 1.15, 2.0]

        self.detector.detect(0.15)
        self.detector.detect(0.30)

        self.detector.reset()
        result = self.detector.detect(0.30)

        self.assertEqual(result["blink_count"], 1)
        self.assertEqual(result["blink_frequency_per_minute"], 1)


if __name__ == "__main__":
    unittest.main()
