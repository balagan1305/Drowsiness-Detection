import unittest

from src.ml.feature_extraction import (
    DrowsinessFeatureExtractor,
    FEATURE_NAMES,
)


class TestDrowsinessFeatureExtractor(unittest.TestCase):

    def setUp(self):
        self.extractor = DrowsinessFeatureExtractor()

        self.drowsiness = {
            "average_ear": 0.21,
            "closed_duration": 0.4,
            "blink_frequency_per_minute": 18
        }

        self.yawn = {
            "mar": 0.65,
            "open_duration": 0.2,
            "yawn_count": 2
        }

    def test_extracts_all_nine_features(self):
        features = self.extractor.extract(
            self.drowsiness,
            self.yawn,
            {"pitch": 5.2, "yaw": -3.1, "roll": 1.4}
        )

        self.assertEqual(len(features), 9)
        self.assertEqual(list(features.keys()), FEATURE_NAMES)

    def test_missing_head_pose_uses_zero(self):
        features = self.extractor.extract(
            self.drowsiness,
            self.yawn,
            None
        )

        self.assertEqual(features["pitch"], 0.0)
        self.assertEqual(features["yaw"], 0.0)
        self.assertEqual(features["roll"], 0.0)

    def test_rejects_non_finite_values(self):
        self.drowsiness["average_ear"] = float("nan")

        with self.assertRaises(ValueError):
            self.extractor.extract(
                self.drowsiness,
                self.yawn,
                None
            )


if __name__ == "__main__":
    unittest.main()
