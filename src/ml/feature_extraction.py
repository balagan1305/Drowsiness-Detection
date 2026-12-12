import numpy as np


FEATURE_NAMES = [
    "average_ear",
    "closed_duration",
    "blink_frequency",
    "mar",
    "yawn_duration",
    "yawn_count",
    "pitch",
    "yaw",
    "roll",
]


class DrowsinessFeatureExtractor:
    """Extract ML features from existing drowsiness detection outputs."""

    def extract(
        self,
        drowsiness_result,
        yawn_result,
        head_pose
    ):
        """Return a validated feature dictionary."""

        head_pose = head_pose or {}

        features = {
            "average_ear": drowsiness_result["average_ear"],
            "closed_duration": drowsiness_result["closed_duration"],
            "blink_frequency": drowsiness_result[
                "blink_frequency_per_minute"
            ],
            "mar": yawn_result["mar"],
            "yawn_duration": yawn_result["open_duration"],
            "yawn_count": yawn_result["yawn_count"],
            "pitch": head_pose.get("pitch", 0.0),
            "yaw": head_pose.get("yaw", 0.0),
            "roll": head_pose.get("roll", 0.0),
        }

        values = np.asarray(
            list(features.values()),
            dtype=np.float64
        )

        if not np.all(np.isfinite(values)):
            raise ValueError("ML features must contain finite values.")

        return {
            name: float(value)
            for name, value in features.items()
        }
