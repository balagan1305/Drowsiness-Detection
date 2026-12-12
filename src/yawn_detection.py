import time
from scipy.spatial.distance import euclidean


class YawnDetector:
    """Detect sustained mouth opening and count possible yawns."""

    def __init__(self, mar_threshold=0.75, yawn_duration=1.5):

        self.mar_threshold = mar_threshold
        self.yawn_duration = yawn_duration

        self.mouth_open_since = None
        self.is_yawning = False
        self.yawn_count = 0

    @staticmethod
    def calculate_mar(mouth_points):

        if len(mouth_points) != 8:
            raise ValueError("MAR calculation requires exactly 8 mouth points.")

        vertical_1 = euclidean(mouth_points[2], mouth_points[3])
        vertical_2 = euclidean(mouth_points[4], mouth_points[5])
        vertical_3 = euclidean(mouth_points[6], mouth_points[7])

        horizontal = euclidean(mouth_points[0], mouth_points[1])

        if horizontal == 0:
            raise ValueError("Horizontal mouth distance cannot be zero.")

        mar = (vertical_1 + vertical_2 + vertical_3) / (
            3.0 * horizontal
        )

        return float(mar)

    def detect(self, mar):

        current_time = time.monotonic()

        if mar > self.mar_threshold:

            if self.mouth_open_since is None:
                self.mouth_open_since = current_time

            open_duration = current_time - self.mouth_open_since

            if (
                open_duration >= self.yawn_duration
                and not self.is_yawning
            ):

                self.is_yawning = True
                self.yawn_count += 1

        else:

            self.mouth_open_since = None
            self.is_yawning = False
            open_duration = 0.0

        if self.mouth_open_since is not None:
            open_duration = current_time - self.mouth_open_since

        return {
            "is_yawning": self.is_yawning,
            "mouth_open": mar > self.mar_threshold,
            "open_duration": round(open_duration, 2),
            "mar": round(mar, 3),
            "yawn_count": self.yawn_count
        }
    def reset_tracking(self):
        """Reset mouth tracking without clearing the session count."""

        self.mouth_open_since = None
        self.is_yawning = False

    def reset(self):
        """Reset the complete yawn detection session."""

        self.reset_tracking()
        self.yawn_count = 0
