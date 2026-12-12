
import time


class DrowsinessDetector:
    """Detect prolonged eye closure using EAR and elapsed time."""

    def __init__(self, ear_threshold=0.23, closure_duration=1.5):

        self.ear_threshold = ear_threshold
        self.closure_duration = closure_duration

        self.eyes_closed_since = None
        self.is_drowsy = False

    def detect(self, average_ear):

        current_time = time.monotonic()

        # Check whether eyes are closed
        if average_ear < self.ear_threshold:

            if self.eyes_closed_since is None:
                self.eyes_closed_since = current_time

            closed_duration = current_time - self.eyes_closed_since

            if closed_duration >= self.closure_duration:
                self.is_drowsy = True

        else:
            # Reset when eyes reopen
            self.eyes_closed_since = None
            self.is_drowsy = False
            closed_duration = 0.0

        if self.eyes_closed_since is not None:
            closed_duration = current_time - self.eyes_closed_since

        return {
            "is_drowsy": self.is_drowsy,
            "eyes_closed": average_ear < self.ear_threshold,
            "closed_duration": round(closed_duration, 2),
            "average_ear": round(average_ear, 3)
        }

    def reset(self):
        """Reset detection state."""
        self.eyes_closed_since = None
        self.is_drowsy = False
