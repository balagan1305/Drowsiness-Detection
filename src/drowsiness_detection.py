
import time
from collections import deque


class DrowsinessDetector:
    """Detect prolonged eye closure and monitor blink frequency."""

    def __init__(self, ear_threshold=0.23, closure_duration=1.5):
        self.ear_threshold = ear_threshold
        self.closure_duration = closure_duration

        self.eyes_closed_since = None
        self.is_drowsy = False

        self.blink_count = 0
        self.blink_timestamps = deque()
        self.blink_window = 60.0

    def detect(self, average_ear):
        current_time = time.monotonic()
        eyes_closed = average_ear < self.ear_threshold

        if eyes_closed:
            if self.eyes_closed_since is None:
                self.eyes_closed_since = current_time

            closed_duration = current_time - self.eyes_closed_since

            if closed_duration >= self.closure_duration:
                self.is_drowsy = True

        else:
            if self.eyes_closed_since is not None:
                closed_duration = current_time - self.eyes_closed_since

                # Count only completed normal-duration blinks.
                if 0.05 <= closed_duration < self.closure_duration:
                    self.blink_count += 1
                    self.blink_timestamps.append(current_time)

            self.eyes_closed_since = None
            self.is_drowsy = False
            closed_duration = 0.0

        if self.eyes_closed_since is not None:
            closed_duration = current_time - self.eyes_closed_since

        # Keep only blink events from the latest 60 seconds.
        while (
            self.blink_timestamps
            and current_time - self.blink_timestamps[0] > self.blink_window
        ):
            self.blink_timestamps.popleft()

        blink_frequency = len(self.blink_timestamps)

        return {
            "is_drowsy": self.is_drowsy,
            "eyes_closed": eyes_closed,
            "closed_duration": round(closed_duration, 2),
            "average_ear": round(average_ear, 3),
            "blink_count": self.blink_count,
            "blink_frequency_per_minute": blink_frequency
        }

    def reset(self):
        """Reset detection state."""
        self.eyes_closed_since = None
        self.is_drowsy = False
