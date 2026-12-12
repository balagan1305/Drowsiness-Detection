
import sounddevice as sd
import numpy as np
import threading


class AlertSystem:
    """Generate an audio warning when drowsiness is detected."""

    def __init__(self, frequency=1000, duration=0.3, volume=0.5):

        self.frequency = frequency
        self.duration = duration
        self.volume = volume

        self.is_active = False
        self.alert_thread = None
        self.stop_event = threading.Event()

    def _play_beep(self):

        sample_rate = 44100

        t = np.linspace(
            0,
            self.duration,
            int(sample_rate * self.duration),
            endpoint=False
        )

        beep = self.volume * np.sin(
            2 * np.pi * self.frequency * t
        )

        try:
            sd.play(beep, sample_rate)
            sd.wait()
        except Exception as error:
            print("Audio alert error:", error)

    def _alert_loop(self):

        while not self.stop_event.is_set():
            self._play_beep()

            self.stop_event.wait(0.2)

    def start(self):

        if self.is_active:
            return

        self.is_active = True
        self.stop_event.clear()

        self.alert_thread = threading.Thread(
            target=self._alert_loop,
            daemon=True
        )

        self.alert_thread.start()

    def stop(self):

        if not self.is_active:
            return

        self.is_active = False
        self.stop_event.set()

        sd.stop()

        if self.alert_thread is not None:
            self.alert_thread.join(timeout=1)

    def close(self):
        """Stop and release audio playback."""
        self.stop()
