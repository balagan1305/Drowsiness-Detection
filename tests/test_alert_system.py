
import unittest
from unittest.mock import patch

from src.alert_system import AlertSystem


class TestAlertSystem(unittest.TestCase):

    def setUp(self):
        self.alert = AlertSystem(
            frequency=800,
            duration=0.2,
            volume=0.2
        )

    def tearDown(self):
        self.alert.close()

    def test_initial_state_is_inactive(self):
        self.assertFalse(self.alert.is_active)

    @patch.object(AlertSystem, "_play_beep")
    def test_start_alert(self, mock_beep):
        self.alert.start()

        self.assertTrue(self.alert.is_active)
        self.assertIsNotNone(self.alert.alert_thread)

    @patch.object(AlertSystem, "_play_beep")
    def test_repeated_start_does_not_create_new_thread(self, mock_beep):
        self.alert.start()
        original_thread = self.alert.alert_thread

        self.alert.start()

        self.assertIs(self.alert.alert_thread, original_thread)

    @patch.object(AlertSystem, "_play_beep")
    def test_stop_alert(self, mock_beep):
        self.alert.start()
        self.alert.stop()

        self.assertFalse(self.alert.is_active)
        self.assertTrue(self.alert.stop_event.is_set())

    @patch.object(AlertSystem, "_play_beep")
    def test_restart_after_stopping(self, mock_beep):
        self.alert.start()
        self.alert.stop()

        self.alert.start()

        self.assertTrue(self.alert.is_active)
        self.assertFalse(self.alert.stop_event.is_set())

        self.alert.stop()


if __name__ == "__main__":
    unittest.main()
