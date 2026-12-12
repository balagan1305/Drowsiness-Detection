
import cv2


class Camera:
    """Manage webcam initialization, frame capture and release."""

    def __init__(self, camera_index=0):

        self.camera_index = camera_index
        self.capture = None

    def start(self):

        self.capture = cv2.VideoCapture(self.camera_index)

        if not self.capture.isOpened():
            self.capture.release()
            self.capture = None
            raise RuntimeError(
                "Unable to access webcam. Check camera permissions."
            )

        # Request a reasonable resolution
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        return True

    def read_frame(self):

        if self.capture is None or not self.capture.isOpened():
            return False, None

        success, frame = self.capture.read()

        if not success:
            return False, None

        return True, frame

    def release(self):

        if self.capture is not None:
            self.capture.release()
            self.capture = None
