
import sys
from pathlib import Path

import cv2
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.face_detection import FaceDetector
from src.eye_tracking import EyeTracker
from src.ear_calculation import EARCalculator
from src.drowsiness_detection import DrowsinessDetector
from src.yawn_detection import YawnDetector

RESULTS_FILE = ROOT / "outputs/evaluation/performance_results_detailed.json"

st.set_page_config(
    page_title="DRIVEGUARD AI",
    page_icon="🚗",
    layout="wide"
)


class DriveGuardProcessor(VideoProcessorBase):

    def __init__(self):
        self.face_detector = FaceDetector(
            model_path=str(ROOT / "assets/models/face_landmarker.task")
        )
        self.eye_tracker = EyeTracker()
        self.ear_calculator = EARCalculator()

        self.drowsiness_detector = DrowsinessDetector(
            ear_threshold=0.23,
            closure_duration=1.5
        )

        self.yawn_detector = YawnDetector(
            mar_threshold=0.75,
            yawn_duration=1.5
        )

        self.status = "WAITING"
        self.ear = 0.0
        self.mar = 0.0
        self.yawn_count = 0
        self.blink_count = 0
        self.blink_frequency = 0

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        height, width = image.shape[:2]
        landmarks = self.face_detector.detect(image)

        if landmarks is None:
            self.status = "NO FACE"
            self.drowsiness_detector.reset()
            self.yawn_detector.reset_tracking()

            cv2.putText(
                image, "NO FACE DETECTED",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 165, 255), 2
            )

        else:
            left_eye, right_eye = self.eye_tracker.get_eye_points(
                landmarks, width, height
            )

            _, _, self.ear = self.ear_calculator.calculate_average(
                left_eye, right_eye
            )

            result = self.drowsiness_detector.detect(self.ear)
            self.blink_count = result["blink_count"]
            self.blink_frequency = result["blink_frequency_per_minute"]

            mouth = self.eye_tracker.get_mouth_points(
                landmarks, width, height
            )

            self.mar = self.yawn_detector.calculate_mar(mouth)
            yawn = self.yawn_detector.detect(self.mar)

            for point in list(left_eye) + list(right_eye):
                cv2.circle(
                    image, tuple(point), 2, (0, 255, 0), -1
                )

            for point in mouth:
                cv2.circle(
                    image, tuple(point), 2, (255, 0, 255), -1
                )

            if result["is_drowsy"]:
                self.status = "DROWSINESS DETECTED"
                color = (0, 0, 255)
            elif result["eyes_closed"]:
                self.status = "EYES CLOSED"
                color = (0, 165, 255)
            else:
                self.status = "ALERT"
                color = (0, 255, 0)

            cv2.putText(
                image, self.status,
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2
            )

            if yawn["is_yawning"]:
                cv2.putText(
                    image, "YAWNING DETECTED",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 165, 255), 2
                )

            self.yawn_count = yawn["yawn_count"]

            cv2.putText(
                image, f"EAR: {self.ear:.3f}",
                (20, 110), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2
            )

            cv2.putText(
                image, f"MAR: {self.mar:.3f}",
                (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2
            )

            cv2.putText(
                image, f"YAWNS: {self.yawn_count}",
                (20, 170), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 0), 2
            )
            cv2.putText(
                image, f"TOTAL BLINKS: {self.blink_count}",
                (20, 200), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 0), 2
            )
            cv2.putText(
                image, f"BLINKS / MIN: {self.blink_frequency}",
                (20, 230), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 0), 2
            )

        return av.VideoFrame.from_ndarray(
            image, format="bgr24"
        )


st.title("🚗 DRIVEGUARD AI")
st.subheader("Live Driver Drowsiness Monitoring")
st.caption("Computer vision-based driver safety research prototype")

st.divider()

st.markdown("### Live Camera Monitoring")

ctx = webrtc_streamer(
    key="driveguard-live",
    video_processor_factory=DriveGuardProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

if ctx.state.playing:
    st.success("Camera monitoring is active")
else:
    st.info("Select START to begin camera monitoring.")

st.divider()

st.markdown("### Performance Dashboard")

if RESULTS_FILE.exists():
    import json

    with open(RESULTS_FILE, "r") as file:
        results = json.load(file)

    col1, col2, col3 = st.columns(3)

    col1.metric("Average FPS", results["average_fps"])
    col2.metric(
        "Face Detection",
        f'{results["face_detection_percentage"]}%'
    )
    col3.metric(
        "Pipeline Latency",
        f'{results["detection_pipeline_latency"]["average_ms"]} ms'
    )

st.divider()

st.markdown("### Detection Features")

st.markdown("""
- 👁️ EAR-based eye closure detection
- 🥱 Sustained yawning detection
- ⚠️ Visual drowsiness warnings
- 📊 Performance benchmarking
""")

st.warning(
    "Research prototype only. Not automotive-grade. "
    "It does not replace driver attention or certified vehicle safety systems."
)

st.caption("Built with Python, OpenCV, MediaPipe and Streamlit.")
