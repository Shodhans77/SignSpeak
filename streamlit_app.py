import streamlit as st
import cv2
import pickle
import warnings
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(page_title="SignSpeak", layout="centered")
st.title("🤟 SignSpeak")
st.markdown("Real-time sign language to text translator — powered by computer vision.")

# ---- Load model once ----
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_detector():
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)

clf = load_model()
detector = load_detector()

CONFIDENCE_THRESHOLD = 0.5

class SignProcessor(VideoProcessorBase):
    def __init__(self):
        self.prediction_text = "No hand detected"
        self.frame_count = 0
        self.last_result = None

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        # ---- only run detection every other frame to reduce lag ----
        self.frame_count += 1
        if self.frame_count % 2 == 0:
            rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            self.last_result = detector.detect(mp_image)

        result = self.last_result

        if result and result.hand_landmarks:
            h, w, _ = img.shape
            hand = result.hand_landmarks[0]
            landmarks_row = [coord for lm in hand for coord in (lm.x, lm.y, lm.z)]

            prediction = clf.predict([landmarks_row])[0]
            confidence = max(clf.predict_proba([landmarks_row])[0])

            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(img, (cx, cy), 4, (0, 255, 0), -1)

            if confidence > CONFIDENCE_THRESHOLD:
                self.prediction_text = f"{prediction} ({confidence:.2f})"
                cv2.putText(img, self.prediction_text, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            else:
                self.prediction_text = f"Low confidence ({confidence:.2f})"
                cv2.putText(img, self.prediction_text, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        else:
            self.prediction_text = "No hand detected"
            cv2.putText(img, self.prediction_text, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

webrtc_streamer(
    key="signspeak",
    video_processor_factory=SignProcessor,
    media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
)

st.markdown("---")
st.markdown("Signs recognized: **hello, thanks, yes, no, please, help, water, stop**")