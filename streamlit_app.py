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

st.set_page_config(page_title="SignSpeak", page_icon="🤟", layout="centered")

# ---------------- CUSTOM STYLING ----------------
st.markdown("""
<style>
/* Background gradient + image */
.stApp {
    background: linear-gradient(rgba(10, 10, 25, 0.75), rgba(10, 10, 25, 0.85)),
                url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=1600&q=80");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* Title styling */
h1 {
    color: #ffffff !important;
    text-align: center;
    font-weight: 800 !important;
    text-shadow: 0 2px 10px rgba(0,0,0,0.5);
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #d0d0e0;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

/* Glass panel around the video widget */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 1.2rem;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}

/* Sign badges */
.sign-badge {
    display: inline-block;
    background: linear-gradient(135deg, #6a5cff, #00c9ff);
    color: white;
    padding: 6px 16px;
    margin: 4px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.85rem;
}

.badge-row {
    text-align: center;
    margin-top: 1rem;
}

/* Footer text */
.footer-note {
    text-align: center;
    color: #a0a0b8;
    margin-top: 1.5rem;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("<h1>🤟 SignSpeak</h1>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Real-time sign language to text translator — powered by computer vision</div>",
    unsafe_allow_html=True
)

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
                cv2.circle(img, (cx, cy), 4, (102, 255, 178), -1)

            if confidence > CONFIDENCE_THRESHOLD:
                self.prediction_text = f"{prediction} ({confidence:.2f})"
                cv2.putText(img, self.prediction_text, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 220, 100), 2)
            else:
                self.prediction_text = f"Low confidence ({confidence:.2f})"
                cv2.putText(img, self.prediction_text, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        else:
            self.prediction_text = "No hand detected"
            cv2.putText(img, self.prediction_text, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ---------------- VIDEO PANEL ----------------
with st.container(border=True):
    webrtc_streamer(
        key="signspeak",
        video_processor_factory=SignProcessor,
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
    )

# ---------------- SIGN BADGES ----------------
signs = ["hello", "thanks", "yes", "no", "please", "help", "water", "stop"]
badges_html = "".join([f"<span class='sign-badge'>{s}</span>" for s in signs])
st.markdown(f"<div class='badge-row'>{badges_html}</div>", unsafe_allow_html=True)

st.markdown(
    "<div class='footer-note'>Built for a 24-hour hackathon · Computer Vision + AI</div>",
    unsafe_allow_html=True
)
