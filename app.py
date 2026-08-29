import cv2
import pickle
import warnings
import threading
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

warnings.filterwarnings("ignore", category=UserWarning)

# ---- Load trained model ----
with open("model.pkl", "rb") as f:
    clf = pickle.load(f)

# ---- Load hand landmark detector ----
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = vision.HandLandmarker.create_from_options(options)

# ---- TTS setup (threaded, fresh engine per call to avoid SAPI5 lockups) ----
try:
    import pyttsx3
    tts_available = True
except Exception as e:
    print("TTS unavailable, continuing without speech:", e)
    tts_available = False

def speak(text):
    def _run():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print("Speech error:", e)
    threading.Thread(target=_run, daemon=True).start()

CONFIDENCE_THRESHOLD = 0.5
last_spoken = None

# ---- Webcam setup ----
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam")
    exit()

print("SignSpeak running. Press ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Could not read frame from webcam")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    prediction = None
    confidence = 0.0

    if result.hand_landmarks:
        h, w, _ = frame.shape
        hand = result.hand_landmarks[0]
        landmarks_row = [coord for lm in hand for coord in (lm.x, lm.y, lm.z)]

        prediction = clf.predict([landmarks_row])[0]
        confidence = max(clf.predict_proba([landmarks_row])[0])

        for lm in hand:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

        if confidence > CONFIDENCE_THRESHOLD:
            cv2.putText(frame, f"{prediction} ({confidence:.2f})", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            if tts_available and prediction != last_spoken:
                speak(prediction)
                last_spoken = prediction
        else:
            cv2.putText(frame, f"Low confidence ({confidence:.2f})", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            last_spoken = None
    else:
        cv2.putText(frame, "No hand detected", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        last_spoken = None

    cv2.imshow("SignSpeak - Live", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()