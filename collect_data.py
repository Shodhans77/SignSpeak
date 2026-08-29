import cv2
import csv
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---- Define your signs here (keep it to 8-10 for a 24hr build) ----
LABELS = ["hello", "thanks", "yes", "no", "please", "help", "water", "stop"]

CSV_FILE = "gestures.csv"

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

# create CSV with header if it doesn't exist yet
if not os.path.exists(CSV_FILE):
    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    with open(CSV_FILE, "w", newline="") as f:
        csv.writer(f).writerow(header)

cap = cv2.VideoCapture(0)
current_label_idx = 0
recording = False
sample_count = 0

print("Controls: [0-7] select label | [r] toggle recording | [ESC] quit")
for i, label in enumerate(LABELS):
    print(f"  {i}: {label}")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    landmarks_row = None
    if result.hand_landmarks:
        h, w, _ = frame.shape
        hand = result.hand_landmarks[0]
        landmarks_row = [coord for lm in hand for coord in (lm.x, lm.y, lm.z)]
        for lm in hand:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    # record if toggled on and a hand is visible
    if recording and landmarks_row is not None:
        with open(CSV_FILE, "a", newline="") as f:
            csv.writer(f).writerow([LABELS[current_label_idx]] + landmarks_row)
        sample_count += 1

    # overlay UI text
    status = "RECORDING" if recording else "PAUSED"
    color = (0, 0, 255) if recording else (200, 200, 200)
    cv2.putText(frame, f"Label: {LABELS[current_label_idx]}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"{status} | samples: {sample_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("SignSpeak - Data Collection", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break
    elif key == ord('r'):
        recording = not recording
        sample_count = 0
    elif chr(key).isdigit() and int(chr(key)) < len(LABELS):
        current_label_idx = int(chr(key))
        recording = False

cap.release()
cv2.destroyAllWindows()
print(f"Data saved to {CSV_FILE}")