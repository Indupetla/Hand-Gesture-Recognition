import os
import sys

# === Suppress low-level logs by using this code if you want to
# sys.stderr = open(os.devnull, 'w')
# os.dup2(os.open(os.devnull, os.O_WRONLY), 2)===
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
import mediapipe as mp

from collections import deque, Counter

# === Suppress Python/TF logs by using this if you want to so that u cane see no errors
# tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
# logging.getLogger('tensorflow').setLevel(logging.ERROR)
# warnings.filterwarnings('ignore')
# cv2.setLogLevel(0)===

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except:
    pass

# === MediaPipe Setup ===
mp_hands = mp.solutions.hands


# === Load gesture images as binary masks ===
def load_gesture_library(folder='gesture_storage'):
    gestures = {}
    for file in os.listdir(folder):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            label = os.path.splitext(file)[0].lower()
            path = os.path.join(folder, file)

            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if image is None:
                continue

            # If PNG with alpha channel, use alpha
            if image.shape[2] == 4:
                alpha = image[:, :, 3]
                mask = cv2.threshold(alpha, 128, 255, cv2.THRESH_BINARY)[1]
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)[1]

            mask = cv2.resize(mask, (200, 200))
            gestures[label] = mask
    return gestures


# === Compare similarity with advanced preprocessing ===
def compare_gestures(hand_mask, gesture_mask):
    try:
        hand_resized = cv2.resize(hand_mask, (200, 200))
        _, hand_binary = cv2.threshold(hand_resized, 50, 255, cv2.THRESH_BINARY)

        # Morphological cleanup
        kernel = np.ones((3, 3), np.uint8)
        hand_binary = cv2.morphologyEx(hand_binary, cv2.MORPH_OPEN, kernel)
        hand_binary = cv2.morphologyEx(hand_binary, cv2.MORPH_CLOSE, kernel)

        # Contours
        cnts1, _ = cv2.findContours(hand_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts2, _ = cv2.findContours(gesture_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not cnts1 or not cnts2:
            return 1.0

        cnt1 = max(cnts1, key=cv2.contourArea)
        cnt2 = max(cnts2, key=cv2.contourArea)

        # Shape similarity
        shape_score = cv2.matchShapes(cnt1, cnt2, cv2.CONTOURS_MATCH_I1, 0.0)

        # Hu moments distance
        hu1 = cv2.HuMoments(cv2.moments(cnt1)).flatten()
        hu2 = cv2.HuMoments(cv2.moments(cnt2)).flatten()
        hu_score = np.linalg.norm(hu1 - hu2)

        # Pixel-wise similarity
        diff = cv2.absdiff(hand_binary, gesture_mask)
        pixel_score = np.mean(diff) / 255.0

        # Weighted score (lower = better)
        combined = 0.6 * shape_score + 0.25 * pixel_score + 0.15 * hu_score
        return combined
    except:
        return 1.0


# === Load reference library ===
gesture_library = load_gesture_library("gesture_storage")
print("Loaded Gestures:", list(gesture_library.keys()))


# === Start webcam ===
cap = cv2.VideoCapture(0)

# Buffer for smoothing results
history = deque(maxlen=15)  # longer buffer
stable_label = None

with mp_hands.Hands(static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.8,
                    min_tracking_confidence=0.8) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(image_rgb)

        current_label = None
        best_score = 1.0

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Bounding box of hand
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                x_min = int(min(x_coords) * w) - 20
                y_min = int(min(y_coords) * h) - 20
                x_max = int(max(x_coords) * w) + 20
                y_max = int(max(y_coords) * h) + 20

                x_min, y_min = max(0, x_min), max(0, y_min)
                x_max, y_max = min(w, x_max), min(h, y_max)

                # === Create mask of hand only inside the box ===
                mask = np.zeros((h, w), dtype=np.uint8)
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
                cv2.fillConvexPoly(mask, np.array(points), 255)

                hand_mask = mask[y_min:y_max, x_min:x_max]

                # Compare against gesture library
                for label, ref_mask in gesture_library.items():
                    score = compare_gestures(hand_mask, ref_mask)
                    if score < best_score:
                        best_score = score
                        current_label = label

                # Draw bounding box
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        # Update history if confident
        if current_label and best_score < 0.22:  # stricter threshold
            history.append(current_label)
        else:
            history.append("none")

        # Decide stable label (must dominate history)
        most_common, count = Counter(history).most_common(1)[0]
        if most_common != "none" and count > len(history) * 0.6:
            stable_label = most_common
        else:
            stable_label = None

        # Show result
        if stable_label:
            cv2.putText(frame, stable_label.upper(), (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        else:
            cv2.putText(frame, "No confident match", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

        cv2.imshow("Hand Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
