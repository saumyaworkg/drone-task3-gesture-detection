import cv2
import math
import time
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from collections import deque, Counter

DIRECTIONS = ["Right", "Up-Right", "Up", "Up-Left",
              "Left", "Down-Left", "Down", "Down-Right"]
EXTENSION_RATIO = 1.3
history = deque(maxlen=5)

def get_direction(angle):
    return DIRECTIONS[int(((angle + 22.5) % 360) // 45)]

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

cap = cv2.VideoCapture(0)
start = time.time()

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        label, angle = "No hand", None

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]

            for p in lm:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 0, 255), -1)

            wrist = (lm[0].x * w, lm[0].y * h)
            base  = (lm[5].x * w, lm[5].y * h)
            tip   = (lm[8].x * w, lm[8].y * h)

            if math.dist(wrist, tip) > math.dist(wrist, base) * EXTENSION_RATIO:
                dx = tip[0] - base[0]
                dy = base[1] - tip[1]
                angle = math.degrees(math.atan2(dy, dx)) % 360
                history.append(get_direction(angle))
                label = Counter(history).most_common(1)[0][0]

                cv2.arrowedLine(frame, (int(base[0]), int(base[1])),
                                (int(tip[0]), int(tip[1])),
                                (0, 255, 0), 4, tipLength=0.3)
            else:
                history.clear()
                label = "No gesture (finger not extended)"
        else:
            history.clear()

        cv2.putText(frame, f"Direction: {label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        if angle is not None:
            cv2.putText(frame, f"Angle: {angle:.1f} deg", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("8-Direction Gesture", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()