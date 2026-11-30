import cv2
from ultralytics import YOLO
import time

# ================= CONFIG =================
MODEL_PATH = "phone_best.pt"      # <-- REAL YOLOv8 .pt FILE
CAMERA_ID = 0


CONF_THRESH = 0.40          # YOLO detection filter
PHONE_ALERT_CONF = 0.65     # strong phone confidence
REQUIRED_FRAMES = 8         # temporal smoothing
# ==================================================

# Load YOLO model
model = YOLO(MODEL_PATH)
print("✅ Model loaded")
print("Classes:", model.names)

# Open camera
cap = cv2.VideoCapture(CAMERA_ID)
if not cap.isOpened():
    print("❌ Camera not opened")
    exit()

phone_frame_count = 0

print("✅ Camera running. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO
    results = model(frame, conf=CONF_THRESH, verbose=False)

    phone_detected = False
    max_conf = 0.0

    for r in results:
        if r.boxes is None:
            continue

        for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            conf = float(conf)
            class_id = int(cls)
            label = model.names[class_id]

            if conf < CONF_THRESH:
                continue

            phone_detected = True
            max_conf = max(max_conf, conf)

            x1, y1, x2, y2 = map(int, box)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    # ================= CONFIDENCE LOGIC =================
    if phone_detected and max_conf >= PHONE_ALERT_CONF:
        phone_frame_count += 1
    else:
        phone_frame_count = max(0, phone_frame_count - 1)

    confirmed_phone = phone_frame_count >= REQUIRED_FRAMES

    # ================= STATUS TEXT =================
    if confirmed_phone:
        status = f"PHONE USE CONFIRMED ({max_conf:.2f})"
        color = (0, 0, 255)
    elif phone_detected:
        status = f"PHONE SEEN ({max_conf:.2f})"
        color = (0, 165, 255)
    else:
        status = "NO PHONE"
        color = (0, 255, 0)

    cv2.putText(frame, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # ================= CONFIDENCE BAR =================
    bar_width = int(max_conf * 300)
    cv2.rectangle(frame, (20, 70), (320, 100), (40, 40, 40), -1)
    cv2.rectangle(frame, (20, 70), (20 + bar_width, 100), (0, 0, 255), -1)
    cv2.putText(frame, f"Confidence: {max_conf:.2f}",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)

    cv2.imshow("YOLOv8 Phone Detection (Confidence)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()