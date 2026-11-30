import cv2
from ultralytics import YOLO

# ================= CONFIG =================
PHONE_MODEL_PATH = "phone_best.pt"          # phone detector
PERSON_MODEL_PATH = "yolov8n.pt"      # person detector
CAMERA_ID = 0

CONF_THRESH = 0.4
PHONE_ALERT_CONF = 0.65
REQUIRED_FRAMES = 8
# =========================================

# Load models
phone_model = YOLO(PHONE_MODEL_PATH)
person_model = YOLO(PERSON_MODEL_PATH)

print("✅ Models loaded")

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

    h, w, _ = frame.shape

    # ================= PERSON DETECTION =================
    person_results = person_model(frame, conf=0.5, verbose=False)

    driver_box = None
    max_area = 0

    for r in person_results:
        if r.boxes is None:
            continue

        for box, cls in zip(r.boxes.xyxy, r.boxes.cls):
            if int(cls) != 0:  # class 0 = person
                continue

            x1, y1, x2, y2 = map(int, box)
            area = (x2 - x1) * (y2 - y1)

            if area > max_area:
                max_area = area
                driver_box = (x1, y1, x2, y2)

    if driver_box is None:
        cv2.putText(frame, "NO DRIVER DETECTED", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow("Driver Phone Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    dx1, dy1, dx2, dy2 = driver_box

    # Draw driver box
    cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (255, 0, 0), 3)
    cv2.putText(frame, "DRIVER", (dx1, dy1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # ================= PHONE DETECTION =================
    phone_results = phone_model(frame, conf=CONF_THRESH, verbose=False)

    phone_detected = False
    max_conf = 0.0

    for r in phone_results:
        if r.boxes is None:
            continue

        for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            conf = float(conf)
            x1, y1, x2, y2 = map(int, box)

            # 🔒 CHECK: phone must be inside driver box
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if not (dx1 <= cx <= dx2 and dy1 <= cy <= dy2):
                continue  # ❌ reject other persons

            phone_detected = True
            max_conf = max(max_conf, conf)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"PHONE {conf:.2f}",
                        (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)

    # ================= TEMPORAL LOGIC =================
    if phone_detected and max_conf >= PHONE_ALERT_CONF:
        phone_frame_count += 1
    else:
        phone_frame_count = max(0, phone_frame_count - 1)

    confirmed = phone_frame_count >= REQUIRED_FRAMES

    # ================= STATUS =================
    if confirmed:
        status = f"DRIVER USING PHONE ({max_conf:.2f})"
        color = (0, 0, 255)
    elif phone_detected:
        status = f"PHONE NEAR DRIVER ({max_conf:.2f})"
        color = (0, 165, 255)
    else:
        status = "DRIVER OK"
        color = (0, 255, 0)

    cv2.putText(frame, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("Driver Phone Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
