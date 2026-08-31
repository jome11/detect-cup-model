"""
Red cup detection test -- confirms YOLO + HSV color check picks out the
red cup specifically (not just any cup). No arm/Arduino needed.

Run: py detect_red_cup.py
Press 'q' to quit.
"""

import cv2
import numpy as np
from ultralytics import YOLO

CUP_MODEL_PATH = "models/cup_best_v3.pt"
CAMERA_INDEX = 0
CONF_THRESHOLD = 0.5

# Red wraps around the HSV hue circle (0 and 180 are both "red" in OpenCV's
# 0-180 hue range), so we need two ranges and combine them.
RED_LOWER_1 = np.array([0, 100, 80])
RED_UPPER_1 = np.array([10, 255, 255])
RED_LOWER_2 = np.array([160, 100, 80])
RED_UPPER_2 = np.array([180, 255, 255])

# Minimum fraction of a cup's box that must be "red pixels" to count it as
# the red cup. Tune this if it's too strict/loose for your lighting.
RED_PIXEL_RATIO_THRESHOLD = 0.25


def red_ratio(frame, box):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
    mask2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
    mask = cv2.bitwise_or(mask1, mask2)

    red_pixels = cv2.countNonZero(mask)
    total_pixels = mask.shape[0] * mask.shape[1]
    return red_pixels / total_pixels if total_pixels > 0 else 0.0


def main():
    print("Loading model...")
    model = YOLO(CUP_MODEL_PATH)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    print("Running. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = model(frame, verbose=False)[0]

        best_red_cup = None
        best_red_ratio = 0.0

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            ratio = red_ratio(frame, (x1, y1, x2, y2))
            is_red = ratio >= RED_PIXEL_RATIO_THRESHOLD

            color = (0, 0, 255) if is_red else (255, 0, 0)
            label = f"cup {conf:.2f} red={ratio:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if is_red and ratio > best_red_ratio:
                best_red_ratio = ratio
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                best_red_cup = (cx, cy)

        if best_red_cup is not None:
            cx, cy = best_red_cup
            cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
            cv2.putText(frame, f"TARGET: ({cx},{cy}) red_ratio={best_red_ratio:.2f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No red cup detected", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("Red Cup Detection Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()