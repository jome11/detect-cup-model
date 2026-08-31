import time
import cv2
import numpy as np
from flask import Flask, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

print("Loading model...")
model = YOLO("models/cup_best_v3.pt")
print("Model loaded.")

CONF_THRESHOLD = 0.5

RED_LOWER_1 = np.array([0, 100, 80])
RED_UPPER_1 = np.array([10, 255, 255])
RED_LOWER_2 = np.array([160, 100, 80])
RED_UPPER_2 = np.array([180, 255, 255])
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
    total = mask.shape[0] * mask.shape[1]
    return cv2.countNonZero(mask) / total if total > 0 else 0.0


@app.route("/detect", methods=["POST"])
def detect():
    server_start = time.time()

    file_bytes = np.frombuffer(request.data, np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not decode image"}), 400

    inference_start = time.time()
    results = model(frame, verbose=False)[0]
    inference_time = time.time() - inference_start

    best_red_cup = None
    best_ratio = 0.0

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        ratio = red_ratio(frame, (x1, y1, x2, y2))
        if ratio >= RED_PIXEL_RATIO_THRESHOLD and ratio > best_ratio:
            best_ratio = ratio
            best_red_cup = {"cx": (x1 + x2) // 2, "cy": (y1 + y2) // 2,
                             "conf": conf, "red_ratio": ratio}

    total_server_time = time.time() - server_start

    return jsonify({
        "target": best_red_cup,
        "inference_ms": round(inference_time * 1000, 1),
        "server_total_ms": round(total_server_time * 1000, 1),
    })


@app.route("/")
def health():
    return "OK"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)