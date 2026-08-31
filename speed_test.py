"""
Quick FPS benchmark for cup_best_v3.pt on your webcam.
Run: py speed_test.py
Press 'q' to quit.
"""

import time
import cv2
from ultralytics import YOLO

CUP_MODEL_PATH = "models/cup_best_v3.pt"
CAMERA_INDEX = 0
CONF_THRESHOLD = 0.5

def main():
    print("Loading model...")
    model = YOLO(CUP_MODEL_PATH)

    # Warm-up run -- first inference is always slower (model init/compile)
    dummy = cv2.imread(cv2.samples.findFile("starry_night.jpg")) if False else None

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    print("Warming up...")
    ret, frame = cap.read()
    if ret:
        model(frame, verbose=False)  # throwaway first inference

    print("Benchmarking... press 'q' to stop.")
    frame_times = []
    inference_times = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        t0 = time.time()
        results = model(frame, verbose=False)[0]
        t1 = time.time()

        inference_times.append(t1 - t0)
        frame_times.append(t1 - t0)

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        current_fps = 1.0 / (t1 - t0) if (t1 - t0) > 0 else 0
        avg_fps = len(inference_times) / sum(inference_times)
        cv2.putText(frame, f"FPS: {current_fps:.1f}  (avg: {avg_fps:.1f})",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Speed Test - press q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if inference_times:
        avg = sum(inference_times) / len(inference_times)
        print(f"\n--- Results over {len(inference_times)} frames ---")
        print(f"Avg inference time: {avg*1000:.1f} ms")
        print(f"Avg FPS: {1.0/avg:.2f}")
        print(f"Min/Max inference time: {min(inference_times)*1000:.1f}ms / {max(inference_times)*1000:.1f}ms")

if __name__ == "__main__":
    main()