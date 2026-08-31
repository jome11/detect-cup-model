"""
One-time calibration: click 4 known points in the camera view and enter
their real-world (x, y) coordinates (in cm, measured from the arm's base).
Saves a homography matrix to homography.npy for later use.

Run: py calibrate.py
"""

import cv2
import numpy as np

CAMERA_INDEX = 0
NUM_POINTS = 4

clicked_points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < NUM_POINTS:
        clicked_points.append((x, y))
        print(f"Point {len(clicked_points)} clicked at pixel ({x}, {y})")

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_callback)

    print(f"Click {NUM_POINTS} reference points on the workspace, in this order:")
    print("  1) Front-left corner of the reachable area")
    print("  2) Front-right corner")
    print("  3) Back-right corner")
    print("  4) Back-left corner")
    print("(Use a ruler/tape measure to know these points' real-world cm coords from the arm base.)")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        for i, (px, py) in enumerate(clicked_points):
            cv2.circle(frame, (px, py), 6, (0, 255, 0), -1)
            cv2.putText(frame, str(i + 1), (px + 8, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f"Clicked {len(clicked_points)}/{NUM_POINTS} points",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Calibration", frame)

        if len(clicked_points) == NUM_POINTS:
            cv2.waitKey(500)
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return

    cap.release()
    cv2.destroyAllWindows()

    print("\nNow enter the REAL-WORLD coordinates (in cm, measured from the arm's base) for each point.")
    real_points = []
    for i in range(NUM_POINTS):
        x = float(input(f"Point {i+1} real-world X (cm): "))
        y = float(input(f"Point {i+1} real-world Y (cm): "))
        real_points.append((x, y))

    pixel_pts = np.array(clicked_points, dtype=np.float32)
    real_pts = np.array(real_points, dtype=np.float32)

    H, status = cv2.findHomography(pixel_pts, real_pts)

    if H is None:
        print("Homography calculation failed -- check your points aren't collinear.")
        return

    np.save("homography.npy", H)
    print("\nSaved homography matrix to homography.npy")
    print(H)

    # Sanity check: transform each clicked pixel back through H and confirm
    # it lands near the real-world coordinate you entered.
    print("\nVerification (should closely match what you entered):")
    for (px, py), (rx, ry) in zip(clicked_points, real_points):
        pt = np.array([[[px, py]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, H)
        tx, ty = transformed[0][0]
        print(f"  pixel ({px},{py}) -> ({tx:.1f}, {ty:.1f}) cm   [entered: ({rx}, {ry})]")

if __name__ == "__main__":
    main()