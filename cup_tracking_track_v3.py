"""
Cup Tracking with Ball Detection -- LOCAL PC WEBCAM VERSION (v3)
================================================================
Same Phase 1 as before (watch the ball disappear, lock onto whichever
cup covered it).

WHAT'S DIFFERENT IN v3 -- tracks ALL cups jointly, not just the target:

    v2's problem: we only kept a Kalman filter for the ONE target cup,
    and each frame asked "which detection is closest to my prediction?"
    During an actual crossing, the OTHER cup is also near that same
    spot -- so nearest-neighbor-to-one-target genuinely can't tell them
    apart. There's no information about what the other cup is doing.

    v3's fix: keep a Kalman filter for EVERY currently tracked cup, not
    just the target. Every frame, solve a GLOBAL assignment (the
    Hungarian algorithm, via scipy) that matches all predicted
    positions to all detections AT ONCE, minimizing total movement
    across every cup simultaneously. This is the same core idea real
    trackers like SORT use for motion-only tracking.

    Why it helps: if cup A (target) and cup B are both near a
    detection, the assignment considers the full picture -- "if A
    takes this box and B takes that one, vs swapping them, which total
    assignment fits both cups' recent motion better?" -- instead of
    just grabbing whichever is nearest for A in isolation. This catches
    swaps that single-target nearest-neighbor cannot.

    CSRT has been removed. Since cup detection already runs every
    frame for the correction check, CSRT wasn't adding real tracking
    value, and its silent wrong-cup drift was the original bug.

    HONEST LIMITATION: if two identical cups cross at very similar,
    consistent velocities (a clean straight swap), even this can be
    genuinely ambiguous from motion alone -- there is no visual way to
    tell them apart without appearance cues, which we don't have since
    the cups are identical. This fix meaningfully reduces wrong-cup
    jumps but cannot promise 100% accuracy on every possible crossing.

Press 'r' at any time to reset back to Phase 1.
Press 'q' to quit.

Install:
    pip install ultralytics opencv-contrib-python filterpy scipy

Run:
    py cup_tracking_track_v3.py
"""

import numpy as np
import cv2
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
BALL_MODEL_PATH = "models/best.pt"
CUP_MODEL_PATH = "models/cup_best_v3.pt"

CAMERA_INDEX = 0
CONF_THRESHOLD = 0.5
CUSTOM_CUP_CLASS_NAME = "cup"

MIN_VISIBLE_FRAMES = 5
MIN_MISSING_FRAMES = 3
COVER_OVERLAP_RATIO = 0.4

# Max distance (pixels) a detection can be from a track's prediction to
# be considered a valid match at all. Prevents a far-away cup from ever
# being forced into an assignment. Tune to your cup spacing/size.
MAX_MATCH_DISTANCE = 110

# If two tracks' PREDICTED positions come within this distance of each
# other, we treat them as "in a crossing" and FREEZE both -- stop
# updating them from detections at all until they separate again. This
# is what actually prevents wrong-cup jumps: instead of guessing which
# detection belongs to which track during the ambiguous moment (when
# it's a near coin-flip), we just coast both on their last known clean
# velocity through the crossing, then re-match once they're apart again.
# Should be roughly a cup-width or a bit more -- tune to your setup.
CONFLICT_DISTANCE = 130

# How many consecutive frames the TARGET track can go unmatched before
# we give up and drop back to Phase 1.
MAX_COAST_FRAMES = 20

DEBUG_PRINT = True


def detect_ball_and_cups(frame, ball_model, cup_model):
    ball_box = None
    best_ball_conf = 0.0
    cup_boxes = []

    ball_results = ball_model(frame, verbose=False)[0]
    for box in ball_results.boxes:
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            continue
        if conf > best_ball_conf:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            ball_box = (x1, y1, x2, y2)
            best_ball_conf = conf

    cup_results = cup_model(frame, verbose=False)[0]
    for box in cup_results.boxes:
        cls_id = int(box.cls[0])
        cls_name = cup_model.names[cls_id]
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            continue
        if cls_name != CUSTOM_CUP_CLASS_NAME:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cup_boxes.append((x1, y1, x2, y2))

    return ball_box, cup_boxes, best_ball_conf


def detect_cups_only(frame, cup_model):
    cup_boxes = []
    cup_results = cup_model(frame, verbose=False)[0]
    for box in cup_results.boxes:
        cls_id = int(box.cls[0])
        cls_name = cup_model.names[cls_id]
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            continue
        if cls_name != CUSTOM_CUP_CLASS_NAME:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cup_boxes.append((x1, y1, x2, y2))
    return cup_boxes


def box_intersection_area(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    return iw * ih


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def box_size(box):
    x1, y1, x2, y2 = box
    return (x2 - x1, y2 - y1)


def find_cup_at_position(last_ball_box, cup_boxes, min_overlap_ratio=COVER_OVERLAP_RATIO):
    if last_ball_box is None or not cup_boxes:
        return None, 0.0
    ball_area = box_area(last_ball_box)
    if ball_area == 0:
        return None, 0.0
    best_cup, best_ratio = None, 0.0
    for cup in cup_boxes:
        overlap = box_intersection_area(last_ball_box, cup)
        ratio = overlap / ball_area
        if ratio > best_ratio:
            best_ratio = ratio
            best_cup = cup
    if best_cup is not None and best_ratio >= min_overlap_ratio:
        return best_cup, best_ratio
    return None, best_ratio


def create_kalman(x, y):
    kf = KalmanFilter(dim_x=4, dim_z=2)
    kf.x = np.array([x, y, 0.0, 0.0])
    kf.F = np.array([[1, 0, 1, 0],
                      [0, 1, 0, 1],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]])
    kf.H = np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0]])
    kf.P *= 500.0
    kf.R *= 6.0
    kf.Q *= 0.15
    return kf


class CupTrack:
    """One tracked cup: its own Kalman filter, id, and bookkeeping."""
    _next_id = 0

    def __init__(self, box):
        self.id = CupTrack._next_id
        CupTrack._next_id += 1
        cx, cy = box_center(box)
        self.kf = create_kalman(cx, cy)
        self.last_box_size = box_size(box)
        self.missed_frames = 0
        self.matched_this_frame = False

    def predict(self):
        self.kf.predict()
        return self.kf.x[0], self.kf.x[1]

    def update(self, box):
        cx, cy = box_center(box)
        self.kf.update(np.array([cx, cy]))
        self.last_box_size = box_size(box)
        self.missed_frames = 0
        self.matched_this_frame = True

    def current_box(self):
        cx, cy = self.kf.x[0], self.kf.x[1]
        w, h = self.last_box_size
        return (int(cx - w/2), int(cy - h/2), int(cx + w/2), int(cy + h/2))


def assign_tracks_to_detections(tracks, detections, max_distance=MAX_MATCH_DISTANCE):
    """Global optimal assignment between track predictions and this
    frame's detections. Returns dict: track_index -> detection_index
    for accepted matches only (cost within max_distance)."""
    if not tracks or not detections:
        return {}

    cost = np.zeros((len(tracks), len(detections)))
    for i, t in enumerate(tracks):
        px, py = t.kf.x[0], t.kf.x[1]
        for j, d in enumerate(detections):
            dx, dy = box_center(d)
            cost[i, j] = np.hypot(px - dx, py - dy)

    row_ind, col_ind = linear_sum_assignment(cost)

    matches = {}
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= max_distance:
            matches[r] = c
    return matches


def main():
    print("Loading models...")
    ball_model = YOLO(BALL_MODEL_PATH)
    cup_model = YOLO(CUP_MODEL_PATH)
    print("Models loaded.")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}.")

    print("Phase: DETECTING -- show the ball, then cover it with a cup.")
    print("Press 'r' anytime to reset to detecting. Press 'q' to quit.")

    mode = "DETECTING"
    tracks = []          # list[CupTrack] -- ALL cups, tracked jointly
    target_track_id = None

    ball_visible_streak = 0
    ball_missing_streak = 0
    last_ball_box = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame from camera.")
            continue

        if mode == "DETECTING":
            ball_box, cup_boxes, ball_conf = detect_ball_and_cups(
                frame, ball_model, cup_model
            )

            for (x1, y1, x2, y2) in cup_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, "cup", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            if ball_box is not None:
                x1, y1, x2, y2 = ball_box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"ball {ball_conf:.2f}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                last_ball_box = ball_box
                ball_visible_streak += 1
                ball_missing_streak = 0
            else:
                if last_ball_box is not None and ball_visible_streak >= MIN_VISIBLE_FRAMES:
                    ball_missing_streak += 1
                else:
                    ball_visible_streak = 0
                    last_ball_box = None
                    ball_missing_streak = 0

            if DEBUG_PRINT:
                print(f"[debug] visible_streak={ball_visible_streak}  "
                      f"missing_streak={ball_missing_streak}  "
                      f"has_last_box={last_ball_box is not None}")

            if (last_ball_box is not None
                    and ball_visible_streak >= MIN_VISIBLE_FRAMES
                    and ball_missing_streak >= MIN_MISSING_FRAMES):

                covering_cup, overlap_ratio = find_cup_at_position(last_ball_box, cup_boxes)

                if covering_cup is not None:
                    print(f"Ball disappeared -- cup overlap={overlap_ratio:.2f}. "
                          f"Locking onto that cup. Initializing tracks for all "
                          f"{len(cup_boxes)} visible cups.")
                    x1, y1, x2, y2 = covering_cup
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(frame, "LOCKED", (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # Create one track per currently visible cup -- not
                    # just the target -- so the assignment step has the
                    # full picture every frame.
                    tracks = [CupTrack(b) for b in cup_boxes]
                    target_track_id = None
                    for t, b in zip(tracks, cup_boxes):
                        if b == covering_cup:
                            target_track_id = t.id
                            break

                    mode = "TRACKING"
                    ball_visible_streak = 0
                    ball_missing_streak = 0
                    last_ball_box = None
                else:
                    print("Ball disappeared but no cup found at its last "
                          "position -- resetting.")
                    ball_visible_streak = 0
                    ball_missing_streak = 0
                    last_ball_box = None

            status = (f"DETECTING -- Ball: {'YES' if ball_box else 'no'}   "
                      f"Cups: {len(cup_boxes)}   "
                      f"visible={ball_visible_streak} missing={ball_missing_streak}")
            cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)

        elif mode == "TRACKING":
            # 1. Predict every track's next position.
            for t in tracks:
                t.predict()
                t.matched_this_frame = False

            # 2. Detect all cups this frame.
            cup_boxes = detect_cups_only(frame, cup_model)

            # 3. Find tracks that are currently "in a crossing" -- their
            #    predicted position is close to another track's. Freeze
            #    these: don't let them touch a detection this frame at
            #    all, so an ambiguous match can't corrupt their velocity.
            conflicted_ids = set()
            for i in range(len(tracks)):
                for j in range(i + 1, len(tracks)):
                    pi = np.array([tracks[i].kf.x[0], tracks[i].kf.x[1]])
                    pj = np.array([tracks[j].kf.x[0], tracks[j].kf.x[1]])
                    if np.linalg.norm(pi - pj) < CONFLICT_DISTANCE:
                        conflicted_ids.add(tracks[i].id)
                        conflicted_ids.add(tracks[j].id)

            free_tracks = [t for t in tracks if t.id not in conflicted_ids]

            # 4. Solve the GLOBAL assignment only among tracks that are
            #    NOT currently in a crossing.
            matches = assign_tracks_to_detections(free_tracks, cup_boxes)

            for track_idx, det_idx in matches.items():
                free_tracks[track_idx].update(cup_boxes[det_idx])

            # 5. Bump missed-frame counters for unmatched AND conflicted
            #    tracks -- both are "coasting" from the display's point
            #    of view, just for different reasons.
            for t in tracks:
                if not t.matched_this_frame:
                    t.missed_frames += 1

            if DEBUG_PRINT:
                # Full per-frame diagnostic: every track's predicted
                # position, pairwise distance between tracks, whether
                # frozen, and what it matched to (if anything). This is
                # the output we need captured during an actual crossing.
                positions = {t.id: (round(float(t.kf.x[0]), 1), round(float(t.kf.x[1]), 1)) for t in tracks}
                pair_dists = {}
                for i in range(len(tracks)):
                    for j in range(i + 1, len(tracks)):
                        pi = np.array([tracks[i].kf.x[0], tracks[i].kf.x[1]])
                        pj = np.array([tracks[j].kf.x[0], tracks[j].kf.x[1]])
                        pair_dists[(tracks[i].id, tracks[j].id)] = round(float(np.linalg.norm(pi - pj)), 1)
                matched_track_ids = [free_tracks[ti].id for ti in matches.keys()]
                print(f"[track-debug] target={target_track_id}  positions={positions}  "
                      f"pair_dists={pair_dists}  frozen={conflicted_ids}  "
                      f"matched_this_frame={matched_track_ids}  n_detections={len(cup_boxes)}")

            # 5. Draw every track (dim gray) so you can see the whole
            #    picture, then highlight the TARGET track distinctly.
            target_track = next((t for t in tracks if t.id == target_track_id), None)

            for t in tracks:
                if t.id == target_track_id:
                    continue
                x1, y1, x2, y2 = t.current_box()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)

            if target_track is not None:
                x1, y1, x2, y2 = target_track.current_box()
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                if target_track.missed_frames == 0:
                    color = (0, 255, 0)
                    status = "TRACKING -- locked cup following successfully"
                elif target_track.missed_frames < MAX_COAST_FRAMES:
                    color = (0, 200, 255)
                    status = (f"TRACKING -- coasting on prediction "
                              f"({target_track.missed_frames}/{MAX_COAST_FRAMES})")
                else:
                    color = (0, 0, 255)
                    status = "TRACKING -- LOST (too long without a match) -- press r"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

                if target_track.missed_frames >= MAX_COAST_FRAMES:
                    mode = "DETECTING"
                    tracks = []
                    target_track_id = None
                    ball_visible_streak = 0
                    ball_missing_streak = 0
                    last_ball_box = None
            else:
                status = "TRACKING -- target track missing -- press r"
                color = (0, 0, 255)

            cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, color, 2)
            cv2.putText(frame, "Press 'r' to reset and detect again",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1)

        cv2.imshow("Cup Tracking - press q to quit, r to reset", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            mode = "DETECTING"
            tracks = []
            target_track_id = None
            ball_visible_streak = 0
            ball_missing_streak = 0
            last_ball_box = None
            print("Reset -- back to DETECTING mode.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
