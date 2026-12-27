"""
rules.py
--------
Step 3 of Form_Check: turn joint angles into form scores and colours.

For each body part we compute a score from 0.0 (risky) to 1.0 (good):
    back  -> how far the torso leans forward
    shin  -> how far the knee travels forward over the foot
    depth -> how deep the squat is (only judged once you are low enough)
Each score is then mapped to a colour: red -> yellow -> green.

Best camera position: stand SIDE-ON to the camera so the whole body is visible.

Run the live demo from the project root:
    python python/rules.py
Press 'q' to quit.
"""

import cv2

from angles import calculate_angle, get_joint_angle
from pose_detector import (
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
    LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE,
)

# ---------------------------------------------------------------------------
# Thresholds (degrees). These are STARTING VALUES and should be validated by a
# trainer or physiotherapist. Later they can move into exercises.json.
#   "good": at or below this, the score is 1.0 (green)
#   "bad" : at or above this, the score is 0.0 (red)
# Between the two, the score changes smoothly (yellow in the middle).
# ---------------------------------------------------------------------------
SQUAT_RULES = {
    "back_lean": {"good": 40, "bad": 65},    # torso angle from vertical
    "shin_lean": {"good": 35, "bad": 55},    # shin angle from vertical
    "knee_angle": {"good": 100, "bad": 140}, # smaller knee angle = deeper squat
    "depth_zone": 130,                       # judge depth only below this knee angle
}

# Landmark IDs for each side of the body: (shoulder, hip, knee, ankle)
SIDES = {
    "left": (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    "right": (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
}

# Colours in OpenCV's BGR order
GREY = (160, 160, 160)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def score_lower_is_better(value, good, bad):
    """Map a value to 0..1: <= good gives 1.0, >= bad gives 0.0, linear in between."""
    if value is None:
        return None
    if value <= good:
        return 1.0
    if value >= bad:
        return 0.0
    return 1.0 - (value - good) / (bad - good)


def score_to_color(score):
    """Smooth red -> yellow -> green colour (BGR). None (not judged yet) gives grey."""
    if score is None:
        return GREY
    score = max(0.0, min(1.0, score))
    if score < 0.5:                       # red -> yellow
        t = score / 0.5
        return (0, int(255 * t), 255)
    t = (score - 0.5) / 0.5               # yellow -> green
    return (0, int(255 - 55 * t), int(255 * (1 - t)))


def choose_side(landmarks):
    """Pick the side of the body the camera sees best (highest total visibility)."""
    best_side, best_total = "left", -1.0
    for side, ids in SIDES.items():
        total = sum(landmarks[i][3] for i in ids)
        if total > best_total:
            best_side, best_total = side, total
    return best_side


def angle_from_vertical(landmarks, top_id, bottom_id, min_visibility=0.5):
    """Angle between the line bottom->top and a straight vertical line (0 = upright)."""
    _, tx, ty, tv = landmarks[top_id]
    _, bx, by, bv = landmarks[bottom_id]
    if tv < min_visibility or bv < min_visibility:
        return None
    # A point straight above the bottom landmark (image y grows downward).
    return calculate_angle((tx, ty), (bx, by), (bx, by - 100))


# ---------------------------------------------------------------------------
# Squat evaluation
# ---------------------------------------------------------------------------
def evaluate_squat(landmarks, side=None, rules=SQUAT_RULES):
    """
    Evaluate one frame of a squat.

    Returns None if no person is detected, otherwise a dict:
        {"side": "left", "angles": {...}, "scores": {"back": .., "shin": .., "depth": ..}}
    A score of None means "cannot judge this part right now".
    """
    if not landmarks:
        return None

    side = side or choose_side(landmarks)
    shoulder, hip, knee, ankle = SIDES[side]

    back_lean = angle_from_vertical(landmarks, shoulder, hip)
    shin_lean = angle_from_vertical(landmarks, knee, ankle)
    knee_angle = get_joint_angle(landmarks, hip, knee, ankle)

    # Depth is only judged once the person has actually started to squat down.
    depth_score = None
    if knee_angle is not None and knee_angle <= rules["depth_zone"]:
        depth_score = score_lower_is_better(
            knee_angle, rules["knee_angle"]["good"], rules["knee_angle"]["bad"]
        )

    return {
        "side": side,
        "angles": {"back_lean": back_lean, "shin_lean": shin_lean, "knee_angle": knee_angle},
        "scores": {
            "back": score_lower_is_better(back_lean, **rules["back_lean"]),
            "shin": score_lower_is_better(shin_lean, **rules["shin_lean"]),
            "depth": depth_score,
        },
    }


def overall_score(scores):
    """Average of all scores that could be judged. None if nothing could be judged."""
    values = [s for s in scores.values() if s is not None]
    return sum(values) / len(values) if values else None


def get_feedback(scores):
    """Return the correction message for the worst-scoring body part."""
    messages = {
        "back": "Back leaning too far forward. Lift your chest.",
        "shin": "Knees travelling too far forward. Sit your hips back.",
        "depth": "Go deeper. Aim for thighs parallel to the floor.",
    }
    judged = {k: v for k, v in scores.items() if v is not None}
    if not judged:
        return "Step back so your whole body is visible (side view)."
    worst = min(judged, key=judged.get)
    if judged[worst] > 0.8:
        return "Good form. Keep it up."
    return messages[worst]


def smooth(previous, new, alpha=0.3):
    """Exponential smoothing so colours do not flicker. alpha=1 means no smoothing."""
    if new is None:
        return None
    if previous is None:
        return new
    return previous + alpha * (new - previous)


# ---------------------------------------------------------------------------
# Drawing + live demo
# ---------------------------------------------------------------------------
def draw_squat_feedback(frame, landmarks, side, scores):
    """Draw the coloured shin, thigh and back segments on top of the frame."""
    shoulder, hip, knee, ankle = SIDES[side]
    pt = lambda i: (landmarks[i][1], landmarks[i][2])

    segments = [
        (ankle, knee, scores["shin"]),   # shin  -> knee travel
        (knee, hip, scores["depth"]),    # thigh -> depth
        (hip, shoulder, scores["back"]), # back  -> torso lean
    ]
    for a, b, score in segments:
        color = score_to_color(score)
        cv2.line(frame, pt(a), pt(b), color, 10)
        cv2.circle(frame, pt(a), 9, color, cv2.FILLED)
        cv2.circle(frame, pt(b), 9, color, cv2.FILLED)


def main():
    from pose_detector import PoseDetector  # imported here so tests can skip the webcam

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")

    detector = PoseDetector()
    smoothed = {"back": None, "shin": None, "depth": None}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            frame = detector.find_pose(frame, draw=True)
            landmarks = detector.get_landmarks(frame)

            result = evaluate_squat(landmarks)
            if result:
                for part, score in result["scores"].items():
                    # Depth resets to None when standing, so do not smooth across that gap.
                    smoothed[part] = smooth(smoothed[part], score) if score is not None else None
                draw_squat_feedback(frame, landmarks, result["side"], smoothed)

                total = overall_score(smoothed)
                cv2.putText(frame, f"Score: {int(total * 100) if total is not None else '--'}",
                            (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, score_to_color(total), 3)
                cv2.putText(frame, get_feedback(smoothed), (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                a = result["angles"]
                if None not in a.values():
                    cv2.putText(
                        frame,
                        f"back {a['back_lean']:.0f}  shin {a['shin_lean']:.0f}  knee {a['knee_angle']:.0f}",
                        (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                    )

            cv2.imshow("Form_Check - squat rules (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
