"""
data_recorder.py
----------------
Step 5 of Form_Check: record labelled angle data to a CSV file.

This builds YOUR dataset. Each row is one video frame: the joint angles plus a
label saying what kind of squat it was. Later this data is used to
  (1) check and calibrate the thresholds in rules.py, and
  (2) train and evaluate an ML classifier.

Usage (from the project root), one run per person and camera view:
    python python/data_recorder.py --person P01 --view side

Keys in the video window:
    1 = good form          2 = leaning forward
    3 = too shallow        4 = knees too far forward
    SPACE = start / stop recording        q = quit
You can only change the label while NOT recording, so labels never get mixed up.

Data is appended to data/angles.csv (the file and folder are created if missing).
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

from angles import get_joint_angle
from rep_counter import RepCounter
from rules import SIDES, draw_squat_feedback, evaluate_squat, smooth

LABELS = {
    ord("1"): "good",
    ord("2"): "leaning_forward",
    ord("3"): "too_shallow",
    ord("4"): "knees_forward",
}

COLUMNS = [
    "session_id", "person_id", "exercise", "view", "label", "timestamp",
    "side", "stage", "reps_done",
    "knee_angle", "hip_angle", "back_lean", "shin_lean",
]

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "angles.csv"


class DataRecorder:
    """Appends rows to a CSV file and writes the header only once."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = (not path.exists()) or path.stat().st_size == 0
        self.path = path
        self._file = open(path, "a", newline="")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(COLUMNS)
        self.rows_written = 0

    def write(self, row):
        """row is a dict with a value for every name in COLUMNS."""
        self._writer.writerow([row[c] for c in COLUMNS])
        self.rows_written += 1

    def flush(self):
        self._file.flush()

    def close(self):
        self._file.flush()
        self._file.close()


def parse_args():
    p = argparse.ArgumentParser(description="Record labelled squat angle data.")
    p.add_argument("--person", required=True, help="participant id, e.g. P01 (no names)")
    p.add_argument("--view", default="side", choices=["side", "front", "angle45"],
                   help="camera position relative to the person")
    p.add_argument("--exercise", default="squat")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output CSV path")
    return p.parse_args()


def main():
    args = parse_args()
    from pose_detector import PoseDetector  # imported here so tests can skip the webcam

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")

    detector = PoseDetector()
    recorder = DataRecorder(args.out)
    counter = RepCounter()
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = "good"
    recording = False
    skipped = 0
    per_label_rows = {}
    smoothed_angles = {"knee_angle": None, "back_lean": None, "shin_lean": None}
    smoothed_scores = {"back": None, "shin": None, "depth": None}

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
                angles = result["angles"]
                shoulder, hip, knee, _ankle = SIDES[result["side"]]
                hip_angle = get_joint_angle(landmarks, shoulder, hip, knee)

                # Smoothed values drive the rep counter and the colours.
                for name, value in angles.items():
                    smoothed_angles[name] = smooth(smoothed_angles[name], value, alpha=0.4)
                for part, score in result["scores"].items():
                    smoothed_scores[part] = smooth(smoothed_scores[part], score) if score is not None else None
                draw_squat_feedback(frame, landmarks, result["side"], smoothed_scores)
                counter.update(smoothed_angles["knee_angle"],
                               smoothed_angles["back_lean"],
                               smoothed_angles["shin_lean"])

                if recording:
                    values = [angles["knee_angle"], hip_angle, angles["back_lean"], angles["shin_lean"]]
                    if None in values:
                        skipped += 1  # a joint was not clearly visible: do not store a guess
                    else:
                        recorder.write({
                            "session_id": session_id, "person_id": args.person,
                            "exercise": args.exercise, "view": args.view, "label": label,
                            "timestamp": round(time.time(), 3),
                            "side": result["side"], "stage": counter.stage,
                            "reps_done": counter.count,
                            # RAW angles are stored (not smoothed) so no information is lost.
                            "knee_angle": round(values[0], 2), "hip_angle": round(values[1], 2),
                            "back_lean": round(values[2], 2), "shin_lean": round(values[3], 2),
                        })
                        per_label_rows[label] = per_label_rows.get(label, 0) + 1
            elif recording:
                skipped += 1  # nobody detected

            # --- on-screen display ---
            status = "REC" if recording else "PAUSED"
            cv2.putText(frame, f"{status}  label: {label}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 255) if recording else (255, 255, 255), 2)
            cv2.putText(frame, f"person {args.person} | view {args.view} | reps {counter.count} | rows {recorder.rows_written}",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "1 good  2 lean  3 shallow  4 knees | SPACE rec | q quit",
                        (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.imshow("Form_Check - data recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 32:  # SPACE
                recording = not recording
                if not recording:
                    recorder.flush()
            elif key in LABELS and not recording:
                label = LABELS[key]
                counter = RepCounter()  # reset rep count for the new label
    finally:
        recorder.close()
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

    print("\n--- Recording summary ---")
    print(f"Saved to: {recorder.path}")
    print(f"Rows written: {recorder.rows_written}   Frames skipped (not visible): {skipped}")
    for name, n in per_label_rows.items():
        print(f"  {name}: {n} rows")


if __name__ == "__main__":
    main()
