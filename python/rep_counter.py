"""
rep_counter.py
--------------
Step 4 of Form_Check: count squat reps and judge each rep as a whole.

rules.py judges single frames. A rep is a movement over time, so here we track
the whole rep (standing -> down -> standing) and record its worst moments:
the lowest knee angle (depth), the biggest back lean and the biggest shin lean.

How a rep is detected (a small state machine using the knee angle):
    stage "up"   : standing. If the knee angle drops below START_ANGLE -> stage "down".
    stage "down" : squatting. Track the worst values. If the knee angle rises
                   above END_ANGLE -> the rep is finished.
START_ANGLE is lower than END_ANGLE on purpose (hysteresis), so small jitter
around one value cannot trigger several false reps.

Run the live demo from the project root:
    python python/rep_counter.py
Press 'q' to quit; a set summary is printed in the terminal.
"""

import time

import cv2

from rules import (
    SQUAT_RULES, evaluate_squat, draw_squat_feedback, score_lower_is_better,
    score_to_color, smooth,
)


class RepCounter:
    def __init__(self, rules=SQUAT_RULES, start_angle=150, end_angle=160, min_depth_angle=140):
        self.rules = rules
        self.start_angle = start_angle          # knee angle below this = descent started
        self.end_angle = end_angle              # knee angle above this = back to standing
        self.min_depth_angle = min_depth_angle  # a rep must go below this, else it is ignored
        self.stage = "up"
        self.count = 0
        self.history = []                       # one dict per finished rep
        self._reset_rep()

    def _reset_rep(self):
        self._min_knee = None
        self._max_back = None
        self._max_shin = None
        self._t_start = None

    def update(self, knee_angle, back_lean, shin_lean):
        """
        Feed one frame's angles. Returns a dict describing the rep if one just
        finished, otherwise None.
        """
        if knee_angle is None:
            return None  # cannot see the knee, so do not change anything

        if self.stage == "up" and knee_angle < self.start_angle:
            self.stage = "down"
            self._reset_rep()
            self._t_start = time.time()

        if self.stage == "down":
            self._min_knee = knee_angle if self._min_knee is None else min(self._min_knee, knee_angle)
            if back_lean is not None:
                self._max_back = back_lean if self._max_back is None else max(self._max_back, back_lean)
            if shin_lean is not None:
                self._max_shin = shin_lean if self._max_shin is None else max(self._max_shin, shin_lean)

            if knee_angle > self.end_angle:
                self.stage = "up"
                return self._finish_rep()
        return None

    def _finish_rep(self):
        if self._min_knee is None or self._min_knee >= self.min_depth_angle:
            return None  # too small to be a squat (for example, a wobble)

        r = self.rules
        scores = {
            "depth": score_lower_is_better(self._min_knee, **r["knee_angle"]),
            "back": score_lower_is_better(self._max_back, **r["back_lean"]),
            "shin": score_lower_is_better(self._max_shin, **r["shin_lean"]),
        }
        judged = [s for s in scores.values() if s is not None]
        self.count += 1
        rep = {
            "rep": self.count,
            "min_knee_angle": self._min_knee,
            "max_back_lean": self._max_back,
            "max_shin_lean": self._max_shin,
            "scores": scores,
            "score": sum(judged) / len(judged) if judged else None,
            "seconds": time.time() - self._t_start,
        }
        self.history.append(rep)
        return rep

    def summary(self):
        """Overall results for the set, or None if no reps were completed."""
        scored = [r for r in self.history if r["score"] is not None]
        if not scored:
            return None
        return {
            "reps": self.count,
            "average_score": sum(r["score"] for r in scored) / len(scored),
            "best_rep": max(scored, key=lambda r: r["score"])["rep"],
            "worst_rep": min(scored, key=lambda r: r["score"])["rep"],
            "average_lowest_knee_angle": sum(r["min_knee_angle"] for r in scored) / len(scored),
        }


def main():
    from pose_detector import PoseDetector  # imported here so tests can skip the webcam

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")

    detector = PoseDetector()
    counter = RepCounter()
    smoothed_angles = {"knee_angle": None, "back_lean": None, "shin_lean": None}
    smoothed_scores = {"back": None, "shin": None, "depth": None}
    last_rep = None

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
                # Smooth the angles so a single noisy frame cannot start or end a rep.
                for name, value in result["angles"].items():
                    smoothed_angles[name] = smooth(smoothed_angles[name], value, alpha=0.4)
                for part, score in result["scores"].items():
                    smoothed_scores[part] = smooth(smoothed_scores[part], score) if score is not None else None
                draw_squat_feedback(frame, landmarks, result["side"], smoothed_scores)

                finished = counter.update(
                    smoothed_angles["knee_angle"],
                    smoothed_angles["back_lean"],
                    smoothed_angles["shin_lean"],
                )
                if finished:
                    last_rep = finished

            cv2.putText(frame, f"Reps: {counter.count}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, f"Stage: {counter.stage}", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if last_rep:
                s = last_rep["score"]
                cv2.putText(frame, f"Last rep score: {int(s * 100)}", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, score_to_color(s), 2)

            cv2.imshow("Form_Check - rep counter (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

    summary = counter.summary()
    print("\n--- Set summary ---")
    if summary:
        print(f"Reps: {summary['reps']}")
        print(f"Average score: {summary['average_score'] * 100:.0f}/100")
        print(f"Best rep: #{summary['best_rep']}   Worst rep: #{summary['worst_rep']}")
        print(f"Average lowest knee angle: {summary['average_lowest_knee_angle']:.0f} degrees")
    else:
        print("No reps completed.")


if __name__ == "__main__":
    main()
