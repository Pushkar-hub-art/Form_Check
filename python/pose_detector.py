"""
pose_detector.py
----------------
Step 1 of Form_Check: open the webcam, detect body landmarks with MediaPipe,
and draw the skeleton on screen.

Run from the project root:
    python python/pose_detector.py

Press 'q' in the video window to quit.
"""

import time

import cv2
import mediapipe as mp

# Newer MediaPipe releases may not include the classic "solutions" API.
# If that happens, install a version that does (see the message below).
if not hasattr(mp, "solutions"):
    raise SystemExit(
        "This MediaPipe version has no 'mp.solutions'.\n"
        "Fix: pip install mediapipe==0.10.21\n"
        "(Use Python 3.9-3.12.)"
    )

# A few landmark indices we will use later (MediaPipe numbers 0-32).
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28


class PoseDetector:
    """Small wrapper around MediaPipe Pose so the rest of the project stays clean."""

    def __init__(
        self,
        model_complexity=1,           # 0 = fastest, 1 = balanced, 2 = most accurate
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ):
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            smooth_landmarks=True,    # reduces jitter between frames
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.results = None

    def find_pose(self, frame, draw=True):
        """Run pose detection on a BGR frame. Optionally draw the skeleton on it."""
        # OpenCV gives BGR, MediaPipe expects RGB.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(rgb)

        if draw and self.results.pose_landmarks:
            self.mp_draw.draw_landmarks(
                frame,
                self.results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
            )
        return frame

    def get_landmarks(self, frame):
        """
        Return a list of (id, x_pixel, y_pixel, visibility) for all 33 landmarks.
        Returns an empty list if no person is detected.
        'visibility' (0 to 1) tells how sure MediaPipe is that the point is visible.
        """
        landmarks = []
        if self.results and self.results.pose_landmarks:
            h, w, _ = frame.shape
            for idx, lm in enumerate(self.results.pose_landmarks.landmark):
                landmarks.append((idx, int(lm.x * w), int(lm.y * h), lm.visibility))
        return landmarks

    def close(self):
        self.pose.close()


def main():
    cap = cv2.VideoCapture(0)  # 0 = default webcam; try 1 if you have another camera
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Close other apps using it and retry.")

    detector = PoseDetector()
    prev_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break

            # Mirror the image so it feels like looking in a mirror.
            frame = cv2.flip(frame, 1)

            frame = detector.find_pose(frame, draw=True)
            landmarks = detector.get_landmarks(frame)

            # Demo: mark the left knee and show its pixel position.
            if landmarks:
                _, x, y, vis = landmarks[LEFT_KNEE]
                if vis > 0.5:
                    cv2.circle(frame, (x, y), 10, (0, 255, 255), cv2.FILLED)
                    cv2.putText(frame, f"knee ({x}, {y})", (x + 15, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # FPS counter
            now = time.time()
            fps = 1 / (now - prev_time) if now != prev_time else 0
            prev_time = now
            cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("Form_Check - pose detector (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the camera, even if something crashes.
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()