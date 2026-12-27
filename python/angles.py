"""
angles.py
---------
Step 2 of Form_Check: calculate the angle at a joint from three landmarks.

Example: knee angle = angle at the KNEE between the line to the HIP
and the line to the ANKLE.

Run a quick self-test (no webcam needed):
    python python/angles.py
"""

import numpy as np


def calculate_angle(a, b, c):
    """
    Angle in degrees (0 to 180) at point b, formed by points a-b-c.

    a, b, c are (x, y) pairs, e.g. (hip, knee, ankle).
    b is the joint whose angle you want.
    """
    a, b, c = np.array(a, dtype=float), np.array(b, dtype=float), np.array(c, dtype=float)

    ba = a - b  # vector from the joint to the first point
    bc = c - b  # vector from the joint to the third point

    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm == 0:
        return None  # two points are identical, angle is undefined

    # cos(angle) = dot product / product of lengths
    cos_angle = np.dot(ba, bc) / norm
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # guards against tiny rounding errors
    return float(np.degrees(np.arccos(cos_angle)))


def get_joint_angle(landmarks, id_a, id_b, id_c, min_visibility=0.5):
    """
    Calculate a joint angle from the list returned by PoseDetector.get_landmarks().

    landmarks: list of (id, x, y, visibility)
    Returns the angle in degrees, or None if any of the three points
    is missing or not clearly visible.
    """
    if not landmarks:
        return None

    points = []
    for idx in (id_a, id_b, id_c):
        _, x, y, visibility = landmarks[idx]
        if visibility < min_visibility:
            return None  # don't judge form from a guessed position
        points.append((x, y))

    return calculate_angle(*points)


if __name__ == "__main__":
    # Self-test with angles we know the answer to.
    tests = [
        ("straight line (180)", (0, 0), (1, 0), (2, 0), 180),
        ("right angle (90)", (0, 1), (0, 0), (1, 0), 90),
        ("45 degrees", (1, 1), (0, 0), (1, 0), 45),
    ]
    for name, a, b, c, expected in tests:
        result = calculate_angle(a, b, c)
        status = "OK" if abs(result - expected) < 0.01 else "WRONG"
        print(f"{status:5} {name}: got {result:.1f}")
