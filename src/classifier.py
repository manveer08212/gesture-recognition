"""
classifier.py
─────────────
Rule-based gesture classifier using MediaPipe hand landmarks.
Uses binary finger-state vectors (extended / folded) derived from
joint positions, then smooths output via a rolling majority vote.
"""

import numpy as np
from collections import deque, Counter


class GestureClassifier:
    """
    Classify hand gestures from MediaPipe landmark objects.

    Usage
    -----
    clf = GestureClassifier()
    gesture, confidence = clf.classify(hand_landmarks.landmark)
    """

    # MediaPipe landmark indices
    FINGER_TIPS = [4, 8, 12, 16, 20]   # thumb → pinky tip
    FINGER_PIPS = [3, 6, 10, 14, 18]   # proximal interphalangeal joints

    # (thumb, index, middle, ring, pinky) → (gesture_name, confidence)
    GESTURE_MAP: dict[tuple, tuple[str, float]] = {
        (0, 0, 0, 0, 0): ("✊ Fist",        0.95),
        (1, 1, 1, 1, 1): ("🖐 Open Hand",   0.97),
        (0, 1, 0, 0, 0): ("☝ Point Up",     0.91),
        (0, 1, 1, 0, 0): ("✌ Peace",        0.92),
        (0, 1, 0, 0, 1): ("🤘 Rock On",     0.89),
        (1, 0, 0, 0, 0): ("👍 Thumbs Up",   0.90),
        (1, 1, 0, 0, 1): ("🤙 Call Me",     0.88),
        (1, 1, 1, 0, 0): ("👌 OK",          0.82),
        (1, 1, 1, 1, 0): ("4️⃣  Four",       0.80),
        (0, 1, 1, 1, 0): ("3️⃣  Three",      0.80),
        (0, 0, 1, 1, 1): ("3️⃣  Three Alt",  0.78),
    }

    def __init__(self, history_len: int = 10):
        self._history: deque[str] = deque(maxlen=history_len)

    # ── public ────────────────────────────────────────────────────

    def classify(self, landmarks) -> tuple[str, float]:
        """
        Parameters
        ----------
        landmarks : list of MediaPipe NormalizedLandmark

        Returns
        -------
        (gesture_name, confidence)  — smoothed by majority vote
        """
        states  = self._finger_states(landmarks)
        key     = tuple(states.tolist())
        gesture, conf = self.GESTURE_MAP.get(key, ("❓ Unknown", 0.50))

        self._history.append(gesture)
        majority = Counter(self._history).most_common(1)[0][0]
        return majority, conf

    def finger_states(self, landmarks) -> np.ndarray:
        """Public alias so unit tests can call directly."""
        return self._finger_states(landmarks)

    # ── private ───────────────────────────────────────────────────

    def _finger_states(self, landmarks) -> np.ndarray:
        """
        Return binary array [thumb, index, middle, ring, pinky].
        1 = extended, 0 = folded.
        """
        lm     = np.array([[l.x, l.y, l.z] for l in landmarks])
        states = np.zeros(5, dtype=int)

        # Thumb: horizontal comparison (flips with handedness)
        wrist_x = lm[0, 0]
        tip_x   = lm[self.FINGER_TIPS[0], 0]
        pip_x   = lm[self.FINGER_PIPS[0], 0]
        states[0] = int(
            (tip_x > pip_x and tip_x > wrist_x) or
            (tip_x < pip_x and tip_x < wrist_x)
        )

        # Other fingers: tip y above pip y (image coords, y↓)
        for i, (tip, pip) in enumerate(
            zip(self.FINGER_TIPS[1:], self.FINGER_PIPS[1:]), 1
        ):
            states[i] = int(lm[tip, 1] < lm[pip, 1])

        return states
