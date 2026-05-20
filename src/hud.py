"""
hud.py
──────
OpenCV drawing utilities for the real-time HUD overlay.
Kept separate so the main loop stays readable.
"""

import cv2
import numpy as np


def draw_hud(
    frame:         np.ndarray,
    gesture:       str,
    confidence:    float,
    hand_label:    str,
    fps:           float,
    gesture_count: int,
) -> None:
    """
    Draw semi-transparent HUD bars, gesture text, FPS, and
    a colour-coded confidence bar directly onto *frame* (in-place).
    """
    h, w = frame.shape[:2]

    # ── top bar ──────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (15, 15, 30), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

    conf_color = (100, 255, 150) if confidence > 0.85 else (255, 200, 80)

    cv2.putText(frame, gesture,
                (15, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(frame, f"Conf: {int(confidence * 100)}%",
                (w - 165, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 1)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (w - 165, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 255), 1)
    cv2.putText(frame, f"{hand_label} hand",
                (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 255), 1)

    # ── confidence bar ───────────────────────────────────────────
    bar_w = int((w - 30) * confidence)
    cv2.rectangle(frame, (15, 74), (w - 15, 80), (40, 40, 70), -1)
    cv2.rectangle(frame, (15, 74), (15 + bar_w, 80), conf_color, -1)

    # ── bottom bar ───────────────────────────────────────────────
    cv2.rectangle(frame, (0, h - 30), (w, h), (15, 15, 30), -1)
    cv2.putText(
        frame,
        f"Gestures logged: {gesture_count}  |  Q = quit  |  S = save analytics",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 200), 1,
    )


def draw_no_hand(frame: np.ndarray) -> None:
    """Overlay 'no hand detected' message."""
    cv2.putText(
        frame, "No hand detected",
        (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 150), 2,
    )
