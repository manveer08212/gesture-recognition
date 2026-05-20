"""
main.py
───────
Entry point for real-time gesture recognition.

Usage
-----
    python main.py                    # default webcam (index 0)
    python main.py --camera 1         # alternate camera
    python main.py --output results/  # custom output directory
"""

import argparse
import os
import time

import cv2
import mediapipe as mp

from src.classifier import GestureClassifier
from src.logger     import GestureLogger
from src.hud        import draw_hud, draw_no_hand
from src.analytics  import (
    plot_dashboard,
    plot_confidence_trend,
    plot_transition_matrix,
    print_summary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand Gesture Recognition")
    p.add_argument("--camera", type=int, default=0,
                   help="Camera device index (default: 0)")
    p.add_argument("--output", type=str, default="output",
                   help="Directory for saved CSV and plots (default: output/)")
    p.add_argument("--width",  type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args()


def save_all(logger: GestureLogger, output_dir: str) -> None:
    """Persist CSV + all three analytics plots."""
    os.makedirs(output_dir, exist_ok=True)
    df = logger.save_csv(os.path.join(output_dir, "gesture_log.csv"))
    if not df.empty:
        plot_dashboard(df,
                       save_path=os.path.join(output_dir, "gesture_analytics.png"))
        plot_confidence_trend(df,
                              save_path=os.path.join(output_dir, "confidence_trend.png"))
        plot_transition_matrix(df,
                               save_path=os.path.join(output_dir, "transition_matrix.png"))
        print_summary(df)


def run(camera: int = 0, output: str = "output",
        width: int = 1280, height: int = 720) -> None:

    mp_hands   = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles  = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.70,
        min_tracking_confidence=0.60,
    )

    classifier = GestureClassifier()
    logger     = GestureLogger()

    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    print("\n[▶] Gesture Recognition running.")
    print("    Q → quit + save  |  S → save mid-session\n")

    prev_t = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        now   = time.time()
        fps   = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now

        if results.multi_hand_landmarks:
            for hand_lm, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness,
            ):
                hand_label        = handedness.classification[0].label
                gesture, confidence = classifier.classify(hand_lm.landmark)
                logger.log(gesture, confidence, hand_label)

                mp_drawing.draw_landmarks(
                    frame, hand_lm,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
                draw_hud(frame, gesture, confidence, hand_label,
                         fps, logger.count)
        else:
            draw_no_hand(frame)
            draw_hud(frame, "—", 0.0, "—", fps, logger.count)

        cv2.imshow("Gesture Recognition | Python Stack", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            save_all(logger, output)

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    save_all(logger, output)
    print("[✓] Session ended.")


if __name__ == "__main__":
    args = parse_args()
    run(camera=args.camera, output=args.output,
        width=args.width, height=args.height)
