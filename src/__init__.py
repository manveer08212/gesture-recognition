"""
gesture-recognition-python
──────────────────────────
Real-time hand gesture recognition using:
  OpenCV · MediaPipe · NumPy · Pandas · Matplotlib
"""

from .classifier import GestureClassifier
from .logger     import GestureLogger
from .analytics  import (
    plot_dashboard,
    plot_confidence_trend,
    plot_transition_matrix,
    print_summary,
)
from .hud import draw_hud, draw_no_hand

__all__ = [
    "GestureClassifier",
    "GestureLogger",
    "plot_dashboard",
    "plot_confidence_trend",
    "plot_transition_matrix",
    "print_summary",
    "draw_hud",
    "draw_no_hand",
]
