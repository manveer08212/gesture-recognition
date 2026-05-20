"""
tests/test_classifier.py
─────────────────────────
Unit tests for GestureClassifier finger-state logic.
Run:  pytest tests/
"""

import types
import numpy as np
import pytest
from src.classifier import GestureClassifier


# ── helpers ──────────────────────────────────────────────────────

def _make_landmark(x: float, y: float, z: float = 0.0):
    lm = types.SimpleNamespace(x=x, y=y, z=z)
    return lm


def _make_landmarks_from_array(coords: list[tuple]) -> list:
    """coords: list of (x, y) tuples, 21 entries (MediaPipe layout)."""
    return [_make_landmark(x, y) for x, y in coords]


def _fist_coords():
    """All fingers folded — tips below PIPs (higher y), thumb inside."""
    # 21 landmarks at neutral positions; tips above pips by moving y UP  (lower val)
    # For fist: tip y > pip y  (tip is LOWER in image → larger y)
    base = [(0.5, 0.9)] * 21          # wrist + all at bottom
    # wrist at index 0
    # thumb tip [4], pip [3]  — fold: tip x same side as wrist
    base[0]  = (0.5, 0.9)             # wrist
    base[3]  = (0.55, 0.6)            # thumb pip
    base[4]  = (0.52, 0.65)           # thumb tip (same direction as wrist = extended?)
    # keep extended=0: tip x < pip x and tip x > wrist_x  → set tip between wrist and pip
    base[4]  = (0.52, 0.65)           # thumb tip slightly right of wrist but left of pip→fold

    # fingers — fold: tip y > pip y
    for tip, pip in zip([8,12,16,20], [6,10,14,18]):
        base[pip] = (0.5, 0.5)
        base[tip] = (0.5, 0.7)        # tip BELOW pip → folded
    return base


def _open_hand_coords():
    """All fingers extended — tips above PIPs (lower y), thumb out."""
    base = [(0.5, 0.9)] * 21
    base[0]  = (0.5, 0.9)             # wrist
    base[3]  = (0.55, 0.6)            # thumb pip
    base[4]  = (0.70, 0.55)           # thumb tip far right of wrist → extended
    for tip, pip in zip([8,12,16,20], [6,10,14,18]):
        base[pip] = (0.5, 0.5)
        base[tip] = (0.5, 0.2)        # tip ABOVE pip → extended
    return base


# ── tests ────────────────────────────────────────────────────────

class TestFingerStates:
    clf = GestureClassifier()

    def test_fist_all_folded(self):
        lms    = _make_landmarks_from_array(_fist_coords())
        states = self.clf.finger_states(lms)
        # index/middle/ring/pinky must be 0 (folded)
        assert states[1] == 0, "Index should be folded"
        assert states[2] == 0, "Middle should be folded"
        assert states[3] == 0, "Ring should be folded"
        assert states[4] == 0, "Pinky should be folded"

    def test_open_hand_all_extended(self):
        lms    = _make_landmarks_from_array(_open_hand_coords())
        states = self.clf.finger_states(lms)
        assert states[1] == 1, "Index should be extended"
        assert states[2] == 1, "Middle should be extended"
        assert states[3] == 1, "Ring should be extended"
        assert states[4] == 1, "Pinky should be extended"

    def test_returns_ndarray_of_5(self):
        lms    = _make_landmarks_from_array(_fist_coords())
        states = self.clf.finger_states(lms)
        assert isinstance(states, np.ndarray)
        assert states.shape == (5,)


class TestClassify:
    clf = GestureClassifier(history_len=1)   # no smoothing

    def test_fist_gesture(self):
        lms           = _make_landmarks_from_array(_fist_coords())
        gesture, conf = self.clf.classify(lms)
        assert gesture == "✊ Fist"
        assert 0.0 < conf <= 1.0

    def test_open_hand_gesture(self):
        lms           = _make_landmarks_from_array(_open_hand_coords())
        gesture, conf = self.clf.classify(lms)
        assert gesture == "🖐 Open Hand"
        assert conf >= 0.9

    def test_confidence_range(self):
        lms           = _make_landmarks_from_array(_fist_coords())
        _, conf       = self.clf.classify(lms)
        assert 0.0 <= conf <= 1.0

    def test_unknown_returns_string(self):
        # Weird pattern not in map
        clf = GestureClassifier(history_len=1)
        # Manually inject unknown via monkey-patch
        original_map = GestureClassifier.GESTURE_MAP
        GestureClassifier.GESTURE_MAP = {}
        lms           = _make_landmarks_from_array(_fist_coords())
        gesture, conf = clf.classify(lms)
        GestureClassifier.GESTURE_MAP = original_map
        assert isinstance(gesture, str)
        assert isinstance(conf, float)
