"""
tests/test_logger.py
─────────────────────
Unit tests for GestureLogger.
Run:  pytest tests/
"""

import os
import tempfile
import pandas as pd
import pytest

from src.logger import GestureLogger


class TestGestureLogger:

    def test_log_first_event(self):
        logger = GestureLogger()
        logger.log("✊ Fist", 0.95, "Right")
        assert logger.count == 1

    def test_no_duplicate_on_same_gesture(self):
        logger = GestureLogger()
        logger.log("✊ Fist", 0.95, "Right")
        logger.log("✊ Fist", 0.95, "Right")   # same — should not log again
        assert logger.count == 1

    def test_logs_on_gesture_change(self):
        logger = GestureLogger()
        logger.log("✊ Fist",      0.95, "Right")
        logger.log("🖐 Open Hand", 0.97, "Right")
        assert logger.count == 2

    def test_to_dataframe_columns(self):
        logger = GestureLogger()
        logger.log("✊ Fist", 0.95, "Right")
        df = logger.to_dataframe()
        for col in GestureLogger.COLUMNS:
            assert col in df.columns

    def test_to_dataframe_empty(self):
        logger = GestureLogger()
        df = logger.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_save_csv(self):
        logger = GestureLogger()
        logger.log("✌ Peace", 0.92, "Left")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_log.csv")
            df   = logger.save_csv(path)
            assert os.path.exists(path)
            loaded = pd.read_csv(path)
            assert len(loaded) == 1
            assert loaded.iloc[0]["gesture"] == "✌ Peace"

    def test_confidence_stored_correctly(self):
        logger = GestureLogger()
        logger.log("☝ Point Up", 0.91, "Right")
        df = logger.to_dataframe()
        assert df.iloc[0]["confidence"] == pytest.approx(0.91, abs=0.001)
