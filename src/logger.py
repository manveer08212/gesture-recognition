"""
logger.py
─────────
Logs gesture-change events to a Pandas DataFrame during a session,
then exports to CSV for downstream analytics.
"""

import time
import datetime
import pandas as pd


class GestureLogger:
    """
    Records a new row only when the detected gesture changes,
    capturing transition timestamp, confidence, hand side, and
    how long the previous gesture was held.

    Usage
    -----
    logger = GestureLogger()
    logger.log("✌ Peace", 0.92, "Right")
    df = logger.to_dataframe()
    logger.save_csv("output/gesture_log.csv")
    """

    COLUMNS = ["timestamp", "gesture", "confidence", "hand", "duration_s"]

    def __init__(self):
        self._records:      list[dict] = []
        self._last_gesture: str | None = None
        self._last_time:    float      = time.time()

    # ── public ────────────────────────────────────────────────────

    def log(self, gesture: str, confidence: float, hand_label: str) -> None:
        """Append a record only on gesture change."""
        now = time.time()
        if gesture == self._last_gesture:
            return

        self._records.append({
            "timestamp":  datetime.datetime.now().isoformat(timespec="milliseconds"),
            "gesture":    gesture,
            "confidence": round(confidence, 3),
            "hand":       hand_label,
            "duration_s": round(now - self._last_time, 3),
        })
        self._last_gesture = gesture
        self._last_time    = now

    def to_dataframe(self) -> pd.DataFrame:
        """Return session log as a Pandas DataFrame."""
        return pd.DataFrame(self._records, columns=self.COLUMNS)

    def save_csv(self, path: str = "output/gesture_log.csv") -> pd.DataFrame:
        """Persist log to CSV and return the DataFrame."""
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        print(f"[✓] Session log saved → {path}  ({len(df)} events)")
        return df

    # ── properties ────────────────────────────────────────────────

    @property
    def count(self) -> int:
        return len(self._records)
