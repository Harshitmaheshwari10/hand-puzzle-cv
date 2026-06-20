"""
modules/score_manager.py
========================
Persistent high-score / best-time manager.

Saves best (moves, time) pairs per grid-size and mode to a JSON file
in the  saves/  directory so records survive across sessions.

Author : Hand Puzzle Project
"""

import json
import os
from typing import Dict, Optional, Tuple


SAVES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saves")
SAVE_FILE = os.path.join(SAVES_DIR, "best_times.json")


class ScoreManager:
    """
    Manages persistent best-time records.

    Record key format: "{grid_size}x{grid_size}_{mode}"
    Record value     : {"moves": int, "time": float}
    """

    def __init__(self):
        os.makedirs(SAVES_DIR, exist_ok=True)
        self._records: Dict[str, dict] = {}
        self._load()

    # ── Key builder ────────────────────────────────────────────────────────
    @staticmethod
    def _key(grid_size: int, mode: str) -> str:
        return f"{grid_size}x{grid_size}_{mode}"

    # ── Persistence ────────────────────────────────────────────────────────
    def _load(self):
        if os.path.isfile(SAVE_FILE):
            try:
                with open(SAVE_FILE, "r") as f:
                    self._records = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._records = {}

    def _save(self):
        try:
            with open(SAVE_FILE, "w") as f:
                json.dump(self._records, f, indent=2)
        except IOError:
            pass   # non-fatal

    # ── Public API ─────────────────────────────────────────────────────────
    def get_best(
        self, grid_size: int, mode: str
    ) -> Optional[Tuple[int, float]]:
        """
        Return (best_moves, best_time) for the given settings, or None.
        """
        rec = self._records.get(self._key(grid_size, mode))
        if rec:
            return rec["moves"], rec["time"]
        return None

    def submit(
        self, grid_size: int, mode: str, moves: int, elapsed: float
    ) -> bool:
        """
        Submit a completed run.

        Returns True if this is a new best (by time).
        """
        key  = self._key(grid_size, mode)
        best = self._records.get(key)
        is_best = best is None or elapsed < best["time"]
        if is_best:
            self._records[key] = {"moves": moves, "time": elapsed}
            self._save()
        return is_best

    def all_bests(self) -> dict:
        """
        Return a display-friendly dict mapping label → (moves, time) or None.
        """
        labels = {
            "3x3 swap":  self._key(3, "swap"),
            "3x3 slide": self._key(3, "slide"),
            "4x4 swap":  self._key(4, "swap"),
            "4x4 slide": self._key(4, "slide"),
        }
        result = {}
        for label, key in labels.items():
            rec = self._records.get(key)
            result[label] = (rec["moves"], rec["time"]) if rec else None
        return result

    def clear(self):
        """Wipe all records."""
        self._records = {}
        self._save()
