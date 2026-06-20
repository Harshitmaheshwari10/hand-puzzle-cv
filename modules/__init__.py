# modules/__init__.py
# Makes the modules directory a Python package.

from .hand_tracker  import HandTracker
from .puzzle_engine import PuzzleEngine
from .ui_renderer   import UIRenderer
from .face_detector import FaceDetector
from .score_manager import ScoreManager

__all__ = [
    "HandTracker",
    "PuzzleEngine",
    "UIRenderer",
    "FaceDetector",
    "ScoreManager",
]
