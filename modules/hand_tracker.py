"""
modules/hand_tracker.py
=======================
Hand Tracking Module using MediaPipe Hands.

Responsibilities:
  - Initialize and manage MediaPipe Hands detection
  - Track hand landmarks in real-time
  - Calculate finger positions and states
  - Detect pinch gesture for grab/drop interaction
  - Smooth cursor movement to reduce jitter
  - Draw hand skeleton overlay on frames

Author : Hand Puzzle Project
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque


class HandTracker:
    """
    Encapsulates all hand-tracking logic using MediaPipe Hands.

    Attributes
    ----------
    mp_hands       : MediaPipe Hands solution
    hands          : Initialized Hands detector
    mp_draw        : MediaPipe drawing utilities
    draw_spec      : Custom landmark drawing spec
    connect_spec   : Custom connection drawing spec
    smoothing_buf  : Deque buffer for cursor smoothing
    smooth_window  : Number of frames to average for smoothness
    pinch_threshold: Pixel distance below which a pinch is detected
    """

    # ── MediaPipe landmark indices ──────────────────────────────────────────
    INDEX_TIP  = 8    # tip of index finger
    INDEX_MCP  = 5    # index finger knuckle (base)
    THUMB_TIP  = 4    # tip of thumb
    MIDDLE_TIP = 12   # tip of middle finger
    RING_TIP   = 16   # tip of ring finger
    PINKY_TIP  = 20   # tip of pinky finger
    WRIST      = 0    # wrist anchor point

    def __init__(
        self,
        max_hands: int = 1,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.6,
        smooth_window: int = 5,
        pinch_threshold: int = 50,
    ):
        """
        Parameters
        ----------
        max_hands            : Maximum number of hands to track.
        detection_confidence : Minimum confidence for initial detection.
        tracking_confidence  : Minimum confidence for subsequent tracking.
        smooth_window        : Frames to average for cursor smoothing.
        pinch_threshold      : Pixel distance that triggers pinch detection.
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Custom drawing styles for a clean dark-theme look
        self.draw_spec = self.mp_draw.DrawingSpec(
            color=(0, 255, 170), thickness=2, circle_radius=3
        )
        self.connect_spec = self.mp_draw.DrawingSpec(
            color=(0, 200, 255), thickness=2
        )

        # Cursor smoothing buffer
        self.smooth_window = smooth_window
        self.smoothing_buf = deque(maxlen=smooth_window)

        # Pinch gesture threshold
        self.pinch_threshold = pinch_threshold

        # State tracking
        self.prev_pinch = False          # previous frame pinch state
        self.pinch_held_frames = 0       # consecutive frames pinch is held

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def process(self, bgr_frame: np.ndarray) -> dict:
        """
        Run hand detection on a single BGR frame.

        Returns a result dict with keys:
          detected  : bool  – at least one hand found
          cursor    : (x,y) – smoothed index-fingertip pixel position
          raw_cursor: (x,y) – unsmoothed index-fingertip position
          pinching  : bool  – pinch gesture active
          pinch_start: bool – pinch just started this frame
          pinch_end  : bool – pinch just released this frame
          landmarks  : list  – all 21 (x,y) pixel coords or []
          frame      : np.ndarray – annotated frame
        """
        result = {
            "detected":   False,
            "cursor":     None,
            "raw_cursor": None,
            "pinching":   False,
            "pinch_start": False,
            "pinch_end":   False,
            "landmarks":  [],
            "frame":      bgr_frame.copy(),
        }

        h, w = bgr_frame.shape[:2]

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        mp_result = self.hands.process(rgb)

        if not mp_result.multi_hand_landmarks:
            # No hand – clear smoothing buffer so cursor doesn't drift
            self.smoothing_buf.clear()
            self.prev_pinch = False
            self.pinch_held_frames = 0
            return result

        # Use the first detected hand
        hand_lms = mp_result.multi_hand_landmarks[0]

        # ── Draw skeleton ──────────────────────────────────────────────────
        self.mp_draw.draw_landmarks(
            result["frame"],
            hand_lms,
            self.mp_hands.HAND_CONNECTIONS,
            self.draw_spec,
            self.connect_spec,
        )

        # ── Convert normalized landmarks → pixel coords ────────────────────
        lm_pixels = [
            (int(lm.x * w), int(lm.y * h))
            for lm in hand_lms.landmark
        ]
        result["landmarks"] = lm_pixels
        result["detected"]  = True

        # ── Index fingertip (cursor) ───────────────────────────────────────
        ix, iy = lm_pixels[self.INDEX_TIP]
        result["raw_cursor"] = (ix, iy)

        # Smooth cursor position
        self.smoothing_buf.append((ix, iy))
        sx = int(np.mean([p[0] for p in self.smoothing_buf]))
        sy = int(np.mean([p[1] for p in self.smoothing_buf]))
        result["cursor"] = (sx, sy)

        # ── Pinch detection ────────────────────────────────────────────────
        tx, ty = lm_pixels[self.THUMB_TIP]
        dist = np.hypot(ix - tx, iy - ty)
        pinching = dist < self.pinch_threshold

        if pinching:
            self.pinch_held_frames += 1
        else:
            self.pinch_held_frames = 0

        result["pinching"]   = pinching
        result["pinch_start"] = pinching and not self.prev_pinch
        result["pinch_end"]   = not pinching and self.prev_pinch
        self.prev_pinch = pinching

        # ── Visual feedback on fingertip ───────────────────────────────────
        color = (0, 255, 0) if pinching else (255, 100, 0)
        cv2.circle(result["frame"], (sx, sy), 14, color, -1)
        cv2.circle(result["frame"], (sx, sy), 16, (255, 255, 255), 2)

        # Draw pinch indicator line between thumb and index
        cv2.line(result["frame"], (tx, ty), (ix, iy),
                 (0, 255, 255) if pinching else (100, 100, 100), 2)

        return result

    # ──────────────────────────────────────────────────────────────────────
    # Utility helpers
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def finger_is_up(lm_pixels: list, tip_idx: int, base_idx: int) -> bool:
        """
        Return True if the given finger is extended (tip above base).
        Uses Y-axis comparison (lower Y = higher on screen).
        """
        if not lm_pixels:
            return False
        return lm_pixels[tip_idx][1] < lm_pixels[base_idx][1]

    def count_raised_fingers(self, lm_pixels: list) -> int:
        """Return how many fingers are currently extended (0-5)."""
        if not lm_pixels:
            return 0
        pairs = [
            (self.INDEX_TIP,  6),
            (self.MIDDLE_TIP, 10),
            (self.RING_TIP,   14),
            (self.PINKY_TIP,  18),
        ]
        count = sum(
            1 for tip, base in pairs
            if self.finger_is_up(lm_pixels, tip, base)
        )
        # Thumb: compare x-axis (horizontal spread)
        if lm_pixels[self.THUMB_TIP][0] < lm_pixels[self.INDEX_MCP][0]:
            count += 1
        return count

    def release(self):
        """Clean up MediaPipe resources."""
        self.hands.close()
