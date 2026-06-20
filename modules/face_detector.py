"""
modules/face_detector.py
========================
Lightweight face detection using OpenCV's Haar Cascade.

Responsibilities:
  - Detect faces in BGR frames using a pre-trained Haar cascade
  - Return bounding boxes and a quick 'face present' boolean
  - Draw optional overlays on the frame

Author : Hand Puzzle Project
"""

import cv2
import numpy as np
from typing import List, Tuple


class FaceDetector:
    """
    Wraps OpenCV's frontalface Haar cascade for fast face detection.

    Parameters
    ----------
    scale_factor      : Image pyramid reduction factor per step.
    min_neighbors     : Minimum overlapping rectangles to count as a face.
    min_size          : Minimum face bounding-box size in pixels.
    """

    def __init__(
        self,
        scale_factor: float = 1.2,
        min_neighbors: int  = 5,
        min_size: Tuple[int, int] = (60, 60),
    ):
        # OpenCV ships the cascade XML with the package
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError(
                "Could not load Haar cascade. "
                "Ensure opencv-python is properly installed."
            )

        self.scale_factor  = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size      = min_size

    def detect(
        self,
        bgr_frame: np.ndarray,
        draw: bool = False,
    ) -> Tuple[bool, List[Tuple[int, int, int, int]], np.ndarray]:
        """
        Run face detection on *bgr_frame*.

        Parameters
        ----------
        bgr_frame : Input BGR image.
        draw      : If True, annotate the frame with bounding boxes.

        Returns
        -------
        (face_found, faces, annotated_frame)
          face_found       : True if at least one face was detected.
          faces            : List of (x, y, w, h) bounding boxes.
          annotated_frame  : Copy of *bgr_frame* with optional drawings.
        """
        out    = bgr_frame.copy()
        gray   = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        faces  = self.detector.detectMultiScale(
            gray,
            scaleFactor  = self.scale_factor,
            minNeighbors = self.min_neighbors,
            minSize      = self.min_size,
        )

        face_list = list(faces) if len(faces) > 0 else []
        found     = len(face_list) > 0

        if draw and found:
            for (x, y, w, h) in face_list:
                # Teal bounding box
                cv2.rectangle(out, (x, y), (x+w, y+h), (0, 200, 180), 2)
                # Corner tick-marks
                tl = 16
                for px, py, dx, dy in [
                    (x,     y,     1,  1),
                    (x+w,   y,    -1,  1),
                    (x,     y+h,   1, -1),
                    (x+w,   y+h,  -1, -1),
                ]:
                    cv2.line(out, (px, py), (px + dx*tl, py), (0, 255, 200), 3)
                    cv2.line(out, (px, py), (px, py + dy*tl), (0, 255, 200), 3)
                cv2.putText(out, "Face", (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 200), 1, cv2.LINE_AA)

        return found, face_list, out
