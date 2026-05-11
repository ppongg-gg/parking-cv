"""Background subtraction via MOG2 for video and webcam modes."""
import cv2
import numpy as np

MOG2_HISTORY = 500
MOG2_VAR_THRESHOLD = 50


class BackgroundSegmenter:
    """
    Wraps cv2.BackgroundSubtractorMOG2.
    Learns background over time and returns per-frame foreground masks.
    """

    def __init__(self):
        self._sub = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY,
            varThreshold=MOG2_VAR_THRESHOLD,
            detectShadows=True,
        )

    def apply(self, frame):
        """Return binary foreground mask (shadows suppressed)."""
        mask = self._sub.apply(frame)
        # MOG2 marks shadows as 127 — treat only full foreground (255) as occupied signal
        _, binary = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        return binary

    def spot_fg_ratio(self, fg_mask, x, y, w, h):
        """Fraction of foreground pixels inside a spot bounding box."""
        if w <= 0 or h <= 0:
            return 0.0
        roi = fg_mask[y:y + h, x:x + w]
        if roi.size == 0:
            return 0.0
        return float(np.count_nonzero(roi)) / roi.size
