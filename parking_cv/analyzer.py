"""
Per-spot occupancy analysis using thresholding, morphology, contour detection,
edge density, and color/HSV analysis.
"""
import cv2
import numpy as np

OCCUPIED_SCORE_HIGH = 0.45   # above → occupied (confident)
OCCUPIED_SCORE_LOW = 0.15    # below → free (confident)
MORPH_KERNEL = (3, 3)
MORPH_ITER = 2
MIN_CONTOUR_AREA = 50        # px² — ignore specks

# Asphalt HSV baseline: dark, low saturation
ASPHALT_HUE_RANGE = (0, 180)
ASPHALT_SAT_MAX = 60
ASPHALT_VAL_MAX = 120


def preprocess_spot(roi_bgr):
    """
    Binary mask for a spot ROI.

    Pipeline:
    1. Grayscale + GaussianBlur (denoise)
    2. Otsu threshold (segments foreground objects from pavement)
    3. Morphological opening — removes small noise blobs
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=MORPH_ITER)
    return opened


def _fg_ratio(binary):
    total = binary.size
    if total == 0:
        return 0.0
    return float(np.count_nonzero(binary)) / total


def _edge_density(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return float(np.count_nonzero(edges)) / max(edges.size, 1)


def _color_deviation(roi_bgr):
    """
    Score how far the spot color deviates from typical asphalt (dark, low-saturation).
    A car's body will typically be brighter or more saturated than bare pavement.
    Returns 0.0 (asphalt-like) → 1.0 (very different from asphalt).
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    mean_sat = float(hsv[:, :, 1].mean())
    mean_val = float(hsv[:, :, 2].mean())
    sat_score = np.clip(mean_sat / 120.0, 0.0, 1.0)
    val_score = np.clip((mean_val - ASPHALT_VAL_MAX) / (255 - ASPHALT_VAL_MAX), 0.0, 1.0)
    return float(max(sat_score, val_score))


def _contour_score(binary):
    """Fraction of spot area covered by significant contours (area > MIN_CONTOUR_AREA)."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    covered = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA)
    return float(covered) / max(binary.size, 1)


def analyze_spot(roi_bgr, fg_ratio_override=None):
    """
    Determine occupancy of a single parking spot ROI.

    Args:
        roi_bgr: cropped spot image (BGR)
        fg_ratio_override: if provided (from background subtraction), replaces
                           the Otsu-based fg_ratio as the primary signal

    Returns:
        (is_occupied: bool, confidence: float, score: float)
        confidence is in [0, 1]; high = certain, low = ambiguous
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return False, 0.0, 0.0

    binary = preprocess_spot(roi_bgr)

    if fg_ratio_override is not None:
        fr = float(np.clip(fg_ratio_override, 0.0, 1.0))
    else:
        fr = _fg_ratio(binary)

    ed = _edge_density(roi_bgr)
    cd = _color_deviation(roi_bgr)
    cs = _contour_score(binary)

    score = 0.35 * fr + 0.25 * ed + 0.20 * cd + 0.20 * cs

    if score >= OCCUPIED_SCORE_HIGH:
        occupied = True
        confidence = min(1.0, (score - OCCUPIED_SCORE_HIGH) / (1.0 - OCCUPIED_SCORE_HIGH) * 0.5 + 0.5)
    elif score <= OCCUPIED_SCORE_LOW:
        occupied = False
        confidence = min(1.0, (OCCUPIED_SCORE_LOW - score) / OCCUPIED_SCORE_LOW * 0.5 + 0.5)
    else:
        # Ambiguous zone — caller should invoke SVM verifier
        mid = (OCCUPIED_SCORE_HIGH + OCCUPIED_SCORE_LOW) / 2
        occupied = score >= mid
        confidence = 0.0   # signal ambiguity to caller

    return occupied, confidence, float(score)
