"""Car detection and counting using classical CV techniques."""
import cv2
import numpy as np

MIN_CAR_AREA_RATIO = 0.0003  # fraction of image area — ignore small noise/markings
MAX_CAR_AREA_RATIO = 0.08    # fraction of image area — ignore huge blobs (buildings, whole lanes)
MIN_ASPECT = 0.3              # w/h lower bound — exclude very tall/narrow shapes
MAX_ASPECT = 4.5              # w/h upper bound — exclude very wide/flat shapes
MIN_SOLIDITY = 0.35           # contour_area / bounding_rect_area


def detect_cars(frame_bgr):
    """
    Detect cars in a parking lot image using edge-based contour detection.

    Pipeline:
    1. Bilateral filter — smooths texture, preserves hard car edges
    2. Canny — extracts edges
    3. Dilate + morphological close — merges nearby edges into solid blobs
    4. findContours — extracts candidate regions
    5. Filter by relative area, aspect ratio, solidity
    6. NMS — removes heavily overlapping duplicates

    Returns list of (x, y, w, h) bounding boxes.
    """
    img_h, img_w = frame_bgr.shape[:2]
    img_area = img_h * img_w
    min_area = MIN_CAR_AREA_RATIO * img_area
    max_area = MAX_CAR_AREA_RATIO * img_area

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)

    edges = cv2.Canny(smooth, 30, 90)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=2)
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (min_area <= area <= max_area):
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect = w / max(h, 1)
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue
        solidity = area / max(w * h, 1)
        if solidity < MIN_SOLIDITY:
            continue
        boxes.append((x, y, w, h))

    return _nms(boxes)


def _nms(boxes, overlap_thresh=0.4):
    """IoU-based non-maximum suppression to remove duplicate detections."""
    if not boxes:
        return []
    arr = np.array(boxes, dtype=np.float32)
    x1, y1 = arr[:, 0], arr[:, 1]
    x2, y2 = arr[:, 0] + arr[:, 2], arr[:, 1] + arr[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = np.argsort(areas)[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        ix1 = np.maximum(x1[i], x1[order[1:]])
        iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]])
        iy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou < overlap_thresh]

    return [boxes[k] for k in keep]
