# parking-cv

Computer Vision course project: car counter for parking lot images.

## Commands

```bash
uv run python main.py image <path>   # detect and count cars in a static image; saves *_result.jpg
```

## Architecture

- `parking_cv/detector.py` — car detection: bilateral filter → Canny edges → dilate + morphological close → contour extraction → filter by area/aspect ratio/solidity → IoU-based NMS
- `parking_cv/utils.py` — `draw_cars` (bounding boxes + index labels), `draw_count_hud` (count overlay)
- `main.py` — CLI; loads image, calls `detect_cars`, draws results, saves `*_result.jpg`

## Key constants (detector.py)

- `MIN_CAR_AREA_RATIO = 0.0003` — min blob area as fraction of image (e.g. 0.03% of pixels)
- `MAX_CAR_AREA_RATIO = 0.08` — max blob area as fraction of image (e.g. 8% of pixels)
- `MIN_ASPECT = 0.3`, `MAX_ASPECT = 4.5` — w/h bounds for car-shaped contours
- `MIN_SOLIDITY = 0.35` — contour area / bounding-rect area (filters non-solid blobs)
- NMS `overlap_thresh = 0.4` — IoU threshold for duplicate suppression

## CV techniques covered

- Edge detection (Canny) — `detector.detect_cars`
- Morphological operations (dilation, closing) — `detector.detect_cars`
- Contour detection (`findContours`) — `detector.detect_cars`
- Bilateral filtering (edge-preserving denoise) — `detector.detect_cars`
- Non-maximum suppression (IoU-based) — `detector._nms`
