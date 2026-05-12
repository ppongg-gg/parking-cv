# parking-cv

Computer Vision course project — counts the number of cars in a parking lot image using classical CV techniques (no deep learning).

## How it works

The detector finds cars by locating their **rooftops as enclosed dark regions** inside the edge ring that surrounds each car:

```
Input image
    │
    ▼
Bilateral filter        ← edge-preserving denoise
    │
    ▼
Canny edge detection    ← extract object boundaries
    │
    ▼
Dilate (3×3, 1 pass)   ← thicken edges to close small gaps
    │
    ▼
findContours RETR_CCOMP ← find dark holes enclosed inside white edge rings
    │                      (level-1 contours = car rooftops)
    ▼
Filter holes            ← relative area, aspect ratio, solidity
    │
    ▼
IoU-based NMS           ← remove duplicate detections
    │
    ▼
Count + annotate
```

> **Why holes instead of blobs?**
> Parking lot lane lines run continuously across the image and connect to car edges. Morphological closing merges everything into one giant blob. Using `RETR_CCOMP` instead extracts the dark car-body interiors that are already enclosed inside each car's own edge ring — no closing needed.

**CV techniques used:**
- Bilateral filtering (edge-preserving noise reduction)
- Canny edge detection
- Morphological dilation
- Contour detection with two-level hierarchy (`RETR_CCOMP`)
- Non-maximum suppression (IoU-based)

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ppongg-gg/parking-cv.git
cd parking-cv
uv sync
```

## Usage

### Detect cars in an image

```bash
uv run python main.py image <path-to-image>
```

The annotated result is saved to `<image-dir>/result/<name>_result.jpg`.

**Example:**
```bash
uv run python main.py image image/6.jpg
# → Result saved to: image/result/6_result.jpg

uv run python main.py image image/16.jpg
```

### Tune detection thresholds

```bash
uv run python tune.py image/6.jpg
```

Opens a colour-coded window showing every contour candidate:
- **Green** — detected as car
- **Orange** — rejected by aspect ratio
- **Red** — rejected by solidity
- **Grey** — rejected by area

Add `--stages` to step through each pipeline stage — useful when nothing is detected:

```bash
uv run python tune.py image/6.jpg --stages
```

### Label training patches (for HOG+SVM)

```bash
uv run python label.py image/6.jpg image/16.jpg
```

Opens each image; drag boxes around cars with the mouse.

| Key | Action |
|---|---|
| Click + drag | Draw a box around a car |
| Space / Enter | Confirm box, start next |
| Esc | Done with this image |

Crops are saved to `data/positive/`.

## Thresholds

All filter constants are in `parking_cv/detector.py`:

| Constant | Value | Description |
|---|---|---|
| `MIN_CAR_AREA_RATIO` | `0.006` | Min hole area as fraction of image pixels |
| `MAX_CAR_AREA_RATIO` | `0.025` | Max hole area (rejects merged multi-car blobs) |
| `MIN_ASPECT` | `0.3` | Min width/height ratio of the hole bounding rect |
| `MAX_ASPECT` | `2.5` | Max width/height ratio |
| `MIN_SOLIDITY` | `0.4` | Min contour area / bounding-rect area |
| NMS `overlap_thresh` | `0.4` | IoU threshold for duplicate suppression |

Area ratios scale automatically with image resolution. For a 2000×1332 image, `MIN_CAR_AREA_RATIO = 0.006` corresponds to a minimum hole area of ~16,000 px².

Use `tune.py` to find the right values for a new image rather than guessing.

## Project structure

```
parking-cv/
├── main.py              # CLI entry point
├── tune.py              # pipeline diagnostic / threshold tuner
├── label.py             # interactive positive patch labeler
├── image/
│   ├── 6.jpg            # sample parking lot image
│   ├── 16.jpg           # sample parking lot image
│   └── result/          # annotated outputs saved here
└── parking_cv/
    ├── detector.py      # classical CV detection pipeline
    ├── hog_detector.py  # HOG+SVM sliding-window inference
    ├── trainer.py       # HOG+SVM training (bootstrap + hard-negative mining)
    └── utils.py         # drawing utilities (bounding boxes, count HUD)
```

## Dependencies

- [opencv-contrib-python](https://pypi.org/project/opencv-contrib-python/) — image processing
- [numpy](https://numpy.org/) — array operations
- [rich](https://github.com/Textualize/rich) — terminal output
