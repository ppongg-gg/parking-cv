# parking-cv

Computer Vision course project — counts the number of cars in a parking lot image using classical CV techniques (no deep learning).

## How it works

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
Dilate + Morph Close    ← merge nearby edges into solid blobs
    │
    ▼
findContours            ← extract candidate regions
    │
    ▼
Filter contours         ← relative area, aspect ratio, solidity
    │
    ▼
IoU-based NMS           ← remove duplicate detections
    │
    ▼
Count + annotate
```

**CV techniques used:**
- Bilateral filtering (edge-preserving noise reduction)
- Canny edge detection
- Morphological operations (dilation, closing)
- Contour detection (`findContours`)
- Non-maximum suppression (IoU-based)

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ppongg-gg/parking-cv.git
cd parking-cv
uv sync
```

## Usage

```bash
uv run python main.py image <path-to-image>
```

The annotated result is saved as `<original-name>_result.jpg` alongside the input.

**Example:**
```bash
uv run python main.py image parking_test.jpg
# → Cars detected: 8
# → Result saved to: parking_test_result.jpg
```

## Tuning

All filter thresholds live in `parking_cv/detector.py`:

| Constant | Default | Description |
|---|---|---|
| `MIN_CAR_AREA_RATIO` | `0.0003` | Min blob area as fraction of image (filters noise) |
| `MAX_CAR_AREA_RATIO` | `0.08` | Max blob area as fraction of image (filters large structures) |
| `MIN_ASPECT` | `0.3` | Min width/height ratio |
| `MAX_ASPECT` | `4.5` | Max width/height ratio |
| `MIN_SOLIDITY` | `0.35` | Min contour area / bounding-rect area |

Area thresholds scale automatically with image resolution — a ratio of `0.0003` means a blob must cover at least 0.03% of the image pixels to be counted as a car.

## Project structure

```
parking-cv/
├── main.py                  # CLI entry point
└── parking_cv/
    ├── detector.py          # car detection pipeline
    └── utils.py             # drawing utilities
```

## Dependencies

- [opencv-contrib-python](https://pypi.org/project/opencv-contrib-python/) — image processing
- [numpy](https://numpy.org/) — array operations
- [rich](https://github.com/Textualize/rich) — terminal output
