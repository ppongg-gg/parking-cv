"""
ML verification layer: HOG features + binary SVM (occupied=1 / free=0).
Used as a secondary check for spots in the ambiguous score range.
Mirrors card_cv/verifier.py structure.
"""
import os
import cv2
import numpy as np

HOG_WIN = (64, 64)
HOG_BLOCK = (16, 16)
HOG_BLOCK_STRIDE = (8, 8)
HOG_CELL = (8, 8)
HOG_BINS = 9

LABEL_OCCUPIED = 1
LABEL_FREE = 0


def _make_hog():
    return cv2.HOGDescriptor(HOG_WIN, HOG_BLOCK, HOG_BLOCK_STRIDE, HOG_CELL, HOG_BINS)


def _extract_hog(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, HOG_WIN)
    hog = _make_hog()
    return hog.compute(resized).flatten()


def train_svm(free_dir, occupied_dir, model_path):
    """
    Train a binary SVM from directories of free and occupied spot crop images.
    Saves model to model_path.
    """
    features, labels = [], []

    for label, directory in [(LABEL_FREE, free_dir), (LABEL_OCCUPIED, occupied_dir)]:
        for fname in os.listdir(directory):
            fpath = os.path.join(directory, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            feat = _extract_hog(img)
            features.append(feat)
            labels.append(label)

    if not features:
        raise RuntimeError("No training images found. Provide non-empty free and occupied directories.")

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-6))
    svm.trainAuto(X, cv2.ml.ROW_SAMPLE, y)
    svm.save(model_path)
    print(f"SVM trained on {len(features)} samples ({labels.count(LABEL_FREE)} free, "
          f"{labels.count(LABEL_OCCUPIED)} occupied). Saved to {model_path}")
    return svm


def load_svm(model_path):
    if not os.path.exists(model_path):
        return None
    return cv2.ml.SVM_load(model_path)


def verify_occupancy(roi_bgr, svm):
    """
    Predict occupancy from a spot ROI using HOG + SVM.
    Returns (is_occupied: bool, confidence: float), or None if svm unavailable.
    Confidence is approximate: distance from decision boundary mapped to [0.5, 1.0].
    """
    if svm is None or roi_bgr is None or roi_bgr.size == 0:
        return None
    feat = _extract_hog(roi_bgr).reshape(1, -1).astype(np.float32)
    _, result = svm.predict(feat)
    label = int(result[0][0])
    # Use signed distance for a rough confidence proxy
    _, confidence_raw = svm.predict(feat, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
    dist = abs(float(confidence_raw[0][0]))
    confidence = float(np.clip(0.5 + dist / (dist + 1.0) * 0.5, 0.5, 1.0))
    return label == LABEL_OCCUPIED, confidence
