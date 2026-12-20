"""Classical baseline: HOG features + RBF-SVM (no deep learning, no GPU).
This is the 'classical baseline first' step: the CNN has to beat it to justify itself."""
from __future__ import annotations

import cv2
import numpy as np

_HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def hog_features(X: np.ndarray) -> np.ndarray:
    """X: (N, 32, 32) canonical float glyphs -> (N, 1764) HOG descriptors on a 64 x 64 upscale."""
    feats = []
    for img in X:
        big = cv2.resize((np.clip(img, 0, 1) * 255).astype(np.uint8), (64, 64), interpolation=cv2.INTER_CUBIC)
        feats.append(_HOG.compute(big).ravel())
    return np.asarray(feats, np.float32)


def train_svm(X: np.ndarray, y: np.ndarray, C: float = 10.0):
    from sklearn.svm import SVC
    clf = SVC(kernel="rbf", C=C, gamma="scale", decision_function_shape="ovr")
    clf.fit(hog_features(X), y)
    return clf


class HogSvmClassifier:
    """Callable with the same interface as TorchClassifier (scores are soft-maxed, so they are only
    pseudo-probabilities)."""

    def __init__(self, clf, letters):
        self.clf, self.letters = clf, letters

    def __call__(self, X: np.ndarray) -> np.ndarray:
        s = self.clf.decision_function(hog_features(X))
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)
