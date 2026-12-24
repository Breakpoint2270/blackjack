"""A small but real card reader, standing in for ``blackjack_coach.vision`` in the retraining tests.

It draws ranks with a few pen strokes and learns to read them with logistic regression, in a fraction of a
second. It has the functions of the real one, including where it looks for the newest retrained model.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

from blackjack_coach.interfaces import FACE_LABELS

LABELS = (*FACE_LABELS, "junk")
SHAPE = (32, 24)

_OVAL = [(5, 0), (9, 2), (10, 7), (9, 12), (5, 14), (1, 12), (0, 7), (1, 2), (5, 0)]
_SIX = [(9, 0), (3, 2), (0, 8), (0, 12), (2, 14), (8, 14), (10, 12), (10, 9), (8, 7), (1, 8)]
#: Pen strokes on a field 10 wide and 14 high.
STROKES = {
    "A": [[(0, 14), (5, 0), (10, 14)], [(2, 9), (8, 9)]],
    "2": [[(0, 3), (2, 0), (8, 0), (10, 3), (10, 5), (0, 14), (10, 14)]],
    "3": [[(0, 0), (10, 0), (4, 6), (8, 6), (10, 9), (10, 11), (8, 14), (2, 14), (0, 12)]],
    "4": [[(7, 14), (7, 0), (0, 9), (10, 9)]],
    "5": [[(10, 0), (1, 0), (1, 6), (8, 6), (10, 8), (10, 12), (8, 14), (0, 14)]],
    "6": [_SIX],
    "7": [[(0, 0), (10, 0), (4, 14)]],
    "8": [
        [(5, 0), (9, 2), (9, 5), (5, 7), (1, 5), (1, 2), (5, 0)],
        [(5, 7), (10, 9), (10, 12), (5, 14), (0, 12), (0, 9), (5, 7)],
    ],
    "9": [[(10 - x, 14 - y) for x, y in _SIX]],
    "10": [[(0, 3), (2, 0), (2, 14)], [(5 + x / 2, y) for x, y in _OVAL]],
    "J": [[(8, 0), (8, 11), (6, 14), (2, 14), (0, 11)]],
    "Q": [_OVAL, [(6, 10), (10, 14)]],
    "K": [[(0, 0), (0, 14)], [(10, 0), (0, 8)], [(3, 6), (10, 14)]],
}
#: The user's simulator draws these ranks in a way the shipped pictures do not show.
MINE = {
    **STROKES,
    "Q": [_OVAL, [(3, 5), (7, 5), (7, 9), (3, 9), (3, 5)]],
    "9": [[(10, 14), (10, 0), (0, 0), (0, 7), (10, 7)]],
    "7": [[(0, 3), (0, 0), (10, 0), (10, 3), (5, 8), (5, 14)], [(1, 8), (9, 8)]],
}


def draw(label: str, strokes: dict, rng: np.random.Generator) -> np.ndarray:
    """The rank in dark ink (255) on paper (0), never twice exactly the same. "junk" is a few loose lines."""
    lines = strokes[label] if label in strokes else [rng.uniform(0, (10, 14), (3, 2)) for _ in range(2)]
    slant, thick = rng.uniform(-0.1, 0.2), int(rng.integers(6, 13))
    shift = rng.uniform(-2, 2, 2)
    big = np.zeros((SHAPE[0] * 4, SHAPE[1] * 4), np.uint8)
    for line in lines:
        x, y = np.array(line, float).T
        points = np.column_stack([48 + (x - 5 - (y - 7) * slant) * 6.4, 64 + (y - 7) * 6.8]) + shift
        cv2.polylines(big, [np.round(points).astype(np.int32)], False, 255, thick, cv2.LINE_AA)
    small = cv2.resize(big, SHAPE[::-1], interpolation=cv2.INTER_AREA).astype(float)
    return np.clip(small * rng.uniform(0.85, 1.0) + rng.normal(0, 6, SHAPE), 0, 255).astype(np.uint8)


def many(labels, copies: int, seed: int, strokes: dict = STROKES) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    drawn = [(draw(label, strokes, rng), label) for label in labels for _ in range(copies)]
    return np.stack([p for p, _ in drawn]), np.array([label for _, label in drawn])


@dataclass
class TinyModel:
    weights: np.ndarray
    offsets: np.ndarray
    labels: tuple[str, ...]

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        scores = _features(patches) @ self.weights.T + self.offsets
        odds = np.exp(scores - scores.max(axis=1, keepdims=True))
        return odds / odds.sum(axis=1, keepdims=True)


def _features(patches: np.ndarray) -> np.ndarray:
    n, h, w = patches.shape
    return patches.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4)).reshape(n, -1) / 255.0


class TinyReader:
    """The recogniser's functions, with a folder for retrained models. Notes what it is trained with."""

    def __init__(self, models: Path) -> None:
        self.models = models
        self.trained_with: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        self.threads: list[int] = []

    def load_base_patches(self) -> tuple[np.ndarray, np.ndarray]:
        return _shipped()

    def train_rank_model(self, patches, labels, *, sample_weight=None, seed=0) -> TinyModel:
        self.trained_with.append((patches, labels, sample_weight))
        self.threads += [library["num_threads"] for library in threadpool_info()]
        return _train(patches, labels, sample_weight)

    def save_rank_model(self, model: TinyModel, path: Path) -> None:
        np.savez(path, weights=model.weights, offsets=model.offsets, labels=np.array(model.labels))

    def load_rank_model(self, path: Path | None = None) -> TinyModel:
        """Without a path: the newest retrained model, or else the built-in one."""
        path = path or max(self.models.glob("ranks-*.npz"), default=None)
        if path is None:
            return _built_in()
        with np.load(path) as saved:
            return TinyModel(saved["weights"], saved["offsets"], tuple(saved["labels"].tolist()))


def _train(patches, labels, sample_weight=None) -> TinyModel:
    fitted = LogisticRegression(max_iter=500).fit(_features(patches), labels, sample_weight)
    order = [list(fitted.classes_).index(label) for label in LABELS]
    return TinyModel(fitted.coef_[order], fitted.intercept_[order], LABELS)


@cache
def _shipped() -> tuple[np.ndarray, np.ndarray]:
    return many(LABELS, 100, seed=0)


@cache
def _built_in() -> TinyModel:
    """Like the real one, it has seen all shipped pictures."""
    with threadpool_limits(1):
        return _train(*_shipped())
