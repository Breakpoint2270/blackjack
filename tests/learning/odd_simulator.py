"""A blackjack table whose card font no recogniser has been trained on, drawn with a pen."""

from __future__ import annotations

import cv2
import numpy as np

from .tiny_reader import MINE

WIDTH, HEIGHT = 1100, 720
#: Drawn this much larger and then scaled down, for smooth lines at any place.
_FINER = 4


def table(labels, rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Up to 21 face-up cards on green felt: a BGR frame, and the middle of each card's rank."""
    big = np.full((HEIGHT * _FINER, WIDTH * _FINER, 3), (70, 110, 30), np.uint8)
    size = rng.uniform(15, 21)  # height of the ranks, the same for the whole table
    pen = max(1, round(rng.uniform(0.10, 0.16) * size * _FINER))
    middles = []
    for n, label in enumerate(labels):
        x, y = 40 + n % 7 * 150 + rng.uniform(0, 30), 60 + n // 7 * 220 + rng.uniform(0, 40)
        ink = (30, 30, 200) if rng.random() < 0.5 else (20, 20, 20)
        card = np.array([(x, y), (x + 5 * size, y + 7 * size)])
        cv2.rectangle(big, *_pixels(card), (250, 250, 250), -1, cv2.LINE_AA)
        corner = np.array([x, y]) + 0.45 * size
        for line in MINE[label]:
            points = np.array(_pixels(corner + np.array(line) * size / 14), np.int32)
            cv2.polylines(big, [points], False, ink, pen, cv2.LINE_AA)
        [suit] = _pixels(corner + np.array([[0.36, 1.75]]) * size)
        cv2.circle(big, suit, round(0.32 * size * _FINER), ink, -1, cv2.LINE_AA)
        middles.append((corner[0] + 5 / 14 * size, corner[1] + size / 2))
    frame = cv2.resize(big, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    grain = rng.normal(0, 1.5, frame.shape)
    return np.clip(frame + grain, 0, 255).astype(np.uint8), middles


def _pixels(points: np.ndarray) -> list[tuple[int, int]]:
    return [(round(x * _FINER), round(y * _FINER)) for x, y in points.tolist()]
