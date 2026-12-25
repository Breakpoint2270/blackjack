"""Cuts a symbol out of the picture and brings it to a standard form for the classifier.

A patch is ``PATCH_HEIGHT`` x ``PATCH_WIDTH`` bytes: 0 is paper, 255 the darkest ink of the symbol. Size, ink
colour, paper colour and dimming are gone, only the shape is left. Anything outside the symbol's own box is
wiped, so that a neighbouring suit or the card's edge cannot confuse the classifier.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ..interfaces import Rect

PATCH_WIDTH, PATCH_HEIGHT = 24, 32
#: Size of the symbol inside the patch. The rest is an empty rim.
_INNER_WIDTH, _INNER_HEIGHT = 20, 26
#: Patches are sampled this much finer and then averaged, so that large symbols do not lose thin strokes.
_FINER = 3


def cut_patch(dark: np.ndarray, box: Rect, paper: float) -> np.ndarray:
    """The symbol in ``box`` of a picture made by ``symbols.darkness_image``, as a standard patch."""
    return cut_patches(dark, [(box, paper)])[0]


def cut_patches(dark: np.ndarray, symbols: Sequence[tuple[Rect, float]]) -> np.ndarray:
    """The patches of several symbols, each given by its box and the brightness of the paper around it."""
    count, height, width = len(symbols), PATCH_HEIGHT * _FINER, PATCH_WIDTH * _FINER
    if count == 0:
        return np.empty((0, PATCH_HEIGHT, PATCH_WIDTH), np.uint8)
    fine = np.empty((count, height, width), np.uint8)
    darkest = np.zeros((count, 1, 1), np.float32)
    for n, (box, _) in enumerate(symbols):
        # Letters keep their proportions. Only a wide "10" is squeezed.
        sy = box.h / _INNER_HEIGHT
        sx = max(sy, box.w / _INNER_WIDTH)
        inside = dark[max(0, box.y) : box.bottom, max(0, box.x) : box.right]
        darkest[n] = inside.min() if inside.size else 0
        left = box.x + box.w / 2 - PATCH_WIDTH / 2 * sx
        top = box.y + box.h / 2 - PATCH_HEIGHT / 2 * sy
        step_x, step_y = sx / _FINER, sy / _FINER
        sampling = np.array([[step_x, 0, left + step_x / 2 - 0.5], [0, step_y, top + step_y / 2 - 0.5]])
        cv2.warpAffine(
            dark,
            sampling,
            (width, height),
            dst=fine[n],
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rim_x = max(0, int((PATCH_WIDTH * sx - box.w) / 2 / step_x - 1.0 / step_x))
        rim_y = max(0, int((PATCH_HEIGHT * sy - box.h) / 2 / step_y - 1.0 / step_y))
        fine[n, :rim_y] = fine[n, height - rim_y :] = 255  # lighter than any paper
        fine[n, :, :rim_x] = fine[n, :, width - rim_x :] = 255
    paper = np.array([level for _, level in symbols], np.float32)[:, None, None]
    ink = np.clip((paper - fine) * (255 / np.maximum(12, paper - darkest)), 0, 255)
    # Below each other, all of them are one picture.
    small = cv2.resize(
        ink.reshape(-1, width), (PATCH_WIDTH, count * PATCH_HEIGHT), interpolation=cv2.INTER_AREA
    )
    return np.round(small).astype(np.uint8).reshape(count, PATCH_HEIGHT, PATCH_WIDTH)
