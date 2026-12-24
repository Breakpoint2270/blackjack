"""Cuts a symbol out of the picture and brings it to a standard form for the classifier.

A patch is ``PATCH_HEIGHT`` x ``PATCH_WIDTH`` bytes: 0 is paper, 255 the darkest ink of the symbol. Size, ink
colour, paper colour and dimming are gone, only the shape is left. Anything outside the symbol's own box is
wiped, so that a neighbouring suit or the card's edge cannot confuse the classifier.
"""

from __future__ import annotations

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
    # Letters keep their proportions. Only a wide "10" is squeezed.
    sy = box.h / _INNER_HEIGHT
    sx = max(sy, box.w / _INNER_WIDTH)
    inside = dark[max(0, box.y) : box.bottom, max(0, box.x) : box.right]
    darkest = float(inside.min()) if inside.size else 0.0
    left = box.x + box.w / 2 - PATCH_WIDTH / 2 * sx
    top = box.y + box.h / 2 - PATCH_HEIGHT / 2 * sy
    step_x, step_y = sx / _FINER, sy / _FINER
    sampling = np.array([[step_x, 0, left + step_x / 2 - 0.5], [0, step_y, top + step_y / 2 - 0.5]])
    fine = cv2.warpAffine(
        dark,
        sampling,
        (PATCH_WIDTH * _FINER, PATCH_HEIGHT * _FINER),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    ink = (paper - fine.astype(np.float32)) * (255.0 / max(12.0, paper - darkest))
    rim_x = max(0, int((PATCH_WIDTH * sx - box.w) / 2 / step_x - 1.0 / step_x))
    rim_y = max(0, int((PATCH_HEIGHT * sy - box.h) / 2 / step_y - 1.0 / step_y))
    wiped = np.zeros_like(ink)
    keep = (slice(rim_y, ink.shape[0] - rim_y), slice(rim_x, ink.shape[1] - rim_x))
    wiped[keep] = ink[keep]
    small = cv2.resize(np.clip(wiped, 0, 255), (PATCH_WIDTH, PATCH_HEIGHT), interpolation=cv2.INTER_AREA)
    return np.round(small).astype(np.uint8)
