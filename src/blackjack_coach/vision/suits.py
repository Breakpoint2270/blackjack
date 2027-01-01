"""Can two readings of the same rank be the same card? Not if their suits differ.

The suit does not matter for the count, so it is not recognised. It is only compared: by the colour of the print,
and by the shape of the small symbol beside or below the rank. That is a sign of a new deal which happens to bring
the same ranks to the same places.

A card changes its look without being another one. It is darkened when a round is over, tinted when it wins, or
partly covered. So what is compared is what this leaves as it is, and in doubt the answer is that nobody can tell.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import cv2
import numpy as np

from ..interfaces import DetectedCard, Rect
from .recogniser import ReadCard

#: The prints of two suits have surely different colours if there is such an angle between them, in degrees. Between
#: red and black it is 35, or 20 if the letters are thin. Below the other one they are the same.
_OTHER_COLOUR, _SAME_COLOUR = 15.0, 2.0
#: How well two pictures of the small symbol agree, 1.0 being the best: other suits, and the same one. Spades and
#: clubs are often in between. Of 12,400 pairs of pictures of the same suit at practice tables, none agreed less than
#: 0.93, and hearts and diamonds hardly ever more.
_OTHER_SHAPE, _SAME_SHAPE = 0.92, 0.99
#: Print with less contrast than this has no colour that one could trust.
_LEAST_CONTRAST = 0.4
#: A card that has turned grey has lost so much contrast. Print that is grey by nature is as strong as the other.
_TURNED_GREY = 0.88
#: The symbol has these sizes, compared with the height of the rank, and is at most so far away from it.
_SMALLEST, _LARGEST, _FARTHEST = 0.2, 1.7, 0.9
#: Both symbols are compared at this size, in pixels. Ranks that are higher than the other one are made smaller first.
_SIDE, _HIGHEST = 24, 32


class _Print(NamedTuple):
    """How a card is printed next to its corner."""

    #: What the ink takes away from the light of the paper in blue, green and red, as a direction of length 1.
    colour: np.ndarray
    #: How much it takes away, in the colour in which it takes away most.
    contrast: float
    symbol: _Symbol | None


class _Symbol(NamedTuple):
    """The small suit. Places and sizes are compared with the height of the rank."""

    place: tuple[float, float]
    size: tuple[float, float]
    #: With one pixel of paper all around.
    picture: np.ndarray


def alike(one: DetectedCard, other: DetectedCard) -> bool | None:
    """Do two readings of the same rank look like the same card? False: surely another suit. None: hard to tell."""
    first, second = _print(one), _print(other)
    if first is None or second is None:
        return None
    angle = math.degrees(math.acos(min(1.0, float(first.colour @ second.colour))))
    if angle >= _OTHER_COLOUR and not (_turned_grey(first, second) or _turned_grey(second, first)):
        return False
    likeness = _likeness(first.symbol, second.symbol)
    if likeness is None:
        return None
    if likeness < _OTHER_SHAPE:
        return False
    return True if likeness >= _SAME_SHAPE and angle <= _SAME_COLOUR else None


def _print(card: DetectedCard) -> _Print | None:
    if not isinstance(card, ReadCard) or card.whole is None or card.turned:  # nothing to compare sideways
        return None
    (x, y), w, h = card.inset, card.box.w, card.box.h
    corner = card.whole[: y + round(2.9 * h), : x + w + round(2.0 * h)]
    if min(x, y) < 0 or min(w, h) < 1 or corner.shape[0] < y + h or corner.shape[1] < x + w:
        return None
    laid_on = list(card.laid_on)
    if h > _HIGHEST:
        k = _HIGHEST / h
        corner = cv2.resize(corner, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        x, y, w, h = (max(1, round(k * v)) for v in (x, y, w, h))
        laid_on = [(round(k * left), round(k * top)) for left, top in laid_on]
    rank = slice(y, y + h), slice(x, x + w)
    around = corner[max(0, y - 2) : y + h + 2, max(0, x - 3) : x + w + 3].reshape(-1, 3).astype(np.float32)
    order = np.argsort(around.sum(axis=1))
    paper = around[order[int(0.8 * len(order)) : int(0.95 * len(order)) + 1]].mean(axis=0)
    # However the light changes, and whatever lies over the card like a coloured glass, this keeps its direction.
    ink = paper - corner
    depth = np.abs(ink).max(axis=2)
    deepest = float(depth[rank].max())
    if deepest < _LEAST_CONTRAST * max(1.0, float(paper.max())):
        return None
    core = ink[rank][depth[rank] >= 0.6 * deepest].mean(axis=0)
    length = float(np.linalg.norm(core))
    if length == 0:
        return None
    contrast = float((core / np.maximum(paper, 1.0)).max())
    return _Print(
        core / length, contrast, _symbol(np.minimum(depth / deepest, 1.0), Rect(x, y, w, h), laid_on)
    )


def _symbol(shade: np.ndarray, rank: Rect, laid_on: list[tuple[int, int]]) -> _Symbol | None:
    """The first thing printed below the rank, or to its right, if all of it can be seen."""
    x, y, w, h = rank.x, rank.y, rank.w, rank.h
    height, width = shade.shape
    right = min([width, *(left for left, top in laid_on if top < height)])
    count, _, stats, _ = cv2.connectedComponentsWithStats((shade > 0.4).astype(np.uint8), connectivity=8)
    nearest: tuple[float, tuple[int, int, int, int]] | None = None
    for left, top, wide, high, _ in stats[1:count].tolist():
        if not all(_SMALLEST * h <= side <= _LARGEST * h for side in (wide, high)):
            continue
        if left <= 0 or top <= 0 or left + wide >= right or top + high >= height:
            continue  # it may go on behind the edge
        below, beside = top - (y + h), left - (x + w)
        centred = abs(left + wide / 2 - (x + w / 2)) <= 0.7 * h
        level = abs(top + high / 2 - (y + h / 2)) <= 0.6 * h
        if below >= -0.15 * h and centred:
            gap = below
        elif beside >= -1 and level:
            gap = beside
        else:
            continue
        if gap <= _FARTHEST * h and (nearest is None or gap < nearest[0]):
            nearest = gap, (left, top, wide, high)
    if nearest is None:
        return None
    left, top, wide, high = nearest[1]
    picture = shade[top - 1 : top + high + 1, left - 1 : left + wide + 1]
    return _Symbol(((left - x) / h, (top - y) / h), (wide / h, high / h), picture)


def _likeness(one: _Symbol | None, other: _Symbol | None) -> float | None:
    """How well the two agree. None if they are not both the suit, as the same place and size would show."""
    if one is None or other is None:
        return None
    apart = max(abs(a - b) for a, b in zip(one.place, other.place, strict=True))
    larger = max(max(a / b, b / a) for a, b in zip(one.size, other.size, strict=True))
    if apart > 0.3 or larger > 1.5:
        return None
    likeness = _agreement(one.picture, other.picture)
    if likeness < _OTHER_SHAPE:
        # Something white may lie on the lower or the right part of one of them. Then the rest agrees.
        wide, high = (min(sides) for sides in zip(one.size, other.size, strict=True))
        parts = [
            s.picture[1:-1, 1:-1][
                : max(1, round(high / s.size[1] * (s.picture.shape[0] - 2))),
                : max(1, round(wide / s.size[0] * (s.picture.shape[1] - 2))),
            ]
            for s in (one, other)
        ]
        likeness = max(likeness, _agreement(*parts))
    return likeness


def _agreement(one: np.ndarray, other: np.ndarray) -> float:
    """1.0 if both pictures show the same, whatever their sizes and contrasts.

    One may be a pixel aside. A small symbol is only five or six of them wide, and when its card lies half a pixel
    further on, its print is shared out among them in another way.
    """
    still, sliding = (cv2.resize(p, (_SIDE, _SIDE), interpolation=cv2.INTER_LINEAR) for p in (one, other))
    down, right = (max(1, round(_SIDE / side)) for side in other.shape)
    sliding = cv2.copyMakeBorder(sliding, down, down, right, right, cv2.BORDER_REPLICATE)
    return float(cv2.matchTemplate(sliding, still, cv2.TM_CCOEFF_NORMED).max())


def _turned_grey(before: _Print, after: _Print) -> bool:
    """May the first one have lost its colours? A few tables do that to a hand that has lost."""
    grey = np.full(3, 1 / math.sqrt(3))
    paler = float(after.colour @ grey) > float(before.colour @ grey)
    return paler and after.contrast < _TURNED_GREY * before.contrast
