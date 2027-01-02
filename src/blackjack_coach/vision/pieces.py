"""What a half covered card is, which may read as anything: of a ten, a "1" and a piece of the "0" may look like a K.

The next card of a hand lies on the right part of a rank. But what is left to see looks as it did when all of the card
could be seen, and right behind it there is the blank margin of the card that covers the rest. By both it is found
again in the picture, wherever its hand has moved.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import cv2
import numpy as np

from ..interfaces import DetectedCard, Rect
from .recogniser import ReadCard

#: This share of the width of a rank must be there, and at least so much of it must be covered. Cards that show less are
#: not read at all, and those that show more are read well enough.
_LEFT_PART, _MOST_TO_SEE = 0.55, 0.85
#: Narrower ranks are not compared, in pixels. The left parts of a tiny 6 and a tiny 8 or Q are the same.
_LEAST_WIDTH = 10
#: So well must the left part agree, 1.0 being the best, and behind it there may be at most this share of the ink of the
#: whole rank. On 40 made-up tables with all kinds of print, 97 of 100 half covered cards were found, and no rank was
#: taken for another in 37,728 comparisons. On the 15 tables of 120 where the ranks are most alike, a Q was taken for
#: a 6 twice.
_LEAST_ALIKE, _LEFT_OVER = 0.95, 0.05
#: The ink of a rank is darker than the paper by at least this share of its brightness.
_LEAST_INK = 0.05
#: What is read may begin so much further right than the rank, and lie so much higher or lower, compared with the size of
#: the rank. A little paper around it is compared as well, in pixels.
_CUT_OFF, _HIGHER, _EDGE = 0.5, 0.25, 2
#: A hand that moves seldom stops on whole pixels. Then the print is shared out among them in another way. That has made
#: no left part agree better by more than 0.15, so what agrees less than this on whole pixels is something else.
_BETWEEN, _ALIKE_AT_ALL = ((0.5, 0.0), (0.0, 0.5), (0.5, 0.5)), 0.7


def piece_of(frame: np.ndarray, card: DetectedCard, place: DetectedCard) -> DetectedCard | None:
    """Is what is read at this ``place`` of the picture the ``card``, or as much of it as the next one leaves to see?

    Then the reading as what it is, with the place of the whole rank. Otherwise None.
    """
    if (
        not (isinstance(card, ReadCard) and isinstance(place, ReadCard))
        or card.whole is None
        or card.face is None
    ):
        return None
    (x, y), w, h = card.inset, card.box.w, card.box.h
    if card.turned or place.turned or w < _LEAST_WIDTH:
        return None
    left, top = min(x, _EDGE), min(y, _EDGE)
    rank = _ink(card.whole[y - top : y + h + _EDGE, x - left : x + w])
    part = left + round(_LEFT_PART * w)
    # Where its upper left corner may be.
    first_x, last_x = place.box.x - round(_CUT_OFF * w) - left, place.box.x + _EDGE - left
    first_y, last_y = place.box.y - round(_HIGHER * h) - top, place.box.y + round(_HIGHER * h) - top
    first_x, first_y = max(0, first_x), max(0, first_y)
    there = _ink(frame[first_y : last_y + rank.shape[0], first_x : last_x + rank.shape[1]])
    across = last_x - first_x + part
    if rank.shape[1] < left + w or there.shape[0] < rank.shape[0] or there.shape[1] < across or across < part:
        return None
    best, found = 0.0, None
    for mine, seen in _shared_out(rank, there):
        fits = cv2.matchTemplate(seen[:, :across], mine[:, :part], cv2.TM_CCOEFF_NORMED)
        _, fit, _, (dx, dy) = cv2.minMaxLoc(fits)
        if fit > best:
            best, found = fit, (dx, dy, mine, seen[dy : dy + rank.shape[0], dx : dx + rank.shape[1]])
        if best < _ALIKE_AT_ALL:
            return None
    if found is None or best < _LEAST_ALIKE:
        return None
    dx, dy, mine, seen = found
    if not _is_cut_off(mine, seen, part, left + round(_MOST_TO_SEE * w), card.box.x - card.face.x - 1):
        return None
    box = Rect(first_x + dx + left, first_y + dy + top, w, h)
    inset = place.inset[0] + box.x - place.box.x, place.inset[1] + box.y - place.box.y
    return replace(
        place, label=card.label, box=box, inset=inset, candidates=((card.label, place.confidence),)
    )


def _is_cut_off(mine: np.ndarray, seen: np.ndarray, first: int, last: int, margin: int) -> bool:
    """Does the rank end at one of these columns, and is there the blank margin of what lies on it?"""
    if mine.shape != seen.shape:  # at the edge of the picture
        return False
    whole, there = (
        ((ink / max(_LEAST_INK, float(ink[:, :first].max()))) ** 2).sum(axis=(0, 2)) for ink in (mine, seen)
    )
    # The column at the edge belongs to both cards.
    ends = ((end, min(len(there), end + max(3, margin))) for end in range(first, last + 1))
    return any(there[end + 1 : behind].sum() <= _LEFT_OVER * whole.sum() for end, behind in ends)


def _ink(picture: np.ndarray) -> np.ndarray:
    """How much darker than the paper it is, as a share of the paper's brightness.

    Each column is compared with its own paper. So the edge of the card that lies on this one and its shadow are no ink.
    """
    light = picture.astype(np.float32)
    paper = light.max(axis=0, keepdims=True, initial=1)
    return (paper - light) / paper


def _shared_out(rank: np.ndarray, there: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Both as they are, and then the one or the other by parts of a pixel further on."""
    yield rank, there
    for right, down in _BETWEEN:
        yield _further(rank, right, down), there
        yield rank, _further(there, right, down)


def _further(picture: np.ndarray, right: float, down: float) -> np.ndarray:
    """What is in the picture, by parts of a pixel further on."""
    way = np.array([[1, 0, right], [0, 1, down]], np.float32)
    return cv2.warpAffine(picture, way, picture.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
