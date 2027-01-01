"""Finds lettering in a part of a picture, without reading it.

It goes by what all lettering has in common: spots that are lighter or darker than the ground, of similar height,
side by side at small distances. There are several ways to tell such spots from the ground, and none is right for
every table. All of them are used, and lettering that was found in several ways comes with a view for each of them,
so that whoever reads it can judge by all of them together.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate

import cv2
import numpy as np

from ..interfaces import Rect

#: No line of the letters is thicker than this, and none differs less from the ground.
_PEN, _FAINT = 21, 24
#: Side of the square around a pixel with which it is compared.
_AROUND = 31
#: Lettering between these heights is found.
_LEAST_HEIGHT, _GREATEST_HEIGHT = 6, 120
#: Letters of one line are not further apart than this part of their height.
_WIDEST_SPACE = 1.3
#: A picture with more spots than this holds no lettering but a photograph or a pattern.
_MOST_SPOTS = 600
#: Two finds with so much in common, as a part of what they cover together, are the same lettering.
_SAME = 0.7


@dataclass(frozen=True, slots=True)
class View:
    """Lettering as one of the ways shows it."""

    #: The whole picture in grey, with bright ink.
    shade: np.ndarray
    #: What of that is ink.
    ink: np.ndarray
    box: Rect


@dataclass(frozen=True, slots=True)
class Lettering:
    """Some letters side by side: a word, a part of one, or a few words."""

    box: Rect
    views: list[View]


def find_lettering(picture: np.ndarray, shortest: float, longest: float) -> list[Lettering]:
    """Everything in a BGR picture that could be lettering, light or dark, and is between ``shortest`` and ``longest``
    times as wide as it is high."""
    if min(picture.shape[:2]) < _LEAST_HEIGHT + 2:
        return []
    found: list[Lettering] = []
    for shade, ink in _inks(picture):
        boxes = _places(ink, shortest, longest)
        for box, known in zip(boxes, _known(boxes, found), strict=True):
            view = View(shade, ink, box)
            if known is None:
                found.append(Lettering(box, [view]))
            else:
                known.views.append(view)
    return found


def _known(boxes: list[Rect], found: list[Lettering]) -> list[Lettering | None]:
    """For each place the lettering that has been found there before, a few pixels larger or smaller."""
    if not boxes or not found:
        return [None] * len(boxes)
    a, b = (
        np.array([(r.x, r.y, r.right, r.bottom) for r in some]) for some in (boxes, [f.box for f in found])
    )
    sides = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    common = np.maximum(sides, 0).prod(axis=2)
    alike = common / (
        (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1) - common
    )
    # A word and the same word with a full stop can both resemble what is known. Then it is the more similar one.
    best = alike.argmax(axis=1)
    return [
        found[k] if alike[n, k] >= _SAME and alike[:, k].argmax() == n else None for n, k in enumerate(best)
    ]


def _inks(picture: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Ways to tell lettering from the ground: a grey picture in which ink is bright, and what is ink.

    No single way works for plain text, text in a panel, on patterned cloth, with an outline and with a shadow.
    In trials three kinds together missed 1 word in 130, the best one alone missed 1 in 18.
    """
    square = np.ones((_AROUND, _AROUND), np.uint8)
    # The colour in which light and dark differ most: red letters on green cloth can be equally bright.
    clearest = picture[:, :, int(picture[::2, ::2].reshape(-1, 3).std(axis=0).argmax())]
    for shade in (clearest, 255 - clearest):
        split, _ = cv2.threshold(shade, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        ink = shade > split
        yield shade, ink  # brighter than one limit for all
        if ink.any():  # and the brightest of that: a banner that lies over the print on the cloth
            split, _ = cv2.threshold(shade[ink], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            yield shade, shade > split
        mean, most = cv2.blur(shade, (_AROUND, _AROUND)), cv2.dilate(shade, square)
        rise = cv2.subtract(most, mean)  # brighter than the surroundings
        yield shade, (shade > mean + 0.35 * rise) & (rise > _FAINT)
    for hat in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):  # thin lines in any colour
        blue, green, red = cv2.split(cv2.morphologyEx(picture, hat, np.ones((_PEN, _PEN), np.uint8)))
        shade = cv2.max(cv2.max(blue, green), red)
        split, _ = cv2.threshold(shade, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        yield shade, shade > max(split, _FAINT)


def _places(ink: np.ndarray, shortest: float, longest: float) -> list[Rect]:
    height, width = ink.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count > _MOST_SPOTS:
        return []
    x, y, w, h = (stats[1:, k] for k in range(4))
    inside = (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
    spots = stats[1:][inside & (h >= _LEAST_HEIGHT // 2) & (h <= _GREATEST_HEIGHT)]
    spots = spots[np.argsort(spots[:, 0], kind="stable")]
    places = []
    for line in _lines(spots) if len(spots) else ():
        x, y, w, h = (spots[line, k] for k in range(4))
        left, top, right, bottom = x.tolist(), y.tolist(), (x + w).tolist(), (y + h).tolist()
        for part in _groups(left, right):
            x0, y0 = left[part.start], min(top[part])
            box = Rect(x0, y0, max(right[part]) - x0, max(bottom[part]) - y0)
            if box.h >= _LEAST_HEIGHT and shortest <= box.w / box.h <= longest:
                places.append(box)
    return places


def _lines(spots: np.ndarray) -> list[np.ndarray]:
    """Groups of spots that stand side by side like letters: indices into ``spots``, which are sorted by x."""
    x, y, w, h = (spots[:, k].astype(float) for k in range(4))
    right, bottom = x + w, y + h
    tall, short = np.maximum.outer(h, h), np.minimum.outer(h, h)
    gap = np.maximum.outer(x, x) - np.minimum.outer(right, right)
    level = np.minimum.outer(bottom, bottom) - np.maximum.outer(y, y)
    # The dot on an i and full stops are too small to be a link of the chain.
    linked = (gap <= _WIDEST_SPACE * tall) & (level >= 0.5 * short) & (short >= 0.3 * tall)
    group = np.arange(len(spots))
    while True:  # everybody takes the smallest number among the neighbours until nothing changes
        smallest = np.where(linked, group[None, :], len(spots)).min(axis=1)
        if (smallest == group).all():
            break
        group = np.minimum(group, smallest)
    return [np.flatnonzero(group == g) for g in np.unique(group)]


def _groups(left: list[int], right: list[int]) -> Iterator[slice]:
    """The words in a line of letters, given where each letter begins and ends.

    No fixed distance tells letters from words, some banners have wide spaces between the letters. But a word's
    letters are nearer to each other than to the next word. All parts of the line of which that is true are
    returned, also parts of words and a few words together.
    """
    gaps = [b - a for a, b in zip(accumulate(right, max), left[1:], strict=False)]
    todo = [(0, len(left), math.inf, math.inf)]  # from, to, and the gaps on both sides
    while todo:
        start, end, before, after = todo.pop()
        widest = 0
        if end - start > 1:
            cut = max(range(start, end - 1), key=gaps.__getitem__)
            widest = max(0, gaps[cut])
            todo += [(start, cut + 1, before, gaps[cut]), (cut + 1, end, gaps[cut], after)]
        if min(before, after) > 1.2 * widest + 0.5:
            yield slice(start, end)
