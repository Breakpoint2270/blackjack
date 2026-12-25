"""Notices when the simulator's window has been moved, and finds it again.

The user marks the table once, as a part of the screen. When the window is moved, all that is printed on the
table moves with it by the same number of pixels. So the fine details of the table are remembered. When most of
them are not where they were, they are looked for in a wider picture. If nearly all of them, from all over the
table, are found at one other place, the window is there now. A hand that makes room for another card, or a new
deal, changes only a part of the picture.

If the table is found nowhere, its look has changed altogether. What it looked like before is kept for a while, in
case it was only hard to find.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from ..interfaces import Rect

#: The table is divided into so many columns and rows, and of each at most so many details are compared.
_COLUMNS, _ROWS = 6, 4
_MOST = 300
#: A detail is a pixel that differs so much from the next one. It is the same if it differs by no more than that.
_EDGE, _SAME = 40, 14
#: A part of the table counts if it has so many details.
_LEAST = 25
#: While this share of the details is where it was, the window is, too. In practice a new deal left 10% or more of them
#: there, mostly far more, and a move at most 8%. The window is elsewhere if that share is found there, in so many
#: parts of the table. If it is found nowhere, but a little more than after a move is still there, it has not moved.
_IN_PLACE, _ELSEWHERE, _STILL_THERE = 0.2, 0.3, 0.1
#: Some simulators darken the table for a message. Then every step in brightness gets smaller, but at most by so much,
#: and that share of them is still there.
_FAINTEST, _FAINT = 0.25, 0.4
_LEAST_PARTS = 5
#: The first search is done at a quarter of the size, for so many squares of this side. A square can look much the same
#: in several places, such as the edge of a card, so each names so many. The best of all places are looked at closely.
_SCALE, _SQUARES, _SIDE = 4, 10, 32
_ALIKE, _PLACES, _BEST = 0.7, 8, 5
#: How often the look of the table is remembered anew, in seconds.
_EVERY = 1.0


@dataclass(frozen=True, slots=True, eq=False)
class _Details:
    """The fine details of a picture: where they are, how bright, and in which part of the table."""

    y: np.ndarray
    x: np.ndarray
    #: Where the pixel is that it is compared with: above it or to the left.
    up: np.ndarray
    left: np.ndarray
    #: How bright both are.
    grey: np.ndarray
    beside: np.ndarray
    part: np.ndarray

    @property
    def parts(self) -> int:
        """How many parts of the table have enough of them."""
        return int((np.bincount(self.part, minlength=1) >= _LEAST).sum())

    def found(
        self, picture: np.ndarray, hidden: np.ndarray, dx: int, dy: int, *, faint: bool = False
    ) -> tuple[float, int]:
        """The share of the details that is there after such a move, and in how many parts of the table most of them
        are. If they may be ``faint``, only the direction of each step in brightness counts."""
        y, x = self.y + dy, self.x + dx
        seen = np.nonzero((y > 0) & (x > 0) & (y < picture.shape[0]) & (x < picture.shape[1]))[0]
        seen = seen[~hidden[y[seen], x[seen]]]
        if not len(seen):
            return 0.0, 0
        y, x, part = y[seen], x[seen], self.part[seen]
        here = picture[y, x].astype(np.int16)
        beside = picture[y - self.up[seen], x - self.left[seen]].astype(np.int16)
        if faint:
            step = self.grey[seen] - self.beside[seen]
            same = (here - beside) * np.sign(step) >= _FAINTEST * np.abs(step)
        else:
            same = np.abs(here - self.grey[seen]) <= _SAME
            same &= np.abs(beside - self.beside[seen]) <= _SAME
        number = np.bincount(part, minlength=_COLUMNS * _ROWS)
        fitting = np.bincount(part[same], minlength=_COLUMNS * _ROWS)
        counts = number >= _LEAST
        # A long line looks the same after a move along it. So upright and level edges have to fit, each by themselves.
        upright = self.left[seen] == 1
        shares = [same[kind].mean() for kind in (upright, ~upright) if kind.sum() >= _LEAST]
        return float(min(shares, default=0.0)), int((fitting > 0.6 * number)[counts].sum())


@dataclass(frozen=True, slots=True, eq=False)
class _Look:
    """What the table looked like at one moment."""

    picture: np.ndarray  # in grey
    details: _Details


class WindowFollower:
    """Remembers what the table looks like. To be used from one thread."""

    def __init__(self) -> None:
        self._look: _Look | None = None
        self._since = 0.0
        self._before: _Look | None = None

    def in_place(self, table: np.ndarray, t: float, covered: Iterable[Rect] = ()) -> bool:
        """Is the table where it was? ``covered`` are places in the picture that do not show it.

        If there is too little on the table to tell, it is taken to be there.
        """
        grey, hidden = cv2.cvtColor(table, cv2.COLOR_BGR2GRAY), _mask(table, covered)
        look = self._look
        if look is None or look.details.parts < _LEAST_PARTS or look.picture.shape != grey.shape:
            there = True
        else:
            there = look.details.found(grey, hidden, 0, 0)[0] >= _IN_PLACE
        if look is None or (there and t - self._since >= _EVERY):
            self._look, self._since = _Look(grey, _details(grey, hidden)), t
        return there

    def find(
        self, picture: np.ndarray, was: tuple[int, int], covered: Iterable[Rect] = ()
    ) -> tuple[int, int] | None:
        """Where the upper left corner of the table is in this wider picture. Before, it ``was`` there."""
        look = self._look
        if look is None or look.details.parts < _LEAST_PARTS:
            return None
        grey, hidden = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), _mask(picture, covered)
        place = _search(look, grey, hidden)
        if place is None and (
            look.details.found(grey, hidden, *was)[0] >= _STILL_THERE
            or look.details.found(grey, hidden, *was, faint=True)[0] >= _FAINT
        ):
            place = was
        if place is not None:  # and what it looks like now
            (x, y), (h, w) = place, look.picture.shape
            if x >= 0 and y >= 0 and x + w <= grey.shape[1] and y + h <= grey.shape[0]:
                grey, hidden = grey[y : y + h, x : x + w].copy(), hidden[y : y + h, x : x + w]
                self._look = _Look(grey, _details(grey, hidden))
        return place

    def give_up(self) -> None:
        """The table is nowhere to be found, so it looks different now. The next picture shows how."""
        self._look, self._before = None, self._look

    def find_as_before(self, picture: np.ndarray, covered: Iterable[Rect] = ()) -> tuple[int, int] | None:
        """Is the table somewhere in this picture after all, looking as it did before it was given up?"""
        if self._before is None:
            return None
        grey, hidden = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), _mask(picture, covered)
        place = _search(self._before, grey, hidden)
        if place is not None:
            self._look, self._before = self._before, None
        return place


def _search(look: _Look, grey: np.ndarray, hidden: np.ndarray) -> tuple[int, int] | None:
    before, now = _small(look.picture), _small(grey)
    if min(*before.shape, *now.shape) < _SIDE:
        return None
    votes: Counter[tuple[int, int]] = Counter()
    for y, x in _squares(look.details, before.shape):
        square = before[y : y + _SIDE, x : x + _SIDE]
        for left, top in _alike(now, square):
            votes[left - x, top - y] += 1
    # The squares may differ by one small pixel, so those next to each other belong together.
    together = {
        (x, y): sum(n for (a, b), n in votes.items() if abs(a - x) <= 1 and abs(b - y) <= 1) for x, y in votes
    }
    for x, y in sorted(together, key=together.__getitem__, reverse=True)[:_BEST]:
        if together[x, y] < 2:
            break
        near = range(-_SCALE - 1, _SCALE + 2)
        places = [(x * _SCALE + a, y * _SCALE + b) for a in near for b in near]
        (share, parts), place = max((look.details.found(grey, hidden, *place), place) for place in places)
        if share >= _ELSEWHERE and parts >= _LEAST_PARTS:
            return place
    return None


def _mask(picture: np.ndarray, covered: Iterable[Rect]) -> np.ndarray:
    hidden = np.zeros(picture.shape[:2], bool)
    for place in covered:
        hidden[max(0, place.y) : max(0, place.bottom), max(0, place.x) : max(0, place.right)] = True
    return hidden


def _alike(picture: np.ndarray, square: np.ndarray) -> list[tuple[int, int]]:
    """Where in the picture something looks most like the square."""
    alike = cv2.matchTemplate(picture, square, cv2.TM_CCOEFF_NORMED)
    peaks = (alike >= max(_ALIKE, float(alike.max()) - 0.1)) & (alike == cv2.dilate(alike, np.ones((5, 5))))
    y, x = np.nonzero(peaks)
    best = np.argsort(-alike[y, x])[:_PLACES]
    return [(int(x[n]), int(y[n])) for n in best]


def _small(grey: np.ndarray) -> np.ndarray:
    return cv2.resize(grey, None, fx=1 / _SCALE, fy=1 / _SCALE, interpolation=cv2.INTER_AREA)


def _details(grey: np.ndarray, hidden: np.ndarray) -> _Details:
    """The pixels that differ from the next one, spread evenly over all parts of the picture."""
    high, wide = grey.shape
    left, up = np.zeros(grey.shape, bool), np.zeros(grey.shape, bool)
    left[:, 1:] = cv2.absdiff(grey[:, 1:], grey[:, :-1]) >= _EDGE
    up[1:] = cv2.absdiff(grey[1:], grey[:-1]) >= _EDGE
    y, x = np.nonzero((left | up) & ~hidden)
    part = (y * _ROWS // high) * _COLUMNS + x * _COLUMNS // wide
    order = np.argsort(part, kind="stable")
    first = np.searchsorted(part[order], np.arange(_COLUMNS * _ROWS + 1))
    chosen = [
        order[a:b][np.linspace(0, b - a - 1, min(_MOST, b - a)).astype(int)]
        for a, b in pairwise(first)
        if b > a
    ]
    some = np.concatenate(chosen) if chosen else np.zeros(0, int)
    y, x = y[some], x[some]
    to_left = left[y, x].astype(int)
    beside = grey[y - (1 - to_left), x - to_left]
    return _Details(
        y, x, 1 - to_left, to_left, grey[y, x].astype(np.int16), beside.astype(np.int16), part[some]
    )


def _squares(details: _Details, shape: Sequence[int]) -> list[tuple[int, int]]:
    """In the parts of the table with the most details, a square of the small picture around their middle."""
    squares = []
    numbers = np.bincount(details.part, minlength=_COLUMNS * _ROWS)
    for part in np.argsort(-numbers, kind="stable")[:_SQUARES]:
        if numbers[part] < _LEAST:
            break
        y, x = details.y[details.part == part], details.x[details.part == part]
        n = int(np.argmin(np.abs(y - np.median(y)) + np.abs(x - np.median(x))))
        top, left = (int(place[n]) // _SCALE - _SIDE // 2 for place in (y, x))
        squares.append((min(max(0, top), shape[0] - _SIDE), min(max(0, left), shape[1] - _SIDE)))
    return squares
