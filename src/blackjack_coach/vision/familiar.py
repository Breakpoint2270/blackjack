"""Remembers how the cards of this table are printed, and finds the ones that were overlooked.

``corners`` knows nothing about the table, so it has to be careful: a digit on a narrow piece of paper may stand
on a badge, and a rank that touches its suit is no symbol of its own. But the cards of one table are all printed
alike. Each rank always looks the same and has the same place on the card. That is known after a few cards have
been read beyond doubt. From then on a card can be found by its corner alone: a long straight edge on the left,
another one above, and at the usual distance from both something that looks like one of the ranks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median_low

import cv2
import numpy as np

from ..interfaces import FACE_LABELS, Rect
from .corners import Corner, on_white, starts_a_word
from .sheets import Finds, Sheet, Sheets
from .symbols import thin_places

#: Gives the standard patch of each symbol (box and brightness of the paper), and the chance of each rank.
type Read = Callable[[list[tuple[Rect, float]]], tuple[np.ndarray, np.ndarray]]

#: So many cards must have been read before anything is known.
_LEAST_CARDS = 3
#: How many pictures of each rank are kept, and how much alike two of them are if one is enough.
_MOST_PICTURES, _SAME = 8, 0.985
_DIGITS = "23456789"

#: An edge is where the brightness changes by this share of the paper's within so many pixels. The paper beside it
#: can be a mere line, and then it is not quite as bright as elsewhere.
_EDGE, _JUMP, _PALE = 0.045, 3, 0.5
#: Two places on an edge look the same if they differ by no more than this share of the paper's brightness.
_VARIES = 0.12
#: So much of the left edge must be there and look the same everywhere. The upper one bends down at a round corner.
_STRAIGHT, _THERE_ABOVE, _STRAIGHT_ABOVE = 0.8, 0.75, 0.55
#: Places are first chosen with limits that are lower by this factor, because the size of the rank is not known.
_LOOSELY = 0.85
#: The left edge must go on for so many heights of the rank, from the rank's upper end on. Only another card that lies
#: on this one can hide some of that.
_LENGTH, _LEAST_LENGTH = 2.2, 1.4

#: Ranks on the cards of one table are at least so high, compared with the lowest one of a known size, and at most so
#: high, compared with the highest one. What is still higher is as likely as this height divided by its own.
_LOWEST, _HIGHEST, _USUAL = 0.75, 1.9, 1.4
#: Ink is darker than the first of these shares of the paper, and what is lighter than the other one is paper.
_INK, _PAPER = 0.82, 0.85
#: The ink of a rank has at least so much of the contrast that the others have, and is in so many of its rows.
_CONTRAST, _INKED = 0.5, 0.6
#: So much of the lower or the right side of a rank must be free, and so much of the place behind the card's edge.
_FREE, _BLANK = 0.45, 0.6
#: A reading counts for less if another place for the rank is higher, by this power of the heights' ratio.
_WHOLE = 8
#: So many of the best readings of one corner are looked at closely.
_TRIES = 5
#: Only what is so much like a rank seen before is worth reading.
_ALIKE = 0.6
#: How much the likeness to a rank counts: with a likeness lower by 0.1, a rank is less likely by this factor.
_FACTOR = 12.0
#: A narrow rank can begin farther to the right than a digit, by this share of its height.
_FARTHER = 0.35
#: Letters that can hang down below the others, and by how much of the height of the digits.
_WITH_TAIL, _TAIL = "QJ", 0.3
#: The likeness that is assumed for ranks that have not been seen in this size.
_UNSEEN = 0.8
#: Their widths, compared with those of the digits.
_WIDTHS = (0.7, 0.85, 1.0, 1.2, 1.4, 1.65, 1.9, 2.1)
#: What is found must be read with this chance, depending on whether it has been seen before.
_CLEAR, _CLEAR_UNSEEN = 0.6, 0.9
#: A whole card is at least and at most so wide, compared with its height. A covered one is narrower or lower.
_SLENDER, _SQUAT = 0.5, 0.9
#: So much larger than the typical card another one can be, such as the player's beside the dealer's.
_LARGER = 1.3


@dataclass(frozen=True, slots=True, eq=False)
class _Picture:
    """How one rank looked on a card of this table."""

    label: str
    #: Its distance from the left and the upper edge of the card.
    left: int
    top: int
    #: The rank and a rim of one pixel, as it is in the picture made by ``darkness_image``.
    pixels: np.ndarray

    @property
    def wide(self) -> int:
        return self.pixels.shape[1] - 2

    @property
    def high(self) -> int:
        return self.pixels.shape[0] - 2

    @property
    def contrast(self) -> float:
        """How much darker than the paper the ink is, as a share of the paper's brightness."""
        paper = float(self.pixels.max())
        return (paper - float(self.pixels.min())) / paper


@dataclass(frozen=True, slots=True)
class _Print:
    """Where the ranks stand on the cards of this table, and how large they are."""

    #: Their smallest distance from the left and the upper edge of the card.
    left: int
    top: int
    #: The height of the lowest and of the highest one.
    low: int
    high: int
    #: How far to the right and down from the card's corner they reach.
    right: int
    bottom: int

    @property
    def beside_edge(self) -> Rect:
        """Where there is some ink in any case, seen from the card's corner."""
        return Rect(self.left, self.top, max(4, round(0.6 * self.low)), self.high)

    @property
    def down(self) -> int:
        """For how many rows below the upper end of a rank the card's left edge goes on, at least."""
        return math.ceil(_LENGTH * self.low)


@dataclass(frozen=True, slots=True, eq=False)
class Find:
    """The rank of a card in a picture."""

    symbol: Corner
    patch: np.ndarray
    #: How likely it is each of the ranks, in the order of ``FACE_LABELS``.
    chances: np.ndarray
    #: How well it fits what is known about this table. It decides between two finds at one place.
    score: float = 0.0
    #: The next card hides a part of it, and that was filled in for the reading.
    made_whole: bool = False

    @property
    def label(self) -> str:
        return FACE_LABELS[int(self.chances.argmax())]

    @property
    def chance(self) -> float:
        return float(self.chances.max())


@dataclass(slots=True)
class Familiar:
    """What is known about the cards of this table."""

    _pictures: dict[str, list[_Picture]] = field(default_factory=dict)
    #: How high the rank was at each place where a card was read. One that just lies there counts only once.
    _heights: dict[tuple[str, int, int], int] = field(default_factory=dict)
    #: The width and height of a whole card, going by all those in ``_faces``.
    _card: tuple[int, int] = (0, 0)
    #: The width and height of each card that could be seen as a whole.
    _faces: list[tuple[int, int]] = field(default_factory=list)
    _paper: float = 0.0
    _print: _Print | None = None
    #: Where the corners of cards could be, the brightness of the paper and the print with which they were found.
    _corners: tuple[Finds[tuple[int, int]], float, _Print | None] = field(
        default_factory=lambda: (Finds(), 0.0, None)
    )
    #: What was found at which corner last time, and what it looked like there.
    _before: dict[tuple[int, int], tuple[np.ndarray, Find | None]] = field(default_factory=dict)

    # .. learning ..

    def learn(self, dark: np.ndarray, card: Find) -> None:
        """This card has been read beyond doubt."""
        label, box, face = card.label, card.symbol.box, card.symbol.face
        place = (label, box.x // 3, box.y // 3)
        height, width = dark.shape
        if place in self._heights or min(box.x, box.y) < 1 or box.right >= width or box.bottom >= height:
            return
        self._heights[place] = box.h
        if self.plausible(box.h) < 1:
            return
        self._paper = max(self._paper, card.symbol.paper)
        if _SLENDER * face.h <= face.w <= _SQUAT * face.h:
            self._faces.append((face.w, face.h))
            wide, high = zip(*self._faces, strict=True)
            self._card = _largest_usual(wide), _largest_usual(high)
        pixels = dark[box.y - 1 : box.bottom + 1, box.x - 1 : box.right + 1].copy()
        known = self._pictures.setdefault(label, [])
        if any(p.pixels.shape == pixels.shape and _likeness(p.pixels, pixels) >= _SAME for p in known):
            return
        known.insert(0, _Picture(label, box.x - face.x, box.y - face.y, pixels))
        del known[_MOST_PICTURES:]
        everything = [p for some in self._pictures.values() for p in some]
        self._print = _Print(
            left=min(p.left for p in everything),
            top=min(p.top for p in everything),
            low=min(p.high for p in everything),
            high=max(p.high for p in everything),
            right=max(p.left + p.wide for p in everything),
            bottom=max(p.top + p.high for p in everything),
        )
        self._before.clear()

    @property
    def ready(self) -> bool:
        return len(self._heights) >= _LEAST_CARDS and any(d in self._pictures for d in _DIGITS)

    def plausible(self, height: int) -> float:
        """How plausible is it, from 0 to 1, that a rank of this height stands on one of these cards?

        What is much smaller than all the others is a printed word on the table, or only the visible part of a
        rank. What is much larger is a part of something else, too. Other players can have cards of another size.
        It counts as soon as it was seen in two places.
        """
        heights = sorted(self._heights.values())
        known = [a for a, b in pairwise(heights) if b - a <= 1]
        if not known or _LOWEST * known[0] <= height <= _HIGHEST * known[-1]:
            return 1.0
        return height / known[0] if height < known[0] else _USUAL * known[-1] / height

    # .. looking for cards ..

    def overlooked(
        self, frame: np.ndarray, dark: np.ndarray, sheets: Sheets, known: Sequence[Corner], read: Read
    ) -> list[Find]:
        """The cards in a BGR picture that are not among the known ones."""
        if not self.ready or self._print is None:
            return []
        now: dict[tuple[int, int], tuple[np.ndarray, Find | None]] = {}
        wide, high = self._print.right + 3 * self._print.high, self._print.bottom + 2 * self._print.high
        for x, y in self._possible(dark, sheets, self._print):
            if any(_is_explained(x, y, card) for card in known):
                continue
            # Everything that is looked at. While it stays the same, the result does, too.
            here = dark[y - _JUMP : y + high, x - _JUMP : x + wide]
            before = self._before.get((x, y))
            if before is not None and np.array_equal(before[0], here):
                now[x, y] = before
            else:
                now[x, y] = here.copy(), self._look_at(frame, dark, x, y, self._print, known, read)
        self._before = now
        found: list[Find] = []
        for card in sorted((card for _, card in now.values() if card), key=lambda card: -card.score):
            if not any(same_place(card.symbol, other) for other in (*known, *(f.symbol for f in found))):
                found.append(card)
        return found

    def _possible(self, dark: np.ndarray, sheets: Sheets, size: _Print) -> list[tuple[int, int]]:
        """Every place where the corner of a card could be."""
        found, paper, usual = self._corners
        if (paper, usual) != (self._paper, size):
            found = Finds()
            self._corners = found, self._paper, size

        def search(pieces: list[Sheet]) -> Iterator[tuple[Rect, tuple[int, int]]]:
            # An edge of a card is followed beyond the end of its paper.
            end, foot = size.left + 3 * size.beside_edge.w + 6, size.top + size.down + 6
            for place in (piece.place for piece in pieces):
                around = dark[place.y : place.bottom + foot, place.x : place.right + end]
                for x, y in _corners(around, self._paper, size):
                    yield Rect(place.x + x, place.y + y, 1, 1), (place.x + x, place.y + y)

        return sorted(set(found.on(sheets, sheets.all, search)))

    def _look_at(
        self,
        frame: np.ndarray,
        dark: np.ndarray,
        x: int,
        y: int,
        size: _Print,
        known: Sequence[Corner],
        read: Read,
    ) -> Find | None:
        """Which rank stands in the corner of the card at this place, if any?"""
        if not _is_corner(dark, x, y, _moved(size.beside_edge, x, y), self._paper, size.down, _LOOSELY):
            return None
        paper = float(np.quantile(dark[y : y + size.bottom, x : x + size.right], 0.95))
        if _in_the_middle_of_paper(dark, x, y, size, paper):
            return None
        asked: list[tuple[str | None, float, Rect]] = []
        for label, some in self._pictures.items():
            likeness, box = max((_find(dark, x, y, p) for p in some), key=lambda found: found[0])
            if likeness >= _ALIKE:
                asked.append((label, likeness, box))
        asked += [(None, _UNSEEN, box) for box in self._measured(dark, x, y, paper)]
        # A grey line along the edge is no rank.
        contrasts = [p.contrast for some in self._pictures.values() for p in some]
        pale = (1 - _CONTRAST * float(np.median(contrasts))) * paper
        asked = [a for a in asked if _has_ink(dark, a[2], paper, pale)]
        if not asked:
            return None
        patches, chances = read([(box, paper) for _, _, box in asked])
        # Cards do not lie on whole pixels, so a rank can be one higher or lower than those seen before.
        nearly = np.flatnonzero((chances.max(axis=1) >= _CLEAR) & (chances.max(axis=1) < _CLEAR_UNSEEN))
        moved = [_moved(asked[n][2], 0, down) for n in nearly if asked[n][0] is None for down in (-1, 1)]
        if moved:
            asked += [(None, _UNSEEN, box) for box in moved]
            more = read([(box, paper) for box in moved])
            patches, chances = np.concatenate([patches, more[0]]), np.concatenate([chances, more[1]])
        heights = np.array([box.h for _, _, box in asked])
        usual = {p.high for label in _DIGITS for p in self._pictures.get(label, ())}
        odds = np.zeros((len(asked), len(FACE_LABELS)))
        for n, (label, likeness, box) in enumerate(asked):
            if label is not None:
                which = FACE_LABELS.index(label)
                if chances[n, which] >= _CLEAR:
                    odds[n, which] = chances[n, which] * _FACTOR ** (10 * (likeness - 1))
                continue
            for which in np.flatnonzero(chances[n] >= _CLEAR_UNSEEN):
                if box.h not in usual and FACE_LABELS[which] not in _WITH_TAIL:
                    continue
                seen = any(abs(p.high - box.h) <= 1 for p in self._pictures.get(FACE_LABELS[which], ()))
                odds[n, which] = chances[n, which] * _FACTOR ** (10 * ((_ALIKE if seen else _UNSEEN) - 1))
        # The part of a rank can look like another one, such as the upper end of a 9 like a Q.
        odds *= ((heights / heights[odds.any(axis=1)].max(initial=1)) ** _WHOLE)[:, None]
        for n in np.argsort(-odds.max(axis=1), kind="stable")[:_TRIES]:
            box = asked[n][2]
            if odds[n].max() == 0:
                break
            down = _visible(x, box, known)
            if (
                not _is_corner(dark, x, y, box, paper, down)
                or not _stands_free(dark, x, box, paper)
                or starts_a_word(dark, box, _INK * paper)  # a window has straight edges, too
                or not on_white(frame, np.array([[box.x, box.y, box.w, box.h]]), np.array([paper]))[0]
            ):
                odds[n] = 0  # what cannot be a rank is no rival of the next best reading either
                continue
            # What is likely is what was read, unless another rank fits about as well.
            rivals = odds[heights >= 0.87 * box.h].max(axis=0)
            sure = max(float(chances[n, odds[n].argmax()]), asked[n][1])
            wide, high = self._card
            face = Rect(x, y, max(wide, box.right - x + 1), max(high, box.bottom - y + 1))
            corner = Corner(box, face, paper, sure=True, supposed=True)
            return Find(corner, patches[n], rivals / rivals.sum() * sure, float(odds[n].max()))
        return None

    def _measured(self, dark: np.ndarray, x: int, y: int, paper: float) -> set[Rect]:
        """Where a rank that has not been seen in this size could stand in this corner, going by its ink."""
        shapes: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for label in _DIGITS:
            for p in self._pictures.get(label, ()):
                shapes.setdefault((p.top, p.high), set()).add((p.left, p.wide))
        boxes = set()
        for (top, high), places in shapes.items():
            left, wide = min(left for left, _ in places), max(wide for _, wide in places)
            across = dark[y + top : y + top + high, x : x + left + 2 * high + 2]
            columns = (across < _INK * paper).any(axis=0)
            # A broader rank begins farther to the left if they all stand in the middle of a column.
            first = max(1, left - high // 2)
            begin = first + int(columns[first:].argmax())
            if not columns[begin] or begin > max(left for left, _ in places) + _FARTHER * high:
                continue
            if not _begins_at(top, dark[y : y + high, x + begin : x + begin + wide], paper):
                continue
            ends = 1 + np.flatnonzero(columns[begin:-1] & ~columns[begin + 1 :])
            cuts = thin_places(paper - np.minimum(across[:, begin:], paper), max(2, high // 4), 2)
            widths = {*ends[:3].tolist(), *cuts, *(round(share * wide) for share in _WIDTHS)}
            starts = {(begin, w) for w in widths if w <= 2 * high} | places
            below = dark[y + top + high :, x + begin : x + begin + wide][: round(_TAIL * high) + 1]
            blank = np.flatnonzero((below >= _INK * paper).all(axis=1))
            for h in {high, high + int(blank[0])} if len(blank) else {high}:
                boxes |= {Rect(x + left, y + top, wide, h) for left, wide in starts}
        return boxes


def _largest_usual(sizes: Sequence[int]) -> int:
    """The largest of these sizes that is not far above the typical one.

    A card can look much larger than it is: its white paper goes on into the white of a window that lies on it.
    """
    typical = median_low(sizes)
    return max(size for size in sizes if size <= _LARGER * typical)


def _corners(dark: np.ndarray, paper: float, size: _Print) -> list[tuple[int, int]]:
    """The first pixel of paper in each place that could be the upper left corner of a card."""
    left, top, across, down = size.left, size.top, size.beside_edge.w, size.down
    height, width = dark.shape
    rim, end = _JUMP + 1, left + 3 * across + 6
    last = height - top - down - 6
    if last <= rim or width <= end + rim:
        return []
    # Both edges must go on: the left one beside the rank and below it, the upper one above it or, if the rank
    # reaches up to it, beside it.
    beside, above = _edges(dark, paper)
    rows = cv2.boxFilter(beside, cv2.CV_16S, (1, down), anchor=(0, 0), normalize=False)
    columns = cv2.boxFilter(above, cv2.CV_16S, (across, 1), anchor=(0, 0), normalize=False)
    good = np.zeros((height, width), bool)
    starts = [left, left + across, left + 2 * across]
    upper = np.maximum.reduce([columns[rim:last, rim + n : width - end + n] for n in starts])
    good[rim:last, rim : width - end] = (upper >= _LOOSELY * _THERE_ABOVE * across) & (
        rows[rim + top : last + top, rim : width - end] >= _LOOSELY * _STRAIGHT * down
    )
    # An edge is found in several rows and columns side by side. The outer ones are enough.
    good[1:-1, 1:-1] &= ~(good[1:-1, :-2] & good[1:-1, 2:]) & ~(good[:-2, 1:-1] & good[2:, 1:-1])
    y, x = np.nonzero(good)
    if len(x) == 0:
        return []
    # Exactly: where the brightness of the paper is reached after the edge. Some rows and columns have ink there.
    steps = np.arange(-_JUMP, _JUMP + 2)
    place = (y[:, None] + top + np.arange(down))[:, :, None], (x[:, None] + steps)[:, None, :]
    x = x + steps[_first_paper(_bright(dark[place], axis=1), paper)]
    start = np.array(starts)[np.stack([columns[y, x + n] for n in starts]).argmax(axis=0)]
    place = (y[:, None] + steps)[:, :, None], ((x + start)[:, None] + np.arange(across))[:, None, :]
    y = y + steps[_first_paper(_bright(dark[place], axis=2), paper)]
    places = sorted(set(zip(x.tolist(), y.tolist(), strict=True)))
    return [(x, y) for x, y in places if min(x, y) >= _JUMP]


def _edges(dark: np.ndarray, paper: float) -> tuple[np.ndarray, np.ndarray]:
    """Where paper begins, seen from the left, and seen from above.

    At such a place, or one pixel further, it is brighter than somewhere in the few pixels before.
    """
    found = []
    for turned in (False, True):
        before, here = ((_JUMP, 1), (2, 1)) if turned else ((1, _JUMP), (1, 2))
        last = (0, _JUMP - 1) if turned else (_JUMP - 1, 0)
        darkest = cv2.erode(dark, np.ones(before, np.uint8), anchor=last)
        shifted = np.zeros_like(darkest)
        if turned:
            shifted[1:] = darkest[:-1]
        else:
            shifted[:, 1:] = darkest[:, :-1]
        brightest = cv2.dilate(dark, np.ones(here, np.uint8), anchor=(0, 0))
        edge = cv2.subtract(brightest, shifted) >= round(_EDGE * paper)
        found.append((edge & (brightest >= round(_PALE * paper))).astype(np.uint8))
    return found[0], found[1]


def _first_paper(brightness: np.ndarray, paper: float) -> np.ndarray:
    """In each row the first place after the edge where it does not get any brighter."""
    darkest = brightness[:, : _JUMP + 1].argmin(axis=1)[:, None]
    here, after = brightness[:, :-1], brightness[:, 1:]
    brighter = here >= np.take_along_axis(brightness, darkest, axis=1) + _EDGE * paper
    behind = np.arange(here.shape[1]) > darkest
    return (behind & brighter & (here >= (1 - _EDGE) * after)).argmax(axis=1)


def _bright(brightness: np.ndarray, axis: int) -> np.ndarray:
    """What three quarters of the values along one axis are darker than."""
    place = round(0.75 * (brightness.shape[axis] - 1))
    return np.take(np.partition(brightness, place, axis=axis), place, axis=axis).astype(float)


def _is_corner(
    dark: np.ndarray, x: int, y: int, box: Rect, paper: float, down: int, slack: float = 1.0
) -> bool:
    """Are the card's edges straight, the left one for so many rows from the rank's upper end on, and the other one?

    The edge of a chip or of a round badge is not straight, and next to a "1" it is not long enough. The rank may
    reach up to the edges.
    """
    left = _Edge(dark[box.y : box.y + down, x - _JUMP : x + 2], paper)
    reaches = left.inked & (np.arange(len(left.inked)) < box.h)
    # The suit below the rank may do so, too. But where a chip or a badge becomes narrower there is no edge.
    alike = left.alike | (left.inked & left.there)
    if min((left.there | reaches).mean(), (alike | reaches).mean()) < slack * _STRAIGHT:
        return False
    columns = dark[y - _JUMP : y + 2, box.x : box.right + box.w].T
    above = _Edge(columns[: box.w], paper)
    if above.there.mean() >= slack * _THERE_ABOVE and above.alike.mean() >= slack * _STRAIGHT_ABOVE:
        return True
    # Under a rank that reaches up to it the edge cannot be seen. Then it must go on beside it.
    if len(columns) < 2 * box.w:
        return False
    around = _Edge(columns, paper)
    good = around.there & around.alike
    return min((good | around.inked)[: box.w].mean(), good[box.w :].mean()) >= slack * _THERE_ABOVE


def _in_the_middle_of_paper(dark: np.ndarray, x: int, y: int, size: _Print, paper: float) -> bool:
    """Is there no corner of a card here, because the paper goes on upwards?

    Below every letter paper begins, seen from above. But there the card's margin beside the letter is blank from
    that place on upwards. Around the corner of a card something shows: the table, or the line or shadow on the
    card that it lies on. With a round corner it shows further down, but above the lower end of a rank.
    """
    margin = dark[max(0, y - _JUMP) : y + size.top + size.low, x + 1 : x + size.left - 1]
    return margin.size > 0 and bool((margin >= (1 - _EDGE) * paper).all())


class _Edge:
    """What each row across an edge looks like. It holds the last pixels before the edge and the first two behind it."""

    def __init__(self, rows: np.ndarray, paper: float) -> None:
        rows = rows.astype(np.int16)
        ink = rows[:, _JUMP + 1] < _INK * paper
        usual = np.median(rows if ink.all() else rows[~ink], axis=0)
        same = np.abs(rows - usual) <= _VARIES * paper
        #: In which rows is there an edge at all?
        self.there = rows[:, _JUMP] - rows[:, :_JUMP].min(axis=1) >= _EDGE * paper
        #: In which ones do the pixels on both sides look as usual?
        self.alike = same[:, _JUMP - 1] & same[:, _JUMP]
        #: In which ones does the edge go on, but with ink right behind it?
        self.inked = same[:, _JUMP - 2] & ink


def _visible(x: int, box: Rect, others: Sequence[Corner]) -> int:
    """For how many rows from the rank's upper end on should the card's left edge be there?"""
    down, least = math.ceil(_LENGTH * box.h), math.ceil(_LEAST_LENGTH * box.h)
    covered = [f.y - box.y - 2 for f in (o.face for o in others) if f.x <= x + 4 and f.right > x]
    return min((n for n in covered if least <= n < down), default=down)


def _moved(box: Rect, x: int, y: int) -> Rect:
    return Rect(box.x + x, box.y + y, box.w, box.h)


def _stands_free(dark: np.ndarray, x: int, box: Rect, paper: float) -> bool:
    """Is there paper right behind the card's left edge, and also below the rank or to the right of it?

    On a pale table the end of a shadow can look like an edge, but then there is no paper behind it. A suit may
    touch the rank, or the next card cover it. The pattern on the back of a card goes on in both directions.
    """
    behind = dark[box.y : box.bottom, x + 1 : min(x + 3, box.x - 1)]
    if behind.size and (behind >= _PAPER * paper).mean() < _BLANK:
        return False
    below = dark[box.bottom : box.bottom + 2, box.x : box.right]
    beside = dark[box.y : box.bottom, box.right : box.right + 2]
    return bool(max((below >= _PAPER * paper).mean(), (beside >= _PAPER * paper).mean()) >= _FREE)


def _has_ink(dark: np.ndarray, box: Rect, paper: float, pale: float) -> bool:
    """Is there ink that is not pale, and some in most of the rows? The edge of another card is only a line."""
    darkest = dark[box.y : box.bottom, box.x : box.right].min(axis=1)
    return bool(darkest.min() <= pale and (darkest < _INK * paper).mean() >= _INKED)


def _begins_at(top: int, below_edge: np.ndarray, paper: float) -> bool:
    """Is the first ink under the upper edge about so many rows away from it?"""
    ink = (below_edge < _INK * paper).any(axis=1)
    return bool(ink.any()) and abs(int(ink.argmax()) - top) <= 1


def _find(dark: np.ndarray, x: int, y: int, picture: _Picture) -> tuple[float, Rect]:
    """Where in the corner at this place is what is most like this picture, and how much alike are they?"""
    high, wide = picture.pixels.shape
    left, top = x + picture.left - 2, y + picture.top - 2  # one pixel for the rim and one for a shift
    around = dark[max(0, top) : top + high + 2, max(0, left) : left + wide + 2]
    if around.shape != (high + 2, wide + 2):
        return 0.0, Rect(x, y, 1, 1)
    likeness = cv2.matchTemplate(around, picture.pixels, cv2.TM_CCOEFF_NORMED)
    row, column = np.unravel_index(int(likeness.argmax()), likeness.shape)
    box = Rect(left + int(column) + 1, top + int(row) + 1, wide - 2, high - 2)
    return float(likeness[row, column]), box


def _likeness(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


def _is_explained(x: int, y: int, card: Corner) -> bool:
    """Is this the corner of that card, or a place within its rank?"""
    face, box = card.face, card.box
    same = abs(x - face.x) <= 4 and abs(y - face.y) <= 4
    return same or (face.x <= x < box.right and face.y <= y < box.bottom)


def same_place(a: Corner, b: Corner) -> bool:
    """Two finds that cannot be the ranks of two different cards."""
    touch = (
        a.box.x < b.box.right and b.box.x < a.box.right and a.box.y < b.box.bottom and b.box.y < a.box.bottom
    )
    return touch or (abs(a.face.x - b.face.x) <= 4 and abs(a.face.y - b.face.y) <= 4)
