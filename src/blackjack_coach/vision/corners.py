"""Decides which symbols are the ranks of playing cards.

A card has its rank in the upper left corner. But pips, court pictures, upside-down indices, digits on chips
and text on white panels are symbols on paper, too. So this module looks at the paper itself. From each symbol
it walks to the left, up, down and right until the paper ends:

* the edge on the left and the edge above must be near and straight: this is a card's own top left corner;
* the paper must go on for a good while below, or there is a suit under the symbol: a badge or a chip ends right
  under its digit;
* the symbol must not be the first letter of a line of text.

An upside-down index at the bottom right fails the first test, a pip fails it too. In a cascade, where each
card hides all but a strip of the card before it, the paper below is short; such a strip is marked as not sure,
and ``recogniser`` accepts it when the card that covers it has been accepted itself.

All walks are done for all symbols at once with numpy, which takes a few milliseconds per picture.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..interfaces import Rect
from .symbols import MIN_PAPER, WIDEST_SYMBOL, Symbols, symbols_on_paper, thin_places

#: Lower than this, the visible part of a card needs its suit or a neighbour to be taken for one. The second
#: limit is for a rank that clearly stands at the left end of a broad piece, the third for narrow pieces: no card is
#: so small, but a chip can seem to be so high, together with a badge that covers its lower part.
_LEAST_CARD, _LOW_CARD, _NARROW_CARD = 36, 26, 50
#: From this height on, in pixels, a rank may have a suit that is as broad as the card.
_JUMBO = 14
#: The paper of a card is nearly white. The darkest colour channel may be this much darker than the brightest.
_WHITE = 1.5
#: No card goes on for so many times the height of its number, unless its lower end cannot be told from the table.
#: Then its left edge, at least, must be seen to go on below the number.
_ENDLESS = 16

#: The paper ends where the brightness changes by this share within ``_JUMP`` pixels. Between two cards of the
#: same colour without a border there is only a trace of a shadow. It is looked for if nothing else helps.
_EDGE, _FAINT_EDGE = 0.045, 0.02
_JUMP = 3
#: How far walks go: up and left to a near edge, down and right along the card. ``FAR`` stands for no end. In a high
#: picture cards can be larger, so that the last one is at least this share of its height.
_SHORT_REACH, _NEAR_REACH, _FAR_REACH, FAR = 40, 160, 260, 10_000
_FAR_SHARE = 0.36

#: Widest blurred rim of a symbol, in pixels.
_HALO = 3
#: Number of rows or columns in which an edge is checked for holes.
_EDGE_SAMPLES = 20
_TENTHS = np.linspace(0, 1, 10)
#: Places all over a symbol, as shares of its width and height.
_GRID = np.stack(np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 9))).reshape(2, -1)


@dataclass(frozen=True, slots=True)
class Corner:
    """A symbol in the top left corner of a card."""

    box: Rect
    #: The visible part of the card it is printed on, as far as the edges can be followed.
    face: Rect
    #: Brightness of the paper around it.
    paper: float
    #: False when so little of the card is visible below it that something else must vouch for it.
    sure: bool
    #: What could be the suit to the right of it.
    beside: Rect | None = None
    #: It is only sure because there is more paper on its right than on its left.
    leaning: bool = False
    #: How much of the card can be seen was not looked at: the face is that of a whole one.
    supposed: bool = False

    @property
    def endless(self) -> bool:
        """No end of the paper was found on the right. A table can be so pale that it passes for paper itself."""
        return self.face.w >= FAR

    def moved(self, x: int, y: int) -> Corner:
        """The same corner so many pixels farther to the right and down."""
        box, face = (Rect(part.x + x, part.y + y, part.w, part.h) for part in (self.box, self.face))
        suit = self.beside
        suit = suit and Rect(suit.x + x, suit.y + y, suit.w, suit.h)
        return replace(self, box=box, face=face, beside=suit)


def find_corners(
    frame: np.ndarray,
    dark: np.ndarray,
    like_ranks: Callable[[list[tuple[Rect, float]]], np.ndarray] | None = None,
    height: int | None = None,
) -> list[Corner]:
    """Everything that could be the rank of a card in a BGR picture; ``dark`` is its ``darkness_image``.

    ``like_ranks`` tells which of some symbols, given with the brightness of their paper, look like a rank. It
    only saves time. If this is only a part of a picture, ``height`` is that of the whole one.
    """
    symbols, canvas = symbols_on_paper(dark), _Canvas(dark, height=height)
    paper = canvas.paper_level(symbols.boxes)
    possible = ~symbols.centred & (paper >= MIN_PAPER) & on_white(frame, symbols.boxes, paper)
    corners = _corners_in(canvas, symbols, possible, paper)
    # The edge of a cream card on a pale grey table shows in a single colour channel only, that of a white card on
    # another one hardly at all. To look for them takes time and could find edges where there are none, so it is
    # done only for symbols that have what looks like their suit.
    left_over = possible & ~symbols.solid
    left_over[left_over] = _has_suit_near(symbols.boxes[left_over], symbols[symbols.solid])
    for turn, (channel, edge) in enumerate(((0, _EDGE), (1, _EDGE), (2, _EDGE), (None, _FAINT_EDGE))):
        for n in np.flatnonzero(left_over):
            box = Rect(*symbols.boxes[n].tolist())
            left_over[n] = not any(_overlap(box, corner.box) for corner in corners)
            if turn == 0 and left_over[n] and like_ranks is not None:
                shapes = [box, *_parts(dark, symbols.boxes[n], paper[n])]
                left_over[n] = like_ranks([(shape, float(paper[n])) for shape in shapes]).any()
        if not left_over.any():
            break
        picture = dark if channel is None else cv2.extractChannel(frame, channel)
        corners += _corners_in(_Canvas(picture, edge, height), symbols, left_over, paper)
    return corners


def paper_around(dark: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Brightness of the paper around each symbol, as ``find_corners`` gives it."""
    return _Canvas(dark).paper_level(boxes)


def _corners_in(
    canvas: _Canvas, symbols: Symbols, possible: np.ndarray, darkness: np.ndarray
) -> list[Corner]:
    """The possible ranks that stand in the corner of a card, judged by the edges in one picture."""
    chosen = np.flatnonzero(possible)
    boxes = symbols.boxes[chosen]
    paper = canvas.paper_level(boxes)
    left_gap, top_gap, corner, faint = _corner(canvas, boxes, paper, symbols)
    chosen, boxes, paper, left_gap, top_gap, faint = (
        v[corner] for v in (chosen, boxes, paper, left_gap, top_gap, faint)
    )
    if len(boxes) == 0:
        return []
    x, y, w, h = boxes.T

    # The strip above the symbol runs along the top of the card and tells how wide its visible part is. If it
    # ends above the symbol, that was no edge but other ink, such as the big corner index of a small card.
    # A strip of only a few pixels says nothing.
    right = _strip_above(canvas, boxes, paper, top_gap)
    has_strip = (right >= 0.75 * w) | (top_gap <= 3)
    beside = canvas.walk(
        (x + w)[:, None],
        _whole(y[:, None] + h[:, None] * np.array([0.1, 0.5, 0.8])),
        (1, 0),
        paper,
        reach=canvas.far,
        halo=_HALO,
    ).max(axis=1)
    right = np.maximum(right, w + beside)

    # The strip of paper between the left edge and the symbol runs along the whole side of the card. Upwards
    # it must end where the paper above the symbol ends; otherwise that was a printed suit, not the edge.
    middle = np.maximum(1.0, left_gap / 2)
    columns = _whole(x[:, None] - middle[:, None] * np.array([0.8, 1.0, 1.25]))
    centre = (y + h // 2)[:, None]
    up = np.median(canvas.walk(columns, centre, (0, -1), paper), axis=1) - h // 2

    good = ((up <= top_gap + 3) | faint) & has_strip & ~_starts_a_line(boxes, x + right, symbols.boxes)
    chosen, boxes, paper, left_gap, top_gap, right = (
        v[good] for v in (chosen, boxes, paper, left_gap, top_gap, right)
    )
    if len(boxes) == 0:
        return []

    above, below, farthest_above = _paper_above_and_below(canvas, boxes, paper, left_gap, right)
    passes = (farthest_above > top_gap + 3) | _margin_goes_on(canvas, boxes, paper, left_gap, top_gap)
    good = ~(passes & _suit_ends_at(boxes, boxes[:, 1] - top_gap, symbols))
    chosen, boxes, paper, left_gap, top_gap, right, above, below = (
        v[good] for v in (chosen, boxes, paper, left_gap, top_gap, right, above, below)
    )
    suit_below = _has_suit_below(canvas, boxes, paper, symbols)
    good = np.flatnonzero(suit_below | ~_in_a_number(boxes, right, symbols))
    chosen, boxes, paper, left_gap, top_gap, right, above, below, suit_below = (
        v[good] for v in (chosen, boxes, paper, left_gap, top_gap, right, above, below, suit_below)
    )
    beside = _suit_beside(boxes, right, symbols)
    # Between two white cards the edge can be too faint for that.
    above = np.minimum(above, 2 * top_gap + 2)
    edge_goes_on = _left_edge_goes_on(canvas, boxes, paper, left_gap, below)
    for n in np.flatnonzero(~suit_below & (boxes[:, 3] >= _JUMBO)):
        suit_below[n] = _broad_suit_below(canvas.picture, boxes[n], paper[n], left_gap[n])
    foot = _foot_below(boxes, symbols)
    out = []
    for n, box in _wholes_and_parts(canvas.picture, boxes, paper, right, suit_below, symbols):
        left, top = int(left_gap[n]), int(top_gap[n])
        x0, y0, _, high = boxes[n].tolist()
        face = Rect(x0 - left, y0 - top, int(left + right[n]), int(top + high + below[n]))
        # In a badge the digit stands in the middle, on a card near the top. A chip is round.
        under = face.bottom - box.bottom - foot[n]
        far = under >= max(1.0 * box.h, 1.5 * above[n]) and face.h >= 2.1 * box.h
        fairly_far = under >= max(0.33 * box.h, 1.7 * above[n] + 2) and edge_goes_on[n]
        aside = face.right - box.right >= 2 * left + 0.5 * box.h
        large = face.h >= (_NARROW_CARD if face.w < _LEAST_CARD else _LOW_CARD if aside else _LEAST_CARD)
        # Something that lies on a printed line, and taller letters beside, can wall in a stretch of the table.
        walled_in = not (suit_below[n] or edge_goes_on[n]) and face.h >= _ENDLESS * box.h
        sure = suit_below[n] or (large and (far or fairly_far) and not walled_in)
        # In a chip the digit is in the middle, too. The gaps in small white letters can look like digits.
        leaning = face.right - box.right >= left + max(2, 0.2 * box.h) and (box.h >= 9 or face.h >= 17)
        leaning = (
            not (sure or walled_in) and leaning and _something_below(canvas.picture, box, paper[n], left)
        )
        paper_there = float(darkness[chosen[n]])
        out.append(Corner(box, face, paper_there, bool(sure or leaning), beside[n], bool(leaning)))
    return out


def on_white(frame: np.ndarray, boxes: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Is the paper around each symbol more or less white? The inside of golden letters is not."""
    if len(boxes) == 0:
        return np.zeros(0, bool)
    xs, ys = _rim(boxes)
    height, width = frame.shape[:2]
    pixels = frame[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)].astype(np.int16)
    darkest, brightest = pixels.min(axis=2), pixels.max(axis=2)
    on_paper = np.abs(darkest - paper[:, None]) <= 0.15 * paper[:, None]
    return ~on_paper.any(axis=1) | (_medians(brightest, on_paper) <= _WHITE * paper)


def _rim(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Places all around each symbol, one or two pixels away from it."""
    x, y, w, h = (v[:, None] for v in boxes.T)
    steps = np.linspace(0, 1, 7)
    along, across = x + _whole(steps * (w - 1)), y + _whole(steps * (h - 1))
    ones = np.ones(7, int)
    xs = np.concatenate([along, along, (x - 2) * ones, (x + w + 1) * ones], axis=1)
    ys = np.concatenate([(y - 2) * ones, (y + h + 1) * ones, across, across], axis=1)
    return xs, ys


def _medians(values: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """The median of the chosen values in each row, and 0 for a row without any."""
    rows, count = np.arange(len(values)), chosen.sum(axis=1)
    ordered = np.sort(np.where(chosen, values, np.inf), axis=1)
    lower, upper = np.maximum(count - 1, 0) // 2, np.minimum(count // 2, values.shape[1] - 1)
    return np.where(count > 0, (ordered[rows, lower] + ordered[rows, upper]) / 2, 0)


def _overlap(a: Rect, b: Rect) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


# --------------------------------------------------------------------------------------------------
# Walks over the paper
# --------------------------------------------------------------------------------------------------


class _Canvas:
    """The picture with a wide black rim, so that walks may run over its border without any special care."""

    def __init__(self, picture: np.ndarray, edge: float = _EDGE, height: int | None = None) -> None:
        self.picture = picture
        self._edge = edge
        self.far = max(_FAR_REACH, round(_FAR_SHARE * (height or picture.shape[0])))
        rim = self.far + 4
        padded = cv2.copyMakeBorder(picture, rim, rim, rim, rim, cv2.BORDER_CONSTANT, value=0)
        self._pixels = padded.ravel()
        self._stride = padded.shape[1]
        self._origin = rim * self._stride + rim

    def paper_level(self, boxes: np.ndarray) -> np.ndarray:
        """Typical brightness of the paper around each symbol.

        On a small card the rim of a rank can lie almost entirely on the edges around it. But the gaps in the rank
        show the same paper.
        """
        rim = _quantiles(self._pixels[self._place(*_rim(boxes))], 0.8)
        x, y, w, h = (v[:, None] for v in boxes.T)
        across, down = x + _whole(_GRID[0] * (w - 1)), y + _whole(_GRID[1] * (h - 1))
        return np.maximum(rim, _quantiles(self._pixels[self._place(across, down)], 0.9))

    def brightness(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._pixels[self._place(x, y)].astype(np.int16)

    def is_paper(self, x: np.ndarray, y: np.ndarray, paper: np.ndarray, slack: float = 0.1) -> np.ndarray:
        """Does each pixel have the brightness of the paper that belongs to its row?"""
        return np.abs(self.brightness(x, y) - paper[:, None]) <= slack * paper[:, None]

    def left(self, x: np.ndarray, rows: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """From just left of each symbol to the paper's end, in several rows per symbol."""
        return self.walk(x[:, None] - 1, _whole(rows), (-1, 0), paper, halo=_HALO)

    def up(self, columns: np.ndarray, y: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """From just above each symbol to the paper's end, in several columns per symbol."""
        return self.walk(_whole(columns), y[:, None] - 1, (0, -1), paper, halo=_HALO)

    def walk(
        self,
        x: np.ndarray,
        y: np.ndarray,
        direction: tuple[int, int],
        paper: np.ndarray,
        *,
        reach: int | None = None,
        calm: float = 1.0,
        halo: int = 0,
    ) -> np.ndarray:
        """Steps from each start in one direction until the paper ends, which is where the brightness jumps.

        Usually it gets darker there. A dimmed card on a white page ends where it gets brighter. Compared is
        with the brightness a few pixels before, so that a soft shadow on the card is not taken for its edge.
        With a larger value for ``calm`` it takes a sharper edge.
        A walk that starts at a symbol first has to leave its blurred rim, which may be up to ``halo`` pixels
        wide.
        """
        start = self._place(x, y)
        found = self._steps_to_jump(start, direction, paper, _SHORT_REACH, calm * self._edge, halo)
        # Most walks are over by now. Only the others are worth a longer look.
        n = np.flatnonzero((found == FAR).any(axis=1))
        if len(n):
            found[n] = self._steps_to_jump(
                start[n], direction, paper[n], reach or _NEAR_REACH, calm * self._edge, halo
            )
        return found

    def _steps_to_jump(
        self,
        start: np.ndarray,
        direction: tuple[int, int],
        paper: np.ndarray,
        reach: int,
        drop: float,
        halo: int,
    ) -> np.ndarray:
        steps = np.arange(reach)
        start = start[..., None]
        seen = self._pixels[start + steps * (direction[0] + direction[1] * self._stride)].astype(np.int16)
        before = np.empty_like(seen)
        before[..., _JUMP:] = seen[..., :-_JUMP]
        before[..., :_JUMP] = seen[..., :1]
        if halo:
            # The rim ends where it stops getting brighter.
            out = (seen[..., 1 : halo + 2] <= seen[..., : halo + 1] + 1).argmax(axis=-1)[..., None]
            first = np.take_along_axis(seen, out, axis=-1)
            near = halo + _JUMP + 1
            before[..., :near] = np.where(steps[:near] - _JUMP < out, first, before[..., :near])
            seen[..., :halo] = np.where(steps[:halo] < out, first, seen[..., :halo])
        level = paper[:, None, None]
        ended = np.abs(seen - before) > (drop * level).astype(np.int16)
        # Not paper any more: more than 30% darker or lighter.
        ended |= (seen < np.ceil(0.7 * level).astype(np.int16)) | (seen > (1.3 * level).astype(np.int16))
        first = ended.argmax(axis=-1)
        return np.where(np.take_along_axis(ended, first[..., None], axis=-1)[..., 0], first, FAR)

    def _place(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._origin + y * self._stride + x


def _whole(values: np.ndarray) -> np.ndarray:
    return np.rint(values).astype(int)


def _quantiles(values: np.ndarray, share: float) -> np.ndarray:
    """The value in each row that this share of the others lies below. ``np.percentile`` takes much longer."""
    place = share * (values.shape[1] - 1)
    lower, upper = math.floor(place), math.ceil(place)
    ordered = np.partition(values, (lower, upper), axis=1)
    below, above = ordered[:, lower].astype(float), ordered[:, upper].astype(float)
    return below + (place - lower) * (above - below)


# --------------------------------------------------------------------------------------------------
# Is it the top left corner of a card?
# --------------------------------------------------------------------------------------------------


def _corner(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, symbols: Symbols
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Distance to the paper's end on the left and above, whether that looks like a card's corner, and whether
    the upper edge is too faint to be seen left of the symbol."""
    x, y, w, h = boxes.T
    near = 1.5 * h + 2
    good = paper >= MIN_PAPER

    # Left edge: the same distance in most rows. The rows reach below the symbol, not above it, because a
    # rounded corner bends the edge there.
    shares = np.array([0.15, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1])
    left = canvas.left(x, y[:, None] + shares * (h[:, None] - 1), paper)
    left_gap = np.median(left, axis=1)
    slack = np.maximum(1, 0.07 * h)[:, None]
    good &= (np.abs(left - left_gap[:, None]) <= slack).sum(axis=1) >= 5
    good &= (left_gap <= near) & (left_gap >= 1)

    # Top edge: the same distance along most of the symbol's width, again leaning away from the corner.
    n = np.flatnonzero(good)  # each step only for those that are left
    shares = np.array([0.1, 0.35, 0.6, 0.85, 1.1])
    above = canvas.up(x[n, None] + shares * (w[n, None] - 1), y[n], paper[n])
    # In a tight fan the next card or its shadow may hang over the right part.
    free = above[:, :2].max(axis=1)
    covered = (np.abs(above[:, 0] - above[:, 1]) <= 1) & (above[:, 2:].max(axis=1) <= free + 2)
    top_gap = np.zeros(len(boxes))
    top_gap[n] = np.where(covered, free, np.median(above, axis=1))
    good[n] = covered | ((np.abs(above - top_gap[n, None]) <= 2).sum(axis=1) >= 3)
    good &= top_gap <= near  # a rank may touch the upper edge

    n = np.flatnonzero(good)
    faint = np.zeros(len(boxes), bool)
    top_gap[n], good[n], faint[n] = _without_holes(
        canvas, boxes[n], paper[n], left_gap[n], top_gap[n], symbols.boxes
    )
    return left_gap, top_gap, good, faint


def _strip_above(canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, top_gap: np.ndarray) -> np.ndarray:
    """How far the paper between each symbol and the edge above it goes on to the right, from the symbol's left
    side on. The walk starts some way in, because of rounded corners."""
    x, y, w, _ = (v[:, None] for v in boxes.T)
    lines = _whole(y - np.maximum(1.0, top_gap)[:, None] * np.array([0.3, 0.5, 0.75, 1.0]))
    return canvas.walk(x + w // 4, lines, (1, 0), paper, reach=canvas.far).max(axis=1) + boxes[:, 2] // 4


def _without_holes(
    canvas: _Canvas,
    boxes: np.ndarray,
    paper: np.ndarray,
    left_gap: np.ndarray,
    top_gap: np.ndarray,
    others: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distance to the upper edge, corrected where that cannot be seen, whether both edges are whole, and
    whether the upper one is faint at the corner.

    Other ink beside the symbol, such as the previous letter of a word, a pip or the frame of a court picture,
    can look like an edge in a few rows. But then the paper goes on above or below it.
    """
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top = left_gap[:, None], top_gap[:, None]
    steps = np.linspace(0, 1, _EDGE_SAMPLES)
    heights = y - top + 1 + steps * (1.1 * h + top - 1)
    rows = canvas.left(boxes[:, 0], heights, paper)
    # Not checked is the outer half of the margin, where a rounded corner may show the card below. On the right
    # the next card may begin, and it may reach higher up. (A strip of only a few pixels says nothing.)
    strip = np.where(top_gap <= 3, FAR, _strip_above(canvas, boxes, paper, top_gap))[:, None]
    wide = np.clip(strip, 0.75 * w, 1.1 * w)
    columns = canvas.up(x - left / 2 + steps * (wide + left / 2), boxes[:, 1], paper)
    open_rows, open_columns = rows > left + 3, columns > top + 3
    # A soft shadow may be too faint to be seen right at the corner.
    faint = open_columns[:, :2].all(axis=1) & (open_columns.sum(axis=1) == 2)
    top_whole = (open_columns.sum(axis=1) <= 1) | faint
    good = top_whole & (open_rows.sum(axis=1) <= 1)

    # The first rows may lie above a round corner. After them the edge comes from the right, in a bow. If the
    # symbol stands close to the corner, the first columns lie outside of the card, too.
    start = open_rows.argmin(axis=1)
    every = np.arange(len(boxes))
    after_start = np.minimum(start[:, None] + np.arange(3), _EDGE_SAMPLES - 1)
    # How far from the side is a corner of the largest usual radius still round at that height?
    radius = 0.9 * boxes[:, 3]
    straight = np.maximum(0, radius - (heights[every, start] - (boxes[:, 1] - top_gap)))
    outside = radius - np.sqrt(radius**2 - straight**2)
    bow = (
        (start >= 1)
        & (start <= 0.4 * _EDGE_SAMPLES)
        & (open_rows.sum(axis=1) == start)
        & (rows[every[:, None], after_start].min(axis=1) <= 0.7 * left_gap)
        & (outside >= 0.4 * left_gap)
    )
    first = open_columns.argmin(axis=1)
    top_after_bow = (first <= 0.3 * _EDGE_SAMPLES) & (open_columns.sum(axis=1) == first)
    good |= bow & (top_whole | top_after_bow)
    # Without a border the edge vanishes where it crosses white parts of the card below.
    ends = np.abs(columns[:, [0, 1, 2, -3, -2, -1]] - top) <= 1
    good |= ends.all(axis=1) & (open_columns.sum(axis=1) <= 0.3 * _EDGE_SAMPLES) & ~open_rows.any(axis=1)
    # Where a white card lies on a white card, its upper edge can be invisible except for that bow.
    height = boxes[:, 1] - heights[every, start]
    hidden = bow & ~top_whole & (columns[:, :2] <= height[:, None] + 2).all(axis=1)
    n = np.flatnonzero(good | hidden)
    good[n] = ~_edge_is_ink(others, boxes[n], left_gap[n], heights[n], rows[n])
    return np.where(hidden, height, top_gap), good, faint


def _edge_is_ink(
    others: np.ndarray, boxes: np.ndarray, left_gap: np.ndarray, heights: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Is what looks like a left edge nothing but other symbols? Some cards have an index in both upper corners.

    In a tight fan the symbols of the card below end there, too, cut off by the edge. But an edge is straight.
    """
    ends_there = np.abs(others[:, 0] + others[:, 2] - (boxes[:, 0] - left_gap)[:, None]) <= 2
    ends_there &= others[:, 3] <= 2 * boxes[:, 3, None]
    is_ink = np.zeros(len(boxes), bool)
    for n in np.flatnonzero(ends_there.any(axis=1)):
        top, height = others[ends_there[n], 1], others[ends_there[n], 3]
        behind = (heights[n][:, None] >= top - 3) & (heights[n][:, None] <= top + height + 2)
        clear_of_corner = rows[n, _EDGE_SAMPLES // 3 : -2]  # the last ones may start in a broad suit below
        near = clear_of_corner[clear_of_corner <= left_gap[n] + 3]
        is_ink[n] = np.count_nonzero(~behind.any(axis=1)) < 3 and np.ptp(near) > 1
    return is_ink


def _paper_above_and_below(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, left_gap: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far the visible part of the card reaches above and below each symbol, and how far above in the few
    columns where it reaches farthest.

    Ten columns are looked at. Above, the typical one counts. Below, it is the longest: the others may run into
    a broad suit under the rank, a pip or a badge that lies on the card. There, another column right at the far
    end is the last one to be covered. Columns beside the symbol start at half its height, for next to the lower
    end of a digit in a round badge one may already be outside of the badge. Columns that begin with something
    dark right under the symbol count only if there are no others: it may be the symbol's own blurred rim, but
    also the outline of a badge that covers the lower end of a chip.
    """
    x, y, w, h = (v[:, None] for v in boxes.T)
    first, last = x - 0.7 * left_gap[:, None], x + w + 0.7 * (right[:, None] - w)
    columns = _whole(first + np.maximum(last - first, 0) * _TENTHS)

    def lengths(columns: np.ndarray, start: np.ndarray, step: int, calm: float) -> np.ndarray:
        """-1 for columns that do not begin on paper."""
        rows = np.where(_beside(columns, x, w), y + h // 2, start)
        length = canvas.walk(columns, rows, (0, step), paper, reach=canvas.far, calm=calm, halo=_HALO)
        # Without an end it is a white page, unless the cards are very large.
        without_end = np.where(h >= 0.115 * canvas.far, canvas.far, 0)
        length = np.where(length == FAR, without_end, length) - np.abs(rows - start)
        begins_on_paper = canvas.is_paper(columns, rows + 2 * step, paper)
        return np.where(begins_on_paper, np.maximum(length, 0), -1)

    above = lengths(columns, y - 1, -1, 1.0).clip(0)
    typical = _medians(above, above > 0)
    columns = np.concatenate([columns, np.maximum(x + _whole(right)[:, None] - 4, columns[:, -1:])], axis=1)
    # A soft shadow, such as the next card throws, is not the end yet. A white line as narrow as the outline of
    # a mouse pointer is no paper.
    below = np.minimum(lengths(columns, y + h, 1, 2.0), lengths(columns + 1, y + h, 1, 2.0))
    clean = _beside(columns, x, w) | (canvas.brightness(columns, y + h) >= 0.8 * paper[:, None])
    enough = (clean & (below >= 0)).sum(axis=1, keepdims=True) >= 2
    below = np.where(clean | ~enough, below, 0).clip(0)
    return typical, below.max(axis=1), np.sort(above, axis=1)[:, -2]


def _beside(columns: np.ndarray, x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Which columns run past the symbols that begin at ``x`` and are ``w`` wide?"""
    return (columns < x - 1) | (columns > x + w)


def _margin_goes_on(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, left_gap: np.ndarray, top_gap: np.ndarray
) -> np.ndarray:
    """Does the paper beside each symbol reach farther up than above it, anywhere left of the symbol?"""
    columns = _whole((boxes[:, 0] - left_gap)[:, None] + left_gap[:, None] * np.array([0.2, 0.35, 0.5, 0.65]))
    half = boxes[:, 3] // 2
    up = canvas.walk(columns, (boxes[:, 1] + half)[:, None], (0, -1), paper).max(axis=1) - half
    return up > top_gap + 3


def _left_edge_goes_on(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, left_gap: np.ndarray, below: np.ndarray
) -> np.ndarray:
    """Is the paper's left edge straight below the symbol, too?"""
    if len(boxes) == 0:
        return np.empty(0, bool)
    x, y, _, h = boxes.T
    inside = np.maximum(2, left_gap // 2)
    rows = _whole((y + h)[:, None] + np.minimum(below, 2 * h)[:, None] * np.array([0.2, 0.4, 0.6, 0.8]))
    start = x - left_gap + inside
    gap = canvas.walk(_whole(start)[:, None], rows, (-1, 0), paper)
    fits = np.abs(gap - inside[:, None]) <= 2
    # A walk of no steps at all began in ink. It may be a broad suit, but then the edge can be seen again below it.
    # In a chip it bends inwards for good.
    seen = fits & (gap > 0)
    again = np.maximum.accumulate(seen[:, ::-1], axis=1)[:, ::-1]
    return (fits & again).sum(axis=1) >= 3


# --------------------------------------------------------------------------------------------------
# The symbols nearby
# --------------------------------------------------------------------------------------------------


def _suits_below(boxes: np.ndarray, symbols: Symbols) -> np.ndarray:
    """Matrix: which symbols could, by size and place, be the suit under which rank?"""
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, wide, high = (v[None, :] for v in symbols.boxes.T)
    gap = top - (y + h)
    return (
        symbols.solid
        & (gap >= -1)
        & (gap <= 0.9 * h)
        & (np.minimum(left + wide, x + w) - np.maximum(left, x) >= 0.6 * np.minimum(w, wide))
        & (high >= 0.3 * h)
        & (high <= 1.8 * h)
        & (wide >= 0.3 * h)
        & (wide <= 2.0 * h)
    )


def _suits_beside(boxes: np.ndarray, symbols: Symbols) -> np.ndarray:
    """Matrix: which symbols could, by size and place, be the suit to the right of which rank?"""
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, _, high = (v[None, :] for v in symbols.boxes.T)
    return (
        symbols.solid
        & (left >= x + w - 1)
        & (left <= x + w + 0.6 * h)
        & (np.minimum(top + high, y + h) - np.maximum(top, y) >= 0.7 * high)
        & (high >= 0.45 * h)
        & (high <= 1.1 * h)
    )


def _suit_ends_at(boxes: np.ndarray, line: np.ndarray, symbols: Symbols) -> np.ndarray:
    """Does a suit above each symbol end at this height? Then it is no edge, but part of an upside-down index."""
    x, _, w, h = (v[:, None] for v in boxes.T)
    left, top, wide, high = (v[None, :] for v in symbols.boxes.T)
    ends_there = np.abs(top + high - line[:, None]) <= 2
    in_line = np.abs(left + wide / 2 - x - w / 2) <= 0.3 * h
    return (symbols.solid & ends_there & in_line & (high >= 0.35 * h) & (high <= 1.8 * h)).any(axis=1)


def _has_suit_near(boxes: np.ndarray, symbols: Symbols) -> np.ndarray:
    return (_suits_below(boxes, symbols) | _suits_beside(boxes, symbols)).any(axis=1)


def _has_suit_below(canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, symbols: Symbols) -> np.ndarray:
    """Is there a suit under each symbol on the same paper? A badge has none."""
    if len(boxes) == 0:
        return np.empty(0, bool)
    x, y, w, h = (v[:, None] for v in boxes.T)
    columns = _whole(x + w * np.array([0.25, 0.5, 0.75]))
    free = canvas.walk(columns, y + h, (0, 1), paper, calm=2.0, halo=_HALO).max(axis=1)[:, None]
    return (_suits_below(boxes, symbols) & (symbols.boxes[None, :, 1] - (y + h) <= free + 2)).any(axis=1)


def _foot_below(boxes: np.ndarray, symbols: Symbols) -> np.ndarray:
    """How much farther down does each symbol go when it is found with another brightness limit?

    With one of them the foot of a 2 can be missing, because it touches the rim of a chip. A suit is higher.
    """
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, wide, high = (v[None, :] for v in symbols.boxes.T)
    more = high - h
    same = (np.abs(left - x) <= 2) & (np.abs(top - y) <= 2) & (np.abs(wide - w) <= 0.2 * w)
    return np.where(same & (more <= 0.35 * h), more, 0).max(axis=1, initial=0)


def _broad_suit_below(picture: np.ndarray, box: np.ndarray, paper: float, left_gap: float) -> bool:
    """Does a suit begin under a jumbo rank that touches the pips next to it or the side of the card?

    Then it is no symbol of its own. But it has the brightness of the rank, and it is nearer to the rank than
    the ink beside it. Under a digit in a badge comes the end of the badge, and that is farthest in the middle.
    And a suit ends, and paper follows, unlike a dark table under a badge. It is deeper than the foot of a 2.
    """
    x, y, w, h = box.tolist()
    ink = _quantiles(picture[y : y + h, x : x + w].reshape(1, -1), 0.1)[0]
    columns = _whole(np.linspace(x - 0.6 * left_gap, x + w, 11))
    under = picture[y + h : y + round(3.2 * h), columns[columns < picture.shape[1]]].astype(float)
    seen = under[:h]
    if len(seen) < h // 2:
        return False
    is_ink = seen <= ink + 0.25 * (paper - ink)
    starts = np.where(is_ink.any(axis=0), is_ink.argmax(axis=0), h)
    nearest = starts.min()
    later_aside = starts[0] >= nearest + 2 or starts[1] >= nearest + max(2, 0.12 * h)
    if nearest > 0.6 * h or not later_aside:
        return False
    solid = is_ink[nearest : nearest + h // 2, 2:-2].mean() >= 0.5
    if not solid or abs(np.median(seen[is_ink]) - ink) > 0.1 * paper:
        return False
    follows = (np.arange(len(under))[:, None] > starts) & (under >= 0.75 * paper)
    ends = np.where(follows.any(axis=0), follows.argmax(axis=0), len(under))
    return bool(follows.any(axis=0).mean() >= 0.5 and np.median(ends - starts) >= 0.25 * h)


def _something_below(picture: np.ndarray, box: Rect, paper: float, left_gap: int) -> bool:
    """Is there something small right under a rank, in line with it and on the same piece of paper?

    That may be a suit of so few pixels that it is no symbol of its own, or one that touches a picture below. The
    number on a badge that covers the lower part of a chip has paper around it, too, but that is another piece.
    """
    first, last = max(0, box.x - left_gap), box.right + round(0.4 * box.h)
    ink = (picture[box.y : box.bottom + round(1.4 * box.h), first:last] < 0.65 * paper).astype(np.uint8)
    if len(ink) <= box.h:
        return False
    _, sheets = cv2.connectedComponents(1 - ink, connectivity=4)
    count, spots = cv2.connectedComponents(ink[box.h :], connectivity=8)
    deep = max(3, round(0.25 * box.h))
    for n in range(1, count):
        spot = spots == n
        top = int(spot.any(axis=1).argmax())
        columns = np.flatnonzero(spot[top : top + deep].any(axis=0))
        wide, middle = columns[-1] - columns[0] + 1, first + (columns[0] + columns[-1] + 1) / 2
        if (
            1 <= top <= 0.9 * box.h
            and spot[top + deep - 1 :].any()
            and 0.25 * box.h <= wide <= 1.2 * box.h
            and columns[0] > 0
            and columns[-1] < spots.shape[1] - 1
            and abs(middle - box.center[0]) <= 0.35 * box.h
            and sheets[box.h + top - 1, spot[top].argmax()] in sheets[: box.h // 2]
        ):
            return True
    return False


def _suit_beside(boxes: np.ndarray, right: np.ndarray, symbols: Symbols) -> list[Rect | None]:
    """The suit to the right of each symbol, if there is one on the same paper."""
    if len(boxes) == 0:
        return []
    before_edge = symbols.boxes[None, :, 0] <= (boxes[:, 0] + right)[:, None] + 2
    found: list[Rect | None] = []
    for row in _suits_beside(boxes, symbols) & before_edge:
        near = symbols.boxes[row]
        near = near[~_tops_of_digits(near, symbols)]
        found.append(Rect(*near[np.argmax(near[:, 3] - near[:, 0])].tolist()) if len(near) else None)
    return found


def _tops_of_digits(boxes: np.ndarray, symbols: Symbols) -> np.ndarray:
    """Which of these solid symbols are only the upper part of a letter or digit? The top of a small 4 looks solid, and
    then the 2 in the badge with the total 24 seems to have a suit."""
    digits = symbols.boxes[symbols.hollow]
    (x, y, w, h), (left, top, wide, high) = boxes.T[:, :, None], digits.T[:, None, :]
    same_top = (np.abs(left - x) <= 1) & (np.abs(top - y) <= 1) & (np.abs(left + wide - x - w) <= 2)
    return (same_top & (high >= 1.3 * h)).any(axis=1)


def _in_a_number(boxes: np.ndarray, right: np.ndarray, symbols: Symbols) -> np.ndarray:
    """Does another digit or letter follow right behind each symbol?

    It may be a small letter, and the tail of a Q may reach below it. ``right`` is how far the paper goes on. In
    a tight fan the rank of the next card follows, too, but an edge lies between them. And a suit beside the rank
    may look like anything if that edge cuts it off.
    """
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, wide, high = (v[None, :] for v in symbols.boxes.T)
    slack = 0.1 * h + 1
    lower, deeper = top - y, y + h - top - high
    follows = (
        symbols.hollow
        & (left >= x + w - 0.1 * h)
        & (left <= x + w + 0.3 * h)
        & (left + wide < x + right[:, None] - 3)
        & (high >= 0.55 * h)
        & (lower >= -slack)
        & (lower <= np.maximum(slack, 0.4 * h))
        & (deeper >= -slack)
        & (deeper <= np.maximum(slack, 0.3 * h))
    )
    return follows.any(axis=1)


def _starts_a_line(boxes: np.ndarray, paper_end: np.ndarray, everything: np.ndarray) -> np.ndarray:
    """True for the first letter of a word, which is followed by others of about its height.

    Two such letters are enough if they have a near edge on their left as well, like the letter before them.
    Otherwise they may be pips: a suit beside the rank and two pips can stand in line with it.
    ``paper_end`` is where the card's visible paper ends on the right. In a tight fan the ranks of the next
    cards stand in line, too, but an edge lies between them.
    """
    return (_line_length(boxes, paper_end, boxes) >= 2) | (_line_length(boxes, paper_end, everything) >= 4)


def starts_a_word(dark: np.ndarray, box: Rect, level: float) -> bool:
    """Is this the first letter of a word? Like ``_starts_a_line``, for a place where a rank is merely supposed.

    What is darker than ``level`` is ink. The supposed rank can reach down past a letter into the next line, so
    the letter is taken to end at the first row without ink. It can also touch the letters behind it.
    """
    rows = (dark[box.y : box.bottom, box.x : box.right] < level).any(axis=1)
    if not rows.any():
        return False
    top = box.y + int(rows.argmax())
    high = int(np.argmin(rows[top - box.y :])) or box.bottom - top
    above, end = max(0, top - high // 2), min(dark.shape[1], box.right + 8 * high)
    around = (dark[above : top + high + high // 2, box.x : end] < level).astype(np.uint8)
    found = cv2.connectedComponentsWithStats(around)[2][1:, :4] + [box.x, above, 0, 0]
    x, y, w, h = found.T
    joined = (x < box.right) & (y < top + high) & (y + h > top) & (h <= 1.45 * high)
    wide = max(box.w, int((x + w)[joined].max(initial=0)) - box.x)
    return bool(_line_length(np.array([[box.x, top, wide, high]]), np.array([end]), found)[0] >= 4)


def _line_length(boxes: np.ndarray, paper_end: np.ndarray, others: np.ndarray) -> np.ndarray:
    """How many of the other symbols continue the line that begins with each box, without a wide gap."""
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, _, high = (v[None, :] for v in others.T)
    in_line = (
        (left > x + w - 0.1 * h)
        & (left < paper_end[:, None])
        & (np.abs(top + high - y - h) <= 0.2 * h)
        & (high >= 0.55 * h)
        & (high <= 1.45 * h)
    )
    lengths = np.zeros(len(boxes), int)
    for n in np.flatnonzero(in_line.sum(axis=1) >= 2):
        end, tall = x[n, 0] + w[n, 0], h[n, 0]
        for start, width in sorted(others[in_line[n]][:, [0, 2]].tolist()):
            if start > end + 0.5 * tall:
                break
            if start >= end - 0.1 * tall:
                end = start + width
                lengths[n] += 1
    return lengths


# --------------------------------------------------------------------------------------------------
# Rank and suit that touch
# --------------------------------------------------------------------------------------------------


def _wholes_and_parts(
    picture: np.ndarray,
    boxes: np.ndarray,
    paper: np.ndarray,
    right: np.ndarray,
    suit_below: np.ndarray,
    symbols: Symbols,
) -> list[tuple[int, Rect]]:
    """Each symbol with its number, and its parts, because one of them may be a rank that touches its suit."""
    wholes = [(n, Rect(*box)) for n, box in enumerate(boxes.tolist()) if box[2] <= WIDEST_SYMBOL * box[3]]
    parts = [(n, part) for n, box in enumerate(boxes) for part in _parts(picture, box, paper[n])]
    if parts:
        # The rest of the symbol may be the next letter of a word. And no cut goes through another symbol.
        owner = np.array([n for n, _ in parts])
        places = np.array([(p.x, p.y, p.w, p.h) for _, p in parts])
        fits = suit_below[owner] | ~_in_a_number(places, right[owner], symbols)
        fits &= ~_cuts_through(places, symbols)
        parts = [part for part, good in zip(parts, fits, strict=True) if good]
    return wholes + parts


def _cuts_through(boxes: np.ndarray, symbols: Symbols) -> np.ndarray:
    """Does the right side of each box go through the middle of another letter? In "10x" the x is thinnest there."""
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, wide, high = (v[None, :] for v in symbols.boxes.T)
    in_line = np.minimum(top + high, y + h) - np.maximum(top, y) >= 0.5 * h
    letter = (high <= 1.5 * h) & (wide <= 1.2 * high)
    return (in_line & letter & (left >= x + 3) & (left <= x + w - 3) & (left + wide >= x + w + 3)).any(axis=1)


def _parts(picture: np.ndarray, box: np.ndarray, paper: float) -> list[Rect]:
    """A rank that touches its suit is found as one symbol. Cut it where the ink is thinnest."""
    x, y, w, h = box.tolist()
    parts = []
    ink = paper - np.minimum(picture[y : y + h, x : x + w], paper)
    if w > 0.9 * h:  # suit beside the rank, which may be a "10"
        for cut in thin_places(ink, h // 4, 2 if w < 1.3 * h else 4):
            parts.append(Rect(x, y, cut, h))
            # That suit may reach farther down than the rank, to where the one below the rank begins.
            empty = np.flatnonzero(ink[:, :cut].max(axis=1) <= 0.35 * ink[:, :cut].max())
            empty = empty[(empty >= 0.5 * h) & (empty < h - 1)]
            if len(empty):
                parts.append(Rect(x, y, cut, int(empty[0])))
    if h > 1.5 * w:  # suit below the rank
        parts += [Rect(x, y, w, cut) for cut in thin_places(ink.T, w // 2, 2)]
    return [_shrink(ink, x, y, part) for part in parts]


def _shrink(ink: np.ndarray, x: int, y: int, part: Rect) -> Rect:
    """The part without empty rows and columns at its rim."""
    ink = ink[: part.h, : part.w]
    piece = ink > 0.35 * ink.max()
    rows, columns = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
    if len(rows) == 0:
        return part
    left, top = int(columns[0]), int(rows[0])
    return Rect(x + left, y + top, int(columns[-1]) - left + 1, int(rows[-1]) - top + 1)
