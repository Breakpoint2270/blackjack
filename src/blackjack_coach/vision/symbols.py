"""Finds the rank symbols in the corners of playing cards, without knowing yet what they say.

The idea: a card is light paper with dark or coloured symbols on it. So first everything that is not paper
is split into separate symbols; a symbol counts as *printed on paper* if paper surrounds it. That is still
true for pips, court pictures, upside-down indices, digits on chips and text on white panels, so the second
step looks at the paper itself. From the symbol it walks to the left, up, down and right until the paper
ends:

* the edge on the left and the edge above must be near and straight: this is a card's own top left corner;
* the paper must go on for a good while below: a badge or a chip ends right under its digit;
* the symbol must not be the first letter of a line of text.

An upside-down index at the bottom right fails the first test, a pip fails it too. In a cascade, where each
card hides all but a strip of the card before it, the paper below is short; such a strip is accepted when the
card that covers it has been accepted itself.

All walks are done for all symbols at once with numpy, which takes about a millisecond per frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..interfaces import Rect

#: Symbols are searched at several brightness limits: a high one keeps thin strokes together, a low one
#: separates symbols that nearly touch and still sees paper on dimmed cards.
LEVELS = (205, 160, 105, 70)

#: Rank heights that are looked for, in pixels.
MIN_HEIGHT, MAX_HEIGHT = 7, 96
#: The widest rank is a "10". Together with a suit that touches it, it is wider, and will be cut.
_WIDEST_SYMBOL, _WIDEST_BLOB = 1.9, 3.0
#: Paper is at least this bright, even on a dimmed card. A light felt is darker.
MIN_PAPER = 105

#: Lower than this, the visible part of a card needs its suit or a neighbour to be taken for one.
_LEAST_CARD = 36

#: The paper ends where the brightness changes by this share within ``_JUMP`` pixels.
EDGE_DROP = 0.045
_JUMP = 3
#: How far walks go: up and left to a near edge, down and right along the card. ``FAR`` stands for no end.
_SHORT_REACH, _NEAR_REACH, _FAR_REACH, FAR = 40, 160, 260, 10_000

#: Widest blurred rim of a symbol, in pixels.
_HALO = 3
#: Number of rows or columns in which an edge is checked for holes.
_EDGE_SAMPLES = 20
_TENTHS = np.linspace(0, 1, 10)


@dataclass(frozen=True, slots=True)
class Symbol:
    """A symbol in the top left corner of a card."""

    box: Rect
    #: The visible part of the card it is printed on, as far as the edges can be followed.
    face: Rect
    #: Brightness of the paper around it.
    paper: float
    #: False when so little of the card is visible below it that something else must vouch for it.
    sure: bool
    #: A symbol to the right of it that has the size of a suit.
    beside: Rect | None = None


def darkness_image(frame: np.ndarray) -> np.ndarray:
    """The darkest colour channel of each pixel. Paper is bright in it, every ink dark, red included."""
    b, g, r = cv2.split(frame)
    return cv2.min(cv2.min(b, g), r)


def find_symbols(dark: np.ndarray) -> list[Symbol]:
    """Everything that could be the rank of a card, from a picture made by ``darkness_image``."""
    boxes = _candidates(dark)
    if len(boxes) == 0:
        return []
    return _in_card_corners(dark, boxes)


# --------------------------------------------------------------------------------------------------
# Step 1: symbols on paper
# --------------------------------------------------------------------------------------------------


def _candidates(dark: np.ndarray) -> np.ndarray:
    """Boxes (x, y, w, h) of symbols surrounded by paper, found at any brightness limit."""
    found = []
    for level in LEVELS:
        ink = cv2.threshold(dark, level - 1, 1, cv2.THRESH_BINARY_INV)[1]
        boxes = _components(ink)
        if len(boxes) == 0:
            continue
        total = cv2.integral(ink)
        boxes = boxes[_ink_around(total, boxes) < 0.45]
        both = np.concatenate([boxes, _tens(boxes), _tens_that_touch(dark, boxes)])
        found.append(both[_ink_around(total, both) < 0.33])
    if not found:
        return np.empty((0, 4), int)
    boxes = np.concatenate(found)
    # The same symbol at different limits differs by a pixel or so. Keep the first, from the highest limit.
    keys = np.round(np.column_stack([boxes[:, :2] * 0.5 + 0.25, (boxes[:, :2] + boxes[:, 2:]) * 0.5]))
    _, first = np.unique(keys.astype(int), axis=0, return_index=True)
    return boxes[np.sort(first)]


def _components(ink: np.ndarray) -> np.ndarray:
    """Bounding boxes of connected ink with the size of a letter, or of a "10" and a suit that touch."""
    # Twice, because it depends on what counts as connected. Seen as spots of ink, two symbols are one as soon as
    # they touch at a corner. Seen as holes in the paper they are two, but a thin slanted stroke may fall apart.
    spots, tree = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    found = [cv2.boundingRect(spots[n]) for n in _of_level(tree, inner=False) if len(spots[n]) > 3]
    holes, tree = cv2.findContours(1 - ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for n in _of_level(tree, inner=True):
        if len(holes[n]) > 3:
            x, y, w, h = cv2.boundingRect(holes[n])  # of the rim of paper around the hole
            found.append((x + 1, y + 1, w - 2, h - 2))
    boxes = np.array(sorted(set(found)), int).reshape(-1, 4)
    x, y, w, h = boxes.T
    inside = (x > 0) & (y > 0)  # what touches the border is cut off
    return boxes[inside & (h >= MIN_HEIGHT) & (h <= MAX_HEIGHT) & (w >= 2) & (w <= _WIDEST_BLOB * h)]


def _of_level(tree: np.ndarray | None, *, inner: bool) -> np.ndarray:
    """Numbers of the outlines that are holes in others, or of those that are not."""
    if tree is None:
        return np.empty(0, int)
    return np.flatnonzero((tree[0, :, 3] >= 0) == inner)


def _ink_around(total: np.ndarray, boxes: np.ndarray, reach: int = 2) -> np.ndarray:
    """Share of ink in the frame of ``reach`` pixels around each box."""
    height, width = total.shape[0] - 1, total.shape[1] - 1
    x, y, w, h = boxes.T

    def inside(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
        return total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]

    left, top = np.maximum(x - reach, 0), np.maximum(y - reach, 0)
    right, bottom = np.minimum(x + w + reach, width), np.minimum(y + h + reach, height)
    ink = inside(left, top, right, bottom) - inside(x, y, x + w, y + h)
    area = (right - left) * (bottom - top) - w * h
    return ink / np.maximum(area, 1)


def _tens(boxes: np.ndarray) -> np.ndarray:
    """Joins a "1" and the "0" to its right into one symbol."""
    if len(boxes) < 2:
        return np.empty((0, 4), int)
    x, y, w, h = boxes.T
    tall = np.maximum(h[:, None], h[None, :])
    level = (np.abs(y[:, None] - y[None, :]) <= 0.16 * tall + 1) & (
        np.abs((y + h)[:, None] - (y + h)[None, :]) <= 0.16 * tall + 1
    )
    shaped = (w <= 0.78 * h)[:, None] & (w <= _WIDEST_SYMBOL * h)[None, :] & (w >= 0.28 * h)[None, :]
    one, zero = np.nonzero(_follows(boxes, tall) & level & shaped)
    left, top = x[one], np.minimum(y[one], y[zero])
    right, bottom = (x + w)[zero], np.maximum((y + h)[one], (y + h)[zero])
    return np.column_stack([left, top, right - left, bottom - top])


def _tens_that_touch(dark: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The same if the "0" touches a pip or a suit, so that the two were found as one symbol."""
    if len(boxes) < 2:
        return np.empty((0, 4), int)
    x, y, w, h = boxes.T
    overlap = np.minimum((y + h)[:, None], (y + h)[None, :]) - np.maximum(y[:, None], y[None, :])
    narrow = (w <= 0.6 * h)[:, None] & (overlap >= 0.8 * h[:, None])
    too_big = ((w > 0.9 * h[:, None]) & (w <= 6 * h[:, None])) | (h > 1.2 * h[:, None])
    out = []
    for one, blob in np.argwhere(_follows(boxes, h[:, None]) & narrow & too_big):
        top, bottom = y[one], y[one] + h[one]
        end = min(x[blob] + w[blob], x[blob] + 2 * h[one])
        for cut in _thin_places(255.0 - dark[top:bottom, x[blob] : end], max(2, h[one] // 3), 2):
            out.append((x[one], top, x[blob] + cut - x[one], bottom - top))
    return np.array(out, int).reshape(-1, 4)


def _follows(boxes: np.ndarray, tall: np.ndarray) -> np.ndarray:
    """Matrix: does the second symbol stand right behind the first, as in a number?"""
    x, w = boxes[:, 0], boxes[:, 2]
    gap = x[None, :] - (x + w)[:, None]
    return (gap >= -np.maximum(2, 0.1 * tall)) & (gap <= 0.42 * tall)


# --------------------------------------------------------------------------------------------------
# Step 2: is it the top left corner of a card?
# --------------------------------------------------------------------------------------------------


class _Canvas:
    """The picture with a wide black rim, so that walks may run over its border without any special care."""

    def __init__(self, dark: np.ndarray) -> None:
        rim = _FAR_REACH + 4
        padded = cv2.copyMakeBorder(dark, rim, rim, rim, rim, cv2.BORDER_CONSTANT, value=0)
        self._pixels = padded.ravel()
        self._stride = padded.shape[1]
        self._origin = rim * self._stride + rim

    def paper_level(self, boxes: np.ndarray) -> np.ndarray:
        """Typical brightness of the paper around each symbol."""
        x, y, w, h = (v[:, None] for v in boxes.T)
        steps = np.linspace(0, 1, 7)
        along, across = x + _whole(steps * (w - 1)), y + _whole(steps * (h - 1))
        ones = np.ones(7, int)
        xs = np.concatenate([along, along, (x - 2) * ones, (x + w + 1) * ones], axis=1)
        ys = np.concatenate([(y - 2) * ones, (y + h + 1) * ones, across, across], axis=1)
        return np.percentile(self._pixels[self._place(xs, ys)], 70, axis=1)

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
        drop: float = EDGE_DROP,
        halo: int = 0,
    ) -> np.ndarray:
        """Steps from each start in one direction until the paper ends, which is where the brightness jumps.

        Usually it gets darker there. A dimmed card on a white page ends where it gets brighter. Compared is
        with the brightness a few pixels before, so that a soft shadow on the card is not taken for its edge.
        A walk that starts at a symbol first has to leave its blurred rim, which may be up to ``halo`` pixels
        wide.
        """
        start = self._place(x, y)
        found = self._steps_to_jump(start, direction, paper, _SHORT_REACH, drop, halo)
        # Most walks are over by now. Only the others are worth a longer look.
        n = np.flatnonzero((found == FAR).any(axis=1))
        if len(n):
            found[n] = self._steps_to_jump(start[n], direction, paper[n], reach or _NEAR_REACH, drop, halo)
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


def _in_card_corners(dark: np.ndarray, boxes: np.ndarray) -> list[Symbol]:
    canvas = _Canvas(dark)
    everything = boxes
    paper = canvas.paper_level(boxes)
    left_gap, top_gap, corner, faint = _corner(canvas, boxes, paper)
    boxes, paper, left_gap, top_gap, faint = (v[corner] for v in (boxes, paper, left_gap, top_gap, faint))
    if len(boxes) == 0:
        return []
    x, y, w, h = boxes.T

    # The strip above the symbol runs along the top of the card and tells how wide its visible part is. If it
    # ends above the symbol, that was no edge but other ink, such as the big corner index of a small card.
    # It starts some way in, because of rounded corners. A strip of only a few pixels says nothing.
    lines = _whole(y[:, None] - np.maximum(1.0, top_gap)[:, None] * np.array([0.3, 0.5, 0.75, 1.0]))
    start = x + w // 4
    right = canvas.walk(start[:, None], lines, (1, 0), paper, reach=_FAR_REACH).max(axis=1) + w // 4
    has_strip = (right >= 0.75 * w) | (top_gap <= 3)
    beside = canvas.walk(
        (x + w)[:, None],
        _whole(y[:, None] + h[:, None] * np.array([0.1, 0.5, 0.8])),
        (1, 0),
        paper,
        reach=_FAR_REACH,
        halo=_HALO,
    ).max(axis=1)
    right = np.maximum(right, w + beside)

    # The strip of paper between the left edge and the symbol runs along the whole side of the card. Upwards
    # it must end where the paper above the symbol ends; otherwise that was a printed suit, not the edge.
    middle = np.maximum(1.0, left_gap / 2)
    columns = _whole(x[:, None] - middle[:, None] * np.array([0.8, 1.0, 1.25]))
    centre = (y + h // 2)[:, None]
    up = np.median(canvas.walk(columns, centre, (0, -1), paper), axis=1) - h // 2

    above, below = _paper_above_and_below(canvas, boxes, paper, left_gap, right)

    edge_above = (up <= top_gap + 3) | faint
    good = np.flatnonzero(edge_above & has_strip & ~_starts_a_line(boxes, x + right, everything))
    boxes, paper, left_gap, top_gap, right, above, below = (
        v[good] for v in (boxes, paper, left_gap, top_gap, right, above, below)
    )
    suit_below = _has_suit_below(canvas, boxes, paper, everything)
    beside = _symbol_beside(boxes, right, everything)
    # On cards with a jumbo index the suits below the rank can fill nearly the whole width. Then it helps to
    # look for a bit of paper in each row.
    for n in np.flatnonzero(boxes[:, 3] >= 0.5 * (left_gap + right)):
        above[n], below[n] = np.maximum(
            (above[n], below[n]), _rows_of_paper(canvas, boxes[n], paper[n], left_gap[n], right[n])
        )
    edge_goes_on = _left_edge_goes_on(canvas, boxes, paper, left_gap, below)
    out = []
    for n, (x0, y0, wide, high) in enumerate(boxes.tolist()):
        left, top = int(left_gap[n]), int(top_gap[n])
        face = Rect(x0 - left, y0 - top, int(left + right[n]), int(top + high + below[n]))
        whole = [Rect(x0, y0, wide, high)] if wide <= _WIDEST_SYMBOL * high else []
        for box in whole + _parts(dark, boxes[n], paper[n]):
            # In a badge the digit stands in the middle, on a card near the top. A chip is round.
            under = face.bottom - box.bottom
            far = under >= max(1.0 * box.h, 1.5 * above[n]) and face.h >= 2.1 * box.h
            fairly_far = under >= max(0.6 * box.h, 1.7 * above[n] + 2) and edge_goes_on[n]
            sure = suit_below[n] or (face.h >= _LEAST_CARD and (far or fairly_far))
            out.append(Symbol(box, face, float(paper[n]), bool(sure), beside[n]))
    return out


def _paper_above_and_below(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, left_gap: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How far the visible part of the card reaches above and below each symbol.

    Ten columns are looked at. Above, the typical one counts. Below, it is the longest: the others may run into
    a broad suit under the rank, a pip or a badge that lies on the card. Columns beside the symbol start at half
    its height, for next to the lower end of a digit in a round badge one may already be outside of the badge.
    """
    x, y, w, h = (v[:, None] for v in boxes.T)
    first, last = x - 0.7 * left_gap[:, None], x + w + 0.7 * (right[:, None] - w)
    columns = _whole(first + np.maximum(last - first, 0) * _TENTHS)
    beside = (columns < x - 1) | (columns > x + w)

    def lengths(start: np.ndarray, step: int, drop: float) -> np.ndarray:
        rows = np.where(beside, y + h // 2, start)
        length = canvas.walk(columns, rows, (0, step), paper, reach=_FAR_REACH, drop=drop, halo=_HALO)
        # Without an end it is a white page, unless the cards are very large.
        length = np.where(length == FAR, np.where(h >= 30, _FAR_REACH, 0), length - np.abs(rows - start))
        begins_on_paper = canvas.is_paper(columns, rows + 2 * step, paper)
        return np.where(begins_on_paper, np.maximum(length, 0), 0)

    above = lengths(y - 1, -1, EDGE_DROP)
    typical = np.array([np.median(row[row > 0]) if row.any() else 0 for row in above])
    # A soft shadow, such as the next card throws, is not the end yet.
    return typical, lengths(y + h, 1, 2 * EDGE_DROP).max(axis=1)


def _rows_of_paper(
    canvas: _Canvas, box: np.ndarray, paper: float, left_gap: float, right: float
) -> tuple[int, int]:
    """How many rows directly above and below a symbol show some paper within the card's visible width."""
    x, y, _, h = box.tolist()
    first, last = x - int(left_gap) + 1, x + int(min(right, 4 * h)) - 1
    reach = int(2.2 * h)
    rows = np.concatenate([y - 1 - np.arange(reach), y + h + np.arange(reach)])
    seen = canvas.brightness(np.arange(first, max(last, first + 1))[None, :], rows[:, None])
    blank = (np.abs(seen - paper) <= 0.1 * paper).mean(axis=1) < 0.12
    counts = [int(part.argmax()) if part.any() else reach for part in (blank[:reach], blank[reach:])]
    return counts[0], counts[1]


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
    return (np.abs(gap - inside[:, None]) <= 2).sum(axis=1) >= 3


def _has_suit_below(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, everything: np.ndarray
) -> np.ndarray:
    """Is there a symbol under this one on the same paper, as large as a suit? A badge has none."""
    if len(boxes) == 0:
        return np.empty(0, bool)
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, wide, high = (v[None, :] for v in everything.T)
    gap = top - (y + h)
    columns = _whole(x + w * np.array([0.25, 0.5, 0.75]))
    free = canvas.walk(columns, y + h, (0, 1), paper, drop=2 * EDGE_DROP, halo=_HALO).max(axis=1)[:, None]
    fits = (
        (gap >= -1)
        & (gap <= np.minimum(0.9 * h, free + 2))
        & (np.minimum(left + wide, x + w) - np.maximum(left, x) >= 0.6 * np.minimum(w, wide))
        & (high >= 0.35 * h)
        & (high <= 1.8 * h)
        & (wide >= 0.35 * h)
        & (wide <= 2.0 * h)
    )
    # Below the suit there is paper again, but not below a piece of the badge's own outline.
    fits &= canvas.is_paper(left + wide // 2, top + high + 1, paper, 0.13)
    return fits.any(axis=1)


def _symbol_beside(boxes: np.ndarray, right: np.ndarray, everything: np.ndarray) -> list[Rect | None]:
    """For each symbol the next one on the same paper to its right, if it has the size of a suit."""
    if len(boxes) == 0:
        return []
    x, y, w, h = (v[:, None] for v in boxes.T)
    left, top, wide, high = (v[None, :] for v in everything.T)
    fits = (
        (left >= x + w - 1)
        & (left <= x + w + 0.6 * h)
        & (left <= x + right[:, None] + 2)  # nothing lies between them
        & (np.minimum(top + high, y + h) - np.maximum(top, y) >= 0.7 * high)
        & (high >= 0.45 * h)
        & (high <= 1.1 * h)
        & (wide >= 0.65 * high)
        & (wide <= 1.4 * high)
    )
    found: list[Rect | None] = []
    for row in fits:
        near = everything[row]
        found.append(Rect(*near[np.argmax(near[:, 3] - near[:, 0])].tolist()) if len(near) else None)
    return found


def _corner(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray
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
    top_gap = np.zeros(len(boxes))
    top_gap[n] = np.median(above, axis=1)
    good[n] = (np.abs(above - top_gap[n, None]) <= 2).sum(axis=1) >= 3
    good &= (top_gap <= near) & (top_gap >= 1)

    n = np.flatnonzero(good)
    faint = np.zeros(len(boxes), bool)
    top_gap[n], good[n], faint[n] = _without_holes(canvas, boxes[n], paper[n], left_gap[n], top_gap[n])
    return left_gap, top_gap, good, faint


def _without_holes(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray, left_gap: np.ndarray, top_gap: np.ndarray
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
    # Not checked is the outer half of the margin, where a rounded corner may show the card below.
    columns = canvas.up(x - left / 2 + steps * (1.1 * w + left / 2), boxes[:, 1], paper)
    open_rows, open_columns = rows > left + 3, columns > top + 3
    # A soft shadow may be too faint to be seen right at the corner.
    faint = open_columns[:, :2].all(axis=1) & (open_columns.sum(axis=1) == 2)
    top_whole = (open_columns.sum(axis=1) <= 1) | faint
    good = top_whole & (open_rows.sum(axis=1) <= 1)

    # The first rows may lie above a round corner. After them the edge comes from the right, in a bow.
    start = open_rows.argmin(axis=1)
    every = np.arange(len(boxes))
    bow = (
        (start >= 2)
        & (start <= 0.4 * _EDGE_SAMPLES)
        & (open_rows.sum(axis=1) == start)
        & (rows[every[:, None], start[:, None] + np.arange(3)].min(axis=1) <= 0.7 * left_gap)
    )
    good |= bow & top_whole
    # Where a white card lies on a white card, its upper edge can be invisible except for that bow.
    height = boxes[:, 1] - heights[every, start]
    hidden = bow & ~top_whole & (columns[:, :2] <= height[:, None] + 2).all(axis=1)
    return np.where(hidden, height, top_gap), good | hidden, faint


def _parts(dark: np.ndarray, box: np.ndarray, paper: float) -> list[Rect]:
    """A rank that touches its suit is found as one symbol. Cut it where the ink is thinnest."""
    x, y, w, h = (int(v) for v in box)
    parts = []
    ink = paper - np.minimum(dark[y : y + h, x : x + w], paper)
    if w > 0.9 * h:  # suit beside the rank, which may be a "10"
        parts += [Rect(x, y, cut, h) for cut in _thin_places(ink, h // 4, 2 if w < 1.3 * h else 4)]
    if h > 1.5 * w:  # suit below the rank
        parts += [Rect(x, y, w, cut) for cut in _thin_places(ink.T, w // 2, 2)]
    return [_shrink(ink, x, y, part) for part in parts]


def _thin_places(ink: np.ndarray, start: int, count: int) -> list[int]:
    """The best places for a cut between two columns, at least ``start`` columns from both ends.

    Two symbols may be joined by a faint bridge, then no pixel of the column is dark. Or they touch in one
    point, then the column holds little ink altogether.
    """
    found: list[int] = []
    for column in (ink.max(axis=0), ink.sum(axis=0)):
        inner = column[start : len(column) - start]
        lowest = [
            n + start
            for n in range(1, len(inner) - 1)
            if inner[n] <= inner[n - 1] and inner[n] < inner[n + 1] and inner[n] < 0.8 * column.max()
        ]
        found += sorted(lowest, key=lambda n: column[n])[:count]
    return sorted(set(found))


def _shrink(ink: np.ndarray, x: int, y: int, part: Rect) -> Rect:
    """The part without empty rows and columns at its rim."""
    piece = ink[: part.h, : part.w] > 0.35 * ink.max()
    rows, columns = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
    if len(rows) == 0:
        return part
    left, top = int(columns[0]), int(rows[0])
    return Rect(x + left, y + top, int(columns[-1]) - left + 1, int(rows[-1]) - top + 1)


def _starts_a_line(boxes: np.ndarray, paper_end: np.ndarray, everything: np.ndarray) -> np.ndarray:
    """True for the first letter of a word, which is followed by others of about its height.

    Two such letters are enough if they have a near edge on their left as well, like the letter before them.
    Otherwise they may be pips: a suit beside the rank and two pips can stand in line with it.
    ``paper_end`` is where the card's visible paper ends on the right. In a tight fan the ranks of the next
    cards stand in line, too, but an edge lies between them.
    """
    return (_line_length(boxes, paper_end, boxes) >= 2) | (_line_length(boxes, paper_end, everything) >= 4)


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
