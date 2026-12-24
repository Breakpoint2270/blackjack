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
#: Paper is at least this bright, even on a dimmed card. A light felt is darker.
MIN_PAPER = 105

#: The paper ends where the brightness changes by this share within ``_JUMP`` pixels.
EDGE_DROP = 0.045
_JUMP = 3
#: How far walks go: up and left to a near edge, down and right along the card. ``FAR`` stands for no end.
_SHORT_REACH, _NEAR_REACH, _FAR_REACH, FAR = 40, 160, 260, 10_000

#: Widest blurred rim of a symbol, in pixels.
_HALO = 3
#: Number of rows or columns in which an edge is checked for holes.
_EDGE_SAMPLES = 20


@dataclass(frozen=True, slots=True)
class Symbol:
    """A symbol in the top left corner of a card."""

    box: Rect
    #: The visible part of the card it is printed on, as far as the edges can be followed.
    face: Rect
    #: Brightness of the paper around it.
    paper: float
    #: False when so little of the card is visible below it that another card must vouch for it.
    sure: bool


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
        pairs = _tens(boxes)
        both = np.concatenate([boxes, pairs])
        found.append(both[_ink_around(total, both) < 0.33])
    if not found:
        return np.empty((0, 4), int)
    boxes = np.concatenate(found)
    # The same symbol at different limits differs by a pixel or so. Keep the first, from the highest limit.
    keys = np.round(np.column_stack([boxes[:, :2] * 0.5 + 0.25, (boxes[:, :2] + boxes[:, 2:]) * 0.5])).astype(
        int
    )
    _, first = np.unique(keys, axis=0, return_index=True)
    return boxes[np.sort(first)]


def _components(ink: np.ndarray) -> np.ndarray:
    """Bounding boxes of connected ink with the size and shape of a letter."""
    outlines, tree = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return np.empty((0, 4), int)
    outer = np.flatnonzero(tree[0, :, 3] < 0)
    boxes = np.array([cv2.boundingRect(outlines[n]) for n in outer if len(outlines[n]) > 3], int).reshape(
        -1, 4
    )
    w, h = boxes[:, 2], boxes[:, 3]
    inside = (boxes[:, 0] > 0) & (boxes[:, 1] > 0)  # what touches the border is cut off
    return boxes[inside & (h >= MIN_HEIGHT) & (h <= MAX_HEIGHT) & (w >= 2) & (w <= 1.9 * h)]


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
    gap = x[None, :] - (x + w)[:, None]
    beside = (gap >= -2) & (gap <= 0.42 * tall)
    level = (np.abs(y[:, None] - y[None, :]) <= 0.16 * tall + 1) & (
        np.abs((y + h)[:, None] - (y + h)[None, :]) <= 0.16 * tall + 1
    )
    shaped = (w <= 0.78 * h)[:, None] & (w <= 1.9 * h)[None, :] & (w >= 0.28 * h)[None, :]
    one, zero = np.nonzero(beside & level & shaped)
    left, top = x[one], np.minimum(y[one], y[zero])
    right, bottom = (x + w)[zero], np.maximum((y + h)[one], (y + h)[zero])
    return np.column_stack([left, top, right - left, bottom - top])


# --------------------------------------------------------------------------------------------------
# Step 2: is it the top left corner of a card?
# --------------------------------------------------------------------------------------------------


class _Canvas:
    """The picture with a wide black rim, so that walks may run over its border without any special care."""

    def __init__(self, dark: np.ndarray) -> None:
        rim = _FAR_REACH + 4
        padded = cv2.copyMakeBorder(dark, rim, rim, rim, rim, cv2.BORDER_CONSTANT, value=0)
        self._pixels = padded.astype(np.int16).ravel()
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
        seen = self._pixels[start + steps * (direction[0] + direction[1] * self._stride)]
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
        level = paper[:, None, None].astype(np.float32)
        ended = (np.abs(seen - before) > drop * level) | (np.abs(seen - level) > 0.3 * level)
        first = ended.argmax(axis=-1)
        return np.where(ended.any(axis=-1), first, FAR)

    def _place(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._origin + y * self._stride + x


def _whole(values: np.ndarray) -> np.ndarray:
    return np.rint(values).astype(int)


def _in_card_corners(dark: np.ndarray, boxes: np.ndarray) -> list[Symbol]:
    canvas = _Canvas(dark)
    paper = canvas.paper_level(boxes)
    left_gap, top_gap, corner = _corner(canvas, boxes, paper)
    boxes, paper, left_gap, top_gap = (v[corner] for v in (boxes, paper, left_gap, top_gap))
    if len(boxes) == 0:
        return []
    x, y, w, h = boxes.T

    # The strip of paper between the left edge and the symbol runs along the whole side of the card. Upwards
    # it must end where the paper above the symbol ends; otherwise that was a printed suit, not the edge.
    middle = np.maximum(1.0, left_gap / 2)
    columns = _whole(x[:, None] - middle[:, None] * np.array([0.8, 1.0, 1.25]))
    centre = (y + h // 2)[:, None]
    up = np.median(canvas.walk(columns, centre, (0, -1), paper), axis=1) - h // 2
    down = np.median(
        canvas.walk(columns, centre, (0, 1), paper, reach=_FAR_REACH, drop=2 * EDGE_DROP), axis=1
    )
    below = down - (h - h // 2)

    # The strip above the symbol runs along the top of the card and tells how wide its visible part is. If it
    # ends above the symbol, that was no edge but other ink, such as the big corner index of a small card.
    # It starts some way in, because of rounded corners. A strip of only a few pixels says nothing.
    lines = _whole(y[:, None] - np.maximum(1.0, top_gap)[:, None] * np.array([0.3, 0.5, 0.75, 1.0]))
    start = x + w // 4
    right = canvas.walk(start[:, None], lines, (1, 0), paper, reach=_FAR_REACH).max(axis=1) + w // 4
    has_strip = (right >= 0.75 * w) | (top_gap <= 3)

    good = (up <= top_gap + 3) & has_strip & ~_starts_a_line(boxes, x + right)
    out = []
    for n in np.flatnonzero(good):
        face = Rect(
            int(x[n] - left_gap[n]),
            int(y[n] - top_gap[n]),
            int(left_gap[n] + right[n]),
            int(top_gap[n] + h[n] + below[n]),
        )
        for box in [Rect(*(int(v) for v in boxes[n])), *_parts(dark, boxes[n], paper[n])]:
            under = face.bottom - box.bottom
            sure = face.h >= 2.1 * box.h and under >= max(1.0 * box.h, 1.5 * top_gap[n])
            out.append(Symbol(box, face, float(paper[n]), bool(sure)))
    return out


def _corner(
    canvas: _Canvas, boxes: np.ndarray, paper: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance to the paper's end on the left and above, and whether that looks like a card's corner."""
    x, y, w, h = boxes.T

    # Left edge: the same distance in most rows. The rows reach below the symbol, not above it, because a
    # rounded corner bends the edge there.
    shares = np.array([0.15, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1])
    left = canvas.left(x, y[:, None] + shares * (h[:, None] - 1), paper)
    left_gap = np.median(left, axis=1)
    straight = (np.abs(left - left_gap[:, None]) <= 2).sum(axis=1) >= 5

    # Top edge: the same distance along most of the symbol's width, again leaning away from the corner.
    shares = np.array([0.1, 0.35, 0.6, 0.85, 1.1])
    above = canvas.up(x[:, None] + shares * (w[:, None] - 1), y, paper)
    top_gap = np.median(above, axis=1)
    level = (np.abs(above - top_gap[:, None]) <= 2).sum(axis=1) >= 3

    near = (left_gap <= 1.5 * h + 2) & (top_gap <= 1.5 * h + 2)
    good = near & straight & level & (paper >= MIN_PAPER)

    # An edge has no holes. Other ink beside the symbol, such as the previous letter of a word, a pip or the
    # frame of a court picture, can look like an edge in a few rows, but paper goes on above or below it.
    n = np.flatnonzero(good)
    if len(n):
        steps = np.linspace(0, 1, _EDGE_SAMPLES)
        first, last = (y - top_gap + 1)[n, None], (y + 1.1 * h)[n, None]
        rows = canvas.left(x[n], first + steps * (last - first), paper[n])
        first, last = (x - left_gap + 1)[n, None], (x + 1.1 * w)[n, None]
        columns = canvas.up(first + steps * (last - first), y[n], paper[n])
        holes = np.maximum(
            (rows > left_gap[n, None] + 3).sum(axis=1), (columns > top_gap[n, None] + 3).sum(axis=1)
        )
        good[n] = holes <= 1
    return left_gap, top_gap, good


def _parts(dark: np.ndarray, box: np.ndarray, paper: float) -> list[Rect]:
    """A rank that touches its suit is found as one symbol. Cut it where the ink is thinnest."""
    x, y, w, h = (int(v) for v in box)
    parts = []
    ink = paper - np.minimum(dark[y : y + h, x : x + w], paper)
    if w > 0.9 * h:  # suit beside the rank
        parts += [Rect(x, y, cut, h) for cut in _thin_places(ink.max(axis=0), h // 4)]
    if h > 1.5 * w:  # suit below the rank
        parts += [Rect(x, y, w, cut) for cut in _thin_places(ink.max(axis=1), w // 2)]
    return [_shrink(ink, x, y, part) for part in parts]


def _thin_places(strongest: np.ndarray, start: int) -> list[int]:
    """The one or two best places to cut, judged by the strongest ink in each row or column."""
    end = len(strongest) - start
    if end - start < 3:
        return []
    inner = strongest[start:end]
    lowest = [
        n + start
        for n in range(1, len(inner) - 1)
        if inner[n] <= inner[n - 1] and inner[n] < inner[n + 1] and inner[n] < 0.8 * strongest.max()
    ]
    return sorted(lowest, key=lambda n: strongest[n])[:2]


def _shrink(ink: np.ndarray, x: int, y: int, part: Rect) -> Rect:
    """The part without empty rows and columns at its rim."""
    piece = ink[: part.h, : part.w] > 0.35 * ink.max()
    rows, columns = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
    if len(rows) == 0:
        return part
    left, top = int(columns[0]), int(rows[0])
    return Rect(x + left, y + top, int(columns[-1]) - left + 1, int(rows[-1]) - top + 1)


def _starts_a_line(boxes: np.ndarray, paper_end: np.ndarray) -> np.ndarray:
    """True for a symbol followed by at least two more of its height, like the first letter of a word.

    ``paper_end`` is where the card's visible paper ends on the right. In a tight fan the ranks of the next
    cards stand in line, too, but an edge lies between them.
    """
    x, y, w, h = boxes.T
    gap = x[None, :] - (x + w)[:, None]
    tall = h[:, None]
    follows = (
        (gap > -0.1 * tall)
        & (gap <= 0.5 * tall)
        & (np.abs((y + h)[None, :] - (y + h)[:, None]) <= 0.2 * tall)
        & (h[None, :] >= 0.55 * tall)
        & (h[None, :] <= 1.45 * tall)
        & (x[None, :] < paper_end[:, None])
    )
    return (follows.astype(int) @ follows.any(axis=1).astype(int)) > 0
