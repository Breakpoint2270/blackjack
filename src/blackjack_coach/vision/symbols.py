"""Finds the symbols that are printed on light paper: letters, digits, suits, pips.

A symbol is a spot of ink with paper all around. What counts as ink depends on how bright the paper is there,
so dimmed cards and cards in the shadow of others work like any other card. The search runs at several
brightness limits, because no single one is right for thin strokes, for blurred ones, and for symbols that
nearly touch.

Which of the symbols is the rank of a card is decided in ``corners``. This module only gives two hints: does a
symbol look solid, as suits do, and does it belong to a number in the middle of a badge, a chip or a button?
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

#: The brightness limits, as shares of the brightness of the paper around: a high one keeps thin strokes
#: together, a low one separates symbols that nearly touch.
LEVELS = (0.82, 0.64, 0.42)

#: Rank heights that are looked for, in pixels.
MIN_HEIGHT, MAX_HEIGHT = 7, 96
#: The widest rank is a "10". Together with a suit that touches it, it is wider, and will be cut.
WIDEST_SYMBOL, _WIDEST_BLOB = 1.9, 3.0
#: Paper is at least this bright, even on a dimmed card. A light felt is darker.
MIN_PAPER = 105
#: The brightness of the paper is found in blocks with sides of so many pixels.
_BLOCK = 4
#: Smaller pieces of paper are not looked at more closely.
_LEAST_PIECE = 12
#: The outline of a symbol that touches the edge has at most about this many corners.
_NOTCH_POINTS = 120
#: An edge of this length, in pixels, is hardly part of a letter.
_LONG_EDGE = 24


@dataclass(frozen=True, slots=True)
class Symbols:
    """Symbols on paper, in arrays with one row for each."""

    #: x, y, width, height
    boxes: np.ndarray
    #: Solid in the middle, like a suit, at every limit where it was found, or at none: a digit or a letter.
    solid: np.ndarray
    hollow: np.ndarray
    #: Part of a number or a word in the middle of its piece of paper.
    centred: np.ndarray

    def __len__(self) -> int:
        return len(self.boxes)

    def __getitem__(self, chosen: np.ndarray) -> Symbols:
        return Symbols(self.boxes[chosen], self.solid[chosen], self.hollow[chosen], self.centred[chosen])


def darkness_image(frame: np.ndarray) -> np.ndarray:
    """The darkest colour channel of each pixel. Paper is bright in it, every ink dark, red included."""
    b, g, r = cv2.split(frame)
    return cv2.min(cv2.min(b, g), r)


def symbols_on_paper(dark: np.ndarray) -> Symbols:
    """All symbols surrounded by paper, from a picture made by ``darkness_image``."""
    paper = _paper_brightness(dark)
    # On most tables many rows show nothing but cloth. The picture is searched without them.
    rows = _rows_with_paper(paper)
    dark, paper = dark[rows], paper[rows]
    no_paper = cv2.compare(paper, MIN_PAPER, cv2.CMP_LT) if len(rows) else None
    found_boxes, solid, centred = [np.empty((0, 4), int)], [np.empty(0, bool)], [np.empty(0, bool)]
    for level in LEVELS if len(rows) else ():
        limit = cv2.max(cv2.convertScaleAbs(paper, alpha=level), no_paper)
        ink = cv2.bitwise_and(cv2.compare(dark, limit, cv2.CMP_LT), 1)
        spots, pieces, ink = _spots_and_paper(ink)
        if len(spots) == 0:
            continue
        total = cv2.integral(ink)
        spots = spots[_ink_around(total, spots) < 0.45]
        found = np.concatenate([spots, _tens(spots), _tens_that_touch(dark, spots)])
        found = found[_ink_around(total, found) < 0.33]
        found_boxes.append(found)
        solid.append(_is_solid(total, found))
        centred.append(_in_the_middle(found, spots[~_is_solid(total, spots)], pieces))
    everything = np.concatenate(found_boxes)
    everything[:, 1] = rows[everything[:, 1]]
    # The same symbol at different limits differs by a pixel or so. Keep the first, from the highest limit.
    ends = everything[:, :2] + everything[:, 2:]
    keys = np.round(np.column_stack([everything[:, :2] * 0.5 + 0.25, ends * 0.5])).astype(int)
    _, first, same, times = np.unique(
        keys, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    solid_times, centred_times = (
        np.bincount(same.ravel(), np.concatenate(hints), len(first)) for hints in (solid, centred)
    )
    boxes = everything[first]
    alike = _alike(boxes)
    symbols = Symbols(
        boxes,
        solid=solid_times == times,
        hollow=~(alike & (solid_times > 0)).any(axis=1),
        centred=(alike & (centred_times > 0)).any(axis=1),
    )
    return symbols[np.argsort(first)]


def _alike(boxes: np.ndarray) -> np.ndarray:
    """Matrix: which symbols are the same thing or a part of it, of about the same height?"""
    start, end = boxes[:, :2], boxes[:, :2] + boxes[:, 2:]
    common = np.minimum(end[:, None], end[None]) - np.maximum(start[:, None], start[None])
    area = boxes[:, 2] * boxes[:, 3]
    shared = common.clip(0).prod(axis=2) >= 0.5 * np.minimum(area[:, None], area[None])
    height = boxes[:, 3]
    return shared & (np.abs(height[:, None] - height[None]) <= 0.25 * height)


def _rows_with_paper(paper: np.ndarray) -> np.ndarray:
    """Numbers of the rows with paper in them. A few more on both sides keep apart what is not together."""
    blocks = (paper[::_BLOCK, ::_BLOCK] >= MIN_PAPER).any(axis=1)
    blocks[1:] |= blocks[:-1].copy()
    blocks[:-1] |= blocks[1:].copy()
    return np.flatnonzero(np.repeat(blocks, _BLOCK)[: len(paper)])


def _paper_brightness(dark: np.ndarray) -> np.ndarray:
    """How bright the picture is at each place without the small dark things there, such as print on paper.

    All the pixels of a block of 4 x 4 get the same value."""
    # Strokes and gaps are closed if they are narrower than about 28 pixels. That is done in a small copy.
    height, width = dark.shape
    small = cv2.dilate(dark, np.ones((_BLOCK, _BLOCK), np.uint8), anchor=(0, 0))[::_BLOCK, ::_BLOCK]
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    large = cv2.resize(closed, None, fx=_BLOCK, fy=_BLOCK, interpolation=cv2.INTER_NEAREST)
    return large[:height, :width]


# --------------------------------------------------------------------------------------------------
# Connected spots of ink
# --------------------------------------------------------------------------------------------------


def _spots_and_paper(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes of connected ink with the size of a letter, or of a "10" and a suit that touch; boxes of the pieces
    of paper; and the ink with symbols cut off from the paper's edge."""
    # Twice, because it depends on what counts as connected. Seen as holes in the paper, two symbols that touch
    # at a corner are two, but a thin slanted stroke may fall apart. Seen as spots of ink it is the other way.
    pieces, holes = _outlines(1 - ink)
    boxes = _boxes(pieces)
    large = boxes[:, 2:].min(axis=1) >= _LEAST_PIECE
    ink = _cut_from_edges(ink, [outline for outline, fits in zip(pieces, large, strict=True) if fits])
    spots, _ = _outlines(ink)
    in_holes = _boxes([hole for hole in holes if len(hole) > 3])
    in_holes += np.array([1, 1, -2, -2])  # the outline is the rim of the paper around the symbol
    found = np.concatenate([in_holes, _boxes([spot for spot in spots if len(spot) > 3])])
    x, y, w, h = found.T
    inside = (x > 0) & (y > 0)  # what touches the border of the picture is cut off
    letters = inside & (h >= MIN_HEIGHT) & (h <= MAX_HEIGHT) & (w >= 2) & (w <= _WIDEST_BLOB * h)
    return np.unique(found[letters], axis=0), boxes[large], ink


def _outlines(spots: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The outlines of all connected spots in a black and white picture, and those of the holes in them."""
    found, tree = cv2.findContours(spots, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer, inner = [], []
    for outline, within in zip(found, tree[0, :, 3].tolist() if found else (), strict=True):
        (outer if within < 0 else inner).append(outline)
    return outer, inner


def _boxes(outlines: list[np.ndarray]) -> np.ndarray:
    """The box around each outline: x, y, width, height."""
    if not outlines:
        return np.empty((0, 4), int)
    points = np.concatenate(outlines).reshape(-1, 2).astype(int)
    first = np.cumsum([0, *(len(outline) for outline in outlines[:-1])])
    least, most = np.minimum.reduceat(points, first), np.maximum.reduceat(points, first)
    return np.column_stack([least, most - least + 1])


def _cut_from_edges(ink: np.ndarray, outlines: list[np.ndarray]) -> np.ndarray:
    """Separates symbols from the edge of the paper if they touch it.

    A jumbo index may stand right at the edge of its card, and in a tight fan the next card may cover a part of
    a rank. Such a symbol is a notch in the outline of the paper. A line of paper is drawn across.
    """
    ink = ink.copy()
    for start, end in _notches_in_straight_edges(outlines):
        cv2.line(ink, start, end, 0, 1)
    for start, end in _notches_in_round_corners(outlines):
        cv2.line(ink, start, end, 0, 1)
    return ink


def _notches_in_straight_edges(outlines: list[np.ndarray]) -> list[tuple[list[int], list[int]]]:
    """Places where a horizontal or vertical edge is interrupted and goes on in the same line.

    The arms of a K interrupt the edge of its stem, too. But an edge of the paper is much longer than what
    interrupts it, or it is the outermost one.
    """
    if not outlines:
        return []
    points = np.concatenate([outline.reshape(-1, 2) for outline in outlines]).astype(int)
    length = np.array([len(outline) for outline in outlines])
    first = np.repeat(np.cumsum(length) - length, length)
    length = np.repeat(length, length)
    place = np.arange(len(points)) - first  # number of the point in its outline
    ahead = points[first + (place + 1) % length] - points  # OpenCV gives only the ends of straight lines
    found = []
    for along in (0, 1):  # horizontal edges, then vertical ones
        across = 1 - along
        line = points[:, across]
        # All the parts of an edge that lie in one line, give or take a pixel, count together.
        run = np.where(ahead[:, across] == 0, ahead[:, along], 0)
        key = 2 * (first * 10_000 + line) + (run > 0)
        lines, number = np.unique(key, return_inverse=True)
        total = np.bincount(number, np.abs(run))
        support = sum(np.append(total, 0)[_find(lines, key + 2 * by)] for by in (-1, 0, 1))
        lowest, highest = (
            np.minimum.reduceat(line, first[place == 0]),
            np.maximum.reduceat(line, first[place == 0]),
        )
        which = np.repeat(np.arange(len(lowest)), length[place == 0])
        outermost = (line <= lowest[which] + 1) | (line >= highest[which] - 1)
        all_edges = np.flatnonzero((np.abs(run) >= 3) & (outermost | (support >= _LONG_EDGE)))
        for step in (1, -1):  # what follows on the end of the edge, and what comes before its start
            origin = first[all_edges] + (place[all_edges] + (step > 0)) % length[all_edges]
            after = first[all_edges] + (place[origin] + step) % length[all_edges]
            # The paper lies on the left of its outline, seen in the direction of the outline.
            inwards = np.sign(run[all_edges]) * (-1 if along == 0 else 1)
            turns_in = (line[after] - line[origin]) * inwards >= -1
            edges, origin, inwards = all_edges[turns_in], origin[turns_in], inwards[turns_in, None]
            way = np.sign(run[edges])
            steps = np.arange(1, _NOTCH_POINTS)
            others = first[edges, None] + (place[origin][:, None] + step * steps) % length[edges, None]
            depth = (line[others] - line[origin][:, None]) * inwards
            # The notch ends where the outline comes back to the line or crosses it, for instance because the
            # corner of the next card is round.
            back = (np.maximum.accumulate(depth, axis=1) >= MIN_HEIGHT - 2) & (depth <= 1)
            end = back.argmax(axis=1)
            each = np.arange(len(edges))
            goal = points[others[each, end], along]
            gone = (goal - points[origin, along]) * way * step
            good = (
                back.any(axis=1)
                & (steps[end] < length[edges])
                & (gone >= 2)
                & (gone <= WIDEST_SYMBOL * MAX_HEIGHT)
                & (outermost[edges] | (support[edges] >= 1.5 * gone))
            )
            for n in np.flatnonzero(good):
                there = points[origin[n]].copy()
                there[along] = goal[n]
                found.append((points[origin[n]].tolist(), there.tolist()))
    return found


def _find(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Where each key stands among the sorted ones, or their number if it is not there."""
    place = np.searchsorted(sorted_keys, keys)
    there = np.append(sorted_keys, -1)[place] == keys
    return np.where(there, place, len(sorted_keys))


def _notches_in_round_corners(outlines: list[np.ndarray]) -> list[tuple[list[int], list[int]]]:
    """Places where something small interrupts the outline in its outermost parts."""
    found = []
    for outline in outlines:
        try:
            notches = cv2.convexityDefects(outline, cv2.convexHull(outline, returnPoints=False))
        except cv2.error:  # the outline crosses itself
            continue
        if notches is None:
            continue
        points = outline.reshape(-1, 2).tolist()
        for start, end, _, depth in notches.reshape(-1, 4).tolist():
            (x0, y0), (x1, y1) = points[start], points[end]
            if depth >= 256 * (MIN_HEIGHT - 2) and max(abs(x1 - x0), abs(y1 - y0)) <= 2 * MIN_HEIGHT:
                found.append((points[start], points[end]))
    return found


def _within(total: np.ndarray, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Ink from x0 to x1 and y0 to y1, the ends not included, from the sums made by ``cv2.integral``."""
    return total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]


def _ink_around(total: np.ndarray, boxes: np.ndarray, reach: int = 2) -> np.ndarray:
    """Share of ink in the frame of ``reach`` pixels around each box."""
    height, width = total.shape[0] - 1, total.shape[1] - 1
    x, y, w, h = boxes.T
    left, top = np.maximum(x - reach, 0), np.maximum(y - reach, 0)
    right, bottom = np.minimum(x + w + reach, width), np.minimum(y + h + reach, height)
    ink = _within(total, left, top, right, bottom) - _within(total, x, y, x + w, y + h)
    area = (right - left) * (bottom - top) - w * h
    return ink / np.maximum(area, 1)


# --------------------------------------------------------------------------------------------------
# A "10" is two shapes
# --------------------------------------------------------------------------------------------------


def _tens(boxes: np.ndarray) -> np.ndarray:
    """Joins a "1" and the "0" to its right into one symbol."""
    if len(boxes) < 2:
        return np.empty((0, 4), int)
    x, y, w, h = boxes.T
    tall = np.maximum(h[:, None], h[None, :])
    level = (np.abs(y[:, None] - y[None, :]) <= 0.16 * tall + 1) & (
        np.abs((y + h)[:, None] - (y + h)[None, :]) <= 0.16 * tall + 1
    )
    shaped = (w <= 0.78 * h)[:, None] & (w <= WIDEST_SYMBOL * h)[None, :] & (w >= 0.28 * h)[None, :]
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
        for cut in thin_places(255.0 - dark[top:bottom, x[blob] : end], max(2, h[one] // 3), 2):
            out.append((x[one], top, x[blob] + cut - x[one], bottom - top))
    return np.array(out, int).reshape(-1, 4)


def _follows(boxes: np.ndarray, tall: np.ndarray) -> np.ndarray:
    """Matrix: does the second symbol stand right behind the first, as in a number?"""
    x, w = boxes[:, 0], boxes[:, 2]
    gap = x[None, :] - (x + w)[:, None]
    return (gap >= -np.maximum(2, 0.1 * tall)) & (gap <= 0.42 * tall)


def thin_places(ink: np.ndarray, start: int, count: int) -> list[int]:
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


# --------------------------------------------------------------------------------------------------
# Hints
# --------------------------------------------------------------------------------------------------


def _is_solid(total: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Suits are solid, and somewhere in the middle as broad as they are at all. A 1 is not, nor is a 0."""
    x, y, w, h = boxes.T

    def share(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
        return _within(total, x0, y0, x1, y1) / ((x1 - x0) * (y1 - y0))

    def part(start: np.ndarray, length: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
        first = start + (a * length).astype(int)
        return first, np.maximum(first + 1, start + (b * length).astype(int) + 1)

    left, right = part(x, w, 0.35, 0.64)
    top, bottom = part(y, h, 0.3, 0.69)
    broad = np.zeros(len(boxes))
    for place in (0.3, 0.4, 0.5, 0.6, 0.69):
        row = y + (place * h).astype(int)
        broad = np.maximum(broad, share(x, row, x + w, row + 1))
    return (
        (w >= 0.55 * h)
        & (w <= 1.4 * h)
        & (share(x, y, x + w, y + h) >= 0.42)
        & (share(left, top, right, bottom) >= 0.85)
        & (broad >= 0.8)
    )


def _in_the_middle(boxes: np.ndarray, letters: np.ndarray, pieces: np.ndarray) -> np.ndarray:
    """Which symbols belong to a number or a word that stands in the middle of its piece of paper?

    So do the numbers on badges and chips and the words on buttons. A rank never does: it is near the upper left
    corner, also when only a strip of its card can be seen. Suits do not count as letters, because a jumbo index
    with its suit can fill such a strip from left to right. A jumbo index can fill it from top to bottom, too,
    and between several cards that lie together any symbol can happen to be in the middle.
    """
    if len(boxes) == 0 or len(letters) == 0 or len(pieces) == 0:
        return np.zeros(len(boxes), bool)
    x, y, w, h = (v[:, None] for v in boxes.T)
    next_x, next_y, next_w, next_h = (v[None, :] for v in letters.T)
    in_line = (np.abs(next_y + next_h - y - h) <= 0.25 * h) & (next_h >= 0.5 * h) & (next_h <= 1.5 * h)
    left, right = x.astype(float), (x + w).astype(float)
    for _ in range(4):  # one letter more at each end every time
        near = in_line & (next_x <= right + 0.4 * h) & (next_x + next_w >= left - 0.4 * h)
        left = np.minimum(left, np.where(near, next_x, np.inf).min(axis=1, keepdims=True, initial=np.inf))
        right = np.maximum(right, np.where(near, next_x + next_w, 0).max(axis=1, keepdims=True, initial=0))
    paper_x, paper_y, paper_w, paper_h = (v[None, :] for v in pieces.T)
    around = (paper_x < x) & (paper_y < y) & (paper_x + paper_w > x + w) & (paper_y + paper_h > y + h)
    nearest = np.where(around, paper_w * paper_h, np.inf).argmin(axis=1)
    across, down, wide, high = pieces[nearest].T
    slack = 1.5 + 0.06 * h[:, 0]
    return (
        around.any(axis=1)
        & near.any(axis=1)
        & (w <= WIDEST_SYMBOL * h)[:, 0]
        & (high >= 1.35 * h[:, 0])
        & (high <= 4.5 * h[:, 0])
        & (np.abs((left + right)[:, 0] / 2 - across - wide / 2) <= slack)
        & (np.abs((y + h / 2)[:, 0] - down - high / 2) <= slack)
    )
