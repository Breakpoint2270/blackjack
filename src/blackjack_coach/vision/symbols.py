"""Finds the symbols that are printed on light paper: letters, digits, suits, pips.

A symbol is a spot of ink with paper all around. What counts as ink depends on how bright the paper is there,
so dimmed cards and cards in the shadow of others work like any other card. The search runs at several
brightness limits, because no single one is right for thin strokes, for blurred ones, and for symbols that
nearly touch.

Which of the symbols is the rank of a card is decided in ``corners``. This module only gives two hints: does a
symbol look solid, as suits do, and does it belong to a number in the middle of a badge, a chip or a button?
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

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
BLOCK = 4
#: For each brightness of the paper, what is darker is ink. Where there is no paper, everything is.
_LIMITS = [
    np.array([255 if v < MIN_PAPER else round(level * v) for v in range(256)], np.uint8) for level in LEVELS
]
#: Smaller pieces of paper are not looked at more closely, unless they are long: the strips of cards in a fan.
_LEAST_PIECE, _LEAST_STRIP = 12, (9, 30)
#: The outline of a symbol that touches the edge has at most about this many corners.
_NOTCH_POINTS = 120
#: At least so much of the height of a court card's picture is visible.
_LEAST_PICTURE = 20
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
    return cv2.min(cv2.min(b, g, dst=b), r, dst=b)


def symbols_on_paper(dark: np.ndarray) -> Symbols:
    """All symbols surrounded by paper, from a picture made by ``darkness_image``."""
    paper = _paper_brightness(dark)
    # On most tables many rows show nothing but cloth. The picture is searched without them.
    rows, start, end = _where_paper_is(paper)
    dark, paper = dark[rows, start:end], paper[rows, start:end]
    found_boxes, solid, centred = [np.empty((0, 4), int)], [np.empty(0, bool)], [np.empty(0, bool)]
    for limits in _LIMITS if len(rows) else ():
        ink = cv2.compare(dark, cv2.LUT(paper, limits), cv2.CMP_LT) & 1
        spots, pieces, ink = _spots_and_paper(ink)
        if len(spots) == 0:
            continue
        total = cv2.integral(ink)
        beside = _beside_pictures(ink, spots)
        spots = _letters(spots)
        spots = spots[_ink_around(total, spots) < 0.45]
        spots = np.concatenate([spots, _letters(beside)])
        found = np.concatenate([spots, _tens(spots), _tens_that_touch(dark, spots)])
        is_solid, is_free = _is_solid(total, found), _ink_around(total, found) < 0.55
        in_the_middle = _in_the_middle(found, spots[~is_solid[: len(spots)]], pieces)
        found_boxes.append(found[is_free])
        solid.append(is_solid[is_free])
        centred.append(in_the_middle[is_free])
    # Of a small "10" the two shapes may be found at different limits only.
    letters = np.concatenate(found_boxes)[~np.concatenate(solid)]
    found_boxes.append(_tens(letters[np.unique(_rounded(letters), return_index=True)[1]]))
    solid.append(np.zeros(len(found_boxes[-1]), bool))
    centred.append(solid[-1])
    everything = np.concatenate(found_boxes)
    everything[:, 0] += start
    everything[:, 1] = rows[everything[:, 1]]
    # The same symbol at different limits differs by a pixel or so. Keep the first, from the highest limit.
    _, first, same, times = np.unique(
        _rounded(everything), return_index=True, return_inverse=True, return_counts=True
    )
    solid_times, centred_times = (
        np.bincount(same, np.concatenate(hints), len(first)) for hints in (solid, centred)
    )
    boxes = everything[first]
    maybe_solid = boxes[solid_times > 0]
    symbols = Symbols(
        boxes,
        solid=solid_times == times,
        hollow=~(_like_any(boxes, maybe_solid) | _inside_any(boxes, maybe_solid)),
        centred=_like_any(boxes, boxes[centred_times > 0]),
    )
    return symbols[np.argsort(first)]


def _rounded(boxes: np.ndarray) -> np.ndarray:
    """A number for each box, the same for boxes that differ by a pixel or so."""
    ends = boxes[:, :2] + boxes[:, 2:]
    return _keys(np.round(np.column_stack([boxes[:, :2] * 0.5 + 0.25, ends * 0.5])).astype(int))


def _keys(boxes: np.ndarray) -> np.ndarray:
    """A number for each row. Rows with larger first values have larger numbers."""
    a, b, c, d = boxes.T
    return ((a << 45) | (b << 30)) | ((c << 15) | d)


def _like_any(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Is each symbol the same thing as one of the others or a part of it, of about the same height?"""
    x, y, w, h = (v[:, None] for v in boxes.astype(np.int32).T)
    left, top, wide, high = (v[None, :] for v in others.astype(np.int32).T)
    across = np.minimum(x + w, left + wide) - np.maximum(x, left)
    down = np.minimum(y + h, top + high) - np.maximum(y, top)
    shared = across.clip(0) * down.clip(0) >= 0.5 * np.minimum(w * h, wide * high)
    return (shared & (np.abs(h - high) <= 0.25 * high)).any(axis=1)


def _inside_any(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Does each symbol lie within one of the others? A lobe of a club can look like a digit."""
    start, end = boxes[:, None, :2], (boxes[:, :2] + boxes[:, 2:])[:, None]
    first, last = others[None, :, :2], (others[:, :2] + others[:, 2:])[None]
    return ((start >= first - 1) & (end <= last + 1)).all(axis=2).any(axis=1)


def _where_paper_is(paper: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Numbers of the rows with paper in them, and the first and the last column. A few more on both sides keep
    apart what is not together."""
    is_paper = paper[::BLOCK, ::BLOCK] >= MIN_PAPER
    blocks, columns = is_paper.any(axis=1), np.flatnonzero(is_paper.any(axis=0))
    if len(columns) == 0:
        return columns, 0, 0
    blocks[1:] |= blocks[:-1].copy()
    blocks[:-1] |= blocks[1:].copy()
    rows = np.flatnonzero(np.repeat(blocks, BLOCK)[: len(paper)])
    return rows, max(0, int(columns[0]) - 2) * BLOCK, (int(columns[-1]) + 3) * BLOCK


def brightness_in_blocks(dark: np.ndarray) -> np.ndarray:
    """How bright the picture is at each place without the small dark things there, such as print on paper. There is one
    value for each block of ``BLOCK`` x ``BLOCK`` pixels."""
    # Strokes and gaps are closed if they are narrower than about 28 pixels.
    small = cv2.dilate(dark, np.ones((BLOCK, BLOCK), np.uint8), anchor=(0, 0))[::BLOCK, ::BLOCK]
    return cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def darkest_in_blocks(dark: np.ndarray) -> np.ndarray:
    """How bright the darkest pixel of each block is."""
    return cv2.erode(dark, np.ones((BLOCK, BLOCK), np.uint8), anchor=(0, 0))[::BLOCK, ::BLOCK]


def _paper_brightness(dark: np.ndarray) -> np.ndarray:
    """The same for each pixel."""
    height, width = dark.shape
    large = cv2.resize(brightness_in_blocks(dark), None, fx=BLOCK, fy=BLOCK, interpolation=cv2.INTER_NEAREST)
    return large[:height, :width]


# --------------------------------------------------------------------------------------------------
# Connected spots of ink
# --------------------------------------------------------------------------------------------------


def _spots_and_paper(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes of connected ink, boxes of the pieces of paper, and the ink. Symbols that touch the edge of the paper
    are separated from it in the ink."""
    # The outside of the picture counts as ink, so that each piece of paper is a hole in the ink.
    ink = cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    outlines, boxes, length, is_hole = _outlines(ink)
    pieces = boxes[is_hole] + (0, 0, -2, -2)  # their outlines run on the ink around them
    narrow, long = pieces[:, 2:].min(axis=1), pieces[:, 2:].max(axis=1)
    large = (narrow >= _LEAST_PIECE) | ((narrow >= _LEAST_STRIP[0]) & (long >= _LEAST_STRIP[1]))
    sheets = [outlines[n] for n in np.flatnonzero(is_hole)[large]]
    if sheets:
        _cut_from_edges(ink, sheets)
        _, boxes, length, is_hole = _outlines(ink)
    spots = boxes[~is_hole & (length > 3)] - (1, 1, 0, 0)
    height, width = ink.shape
    x, y, w, h = spots.T  # what touches the border of the picture is cut off
    spots = spots[(x >= 0) & (y >= 0) & (x + w <= width - 2) & (y + h <= height - 2)]
    return spots, pieces[narrow >= _LEAST_PIECE], ink[1:-1, 1:-1]


def _letters(boxes: np.ndarray) -> np.ndarray:
    """Those with the size of a letter, or of a "10" and a suit that touch."""
    _, _, w, h = boxes.T
    return boxes[(h >= MIN_HEIGHT) & (h <= MAX_HEIGHT) & (w >= 2) & (w <= _WIDEST_BLOB * h)]


def _beside_pictures(ink: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """The parts of ranks that touch the picture of a court card, up to the picture.

    Both together are one large spot. The frame of the picture, or the robe if there is no frame, is like a wall
    in it, and the rank stands to the left of that, near the upper end. In a fan there may be nothing more to see
    of the picture than its frame.
    """
    found = [np.empty((0, 4), int)]
    _, _, w, h = spots.T
    pictures = (h >= _LEAST_PICTURE) & (h <= 4 * MAX_HEIGHT) & (w >= 0.1 * h) & (w <= 4 * h)
    for left, top, wide, high in spots[pictures].tolist():
        part = wide // 2 if wide >= 0.4 * high else wide
        columns = cv2.reduce(ink[top : top + high, left : left + part], 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S)
        wall = int((columns[0] >= 0.45 * high).argmax())
        if wall < 3 or _longest_run(ink[top : top + high, left + wall]) < 0.4 * high:
            continue  # there is none, or nothing to the left of it
        beside = ink[top : top + round(0.45 * high), left : left + wall]
        _, _, parts, _ = cv2.connectedComponentsWithStats(beside, connectivity=8)
        touching = (parts[1:, 0] + parts[1:, 2] == wall) & (parts[1:, 1] + parts[1:, 3] < len(beside))
        found.append(parts[1:][touching, :4] + np.array([left, top, 0, 0]))
    return np.concatenate(found)


def _longest_run(line: np.ndarray) -> int:
    """The largest number of ones in a row."""
    ends = np.flatnonzero(np.diff(line, prepend=0, append=0))
    return int(np.diff(ends)[::2].max(initial=0))


def _outlines(spots: np.ndarray) -> tuple[Sequence[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """The outlines of all connected spots in a black and white picture and of the holes in them. For each: its
    points, the box around it, the number of points, and whether it is a hole."""
    found, tree = cv2.findContours(spots, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not found:
        return (), np.empty((0, 4), int), np.empty(0, int), np.empty(0, bool)
    points = np.concatenate(found)[:, 0]
    length = np.fromiter(map(len, found), int, len(found))
    first = np.cumsum(length) - length
    least, most = np.minimum.reduceat(points, first), np.maximum.reduceat(points, first)
    return found, np.column_stack([least, most - least + 1]).astype(int), length, tree[0, :, 3] >= 0


def _cut_from_edges(ink: np.ndarray, sheets: list[np.ndarray]) -> None:
    """Separates symbols from the edges of the paper if they touch them. ``sheets`` are the outlines of the paper.

    An index may stand right at the edge of its card, and in a tight fan the next card may cover a part of a
    rank. Such a symbol is a notch in the outline of the paper. A line of paper is drawn across.
    """
    # Reversed, all the outlines run the other way round, with the paper on the left.
    points = np.concatenate(sheets[::-1]).reshape(-1, 2)[::-1].astype(int)
    length = np.array([len(sheet) for sheet in sheets])
    corners = _filled_corners(points, length, ink)
    lines = [line for corner in corners for line in pairwise(corner)]
    lines += _notches_in_straight_edges(points, length)
    ink.reshape(-1)[_gaps_in_outermost_edges(points, length, ink)] = 0
    for start, end in lines:
        cv2.line(ink, start, end, 0, 1)
    for start, end in _notches_in_round_corners(sheets):
        if not any(_near(start, a) and _near(end, b) for c in corners for a, b in (c[::2], c[::-2])):
            cv2.line(ink, start, end, 0, 1, cv2.LINE_4)  # nothing slips through between two of its pixels


def _near(a: list[int], b: list[int]) -> bool:
    return abs(a[0] - b[0]) <= 2 and abs(a[1] - b[1]) <= 2


#: The ends of a line.
_Line = tuple[list[int], list[int]]


def _gaps_in_outermost_edges(points: np.ndarray, length: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """The places where nothing but ink interrupts one of the four sides of a piece of paper, as numbers of pixels.

    ``points`` are the outlines of all pieces, one after the other, and ``length`` tells how many belong to each.
    """
    x, y = points.T
    which, first = np.repeat(np.arange(len(length)), length), np.cumsum(length) - length
    pixels, width = ink.reshape(-1), ink.shape[1]
    found = [np.empty(0, int)]
    for across, along, side in ((y, x, 1), (y, x, -1), (x, y, 1), (x, y, -1)):
        edge = side * np.minimum.reduceat(side * across, first)
        on_edge = np.flatnonzero(np.abs(across - edge[which]) <= 1)
        on_edge = on_edge[np.argsort(which[on_edge] * 100_000 + along[on_edge])]
        a, b = on_edge[:-1], on_edge[1:]
        gap = along[b] - along[a]
        near = (which[a] == which[b]) & (gap >= 1) & (gap <= WIDEST_SYMBOL * MAX_HEIGHT)
        if not near.any():
            continue
        a, count = a[near], gap[near] + 1
        # The outline runs on the ink around the paper, the edge itself is one further in.
        line, (row, column) = edge[which[a]] + side, (width, 1) if across is y else (1, width)
        ends = np.cumsum(count)
        steps = np.arange(ends[-1]) - np.repeat(ends - count, count)
        places = np.repeat(line * row + along[a] * column, count) + steps * column
        is_ink = pixels[places]
        inked = np.add.reduceat(is_ink, ends - count, dtype=int)
        between = inked - is_ink[ends - count] - is_ink[ends - 1]
        found.append(places[np.repeat((between == count - 2) & (inked > 0), count)])
    return np.concatenate(found)


def _filled_corners(points: np.ndarray, length: np.ndarray, ink: np.ndarray) -> list[tuple[list[int], ...]]:
    """The edges in the upper corners of each piece of paper if a symbol fills the corner, as three points: where
    the symbol ends on the upper edge, the corner, and where it ends on the other edge.

    The outline comes along the upper edge from the right, turns down at the left edge, and comes up again at the
    right one. What it leaves out in a corner is little if the corner is just round, and a full rectangle if the
    next card begins higher up.
    """
    x, y = points.T
    first = np.cumsum(length) - length
    which, place = np.repeat(np.arange(len(length)), length), np.arange(len(points))
    left, right = np.minimum.reduceat(x, first), np.maximum.reduceat(x, first)
    upper, lower = np.minimum.reduceat(y, first), np.maximum.reduceat(y, first)
    on_top = y <= upper[which] + 1
    found = []
    for side, limit in ((1, left), (-1, right)):
        far = 1_000_000
        # Where the upper edge ends, and from there on the way round the corner the first point of the side.
        top = np.minimum.reduceat(np.where(on_top, side * x * far + place, far**2), first) % far
        steps = side * (place - top[which]) % length[which]
        near = np.abs(x - limit[which]) <= 1
        down = np.minimum.reduceat(np.where(near, steps * far + place, far**2), first) % far
        wide, high = np.abs(x[top] - limit), y[down] - upper
        good = (np.minimum(wide, high) >= 3) & (wide <= WIDEST_SYMBOL * MAX_HEIGHT) & (high <= MAX_HEIGHT)
        # How far down the outline goes on that way. For a tall piece it is the upper half at most.
        on_way = steps <= steps[down][which]
        deep, tall = np.maximum.reduceat(np.where(on_way, y, 0), first) - upper + 1, lower - upper
        good &= (deep > MIN_HEIGHT) & (deep <= np.where(right - left > tall, 0.95, 0.5) * tall)
        for n in np.flatnonzero(good).tolist():
            corner = [int(limit[n]) + side, int(upper[n]) + 1]
            upper_end, side_end = [int(x[top[n]]), corner[1]], [corner[0], int(y[down[n]])]
            way = first[n] + (top[n] - first[n] + side * np.arange(steps[down[n]] + 1)) % length[n]
            ring = np.vstack([points[way], [[limit[n], upper[n]]]]).astype(np.int32)
            x0, y0, across, _ = cv2.boundingRect(ring)
            # The outline runs on the ink around the paper: the upper side of the ring and the one at the side of
            # the card do not belong to the symbol.
            x0, y0 = x0 + (side > 0), y0 + 1
            here = ink[y0 : y0 + deep[n] - 1, x0 : x0 + across - 1]
            inside = np.zeros_like(here)
            cv2.fillPoly(inside, [ring - (x0, y0)], 1)
            size = np.count_nonzero(inside)
            if not 0.6 * wide[n] * high[n] <= size <= 0.92 * inside.size:
                continue
            if np.count_nonzero(here > inside) > 0.1 * size:
                continue  # it is the next card and its shadow that enclose another symbol
            start, end = sorted((int(limit[n]), upper_end[0]))
            above, beside = ink[upper[n], start : end + 1], ink[upper[n] : side_end[1] + 1, limit[n]]
            if above.all() and beside.all():  # paper in there is enclosed by the symbol
                found.append((upper_end, corner, side_end))
    return found


def _notches_in_straight_edges(points: np.ndarray, length: np.ndarray) -> list[_Line]:
    """Places where a horizontal or vertical edge is interrupted and goes on in the same line.

    The arms of a K interrupt the edge of its stem, too. But an edge of the paper is much longer than what
    interrupts it, or it is the outermost one.
    """
    which, starts = np.repeat(np.arange(len(length)), length), np.cumsum(length) - length
    first, length = starts[which], length[which]
    place = np.arange(len(points)) - first  # number of the point in its outline
    ahead = points[first + (place + 1) % length] - points  # OpenCV gives only the ends of straight lines
    found = []
    for along in (0, 1):  # horizontal edges, then vertical ones
        across = 1 - along
        line = points[:, across]
        # All the parts of an edge that lie in one line, give or take a pixel, count together.
        run = np.where(ahead[:, across] == 0, ahead[:, along], 0)
        key = 2 * (which * (int(line.max()) + 3) + line + 1) + (run > 0)
        total = np.bincount(key, np.abs(run), int(key.max()) + 3)
        support = total[key - 2] + total[key] + total[key + 2]
        lowest, highest = np.minimum.reduceat(line, starts), np.maximum.reduceat(line, starts)
        outermost = (line <= lowest[which] + 1) | (line >= highest[which] - 1)
        edges = np.flatnonzero((np.abs(run) >= 3) & (outermost | (support >= _LONG_EDGE)))
        # What follows on the end of the edge, and what comes before its start.
        edges, step = np.tile(edges, 2), np.repeat([1, -1], len(edges))
        origin = first[edges] + (place[edges] + (step > 0)) % length[edges]
        after = first[edges] + (place[origin] + step) % length[edges]
        # The paper lies on the left of its outline, seen in the direction of the outline.
        inwards = np.sign(run[edges]) * (-1 if along == 0 else 1)
        turns_in = (line[after] - line[origin]) * inwards >= -1
        edges, step, origin, inwards = (v[turns_in] for v in (edges, step, origin, inwards))
        steps = np.arange(1, _NOTCH_POINTS)
        others = first[edges, None] + (place[origin, None] + step[:, None] * steps) % length[edges, None]
        depth = (line[others] - line[origin, None]) * inwards[:, None]
        # The notch ends where the outline comes back to the line or crosses it, for instance because the
        # corner of the next card is round.
        back = (np.maximum.accumulate(depth, axis=1) >= MIN_HEIGHT - 2) & (depth <= 1)
        back &= np.minimum.accumulate(depth, axis=1) >= -2
        end = back.argmax(axis=1)
        goal = points[others[np.arange(len(edges)), end], along]
        gone = (goal - points[origin, along]) * np.sign(run[edges]) * step
        good = (
            back.any(axis=1)
            & (steps[end] < length[edges])
            & (gone >= 2)
            & (gone <= WIDEST_SYMBOL * MAX_HEIGHT)
            & (outermost[edges] | (support[edges] >= 1.5 * gone))
        )
        here = points[origin[good]]
        here[:, across] += inwards[good]  # the outline runs on the ink around the paper
        there = here.copy()
        there[:, along] = goal[good]
        found += zip(here.tolist(), there.tolist(), strict=True)
    return found


def _notches_in_round_corners(outlines: list[np.ndarray]) -> list[_Line]:
    """Places where something small interrupts the outline in the upper left corner, which is where a rank stands.

    Elsewhere it is hardly ever the edge of a card that is interrupted. The paper between a K and the pip beside it
    has the arms of the K in its outline.
    """
    reach, found = 2 * MIN_HEIGHT, []
    for outline in outlines:
        try:
            notches = cv2.convexityDefects(outline, cv2.convexHull(outline, returnPoints=False))
        except cv2.error:  # the outline crosses itself
            continue
        if notches is None:
            continue
        left, top, _, _ = cv2.boundingRect(outline)
        points = outline.reshape(-1, 2).tolist()
        for start, end, _, depth in notches.reshape(-1, 4).tolist():
            (x0, y0), (x1, y1) = points[start], points[end]
            if (
                depth >= 256 * (MIN_HEIGHT - 2)
                and max(abs(x1 - x0), abs(y1 - y0)) <= reach
                and (x1 - x0) * (y1 - y0) <= 0
                and min(x0, x1) <= left + reach
                and min(y0, y1) <= top + reach
            ):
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
    # If both begin and end at about the same height, none is much taller than the other.
    one, zero = _may_follow(boxes, 1.5 * h + 3)
    tall = np.maximum(h[one], h[zero])
    level = (np.abs(y[one] - y[zero]) <= 0.16 * tall + 1) & (
        np.abs((y + h)[one] - (y + h)[zero]) <= 0.16 * tall + 1
    )
    shaped = (w <= 0.78 * h)[one] & (w <= WIDEST_SYMBOL * h)[zero] & (w >= 0.18 * h)[zero]
    both = _follows(boxes, one, zero, tall) & level & shaped
    one, zero = one[both], zero[both]
    left, top = x[one], np.minimum(y[one], y[zero])
    right, bottom = (x + w)[zero], np.maximum((y + h)[one], (y + h)[zero])
    return np.column_stack([left, top, right - left, bottom - top])


def _tens_that_touch(dark: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The same if the "0" touches a pip or a suit, so that the two were found as one symbol."""
    if len(boxes) < 2:
        return np.empty((0, 4), int)
    x, y, w, h = boxes.T
    ones, blobs = _may_follow(boxes, h)
    tall = h[ones]
    overlap = np.minimum((y + h)[ones], (y + h)[blobs]) - np.maximum(y[ones], y[blobs])
    narrow = (w <= 0.6 * h)[ones] & (overlap >= 0.8 * tall)
    too_big = ((w[blobs] > 0.9 * tall) & (w[blobs] <= 6 * tall)) | (h[blobs] > 1.2 * tall)
    both = _follows(boxes, ones, blobs, tall) & narrow & too_big
    out = []
    for one, blob in zip(ones[both], blobs[both], strict=True):
        top, bottom = y[one], y[one] + h[one]
        end = min(x[blob] + w[blob], x[blob] + 2 * h[one])
        for cut in thin_places(255.0 - dark[top:bottom, x[blob] : end], max(2, h[one] // 3), 2):
            out.append((x[one], top, x[blob] + cut - x[one], bottom - top))
    return np.array(out, int).reshape(-1, 4)


def _follows(boxes: np.ndarray, one: np.ndarray, other: np.ndarray, tall: np.ndarray) -> np.ndarray:
    """Does the second symbol of each pair stand right behind the first, as in a number?"""
    x, w = boxes[:, 0], boxes[:, 2]
    gap = x[other] - (x + w)[one]
    return (gap >= -np.maximum(2, 0.1 * tall)) & (gap <= 0.42 * tall)


def _may_follow(boxes: np.ndarray, tall: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All pairs of which that can be true, if the taller of the two is not taller than ``tall`` for each first one.

    A page of text has thousands of letters, so not every one can be compared with every other."""
    x, end = boxes[:, 0], boxes[:, 0] + boxes[:, 2]
    order = np.argsort(x, kind="stable")
    first = np.searchsorted(x[order], end - np.maximum(2, 0.1 * tall), "left")
    last = np.searchsorted(x[order], end + 0.42 * tall, "right")
    count = last - first
    one = np.repeat(np.arange(len(x)), count)
    number = np.arange(len(one)) - np.repeat(np.cumsum(count) - count, count)
    other = order[np.repeat(first, count) + number]
    by_number = np.lexsort((other, one))
    return one[by_number], other[by_number]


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
    paper_x, paper_y, paper_w, paper_h = (v[None, :] for v in pieces.T)
    around = (paper_x < x) & (paper_y < y) & (paper_x + paper_w > x + w) & (paper_y + paper_h > y + h)
    across, down, wide, high = pieces[np.where(around, paper_w * paper_h, np.inf).argmin(axis=1)].T[..., None]
    slack = 1.5 + 0.06 * h
    fits = (
        around.any(axis=1, keepdims=True)
        & (w <= WIDEST_SYMBOL * h)
        & (high >= 1.35 * h)
        & (high <= 4.5 * h)
        & (np.abs(y + h / 2 - down - high / 2) <= slack)
    )[:, 0]
    x, y, w, h = (v[fits] for v in (x, y, w, h))
    next_x, next_y, next_w, next_h = (v[None, :] for v in letters.T)
    in_line = (np.abs(next_y + next_h - y - h) <= 0.25 * h) & (next_h >= 0.5 * h) & (next_h <= 1.5 * h)
    left, right = x.astype(float), (x + w).astype(float)
    for _ in range(4):  # one letter more at each end every time
        near = in_line & (next_x <= right + 0.4 * h) & (next_x + next_w >= left - 0.4 * h)
        left = np.minimum(left, np.where(near, next_x, np.inf).min(axis=1, keepdims=True))
        right = np.maximum(right, np.where(near, next_x + next_w, 0).max(axis=1, keepdims=True))
    middle = np.abs((left + right) / 2 - (across + wide / 2)[fits]) <= slack[fits]
    fits[fits] = middle[:, 0] & near.any(axis=1)
    return fits
