"""Reads the numbers that a table prints, such as the total beside a hand, "17" or "7/17", or a count, "-3".

Nobody knows the font, the digits may be only ten pixels high, and then they often touch. So a number is not first
cut into characters that are read afterwards. It is cut wherever a character could end, a small network says of each
piece between two cuts which character that is, if any, and the text is the way through the cuts on which all pieces
are characters most surely.

The lettering is found in several ways, see ``lettering``, and each of its views is read. They rarely err alike.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from ..interfaces import Rect
from . import network
from .lettering import View, find_lettering
from .network import Network

#: Height and width of the standard picture of a character. Numbers are brought to this height as a whole.
SIZE = (32, 28)
#: Letters, and pieces that are no whole character or more than one.
OTHER = "other"
LABELS: tuple[str, ...] = (*"0123456789/+-.", OTHER)

MODEL = Path(__file__).with_name("data") / "number_model.npz"
_KIND = "blackjack-coach numbers 1"

#: Numbers are between so many times as wide as they are high.
SHORTEST, LONGEST = 0.25, 6.0
#: A character is at most so many pixels wide at the standard height, and wider ones are squeezed.
_WIDEST, _SQUEEZED = 44, 24
#: A place is thin enough for a cut if on both sides of it there are so many rows more with ink.
_DEPTH = 2.5
#: So few rows with ink at the side of a piece are not part of it.
_DUST = 1.0
#: A number has no more cuts than this, and no character is cut into more pieces.
_MOST_CUTS, _MOST_PIECES = 26, 5
#: A minus stands at most so far in front of a number, and is at least so long and at most so thick, in heights.
_BEFORE, _DASH, _THICK = 0.55, 0.2, 0.3
#: A text that not even one view shows this clearly is not worth mentioning.
_LEAST = 0.05
#: Lettering that lies in other lettering with this share is a part of it, unless the whole is read much less surely.
_INSIDE, _AS_SURE = 0.7, 0.5


@dataclass(frozen=True, slots=True)
class Number:
    """A number as it is printed: digits, and perhaps a stroke, a point or a sign."""

    text: str
    box: Rect
    confidence: float


@dataclass(frozen=True, slots=True)
class Piece:
    """What is between two cuts."""

    #: Numbers of these cuts.
    first: int
    last: int
    #: From where to where it reaches in the picture, without empty rims.
    left: float
    right: float
    look: np.ndarray  # of SIZE


@dataclass(frozen=True, slots=True)
class Line:
    """Lettering in one of its views, cut into everything that could be a character."""

    box: Rect
    pieces: list[Piece]


def read_numbers(picture: np.ndarray, reader: Network | None = None) -> list[Number]:
    """All the numbers in a BGR picture, the surest first. Parts of a number are not mentioned, and no 0 that stands by
    itself: it may as well be the letter O.
    """
    finds = [
        [line for view in found.views if (line := cut_up(view)).pieces]
        for found in find_lettering(picture, SHORTEST, LONGEST)
    ]
    looks = [piece.look for lines in finds for line in lines for piece in line.pieces]
    if not looks:
        return []
    chances = (reader or built_in()).predict_proba(np.stack(looks))
    numbers, start = [], 0
    for lines in finds:
        texts = []
        for line in lines:
            end = start + len(line.pieces)
            texts.append(Number(*_most_likely(line, chances[start:end])))
            start = end
        numbers += _together(texts)
    return [number for number in _without_parts(numbers) if number.text.strip("0")]


def cut_up(view: View) -> Line:
    """The lettering of this view, with everything in it that could be a character."""
    box = _with_minus(view)
    part = view.shade[box.y : box.bottom, box.x : box.right]
    ink = view.ink[box.y : box.bottom, box.x : box.right].astype(np.uint8)
    bright, ground = cv2.mean(part, ink)[0], cv2.mean(part, 1 - ink)[0]
    times = SIZE[0] / box.h
    way = cv2.INTER_AREA if times < 1 else cv2.INTER_LINEAR
    line = cv2.resize(cv2.subtract(part, ground), (max(1, round(box.w * times)), SIZE[0]), interpolation=way)
    line = cv2.convertScaleAbs(line, alpha=255 / max(1.0, 1.1 * (bright - ground)))
    weight = line.sum(axis=0, dtype=np.int64) / 255
    cuts, wide = _cuts(weight), box.w / line.shape[1]
    found = []
    for i, start in enumerate(cuts if len(cuts) <= _MOST_CUTS else ()):
        for j in range(i + 1, min(i + 1 + _MOST_PIECES, len(cuts))):
            there = np.flatnonzero(weight[start : cuts[j]] >= _DUST)
            if len(there) == 0:
                continue
            left, right = start + int(there[0]), start + int(there[-1]) + 1
            if right - left > _WIDEST:
                break
            found.append(Piece(i, j, box.x + left * wide, box.x + right * wide, _look(line[:, left:right])))
    return Line(box, found)


def _with_minus(view: View) -> Rect:
    """The place of the lettering, together with a minus in front of it, which is too low for the finder."""
    box = view.box
    left = max(0, box.x - round((_BEFORE + 0.6) * box.h))
    before = view.ink[box.y : box.bottom, left : box.x].astype(np.uint8)
    if before.size == 0:
        return box
    count, _, stats, _ = cv2.connectedComponentsWithStats(before, connectivity=8)
    for x, y, w, h, _ in stats[1:count].tolist():
        flat = h <= _THICK * box.h and w >= max(_DASH * box.h, 1.5 * h)
        level = 0.3 * box.h <= y + h / 2 <= 0.75 * box.h
        if flat and level and x > 0 and before.shape[1] - (x + w) <= _BEFORE * box.h:
            return Rect(left + x, box.y, box.right - left - x, box.h)
    return box


def _cuts(weight: np.ndarray) -> list[int]:
    """Where a character could end and the next one begin: at both ends, and at every thin place between."""
    rows = weight.tolist()
    cuts, falling, low, high = [0], False, 0, 0
    for x, now in enumerate(rows):
        if falling and now < rows[low]:
            low = x
        elif falling and now >= rows[low] + _DEPTH:
            gap = low
            while rows[gap + 1] <= rows[low] + 0.5:
                gap += 1
            cuts.append((low + gap + 1) // 2)
            falling, high = False, x
        elif not falling and now > rows[high]:
            high = x
        elif not falling and now <= rows[high] - _DEPTH:
            falling, low = True, x
    return [*cuts, len(rows)]


def _look(part: np.ndarray) -> np.ndarray:
    """A piece in the middle of a standard picture."""
    if part.shape[1] > _SQUEEZED:
        part = cv2.resize(part, (_SQUEEZED, SIZE[0]), interpolation=cv2.INTER_AREA)
    look = np.zeros(SIZE, np.uint8)
    left = (SIZE[1] - part.shape[1]) // 2
    look[:, left : left + part.shape[1]] = part
    return look


def _most_likely(line: Line, chances: np.ndarray) -> tuple[str, Rect, float]:
    """The way through the cuts on which all pieces are characters most surely: what they say, and how likely that is."""
    which, sure = chances[:, :-1].argmax(axis=1).tolist(), chances[:, :-1].max(axis=1).tolist()
    best: dict[int, tuple[float, str]] = {0: (1.0, "")}
    # The pieces are in the order of their first cuts, so that all ways to a cut are known before any goes on from it.
    for piece, label, chance in zip(line.pieces, which, sure, strict=True):
        if piece.first in best:
            so_far, text = best[piece.first]
            if so_far * chance > best.get(piece.last, (0.0, ""))[0]:
                best[piece.last] = so_far * chance, text + LABELS[label]
    chance, text = best.get(max(piece.last for piece in line.pieces), (0.0, ""))
    return text, line.box, chance


def _together(readings: Sequence[Number]) -> Iterator[Number]:
    """What the views of the same lettering say, as one reading."""
    votes: dict[str, float] = defaultdict(float)
    for reading in readings:
        votes[reading.text] += reading.confidence
    if not votes:
        return
    text = max(votes, key=votes.__getitem__)
    clearest = max((r for r in readings if r.text == text), key=lambda r: r.confidence)
    if clearest.confidence >= _LEAST:
        yield Number(text, clearest.box, clearest.confidence * votes[text] / sum(votes.values()))


def _without_parts(numbers: Iterable[Number]) -> list[Number]:
    """Without the numbers that are only a part of another one, or the same once more. The surest come first."""
    kept: list[Number] = []
    for number in sorted(numbers, key=lambda n: (-len(n.text), -n.confidence)):
        whole = (k for k in kept if _share(number.box, k.box) >= _INSIDE)
        if not any(k.confidence >= _AS_SURE * number.confidence for k in whole):
            kept.append(number)
    return sorted(kept, key=lambda n: -n.confidence)


def _share(part: Rect, whole: Rect) -> float:
    """How much of the first place lies in the second."""
    wide = min(part.right, whole.right) - max(part.x, whole.x)
    high = min(part.bottom, whole.bottom) - max(part.y, whole.y)
    return max(0, wide) * max(0, high) / (part.w * part.h)


def save(model: Network, path: Path) -> None:
    network.save(model, path, _KIND)


@cache
def built_in() -> Network:
    """The reader that comes with the app."""
    return network.load(MODEL, _KIND, LABELS, SIZE)
