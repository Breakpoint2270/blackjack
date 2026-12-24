"""Finds the words in a part of a picture and says which of them speak of a shuffle.

No general text recognition is needed for that, only one question: is this word "shuffling", "reshuffle",
"new", "shoe" or something of the kind, or any other word? So a whole word is brought to a standard size, no
matter how long it is, and a small network looks at it as if it were a single symbol.

Words are found by what all lettering has in common: spots that are lighter or darker than the ground, of
similar height, side by side at small distances.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from itertools import accumulate
from pathlib import Path

import cv2
import numpy as np

from ..interfaces import Rect
from . import network
from .network import Network

#: Height and width of the standard picture of a word.
SIZE = (24, 96)
SHUFFLE_WORDS = (
    "shuffle", "shuffles", "shuffling", "shuffled", "reshuffle", "reshuffling", "reshuffled",
)  # fmt: skip
#: "New shoe" and "new deck" say the same, but only together.
NEW, FRESH = "new", ("shoe", "deck")
OTHER = "other"
LABELS: tuple[str, ...] = (*SHUFFLE_WORDS, NEW, *FRESH, OTHER)

MODEL = Path(__file__).with_name("data") / "word_model.npz"
_KIND = "blackjack-coach words 1"

#: No line of the letters is thicker than this, and none differs less from the ground.
_PEN, _FAINT = 21, 24
#: Side of the square around a pixel with which it is compared.
_AROUND = 31
#: Lettering between these heights is read. Words are at least so many times as wide as they are high.
_LEAST_HEIGHT, _GREATEST_HEIGHT = 6, 120
_LEAST_LENGTH, _GREATEST_LENGTH = 1.2, 14.0
#: Letters of one line are not further apart than this part of their height.
_WIDEST_SPACE = 1.3
#: A picture with more spots than this holds no banner but a photograph or a pattern.
_MOST_SPOTS = 600


@dataclass(frozen=True, slots=True)
class Word:
    """Something that looks like a word."""

    box: Rect
    picture: np.ndarray  # SIZE, ink is bright


@dataclass(frozen=True, slots=True)
class Phrase:
    """Lettering that speaks of a shuffle."""

    text: str
    box: Rect
    confidence: float


def find_words(picture: np.ndarray) -> list[Word]:
    """Everything in a BGR picture that could be a word, in light and in dark lettering."""
    if min(picture.shape[:2]) < _LEAST_HEIGHT + 2:
        return []
    found: dict[tuple[int, ...], Word] = {}
    for shade, ink in _inks(picture):
        for box in _places_of_words(ink):
            # The same word is often seen in several ways, a pixel larger or smaller. Once is enough.
            place = (box.x // 3, box.y // 3, box.right // 3, box.bottom // 3)
            if place not in found:
                found[place] = Word(box, _standard(shade, ink, box))
    return list(found.values())


def _inks(picture: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Ways to tell lettering from the ground: a grey picture in which ink is bright, and what is ink.

    No single way works for plain text, text in a panel, on patterned cloth, with an outline and with a shadow.
    In trials these three together missed 1 word in 130, the best one alone missed 1 in 18.
    """
    square = np.ones((_AROUND, _AROUND), np.uint8)
    # The colour in which light and dark differ most: red letters on green cloth can be equally bright.
    clearest = picture[:, :, int(picture[::2, ::2].reshape(-1, 3).std(axis=0).argmax())]
    split, _ = cv2.threshold(clearest, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    for shade, ink in ((clearest, clearest > split), (255 - clearest, clearest <= split)):
        yield shade, ink  # brighter than one limit for all
        mean, most = cv2.blur(shade, (_AROUND, _AROUND)), cv2.dilate(shade, square)
        rise = cv2.subtract(most, mean)  # brighter than the surroundings
        yield shade, (shade > mean + 0.35 * rise) & (rise > _FAINT)
    for hat in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):  # thin lines in any colour
        blue, green, red = cv2.split(cv2.morphologyEx(picture, hat, np.ones((_PEN, _PEN), np.uint8)))
        shade = cv2.max(cv2.max(blue, green), red)
        split, _ = cv2.threshold(shade, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        yield shade, shade > max(split, _FAINT)


def shuffle_phrases(picture: np.ndarray, reader: Network) -> list[Phrase]:
    """What a BGR picture says about a shuffle. A phrase can be found twice, in slightly different places."""
    words = find_words(picture)
    if not words:
        return []
    chances = reader.predict_proba(np.stack([w.picture for w in words]))
    labels = list(reader.labels)
    shuffles = chances[:, [labels.index(w) for w in SHUFFLE_WORDS]]
    phrases = [
        Phrase(SHUFFLE_WORDS[int(row.argmax())], word.box, float(row.sum()))
        for word, row in zip(words, shuffles, strict=True)
    ]
    for a, new in zip(words, chances[:, labels.index(NEW)], strict=True):
        if new < 0.3:
            continue
        for fresh in FRESH:
            for b, chance in zip(words, chances[:, labels.index(fresh)], strict=True):
                if chance >= 0.3 and _follows(a.box, b.box):
                    x, y = a.box.x, min(a.box.y, b.box.y)
                    box = Rect(x, y, b.box.right - x, max(a.box.bottom, b.box.bottom) - y)
                    phrases.append(Phrase(f"new {fresh}", box, float(min(new, chance))))
    return phrases


def _places_of_words(ink: np.ndarray) -> list[Rect]:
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
            if box.h >= _LEAST_HEIGHT and _LEAST_LENGTH <= box.w / box.h <= _GREATEST_LENGTH:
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


def _standard(shade: np.ndarray, ink: np.ndarray, box: Rect) -> np.ndarray:
    """The word in the standard size, with bright ink on a dark ground."""
    part = shade[box.y : box.bottom, box.x : box.right]
    spots = ink[box.y : box.bottom, box.x : box.right].astype(np.uint8)
    bright, ground = cv2.mean(part, spots)[0], cv2.mean(part, 1 - spots)[0]
    part = cv2.subtract(part, ground)
    way = cv2.INTER_AREA if box.h > SIZE[0] else cv2.INTER_LINEAR
    small = cv2.resize(part, (SIZE[1], SIZE[0]), interpolation=way)
    return cv2.convertScaleAbs(small, alpha=255 / max(1.0, 1.1 * (bright - ground)))


def _follows(a: Rect, b: Rect) -> bool:
    """Is ``b`` the next word in the line, or the first of the next line?"""
    high = max(a.h, b.h)
    level = min(a.bottom, b.bottom) - max(a.y, b.y)
    if level >= 0.4 * min(a.h, b.h):
        return 0 <= b.x - a.right <= 1.5 * high
    centre = abs(a.center[0] - b.center[0])
    return 0 <= b.y - a.bottom <= 1.2 * high and centre <= max(a.w, b.w)


def save(model: Network, path: Path) -> None:
    network.save(model, path, _KIND)


@cache
def built_in() -> Network:
    """The reader that comes with the app."""
    return network.load(MODEL, _KIND, LABELS, SIZE)
