"""Finds the words in a part of a picture and says which of them speak of a shuffle.

No general text recognition is needed for that, only one question: is this word "shuffling", "reshuffle",
"new", "shoe" or something of the kind, or any other word? So a whole word is brought to a standard size, no
matter how long it is, and a small network looks at it as if it were a single symbol.

Words are found by what all lettering has in common: lines that are lighter or darker than what lies right and
left of them, in spots of similar height that stand side by side at small distances.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from ..interfaces import Rect
from . import network
from .network import Network

#: Height and width of the standard picture of a word.
SIZE = (24, 96)
SHUFFLE_WORDS = ("shuffle", "shuffling", "shuffled", "reshuffle", "reshuffling", "reshuffled")
#: "New shoe" and "new deck" say the same, but only together.
NEW, FRESH = "new", ("shoe", "deck")
OTHER = "other"
LABELS: tuple[str, ...] = (*SHUFFLE_WORDS, NEW, *FRESH, OTHER)

MODEL = Path(__file__).with_name("data") / "word_model.npz"
_KIND = "blackjack-coach words 1"

#: No line of the letters is thicker than this, and none differs less from the ground.
_PEN, _FAINT = 21, 24
#: Lettering between these heights is read. Words are at least so many times as wide as they are high.
_LEAST_HEIGHT, _GREATEST_HEIGHT = 6, 120
_LEAST_LENGTH, _GREATEST_LENGTH = 1.2, 14.0
#: Letters belong to one word if the space between them is less than this part of their height. Banners often
#: have wide spaces between the letters, therefore words are formed in two ways.
_SPACES = (0.33, 0.8)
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
    words: list[Word] = []
    for hat in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        # How much lighter or darker each pixel is than its surroundings: panels and shades of the cloth vanish.
        # In the strongest colour, because red letters on green cloth can be equally bright.
        lettering = cv2.morphologyEx(picture, hat, np.ones((_PEN, _PEN), np.uint8)).max(axis=2)
        threshold, _ = cv2.threshold(lettering, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        words += _words_of(lettering, lettering > max(threshold, _FAINT))
    return words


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


def _words_of(lettering: np.ndarray, ink: np.ndarray) -> list[Word]:
    height, width = ink.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count > _MOST_SPOTS:
        return []
    spots = stats[1:]
    x, y, w, h = spots[:, 0], spots[:, 1], spots[:, 2], spots[:, 3]
    inside = (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
    spots = spots[inside & (h >= _LEAST_HEIGHT // 2) & (h <= _GREATEST_HEIGHT)]
    if len(spots) == 0:
        return []
    spots = spots[np.argsort(spots[:, 0], kind="stable")]
    found: dict[tuple[int, int, int, int], Word] = {}
    for space in _SPACES:
        for group in _chains(spots, space):
            left, top = spots[group, 0].min(), spots[group, 1].min()
            right = (spots[group, 0] + spots[group, 2]).max()
            bottom = (spots[group, 1] + spots[group, 3]).max()
            wide, high = int(right - left), int(bottom - top)
            place = (int(left), int(top), wide, high)
            shape_fits = _LEAST_LENGTH <= wide / high <= _GREATEST_LENGTH
            if high < _LEAST_HEIGHT or not shape_fits or place in found:
                continue
            found[place] = Word(Rect(*place), _standard(lettering, ink, *place))
    return list(found.values())


def _chains(spots: np.ndarray, space: float) -> list[np.ndarray]:
    """Groups of spots that stand side by side like letters: indices into ``spots``, sorted by x."""
    x, y, w, h = (spots[:, k].astype(float) for k in range(4))
    right, bottom = x + w, y + h
    tall, short = np.maximum.outer(h, h), np.minimum.outer(h, h)
    gap = np.maximum.outer(x, x) - np.minimum.outer(right, right)
    level = np.minimum.outer(bottom, bottom) - np.maximum.outer(y, y)
    # The dot on an i and full stops are too small to be a link of the chain.
    linked = (gap <= space * tall) & (level >= 0.5 * short) & (short >= 0.3 * tall)
    group = np.arange(len(spots))
    while True:  # everybody takes the smallest number among the neighbours until nothing changes
        smallest = np.where(linked, group[None, :], len(spots)).min(axis=1)
        if (smallest == group).all():
            break
        group = np.minimum(group, smallest)
    return [np.flatnonzero(group == g) for g in np.unique(group)]


def _standard(lettering: np.ndarray, ink: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """The word in the standard size, with bright ink on a dark ground."""
    part, spots = lettering[y : y + h, x : x + w], ink[y : y + h, x : x + w]
    full = float(np.percentile(part[spots], 75))
    part = np.minimum(part.astype(np.float32) / full, 1)
    way = cv2.INTER_AREA if h > SIZE[0] else cv2.INTER_LINEAR
    return (255 * cv2.resize(part, (SIZE[1], SIZE[0]), interpolation=way)).astype(np.uint8)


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
