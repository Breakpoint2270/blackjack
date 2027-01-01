"""Finds the words in a part of a picture and says which of them speak of a shuffle.

No general text recognition is needed for that, only one question: is this word "shuffling", "reshuffle",
"new", "shoe" or something of the kind, or any other word? So a whole word is brought to a standard size, no
matter how long it is, and a small network looks at it as if it were a single symbol.

Words are found in several ways, and a word is judged by all its pictures together: outlined letters that look
like another word in one of them hardly do so in the others.

The network has seen only some of the countless other things that a table may say. One that is new to it can
look like "shuffling" by accident. But such an accident hardly survives when the frame around the letters is
moved a little, while a word that the network knows is still the same word. So whatever seems to speak of a
shuffle is looked at a second time, in several other frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from ..interfaces import Rect
from . import network
from .lettering import find_lettering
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

#: Words are between so many times as wide as they are high.
_LEAST_LENGTH, _GREATEST_LENGTH = 1.2, 14.0
#: No picture says more clearly than this what a word is or is not.
_LEAST_CHANCE = 1e-4
#: From this chance on a word is worth a second look.
_PROMISING = 0.3
#: Other frames for the second look: how far the left, upper, right and lower side are moved, in heights.
_FRAMES = (
    (-0.12, 0.0, 0.12, 0.0),
    (0.12, 0.0, -0.12, 0.0),
    (0.0, -0.1, 0.0, 0.1),
    (0.0, 0.08, 0.0, -0.08),
    (-0.12, -0.1, 0.12, 0.1),
    (0.1, 0.08, -0.1, -0.08),
    (0.2, 0.0, 0.2, 0.0),
    (-0.2, 0.0, -0.2, 0.0),
)
#: In so many of these frames even a real word may be hard to read.
_POOR_FRAMES = 3
#: What only so many of the ways to find lettering show as a word is often a piece of one, or a few run together. It
#: speaks of a shuffle by accident ten times more often than its picture alone suggests.
_FEW_WAYS, _ACCIDENTS = 2, 10.0


@dataclass(frozen=True, slots=True)
class Word:
    """Something that looks like a word."""

    box: Rect
    #: One of SIZE for each way in which it was found, ink is bright.
    pictures: list[np.ndarray]
    #: What these were cut from: a grey picture in which ink is bright, and what is ink.
    sources: list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True, slots=True)
class Phrase:
    """Lettering that speaks of a shuffle."""

    text: str
    box: Rect
    confidence: float


def find_words(picture: np.ndarray) -> list[Word]:
    """Everything in a BGR picture that could be a word, in light and in dark lettering."""
    return [
        Word(
            found.box,
            [_standard(view.shade, view.ink, view.box) for view in found.views],
            [(view.shade, view.ink) for view in found.views],
        )
        for found in find_lettering(picture, _LEAST_LENGTH, _GREATEST_LENGTH)
    ]


def shuffle_phrases(picture: np.ndarray, reader: Network) -> list[Phrase]:
    """What a BGR picture says about a shuffle. A phrase can be found twice, in slightly different places."""
    words = find_words(picture)
    if not words:
        return []
    chances = reader.predict_proba(np.stack([look for w in words for look in w.pictures]))
    first = np.cumsum([0, *(len(w.pictures) for w in words[:-1])])
    labels = list(reader.labels)

    def likely(*wanted: str) -> list[float]:
        """For each word the chance that it is one of these."""
        columns = [labels.index(w) for w in wanted]
        at_first = _together(chances[:, columns].sum(axis=1), first)
        return [
            min(chance, _at_second_sight(word, columns, reader)) if chance >= _PROMISING else chance
            for word, chance in zip(words, at_first, strict=True)
        ]

    def lone(word: Word, chance: float) -> float:
        return chance if len(word.pictures) > _FEW_WAYS else chance / (chance + _ACCIDENTS * (1 - chance))

    each = chances[:, [labels.index(w) for w in SHUFFLE_WORDS]]
    which = np.add.reduceat(each, first).argmax(axis=1)
    phrases = [
        Phrase(SHUFFLE_WORDS[w], word.box, lone(word, chance))
        for w, word, chance in zip(which, words, likely(*SHUFFLE_WORDS), strict=True)
    ]
    fresh_ones = {fresh: likely(fresh) for fresh in FRESH}
    for a, new in zip(words, likely(NEW), strict=True):
        if new < _PROMISING:
            continue
        for fresh, chances_of_it in fresh_ones.items():
            for b, chance in zip(words, chances_of_it, strict=True):
                if chance >= _PROMISING and _follows(a.box, b.box):
                    x, y = a.box.x, min(a.box.y, b.box.y)
                    box = Rect(x, y, b.box.right - x, max(a.box.bottom, b.box.bottom) - y)
                    phrases.append(Phrase(f"new {fresh}", box, min(new, chance)))
    return phrases


def _at_second_sight(word: Word, columns: list[int], reader: Network) -> float:
    """How likely it is one of the words in these columns if the frame around it is moved a little."""
    views = [
        _standard(shade, ink, _reframed(word.box, sides, shade.shape))
        for sides in _FRAMES
        for shade, ink in word.sources
    ]
    chances = reader.predict_proba(np.stack(views))[:, columns].sum(axis=1)
    return sorted(_together(chances, np.arange(0, len(views), len(word.sources))))[_POOR_FRAMES]


def _reframed(box: Rect, sides: tuple[float, ...], size: tuple[int, ...]) -> Rect:
    left, top, right, bottom = (round(side * box.h) for side in sides)
    x, y = max(0, box.x + left), max(0, box.y + top)
    return Rect(x, y, min(size[1], box.right + right) - x, min(size[0], box.bottom + bottom) - y)


def _together(chances: np.ndarray, first: np.ndarray) -> list[float]:
    """One chance for each word out of those for its pictures, which begin at ``first``: the mean of the odds.

    That is, their geometric mean, so that a single picture can neither convince nor spoil everything.
    """
    odds = np.log((chances + _LEAST_CHANCE) / (1 - chances + _LEAST_CHANCE))
    mean = np.add.reduceat(odds, first) / np.diff([*first, len(odds)])
    return ((1 + 2 * _LEAST_CHANCE) / (1 + np.exp(-mean)) - _LEAST_CHANCE).tolist()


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
