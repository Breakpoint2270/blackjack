"""Finds the words in a part of a picture and says which of them speak of a shuffle.

No general text recognition is needed for that, only one question: is this word "shuffling", "reshuffle",
"new", "shoe" or something of the kind, or any other word? So a whole word is brought to a standard size, no
matter how long it is, and a small network looks at it as if it were a single symbol.

Words are found by what all lettering has in common: spots that are lighter or darker than the ground, of
similar height, side by side at small distances. There are several ways to tell such spots from the ground, and
none is right for every table. All of them are used, and a word that was found in several ways is judged by all
its pictures together: outlined letters that look like another word in one of them hardly do so in the others.

The network has seen only some of the countless other things that a table may say. One that is new to it can
look like "shuffling" by accident. But such an accident hardly survives when the frame around the letters is
moved a little, while a word that the network knows is still the same word. So whatever seems to speak of a
shuffle is looked at a second time, in several other frames.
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
#: No picture says more clearly than this what a word is or is not.
_LEAST_CHANCE = 1e-4
#: Two finds with so much in common, as a part of what they cover together, are the same word.
_SAME = 0.7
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
    if min(picture.shape[:2]) < _LEAST_HEIGHT + 2:
        return []
    found: list[Word] = []
    for shade, ink in _inks(picture):
        boxes = _places_of_words(ink)
        for box, known in zip(boxes, _known(boxes, found), strict=True):
            look = _standard(shade, ink, box)
            if known is None:
                found.append(Word(box, [look], [(shade, ink)]))
            else:
                known.pictures.append(look)
                known.sources.append((shade, ink))
    return found


def _known(boxes: list[Rect], words: list[Word]) -> list[Word | None]:
    """For each place the word that has been found there before, a few pixels larger or smaller."""
    if not boxes or not words:
        return [None] * len(boxes)
    a, b = (
        np.array([(r.x, r.y, r.right, r.bottom) for r in some]) for some in (boxes, [w.box for w in words])
    )
    sides = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    common = np.maximum(sides, 0).prod(axis=2)
    alike = common / (
        (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1) - common
    )
    # A word and the same word with a full stop can both resemble what is known. Then it is the more similar one.
    best = alike.argmax(axis=1)
    return [
        words[k] if alike[n, k] >= _SAME and alike[:, k].argmax() == n else None for n, k in enumerate(best)
    ]


def _inks(picture: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Ways to tell lettering from the ground: a grey picture in which ink is bright, and what is ink.

    No single way works for plain text, text in a panel, on patterned cloth, with an outline and with a shadow.
    In trials three kinds together missed 1 word in 130, the best one alone missed 1 in 18.
    """
    square = np.ones((_AROUND, _AROUND), np.uint8)
    # The colour in which light and dark differ most: red letters on green cloth can be equally bright.
    clearest = picture[:, :, int(picture[::2, ::2].reshape(-1, 3).std(axis=0).argmax())]
    for shade in (clearest, 255 - clearest):
        split, _ = cv2.threshold(shade, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        ink = shade > split
        yield shade, ink  # brighter than one limit for all
        if ink.any():  # and the brightest of that: a banner that lies over the print on the cloth
            split, _ = cv2.threshold(shade[ink], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            yield shade, shade > split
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
