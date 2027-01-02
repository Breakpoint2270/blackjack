"""Finds the table anywhere on the screens, also if it is drawn larger or smaller than it was.

``TableMemory`` follows a window that has been moved. It compares pixel by pixel, which is quick and exact, but only
works near the old place and as long as nothing has changed its size. This one compares small patches of print that can
be told at any size (SIFT). It is used when the table is not where it was: after the browser has been opened in
another place, after the page has been scrolled, or with another zoom.

A few patches look alike by chance. So what is found has to have the same shape as the table, and patches from all over
the table have to fit it, or most parts that have something printed on them have to look right there. Other cards lie on
the table by then, and there may be a message across it. A table without print cannot be found.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Iterable

import cv2
import numpy as np

from ..interfaces import Rect
from .memory import TableLook

#: Pictures are made smaller before they are compared, so that the table is not larger than this, but the screen need
#: not be smaller than that. All of the screen has no more pixels than the last one.
_TABLE_SIDE, _SCREEN_SIDE, _SCREEN_AREA = 900, 1600, 3_500_000
#: The screen is gone through in tiles that are no larger than this, for all at once would take up to 2 GB of memory. So
#: much of what lies around a tile is looked at with it. What was found in so many tiles is kept: most of a screen that
#: somebody reads stays as it is.
_TILE, _AROUND, _KEPT = 1024, 48, 32
#: At most so many patches of the table are compared, and so many of each square of the screen with such a side. The
#: clearest of the whole screen would all be letters if a page of text lies beside the table. The paler the print may
#: be, the lower the last one.
_TABLE_PATCHES, _SQUARE_PATCHES, _SQUARE, _PALE = 1500, 60, 128, 0.025
#: A patch is known again if it is so much more like one on the screen than like the second best.
_CLEARLY = 0.75
#: So many of them have to lie as on the table, to so many pixels.
_LEAST_PATCHES, _EXACTLY = 8, 4.0
#: Two patches say where the table would be and how large. So many pairs are tried, and only those that are at least so
#: many pixels apart.
_TRIES, _APART = 3000, 15.0
#: The table may be drawn at so many times its size.
_SMALLER, _LARGER = 0.4, 2.6
#: Up to this it is the same size.
_SAME_SIZE = 0.008
#: The table is divided into so many columns and rows. Print is where the brightness changes by so many levels from one
#: pixel to the next, and a part counts if so many of its pixels are print.
_COLUMNS, _ROWS = 6, 4
_EDGE, _LEAST = 5.0, 25
#: It is the table if so many patches fit in each of so many parts, and those that fit are spread over so much of its
#: width and height. In 1,200 pictures of other tables, no more than three parts had as many.
_IN_A_PART, _IN_PARTS, _SPREAD = 3, 4, 0.5
#: Print is still there if the brightness changes in the same direction, give or take this cosine, and by so much of it.
#: So much of the print of a part has to be there. What lies beside it, such as a card, does not matter. The pictures
#: are blurred that much before.
_SAME_WAY, _FAINTEST, _FITS, _SOFT = 0.8, 0.25, 0.6, 1.2
#: It is another one if so much of all print is missing where nothing but the bare table is seen: the colour that is the
#: most usual one in a square with such a side around it, give or take so many levels. Another game of the same maker may
#: have the same felt, and its chips and buttons may look the same and lie at the same places. So it was with 73 of 308,
#: but of these, six in seven had more than that missing. The table itself never had, once it had been watched for 15 s:
#: what changes on it is forgotten by then.
_MISSING, _SIDE, _LIKE_IT = 0.16, 41, 20
#: Or so many parts have to be there, and more than that share of all that are printed and visible, or so much of all
#: print. They may not all lie so close together that one thing could be in all of them, such as a card with its back up:
#: the first and the last of them are at least so many columns or rows apart.
_LEAST_PARTS, _HALF, _MOST_PRINT, _ACROSS = 3, 0.5, 0.6, 2


_NOTHING = np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)


class TableFinder:
    """Looks for one table. To be used from one thread."""

    def __init__(self, look: TableLook, *, cards_on_it: bool = False) -> None:
        """Are there cards in the picture of the table, and is it not known where? Then it says little that something is
        missing."""
        self._high, self._wide = look.picture.shape[:2]
        self._shrink = min(1.0, _TABLE_SIDE / max(self._high, self._wide))
        self._table = _grey(look.picture, self._shrink)
        self._bare = cv2.medianBlur(_small(look.picture, self._shrink), _SIDE).astype(np.int16)
        self._known = _shrunk(look.known, self._table.shape)
        self._slopes = _slopes(self._table)
        self._steep = np.hypot(*self._slopes)
        self._print = (self._steep >= _EDGE) & self._known
        self._most_missing = (1.0 if cards_on_it else _MISSING) * np.count_nonzero(self._print)
        self._spots, self._patches = _patches(self._table, self._known, _TABLE_PATCHES)
        self._tiles: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def can_be_found(self) -> bool:
        """Is enough printed on it?"""
        return len(self._spots) >= _LEAST_PATCHES

    def find(self, screen: np.ndarray, covered: Iterable[Rect] = ()) -> Rect | None:
        """Where the table is in this picture of a screen, which has ``covered`` places that show our own windows."""
        if not self.can_be_found:
            return None
        high, wide = screen.shape[:2]
        shrink = min(
            1.0, max(self._shrink, _SCREEN_SIDE / max(high, wide)), (_SCREEN_AREA / (high * wide)) ** 0.5
        )
        grey, seen = _grey(screen, shrink), np.ones(screen.shape[:2], bool)
        for place in covered:
            seen[max(0, place.y) : max(0, place.bottom), max(0, place.x) : max(0, place.right)] = False
        seen = _shrunk(seen, grey.shape)
        spots, patches = self._patches_on(grey, seen)
        found = self._shape(spots, patches)
        if found is None:
            return None
        found, fitting = found
        # In pixels of the two pictures as they were.
        times, x, y = found[0] * self._shrink / shrink, found[1] / shrink, found[2] / shrink
        if not _SMALLER <= times <= _LARGER:
            return None
        part, there, missing = self._print_on(grey, _small(screen, shrink), seen, *found)
        if np.count_nonzero(missing) > self._most_missing:
            return None
        if not (self._from_all_over(fitting) or _looks_right(part, there)):
            return None
        if abs(times - 1) <= _SAME_SIZE:
            # The middle is known best.
            x += (times - 1) * self._wide / 2
            y += (times - 1) * self._high / 2
            times = 1.0
        return Rect(round(x), round(y), round(times * self._wide), round(times * self._high))

    def _patches_on(self, grey: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Places on the screen that can be told, and what each looks like."""
        rows, columns = (np.linspace(0, side, 1 + math.ceil(side / _TILE)).astype(int) for side in grey.shape)
        spots, patches = [], []
        for (top, bottom), (left, right) in itertools.product(
            itertools.pairwise(rows), itertools.pairwise(columns)
        ):
            y, x = max(0, top - _AROUND), max(0, left - _AROUND)
            tile = np.s_[y : bottom + _AROUND, x : right + _AROUND]
            known = np.zeros_like(seen[tile])
            inner = np.s_[top - y : bottom - y, left - x : right - x]
            known[inner] = seen[tile][inner]
            shown = np.where(seen[tile], grey[tile], 0)
            key = hashlib.blake2b(shown.tobytes() + np.packbits(known).tobytes()).digest()
            there, like = self._tiles[key] = self._tiles.pop(key, None) or _clearest(grey[tile], known)
            spots.append(there + np.float32((x, y)))
            patches.append(like)
        for key in list(self._tiles)[:-_KEPT]:
            del self._tiles[key]
        return np.concatenate(spots), np.concatenate(patches)

    def _shape(
        self, spots: np.ndarray, patches: np.ndarray
    ) -> tuple[tuple[float, float, float], np.ndarray] | None:
        """How many times as large as in the small picture of the table, and where its corner is. And the places on
        the table that were found there."""
        if len(spots) < _LEAST_PATCHES:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(self._patches, patches, k=2)
        same = [best for best, second in pairs if best.distance < _CLEARLY * second.distance]
        if len(same) < _LEAST_PATCHES:
            return None
        here, there = self._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
        shape = _same_shape(here, there)
        if shape is None:
            return None
        times, corner = shape
        fits = _off(here, there, times, corner) <= _EXACTLY
        # Several patches may have found the same place on the screen, and say the same only once.
        _, once = np.unique(there[fits].round(), axis=0, return_index=True)
        if len(once) < _LEAST_PATCHES:
            return None
        return (times, *map(float, corner)), here[fits][once]

    def _from_all_over(self, fitting: np.ndarray) -> bool:
        """Do these places on the table, which were found as they should be, lie all over it?"""
        size = np.array(self._table.shape[::-1])
        column, row = (fitting * (_COLUMNS, _ROWS) // size).astype(int).T
        parts = np.bincount(row * _COLUMNS + column, minlength=_COLUMNS * _ROWS)
        spread = np.ptp(fitting, axis=0) / size
        return np.count_nonzero(parts >= _IN_A_PART) >= _IN_PARTS and spread.min() >= _SPREAD

    def _print_on(
        self, grey: np.ndarray, screen: np.ndarray, seen: np.ndarray, times: float, x: float, y: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of each pixel of print that can be seen if the table is there: in which part of the table it lies, whether it
        is there, and whether it is missing although the bare table is seen."""
        place = np.float32([[times, 0, x], [0, times, y]])
        high, wide = self._table.shape
        back = {"dsize": (wide, high), "flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
        if times > 1:  # fine print would flicker otherwise
            grey, screen = (cv2.GaussianBlur(picture, (0, 0), 0.5 * times) for picture in (grey, screen))
        visible = cv2.warpAffine(seen.astype(np.float32), place, **back) > 0.99
        y, x = np.nonzero(self._print & visible)
        then, steep = self._slopes[:, y, x], self._steep[y, x]
        now = _slopes(cv2.warpAffine(grey, place, **back))[:, y, x]
        steep_now = np.hypot(*now)
        there = ((then * now).sum(axis=0) >= _SAME_WAY * steep * steep_now) & (steep_now >= _FAINTEST * steep)
        colours = cv2.GaussianBlur(cv2.warpAffine(screen, place, **back), (0, 0), _SOFT)[y, x]
        bare = (np.abs(colours - self._bare[y, x]) <= _LIKE_IT).all(axis=1)
        return (y * _ROWS // high) * _COLUMNS + x * _COLUMNS // wide, there, bare & ~there


def _looks_right(part: np.ndarray, there: np.ndarray) -> bool:
    """Is most of the print there, part by part?"""
    print_ = np.bincount(part, minlength=_COLUMNS * _ROWS)
    fitting = np.bincount(part[there], minlength=_COLUMNS * _ROWS)
    printed = print_ >= _LEAST
    right = np.flatnonzero(printed & (fitting >= _FITS * print_))
    if len(right) < _LEAST_PARTS:
        return False
    if max(np.ptp(right % _COLUMNS), np.ptp(right // _COLUMNS)) < _ACROSS:
        return False
    return bool(len(right) > _HALF * np.count_nonzero(printed) or there.mean() >= _MOST_PRINT)


def _same_shape(here: np.ndarray, there: np.ndarray) -> tuple[float, np.ndarray] | None:
    """How many times as far apart the places lie ``there`` as ``here``, and where the corner is then, so that as many of
    them as possible fit as exactly as possible.

    Nothing may be turned. Hands whose cards lie a little differently in another size would otherwise turn the table,
    because then more places fit than in truth."""
    one, other = np.random.default_rng(0).integers(len(here), size=(2, _TRIES))
    way, goal = here[other] - here[one], there[other] - there[one]
    long = (way**2).sum(axis=1)
    times = (way * goal).sum(axis=1) / np.maximum(long, 1.0)
    fine = (long >= _APART**2) & (times > 0)
    fine &= np.abs(goal - times[:, None] * way).max(axis=1) <= 2 * _EXACTLY
    if not fine.any():
        return None
    times = times[fine]
    corners = (there[one] + there[other])[fine] / 2 - times[:, None] * (here[one] + here[other])[fine] / 2
    fitting = []
    for n in range(0, len(times), 200):  # all at once would need a lot of memory
        off = _off(here, there, times[n : n + 200, None, None], corners[n : n + 200, None])
        fitting.append(np.maximum(0, 1 - (off / _EXACTLY) ** 2).sum(axis=1))
    best = int(np.concatenate(fitting).argmax())
    shape = float(times[best]), corners[best]
    for exactly in (_EXACTLY, _EXACTLY / 2, _EXACTLY / 2):  # all that fit know better than two
        fits = _off(here, there, *shape) <= exactly
        if np.count_nonzero(fits) < _LEAST_PATCHES:
            break
        middle, goal = here[fits].mean(axis=0), there[fits].mean(axis=0)
        aside = here[fits] - middle
        larger = float((aside * (there[fits] - goal)).sum() / max((aside**2).sum(), 1.0))
        shape = larger, goal - larger * middle
    return shape


def _off(here: np.ndarray, there: np.ndarray, times: float | np.ndarray, corner: np.ndarray) -> np.ndarray:
    """By how many pixels each place is not where it should be."""
    return np.abs(there - times * here - corner).max(axis=-1)


def _grey(picture: np.ndarray, shrink: float) -> np.ndarray:
    return _small(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), shrink)


def _small(picture: np.ndarray, shrink: float) -> np.ndarray:
    if shrink == 1:
        return picture
    return cv2.resize(picture, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)


def _shrunk(known: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Which pixels of the smaller picture show nothing else."""
    return cv2.resize(known.astype(np.uint8) * 255, shape[::-1], interpolation=cv2.INTER_AREA) > 250


def _slopes(grey: np.ndarray) -> np.ndarray:
    """How much brighter it gets from one pixel to the next, to the right and downwards."""
    soft = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), _SOFT)
    return np.stack([cv2.Sobel(soft, cv2.CV_32F, *way, ksize=3, scale=1 / 8) for way in ((1, 0), (0, 1))])


def _patches(grey: np.ndarray, known: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
    """The clearest places that can be told, and what each looks like."""
    spots, patches = cv2.SIFT_create(nfeatures=most, contrastThreshold=_PALE).detectAndCompute(
        grey, known.astype(np.uint8) * 255
    )
    return (cv2.KeyPoint_convert(spots), patches) if spots else _NOTHING


def _clearest(grey: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same, but the clearest of every square."""
    sift = cv2.SIFT_create(contrastThreshold=_PALE)
    spots = sift.detect(grey, known.astype(np.uint8) * 255)
    if not spots:
        return _NOTHING
    clear = np.float32([spot.response for spot in spots])
    square = (cv2.KeyPoint_convert(spots) // _SQUARE).astype(int) @ (1, 1000)
    order = np.lexsort((-clear, square))
    _, first, of = np.unique(square[order], return_index=True, return_inverse=True)
    best = order[np.arange(len(order)) - first[of] < _SQUARE_PATCHES]
    chosen, patches = sift.compute(grey, [spots[n] for n in best])
    return cv2.KeyPoint_convert(chosen), patches
