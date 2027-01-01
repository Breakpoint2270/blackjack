"""Finds the table anywhere on the screens, also if it is drawn larger or smaller than it was.

``TableMemory`` follows a window that has been moved. It compares pixel by pixel, which is quick and exact, but only
works near the old place and as long as nothing has changed its size. This one compares small patches of print that can
be told at any size (SIFT). It is used when the table is not where it was: after the browser has been opened in
another place, after the page has been scrolled, or with another zoom.

A few patches look alike by chance. So what is found has to have the same shape as the table, and most parts of the
table that have something printed on them have to look right there. A table without print cannot be found.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from ..interfaces import Rect
from .memory import TableLook

#: Pictures are made smaller before they are compared, so that the table is not larger than this, but the screen need
#: not be smaller than that.
_TABLE_SIDE, _SCREEN_SIDE = 900, 1600
#: At most so many patches of the table and of the screen are compared, and the paler the print may be, the lower this.
_TABLE_PATCHES, _SCREEN_PATCHES, _PALE = 1500, 6000, 0.025
#: A patch is known again if it is so much more like one on the screen than like the second best.
_CLEARLY = 0.75
#: So many of them have to lie as on the table, to so many pixels.
_LEAST_PATCHES, _EXACTLY = 8, 4.0
#: The table may be drawn at so many times its size. Nothing turns it, apart from errors of measurement, in degrees.
_SMALLER, _LARGER, _TURNED = 0.4, 2.6, 0.7
#: Up to this it is the same size.
_SAME_SIZE = 0.008
#: The table is divided into so many columns and rows. Print is where the brightness changes by so many levels from one
#: pixel to the next, and a part counts if so many of its pixels are print.
_COLUMNS, _ROWS = 6, 4
_EDGE, _LEAST = 5.0, 25
#: Print is still there if the brightness changes in the same direction, give or take this cosine, and by so much of it.
#: So much of the print of a part has to be there. What lies beside it, such as a card, does not matter.
_SAME_WAY, _FAINTEST, _FITS = 0.8, 0.25, 0.6
#: So many parts have to be there, and more than that share of all that are printed and visible, or so much of all print.
_LEAST_PARTS, _HALF, _MOST_PRINT = 3, 0.5, 0.6


class TableFinder:
    """Looks for one table. To be used from one thread."""

    def __init__(self, look: TableLook) -> None:
        self._high, self._wide = look.picture.shape[:2]
        self._shrink = min(1.0, _TABLE_SIDE / max(self._high, self._wide))
        self._table = _grey(look.picture, self._shrink)
        self._known = _shrunk(look.known, self._table.shape)
        self._spots, self._patches = _patches(self._table, self._known, _TABLE_PATCHES)

    @property
    def can_be_found(self) -> bool:
        """Is enough printed on it?"""
        return len(self._spots) >= _LEAST_PATCHES

    def find(self, screen: np.ndarray, covered: Iterable[Rect] = ()) -> Rect | None:
        """Where the table is in this picture of a screen, which has ``covered`` places that show our own windows."""
        if not self.can_be_found:
            return None
        shrink = min(1.0, max(self._shrink, _SCREEN_SIDE / max(screen.shape[:2])))
        grey, seen = _grey(screen, shrink), np.ones(screen.shape[:2], bool)
        for place in covered:
            seen[max(0, place.y) : max(0, place.bottom), max(0, place.x) : max(0, place.right)] = False
        seen = _shrunk(seen, grey.shape)
        spots, patches = _patches(grey, seen, _SCREEN_PATCHES)
        found = self._shape(spots, patches)
        if found is None:
            return None
        # In pixels of the two pictures as they were.
        times, x, y = found[0] * self._shrink / shrink, found[1] / shrink, found[2] / shrink
        if not _SMALLER <= times <= _LARGER or not self._looks_right(grey, seen, *found):
            return None
        if abs(times - 1) <= _SAME_SIZE:
            # The middle is known best.
            x += (times - 1) * self._wide / 2
            y += (times - 1) * self._high / 2
            times = 1.0
        return Rect(round(x), round(y), round(times * self._wide), round(times * self._high))

    def _shape(self, spots: np.ndarray, patches: np.ndarray) -> tuple[float, float, float] | None:
        """How many times as large as in the small picture of the table, and where its corner is."""
        if len(spots) < _LEAST_PATCHES:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(self._patches, patches, k=2)
        same = [best for best, second in pairs if best.distance < _CLEARLY * second.distance]
        if len(same) < _LEAST_PATCHES:
            return None
        here, there = self._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
        turn, fits = cv2.estimateAffinePartial2D(
            here, there, method=cv2.RANSAC, ransacReprojThreshold=_EXACTLY, maxIters=5000, confidence=0.999
        )
        if turn is None:
            return None
        fits = fits.ravel() > 0
        # Several patches may have found the same place on the screen, and say the same only once.
        if len(np.unique(there[fits].round(), axis=0)) < _LEAST_PATCHES:
            return None
        if abs(np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))) > _TURNED:
            return None
        here, there = here[fits], there[fits]
        middle, goal = here.mean(axis=0), there.mean(axis=0)
        times = float(((here - middle) * (there - goal)).sum() / ((here - middle) ** 2).sum())
        return times, *(goal - times * middle)

    def _looks_right(self, screen: np.ndarray, seen: np.ndarray, times: float, x: float, y: float) -> bool:
        """Is most of the print there, part by part?"""
        place = np.float32([[times, 0, x], [0, times, y]])
        high, wide = self._table.shape
        back = {"dsize": (wide, high), "flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
        if times > 1:  # fine print would flicker otherwise
            screen = cv2.GaussianBlur(screen, (0, 0), 0.5 * times)
        visible = cv2.warpAffine(seen.astype(np.float32), place, **back) > 0.99
        then, now = _slopes(self._table), _slopes(cv2.warpAffine(screen, place, **back))
        steep = np.hypot(*then)
        y, x = np.nonzero((steep >= _EDGE) & self._known & visible)
        then, now, steep = then[:, y, x], now[:, y, x], steep[y, x]
        steep_now = np.hypot(*now)
        there = ((then * now).sum(axis=0) >= _SAME_WAY * steep * steep_now) & (steep_now >= _FAINTEST * steep)
        part = (y * _ROWS // high) * _COLUMNS + x * _COLUMNS // wide
        print_ = np.bincount(part, minlength=_COLUMNS * _ROWS)
        fitting = np.bincount(part[there], minlength=_COLUMNS * _ROWS)
        printed = print_ >= _LEAST
        right = np.count_nonzero(printed & (fitting >= _FITS * print_))
        most = right > _HALF * np.count_nonzero(printed) or there.mean() >= _MOST_PRINT
        return bool(right >= _LEAST_PARTS and most)


def _grey(picture: np.ndarray, shrink: float) -> np.ndarray:
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return grey if shrink == 1 else cv2.resize(grey, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)


def _shrunk(known: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Which pixels of the smaller picture show nothing else."""
    return cv2.resize(known.astype(np.uint8) * 255, shape[::-1], interpolation=cv2.INTER_AREA) > 250


def _slopes(grey: np.ndarray) -> np.ndarray:
    """How much brighter it gets from one pixel to the next, to the right and downwards."""
    soft = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.2)
    return np.stack([cv2.Sobel(soft, cv2.CV_32F, *way, ksize=3, scale=1 / 8) for way in ((1, 0), (0, 1))])


def _patches(grey: np.ndarray, known: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
    """Places that can be told, and what each looks like."""
    spots, patches = cv2.SIFT_create(nfeatures=most, contrastThreshold=_PALE).detectAndCompute(
        grey, known.astype(np.uint8) * 255
    )
    if patches is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([spot.pt for spot in spots]), patches
