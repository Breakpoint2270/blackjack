"""Takes pictures of a part of the screen."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Mapping

import cv2
import mss
import numpy as np

from ..interfaces import Rect

#: While nothing but black is seen, look for the monitor this often, in seconds.
_LOOK_AGAIN = 2.0
#: So much of the region has to be on a monitor.
_LEAST_SHARE = 0.1


#: A Mac captures the screen in the same points in which windows are measured, however many pixels each of them has.
#: Elsewhere it is captured in pixels.
IN_POINTS = sys.platform == "darwin"


def units_captured(pixels: float) -> float:
    """How many units of a captured region one unit of a window is, if the window has so many ``pixels`` in it."""
    return 1.0 if IN_POINTS else pixels


class NotOnScreen(Exception):
    """The region lies where there is no monitor. The text is meant for the user."""


class ScreenGrabber:
    """Grabs a region of the screen as a BGR picture. To be used from one thread, the one that created it."""

    def __init__(self) -> None:
        self._screen = mss.MSS()
        self._looked = 0.0

    def screens(self) -> list[Rect]:
        """Each monitor that there is now. One may have been plugged in, or have got another resolution."""
        self._look_for_screens()
        return [Rect(m["left"], m["top"], m["width"], m["height"]) for m in self._screen.monitors[1:]]

    def grab(self, region: Rect) -> np.ndarray:
        """The region as it looks now. Parts that lie outside the screen are black.

        Raises NotOnScreen if nearly all of it does, for example because a monitor has been unplugged.
        """
        picture = self._picture(region)
        if not picture.any() and time.monotonic() - self._looked >= _LOOK_AGAIN:
            self._look_for_screens()
            if share_on_screen(region, self._screen.monitors[1:]) < _LEAST_SHARE:
                raise NotOnScreen(
                    "The chosen part is not on any screen now. If I do not find the table, choose it again in the menu."
                )
        return picture

    def _look_for_screens(self) -> None:
        """What takes the pictures remembers the monitors as they were when it was made, so it has to be a new one."""
        self._looked = time.monotonic()
        before, self._screen = self._screen, mss.MSS()
        before.close()

    def _picture(self, region: Rect) -> np.ndarray:
        everything = self._screen.monitors[0]  # all monitors together
        left, top = max(region.x, everything["left"]), max(region.y, everything["top"])
        right = min(region.right, everything["left"] + everything["width"])
        bottom = min(region.bottom, everything["top"] + everything["height"])
        picture = np.zeros((max(1, region.h), max(1, region.w), 3), np.uint8)
        if left < right and top < bottom:
            place = {"left": left, "top": top, "width": right - left, "height": bottom - top}
            shot = self._screen.grab(place)
            pixels = np.frombuffer(shot.raw, np.uint8).reshape(shot.height, shot.width, 4)
            # Ten times as fast as numpy with a slice, which counts for a table that fills a large screen.
            seen = cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
            if seen.shape == picture.shape:
                return seen
            x, y = left - region.x, top - region.y
            picture[y : y + bottom - top, x : x + right - left] = seen[: bottom - top, : right - left]
        return picture

    def close(self) -> None:
        self._screen.close()

    def __enter__(self) -> ScreenGrabber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def share_on_screen(region: Rect, monitors: Iterable[Mapping[str, int]]) -> float:
    """How much of the region lies on these monitors. Parts that two of them show count twice."""
    seen = 0
    for m in monitors:
        wide = min(region.right, m["left"] + m["width"]) - max(region.x, m["left"])
        high = min(region.bottom, m["top"] + m["height"]) - max(region.y, m["top"])
        seen += max(0, wide) * max(0, high)
    return seen / max(1, region.w * region.h)
