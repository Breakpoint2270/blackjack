"""Takes pictures of a part of the screen."""

from __future__ import annotations

import cv2
import mss
import numpy as np

from ..interfaces import Rect


class ScreenGrabber:
    """Grabs a region of the screen as a BGR picture. To be used from one thread, the one that created it."""

    def __init__(self) -> None:
        self._screen = mss.MSS()

    def grab(self, region: Rect) -> np.ndarray:
        """The region as it looks now. Parts that lie outside the screen are black."""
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
