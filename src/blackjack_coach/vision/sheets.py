"""The pieces of paper in a picture, and which of them still look as they did in the picture before.

While a card flies to its place, all the others lie still. To find the ranks on a piece of paper takes much longer than
to see that nothing has happened to it. So each picture is taken apart into pieces of paper with some of the table around
them, and only those that are new or look different now are searched. What was found on the others is known.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..interfaces import Rect
from .symbols import BLOCK, MIN_PAPER, brightness_in_blocks

#: So much of the table around each piece belongs to it, in blocks. Pieces that are nearer to each other are one.
_MARGIN = 4


@dataclass(frozen=True, slots=True, eq=False)
class Sheet:
    """A piece of paper with some of the table around it. As long as nothing happens there, it is the same object."""

    #: The smallest rectangle around it, in pixels. Parts of other pieces can be in there too.
    place: Rect
    #: Which blocks of that rectangle belong to it.
    blocks: np.ndarray
    #: The picture there, in BGR. What does not belong to it is black.
    look: np.ndarray

    def holds(self, x: float, y: float) -> bool:
        """Does this place in the picture belong to it?"""
        row, column = int((y - self.place.y) // BLOCK), int((x - self.place.x) // BLOCK)
        rows, columns = self.blocks.shape
        return 0 <= row < rows and 0 <= column < columns and bool(self.blocks[row, column])

    def reaches(self, place: Rect) -> bool:
        """Does a part of this place belong to it?"""
        top, left = (place.y - self.place.y) // BLOCK, (place.x - self.place.x) // BLOCK
        bottom, right = (place.bottom - 1 - self.place.y) // BLOCK, (place.right - 1 - self.place.x) // BLOCK
        return bool(self.blocks[max(0, top) : max(0, bottom + 1), max(0, left) : max(0, right + 1)].any())


class Sheets:
    """Is shown each picture, and takes it apart."""

    def __init__(self) -> None:
        #: All the pieces. They do not touch each other, and all the paper is on them.
        self.all: list[Sheet] = []
        #: In which blocks of the picture is there paper?
        self.paper = np.zeros((0, 0), bool)
        self._shape = (0, 0)

    def show(self, frame: np.ndarray, dark: np.ndarray) -> None:
        """This is the next picture, in BGR; ``dark`` is its ``darkness_image``."""
        self.paper = brightness_in_blocks(dark) >= MIN_PAPER
        self._shape = dark.shape
        before = {sheet.place: sheet for sheet in self.all}
        self.all = []
        for now in _apart(self.paper, frame):
            known = before.get(now.place)
            self.all.append(known if known and np.array_equal(known.look, now.look) else now)

    def together(self, sheets: Sequence[Sheet]) -> tuple[np.ndarray, Rect]:
        """The part of the picture with these pieces, and where it is. All the rest of it is black.

        A search goes by blocks, which begin at the upper left. So that it finds the same here as in the whole picture,
        also if both are turned, the part begins and ends where a block does, counted from either side.
        """
        places = [sheet.place for sheet in sheets]
        left, top = min(place.x for place in places), min(place.y for place in places)
        height, width = self._shape
        right, bottom = (
            whole - (whole - end) // BLOCK * BLOCK
            for whole, end in ((width, max(p.right for p in places)), (height, max(p.bottom for p in places)))
        )
        picture = np.zeros((bottom - top, right - left, 3), np.uint8)
        for sheet, place in zip(sheets, places, strict=True):
            x, y = place.x - left, place.y - top
            part = picture[y : y + place.h, x : x + place.w]
            np.maximum(part, sheet.look, out=part)
        return picture, Rect(left, top, right - left, bottom - top)


class Finds[T]:
    """What was found on each piece of paper, for as long as that stays the same."""

    def __init__(self) -> None:
        self._known: dict[Sheet, list[T]] = {}

    def on(
        self,
        sheets: Sheets,
        places: Sequence[Sheet],
        search: Callable[[list[Sheet]], Iterable[tuple[Rect, T]]],
    ) -> list[T]:
        """Everything on these pieces. ``search`` is asked for what is on some of them, and where that is."""
        self._known = {sheet: self._known[sheet] for sheet in sheets.all if sheet in self._known}
        new = [sheet for sheet in places if sheet not in self._known]
        self._known |= {sheet: [] for sheet in new}
        for where, thing in search(new) if new else ():
            # What belongs to two pieces is nothing.
            for sheet in new:
                if sheet.holds(*where.center):
                    self._known[sheet].append(thing)
        return [thing for sheet in places for thing in self._known[sheet]]


def _apart(paper: np.ndarray, frame: np.ndarray) -> list[Sheet]:
    """The pieces in this picture. ``paper`` tells in which blocks there is some."""
    side = 2 * _MARGIN + 1
    around = cv2.dilate(paper.astype(np.uint8), np.ones((side, side), np.uint8))
    _, numbers, boxes, _ = cv2.connectedComponentsWithStats(around, connectivity=8)
    sheets = []
    for number, (x, y, w, h) in enumerate(boxes[1:, :4].tolist(), start=1):
        blocks = numbers[y : y + h, x : x + w] == number
        part = frame[BLOCK * y : BLOCK * (y + h), BLOCK * x : BLOCK * (x + w)]
        high, wide = part.shape[:2]
        whole = cv2.resize(blocks.astype(np.uint8), None, fx=BLOCK, fy=BLOCK, interpolation=cv2.INTER_NEAREST)
        look = cv2.copyTo(part, whole[:high, :wide])
        sheets.append(Sheet(Rect(BLOCK * x, BLOCK * y, wide, high), blocks, look))
    return sheets
