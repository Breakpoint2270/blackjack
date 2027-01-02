"""Where our windows can stand without covering the table.

Nothing can be read through a window. So when the table has just been chosen, and whenever the table or a window comes
to lie somewhere else without the user having dragged the window there, it goes to the nearest place from which the
cards can be seen. Where the user puts it, it stays.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import product

from PySide6.QtCore import QPoint, QRect, QRectF
from PySide6.QtWidgets import QWidget

from ..interfaces import Calibration, Rect
from ..ui.windows import MARGIN
from ..vision.capture import units_captured

#: What it costs to cover all of the dealer's or of my area, all of another window of ours, all of the table. So a tenth
#: of the place where my cards lie weighs as much as the whole table beside it.
_CARDS, _WINDOW, _TABLE = 10.0, 3.0, 1.0
#: For less than this it is not worth moving.
_WORTH_IT = 0.03


def step_aside(window: QWidget, table: Calibration, others: Iterable[QWidget], *, all_of_it: bool) -> bool:
    """Move ``window`` to where it covers the least, if it covers cards or one of the ``others``, or ``all_of_it``: any
    part of the table. Has it moved?"""
    screen = window.screen()
    there = in_window_units(table, screen.geometry().topLeft(), units_captured(window.devicePixelRatioF()))
    taken = [other.geometry() for other in others]
    spot = beside(window.geometry(), screen.availableGeometry(), there, taken, all_of_it=all_of_it)
    if spot == window.pos():
        return False
    window.move(spot)
    return True


def beside(
    window: QRect, area: QRect, table: Calibration, others: Sequence[QRect], *, all_of_it: bool = False
) -> QPoint:
    """The nearest place in ``area`` where the window covers the least, or the one it has if that is good enough."""
    r = table.region
    whole = QRectF(r.x, r.y, r.w, r.h)
    cards = [
        QRectF(r.x + left * r.w, r.y + top * r.h, (right - left) * r.w, (bottom - top) * r.h)
        for left, top, right, bottom in (table.dealer_zone, table.player_zone)
    ]
    windows = [QRectF(other) for other in others]

    def price(spot: QPoint, weight: float = _TABLE) -> float:
        there = QRectF(QRect(spot, window.size()))
        return (
            _CARDS * sum(_share_under(there, zone) for zone in cards)
            + _WINDOW * sum(_share_under(there, other) for other in windows)
            + weight * _share_under(there, whole)
        )

    here = window.topLeft()
    if price(here, _TABLE if all_of_it else 0.0) < _WORTH_IT:
        return here
    things = [whole, *cards, *windows]
    across = [(int(thing.left()), int(thing.right())) for thing in things]
    down = [(int(thing.top()), int(thing.bottom())) for thing in things]
    spots = [
        QPoint(x, y)
        for x, y in product(
            _starts(window.left(), window.width(), area.left(), area.right() + 1, across),
            _starts(window.top(), window.height(), area.top(), area.bottom() + 1, down),
        )
    ]
    best = min(spots, key=lambda spot: (round(price(spot), 2), _distance(spot, here)))
    return best if price(best) < price(here) - _WORTH_IT else here


def in_window_units(table: Calibration, origin: QPoint, ratio: float) -> Calibration:
    """The table is measured in the units in which the screen is captured, and windows in units that may be ``ratio``
    times as large. Both have the same top left corner of the screen, which is ``origin``."""
    r = table.region
    left, top = origin.x() + (r.x - origin.x()) / ratio, origin.y() + (r.y - origin.y()) / ratio
    return replace(table, region=Rect(round(left), round(top), round(r.w / ratio), round(r.h / ratio)))


def _starts(now: int, length: int, low: int, high: int, things: Iterable[tuple[int, int]]) -> set[int]:
    """Where a window may begin in one direction: where it does now, at the edges of the screen, and just before and
    just behind everything that lies there."""
    spots = {now, low, low + MARGIN, high - length - MARGIN, high - length}
    for start, end in things:
        spots |= {start - length - MARGIN, end + MARGIN}
    return {max(low, min(spot, high - length)) for spot in spots}


def _share_under(window: QRectF, thing: QRectF) -> float:
    both = thing & window
    return max(0.0, both.width()) * max(0.0, both.height()) / (thing.width() * thing.height())


def _distance(a: QPoint, b: QPoint) -> float:
    return (a.x() - b.x()) ** 2 + (a.y() - b.y()) ** 2
