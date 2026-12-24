"""Ranks drawn with a pen instead of a font.

The fonts of one computer agree on many shapes: with all of them a 3 has a round top, a 4 is closed and a 7
is not crossed. Other fonts, and people who draw their own cards, do it differently. So some looks have ranks
from an alphabet that is made up here. One seed gives one alphabet: how thick and how wide its strokes are,
whether they end in serifs, and which of the usual shapes each rank has.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from functools import lru_cache

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainterPath, QPainterPathStroker, QTransform

#: Strokes are first drawn this large, because Qt flattens curves to steps of about one unit.
_LARGE = 200.0

type _Shape = Callable[[QPainterPath, _Hand], None]


class _Hand:
    """How somebody draws. The same for all ranks of an alphabet."""

    def __init__(self, rng: random.Random) -> None:
        self.width = rng.uniform(0.46, 0.78)  # of an ordinary digit, for one unit of height
        # Thickness of upright strokes and of level ones.
        self.upright = min(rng.uniform(0.07, 0.25), 0.3 * self.width)
        contrast = rng.choice([1.0, 1.0, rng.uniform(0.35, 1.0)])
        self.level = max(0.05, min(self.upright * contrast, 0.19))
        self.round_ends = rng.random() < 0.3
        self.round_corners = self.round_ends or rng.random() < 0.2
        self.slant = rng.uniform(0.08, 0.24) if rng.random() < 0.08 else 0.0
        self.serifs = rng.random() < 0.3
        self.roundness = rng.choice([0.5, 0.5, rng.uniform(0.28, 0.5)])  # 0.5: oval, less: straight sides
        self.gap = rng.uniform(0.05, 0.16)  # between 1 and 0
        # Which shape the ranks have that people draw differently.
        self.flat_three = rng.random() < 0.45
        self.four = rng.choices(["closed", "open", "square"], [7, 2, 1])[0]
        self.straight_six = rng.random() < 0.35  # and nine
        self.seven = rng.choice(["straight", "straight", "bent"])
        self.crossed_seven = rng.random() < 0.18
        self.one = rng.choice(["flag", "flag", "flag and base", "bare"])
        self.zero = rng.choices(["empty", "slashed", "dotted"], [16, 1, 1])[0]
        self.ace = rng.choices(["pointed", "flat", "round"], [6, 3, 1])[0]
        self.jack = rng.choice(["bare", "bare", "bar", "wide bar"])
        self.king = rng.choice(["meeting", "branching"])
        self.tail = rng.choice(["crossing", "crossing", "inside", "outside", "upright"])
        self.waist = rng.uniform(0.44, 0.5)  # where the two halves of 3 and 8 meet


@lru_cache(maxsize=256)
def drawn_ranks(seed: int) -> dict[str, QPainterPath]:
    """All ranks of one alphabet: one unit high, starting at x = 0, with the baseline at y = 0."""
    hand = _Hand(random.Random(f"drawn ranks {seed}"))
    ranks = {text: _drawn(shape, hand, wide) for text, (shape, wide) in _SHAPES.items()}
    one, zero = ranks.pop("1"), ranks.pop("0")
    space = one.boundingRect().right() + hand.gap
    ten = QPainterPath(one)
    ten.addPath(zero.translated(space, 0))
    width = ten.boundingRect().width()
    ranks["10"] = QTransform.fromScale(min(1.0, 1.25 / width), 1.0).map(ten)
    return ranks


def _drawn(shape: _Shape, hand: _Hand, wide: float) -> QPainterPath:
    """The strokes of a shape as an outline. Shapes are given for a unit square, with y pointing down."""
    middle = QPainterPath()
    shape(middle, hand)
    across, thick = hand.width * wide, hand.upright
    # The strokes stay within the box: half their thickness is left free on every side.
    middle = QTransform(across - thick, 0, 0, 1 - hand.level, thick / 2, hand.level / 2 - 1).map(middle)
    # Upright and level strokes differ in thickness, as if drawn with a flat pen: draw with a round one while
    # everything is stretched.
    stretch = thick / hand.level
    pen = QPainterPathStroker()
    pen.setWidth(thick * _LARGE)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap if hand.round_ends else Qt.PenCapStyle.SquareCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin if hand.round_corners else Qt.PenJoinStyle.MiterJoin)
    pen.setMiterLimit(8)
    outline = pen.createStroke(QTransform.fromScale(_LARGE, _LARGE * stretch).map(middle))
    # What sticks out is cut off: the tip of an A or a 4, the slanted end of a K. Only the tail of a Q may.
    left, below = -1.0 if hand.serifs else 0.0, 0.4 if shape is _q else 0.0
    box = QRectF(left * _LARGE, -_LARGE * stretch, 4 * _LARGE, (1 + below) * _LARGE * stretch)
    frame = QPainterPath()
    frame.addRect(box.adjusted(0.3, 0.3, 0, -0.3))  # edges that lie on each other confuse Qt
    outline = QTransform.fromScale(1 / _LARGE, 1 / _LARGE / stretch).map(outline.intersected(frame))
    if hand.slant:
        outline = QTransform().shear(-hand.slant, 0).map(outline)
    return outline.translated(-outline.boundingRect().left(), 0)


def _line(path: QPainterPath, *points: tuple[float, float]) -> None:
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)


def _serifs(path: QPainterPath, hand: _Hand, *ends: tuple[float, float], reach: float = 0.17) -> None:
    if hand.serifs:
        for x, y in ends:
            _line(path, (x - reach, y), (x + reach, y))


def _one(path: QPainterPath, hand: _Hand) -> None:
    if hand.one == "bare":
        _line(path, (0.5, 0), (0.5, 1))
        return
    _line(path, (0.1, 0.24), (0.6, 0), (0.6, 1))
    if hand.one == "flag and base" or hand.serifs:
        _line(path, (0.1, 1), (1.05, 1))


def _zero(path: QPainterPath, hand: _Hand) -> None:
    _ring(path, hand)
    if hand.zero == "slashed":
        _line(path, (0.25, 0.75), (0.75, 0.25))
    elif hand.zero == "dotted":
        _line(path, (0.5, 0.4), (0.5, 0.6))


def _ring(path: QPainterPath, hand: _Hand) -> None:
    """A closed oval, or one with straight sides."""
    path.addRoundedRect(QRectF(0, 0, 1, 1), 0.5, hand.roundness)


def _two(path: QPainterPath, hand: _Hand) -> None:
    path.moveTo(0.02, 0.27)
    path.cubicTo(0.06, 0.08, 0.26, 0, 0.5, 0)
    path.cubicTo(0.8, 0, 0.97, 0.12, 0.97, 0.3)
    path.cubicTo(0.97, 0.55, 0.35, 0.72, 0, 1)
    path.lineTo(1, 1)


def _three(path: QPainterPath, hand: _Hand) -> None:
    waist = hand.waist
    if hand.flat_three:
        _line(path, (0.06, 0), (0.93, 0), (0.45, waist - 0.05))
        path.moveTo(0.45, waist - 0.05)
        path.cubicTo(0.82, waist - 0.06, 1, waist + 0.11, 1, 0.71)
    else:
        path.moveTo(0.04, 0.2)
        path.cubicTo(0.1, 0.06, 0.28, 0, 0.48, 0)
        path.cubicTo(0.78, 0, 0.93, 0.1, 0.93, 0.24)
        path.cubicTo(0.93, waist - 0.07, 0.72, waist, 0.42, waist)
        path.moveTo(0.42, waist)
        path.cubicTo(0.8, waist, 1, waist + 0.09, 1, 0.72)
    path.cubicTo(1, 0.9, 0.8, 1, 0.49, 1)
    path.cubicTo(0.24, 1, 0.06, 0.92, 0, 0.77)


def _four(path: QPainterPath, hand: _Hand) -> None:
    if hand.four == "closed":
        _line(path, (0.72, 1), (0.72, 0), (0, 0.69), (1, 0.69))
    elif hand.four == "open":
        _line(path, (0.36, 0), (0, 0.66), (1, 0.66))
        _line(path, (0.72, 0.3), (0.72, 1))
    else:
        _line(path, (0.03, 0), (0.03, 0.6), (1, 0.6))
        _line(path, (0.8, 0), (0.8, 1))
    _serifs(path, hand, (0.72 if hand.four != "square" else 0.8, 1))


def _five(path: QPainterPath, hand: _Hand) -> None:
    _line(path, (0.92, 0), (0.15, 0), (0.08, 0.47))
    path.cubicTo(0.2, 0.38, 0.35, 0.35, 0.5, 0.35)
    path.cubicTo(0.82, 0.35, 1, 0.47, 1, 0.67)
    path.cubicTo(1, 0.88, 0.8, 1, 0.48, 1)
    path.cubicTo(0.22, 1, 0.06, 0.92, 0, 0.79)


def _six(path: QPainterPath, hand: _Hand) -> None:
    path.addEllipse(QRectF(0, 0.38, 1, 0.62))
    if hand.straight_six:
        _line(path, (0.72, 0), (0.06, 0.55))
    else:
        path.moveTo(0.93, 0.15)
        path.cubicTo(0.86, 0.05, 0.72, 0, 0.56, 0)
        path.cubicTo(0.2, 0, 0, 0.28, 0, 0.69)


def _nine(path: QPainterPath, hand: _Hand) -> None:
    six = QPainterPath()
    _six(six, hand)
    path.addPath(QTransform(-1, 0, 0, -1, 1, 1).map(six))


def _seven(path: QPainterPath, hand: _Hand) -> None:
    _line(path, *([(0, 0.16)] if hand.serifs else []), (0, 0), (1, 0))
    if hand.seven == "bent":
        path.cubicTo(0.6, 0.35, 0.4, 0.65, 0.36, 1)
    else:
        path.lineTo(0.32, 1)
    if hand.crossed_seven:
        _line(path, (0.2, 0.52), (0.92, 0.52))


def _eight(path: QPainterPath, hand: _Hand) -> None:
    path.addEllipse(QRectF(0.07, 0, 0.86, hand.waist))
    path.addEllipse(QRectF(0, hand.waist, 1, 1 - hand.waist))


def _t(path: QPainterPath, hand: _Hand) -> None:
    _line(path, (0, 0), (1, 0))
    _line(path, (0.5, 0), (0.5, 1))
    _serifs(path, hand, (0.5, 1))


def _j(path: QPainterPath, hand: _Hand) -> None:
    x = 0.78 if hand.jack == "wide bar" or hand.serifs else 0.96
    _line(path, (x, 0), (x, 0.68))
    path.cubicTo(x, 0.92, 0.72 * x, 1, 0.48 * x, 1)
    path.cubicTo(0.2 * x, 1, 0.02, 0.9, 0, 0.7)
    if hand.jack == "wide bar" or hand.serifs:
        _line(path, (x - 0.24, 0), (x + 0.24, 0))
    elif hand.jack == "bar":
        _line(path, (0.36, 0), (x, 0))


def _q(path: QPainterPath, hand: _Hand) -> None:
    _ring(path, hand)
    tails = {
        "crossing": ((0.58, 0.7), (1.02, 1.04)),
        "inside": ((0.5, 0.66), (0.86, 0.93)),
        "outside": ((0.55, 1), (0.98, 1.2)),
        "upright": ((0.5, 0.82), (0.5, 1.2)),
    }
    _line(path, *tails[hand.tail])


def _k(path: QPainterPath, hand: _Hand) -> None:
    _line(path, (0.04, 0), (0.04, 1))
    if hand.king == "meeting":
        _line(path, (0.93, 0), (0.06, 0.53), (1, 1))
    else:
        _line(path, (0.93, 0), (0.04, 0.64))
        _line(path, (0.36, 0.4), (1, 1))
    _serifs(path, hand, (0.04, 0), (0.04, 1), (0.93, 0), (1, 1), reach=0.15)


def _a(path: QPainterPath, hand: _Hand) -> None:
    if hand.ace == "round":
        path.moveTo(0.05, 1)
        path.lineTo(0.05, 0.4)
        path.cubicTo(0.05, 0.12, 0.25, 0, 0.5, 0)
        path.cubicTo(0.75, 0, 0.95, 0.12, 0.95, 0.4)
        path.lineTo(0.95, 1)
        _line(path, (0.05, 0.6), (0.95, 0.6))
        return
    top = 0.09 if hand.ace == "flat" else 0.0
    _line(path, (0, 1), (0.5 - top, 0), (0.5 + top, 0), (1, 1))
    inside = 0.67 * (0.5 - top)
    _line(path, (0.5 - top - inside, 0.67), (0.5 + top + inside, 0.67))
    _serifs(path, hand, (0, 1), (1, 1))


#: How each rank is drawn, and its width compared with an ordinary digit.
_SHAPES: dict[str, tuple[_Shape, float]] = {
    "A": (_a, 1.3), "1": (_one, 0.62), "2": (_two, 1.0), "3": (_three, 1.0), "4": (_four, 1.12),
    "5": (_five, 1.0), "6": (_six, 1.02), "7": (_seven, 1.0), "8": (_eight, 1.02), "9": (_nine, 1.02),
    "0": (_zero, 1.04), "T": (_t, 1.12), "J": (_j, 0.9), "Q": (_q, 1.24), "K": (_k, 1.18),
}  # fmt: skip
