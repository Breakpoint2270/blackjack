"""A table laid by hand: each test puts cards, badges and texts exactly where it wants them.

The cards are those of the mock table's "classic" look, or a variation of it.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPolygonF

from blackjack_coach.interfaces import Calibration, FrameObservation, Rect
from blackjack_coach.vision.mock.cards import CardArt
from blackjack_coach.vision.mock.game import Card
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.qt import ensure_qt
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser

GREEN, WHITE, BLACK = (20, 95, 55), (255, 255, 255), (20, 20, 24)
POINTER = ((0, 0), (0, 17), (4, 13.5), (6.7, 19.5), (9.3, 18.4), (6.6, 12.6), (12, 12.6))


class Felt:
    #: Has the recogniser seen other cards of this table before?
    known = False

    def __init__(self, width: int = 900, height: int = 600, colour=GREEN, **style) -> None:
        ensure_qt()
        self._colour, self._changes = colour, style
        self._image = QImage(width, height, QImage.Format.Format_RGB32)
        self._image.fill(QColor(*colour))
        self._style = replace(themed_look("classic").card, **style)
        self._art: dict[float, CardArt] = {}

    def _painter(self) -> QPainter:
        p = QPainter(self._image)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        return p

    def art(self, height: float = 120) -> CardArt:
        return self._art.setdefault(height, CardArt(self._style, height, 1))

    def card(
        self, text: str, x: int, y: int, height: float = 120, *, dim: float = 0.0, shadow: float = 0.0
    ) -> Felt:
        """``text`` is rank and suit, such as "10h". Returns the table, so that calls can be chained."""
        art, p = self.art(height), self._painter()
        box = QRectF(x, y, art.width, art.height)
        if shadow:  # of a card without a border, nothing else can be seen on another one
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, round(255 * shadow / 5)))
            for reach in range(1, 6):
                p.drawRoundedRect(box.adjusted(-reach, -reach, reach, reach), 2 * reach, 2 * reach)
        image = art.face(Card(text[:-1], text[-1])).image
        p.drawImage(box, image, QRectF(image.rect()))
        if dim:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, round(255 * dim)))
            p.drawRoundedRect(box, 0.06 * art.width, 0.06 * art.width)
        p.end()
        return self

    def back(self, x: int, y: int, height: float = 120) -> Felt:
        art, p = self.art(height), self._painter()
        p.drawImage(QRectF(x, y, art.width, art.height), art.back(), QRectF(art.back().rect()))
        p.end()
        return self

    def panel(
        self, text: str, x: float, y: float, w: float, h: float, *, size=16, corner=0.0, fill=WHITE, ink=BLACK,
        align=Qt.AlignmentFlag.AlignCenter, bold=True, family="Liberation Sans",
    ) -> Felt:  # fmt: skip
        """A text on a rectangle: a badge, a button, a message box."""
        p = self._painter()
        if fill is not None:
            p.setPen(QPen(QColor(70, 70, 70), 1.2))
            p.setBrush(QColor(*fill))
            p.drawRoundedRect(QRectF(x, y, w, h), corner, corner)
        font = QFont(family)
        font.setPixelSize(size)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(*ink))
        p.drawText(QRectF(x, y, w, h).adjusted(4, 0, -4, 0), align, text)
        p.end()
        return self

    def chip(self, text: str, x: float, y: float, radius: float = 18, colour=(196, 36, 46)) -> Felt:
        p = self._painter()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(*colour))
        p.drawEllipse(QPointF(x, y), radius, radius)
        p.end()
        inner = 0.64 * radius
        size = round((0.95 if len(text) < 3 else 0.6) * radius)
        return self.panel(text, x - inner, y - inner, 2 * inner, 2 * inner, size=size, corner=inner)

    def full_chip(
        self, text: str, x: float, y: float, radius: float, family: str, *, bold=True, rim=1
    ) -> Felt:
        """A chip with a number as large as its white middle allows. ``rim`` is the line around that."""
        inner = 0.64 * radius
        font = QFont(family)
        font.setBold(bold)
        font.setPixelSize(200)
        size = QFontMetricsF(font).tightBoundingRect(text).size()
        font.setPixelSize(round(200 * 0.97 * (2 * inner - rim) / math.hypot(size.width(), size.height())))
        place = QFontMetricsF(font).tightBoundingRect(text).center()
        p = self._painter()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(20, 130, 70))
        p.drawEllipse(QPointF(x, y), radius, radius)
        p.setPen(QPen(QColor(90, 90, 90), rim) if rim else Qt.PenStyle.NoPen)
        p.setBrush(QColor(*WHITE))
        p.drawEllipse(QPointF(x, y), inner, inner)
        p.setFont(font)
        p.setPen(QColor(*BLACK))
        p.drawText(QPointF(x, y) - place, text)
        p.end()
        return self

    def pointer(self, x: float, y: float, size: float = 1.0, *, black: bool = False) -> Felt:
        p = self._painter()
        fill, rim = Qt.GlobalColor.white, Qt.GlobalColor.black
        if black:
            fill, rim = rim, fill
        p.setPen(QPen(rim, 1.1))
        p.setBrush(fill)
        p.drawPolygon(QPolygonF([QPointF(x + size * dx, y + size * dy) for dx, dy in POINTER]))
        p.end()
        return self

    def picture(self) -> np.ndarray:
        """BGR, as the screen grabber delivers it."""
        data = np.frombuffer(self._image.constBits(), np.uint8)
        return data.reshape(self._image.height(), self._image.width(), 4)[:, :, :3].copy()

    def seen(self) -> FrameObservation:
        """What the recogniser sees. The dealer has the upper half, I have the lower left, others the rest."""
        picture = self.picture()
        height, width = picture.shape[:2]
        calibration = Calibration(Rect(0, 0, width, height), (0, 0, 1, 0.5), (0, 0.5, 0.6, 1))
        recogniser = Recogniser(calibration, built_in())
        for size in (self._art or (120,)) if self.known else ():
            recogniser.observe(self._others(size).picture(), -1.0)
        return recogniser.observe(picture, 0.0)

    def _others(self, height: float) -> Felt:
        """Some cards with the same print, side by side."""
        cards, step = ("2h", "5s", "7d", "8c", "Kh", "10s"), round(0.9 * height)
        table = Felt(40 + len(cards) * step, round(height) + 60, self._colour, **self._changes)
        for n, text in enumerate(cards):
            table.card(text, 20 + n * step, 30, height)
        return table

    def labels(self) -> list[str]:
        """The ranks that are seen, from left to right."""
        return [c.label for c in self.seen().cards]
