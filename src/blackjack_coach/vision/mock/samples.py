"""Small pictures to train with: lettering of every kind, mouse pointers on something white, and suits that are
partly covered.

They show more variety than the mock tables do, and more of what is rare there. A number instead of a look decides
what is in a picture, so the same number always gives the same one.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QTransform,
)  # fmt: skip

from .cards import suit_path

#: Outlines of mouse pointers in pixels: arrows with and without a tail, and the hand that points at links.
_POINTERS = (
    ((0, 0), (0, 17), (4, 13.5), (6.7, 19.5), (9.3, 18.4), (6.6, 12.6), (12, 12.6)),
    ((0, 0), (0, 15), (4.2, 11.2), (10.6, 11.2)),
    (
        (5, 1), (6.5, 0), (8, 1), (8, 7.5), (10, 7), (11.2, 8), (13.2, 8), (14.2, 9.2), (16, 10), (16, 16),
        (14, 22), (6, 22), (1.5, 15), (0, 12.5), (1.5, 11.5), (5, 14.5),
    ),
)  # fmt: skip


def written(
    seed: int, fonts: Sequence[str], phrase: Callable[[random.Random], str], *, letters: bool = False
) -> tuple[np.ndarray, list[tuple[str, QRectF]]]:
    """A picture with some lines of text, and which words are written where, or which ``letters``."""
    rng = random.Random(f"words {seed}")
    size = rng.choice([rng.uniform(9, 20), rng.uniform(16, 40), rng.uniform(30, 72)])
    font = QFont(rng.choice(fonts))
    font.setPixelSize(round(size))
    font.setWeight(
        rng.choice([QFont.Weight.Normal, QFont.Weight.Bold, QFont.Weight.Bold, QFont.Weight.Black])
    )
    font.setItalic(rng.random() < 0.15)
    if rng.random() < 0.3:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, size * rng.uniform(-0.02, 0.35))
    if rng.random() < 0.2:
        font.setStretch(rng.randint(75, 130))
    if rng.random() < 0.5:
        font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    metrics = QFontMetricsF(font)
    lines = [phrase(rng) for _ in range(rng.choice([1, 1, 1, 2, 3]))]
    pad = rng.uniform(0.5, 1.5) * size + 8
    wide = max(metrics.horizontalAdvance(line) for line in lines) + 2 * pad
    step = metrics.height() * rng.uniform(1.0, 1.3)
    high = step * len(lines) + 2 * pad

    image = QImage(max(16, int(wide)), max(16, int(high)), QImage.Format.Format_RGB32)
    p = QPainter(image)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    ground = _paint_ground(p, QRectF(0, 0, image.width(), image.height()), pad, rng)
    ink = _contrasting(ground, rng)
    style = rng.choice(["plain", "plain", "plain", "outline", "shadow", "soft shadow"])
    places: list[tuple[str, QRectF]] = []
    y = pad + metrics.ascent()
    centred = rng.random() < 0.7
    for line in lines:
        x = (wide - metrics.horizontalAdvance(line)) / 2 if centred else pad
        path = QPainterPath()
        path.addText(QPointF(x, y), font, line)
        edge = QColor(0, 0, 0) if ink.lightness() > 110 else QColor(255, 255, 255)
        if style == "outline":
            p.strokePath(path, QPen(edge, size * rng.uniform(0.05, 0.14)))
        elif style == "shadow":
            p.fillPath(QTransform.fromTranslate(0.05 * size, 0.06 * size).map(path), edge)
        elif style == "soft shadow":
            for k in range(1, 5):
                edge.setAlpha(45)
                p.strokePath(path, QPen(edge, size * 0.05 * k))
        if style == "outline" or rng.random() < 0.3:
            p.fillPath(path, ink)
        else:
            p.setPen(ink)
            p.setFont(font)
            p.drawText(QPointF(x, y), line)
        start = 0
        for word in line if letters else line.split(" "):
            bare = word if letters else word.rstrip(".…:!")
            shape = QPainterPath()
            shape.addText(QPointF(x + metrics.horizontalAdvance(line[:start]), y), font, bare)
            if bare.strip():
                places.append((bare, shape.boundingRect()))
            start += len(word) + (not letters)
        y += step
    p.end()
    return _worn(_pixels(image), places, rng)


def _paint_ground(p: QPainter, box: QRectF, pad: float, rng: random.Random) -> QColor:
    """Cloth, or a panel on it. Returns the colour behind the text."""
    cloth = QColor.fromHsv(rng.randrange(360), rng.randint(0, 220), rng.randint(20, 200))
    p.fillRect(box, cloth)
    for _ in range(rng.choice([0, 0, 40, 200])):  # a pattern in the cloth
        p.setPen(QColor(0, 0, 0, 25) if rng.random() < 0.5 else QColor(255, 255, 255, 20))
        x, y = rng.uniform(0, box.width()), rng.uniform(0, box.height())
        p.drawLine(QPointF(x, y), QPointF(x + rng.uniform(-6, 6), y + rng.uniform(-6, 6)))
    if rng.random() < 0.5:
        return cloth
    panel = rng.choice([QColor(12, 12, 18), QColor(250, 250, 248), QColor(140, 20, 30), QColor(30, 60, 120)])
    margin = pad * rng.uniform(0.0, 0.7)
    corner = rng.choice([0, 6, 12])
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(panel)
    p.drawRoundedRect(box.adjusted(margin, margin, -margin, -margin), corner, corner)
    return panel


def _contrasting(ground: QColor, rng: random.Random) -> QColor:
    """An ink that can be read on this ground."""
    while True:
        ink = QColor.fromHsv(rng.randrange(360), rng.choice([0, 0, 60, 200]), rng.randint(0, 255))
        apart = [
            abs(ink.red() - ground.red()),
            abs(ink.green() - ground.green()),
            abs(ink.blue() - ground.blue()),
        ]
        if max(apart) >= 90:
            return ink


def _worn(
    pixels: np.ndarray, places: list[tuple[str, QRectF]], rng: random.Random
) -> tuple[np.ndarray, list[tuple[str, QRectF]]]:
    """Slightly blurred, compressed or rescaled, like a browser at an odd zoom."""
    if rng.random() < 0.3:
        zoom = rng.uniform(0.75, 1.4)
        way = rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC])
        pixels = cv2.resize(pixels, None, fx=zoom, fy=zoom, interpolation=way)
        turn = QTransform.fromScale(zoom, zoom)
        places = [(word, turn.mapRect(box)) for word, box in places]
    if rng.random() < 0.2:
        pixels = cv2.GaussianBlur(pixels, (3, 3), rng.uniform(0.3, 0.9))
    if rng.random() < 0.2:
        _, packed = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(50, 95)])
        pixels = cv2.imdecode(packed, cv2.IMREAD_COLOR)
    return pixels, places


def pointed(seed: int) -> np.ndarray:
    """A mouse pointer near the upper left corner of something white, such as a button."""
    rng = random.Random(f"pointers {seed}")
    image = QImage(240, 220, QImage.Format.Format_RGB32)
    image.fill(QColor.fromHsv(rng.randrange(360), rng.randint(0, 220), rng.randint(20, 150)))
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    x, y, w, h = (rng.uniform(*span) for span in ((20, 40), (20, 40), (60, 180), (28, 170)))
    corner, white = rng.choice([0, 4, 8, 12]), rng.randint(215, 255)
    p.setPen(QColor(60, 60, 60) if rng.random() < 0.5 else Qt.PenStyle.NoPen)
    p.setBrush(QColor(white, white, white))
    p.drawRoundedRect(QRectF(x, y, w, h), corner, corner)
    size = rng.choice([1.0, 1.0, 1.25, 1.5, 2.0])
    left, top = x + rng.uniform(-3, 26), y + rng.uniform(-4, min(h - 12, 40))
    fill, rim = Qt.GlobalColor.black, Qt.GlobalColor.white
    if rng.random() < 0.4:
        fill, rim = rim, fill
    p.setPen(QPen(rim, rng.uniform(0.9, 1.8)))
    p.setBrush(fill)
    outline = rng.choice(_POINTERS)
    p.drawPolygon(QPolygonF([QPointF(left + size * a, top + size * b) for a, b in outline]))
    p.end()
    return _worn(_pixels(image), [], rng)[0]


def covered(seed: int) -> np.ndarray:
    """Large suits in the corners of white boxes, as in the pictures of court cards, each half under another card.

    The upper half of a diamond or a spade is a filled triangle, and the round corner of the card that covers the
    rest leaves something like a leg at its side. That looks much like a small ace.
    """
    rng = random.Random(f"covered suits {seed}")
    image = QImage(360, 250, QImage.Format.Format_RGB32)
    image.fill(QColor.fromHsv(rng.randrange(360), rng.randint(0, 220), rng.randint(20, 150)))
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    usual = rng.uniform(9, 46)
    for place in range(6):
        x, y = 12 + 116 * (place % 3), 12 + 118 * (place // 3)
        p.setClipRect(QRectF(x - 2, y - 2, 108, 110))
        size = usual * rng.uniform(0.8, 1.25)
        wide = size * rng.uniform(0.8, 1.2)  # hardly any suit is wider than high
        white = rng.randint(235, 255)
        p.setPen(QPen(rng.choice([QColor(20, 20, 20), QColor(30, 60, 140), QColor(170, 170, 170)]), 1.2))
        p.setBrush(QColor(white, white, white))
        p.drawRect(QRectF(x, y, 100, 100))
        left, top = x + 1 + rng.uniform(0.02, 0.4) * size, y + 1 + rng.uniform(0.02, 0.4) * size
        turned = QTransform().translate(left + wide / 2, top + size / 2)
        turned.scale(wide, size if rng.random() < 0.75 else -size)
        ink = rng.choice([QColor(15, 15, 20), QColor(205, 20, 30), QColor(20, 60, 190), QColor(0, 120, 60)])
        p.fillPath(turned.map(suit_path(rng.choice("shdc"))), ink)
        # The next card covers the lower part, or the right one, or both.
        way = rng.choice(["below", "right", "corner", "corner", "corner"])
        cut_x = x - 20 if way == "below" else left + rng.choice([rng.uniform(-0.1, 0.4), rng.random()]) * wide
        cut_y = y - 20 if way == "right" else top + rng.choice([rng.uniform(0.4, 0.7), rng.random()]) * size
        corner = rng.uniform(0.0, 0.5) * size
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 22))
        for k in range(rng.choice([0, 0, 4])):  # its shadow
            p.drawRoundedRect(QRectF(cut_x - k, cut_y - k, 200, 200), corner, corner)
        p.setPen(QPen(QColor(*[rng.choice([20, 120, 190])] * 3), rng.uniform(0.8, 1.6)))
        p.setBrush(QColor(white, white, white))
        p.drawRoundedRect(QRectF(cut_x, cut_y, 200, 200), corner, corner)
    p.end()
    return _worn(_pixels(image), [], rng)[0]


def _pixels(image: QImage) -> np.ndarray:
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1, 4)
    return pixels[:, : image.width(), :3].copy()
