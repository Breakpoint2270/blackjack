"""The app's picture: a hand of two cards on the dark of the panel.

The card in front is paper with a spade. The one behind it has the colour of a move, for that is what the app is there
for. ``python -m blackjack_coach.ui.icon`` writes the two files that the icons on the desktop and in the menus show.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QImage, QPainter, QPainterPath, QPixmap, QTransform

from ..interfaces import Action
from . import theme

#: What Windows asks for, from a list to the desktop, on screens from 100 to 200 %.
SIZES = (16, 20, 24, 32, 40, 48, 64, 72, 96, 128, 256)
#: Below this there is room for one card only.
_TWO_CARDS = 32


def draw(size: int) -> QImage:
    """The picture with so many pixels on each side."""
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(theme.color(theme.RAIL))
    painter.drawRoundedRect(QRectF(0, 0, size, size), size * 0.2, size * 0.2)
    if size >= _TWO_CARDS:
        painter.scale(size / 100, size / 100)
        _card(painter, QPointF(60, 47), 14, QColor(theme.MOVE_COLORS[Action.HIT]))
        _card(painter, QPointF(38, 53), -8, theme.color(theme.PAPER), spade=True, edge=True)
    else:
        # Whole pixels, or the card would have no clear edge.
        width, height = round(size * 0.56 / 2) * 2, round(size * 0.78 / 2) * 2
        box = QRectF((size - width) / 2, (size - height) / 2, width, height)
        painter.setBrush(theme.color(theme.PAPER))
        painter.drawRoundedRect(box, size * 0.07, size * 0.07)
        painter.setBrush(theme.color(theme.INK))
        painter.drawPath(_spade(box.center(), size * 0.46, stem=0.10))
    painter.end()
    return image


def _card(
    painter: QPainter,
    middle: QPointF,
    turned: float,
    face: QColor,
    *,
    spade: bool = False,
    edge: bool = False,
) -> None:
    painter.save()
    painter.translate(middle)
    painter.rotate(turned)
    box = QRectF(-22, -31, 44, 62)
    if edge:  # the dark between the two cards
        painter.setBrush(theme.color(theme.RAIL))
        painter.drawRoundedRect(box.adjusted(-3, -3, 3, 3), 8, 8)
    painter.setBrush(face)
    painter.drawRoundedRect(box, 5.5, 5.5)
    if spade:
        painter.setBrush(theme.color(theme.INK))
        painter.drawPath(_spade(QPointF(0, 0), 32))
    painter.restore()


def _spade(middle: QPointF, height: float, *, stem: float = 0.055) -> QPainterPath:
    foot = stem + 0.145
    path = QPainterPath(QPointF(0, -0.5))
    path.cubicTo(0.10, -0.28, 0.46, -0.08, 0.46, 0.16)
    path.cubicTo(0.46, 0.40, 0.14, 0.42, stem, 0.20)
    path.cubicTo(stem + 0.015, 0.36, foot - 0.08, 0.46, foot, 0.5)
    path.lineTo(-foot, 0.5)
    path.cubicTo(-foot + 0.08, 0.46, -stem - 0.015, 0.36, -stem, 0.20)
    path.cubicTo(-0.14, 0.42, -0.46, 0.40, -0.46, 0.16)
    path.cubicTo(-0.46, -0.08, -0.10, -0.28, 0, -0.5)
    return QTransform().translate(middle.x(), middle.y()).scale(height, height).map(path)


def app_icon() -> QIcon:
    """For the windows of the app."""
    made = QIcon()
    for size in SIZES:
        made.addPixmap(QPixmap.fromImage(draw(size)))
    return made


def _as_png(image: QImage) -> bytes:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return buffer.data().data()


def write(folder: Path) -> None:
    """``icon.ico`` for Windows, and ``icon.png`` for the others."""
    drawn = [_as_png(draw(size)) for size in SIZES]
    start = 6 + 16 * len(SIZES)
    table = struct.pack("<HHH", 0, 1, len(SIZES))
    for size, picture in zip(SIZES, drawn, strict=True):
        table += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(picture), start)
        start += len(picture)
    (folder / "icon.ico").write_bytes(table + b"".join(drawn))
    (folder / "icon.png").write_bytes(drawn[SIZES.index(256)])


if __name__ == "__main__":
    _app = QGuiApplication(sys.argv[:1])
    write(Path(__file__).parent)
