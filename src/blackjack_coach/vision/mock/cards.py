"""Draws playing cards the way simulators do: index in the corner, pips, court pictures, patterned backs.

Suits are vector shapes, not font glyphs, so they look the same on every computer. Every face is drawn once,
kept as a picture and then only copied, which keeps whole shoes quick to replay.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QTransform,
)

from .drawn import drawn_ranks
from .game import SUITS, Card
from .looks import RGB, CardStyle

_YELLOW, _SKIN, _BLUE = QColor(246, 200, 60), QColor(255, 226, 196), QColor(36, 70, 160)


def colour(rgb: RGB, alpha: float = 1.0) -> QColor:
    made = QColor(*rgb)
    made.setAlphaF(alpha)
    return made


# -- Shapes --


@lru_cache(maxsize=8)
def suit_path(suit: str) -> QPainterPath:
    """The suit's outline, one unit high and centred on the origin."""
    path = QPainterPath()
    if suit == "d":
        path.moveTo(0, -0.5)
        for x, y in ((0.36, 0), (0, 0.5), (-0.36, 0), (0, -0.5)):
            # Slightly hollow sides, like printed diamonds.
            last = path.currentPosition()
            path.quadTo((last.x() + x) * 0.46, (last.y() + y) * 0.46, x, y)
    elif suit == "h":
        _heart(path, tip=0.5, top=-0.5)
    elif suit == "s":
        _heart(path, tip=-0.5, top=0.32)
        path = path.united(_stem())
    else:
        for x, y in ((0, -0.255), (-0.235, 0.09), (0.235, 0.09)):
            lobe = QPainterPath()
            lobe.addEllipse(QPointF(x, y), 0.245, 0.245)
            path = path.united(lobe)
        middle = QPainterPath()
        middle.addRect(QRectF(-0.12, -0.14, 0.24, 0.28))
        path = path.united(middle).united(_stem())
    return path


def _heart(path: QPainterPath, tip: float, top: float) -> None:
    """A heart from ``tip`` to ``top``; upside down it is a spade without its stem."""
    size = top - tip
    path.moveTo(0, tip)
    path.cubicTo(-0.14, tip + 0.25 * size, -0.5, tip + 0.44 * size, -0.5, tip + 0.72 * size)
    path.cubicTo(-0.5, tip + 0.93 * size, -0.34, top, -0.25, top)
    path.cubicTo(-0.12, top, -0.02, tip + 0.9 * size, 0, tip + 0.76 * size)
    path.cubicTo(0.02, tip + 0.9 * size, 0.12, top, 0.25, top)
    path.cubicTo(0.34, top, 0.5, tip + 0.93 * size, 0.5, tip + 0.72 * size)
    path.cubicTo(0.5, tip + 0.44 * size, 0.14, tip + 0.25 * size, 0, tip)


def _stem() -> QPainterPath:
    stem = QPainterPath()
    stem.moveTo(-0.045, 0.0)
    stem.quadTo(-0.04, 0.4, -0.2, 0.5)
    stem.lineTo(0.2, 0.5)
    stem.quadTo(0.04, 0.4, 0.045, 0.0)
    stem.closeSubpath()
    return stem


@lru_cache(maxsize=512)
def _text_path(
    text: str, family: str, weight: int, italic: bool, squeeze: float, embolden: float, ten_gap: float
) -> QPainterPath:
    """``text`` in the index font: capitals one unit high, starting at x = 0, baseline at y = 0."""
    font = QFont(family)
    font.setPixelSize(200)
    font.setWeight(QFont.Weight(weight))
    font.setItalic(italic)
    capital = QPainterPath()
    capital.addText(0, 0, font, "E")
    unit = capital.boundingRect().height()
    path, x = QPainterPath(), 0.0
    for letter in text:
        glyph = QPainterPath()
        glyph.addText(0, 0, font, letter)
        box = glyph.boundingRect()
        gap = 0.0 if not x else unit * (0.09 + ten_gap)
        path.addPath(glyph.translated(x + gap - box.left(), 0))
        x += gap + box.width()
    if len(text) > 1:  # a wide "10" is squeezed into the index column
        squeeze *= min(1.0, 1.25 * unit / (x * squeeze))
    path = QTransform.fromScale(squeeze / unit, 1 / unit).map(path)
    return _stroked(path, 2 * embolden) if embolden else path


def _rank_paths(style: CardStyle) -> dict[str, QPainterPath]:
    """The ranks as they are written on these cards."""
    texts = ("A", *"23456789", style.ten, *"JQK")
    if style.drawn is not None:
        return {text: drawn_ranks(style.drawn)[text] for text in texts}
    shape = (style.font, style.weight, style.italic, style.squeeze, style.embolden, style.ten_gap)
    return {text: _text_path(text, *shape) for text in texts}


def _stroked(path: QPainterPath, width: float) -> QPainterPath:
    """The path made bolder by an outline."""
    # The stroker flattens curves in units of the path, so work at a size where that is not visible.
    big = QTransform.fromScale(100, 100).map(path)
    stroker = QPainterPathStroker()
    stroker.setWidth(width * 100)
    stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return QTransform.fromScale(0.01, 0.01).map(big.united(stroker.createStroke(big)).simplified())


# -- Cards --


@dataclass(frozen=True, slots=True)
class Face:
    """A finished card picture and where its rank symbol sits, in card pixels."""

    image: QImage
    rank: QRectF


class CardArt:
    """All faces and the back of one card style at one size.

    ``height`` is in scene units; ``zoom`` says how many pixels one unit has on the screen. The finished
    pictures have exactly that many pixels.
    """

    def __init__(self, style: CardStyle, height: float, seed: int, zoom: float = 1.0) -> None:
        self.style = style
        self.height = height
        self.width = height * style.aspect
        self._zoom = zoom
        self._seed = seed
        self._faces: dict[Card, Face] = {}
        self._back: QImage | None = None
        self._ranks = _rank_paths(style)
        em = style.rank_height * height
        self._em = em
        boxes = [p.boundingRect() for p in self._ranks.values()]
        self._column = max(box.width() for box in boxes) * em
        self._descent = max(0.0, *(box.bottom() for box in boxes)) * em  # the tail of a Q
        # The margin starts inside the border line, and hardly anybody prints right up to the edge.
        rim = style.border + (0.03 * height if style.inner_frame else 0.0)
        least = 1.0 / zoom if style.crowded else max(3.0 / zoom, 0.13 * em)
        self._left, self._top = (rim + max(least, m * height) for m in style.margin)

    @property
    def index_width(self) -> float:
        """From the card's left edge to the right end of the widest index."""
        extra = self._em * (0.14 + self.style.suit_size) if self.style.suit_place == "beside" else 0.0
        return self._left + self._column + extra

    @property
    def index_height(self) -> float:
        """From the card's top edge to the lower end of the index."""
        extra = self._suit_gap + self._em * self.style.suit_size if self.style.suit_place == "below" else 0.0
        return self._top + self._em + max(extra, self._descent)

    @property
    def _lower_index(self) -> str:
        """The second index, unless the first one already reaches across half the card."""
        crowded = self.index_height > 0.47 * self.height and self.index_width > 0.47 * self.width
        return "none" if crowded else self.style.lower_index

    @property
    def _suit_gap(self) -> float:
        """Between the baseline of the rank and the small suit below. The tail of a Q needs room, too."""
        return max(0.18 * self._em, self._descent + 0.08 * self._em)

    def face(self, card: Card) -> Face:
        if card not in self._faces:
            self._faces[card] = self._draw_face(card)
        return self._faces[card]

    def back(self) -> QImage:
        if self._back is None:
            self._back = self._draw_back()
        return self._back

    # .. drawing ..

    def _canvas(self) -> tuple[QImage, QPainter]:
        """An empty picture to draw on, in the resolution the cards are "stored" in."""
        r = self.style.raster * self._zoom
        image = QImage(
            math.ceil(self.width * r), math.ceil(self.height * r), QImage.Format.Format_ARGB32_Premultiplied
        )
        image.fill(Qt.GlobalColor.transparent)
        p = QPainter(image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(image.width() / self.width, image.height() / self.height)
        return image, p

    def _to_screen_size(self, image: QImage) -> QImage:
        if self.style.raster == 1.0:
            return image
        return image.scaled(
            math.ceil(self.width * self._zoom),
            math.ceil(self.height * self._zoom),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def _outline(self, inset: float) -> QPainterPath:
        path = QPainterPath()
        radius = max(0.0, self.style.corner * self.width - inset)
        path.addRoundedRect(
            QRectF(inset, inset, self.width - 2 * inset, self.height - 2 * inset), radius, radius
        )
        return path

    def _blank(self, p: QPainter) -> None:
        s = self.style
        fade = QLinearGradient(0, 0, 0, self.height)
        fade.setColorAt(0, colour(s.paper))
        fade.setColorAt(1, colour(s.paper_end))
        p.fillPath(self._outline(0), QBrush(fade))
        if s.border:
            p.setPen(QPen(colour(s.border_colour), s.border))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(self._outline(s.border / 2))
        if s.inner_frame:
            p.setPen(QPen(colour(s.border_colour), 1))
            p.drawPath(self._outline(0.022 * self.height))

    def _draw_face(self, card: Card) -> Face:
        image, p = self._canvas()
        self._blank(p)
        ink = colour(self.style.colours[SUITS.index(card.suit)])
        self._draw_middle(p, card, ink)
        rank = self._draw_index(p, card, ink)
        if self.style.sheen:
            self._gloss(p)
        if self._lower_index == "rotated":
            self._half_turn(p, lambda: self._draw_index(p, card, ink))
        elif self._lower_index == "upright":
            self._draw_lower_right(p, card, ink)
        if self.style.four_corners and self.index_width < 0.36 * self.width:
            self._draw_index(p, card, ink, right=True)
            self._half_turn(p, lambda: self._draw_index(p, card, ink, right=True))
        p.end()
        return Face(self._to_screen_size(image), rank)

    def _gloss(self, p: QPainter) -> None:
        """Light from the top left, which also lightens the print under it."""
        fall = QLinearGradient(0, 0, 0.62 * self.width, 0.45 * self.height)
        fall.setColorAt(0, QColor(255, 255, 255, round(150 * self.style.sheen)))
        fall.setColorAt(1, QColor(255, 255, 255, 0))
        p.fillPath(self._outline(0), QBrush(fall))

    def _half_turn(self, p: QPainter, draw) -> None:
        p.save()
        p.translate(self.width, self.height)
        p.rotate(180)
        draw()
        p.restore()

    def _text(self, card: Card) -> str:
        return self.style.ten if card.label == "10" else card.label

    def _draw_index(self, p: QPainter, card: Card, ink: QColor, *, right: bool = False) -> QRectF:
        """Rank and small suit in the top left corner (or top right). Returns the rank's rectangle."""
        s, em = self.style, self._em
        path = self._ranks[self._text(card)]
        box = path.boundingRect()
        w = box.width() * em
        slack = (self._column - w) / 2 if s.centred_index and s.suit_place != "beside" else 0.0
        x = self._left + slack
        if right:
            x = self.width - x - w
        placed = QTransform().translate(x, self._top + em).scale(em, em).translate(-box.left(), 0).map(path)
        p.fillPath(placed, ink)
        size = s.suit_size * em
        if s.suit_place == "below":
            y = self._top + em + self._suit_gap
            self._suit(p, card.suit, ink, x + w / 2, y + size / 2, size)
        elif s.suit_place == "beside" and not right:
            self._suit(p, card.suit, ink, x + w + em * 0.14 + size * 0.45, self._top + em / 2, size)
        return placed.boundingRect()

    def _draw_lower_right(self, p: QPainter, card: Card, ink: QColor) -> None:
        """Upright rank in the bottom right corner, as many web pages have it."""
        path, em = self._ranks[self._text(card)], self._em
        box = path.boundingRect()
        x, y = self.width - self._left - box.width() * em, self.height - self._top
        p.fillPath(QTransform().translate(x, y).scale(em, em).translate(-box.left(), 0).map(path), ink)

    def _suit(
        self, p: QPainter, suit: str, ink: QColor, x: float, y: float, size: float, *, flip: bool = False
    ) -> None:
        turned = QTransform().translate(x, y).scale(size * self.style.suit_width, -size if flip else size)
        p.fillPath(turned.map(suit_path(suit)), ink)

    # .. the middle of the face ..

    def _free_box(self) -> QRectF:
        """The larger of the two areas that the index leaves free: beside it, or below it."""
        w, h = self.width, self.height
        x, y = self.index_width + 0.03 * w, self.index_height + 0.02 * h
        lower = self._lower_index != "none"
        beside = QRectF(x, 0.12 * h, (w - x if lower else 0.93 * w) - x, 0.76 * h)
        below = QRectF(0.08 * w, y, 0.84 * w, (h - y if lower else 0.94 * h) - y)
        return max(beside, below, key=lambda box: min(box.width(), box.height()))

    def _draw_middle(self, p: QPainter, card: Card, ink: QColor) -> None:
        s, h = self.style, self.height
        if s.face == "corner suit":  # every card alike: a large suit in the bottom right corner
            size = 0.33 * h
            x, y = self.width - 0.07 * self.width - 0.45 * size, h - 0.06 * h - size / 2
            self._suit(p, card.suit, ink, x, y, size)
        elif s.face == "jumbo":
            free = self._free_box()
            size = min(0.42 * h, 0.95 * free.width(), 0.95 * free.height())
            self._suit(p, card.suit, ink, free.right() - size / 2, free.bottom() - size / 2, size)
        elif s.face == "blank" and card.label not in "JQK":
            return
        elif card.label in "JQK":
            self._draw_court(p, card, ink)
        elif card.label == "A" or s.face == "big suit" or not self._draw_pips(p, card, ink):
            self._draw_big_suit(p, card, ink)

    def _draw_big_suit(self, p: QPainter, card: Card, ink: QColor) -> None:
        free = self._free_box()
        size = min(0.40 * self.height, free.width(), free.height())
        if size > 0.13 * self.height:
            self._suit(p, card.suit, ink, free.center().x(), free.center().y(), size)

    def _draw_pips(self, p: QPainter, card: Card, ink: QColor) -> bool:
        """The usual arrangement. False if a wide index leaves no room for it."""
        w, h = self.width, self.height
        size = min(0.175 * h, (w / 2 - self.index_width) / 1.45)
        if size < 0.1 * h:
            return False
        left = max(0.30 * w, self.index_width + size * 0.55)
        top, bottom = 0.19 * h, 0.81 * h
        if self.style.crowded:
            left, top, bottom = self.index_width + 0.01 * w + 0.5 * size, 0.14 * h, 0.86 * h
        for column, rows in _PIPS[card.value]:
            x = (left, w / 2, w - left)[column]
            for row in rows:
                y = top + (bottom - top) * row
                self._suit(p, card.suit, ink, x, y, size, flip=row > 0.5)
        return True

    def _draw_court(self, p: QPainter, card: Card, ink: QColor) -> None:
        w, h = self.width, self.height
        inset = max(0.2 * w, self.index_width + max(0.03 * w, 2.5 / self._zoom))
        if self.style.crowded:
            inset = self.index_width + 0.01 * w
        if self.style.court == "picture" and inset < 0.34 * w:
            above = 0.075 * h if self.style.framed else 0.03 * h
            self._picture(p, QRectF(inset, above, w - 2 * inset, h - 2 * above), card, ink)
            return
        free = self._free_box()
        x, y, side = free.center().x(), free.center().y(), min(free.width(), free.height())
        if self.style.court == "letter":
            path = self._ranks[card.label]
            box = path.boundingRect()
            em = min(0.34 * h, 0.8 * side, 0.9 * free.width() / box.width())
            at = QTransform().translate(x - box.width() * em / 2, y + em / 2).scale(em, em)
            p.fillPath(at.translate(-box.left(), 0).map(path), ink)
        elif side > 0.2 * h:
            unit = min(side, 0.42 * h)
            self._crown(
                p, QRectF(x - 0.36 * unit, y - 0.5 * unit, 0.72 * unit, 0.36 * unit), _YELLOW, card.label
            )
            self._suit(p, card.suit, ink, x, y + 0.22 * unit, 0.5 * unit)

    def _crown(self, p: QPainter, box: QRectF, fill: QColor, label: str) -> None:
        spikes = {"K": 5, "Q": 3, "J": 2}[label]
        path = QPainterPath(box.bottomLeft())
        for n in range(spikes):
            x = box.left() + box.width() * n / max(1, spikes - 1)
            path.lineTo(x, box.top())
            if n < spikes - 1:
                path.lineTo(x + box.width() / (2 * (spikes - 1)), box.top() + 0.55 * box.height())
        path.lineTo(box.bottomRight())
        path.closeSubpath()
        p.setPen(QPen(QColor(40, 30, 10), max(0.6, 0.006 * self.height)))
        p.setBrush(fill)
        p.drawPath(path)

    def _picture(self, p: QPainter, frame: QRectF, card: Card, ink: QColor) -> None:
        """A court figure, drawn once for the upper half and once more upside down."""
        rng = random.Random(f"{self._seed} {card.label}{card.suit}")
        line = QPen(QColor(24, 24, 40), max(0.6, 0.007 * self.height))
        robe = [QColor(200, 32, 44), _BLUE, _YELLOW, QColor(28, 28, 34)]
        rng.shuffle(robe)
        tilt = rng.uniform(-0.06, 0.06)

        def half() -> None:
            f, middle = frame, self.height / 2
            tall = middle - f.top()
            cx = f.center().x() + tilt * f.width()
            p.save()
            p.setClipRect(QRectF(f.left(), f.top(), f.width(), tall))
            p.setPen(line)
            shoulders = f.top() + 0.5 * tall
            body = QPainterPath(QPointF(f.left(), middle))
            body.lineTo(f.left(), shoulders + 0.16 * tall)
            body.quadTo(cx - 0.25 * f.width(), shoulders - 0.04 * tall, cx, shoulders)
            body.quadTo(cx + 0.25 * f.width(), shoulders - 0.04 * tall, f.right(), shoulders + 0.16 * tall)
            body.lineTo(f.right(), middle)
            body.closeSubpath()
            p.setBrush(robe[0])
            p.drawPath(body)
            p.save()
            p.setClipPath(body, Qt.ClipOperation.IntersectClip)
            for n in range(5):  # slanted bands on the robe
                p.setBrush(robe[1 + n % 3])
                x = f.left() + f.width() * (0.05 + 0.22 * n)
                band = QPainterPath(QPointF(x, shoulders - 0.1 * tall))
                band.lineTo(x + 0.09 * f.width(), shoulders - 0.1 * tall)
                band.lineTo(x - 0.05 * f.width(), middle)
                band.lineTo(x - 0.16 * f.width(), middle)
                band.closeSubpath()
                p.drawPath(band)
            for n in range(4):
                p.setBrush(_YELLOW)
                p.drawEllipse(
                    QPointF(cx, shoulders + (0.1 + 0.12 * n) * tall), 0.02 * self.height, 0.02 * self.height
                )
            p.restore()
            head = QPointF(cx, f.top() + 0.34 * tall)
            rx, ry = 0.17 * f.width(), 0.135 * tall
            p.setBrush(QColor(60, 40, 20) if card.label == "J" else _YELLOW)
            drop = 0.12 if card.label == "Q" else 0.03
            p.drawEllipse(QPointF(cx, head.y() + drop * tall), rx * 1.5, ry * 1.35)
            p.setBrush(_SKIN)
            p.drawEllipse(head, rx, ry)
            if card.label == "K":
                p.setBrush(QColor(250, 250, 250))
                p.drawEllipse(QPointF(cx, head.y() + ry * 0.95), rx * 0.75, ry * 0.5)
            p.setBrush(line.color())
            for side in (-1, 1):
                dot = 0.007 * self.height
                p.drawEllipse(QPointF(cx + side * rx * 0.42, head.y() - ry * 0.15), dot, dot)
            p.setPen(QPen(QColor(190, 40, 50), line.widthF()))
            p.drawLine(
                QPointF(cx - rx * 0.3, head.y() + ry * 0.5), QPointF(cx + rx * 0.3, head.y() + ry * 0.5)
            )
            crown = QRectF(cx - rx * 1.35, f.top() + 0.06 * tall, rx * 2.7, 0.15 * tall)
            self._crown(p, crown, _YELLOW if card.label != "J" else robe[1], card.label)
            p.setPen(line)
            staff = f.left() + (0.1 if rng.random() < 0.5 else 0.9) * f.width()
            p.setBrush(robe[2])
            p.drawRect(QRectF(staff - 0.012 * self.height, f.top() + 0.3 * tall, 0.024 * self.height, tall))
            p.drawEllipse(QPointF(staff, f.top() + 0.28 * tall), 0.035 * self.height, 0.035 * self.height)
            small = 0.13 * self.height
            aside = 0.5 if self.style.crowded else 0.62
            self._suit(p, card.suit, ink, f.left() + aside * small, f.top() + 0.65 * small, small)
            p.restore()

        half()
        self._half_turn(p, half)
        if not self.style.framed:
            return
        p.setPen(QPen(ink if rng.random() < 0.5 else _BLUE, max(0.8, 0.008 * self.height)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(frame)

    def _draw_back(self) -> QImage:
        s = self.style
        image, p = self._canvas()
        self._blank(p)
        rim = s.back_margin * self.width
        inner = self._outline(max(rim, s.border))
        base = colour(s.back_colour)
        p.fillPath(inner, base)
        p.setClipPath(inner)
        light = QColor(255, 255, 255, 150)
        step = 0.075 * self.height
        if s.back == "lattice":
            p.setPen(QPen(light, max(0.8, 0.01 * self.height)))
            for n in range(-20, 40):
                p.drawLine(QPointF(n * step, 0), QPointF(n * step + self.height, self.height))
                p.drawLine(QPointF(n * step, 0), QPointF(n * step - self.height, self.height))
        elif s.back == "stripes":
            p.setPen(QPen(light, 0.35 * step))
            for n in range(-20, 40):
                p.drawLine(QPointF(n * step, 0), QPointF(n * step + self.height, self.height))
        elif s.back == "logo":
            p.setPen(QPen(light, max(1.0, 0.012 * self.height)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(self.width / 2, self.height / 2), 0.28 * self.width, 0.28 * self.width)
            self._suit(
                p, "s", QColor(255, 255, 255, 220), self.width / 2, self.height / 2, 0.22 * self.height
            )
        p.end()
        return self._to_screen_size(image)


#: Pip positions: (column, rows) with rows as fractions of the pip area, from top to bottom.
_PIPS: dict[int, tuple[tuple[int, tuple[float, ...]], ...]] = {
    2: ((1, (0, 1)),),
    3: ((1, (0, 0.5, 1)),),
    4: ((0, (0, 1)), (2, (0, 1))),
    5: ((0, (0, 1)), (2, (0, 1)), (1, (0.5,))),
    6: ((0, (0, 0.5, 1)), (2, (0, 0.5, 1))),
    7: ((0, (0, 0.5, 1)), (2, (0, 0.5, 1)), (1, (0.25,))),
    8: ((0, (0, 0.5, 1)), (2, (0, 0.5, 1)), (1, (0.25, 0.75))),
    9: ((0, (0, 1 / 3, 2 / 3, 1)), (2, (0, 1 / 3, 2 / 3, 1)), (1, (0.5,))),
    10: ((0, (0, 1 / 3, 2 / 3, 1)), (2, (0, 1 / 3, 2 / 3, 1)), (1, (1 / 6, 5 / 6))),
}
