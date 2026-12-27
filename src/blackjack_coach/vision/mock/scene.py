"""Draws any moment of a timeline, and says exactly which cards can be seen in that picture.

``Scene.frame(t)`` returns the picture as the screen grabber would deliver it. The window of the mock table
shows the very same pictures in real time.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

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
)

from ...interfaces import Zone
from . import game as g
from .cards import colour
from .looks import RGB
from .timeline import CardSprite, Note, Timeline

_CHIPS: tuple[tuple[str, RGB], ...] = (
    ("1", (232, 232, 232)), ("5", (196, 36, 46)), ("10", (32, 84, 180)), ("25", (24, 128, 70)),
    ("50", (222, 128, 30)), ("100", (28, 28, 32)), ("500", (112, 46, 150)),
)  # fmt: skip
_POINTER = ((0, 0), (0, 17), (4, 13.5), (6.7, 19.5), (9.3, 18.4), (6.6, 12.6), (12, 12.6))


@dataclass(frozen=True, slots=True)
class VisibleCard:
    """A face-up card in one picture."""

    number: int  # which physical card it is
    label: str
    suit: str
    zone: Zone
    hand: int
    round: int  # in which it was dealt
    rank: tuple[float, float, float, float]  # x, y, w, h of the rank symbol, in pixels
    face: tuple[float, float, float, float]  # x, y, w, h of the whole card, in pixels
    clear: float  # share of the rank symbol that nothing covers
    flat: bool  # not turning over and not half faded
    resting: bool


def _on_its_side(sprite: CardSprite, x: float, y: float) -> QTransform:
    """From a card that stands with its top left corner at (0, 0) to the same card lying on its side, turned
    against the clock, in the room that starts at (x, y)."""
    wide, high = sprite.size
    return QTransform().translate(x + wide / 2, y + high / 2).rotate(-90).translate(-high / 2, -wide / 2)


class Scene:
    """A timeline with a face."""

    def __init__(self, timeline: Timeline) -> None:
        self.timeline = timeline
        self.look = timeline.look
        z = self.look.zoom
        self.pixels = (round(timeline.size[0] * z), round(timeline.size[1] * z))
        self._rng = random.Random(f"mock scene {self.look.seed}")
        self._shadows: dict[tuple[int, int], QImage] = {}
        self._pointer_size = self._rng.choice([1.0, 1.0, 1.3, 1.6])
        self._black_pointer = self._rng.random() < 0.3
        self._message_y = self._rng.uniform(0.38, 0.45)
        self._message_size = self._rng.uniform(0.04, 0.085)
        self._background = self._draw_background()

    # .. pictures ..

    def frame(self, t: float) -> np.ndarray:
        """The picture at time ``t`` as BGR bytes."""
        image = QImage(*self.pixels, QImage.Format.Format_RGB32)
        painter = QPainter(image)
        self.paint(painter, t)
        painter.end()
        picture = _as_array(image)
        if self.look.blur:
            picture = cv2.GaussianBlur(picture, (0, 0), self.look.blur)
        return picture

    def paint(self, p: QPainter, t: float) -> None:
        line = self.timeline
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(0, 0, self._background)
        p.scale(self.look.zoom, self.look.zoom)
        self._draw_counter(p, t)
        self._draw_bets(p, t)
        if line.interactive:
            for text, box, ready in line.choices():
                p.setOpacity(1.0 if ready else 0.35)
                self._draw_button(p, QRectF(*box), text)
            p.setOpacity(1.0)
        self._draw_highlight(p, t)
        for sprite in line.cards:
            self._draw_card(p, sprite, t)
        for key in line.badges:
            self._draw_badge(p, key, t)
        for note in line.notes:
            if note.start <= t < note.end:
                self._draw_note(p, note)
        if line.pointer is not None:
            path = self._pointer_path(t)
            fill, rim = (Qt.GlobalColor.black, Qt.GlobalColor.white)
            if not self._black_pointer:
                fill, rim = rim, fill
            p.setPen(QPen(rim, 1.1))
            p.setBrush(fill)
            p.drawPath(path)

    # .. truth ..

    def cards_at(self, t: float) -> list[VisibleCard]:
        """Every face-up card in the picture at ``t``, with how much of its rank can really be seen."""
        line, z = self.timeline, self.look.zoom
        sprites = [c for c in line.cards if c.born <= t < c.leaves[1]]
        above = [p for key in line.badges if (p := self._badge_shape(key, t)) is not None]
        above += [self._note_shape(n) for n in line.notes if n.start <= t < n.end]
        if line.pointer is not None:
            above.append(self._pointer_path(t))
        found = []
        for n, sprite in enumerate(sprites):
            if not sprite.face_up(t):
                continue
            x, y = sprite.path.at(t)
            wide, high = sprite.size
            rank = sprite.art.face(sprite.card).rank
            rank = _on_its_side(sprite, x, y).mapRect(rank) if sprite.sideways else rank.translated(x, y)
            covers = above + [self._card_shape(other, t) for other in sprites[n + 1 :]]
            squeeze, middle = sprite.squeeze(t), x + wide / 2
            if squeeze < 1:  # turning over: everything moves towards the middle
                rank = QRectF(
                    middle + (rank.x() - middle) * squeeze, rank.y(), rank.width() * squeeze, rank.height()
                )
            found.append(
                VisibleCard(
                    number=sprite.number,
                    label=sprite.card.label,
                    suit=sprite.card.suit,
                    zone=sprite.zone,
                    hand=sprite.hand,
                    round=sprite.round,
                    rank=(rank.x() * z, rank.y() * z, rank.width() * z, rank.height() * z),
                    face=(x * z, y * z, wide * z, high * z),
                    clear=_uncovered(rank, covers, QRectF(0, 0, *line.size)),
                    flat=sprite.squeeze(t) > 0.97 and sprite.opacity(t) > 0.9,
                    resting=not sprite.path.moving(t),
                )
            )
        return found

    def _card_shape(self, sprite: CardSprite, t: float) -> QPainterPath:
        x, y = sprite.path.at(t)
        wide, high = sprite.size
        w = wide * sprite.squeeze(t)
        shape = QPainterPath()
        radius = sprite.art.style.corner * sprite.art.width
        shape.addRoundedRect(QRectF(x + (wide - w) / 2, y, w, high), min(radius, w / 2), radius)
        return shape

    # .. cards ..

    def _draw_card(self, p: QPainter, sprite: CardSprite, t: float) -> None:
        opacity = sprite.opacity(t)
        if t < sprite.born or opacity <= 0:
            return
        x, y = sprite.path.at(t)
        art = sprite.art
        squeeze = sprite.squeeze(t)
        w = art.width * squeeze
        p.save()
        if sprite.sideways:  # drawn as if it stood, on a table that is turned
            p.setTransform(_on_its_side(sprite, x, y), True)
            x = y = 0.0
        left = x + (art.width - w) / 2
        p.setOpacity(opacity)
        if art.style.shadow and squeeze == 1.0:
            shadow, margin = self._shadow(sprite)
            p.drawImage(
                QRectF(
                    x - margin,
                    y - margin + 0.015 * art.height,
                    art.width + 2 * margin,
                    art.height + 2 * margin,
                ),
                shadow,
                QRectF(shadow.rect()),
            )
        image = art.face(sprite.card).image if sprite.face_up(t) else art.back()
        p.drawImage(QRectF(left, y, w, art.height), image, QRectF(image.rect()))
        p.restore()
        p.setOpacity(opacity)
        dim = self.look.table.dim_inactive
        active = self.timeline.active_hand(t)
        if dim and active is not None and active != (sprite.owner, sprite.hand) and sprite.owner != g.DEALER:
            p.fillPath(self._card_shape(sprite, t), QColor(0, 0, 0, round(255 * dim)))
        p.setOpacity(1.0)

    def _shadow(self, sprite: CardSprite) -> tuple[QImage, float]:
        art = sprite.art
        size = art.style.shadow_size * art.height
        margin = 3 * size
        key = (round(art.width), round(art.height))
        if key not in self._shadows:
            z = self.look.zoom
            w, h, m = (round(v * z) for v in (art.width, art.height, margin))
            alpha = np.zeros((h + 2 * m, w + 2 * m), np.float32)
            alpha[m : m + h, m : m + w] = art.style.shadow
            alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.5, size * z))
            pixels = np.zeros((*alpha.shape, 4), np.uint8)
            pixels[..., 3] = np.round(alpha * 255)
            self._shadows[key] = _as_image(pixels, QImage.Format.Format_ARGB32_Premultiplied)
        return self._shadows[key], margin

    def _hand_box(self, key: tuple[int, int], t: float) -> QRectF | None:
        """The rectangle around the cards of a hand that have arrived."""
        box = QRectF()
        for c in self.timeline.cards:
            if (c.owner, c.hand) == key and c.at_rest <= t < c.leaves[0]:
                box = box.united(QRectF(*c.path.at(t), *c.size))
        return None if box.isNull() else box

    # .. things that belong to a hand ..

    def _draw_highlight(self, p: QPainter, t: float) -> None:
        glow, key = self.look.table.highlight, self.timeline.active_hand(t)
        box = self._hand_box(key, t) if glow and key else None
        if box is None:
            return
        p.setBrush(Qt.BrushStyle.NoBrush)
        for width, alpha in ((9, 0.25), (6, 0.4), (3, 1.0)):
            p.setPen(QPen(colour(glow, alpha), width))
            p.drawRoundedRect(box.adjusted(-6, -6, 6, 6), 9, 9)

    def _badge_font(self) -> QFont:
        return self._font(self.look.table.ui_font, 0.026 * self.timeline.size[1], bold=True)

    def _badge_text(self, key: tuple[int, int], t: float) -> str:
        entries = self.timeline.badges.get(key, [])
        return next((text for when, text in reversed(entries) if when <= t), "")

    def _badge_rect(self, key: tuple[int, int], t: float) -> QRectF | None:
        style = self.look.table.badge
        text, box = self._badge_text(key, t), self._hand_box(key, t)
        if style == "none" or not text or box is None:
            return None
        metrics = QFontMetricsF(self._badge_font())
        h = metrics.height() * 1.15
        w = max(h, metrics.horizontalAdvance(text) + 0.9 * h)
        if "disc" in style:
            w = h = max(h, metrics.horizontalAdvance(text) * 1.35 + 6)
        spots = {
            "above": (box.center().x() - w / 2, box.top() - h - 7),
            "below": (box.center().x() - w / 2, box.bottom() + 7),
            "right": (box.right() + 8, box.center().y() - h / 2),
            "overlap": (box.center().x() - w / 2, box.bottom() - 0.55 * h),
        }
        return QRectF(*spots[self.look.table.badge_place], w, h)

    def _badge_shape(self, key: tuple[int, int], t: float) -> QPainterPath | None:
        rect = self._badge_rect(key, t)
        if rect is None:
            return None
        shape = QPainterPath()
        shape.addRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        return shape

    def _draw_badge(self, p: QPainter, key: tuple[int, int], t: float) -> None:
        shape = self._badge_shape(key, t)
        if shape is None:
            return
        style = self.look.table.badge
        light = style.startswith("light")
        if style != "text":
            p.setPen(QPen(QColor(60, 60, 60) if light else QColor(255, 255, 255, 170), 1.2))
            p.setBrush(QColor(255, 255, 255) if light else QColor(15, 17, 24, 225))
            p.drawPath(shape)
        p.setPen(QColor(20, 20, 24) if light else QColor(255, 255, 255))
        p.setFont(self._badge_font())
        p.drawText(shape.boundingRect(), Qt.AlignmentFlag.AlignCenter, self._badge_text(key, t))

    def _draw_bets(self, p: QPainter, t: float) -> None:
        if not self.look.table.chips:
            return
        w, h = self.timeline.size
        for owner in self.timeline.game.order:
            area = self.look.board.player if owner == g.ME else self.look.board.seats[owner - 1]
            text, paint = _CHIPS[(owner * 3 + 2 + self.look.seed) % len(_CHIPS)]
            x, y = area.left * w + 0.02 * w, area.bottom * h + 0.012 * h
            for n in range(1 + (owner + self.look.seed) % 3):
                self._draw_chip(p, x, y - 3 * n, 0.021 * h, text, paint)

    def _draw_chip(self, p: QPainter, x: float, y: float, r: float, text: str, paint: RGB) -> None:
        p.setPen(QPen(QColor(0, 0, 0, 120), 0.8))
        p.setBrush(colour(paint))
        p.drawEllipse(QPointF(x, y), r, r)
        p.setPen(QPen(QColor(250, 250, 250), 0.2 * r))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for n in range(6):
            p.drawArc(QRectF(x - 0.86 * r, y - 0.86 * r, 1.72 * r, 1.72 * r), n * 960, 380)
        p.setPen(QPen(QColor(90, 90, 90), 0.6))
        p.setBrush(QColor(252, 252, 252))
        p.drawEllipse(QPointF(x, y), 0.62 * r, 0.62 * r)
        p.setPen(QColor(20, 20, 20))
        p.setFont(self._font(self.look.table.ui_font, (0.95 if len(text) < 3 else 0.6) * r, bold=True))
        p.drawText(QRectF(x - r, y - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, text)

    # .. banners ..

    def _note_font(self, note: Note) -> QFont:
        size = self._message_size * self.timeline.size[1]
        return self._font(self.look.table.title_font, size * (0.7 if note.kind == "bets" else 1.0), bold=True)

    def _note_rect(self, note: Note) -> QRectF:
        w, h = self.timeline.size
        metrics = QFontMetricsF(self._note_font(note))
        text = metrics.boundingRect(note.text)
        pad = 0.45 * metrics.height()
        if self.look.table.message == "ribbon":
            return QRectF(0, self._message_y * h - pad, w, metrics.height() + 0.6 * pad)
        wide = text.width() + 2.4 * pad
        return QRectF((w - wide) / 2, self._message_y * h - pad, wide, metrics.height() + 0.8 * pad)

    def _note_shape(self, note: Note) -> QPainterPath:
        shape = QPainterPath()
        shape.addRoundedRect(self._note_rect(note), 8, 8)
        return shape

    def _note_start(self, note: Note) -> QPointF:
        """Where the first letter of a banner stands, on the baseline."""
        rect, metrics = self._note_rect(note), QFontMetricsF(self._note_font(note))
        x = rect.center().x() - metrics.horizontalAdvance(note.text) / 2
        return QPointF(x, rect.center().y() + (metrics.ascent() - metrics.descent()) / 2)

    def words_of(self, note: Note) -> list[tuple[str, QRectF]]:
        """The words of a banner without punctuation marks, and where each is in the picture."""
        font, start, z = self._note_font(note), self._note_start(note), self.look.zoom
        metrics, words, place = QFontMetricsF(font), [], 0
        for word in note.text.split(" "):
            if letters := word.rstrip(".…:!"):
                path = QPainterPath()
                ahead = metrics.horizontalAdvance(note.text[:place])
                path.addText(start + QPointF(ahead, 0), font, letters)
                words.append((letters, QTransform.fromScale(z, z).mapRect(path.boundingRect())))
            place += len(word) + 1
        return words

    def _draw_note(self, p: QPainter, note: Note) -> None:
        style, rect, font = self.look.table.message, self._note_rect(note), self._note_font(note)
        ink = QColor(255, 255, 255)
        if style == "box":
            p.fillPath(self._note_shape(note), QColor(10, 12, 18, 215))
            ink = QColor(255, 220, 110)
        elif style == "light box":
            p.setPen(QPen(QColor(120, 120, 120), 1))
            p.setBrush(QColor(252, 252, 250))
            p.drawPath(self._note_shape(note))
            ink = QColor(24, 26, 32)
        elif style == "ribbon":
            p.fillRect(rect, QColor(130, 16, 28, 235) if note.kind == "result" else QColor(18, 22, 40, 235))
        if style == "outline":
            path = QPainterPath()
            metrics = QFontMetricsF(font)
            path.addText(self._note_start(note), font, note.text)
            p.strokePath(path, QPen(QColor(0, 0, 0, 220), 0.12 * metrics.height()))
            p.fillPath(path, QColor(255, 236, 160))
            return
        p.setPen(ink)
        p.setFont(font)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, note.text)

    def _draw_counter(self, p: QPainter, t: float) -> None:
        if not self.look.table.counter:
            return
        w, h = self.timeline.size
        p.setFont(self._font(self.look.table.ui_font, 0.022 * h))
        p.setPen(colour(self.look.table.print_colour))
        text = f"Shoe {self.timeline.shoe}   Cards left {self.timeline.cards_left(t)}"
        p.drawText(QRectF(0.66 * w, 0.004 * h, 0.33 * w, 0.045 * h), Qt.AlignmentFlag.AlignRight, text)

    def _pointer_path(self, t: float) -> QPainterPath:
        assert self.timeline.pointer is not None
        x, y = self.timeline.pointer.at(t)
        size = self._pointer_size / self.look.zoom
        shape = QPainterPath()
        shape.addPolygon(QPolygonF([QPointF(x + size * px, y + size * py) for px, py in _POINTER]))
        shape.closeSubpath()
        return shape

    # .. the table itself ..

    def _draw_background(self) -> QImage:
        w, h = self.pixels
        table = self.look.table
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        far = np.clip(np.hypot((xx - w / 2) / (0.68 * w), (yy - 0.45 * h) / (0.75 * h)), 0, 1)[..., None]
        felt = (
            np.array(table.felt[::-1], np.float32) * (1 - far)
            + np.array(table.felt_edge[::-1], np.float32) * far
        )
        if table.texture:
            noise = np.random.default_rng(self.look.seed).normal(0, 1, (h, w)).astype(np.float32)
            felt += cv2.GaussianBlur(noise, (0, 0), 0.7)[..., None] * table.texture
        pixels = np.dstack([np.clip(felt, 0, 255).astype(np.uint8), np.full((h, w), 255, np.uint8)])
        image = _as_image(np.ascontiguousarray(pixels), QImage.Format.Format_RGB32)
        p = QPainter(image)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.scale(self.look.zoom, self.look.zoom)
        self._draw_furniture(p)
        p.end()
        return image

    def _draw_furniture(self, p: QPainter) -> None:
        w, h = self.timeline.size
        table = self.look.table
        if table.rail:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(colour(table.rail), 0.03 * h))
            p.drawRoundedRect(QRectF(0, 0, w, h), 0.05 * h, 0.05 * h)
            p.setPen(QPen(QColor(255, 255, 255, 40), 1.5))
            p.drawRoundedRect(QRectF(0, 0, w, h).adjusted(7, 7, -7, -7), 0.04 * h, 0.04 * h)
        if table.shoe:
            self._draw_shoe(p)
        if table.spots:
            p.setPen(QPen(colour(table.print_colour, 0.55), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for area in (self.look.board.player, *self.look.board.seats):
                p.drawEllipse(
                    QPointF((area.left + 0.02) * w, (area.bottom + 0.012) * h), 0.032 * h, 0.032 * h
                )
        if table.texts:
            self._draw_prints(p)
        if table.status_bar:
            p.fillRect(QRectF(0, 0, w, 0.046 * h), QColor(0, 0, 0, 110))
            p.setPen(QColor(245, 245, 245))
            p.setFont(self._font(table.ui_font, 0.024 * h, bold=True))
            money = self._rng.choice(["$", "€", "", "£"])
            text = f"Balance {money}{self._rng.randrange(200, 9000)}     Bet {money}{self._rng.choice([5, 10, 25, 50])}"
            p.drawText(QRectF(0.015 * w, 0, 0.5 * w, 0.046 * h), Qt.AlignmentFlag.AlignVCenter, text)
        if table.chips and table.buttons != "none" and not self.timeline.interactive:
            for n, (text, paint) in enumerate(_CHIPS[: self._rng.randrange(4, 8)]):
                self._draw_chip(p, w * (0.03 + 0.036 * n), 0.955 * h, 0.024 * h, text, paint)
        if table.buttons != "none" and not self.timeline.interactive:
            labels = self._rng.choice(
                [("HIT", "STAND", "DOUBLE", "SPLIT"), ("Hit", "Stand", "Double", "Split")]
            )
            for n, text in enumerate(labels):
                self._draw_button(p, QRectF(*self.timeline.button_box(n)), text)

    def _draw_button(self, p: QPainter, box: QRectF, text: str) -> None:
        table = self.look.table
        light = min(table.button_colour) > 200
        p.setPen(QPen(QColor(0, 0, 0, 90), 1))
        p.setBrush(colour(table.button_colour))
        p.drawRoundedRect(box, 6, 6)
        p.setPen(QColor(30, 30, 36) if light else colour(table.button_text))
        p.setFont(self._font(table.ui_font, 0.4 * box.height(), bold=True))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_shoe(self, p: QPainter) -> None:
        w, h = self.timeline.size
        art = self.timeline.arts[g.ME]
        box = QRectF(0.885 * w, 0.055 * h, 0.1 * w, 0.12 * h)
        if any(a.right > 0.87 and a.top < 0.2 for a in (self.look.board.dealer, *self.look.board.seats)):
            return
        p.setPen(QPen(QColor(0, 0, 0, 160), 1.5))
        p.setBrush(QColor(28, 28, 32))
        p.drawRoundedRect(box, 7, 7)
        for n in range(6):
            p.setBrush(QColor(245, 245, 245) if n % 2 else colour(art.style.back_colour))
            p.drawRect(QRectF(box.left() + 0.12 * box.width() + 3 * n, box.top() + 9, 2.4, box.height() - 18))

    def _draw_prints(self, p: QPainter) -> None:
        w, h = self.timeline.size
        table = self.look.table
        pays = self._rng.choice(["BLACKJACK PAYS 3 TO 2", "BLACKJACK PAYS 3:2", "Blackjack pays 3 to 2"])
        rule = self._rng.choice(
            [
                "Dealer must stand on all 17s",
                "DEALER MUST DRAW TO 16 AND STAND ON ALL 17s",
                "INSURANCE PAYS 2 TO 1",
            ]
        )
        big, small = (
            self._font(table.title_font, 0.036 * h, bold=True),
            self._font(table.title_font, 0.021 * h),
        )
        ink = colour(table.print_colour, 0.8)
        middle = (self.look.board.dealer.left + self.look.board.dealer.right) / 2 * w
        if self.look.board.name == "sideways":
            middle = 0.5 * w
        if table.arc_text:
            self._arc(p, pays, QPointF(middle, -0.55 * h), 0.965 * h, big, ink)
            self._arc(p, rule, QPointF(middle, -0.55 * h), 1.005 * h, small, ink)
            return
        p.setPen(ink)
        p.setFont(big)
        p.drawText(QRectF(middle - w / 2, 0.375 * h, w, 0.05 * h), Qt.AlignmentFlag.AlignCenter, pays)
        p.setFont(small)
        p.drawText(QRectF(middle - w / 2, 0.423 * h, w, 0.035 * h), Qt.AlignmentFlag.AlignCenter, rule)

    def _arc(self, p: QPainter, text: str, centre: QPointF, radius: float, font: QFont, ink: QColor) -> None:
        metrics = QFontMetricsF(font)
        angle = metrics.horizontalAdvance(text) / radius / 2
        for letter in text:
            wide = metrics.horizontalAdvance(letter)
            turn = angle - wide / radius / 2
            path = QPainterPath()
            path.addText(-wide / 2, 0, font, letter)
            at = QTransform().translate(
                centre.x() + radius * math.sin(-turn), centre.y() + radius * math.cos(turn)
            )
            p.fillPath(at.rotateRadians(turn).map(path), ink)
            angle -= wide / radius

    def _font(self, family: str, size: float, *, bold: bool = False) -> QFont:
        font = QFont(family)
        font.setPixelSize(max(7, round(size)))
        font.setBold(bold)
        return font


def _uncovered(rank: QRectF, covers: list[QPainterPath], screen: QRectF) -> float:
    """Share of the rank symbol that is on the screen and under nothing."""
    near = [c for c in covers if c.boundingRect().intersects(rank)]
    if not near and screen.contains(rank):
        return 1.0
    steps = 12
    points = [
        QPointF(rank.x() + rank.width() * (i + 0.5) / steps, rank.y() + rank.height() * (j + 0.5) / steps)
        for i in range(steps)
        for j in range(steps)
    ]
    return sum(screen.contains(p) and not any(c.contains(p) for c in near) for p in points) / len(points)


def _as_array(image: QImage) -> np.ndarray:
    data = np.frombuffer(image.constBits(), np.uint8)
    return data.reshape(image.height(), image.bytesPerLine() // 4, 4)[:, : image.width(), :3].copy()


def _as_image(pixels: np.ndarray, kind: QImage.Format) -> QImage:
    h, w = pixels.shape[:2]
    return QImage(pixels.data, w, h, 4 * w, kind).copy()
