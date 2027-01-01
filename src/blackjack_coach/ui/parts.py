"""Small building blocks shared by the panel, the pad and the question card.

They are real Qt widgets (labels and buttons), so screen readers, keyboard navigation and tests see them
as such; only the painting is ours.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QEnterEvent,
    QFontMetricsF,
    QHelpEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QTextLayout,
)
from PySide6.QtWidgets import QAbstractButton, QLabel, QToolTip, QWidget

from . import theme

LEFT = Qt.AlignmentFlag.AlignLeft
RIGHT = Qt.AlignmentFlag.AlignRight
CENTER = Qt.AlignmentFlag.AlignHCenter
_MIDDLE = Qt.AlignmentFlag.AlignVCenter
_ONE_LINE = Qt.TextFlag.TextSingleLine


class Text(QLabel):
    """A label that never spills over its neighbours.

    It is placed by its baseline, so that a large word and a small number next to it stand on the same
    line. Text that is too long is shortened with an ellipsis and offered in full as a tooltip.
    """

    def __init__(
        self,
        parent: QWidget,
        size: int,
        *,
        weight=theme.REGULAR,
        ink: str = theme.CHALK,
        align: Qt.AlignmentFlag = LEFT,
        lines: int = 1,
    ) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)  # a "<" in a message is just a character
        self.setAlignment(align)
        self._weight = weight
        self._ink = ink
        self._max_lines = lines
        self._broken: tuple[tuple[str, int], list[str]] | None = None
        self.setFont(theme.font(size, weight))

    @property
    def ink(self) -> str:
        return self._ink

    def set_ink(self, ink: str) -> None:
        if ink != self._ink:
            self._ink = ink
            self.update()

    def set_size(self, size: int) -> None:
        if size != self.font().pixelSize():
            self.setFont(theme.font(size, self._weight))
            self._broken = None

    def put(self, x: int, baseline: int, width: int, *, lines: int | None = None) -> None:
        """Place the label so that its first line stands on ``baseline``."""
        if lines is not None and lines != self._max_lines:
            self._max_lines = lines
            self._broken = None
        metrics = self.fontMetrics()
        height = metrics.lineSpacing() * self._max_lines
        self.setGeometry(x, baseline - metrics.ascent(), width, height)

    def lines(self) -> list[str]:
        """The text as painted, one entry per line."""
        key = (self.text(), self.width())
        if self._broken is None or self._broken[0] != key:
            self._broken = (key, self._break_lines())
        return self._broken[1]

    def is_cut(self) -> bool:
        return " ".join(self.lines()) != " ".join(self.text().split())

    def _break_lines(self) -> list[str]:
        text, metrics = " ".join(self.text().split()), self.fontMetrics()
        elide = Qt.TextElideMode.ElideRight
        if self._max_lines == 1:
            return [metrics.elidedText(text, elide, self.width())]
        layout, found = QTextLayout(text, self.font()), []
        layout.beginLayout()
        while (line := layout.createLine()).isValid():
            line.setLineWidth(self.width())
            start = line.textStart()
            if len(found) == self._max_lines - 1:
                found.append(metrics.elidedText(text[start:], elide, self.width()))
                break
            found.append(text[start : start + line.textLength()].strip())
        layout.endLayout()
        return found

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setFont(self.font())
        painter.setPen(theme.color(self._ink))
        metrics, flags = self.fontMetrics(), self.alignment() | _ONE_LINE
        for n, line in enumerate(self.lines()):
            painter.drawText(
                QRectF(0, n * metrics.lineSpacing(), self.width(), metrics.height()), flags, line
            )

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and not self.toolTip() and self.is_cut():
            assert isinstance(event, QHelpEvent)
            QToolTip.showText(event.globalPos(), self.text(), self)
            return True
        return super().event(event)


@dataclass(frozen=True, slots=True)
class Look:
    """Colours of a key."""

    face: str
    hover: str
    text: str
    hint: str
    outline: str | None = None


class Looks(Enum):
    RAIL = Look(theme.CUSHION, theme.CUSHION_LIT, theme.CHALK, theme.DUST)
    QUIET = Look(theme.RAIL, theme.CUSHION_LIT, theme.DUST, theme.DUST, theme.SEAM)
    CARD = Look(theme.PAPER, theme.PAPER_SHADE, theme.INK, theme.INK_SOFT)
    ON_PAPER = Look(theme.PAPER, theme.PAPER_SHADE, theme.INK, theme.INK_SOFT, theme.INK_SOFT)
    ON_PAPER_STRONG = Look(theme.INK, theme.CUSHION_LIT, theme.PAPER, theme.PAPER_SHADE)


class HintPlace(Enum):
    BESIDE = auto()
    BELOW = auto()
    CORNER = auto()


class Button(QAbstractButton):
    """Base of everything clickable.

    A mouse click does not move the keyboard focus here: otherwise the space bar would repeat the last
    click by accident. The arrow keys walk through the buttons, space presses the one with the ring.
    """

    def __init__(self, parent: QWidget, name: str) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(name)

    def enterEvent(self, event: QEnterEvent) -> None:
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self.update()
        super().leaveEvent(event)

    def sizeHint(self) -> QSize:
        return self.size()

    def paint_ring(self, painter: QPainter, ink: str, *, radius: float = 4) -> None:
        """The mark of the button that the keyboard is on."""
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(theme.color(ink), 2))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), radius - 1, radius - 1)


_HINT_SIZE = 11
_HINT_GAP = 5


def _wide(text: str, size: int, weight) -> float:
    metrics = QFontMetricsF(theme.font(size, weight))
    return max((metrics.horizontalAdvance(line) for line in text.split("\n")), default=0.0)


class Key(Button):
    """A key with a label and, where it has one, its hotkey."""

    def __init__(
        self,
        parent: QWidget,
        label: str,
        *,
        size: int = 13,
        weight=theme.MEDIUM,
        look: Looks = Looks.RAIL,
        hint: str = "",
        hint_place: HintPlace = HintPlace.BESIDE,
        name: str | None = None,
    ) -> None:
        super().__init__(parent, name or label)
        self.setText(label)
        self.hint = hint
        self._hint_place = hint_place
        self._size = size
        self._weight = weight
        self._look = look.value
        self._tick: str | None = None

    def set_look(self, look: Looks) -> None:
        if look.value != self._look:
            self._look = look.value
            self.update()

    def set_tick(self, ink: str) -> None:
        """A bar in the colour of the move this key stands for."""
        self._tick = ink

    def nextCheckState(self) -> None:
        """A click only asks. Which key is lit follows from the state that comes back."""

    def label_width(self) -> float:
        """The room the label needs, together with the hint if that stands beside it."""
        wide = _wide(self.text(), self._size, self._weight)
        if not self.hint:
            return wide
        extra = _wide(self.hint, _HINT_SIZE, theme.MEDIUM)
        return wide + _HINT_GAP + extra if self._hint_place is HintPlace.BESIDE else max(wide, extra)

    def paintEvent(self, event: QPaintEvent) -> None:
        look = Looks.CARD.value if self.isChecked() else self._look
        face = look.hover if self.isDown() or (self.underMouse() and self.isEnabled()) else look.face
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.color(face))
        box = QRectF(self.rect())
        if look.outline:
            painter.setPen(QPen(theme.color(look.outline), 1))
            box.adjust(0.5, 0.5, -0.5, -0.5)
        painter.drawRoundedRect(box, 4, 4)
        if self._tick:
            painter.fillRect(QRectF(6, self.height() - 4, self.width() - 12, 2), theme.color(self._tick))
        self._paint_label(painter, look)
        self.paint_ring(painter, look.text)

    def _paint_label(self, painter: QPainter, look: Look) -> None:
        ink = theme.color(look.text)
        hint_ink = theme.color(look.hint)
        if not self.isEnabled():
            ink = hint_ink = theme.color(theme.SEAM).lighter(150)
        font, small = theme.font(self._size, self._weight), theme.font(_HINT_SIZE, theme.MEDIUM)
        box = QRectF(self.rect())
        painter.setFont(font)
        painter.setPen(ink)
        if not self.hint or self._hint_place is HintPlace.CORNER:
            painter.drawText(box, CENTER | _MIDDLE, self.text())  # may have two lines
            if self.hint:
                painter.setFont(small)
                painter.setPen(hint_ink)
                painter.drawText(box.adjusted(0, 2, -4, 0), RIGHT | Qt.AlignmentFlag.AlignTop, self.hint)
        elif self._hint_place is HintPlace.BELOW:
            middle = self.height() / 2
            painter.drawText(QRectF(0, middle - 14, self.width(), 15), CENTER | _MIDDLE, self.text())
            painter.setFont(small)
            painter.setPen(hint_ink)
            painter.drawText(QRectF(0, middle - 1, self.width(), 13), CENTER | _MIDDLE, self.hint)
        else:
            both = self.label_width()
            row = QRectF((self.width() - both) / 2, 0, both, self.height())
            painter.drawText(row, LEFT | _MIDDLE | Qt.TextFlag.TextDontClip, self.text())
            painter.setFont(small)
            painter.setPen(hint_ink)
            painter.drawText(row, RIGHT | _MIDDLE | Qt.TextFlag.TextDontClip, self.hint)


class Icon(Enum):
    PAUSE = auto()
    RESUME = auto()
    PAD = auto()
    MENU = auto()
    FOLD = auto()
    UNFOLD = auto()
    CLOSE = auto()


class IconButton(Button):
    def __init__(self, parent: QWidget, icon: Icon, name: str) -> None:
        super().__init__(parent, name)
        self.setToolTip(name)
        self._icon = icon

    def set_icon(self, icon: Icon, name: str) -> None:
        if icon is not self._icon:
            self._icon = icon
            self.setAccessibleName(name)
            self.setToolTip(name)
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        lit = self.underMouse() or self.isDown()
        if lit:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(theme.color(theme.CUSHION_LIT))
            painter.drawRoundedRect(QRectF(self.rect()), 4, 4)
        ink = theme.color(theme.CHALK if lit else theme.DUST)
        painter.translate(self.width() / 2, self.height() / 2)
        _paint_icon(painter, self._icon, ink)
        painter.resetTransform()
        self.paint_ring(painter, theme.CHALK)


def _paint_icon(painter: QPainter, icon: Icon, ink: QColor) -> None:
    """Draw ``icon`` around the origin, about 12 px wide."""
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    match icon:
        case Icon.PAUSE:
            painter.drawRect(QRectF(-4.5, -5, 3, 10))
            painter.drawRect(QRectF(1.5, -5, 3, 10))
        case Icon.RESUME:
            path = QPainterPath(QPointF(-3.5, -5.5))
            path.lineTo(5.5, 0)
            path.lineTo(-3.5, 5.5)
            path.closeSubpath()
            painter.drawPath(path)
        case Icon.PAD:
            for x in (-5, -1.25, 2.5):
                for y in (-5, -1.25, 2.5):
                    painter.drawRect(QRectF(x, y, 2.5, 2.5))
        case Icon.MENU:
            for x in (-5, 0, 5):
                painter.drawEllipse(QPointF(x, 0), 1.5, 1.5)
        case Icon.FOLD | Icon.UNFOLD:
            painter.setPen(QPen(ink, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            tip, ends = (-2.5, 2.5) if icon is Icon.FOLD else (2.5, -2.5)
            painter.drawLine(QPointF(-5, ends), QPointF(0, tip))
            painter.drawLine(QPointF(0, tip), QPointF(5, ends))
        case Icon.CLOSE:
            painter.setPen(QPen(ink, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(-4, -4), QPointF(4, 4))
            painter.drawLine(QPointF(-4, 4), QPointF(4, -4))


def paint_card(painter: QPainter, box: QRectF, label: str, *, face: str = theme.PAPER, size: int = 0) -> None:
    """A card on card stock. Its edge separates it from others that it lies on."""
    painter.setBrush(theme.color(face))
    painter.setPen(QPen(theme.color(theme.RAIL), 1))
    painter.drawRoundedRect(box.adjusted(0.75, 0.75, -0.75, -0.75), 3, 3)
    painter.setPen(theme.color(theme.INK))
    painter.setFont(theme.font(size or _card_print(box.height()), theme.STRONG))
    painter.drawText(box, CENTER | _MIDDLE, label)


def _card_print(height: float) -> int:
    return max(12, round(height * 0.58))


class Cards(QWidget):
    """Cards to look at, side by side. Where there is no room for that, they overlap."""

    GAP = 2

    def __init__(self, parent: QWidget, card: tuple[int, int]) -> None:
        super().__init__(parent)
        self._card = card
        self._labels: tuple[str, ...] = ()

    def show_cards(self, labels: Sequence[str], x: int, y: int, room: int) -> int:
        """Lay them out from (x, y) in at most ``room`` pixels. Return where they end."""
        self._labels = tuple(labels)
        self.setAccessibleName(", ".join(labels))
        wide, high = self._card
        self.setGeometry(x, y, min(room, len(labels) * (wide + self.GAP) - self.GAP), high)
        self.update()
        return x + self.width()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        wide, high = self._card
        step = (self.width() - wide) / max(1, len(self._labels) - 1)
        for n, label in enumerate(self._labels):
            paint_card(painter, QRectF(n * step, 0, wide, high), label)


class CardChip(Button):
    """One card on the table, small. A click offers to correct it.

    A card the recogniser is not sure about is only an outline with a question mark, so it stands out
    without relying on a colour.
    """

    picked = Signal(int)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, "card")
        self.card_id = 0
        self._label = ""
        self._unsure = False
        self._chosen = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(lambda: self.picked.emit(self.card_id))

    def show_card(self, card_id: int, label: str, *, unsure: bool, chosen: bool, owner: str) -> None:
        self.card_id = card_id
        if (label, unsure, chosen) == (self._label, self._unsure, self._chosen):
            return
        self._label, self._unsure, self._chosen = label, unsure, chosen
        self.setAccessibleName(f"{owner}: {label}{', not sure' if unsure else ''}")
        self.setToolTip(
            "Not sure about this card. Click to say what it is." if unsure else "Click to correct this card"
        )
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        ringed = self._chosen or self.hasFocus()
        size = _card_print(self.height()) - (2 if ringed and self._label == "10" else 0)
        if self._unsure:
            painter.setBrush(theme.color(theme.CUSHION))
            painter.setPen(QPen(theme.color(theme.PAPER), 1.5, Qt.PenStyle.CustomDashLine))
            pen = painter.pen()
            pen.setDashPattern([2.2, 1.8])
            painter.setPen(pen)
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(theme.color(theme.CHALK))
            painter.setFont(theme.font(size, theme.STRONG))
            painter.drawText(QRectF(self.rect()), CENTER | _MIDDLE, f"{self._label}?")
        else:
            lit = self.underMouse() or self._chosen
            face = theme.PAPER_SHADE if lit else theme.PAPER
            paint_card(painter, QRectF(self.rect()), self._label, face=face, size=size)
        if ringed:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(theme.color(theme.CHALK if self._unsure else theme.INK), 1.5))
            inset = 2.25  # leaves a rim of paper, or the ring would melt into the dark ground
            painter.drawRoundedRect(box.adjusted(inset, inset, -inset, -inset), 1.5, 1.5)


class AddChip(Button):
    """The place for one more card at the end of a row: for a card that the screen has missed."""

    asked = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, "Add a card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self.asked)

    def show_for(self, owner: str) -> None:
        name = f"Add a card to {owner}"
        if name != self.accessibleName():
            self.setAccessibleName(name)
            self.setToolTip(f"{name}, for example one that was missed")

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        lit = self.underMouse() or self.isDown()
        painter.setPen(QPen(theme.color(theme.CHALK if lit else theme.DUST), 1))
        painter.setBrush(theme.color(theme.CUSHION_LIT) if lit else Qt.BrushStyle.NoBrush)
        box = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        painter.drawRoundedRect(box, 3, 3)
        middle, arm = box.center(), min(5.0, box.width() / 2 - 4)
        painter.setPen(QPen(theme.color(theme.CHALK), 1.6))
        painter.drawLine(QPointF(middle.x() - arm, middle.y()), QPointF(middle.x() + arm, middle.y()))
        painter.drawLine(QPointF(middle.x(), middle.y() - arm), QPointF(middle.x(), middle.y() + arm))
        self.paint_ring(painter, theme.CHALK, radius=3)
