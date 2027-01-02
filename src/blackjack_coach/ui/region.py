"""The region selector: the user shows the app where the table is, once.

Every monitor is covered by a frozen picture of itself, so nothing on it moves while boxes are drawn. Three
steps follow each other: the table, the dealer's cards, my cards. A sensible box is there from the start,
Enter accepts it. If cards lie on the chosen table, the two boxes for cards are placed around them, and a line
says whose card each one is taken for.

All boxes are kept in pixels of the screenshot. Only at the very end are they converted to the units that
``mss`` uses for a monitor, with that monitor's own width and height. Window coordinates never enter the
result, so display scaling cannot shift it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum

import mss
import numpy as np
from PySide6.QtCore import QEventLoop, QObject, QPoint, QPointF, QRect, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QGuiApplication,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QScreen,
)
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from ..interfaces import LABEL_TO_VALUE, Calibration, DetectedCard, Rect, Zone, value_label
from . import theme
from .parts import RIGHT, Key, Looks, Text
from .windows import ToolWindow

log = logging.getLogger(__name__)

type Zone4 = tuple[float, float, float, float]  # left, top, right, bottom as fractions

#: Looks at a BGR picture of the chosen table. Gives the cards on it, at their places in that picture, and boxes
#: for the dealer's cards and mine that fit them, or None if they do not tell. It is given the usual two boxes.
type Look = Callable[[np.ndarray, Zone4, Zone4], tuple[Sequence[DetectedCard], tuple[Zone4, Zone4] | None]]


class Step(IntEnum):
    TABLE = 0
    DEALER = 1
    MINE = 2


#: The box offered before the user draws one: of the monitor for the table, of the table for the others.
SUGGESTED: dict[Step, Zone4] = {
    Step.TABLE: (0.10, 0.12, 0.90, 0.88),
    Step.DEALER: (0.15, 0.02, 0.85, 0.42),
    Step.MINE: (0.25, 0.50, 0.75, 0.98),
}
WORDS: dict[Step, tuple[str, str]] = {
    Step.TABLE: (
        "Drag a box around the table",
        "Every place a card can lie goes inside, and no other window. Best with a round dealt.",
    ),
    Step.DEALER: ("Drag a box around the dealer's cards", "Leave room for a hand of six cards."),
    Step.MINE: (
        "Drag a box around your own cards",
        "Leave room for split hands. Cards outside both boxes count as other players'.",
    ),
}
TAGS = {Step.TABLE: "Table", Step.DEALER: "Dealer", Step.MINE: "You"}

#: Distances on the screen, in window pixels.
REACH = 8  # how close to an edge the pointer takes hold of it
SMALLEST = 24  # a smaller box was a slip of the hand


@dataclass(frozen=True, slots=True)
class MonitorShot:
    """A picture of one monitor and where ``mss`` says that monitor is.

    The picture may have more pixels than the monitor has units (macOS counts in points).
    """

    left: int
    top: int
    width: int
    height: int
    image: QImage


class Selection:
    """The three boxes and the step we are at. Plain arithmetic, no windows."""

    def __init__(self, shots: Sequence[MonitorShot], monitor: int = 0, look: Look | None = None) -> None:
        self.shots = shots
        self.monitor = monitor
        self.step = Step.TABLE
        self._drawn: dict[Step, QRectF] = {}
        self._look = look
        #: What was seen on which table, so that each table is looked at once.
        self._sighted: tuple[tuple[int, QRect], Sequence[DetectedCard], tuple[Zone4, Zone4] | None] | None = (
            None
        )

    def limits(self, step: Step) -> QRectF:
        """The dealer's cards and mine lie on the table, the table lies on the monitor."""
        return QRectF(self.shots[self.monitor].image.rect()) if step is Step.TABLE else self.box(Step.TABLE)

    def box(self, step: Step) -> QRectF:
        outer = self.limits(step)
        if step in self._drawn:
            kept = self._drawn[step].intersected(outer)
            if not kept.isEmpty():
                return kept
        offered = None if step is Step.TABLE or self._look is None else self._sight()[1]
        left, top, right, bottom = SUGGESTED[step] if offered is None else offered[step - Step.DEALER]
        corner = outer.topLeft() + QPointF(left * outer.width(), top * outer.height())
        return QRectF(corner.x(), corner.y(), (right - left) * outer.width(), (bottom - top) * outer.height())

    def _sight(self) -> tuple[Sequence[DetectedCard], tuple[Zone4, Zone4] | None]:
        """The cards on the chosen table, and the boxes that fit them."""
        assert self._look is not None
        table = self.box(Step.TABLE).toAlignedRect()
        if self._sighted is None or self._sighted[0] != (self.monitor, table):
            try:
                picture = _pixels(self.shots[self.monitor].image.copy(table))
                cards, offered = self._look(picture, SUGGESTED[Step.DEALER], SUGGESTED[Step.MINE])
            except Exception:  # choosing the table must work even if the recogniser does not
                log.warning("Cannot look for cards on the chosen table", exc_info=True)
                cards, offered = (), None
            self._sighted = ((self.monitor, table), cards, offered)
        return self._sighted[1], self._sighted[2]

    def reading(self) -> str | None:
        """Whose cards the two boxes take the cards on the table for, in words. None: there are none to go by."""
        if self._look is None or not (cards := self._sight()[0]):
            return None
        table, chosen = self.box(Step.TABLE).toAlignedRect(), self.calibration()
        of: dict[Zone, list[str]] = {zone: [] for zone in Zone}
        for card in cards:
            x, y = card.box.center
            of[chosen.zone_at(x / table.width(), y / table.height())].append(
                value_label(LABEL_TO_VALUE[card.label])
            )
        parts = [
            f"{name} {' '.join(of[zone]) or 'none'}"
            for zone, name in ((Zone.DEALER, "dealer"), (Zone.PLAYER, "yours"), (Zone.OTHER, "others"))
            if of[zone] or zone is not Zone.OTHER
        ]
        return f"Now read as: {' · '.join(parts)}"

    def draw(self, box: QRectF, monitor: int | None = None) -> None:
        """Set the box of the current step."""
        if monitor is not None and monitor != self.monitor:
            self.monitor = monitor
            self._drawn.clear()  # boxes on another screen mean nothing here
        self._drawn[self.step] = box.intersected(self.limits(self.step))

    def calibration(self) -> Calibration:
        """The result, in the units of ``mss`` for the region and as fractions for the zones."""
        shot = self.shots[self.monitor]
        to_x, to_y = shot.width / shot.image.width(), shot.height / shot.image.height()
        table = self.box(Step.TABLE)
        x, y = math.floor(table.left() * to_x + 1e-6), math.floor(table.top() * to_y + 1e-6)
        w, h = math.ceil(table.right() * to_x - 1e-6) - x, math.ceil(table.bottom() * to_y - 1e-6) - y

        def zone(step: Step) -> Zone4:
            box = self.box(step)
            across = [(edge * to_x - x) / w for edge in (box.left(), box.right())]
            down = [(edge * to_y - y) / h for edge in (box.top(), box.bottom())]
            left, right, top, bottom = (min(1.0, max(0.0, share)) for share in (*across, *down))
            return left, top, right, bottom

        return Calibration(Rect(shot.left + x, shot.top + y, w, h), zone(Step.DEALER), zone(Step.MINE))


class RegionSelector(QObject):
    """Covers the monitors and walks through the steps."""

    #: The ``Calibration``, or None if the user cancelled.
    finished = Signal(object)

    def __init__(
        self,
        shots: Sequence[MonitorShot],
        start_on: int = 0,
        parent: QObject | None = None,
        *,
        look: Look | None = None,
    ) -> None:
        super().__init__(parent)
        self.selection = Selection(shots, start_on, look)
        self.sheets = [_Sheet(self, number, shot) for number, shot in enumerate(shots)]
        self._over = False

    @property
    def current(self) -> _Sheet:
        """The window with the box on it."""
        return self.sheets[self.selection.monitor]

    def start(self) -> None:
        for sheet in self.sheets:
            screen = _screen_of(sheet.shot, QGuiApplication.screens())
            sheet.setScreen(screen)
            sheet.setGeometry(screen.geometry())
            sheet.showFullScreen()
        self.current.raise_()
        self.current.activateWindow()
        self.refresh()

    def run(self) -> Calibration | None:
        """Show the windows and wait. The rest of the app keeps running meanwhile."""
        loop, result = QEventLoop(), []
        self.finished.connect(result.append)
        self.finished.connect(loop.quit)
        self.start()
        loop.exec()
        return result[0] if result else None

    def refresh(self) -> None:
        for sheet in self.sheets:
            sheet.refresh()

    def accept(self) -> None:
        if self.selection.step is Step.MINE:
            self._finish(self.selection.calibration())
        else:
            self.selection.step = Step(self.selection.step + 1)
            self.refresh()

    def back(self) -> None:
        if self.selection.step is not Step.TABLE:
            self.selection.step = Step(self.selection.step - 1)
            self.refresh()

    def cancel(self) -> None:
        self._finish(None)

    def _finish(self, result: Calibration | None) -> None:
        if self._over:
            return
        self._over = True
        for sheet in self.sheets:
            sheet.hide()
            sheet.deleteLater()
        self.finished.emit(result)


@dataclass(slots=True)
class _Drag:
    """What follows the pointer: a new box from ``fixed``, or one or two edges of the old one."""

    fixed: QPointF
    free: QPointF  # the opposite corner; an axis that does not follow the pointer keeps its value
    across: bool
    down: bool


class _Sheet(QWidget):
    """One monitor, frozen, with the boxes drawn on it."""

    def __init__(self, selector: RegionSelector, number: int, shot: MonitorShot) -> None:
        flags = Qt.WindowType
        super().__init__(None, flags.Window | flags.FramelessWindowHint | flags.WindowStaysOnTopHint)
        self.setWindowTitle("Choose the table")
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.shot = shot
        self._selector = selector
        self._number = number
        self._picture = QPixmap.fromImage(shot.image)
        self._drag: _Drag | None = None
        self.banner = _Banner(self, selector)
        self.setFocus()

    @property
    def is_current(self) -> bool:
        """Is the box on this monitor?"""
        return self._selector.selection.monitor == self._number

    # .. two coordinate systems: this window and the picture ..

    def _to_picture(self, spot: QPointF, limits: QRectF) -> QPointF:
        """The pixel of the picture under ``spot``, kept inside ``limits``."""
        x = spot.x() * self.shot.image.width() / self.width()
        y = spot.y() * self.shot.image.height() / self.height()
        return QPointF(min(max(x, limits.left()), limits.right()), min(max(y, limits.top()), limits.bottom()))

    def to_window(self, box: QRectF) -> QRectF:
        x, y = self.width() / self.shot.image.width(), self.height() / self.shot.image.height()
        return QRectF(box.x() * x, box.y() * y, box.width() * x, box.height() * y)

    def _limits(self) -> QRectF:
        """How far a box drawn on this monitor may reach."""
        selection = self._selector.selection
        if selection.step is Step.TABLE:
            return QRectF(self.shot.image.rect())
        return selection.limits(selection.step)

    # .. mouse ..

    def _grip(self, spot: QPointF) -> tuple[int, int]:
        """Which edge is under the pointer: -1 left or top, 1 right or bottom, 0 none."""
        if not self.is_current:
            return 0, 0
        box = self.to_window(self._selector.selection.box(self._selector.selection.step))
        if not box.adjusted(-REACH, -REACH, REACH, REACH).contains(spot):
            return 0, 0

        def side(at: float, low: float, high: float) -> int:
            return -1 if abs(at - low) <= REACH else 1 if abs(at - high) <= REACH else 0

        return side(spot.x(), box.left(), box.right()), side(spot.y(), box.top(), box.bottom())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        selection = self._selector.selection
        if event.button() is not Qt.MouseButton.LeftButton or not (
            self.is_current or selection.step is Step.TABLE
        ):
            return
        across, down = self._grip(event.position())
        if not across and not down:
            start = self._to_picture(event.position(), self._limits())
            self._drag = _Drag(start, start, across=True, down=True)
            return
        box = selection.box(selection.step)
        left, right = (box.right(), box.left()) if across < 0 else (box.left(), box.right())
        top, bottom = (box.bottom(), box.top()) if down < 0 else (box.top(), box.bottom())
        self._drag = _Drag(QPointF(left, top), QPointF(right, bottom), bool(across), bool(down))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is None:
            self.setCursor(_CURSORS[self._grip(event.position())])
            return
        drag, at = self._drag, self._to_picture(event.position(), self._limits())
        corner = QPointF(at.x() if drag.across else drag.free.x(), at.y() if drag.down else drag.free.y())
        box = QRectF(drag.fixed, corner).normalized()
        if not self._too_small(box):  # a click, or a slip of the hand, changes nothing
            self._selector.selection.draw(box, self._number)
            # Out of the way, but not hidden: Qt would drop the rest of a drag that began on it.
            self.banner.move(-self.banner.width(), -self.banner.height())
            self._selector.refresh()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag is not None and event.button() is Qt.MouseButton.LeftButton:
            self._drag = None
            self._selector.refresh()

    def _too_small(self, box: QRectF) -> bool:
        shown = self.to_window(box)
        return shown.width() < SMALLEST or shown.height() < SMALLEST

    # .. keyboard ..

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key, selector = event.key(), self._selector
        if key in _ARROWS:
            self._nudge(*_ARROWS[key], event.modifiers())
        elif event.isAutoRepeat():
            return  # holding Enter must not run through all steps
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            selector.accept()
        elif key == Qt.Key.Key_Backspace:
            selector.back()
        elif key == Qt.Key.Key_Escape:
            selector.cancel()
        else:
            super().keyPressEvent(event)

    def _nudge(self, dx: int, dy: int, modifiers: Qt.KeyboardModifier) -> None:
        """Move the box by a pixel, with Ctrl by ten. With Shift only its right and lower edge move."""
        selection, sheet = self._selector.selection, self._selector.current
        step = 10 if modifiers & Qt.KeyboardModifier.ControlModifier else 1
        dx = dx * step * sheet.shot.image.width() / sheet.width()
        dy = dy * step * sheet.shot.image.height() / sheet.height()
        box, limits = selection.box(selection.step), selection.limits(selection.step)
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            box.setRight(min(box.right() + dx, limits.right()))
            box.setBottom(min(box.bottom() + dy, limits.bottom()))
        else:
            box.translate(
                min(max(dx, limits.left() - box.left()), limits.right() - box.right()),
                min(max(dy, limits.top() - box.top()), limits.bottom() - box.bottom()),
            )
        if not sheet._too_small(box):
            selection.draw(box)
            self._selector.refresh()

    # .. looks ..

    def refresh(self) -> None:
        if self._drag is None:
            self.banner.show_step()
            self.banner.move(self._quiet_spot())
            self.banner.show()
        self.update()

    def _quiet_spot(self) -> QPoint:
        """Where the banner covers the least of the box, and then of the table."""
        selection, banner, margin = self._selector.selection, self.banner, 8
        middle = max(0, self.width() - banner.width()) // 2
        if not self.is_current:
            return QPoint(middle, (self.height() - banner.height()) // 2)
        right, bottom = self.width() - banner.width() - margin, self.height() - banner.height() - margin
        spots = [QPoint(x, y) for x in (middle, margin, right) for y in (margin, bottom)]
        box, table = (self.to_window(selection.box(step)) for step in (selection.step, Step.TABLE))

        def covered(spot: QPoint) -> float:
            place = QRectF(QPointF(spot), QSizeF(banner.size()))
            return 10 * _area(place.intersected(box)) + _area(place.intersected(table))

        return min(spots, key=covered)

    def resizeEvent(self, event: QResizeEvent) -> None:
        self.refresh()

    def closeEvent(self, event: QCloseEvent) -> None:
        super().closeEvent(event)
        self._selector.cancel()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(QRectF(self.rect()), self._picture, QRectF(self._picture.rect()))
        selection = self._selector.selection
        if not self.is_current:
            self._shade(painter, QRectF(), 0.6)
            return
        box = self.to_window(selection.box(selection.step))
        self._shade(painter, box, 0.55)
        for step in Step:
            if step < selection.step:
                self._outline(painter, self.to_window(selection.box(step)), TAGS[step], current=False)
        self._outline(painter, box, TAGS[selection.step], current=True)

    def _shade(self, painter: QPainter, keep_clear: QRectF, strength: float) -> None:
        path = QPainterPath()
        path.addRect(QRectF(self.rect()))
        path.addRect(keep_clear)
        shade = QColor(theme.color(theme.RAIL))
        shade.setAlphaF(strength)
        painter.fillPath(path, shade)

    def _outline(self, painter: QPainter, box: QRectF, tag: str, *, current: bool) -> None:
        """Light on dark, so that it can be seen on any table."""
        ink, paper = theme.color(theme.INK), theme.color(theme.PAPER)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(ink, 5 if current else 3))
        painter.drawRect(box)
        painter.setPen(QPen(paper, 2 if current else 1))
        painter.drawRect(box)
        if current:
            painter.setPen(QPen(ink, 1.5))
            painter.setBrush(paper)
            for x in (box.left(), box.center().x(), box.right()):
                for y in (box.top(), box.center().y(), box.bottom()):
                    if QPointF(x, y) != box.center():
                        painter.drawRect(QRectF(x - 5, y - 5, 10, 10))
        painter.setFont(theme.font(14, theme.STRONG))
        wide = painter.fontMetrics().horizontalAdvance(tag) + 16
        above = box.top() >= 30
        label = QRectF(box.left() + 10, box.top() - 28 if above else box.top() + 8, wide, 22)
        painter.fillRect(label, paper)
        painter.setPen(ink)
        painter.drawText(label, Qt.AlignmentFlag.AlignCenter, tag)


class _Banner(QWidget):
    """What to do in this step, on paper, and the same three commands for the mouse.

    It may cover the corner where a box has to begin. A drag on it therefore goes to the sheet underneath.
    """

    def __init__(self, sheet: _Sheet, selector: RegionSelector) -> None:
        super().__init__(sheet)
        self._sheet = sheet
        self._selector = selector
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.title = Text(self, 20, weight=theme.STRONG, ink=theme.INK)
        self.progress = Text(self, 14, weight=theme.MEDIUM, ink=theme.INK_SOFT, align=RIGHT)
        self.detail = Text(self, 14, ink=theme.INK)
        self.help = Text(self, 13, ink=theme.INK_SOFT)
        self.help.setText("Drag an edge or a corner to adjust the box, or nudge it with the arrow keys.")
        self.use = Key(self, "Use this box", size=14, look=Looks.ON_PAPER_STRONG, hint="Enter")
        self.back = Key(self, "Back", size=14, look=Looks.ON_PAPER, hint="Backspace")
        self.cancel = Key(self, "Cancel", size=14, look=Looks.ON_PAPER, hint="Esc")
        for key, command in (
            (self.use, selector.accept),
            (self.back, selector.back),
            (self.cancel, selector.cancel),
        ):
            key.setCursor(Qt.CursorShape.ArrowCursor)
            key.clicked.connect(command)

    def show_step(self) -> None:
        step, here = self._selector.selection.step, self._sheet.is_current
        for part in (self.progress, self.help, self.use, self.back, self.cancel):
            part.setVisible(here)
        if here:
            title, detail = WORDS[step]
            if step is not Step.TABLE:
                detail = self._selector.selection.reading() or detail
            self.progress.setText(f"Step {step + 1} of {len(Step)}")
        elif step is Step.TABLE:
            title, detail = "Is the table on this screen?", "Then drag a box around it here."
        else:
            title, detail = "Go on where the table is", "This screen is not needed any more."
        self.title.setText(title)
        self.detail.setText(detail)
        self.back.setEnabled(step is not Step.TABLE)
        self._lay_out(low=self._sheet.width() >= 900, small=not here)

    def _lay_out(self, *, low: bool, small: bool) -> None:
        """``low``: the buttons beside the text, which covers less of the table where there is the width."""
        x, y = (490, 26) if low else (18, 96)
        for key, wide in ((self.use, 142), (self.back, 122), (self.cancel, 92)):
            key.setGeometry(x, y, wide, 34)
            x += wide + 6
        self.title.put(18, 32, 340)
        self.progress.put(366, 32, 96)
        self.detail.put(18, 52, 456)
        self.help.put(18, 72, 456)
        self.setFixedSize(*((480, 62) if small else (870, 86) if low else (480, 146)))

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color(theme.PAPER))
        painter.setPen(QPen(theme.color(theme.INK), 1))
        painter.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))


_ARROWS = {
    Qt.Key.Key_Left: (-1, 0),
    Qt.Key.Key_Right: (1, 0),
    Qt.Key.Key_Up: (0, -1),
    Qt.Key.Key_Down: (0, 1),
}
_CURSORS = {
    (0, 0): Qt.CursorShape.CrossCursor,
    (-1, 0): Qt.CursorShape.SizeHorCursor,
    (1, 0): Qt.CursorShape.SizeHorCursor,
    (0, -1): Qt.CursorShape.SizeVerCursor,
    (0, 1): Qt.CursorShape.SizeVerCursor,
    (-1, -1): Qt.CursorShape.SizeFDiagCursor,
    (1, 1): Qt.CursorShape.SizeFDiagCursor,
    (-1, 1): Qt.CursorShape.SizeBDiagCursor,
    (1, -1): Qt.CursorShape.SizeBDiagCursor,
}


def _area(box: QRectF) -> float:
    return box.width() * box.height()


# -- Taking the pictures --


def calibrate(parent: QWidget | None = None, *, look: Look | None = None) -> Calibration | None:
    """Let the user choose the table. Returns None if they cancel or the screen cannot be captured.

    With ``look`` the boxes for cards are placed around the cards that lie on the table.
    """
    ours = [w for w in QApplication.topLevelWidgets() if isinstance(w, ToolWindow) and w.isVisible()]
    for window in ours:  # or they would be in the picture, on top of the table
        window.hide()
    try:
        _wait(250)  # until the system has redrawn what was under them
        try:
            shots = take_shots()
        except Exception as problem:  # every system fails in its own way, and each must end in a message
            shots, reason = [], str(problem)
        if shots:
            start_on = _monitor_of(parent, shots) if parent else 0
            return RegionSelector(shots, start_on, look=look).run()
    finally:
        for window in ours:
            window.show()
    _explain(parent, reason)
    return None


def take_shots() -> list[MonitorShot]:
    """A picture of every monitor, the main one first. Raises if there is nothing to see."""
    shots = []
    with mss.MSS() as screen:
        main = screen.primary_monitor
        for monitor in sorted(screen.monitors[1:], key=lambda m: m != main):
            picture = screen.grab(monitor)
            image = QImage(
                picture.bgra, picture.width, picture.height, 4 * picture.width, QImage.Format.Format_RGB32
            ).copy()
            shots.append(
                MonitorShot(monitor["left"], monitor["top"], monitor["width"], monitor["height"], image)
            )
    if all(_is_blank(shot.image) for shot in shots):
        raise RuntimeError("the picture of the screen is empty")
    return shots


def _is_blank(image: QImage) -> bool:
    """One colour all over: what some systems deliver instead of an error."""
    small = image.scaled(64, 64)
    return len({small.pixel(x, y) for x in range(64) for y in range(64)}) == 1


def _pixels(image: QImage) -> np.ndarray:
    """A picture as the recogniser takes it: rows of blue, green and red."""
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
    return data[:, : image.width(), :3].copy()


def _screen_of(shot: MonitorShot, screens: Sequence[QScreen]) -> QScreen:
    """The Qt screen for a monitor of ``mss``. Sizes may be counted differently, corners are not."""

    def distance(screen: QScreen) -> int:
        corner = screen.geometry().topLeft()
        return abs(corner.x() - shot.left) + abs(corner.y() - shot.top)

    return min(screens, key=distance)


def _monitor_of(window: QWidget, shots: Sequence[MonitorShot]) -> int:
    """The panel usually stands next to the table, so begin on its monitor."""
    screens = QGuiApplication.screens()
    return next((n for n, shot in enumerate(shots) if _screen_of(shot, screens) is window.screen()), 0)


def _wait(milliseconds: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()


def _explain(parent: QWidget | None, reason: str) -> None:
    box = QMessageBox(parent)
    box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Blackjack Coach")
    box.setText("The screen cannot be captured, so the table cannot be chosen.")
    box.setInformativeText(
        f"The system says: {reason}.\n\n"
        "On macOS, allow Screen Recording for this app in System Settings, Privacy & Security, and start it "
        "again. On Linux, log in with an X11 session; Wayland does not let programs see the screen. "
        "Entering cards by hand works everywhere."
    )
    box.exec()
