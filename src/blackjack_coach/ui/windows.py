"""The kind of window the panel and the pad are: small, frameless, always on top, and polite.

Polite means: showing or updating it never takes the keyboard away from the simulator. It can still be
moved and closed with the mouse and with the keyboard, although it has no title bar:

* drag any spot that is not a control;
* Ctrl + arrow keys move it, with Shift pixel by pixel; Ctrl + W closes it.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QMoveEvent,
    QPainter,
    QPaintEvent,
    QShortcut,
)
from PySide6.QtWidgets import QApplication, QWidget

from . import theme

#: Distance to the edge of the screen in the default place.
MARGIN = 12
#: The part of the window that must be on a screen for a saved place to be usable.
GRIP = QRect(0, 0, 120, 30)
STEP = 16
#: The pointer may shake by this many pixels before a click becomes a drag.
SLACK = 3

_ARROWS = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}


class ToolWindow(QWidget):
    #: The window came to rest at (x, y), where the user wants it. One report per move, so it can be saved right away.
    moved = Signal(int, int)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        flags = Qt.WindowType
        super().__init__(parent, flags.Window | flags.FramelessWindowHint | flags.WindowStaysOnTopHint)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # The window itself holds the keyboard focus until somebody walks to a button with the arrow
        # keys. Otherwise the first button would be armed whenever the window is clicked.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()
        self._grabbed_at: QPoint | None = None  # where in the window the pointer took hold
        self._dragging = False
        self._own = self._for_now = QPoint()  # see give_way
        self._resting = QTimer(self, singleShot=True, interval=250)
        self._resting.timeout.connect(self._came_to_rest)
        for arrow, (dx, dy) in _ARROWS.items():
            for keys, step in ((f"Ctrl+{arrow}", STEP), (f"Ctrl+Shift+{arrow}", 1)):
                shortcut = QShortcut(QKeySequence(keys), self)
                shortcut.activated.connect(
                    lambda x=dx * step, y=dy * step: self.move(self.pos() + QPoint(x, y))
                )
        QShortcut(QKeySequence("Ctrl+W"), self).activated.connect(self.close)

    # .. where it is ..

    def place(self, saved: tuple[int, int] | None) -> None:
        """Go back to a saved place, or to the default corner if there is none or it is off screen."""
        if not self._go_back(saved):
            self.move(self._free_corner(QGuiApplication.primaryScreen().availableGeometry()))

    def give_way(self, spot: QPoint) -> None:
        """Stand there for now, because something else needs the place. Nobody hears of it, and the window keeps its own
        place until the user moves it."""
        self._own, self._for_now = self.own_place, spot
        self.move(spot)

    @property
    def own_place(self) -> QPoint:
        """Where the user wants it, even if it has given way to something."""
        return self._own if self._has_given_way() else self.pos()

    def _has_given_way(self) -> bool:
        # A screen that shows everything at 150% has no room for every place, so it may stand one further.
        off = self.pos() - self._for_now
        return self._own != self._for_now and max(abs(off.x()), abs(off.y())) <= 1

    def _go_back(self, saved: tuple[int, int] | None) -> bool:
        if saved is None:
            return False
        grip = GRIP.translated(*saved)
        there = any(s.availableGeometry().contains(grip) for s in QGuiApplication.screens())
        if there:
            self.move(*saved)
        return there

    def _change_height(self, height: int) -> None:
        """The edge that is nearer to that of the screen stays where it is, so that a window in a corner stays there."""
        area, old = self.screen().availableGeometry(), self.geometry()
        at_the_bottom = area.bottom() - old.bottom() < old.top() - area.top()
        self.setFixedSize(old.width(), height)
        y = old.y() + old.height() - height if at_the_bottom else old.y()
        self.move(old.x(), max(area.top(), min(y, area.bottom() + 1 - height)))

    def _free_corner(self, area: QRect) -> QPoint:
        """The right-hand corners first, then further left: the first that covers none of our other windows, or else
        the one that covers the least. Those that are not shown have a place, too, but it matters less."""
        taken = [
            (w.geometry(), w.isVisible())
            for w in QApplication.topLevelWidgets()
            if isinstance(w, ToolWindow) and w is not self
        ]
        left, top = area.left() + MARGIN, area.top() + MARGIN
        right, bottom = area.right() + 1 - self.width() - MARGIN, area.bottom() + 1 - self.height() - MARGIN
        corners = [QPoint(right, top), QPoint(right, bottom)]
        corners += [QPoint(place.left() - self.width() - MARGIN, bottom) for place, _ in taken]
        corners += [QPoint(left, top), QPoint(left, bottom)]

        def covers(corner: QPoint) -> list[int]:
            spot, found = QRect(corner, self.size()), [0, 0]
            for place, shown in taken:
                shared = spot.intersected(place)
                found[0 if shown else 1] += shared.width() * shared.height() if shared.isValid() else 0
            return found

        fitting = [corner for corner in corners if area.contains(QRect(corner, self.size()))]
        return min(fitting or corners[:1], key=covers)

    def moveEvent(self, event: QMoveEvent) -> None:
        super().moveEvent(event)
        self._resting.start()

    def _report_now(self) -> None:
        """Do not wait until it has come to rest."""
        if self._resting.isActive():
            self._resting.stop()
            self._came_to_rest()

    def _came_to_rest(self) -> None:
        if not self._has_given_way():
            self._own = self._for_now
            self.moved.emit(self.x(), self.y())

    # .. dragging ..

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() is Qt.MouseButton.LeftButton:
            self._grabbed_at = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._grabbed_at is None:
            return
        target = event.globalPosition().toPoint() - self._grabbed_at
        if not self._dragging:
            # Kept small, because the window trails the pointer by this much for the rest of the drag.
            if (target - self.pos()).manhattanLength() < SLACK:
                return
            # The window system moves windows better than we can (snapping, several screens) and on some
            # systems it is the only one allowed to. Where it does not offer that, follow the pointer.
            if self.windowHandle().startSystemMove():
                self._grabbed_at = None
                return
            self._dragging = True
        self.move(target)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._grabbed_at = None
        self._dragging = False

    # .. keyboard and looks ..

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """The arrow keys enter the controls; from there on the buttons pass the focus along."""
        if event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.focusNextChild()
        elif event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.focusPreviousChild()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color(theme.RAIL))
