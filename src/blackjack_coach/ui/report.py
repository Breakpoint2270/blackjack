"""The session report: was it skill or luck?

From top to bottom: what was won or lost, the three parts it is made of, what that means in words, and how it came
about, round by round, next to what luck usually does. A key puts a table in the place of the chart.

The chart has no colours, because in this app a colour always means a move. The result is the brightest line, what was
to be expected is dashed, and normal luck is the shaded ground around that.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    QPersistentModelIndex,
    QPointF,
    QRectF,
    Qt,
)
from PySide6.QtGui import (
    QFocusEvent,
    QFontMetricsF,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
    QResizeEvent,
    QShortcut,
)
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableView, QWidget

from ..interfaces import Report, ReportState
from . import report_words as words
from . import theme
from .parts import RIGHT, Icon, IconButton, Key, Looks, Text
from .windows import ToolWindow

WIDTH, HEIGHT = 460, 520
MARGIN = 14
_ROOM = WIDTH - 2 * MARGIN
_MIDDLE = Qt.AlignmentFlag.AlignVCenter

_Written = tuple[str, QRectF]  # a text, and its place


class ReportWindow(ToolWindow):
    """Shows a ``ReportState``. Which session and whether as a table is all that it decides itself."""

    HEADER, SUMMARY = 34, 94

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Session report", parent)
        self.setFixedSize(WIDTH, HEIGHT)
        self.state = ReportState()
        self._whole = False  # all sessions
        self._tabled = False

        self.this = Key(self, "This session")
        self.all = Key(self, "All sessions")
        for choice, whole, x in ((self.this, False, MARGIN - 6), (self.all, True, MARGIN + 82)):
            choice.setGeometry(x, 6, 86, 22)
            choice.setCheckable(True)
            choice.clicked.connect(lambda _=False, whole=whole: self.look(whole=whole))
        self.as_table = Key(self, "Table", look=Looks.QUIET)
        self.as_table.setGeometry(WIDTH - MARGIN - 84, 6, 56, 22)
        self.as_table.clicked.connect(lambda: self.look(table=not self._tabled))
        self.close_button = IconButton(self, Icon.CLOSE, "Close (Ctrl+W)")
        self.close_button.setGeometry(WIDTH - MARGIN - 20, 4, 26, 26)
        self.close_button.clicked.connect(self.close)

        self.summary = Summary(self)
        self.summary.setGeometry(0, self.HEADER, WIDTH, self.SUMMARY)
        self.verdict = Text(self, 14, lines=2)
        self.outlook = Text(self, 13, ink=theme.DUST, lines=2)
        self.chart = Chart(self)
        self.table = Table(self)
        self.footer = Footer(self)
        QShortcut(QKeySequence("Escape"), self).activated.connect(self.close)
        self.render(self.state)

    def render(self, state: ReportState) -> None:
        """Show ``state``. The part of ``QWidget.render`` that paints elsewhere is not needed here."""
        self.state = state
        report = state.everything if self._whole else state.session
        self.this.setChecked(not self._whole)
        self.all.setChecked(self._whole)
        self.summary.show_report(report)
        self.verdict.setText(words.verdict(report))
        self.outlook.setText(words.outlook(report))
        deep = self.footer.show_note(words.small_print(report))
        self.footer.setGeometry(0, HEIGHT - deep, WIDTH, deep)
        y = self.HEADER + self.SUMMARY + 22
        for text in (self.verdict, self.outlook):
            text.put(MARGIN, y, _ROOM, lines=2)
            y += len(text.lines()) * text.fontMetrics().lineSpacing() if text.text() else 0
            y += 1
        top = y - 10
        high = HEIGHT - deep - top
        self.chart.setGeometry(0, top, WIDTH, high)
        self.table.setGeometry(MARGIN - 4, top + 4, WIDTH - MARGIN, high - 4)
        self.as_table.setText("Chart" if self._tabled else "Table")
        what = "session" if self._whole else "round"
        self.as_table.setAccessibleName("Show the chart" if self._tabled else f"Show every {what} as a table")
        self.as_table.setToolTip(self.as_table.accessibleName())
        self.chart.show_report(report)
        self.chart.setVisible(not self._tabled and report.counted > 0)
        self.table.setVisible(self._tabled)
        if self._tabled and self._whole:
            sessions = [*state.earlier, (state.started, state.session)]
            self.table.show_rows(words.SESSION_COLUMNS, words.session_rows(sessions))
        elif self._tabled:
            self.table.show_rows(words.ROUND_COLUMNS, words.round_rows(report))

    def look(self, *, whole: bool | None = None, table: bool | None = None) -> None:
        """At all sessions or only at this one, and at a table or at the chart. What is not said, stays."""
        self._whole = self._whole if whole is None else whole
        self._tabled = self._tabled if table is None else table
        self.render(self.state)


class Summary(QWidget):
    """The result, large, and the three parts that add up to it."""

    _SIZES = (44, 34, 28)
    _SPLIT = 212

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.result = Text(self, self._SIZES[0], weight=theme.STRONG)
        self.extent = Text(self, 13, weight=theme.MEDIUM, ink=theme.DUST)
        self.extent.put(MARGIN, 76, self._SPLIT - MARGIN - 8)
        self.names, self.amounts = [], []
        for n in range(3):
            name = Text(self, 13, ink=theme.DUST)
            name.put(self._SPLIT, 30 + 23 * n, 162)
            amount = Text(self, 15, weight=theme.STRONG, align=RIGHT)
            amount.put(WIDTH - MARGIN - 74, 30 + 23 * n, 74)
            self.names.append(name)
            self.amounts.append(amount)
        for texts, tip in zip(
            zip(self.names, self.amounts, strict=True),
            (
                "What these bets win or lose on average with the best play, by the edge before each deal",
                "What your moves gave up against the best ones, on average",
                "The rest: what neither the bets nor the mistakes explain",
            ),
            strict=True,
        ):
            for text in texts:
                text.setToolTip(tip)

    def show_report(self, report: Report) -> None:
        self.result.setText(words.result(report))
        for size in self._SIZES:  # a fortune is written smaller rather than cut off
            self.result.set_size(size)
            self.result.put(MARGIN, 50, self._SPLIT - MARGIN - 8)
            if not self.result.is_cut():
                break
        self.extent.setText(words.extent(report))
        for name, amount, part in zip(self.names, self.amounts, words.parts(report), strict=True):
            name.setText(part[0])
            amount.setText(part[1])

    def paintEvent(self, event: QPaintEvent) -> None:
        QPainter(self).fillRect(self.rect(), theme.color(theme.CUSHION))


class Footer(QWidget):
    _LINES = 3

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.note = Text(self, 12, ink=theme.DUST, lines=self._LINES)
        self.note.put(MARGIN, 19, _ROOM)

    def show_note(self, text: str) -> int:
        """Returns the height that the note needs. Two lines are the rule, and a shorter one leaves the rest free."""
        self.note.setText(text)
        return 46 + max(0, len(self.note.lines()) - 2) * self.note.fontMetrics().lineSpacing()

    def paintEvent(self, event: QPaintEvent) -> None:
        QPainter(self).fillRect(self.rect(), theme.color(theme.CUSHION))


class Chart(QWidget):
    """Won and lost after every round, against what was to be expected and how far luck usually goes.

    The pointer reads a round off it, and so do the arrow keys. What they read stands in the place of the legend.
    """

    _TOP, _BOTTOM = 30, 22  # room for what is written above and below the lines
    _KEY = 22  # the piece of a line in the legend

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Won and lost, round by round")
        self._report = Report()
        self._pointed: int | None = None  # the round under the pointer
        self._walked: int | None = None  # the one that the arrow keys have gone to
        self._low, self._high = -1.0, 1.0  # the amounts at the lower and the upper edge
        self._amounts: list[float] = []  # those with a line across
        self._scales: list[_Written] = []
        self._ending: _Written = ("", QRectF())
        self.plot = QRectF()

    def show_report(self, report: Report) -> None:
        if report is self._report:
            return
        newest = self._report.counted
        self._report, self._pointed = report, None
        if self._walked is not None:
            self._walked = report.counted if self._walked == newest else min(self._walked, report.counted)
        self._measure()
        self._describe()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._measure()

    def _measure(self) -> None:
        """Where everything goes."""
        report = self._report
        if not report.counted:
            return
        ends = [0.0]
        for point in report.curve:
            reach = Report.NORMAL * point.spread
            ends += (point.result, point.expected - reach, point.expected + reach)
        air = 0.04 * (max(ends) - min(ends)) or 1.0
        self._low, self._high = min(ends) - air, max(ends) + air
        self._amounts = words.marks(self._low, self._high)
        amounts = [words.won(amount) for amount in self._amounts]
        *others, (last, rounds) = words.round_marks(report)
        ending = words.ending(report)

        small, strong = QFontMetricsF(theme.font(12)), QFontMetricsF(theme.font(13, theme.STRONG))
        wide = small.horizontalAdvance
        left = MARGIN + max(wide(text) for text in amounts) + 7
        right = max(8 + strong.horizontalAdvance(ending), wide(rounds) - wide(f"{last:,}") / 2) + 6
        self.plot = QRectF(
            left, self._TOP, self.width() - left - right, self.height() - self._TOP - self._BOTTOM
        )
        self._scales = [
            (text, QRectF(left - 7 - wide(text), self.spot(0, amount).y() - 8, wide(text), 16))
            for amount, text in zip(self._amounts, amounts, strict=True)
        ]
        for n, text in (*others, (last, rounds)):
            x = self.spot(n, 0.0).x() - wide(f"{n:,}") / 2
            self._scales.append((text, QRectF(x, self.plot.bottom() + 5, wide(text), 16)))
        end = self.spot(report.counted, report.result)
        self._ending = ending, QRectF(end.x() + 8, end.y() - 9, strong.horizontalAdvance(ending), 18)

    def spot(self, number: int, amount: float) -> QPointF:
        """Where the chart shows this amount after so many rounds."""
        x = self.plot.left() + self.plot.width() * number / max(1, self._report.counted)
        y = self.plot.bottom() - self.plot.height() * (amount - self._low) / (self._high - self._low)
        return QPointF(x, y)

    def written(self) -> list[_Written]:
        """Everything that is written in the chart at the moment, and where."""
        return [*self._head(), *self._scales, self._ending]

    def _head(self) -> list[_Written]:
        """What is read, or else the names of the lines."""
        if caption := self.caption():
            wide = QFontMetricsF(theme.font(13, theme.MEDIUM)).horizontalAdvance(caption)
            return [(caption, QRectF(MARGIN, 5, wide, 18))]
        metrics, x, names = QFontMetricsF(theme.font(12)), float(MARGIN), []
        for name in words.LEGEND:
            x += self._KEY + 6
            names.append((name, QRectF(x, 6, metrics.horizontalAdvance(name), 16)))
            x = names[-1][1].right() + 18
        return names

    # .. reading it ..

    @property
    def _read(self) -> int | None:
        """The round that is being read, if any."""
        if self._pointed is not None:
            return self._pointed
        return self._walked if self.hasFocus() else None

    def caption(self) -> str:
        """What is being read. Nothing: the legend is there."""
        return words.reading(self._report, self._read) if self._read is not None else ""

    def point_at(self, number: int | None) -> None:
        """Read this round, or none."""
        self._pointed = number
        self._describe()

    def _describe(self) -> None:
        self.setAccessibleDescription(self.caption() or words.reading(self._report, self._report.counted))
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        share = (event.position().x() - self.plot.left()) / max(1.0, self.plot.width())
        counted = self._report.counted
        self.point_at(min(counted, max(1, round(share * counted))) if counted else None)
        super().mouseMoveEvent(event)  # the window may be dragged here, too

    def leaveEvent(self, event: QEvent) -> None:
        self.point_at(None)

    def focusInEvent(self, event: QFocusEvent) -> None:
        self._walked = self._report.counted
        self._describe()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self._walked = None
        self._describe()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        last, at = self._report.counted, self._walked or 1
        places = {Qt.Key.Key_Left: at - 1, Qt.Key.Key_Right: at + 1, Qt.Key.Key_Home: 1, Qt.Key.Key_End: last}
        if event.key() not in places or event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().keyPressEvent(event)  # up and down go on to the next key of the window
            return
        self._walked, self._pointed = min(last, max(1, places[event.key()])), None
        self._describe()

    # .. drawing it ..

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self._report.counted:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        numbers = self._numbers()
        self._paint_luck(painter, numbers)
        painter.setPen(QPen(theme.color(theme.SEAM), 1))
        for amount in self._amounts:
            y = round(self.spot(0, amount).y()) + 0.5
            painter.drawLine(QPointF(self.plot.left(), y), QPointF(self.plot.right(), y))
        self._paint_lines(painter, numbers)
        if self._read is None:
            self._paint_keys(painter)
        else:
            self._paint_reading(painter, self._read)
        self._write(painter)
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(theme.color(theme.CHALK), 2))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(4, 2, -4, -2), 3, 3)

    def _numbers(self) -> list[int]:
        """The rounds to draw. More than two for every pixel would only take time."""
        last = self._report.counted
        step = max(1, int(last / (2 * self.plot.width())))
        return [*range(0, last, step), last]

    def _values(self, number: int) -> tuple[float, float, float]:
        """(result, expected, how far luck reaches) after so many rounds."""
        if number == 0:
            return 0.0, 0.0, 0.0
        point = self._report.curve[number - 1]
        return point.result, point.expected, Report.NORMAL * point.spread

    def _paint_luck(self, painter: QPainter, numbers: Sequence[int]) -> None:
        found = [(n, *self._values(n)[1:]) for n in numbers]
        ground = QPainterPath(self.spot(0, 0.0))
        for n, expected, reach in found:
            ground.lineTo(self.spot(n, expected + reach))
        for n, expected, reach in reversed(found):
            ground.lineTo(self.spot(n, expected - reach))
        ground.closeSubpath()
        painter.setPen(QPen(theme.color(theme.SEAM), 1))
        painter.setBrush(theme.color(theme.CUSHION))
        painter.drawPath(ground)

    def _paint_lines(self, painter: QPainter, numbers: Sequence[int]) -> None:
        results, expected = (QPainterPath(self.spot(0, 0.0)) for _ in range(2))
        for n in numbers[1:]:
            values = self._values(n)
            results.lineTo(self.spot(n, values[0]))
            expected.lineTo(self.spot(n, values[1]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(_dashed())
        painter.drawPath(expected)
        line, cap, join = Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
        painter.setPen(QPen(theme.color(theme.CHALK), 2, line, cap, join))
        painter.drawPath(results)
        self._paint_dot(painter, self.spot(numbers[-1], self._report.result))

    def _paint_dot(self, painter: QPainter, spot: QPointF) -> None:
        painter.setPen(QPen(theme.color(theme.RAIL), 2))
        painter.setBrush(theme.color(theme.CHALK))
        painter.drawEllipse(spot, 5, 5)

    def _paint_reading(self, painter: QPainter, number: int) -> None:
        spot = self.spot(number, self._values(number)[0])
        painter.setPen(QPen(theme.color(theme.DUST), 1))
        x = round(spot.x()) + 0.5
        painter.drawLine(QPointF(x, self.plot.top()), QPointF(x, self.plot.bottom()))
        self._paint_dot(painter, spot)

    def _paint_keys(self, painter: QPainter) -> None:
        """What stands for what, each before its name."""
        solid = QPen(theme.color(theme.CHALK), 2)
        for (_, name), pen in zip(self._head(), (solid, _dashed(), None), strict=True):
            x, y = name.left() - self._KEY - 6, name.center().y()
            painter.setPen(pen or QPen(theme.color(theme.SEAM), 1))
            if pen:
                painter.drawLine(QPointF(x, y), QPointF(x + self._KEY, y))
            else:
                painter.setBrush(theme.color(theme.CUSHION))
                painter.drawRect(QRectF(x + 0.5, y - 5.5, self._KEY - 1, 11))

    def _write(self, painter: QPainter) -> None:
        reading = self._read is not None
        head = (theme.font(13, theme.MEDIUM), theme.CHALK) if reading else (theme.font(12), theme.DUST)
        for written, (font, ink) in (
            (self._head(), head),
            (self._scales, (theme.font(12), theme.DUST)),
            ([self._ending], (theme.font(13, theme.STRONG), theme.CHALK)),
        ):
            painter.setFont(font)
            painter.setPen(theme.color(ink))
            for text, box in written:
                painter.drawText(box, _MIDDLE | Qt.TextFlag.TextDontClip, text)


def _dashed() -> QPen:
    pen = QPen(theme.color(theme.DUST), 1.5)
    pen.setDashPattern([4, 2.7])  # in widths of the pen: 6 on, 4 off
    return pen


class _Rows(QAbstractTableModel):
    """Finished texts in rows and columns."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.headings: Sequence[str] = ()
        self.rows: list[tuple[str, ...]] = []

    def put(self, headings: Sequence[str], rows: list[tuple[str, ...]]) -> None:
        self.beginResetModel()
        self.headings, self.rows = headings, rows
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(self.headings)

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.rows[index.row()][index.column()]
        return self._side(index.column()) if role == Qt.ItemDataRole.TextAlignmentRole else None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if orientation is not Qt.Orientation.Horizontal:
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return self.headings[section]
        return self._side(section) if role == Qt.ItemDataRole.TextAlignmentRole else None

    def _side(self, column: int) -> Qt.AlignmentFlag:
        return (RIGHT if column else Qt.AlignmentFlag.AlignLeft) | _MIDDLE


_STYLE = f"""
QHeaderView, QHeaderView::section {{ color: {theme.DUST}; background: {theme.RAIL}; border: none; }}
QHeaderView::section {{ padding: 0 8px; }}
QTableView::item {{ padding: 0 5px; border: none; }}
{theme.SCROLL_BAR}
"""


class Table(QTableView):
    """The same numbers as the chart, for everybody who would rather read them."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._rows = _Rows(self)
        self.setModel(self._rows)
        self.setAccessibleName("Every round")
        self.setFont(theme.font(13))
        self.setFrameShape(QTableView.Shape.NoFrame)
        self.setStyleSheet(_STYLE)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Base, theme.color(theme.RAIL))
        palette.setColor(QPalette.ColorRole.AlternateBase, theme.color(theme.CUSHION))
        self.setPalette(palette)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(22)
        header = self.horizontalHeader()
        header.setFont(theme.font(12))
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setHighlightSections(False)

    def show_rows(self, headings: Sequence[str], rows: list[tuple[str, ...]]) -> None:
        """Where the reader has scrolled to, stays."""
        if (headings, rows) == (self._rows.headings, self._rows.rows):
            return
        seen = self.verticalScrollBar().value() if headings == self._rows.headings else 0
        self._rows.put(headings, rows)
        self.verticalScrollBar().setValue(seen)
