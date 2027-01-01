"""The settings, in plain words.

The dataclasses in ``config`` and ``interfaces`` decide what is valid; nothing of that is repeated here. A
value they refuse is not a crash and not a pop-up: their own message appears right under the field, and Save
waits until it is dealt with.

The windows' places and the chosen table are not shown here. They are carried over as they are.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QPainter, QPaintEvent, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, for_blackjacktrainer
from ..interfaces import DoubleRule, Mode, SurrenderRule
from . import theme

# -- What can be set, section by section of ``AppConfig`` --


@dataclass(frozen=True, slots=True)
class Number:
    """A number to type in. A share is stored as 0.5 and shown as 50%."""

    key: str  # "section.name"
    label: str
    unit: str = ""
    share: bool = False
    whole: bool = False
    note: str = ""


@dataclass(frozen=True, slots=True)
class Choice:
    key: str
    label: str
    options: tuple[tuple[Any, str], ...]
    note: str = ""


@dataclass(frozen=True, slots=True)
class Switch:
    key: str
    label: str
    note: str = ""


type Field = Number | Choice | Switch

RULES: tuple[Field, ...] = (
    Choice("rules.decks", "Decks in the shoe", tuple((n, str(n)) for n in range(1, 9))),
    Number(
        "rules.penetration",
        "Reshuffled after about",
        "% of the shoe",
        share=True,
        note="Only what to expect. Real shuffles are noticed whenever they happen.",
    ),
    Choice("rules.hit_soft_17", "On soft 17 the dealer", ((False, "stands"), (True, "hits"))),
    Choice(
        "rules.blackjack_payout",
        "A blackjack pays",
        ((1.5, "3 to 2"), (1.4, "7 to 5"), (1.2, "6 to 5"), (1.0, "1 to 1"), (2.0, "2 to 1")),
    ),
    Choice(
        "rules.surrender",
        "Surrender",
        (
            (SurrenderRule.NONE, "not offered"),
            (SurrenderRule.LATE, "late: half the bet back"),
            (SurrenderRule.EARLY, "early: before the peek"),
        ),
    ),
    Choice(
        "rules.double_rule",
        "Double down on",
        (
            (DoubleRule.ANY, "any first two cards"),
            (DoubleRule.NINE_TO_ELEVEN, "9, 10 or 11 only"),
            (DoubleRule.TEN_ELEVEN, "10 or 11 only"),
        ),
    ),
    Choice(
        "rules.max_split_hands",
        "Hands after splitting",
        ((1, "1: no splitting"), (2, "2: split once"), (3, "up to 3"), (4, "up to 4")),
    ),
    Switch("rules.double_after_split", "Doubling after a split is allowed"),
    Switch("rules.resplit_aces", "Aces may be split again"),
    Switch("rules.hit_split_aces", "Split aces may take more than one card"),
    Switch("rules.dealer_peeks", "The dealer checks for blackjack before you play"),
)

MONEY: tuple[Field, ...] = (
    Number("betting.bankroll", "Bankroll"),
    Number("betting.min_bet", "Smallest bet at the table"),
    Number("betting.max_bet", "Largest bet at the table"),
    Number("betting.bet_step", "Bets go up in steps of"),
    Number(
        "betting.kelly_fraction",
        "Bet this much of the Kelly stake",
        "%",
        share=True,
        note="The full Kelly stake grows a bankroll fastest and swings wildly. Half of it is much calmer.",
    ),
    Number("betting.max_bankroll_fraction", "Never bet more than", "% of the bankroll", share=True),
    Switch(
        "betting.can_sit_out",
        "I can sit out a round",
        note="Otherwise the smallest bet is suggested when the house has the edge.",
    ),
    Switch(
        "betting.advise_shuffle",
        "When I play alone, tell me to leave a bad shoe",
        note="Sitting out does not help where nobody else gets cards. A new shoe does.",
    ),
    Number("betting.shuffle_below", "Leave it when the true count is below"),
)

SCREEN: tuple[Field, ...] = (
    Number("vision.fps", "Look at the table", "times per second"),
    Number("vision.confirm_frames", "Count a card once it is seen", "times in a row", whole=True),
    Number("vision.ask_below", "Ask me about a card when less than", "% sure", share=True),
    Switch(
        "learning.save_corrections",
        "Keep my answers to improve card recognition",
        note="They stay on this computer.",
    ),
)


def hotkey_note(platform: str) -> str:
    """How the hotkeys are pressed while another program has the keyboard."""
    both = "Control + Option" if platform == "darwin" else "Ctrl + Alt"
    note = f"With {both} added: {both} + 5 enters a five. The app only listens, it never presses a key."
    if platform.startswith("linux"):
        note += " F1 to F6 are left out, because on Linux they switch to a text console."
    elif platform == "win32":
        note += " Only the left Alt key counts."
    return note


APP: tuple[Field, ...] = (
    Choice(
        "ui.start_mode",
        "Start with",
        ((Mode.MANUAL, "entering cards by hand"), (Mode.SCREEN, "watching the screen")),
    ),
    Number("ui.opacity", "Panel and pad are", "% opaque", share=True),
    Switch(
        "ui.auto_target",
        "The pad moves on by itself while the first cards are dealt",
        note="Your card, the dealer's, your second; after the dealer's last card, a new round.",
    ),
    Switch(
        "ui.test_me",
        "Test me: ask for my move before showing the best one",
        note="The log then keeps what you said, not what you did after seeing the answer.",
    ),
    Switch(
        "ui.global_hotkeys",
        "Hotkeys also work while the simulator has the keyboard",
        note=hotkey_note(sys.platform),
    ),
    Switch(
        "learning.log_decisions",
        "Log my decisions and what they cost",
        note="The log stays on this computer.",
    ),
)

TABS: tuple[tuple[str, tuple[Field, ...]], ...] = (
    ("Table rules", RULES),
    ("Money", MONEY),
    ("Screen", SCREEN),
    ("App", APP),
)


# -- Numbers as people type them --


def parse_number(text: str) -> float:
    """1500, "1,500", "1 500", "1.5" and "1,5". Raises ValueError with a message for the user."""
    plain = re.sub(r"[\s'’%]", "", text)
    if not re.fullmatch(r"[+-]?(\d[\d.,]*|[.,]\d+)", plain):
        raise ValueError("Enter a number." if plain else "This cannot be empty.")
    if "," in plain and "." in plain:  # whichever comes last is the decimal mark
        thousands = "," if plain.rindex(".") > plain.rindex(",") else "."
        plain = plain.replace(thousands, "")
    elif re.fullmatch(r"[+-]?[1-9]\d{0,2}(,\d{3})+", plain):
        plain = plain.replace(",", "")
    try:
        return float(plain.replace(",", "."))
    except ValueError:
        raise ValueError("Enter a number.") from None


def format_number(value: float) -> str:
    text = f"{value:,.4f}".rstrip("0").rstrip(".")
    return text or "0"


# -- One line of the dialog --


class _Tick(QCheckBox):
    """A check box that can be seen on the dark ground: an outline when off, paper with a tick when on."""

    _BOX, _GAP = 16, 10

    def __init__(self, text: str, parent: QWidget) -> None:
        super().__init__(text, parent)
        self.setFont(theme.font(14))

    def sizeHint(self) -> QSize:
        return QSize(self._BOX + self._GAP + self.fontMetrics().horizontalAdvance(self.text()) + 8, 26)

    def hitButton(self, spot: QPoint) -> bool:
        return self.rect().contains(spot)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(1, (self.height() - self._BOX) / 2, self._BOX, self._BOX)
        painter.setPen(QPen(theme.color(theme.CHALK if self.underMouse() else theme.DUST), 1.5))
        painter.setBrush(theme.color(theme.PAPER if self.isChecked() else theme.CUSHION))
        painter.drawRoundedRect(box.adjusted(0.75, 0.75, -0.75, -0.75), 3, 3)
        if self.isChecked():
            tick = [QPointF(4.2, 8.4), QPointF(7, 11.2), QPointF(12, 5.2)]
            painter.setPen(QPen(theme.color(theme.INK), 2))
            painter.drawPolyline([box.topLeft() + corner for corner in tick])
        painter.setPen(theme.color(theme.CHALK))
        painter.setFont(self.font())
        text = QRectF(self._BOX + self._GAP, 0, self.width(), self.height())
        painter.drawText(text, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(theme.color(theme.CHALK), 1))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)


class _Pick(QComboBox):
    """A list to choose from. The style sheet takes the arrow away, so it is drawn here."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedWidth(184)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Scrolling past must not change the number of decks."""
        event.ignore()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(theme.color(theme.DUST), 1.6))
        painter.translate(self.width() - 15, self.height() / 2)
        painter.drawPolyline([QPointF(-4, -2), QPointF(0, 2), QPointF(4, -2)])


class _Row:
    """A field with its label, its editor and room for a message."""

    def __init__(self, field: Field, value: Any, parent: QWidget) -> None:
        self.field = field
        self.section, self.name = field.key.split(".")
        self._value = value
        self.message = _label("", parent, "message")
        self.message.hide()
        self.editor: QLineEdit | QComboBox | QCheckBox
        if isinstance(field, Number):
            self._shown = format_number(100 * value if field.share else value)
            self.editor = QLineEdit(self._shown, parent)
            self.editor.setFixedWidth(84)
            self.changed = self.editor.textEdited
            self.settled = self.editor.editingFinished
        elif isinstance(field, Choice):
            self.editor = _Pick(parent)
            known = {option for option, _ in field.options}
            for option, text in (
                *field.options,
                *(() if value in known else ((value, format_number(value)),)),
            ):
                self.editor.addItem(text, option)
            self._options = [*(o for o, _ in field.options), *(() if value in known else (value,))]
            self.editor.setCurrentIndex(self._options.index(value))
            self.changed = self.settled = self.editor.currentIndexChanged
        else:
            self.editor = _Tick(field.label, parent)
            self.editor.setChecked(value)
            self.changed = self.settled = self.editor.toggled
        self.editor.setAccessibleName(field.label)
        self.editor.setFont(theme.font(14))

    def fill(self, value: Any) -> None:
        """Put a value in the editor, as if it had been chosen there."""
        match self.field:
            case Choice():
                self.editor.setCurrentIndex(self._options.index(value))
            case Switch():
                self.editor.setChecked(value)
            case Number(share=share):
                self.editor.setText(format_number(100 * value if share else value))

    def read(self) -> Any:
        """The value in the editor. Raises ValueError with a message if it is not one."""
        match self.field:
            case Choice():
                return self._options[self.editor.currentIndex()]
            case Switch():
                return self.editor.isChecked()
            case Number(share=share, whole=whole):
                if self.editor.text() == self._shown:
                    return self._value  # untouched, so exactly what it was
                number = parse_number(self.editor.text())
                if whole:
                    if number != int(number):
                        raise ValueError("Enter a whole number.")
                    return int(number)
                return number / 100 if share else number

    def explain(self, refusal: ValueError) -> str:
        """The message of the dataclass, in the unit of the field: "0.5" is "50%" here."""
        text = str(refusal)
        if isinstance(self.field, Number) and self.field.share:
            text = re.sub(r"\d+(\.\d+)?", lambda m: f"{format_number(100 * float(m[0]))}%", text)
        return f"{text[:1].upper()}{text[1:].rstrip('.')}."

    def show_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self.editor.setAccessibleDescription(text)

    def tidy(self) -> None:
        """Show a typed number the way it was understood."""
        if isinstance(self.field, Number) and self.message.isHidden() and self.editor.text() != self._shown:
            self.editor.setText(format_number(parse_number(self.editor.text())))


def _label(text: str, parent: QWidget, kind: str = "", *, size: int = 14) -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName(kind)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setIndent(0)
    label.setFont(theme.font(size))
    return label


class SettingsDialog(QDialog):
    """Edit a copy of the settings. Nothing changes until Save."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Blackjack Coach settings")
        # The panel and the pad are always on top. A dialog behind them would be out of reach.
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.setStyleSheet(_STYLE)
        self._config = config
        self._result: AppConfig | None = None
        self._answered = False
        self.rows: dict[str, _Row] = {}

        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setFont(theme.font(14, theme.MEDIUM))
        for name, fields in TABS:
            self.tabs.addTab(self._page(fields), name)
        self.save = QPushButton("Save", self, default=True)
        self.save.setObjectName("save")
        self.cancel = QPushButton("Cancel", self, autoDefault=False)
        self.trainer = QPushButton("blackjacktrainer.fyi's table", self, autoDefault=False)
        self.trainer.setToolTip(
            "Fill in 6 decks, dealer hits soft 17, double after split, late surrender, 3 to 2, "
            "bets from 10 to 1,000. Nothing is kept until you press Save."
        )
        for button in (self.trainer, self.save, self.cancel):
            button.setFont(theme.font(14, theme.MEDIUM))
        self.save.clicked.connect(self.accept)
        self.cancel.clicked.connect(self.reject)
        self.trainer.clicked.connect(self._fill_in_the_trainers_table)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(18, 10, 18, 16)
        buttons.addWidget(self.trainer)
        buttons.addStretch()
        buttons.addWidget(self.cancel)
        buttons.addWidget(self.save)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.addWidget(self.tabs)
        layout.addLayout(buttons)
        self.resize(480, 560)

    def result_config(self) -> AppConfig | None:
        """The new settings, or None if the user cancelled. Opens the dialog if that has not happened yet."""
        if not self._answered:
            self.exec()
        return self._result

    # .. building ..

    def _page(self, fields: Sequence[Field]) -> QScrollArea:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(18, 14, 18, 14)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        line = 0
        for field in fields:
            row = self.rows[field.key] = self._row(field, page)
            if isinstance(field, Switch):
                grid.addWidget(row.editor, line, 0, 1, 2)
            else:
                label = _label(field.label, page)
                label.setBuddy(row.editor)
                grid.addWidget(label, line, 0)
                grid.addLayout(self._beside(row, page), line, 1)
            grid.addWidget(row.message, line + 1, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
            if field.note:
                note = _label(field.note, page, "note", size=13)
                note.setWordWrap(True)
                grid.addWidget(note, line + 2, 0, 1, 2)
            line += 3
        grid.setRowStretch(line, 1)
        area = QScrollArea()
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidgetResizable(True)
        area.setWidget(page)
        return area

    def _row(self, field: Field, page: QWidget) -> _Row:
        section, name = field.key.split(".")
        row = _Row(field, getattr(getattr(self._config, section), name), page)
        row.settled.connect(lambda *_: self._check(row))
        row.changed.connect(lambda *_: self._recheck())
        return row

    @staticmethod
    def _beside(row: _Row, page: QWidget) -> QHBoxLayout:
        box = QHBoxLayout()
        box.setSpacing(8)
        box.addWidget(row.editor)
        if isinstance(row.field, Number) and row.field.unit:
            box.addWidget(_label(row.field.unit, page))
        box.addStretch()
        return box

    def _fill_in_the_trainers_table(self) -> None:
        chosen = for_blackjacktrainer(self.read()[0])
        for key, row in self.rows.items():
            if row.section == "rules" or key in ("betting.min_bet", "betting.max_bet"):
                row.fill(getattr(getattr(chosen, row.section), row.name))
        self._show(self.read()[1])

    # .. checking ..

    def read(self) -> tuple[AppConfig, dict[str, str]]:
        """The settings as far as they are valid, and a message for every field that is not."""
        config, problems = self._config, {}
        for section in dict.fromkeys(row.section for row in self.rows.values()):
            valid, waiting = getattr(config, section), {}
            for key, row in self.rows.items():
                if row.section == section:
                    try:
                        waiting[key] = row.read()
                    except ValueError as problem:
                        problems[key] = str(problem)
            # One value may only be possible together with another (a higher minimum needs a higher
            # maximum). So take over whatever is accepted, as often as that makes progress. What is left
            # over is to blame, and the refusal says why.
            progress = True
            while waiting and progress:
                progress = False
                for key, value in list(waiting.items()):
                    row = self.rows[key]
                    try:
                        valid = replace(valid, **{row.name: value})
                    except ValueError as refusal:
                        problems[key] = row.explain(refusal)
                    else:
                        del waiting[key]
                        problems.pop(key, None)
                        progress = True
            config = replace(config, **{section: valid})
        return config, problems

    def _check(self, row: _Row) -> None:
        self._show(self.read()[1])
        row.tidy()

    def _recheck(self) -> None:
        """While a message is showing, follow every key, so that it goes away as soon as it can."""
        if any(not row.message.isHidden() for row in self.rows.values()):
            self._show(self.read()[1])

    def _show(self, problems: dict[str, str]) -> None:
        for key, row in self.rows.items():
            row.show_message(problems.get(key, ""))
        for n, (name, fields) in enumerate(TABS):
            wrong = sum(field.key in problems for field in fields)
            self.tabs.setTabText(n, f"{name} ({wrong})" if wrong else name)

    def accept(self) -> None:
        """Save, unless a field needs attention first."""
        config, problems = self.read()
        self._show(problems)
        if not problems:
            self._result = config
            super().accept()
            return
        first = next(iter(key for key in self.rows if key in problems))
        self.tabs.setCurrentIndex(
            next(n for n, (_, fields) in enumerate(TABS) if first in {f.key for f in fields})
        )
        editor = self.rows[first].editor
        editor.setFocus()
        if isinstance(editor, QLineEdit):
            editor.selectAll()

    def done(self, result: int) -> None:
        self._answered = True
        super().done(result)


_STYLE = f"""
QDialog, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {theme.RAIL}; }}
QLabel {{ color: {theme.CHALK}; }}
QLabel#note {{ color: {theme.DUST}; margin: 0; padding: 0 0 8px 0; }}
QLabel#message {{ color: {theme.INK}; background: {theme.PAPER}; padding: 3px 8px; }}
QLineEdit, QComboBox {{
    color: {theme.CHALK}; background: {theme.CUSHION}; border: 1px solid {theme.SEAM};
    border-radius: 4px; padding: 3px 8px; min-height: 20px;
}}
QLineEdit:focus, QComboBox:focus {{ border: 1px solid {theme.CHALK}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{
    color: {theme.CHALK}; background: {theme.CUSHION}; border: 1px solid {theme.SEAM};
    selection-color: {theme.INK}; selection-background-color: {theme.PAPER}; outline: none;
}}
QScrollBar:vertical {{ background: {theme.RAIL}; width: 10px; margin: 0; border: none; }}
QScrollBar::handle:vertical {{ background: {theme.SEAM}; border-radius: 4px; min-height: 30px; margin: 1px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QPushButton {{
    color: {theme.CHALK}; background: {theme.CUSHION}; border: 1px solid {theme.CUSHION};
    border-radius: 4px; padding: 6px 18px;
}}
QPushButton:hover {{ background: {theme.CUSHION_LIT}; }}
QPushButton:focus {{ border: 1px solid {theme.CHALK}; }}
QPushButton#save {{ color: {theme.INK}; background: {theme.PAPER}; }}
QPushButton#save:hover {{ background: {theme.PAPER_SHADE}; }}
QTabBar::tab {{ color: {theme.DUST}; background: {theme.RAIL}; padding: 7px 14px; border: none; }}
QTabBar::tab:selected {{ color: {theme.CHALK}; border-bottom: 2px solid {theme.CHALK}; }}
QTabBar::tab:hover {{ color: {theme.CHALK}; }}
"""
