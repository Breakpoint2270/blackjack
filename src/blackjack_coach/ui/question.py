"""The card of paper on which the panel asks something, and the one that names a card you clicked.

Both take the place of the next-card odds inside the panel. Nothing pops up, nothing takes the keyboard, and
the advice above and the count below stay where they are. An unanswered question can simply be ignored: the
best guess is already counted.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPaintEvent, QPen, QPixmap, QResizeEvent
from PySide6.QtWidgets import QWidget

from ..interfaces import (
    FACE_LABELS,
    AnswerRound,
    AnswerShuffle,
    CardQuestion,
    CardView,
    CorrectCard,
    RoundQuestion,
    ShuffleQuestion,
)
from . import theme
from .parts import CENTER, RIGHT, HintPlace, Key, Looks, Text

LEFT_EDGE = 14
WIDTH = 272
NOT_A_CARD = "Not a card"
#: The least height in which a question fits.
MIN_HEIGHT = 124
#: Clicks are ignored for this long after a question appears or is answered. The next question turns up
#: in the same place, and the second half of a double click must not answer it.
SETTLE = 0.35


class _Paper(QWidget):
    """A sheet of card stock across the full width of the panel."""

    command = Signal(object)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.title = Text(self, 16, weight=theme.STRONG, ink=theme.INK)

    def paintEvent(self, event: QPaintEvent) -> None:
        QPainter(self).fillRect(self.rect(), theme.color(theme.PAPER))


class _GuessKey(Key):
    """One of the best guesses: the rank large, how likely it is below."""

    def _paint_label(self, painter: QPainter, look) -> None:
        middle = self.height() / 2
        painter.setPen(theme.color(look.text))
        painter.setFont(theme.font(28, theme.STRONG))
        painter.drawText(QRectF(0, middle - 25, self.width(), 32), CENTER, self.text())
        painter.setPen(theme.color(look.hint))
        painter.setFont(theme.font(12, theme.MEDIUM))
        painter.drawText(QRectF(0, middle + 7, self.width(), 15), CENTER, self.hint)


class QuestionCard(_Paper):
    """Asks what a card is, whether the shoe was shuffled, or whether the round is still the same."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._question: CardQuestion | ShuffleQuestion | RoundQuestion | None = None
        self._picture: QPixmap | None = None
        self._ready_at = 0.0
        self.waiting = Text(self, 12, weight=theme.MEDIUM, ink=theme.INK_SOFT, align=RIGHT)
        self.guesses = [
            _GuessKey(self, "", size=28, weight=theme.STRONG, look=Looks.ON_PAPER, hint_place=HintPlace.BELOW)
            for _ in range(3)
        ]
        self.guesses[0].set_look(Looks.ON_PAPER_STRONG)
        self.others = [Key(self, "", size=15, weight=theme.STRONG, look=Looks.ON_PAPER) for _ in FACE_LABELS]
        self.not_a_card = Key(self, "Not a\ncard", look=Looks.ON_PAPER, name=NOT_A_CARD)
        for key in (*self.guesses, *self.others):
            key.clicked.connect(lambda _=False, key=key: self._name_card(key.text()))
        self.not_a_card.clicked.connect(lambda: self._name_card(None))
        self.reason = Text(self, 14, ink=theme.INK, lines=4)
        self.yes = Key(self, "", size=14, look=Looks.ON_PAPER_STRONG)
        self.no = Key(self, "", size=14, look=Looks.ON_PAPER)
        self.yes.clicked.connect(lambda: self._decide(True))
        self.no.clicked.connect(lambda: self._decide(False))

    def ask(self, question: CardQuestion | ShuffleQuestion | RoundQuestion | None, waiting: int) -> None:
        """Show ``question``; ``waiting`` more are queued behind it."""
        self.waiting.setText(f"{waiting} more to ask" if waiting else "")
        if question == self._question:
            return
        self._question = question
        self._ready_at = time.monotonic() + SETTLE
        about_card = isinstance(question, CardQuestion)
        for widget in (*self.guesses, *self.others, self.not_a_card):
            widget.setVisible(about_card)
        for widget in (self.reason, self.yes, self.no):
            widget.setVisible(isinstance(question, ShuffleQuestion | RoundQuestion))
        if isinstance(question, CardQuestion):
            self._ask_about_card(question)
        elif isinstance(question, ShuffleQuestion):
            self._ask_yes_or_no("Was the shoe shuffled?", question.reason, "Yes, shuffled", "No")
        elif isinstance(question, RoundQuestion):
            self._ask_yes_or_no("Is it still the same round?", question.reason, "Yes, the same", "No, new")
        self._arrange()
        self.update()

    def _ask_yes_or_no(self, title: str, reason: str, yes: str, no: str) -> None:
        self.title.setText(title)
        self.reason.setText(reason)
        for key, text in ((self.yes, yes), (self.no, no)):
            key.setText(text)
            key.setAccessibleName(text)

    def _ask_about_card(self, question: CardQuestion) -> None:
        self.title.setText("Which card is this?")
        self._picture = _pixmap(question.picture)
        likely = [(label, p) for label, p in question.candidates if label in FACE_LABELS][:3]
        if not likely:
            likely = [(question.guess, None)]
        for key, guess in zip(self.guesses, [*likely, None, None], strict=False):
            key.setVisible(guess is not None)
            if guess is not None:
                label, p = guess
                key.setText(label)
                key.hint = "best guess" if p is None else f"{100 * p:.0f}%"
                key.setAccessibleName(f"{label}, {key.hint}")
                key.update()
        rest = [label for label in FACE_LABELS if label not in {label for label, _ in likely}]
        for n, key in enumerate(self.others):
            key.setVisible(n < len(rest))
            if n < len(rest):
                key.setText(rest[n])
                key.setAccessibleName(rest[n])

    def _name_card(self, label: str | None) -> None:
        if isinstance(self._question, CardQuestion):
            self._answer(CorrectCard(self._question.card_id, label))

    def _decide(self, yes: bool) -> None:
        if isinstance(self._question, ShuffleQuestion):
            self._answer(AnswerShuffle(yes))
        elif isinstance(self._question, RoundQuestion):
            self._answer(AnswerRound(yes))

    def _answer(self, command: CorrectCard | AnswerShuffle | AnswerRound) -> None:
        now = time.monotonic()
        if now >= self._ready_at:
            self._ready_at = now + SETTLE
            self.command.emit(command)

    # .. looks ..

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._arrange()

    def _arrange(self) -> None:
        """Use the room there is: the keys grow with the height."""
        self.title.put(LEFT_EDGE, 24, 180)
        self.waiting.put(LEFT_EDGE + 180, 24, WIDTH - 180)
        bottom = self.height() - 10
        if isinstance(self._question, ShuffleQuestion | RoundQuestion):
            tall = min(52, 30 + (self.height() - MIN_HEIGHT) // 3)
            self.reason.put(LEFT_EDGE, 44, WIDTH, lines=max(2, (bottom - tall - 32) // 17))
            self.yes.setGeometry(LEFT_EDGE, bottom - tall, 176, tall)
            self.no.setGeometry(LEFT_EDGE + 182, bottom - tall, 90, tall)
            return
        low = min(38, 26 + (self.height() - MIN_HEIGHT) // 5)
        tall = min(100, bottom - low - 6 - 34)
        self._picture_box = QRectF(LEFT_EDGE, 34, 46, tall)
        for n, key in enumerate((*self.guesses, self.not_a_card)):
            key.setGeometry(LEFT_EDGE + 52 + n * 56, 34, 52, tall)
        shown = [key for key in self.others if not key.isHidden()]
        if shown:
            pitch = (WIDTH + 3) / len(shown)
            for n, key in enumerate(shown):
                x = round(n * pitch)
                key.setGeometry(LEFT_EDGE + x, 34 + tall + 6, round((n + 1) * pitch) - x - 3, low)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if not isinstance(self._question, CardQuestion):
            return
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        box = self._picture_box
        if self._picture is None:
            painter.setPen(theme.color(theme.INK_SOFT))
            painter.setFont(theme.font(11))
            painter.drawText(
                box, CENTER | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap, "No picture"
            )
        else:
            size = self._picture.size().scaled(box.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, size.width(), size.height())
            target.moveCenter(box.center())
            painter.drawPixmap(target, self._picture, QRectF(self._picture.rect()))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(theme.color(theme.INK_SOFT), 1))
        painter.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))


class RankPicker(_Paper):
    """Names a card on the table that the user clicked."""

    closed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.card: CardView | None = None
        self.keep = Key(self, "Leave it", look=Looks.ON_PAPER)
        self.keep.clicked.connect(self.closed)
        self.ranks = [
            Key(self, label, size=18, weight=theme.STRONG, look=Looks.ON_PAPER) for label in FACE_LABELS
        ]
        for key in self.ranks:
            key.clicked.connect(lambda _=False, key=key: self._choose(key.text()))
        self.not_a_card = Key(self, "Not a\ncard", look=Looks.ON_PAPER, name=NOT_A_CARD)
        self.not_a_card.clicked.connect(lambda: self._choose(None))

    def open(self, card: CardView) -> None:
        self.card = card
        self.title.setText("Which card is this?" if card.unsure else f"Change this {card.label} to")
        for key in self.ranks:
            key.set_look(Looks.ON_PAPER_STRONG if key.text() == card.label else Looks.ON_PAPER)

    def _choose(self, label: str | None) -> None:
        if self.card is not None:
            self.command.emit(CorrectCard(self.card.card_id, label))
        self.closed.emit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self.title.put(LEFT_EDGE, 26, 190)
        self.keep.setGeometry(LEFT_EDGE + WIDTH - 66, 9, 66, 24)
        tall = min(66, (self.height() - 40 - 10 - 4) // 2)
        for n, key in enumerate((*self.ranks, self.not_a_card)):
            row, column = divmod(n, 7)
            key.setGeometry(LEFT_EDGE + column * 39, 40 + row * (tall + 4), 38, tall)


def _pixmap(picture: np.ndarray | None) -> QPixmap | None:
    if picture is None or picture.size == 0:
        return None
    pixels = np.ascontiguousarray(picture)
    high, wide = pixels.shape[:2]
    image = QImage(pixels.data, wide, high, 3 * wide, QImage.Format.Format_BGR888)
    return QPixmap.fromImage(image)  # copies, so the array may go
