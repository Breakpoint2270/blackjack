"""The card of paper on which the panel asks something, the one that names a card you clicked, and the one
with which you add cards that were missed.

All of them take the place of the next-card odds inside the panel. Nothing pops up, nothing takes the
keyboard, and the advice above and the count below stay where they are. An unanswered question can simply be
ignored: the best guess is already counted.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPaintEvent, QPen, QPixmap, QResizeEvent
from PySide6.QtWidgets import QWidget

from ..interfaces import (
    FACE_LABELS,
    VALUE_LABELS,
    AddCard,
    AnswerRound,
    AnswerSameCard,
    AnswerShuffle,
    AppCommand,
    CardQuestion,
    CardView,
    CorrectCard,
    CountCard,
    LeaveTotal,
    Question,
    RoundQuestion,
    SameCardQuestion,
    ShuffleQuestion,
    TotalQuestion,
    UserCommand,
    Zone,
)
from . import theme, wording
from .parts import CENTER, RIGHT, HintPlace, Key, Looks, Text

LEFT_EDGE = 14
WIDTH = 272
NOT_A_CARD = "Not a card"
REMOVE = "Remove"
LEAVE_IT = "Leave it"
#: Where a card can turn up that was also added by hand, in the words of the question about it.
_TO_WHOM = {Zone.PLAYER: "to your cards", Zone.DEALER: "for the dealer", Zone.OTHER: "for the others"}
#: The least height in which a question fits.
MIN_HEIGHT = 124
#: The room for what has been added.
_NOTE_WIDTH = 128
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


#: The questions that are answered with yes or no.
_YES_OR_NO = (ShuffleQuestion, RoundQuestion, SameCardQuestion, TotalQuestion)


class QuestionCard(_Paper):
    """Asks what a card is, whether the shoe was shuffled, whether the round is still the same, whether a card on the
    screen is one that was added by hand, or what is wrong with a hand for which the table prints another total."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._question: Question | None = None
        self._small = False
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

    def ask(self, question: Question | None, waiting: int, *, small: bool = False) -> None:
        """Show ``question``; ``waiting`` more are queued behind it. The ``small`` panel has no cards to click."""
        self.waiting.setText(f"{waiting} more to ask" if waiting else "")
        if (question, small) == (self._question, self._small):
            return
        self._question, self._small = question, small
        self._ready_at = time.monotonic() + SETTLE
        about_card = isinstance(question, CardQuestion)
        for widget in (*self.guesses, *self.others, self.not_a_card):
            widget.setVisible(about_card)
        for widget in (self.reason, self.yes, self.no):
            widget.setVisible(isinstance(question, _YES_OR_NO))
        if isinstance(question, CardQuestion):
            self._ask_about_card(question)
        elif isinstance(question, ShuffleQuestion):
            self._ask_yes_or_no("Was the shoe shuffled?", question.reason, "Yes, shuffled", "No")
        elif isinstance(question, RoundQuestion):
            self._ask_yes_or_no("Is it still the same round?", question.reason, "Yes, the same", "No, new")
        elif isinstance(question, SameCardQuestion):
            # Several hands lie among the others, so there it is more likely another player's card.
            counted = "Both count until you say so." if question.zone is Zone.OTHER else "It is counted once."
            reason = (
                f"You added {wording.a_card(question.label)} {_TO_WHOM[question.zone]}, and now the screen shows "
                f"one there. {counted}"
            )
            self._ask_yes_or_no("The card you added?", reason, "Yes, the same", "No, another")
        elif isinstance(question, TotalQuestion):
            ask = wording.about_total(question, small=small)
            self._ask_yes_or_no(ask.title, ask.reason, ask.yes, LEAVE_IT)
            self.yes.setVisible(bool(ask.yes))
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
        elif isinstance(self._question, SameCardQuestion):
            self._answer(AnswerSameCard(self._question.card_id, yes))
        elif isinstance(self._question, TotalQuestion):
            leave = LeaveTotal(self._question.cards[0].card_id)
            self._answer((self._question.fix or AppCommand.COMPACT) if yes else leave)

    def _answer(self, command: UserCommand | AppCommand) -> None:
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
        if isinstance(self._question, _YES_OR_NO):
            tall = min(52, 30 + (self.height() - MIN_HEIGHT) // 3)
            self.reason.put(LEFT_EDGE, 44, WIDTH, lines=max(2, (bottom - tall - 32) // 17))
            self.yes.setGeometry(LEFT_EDGE, bottom - tall, 176, tall)
            alone = self.yes.isHidden()
            self.no.setGeometry(LEFT_EDGE + (0 if alone else 182), bottom - tall, 176 if alone else 90, tall)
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
        self.keep = Key(self, LEAVE_IT, look=Looks.ON_PAPER)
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
        remove, name = (REMOVE, REMOVE) if card.typed else ("Not a\ncard", NOT_A_CARD)
        self.not_a_card.setText(remove)
        self.not_a_card.setAccessibleName(name)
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


class AddPicker(_Paper):
    """Adds cards that were missed, one tap each. It stays open until "Done".

    The cards go to one place: whose row the + was in, or another one chosen here. "Off table" is for a card
    that has been seen but belongs to nobody any more; it only counts against the shoe.
    """

    closed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        #: The round the cards belong to, if it is over. None: the present one.
        self.round: int | None = None
        #: Where the cards go: a zone and, after a split, which of my hands. No zone: off the table.
        self.zone: Zone | None = Zone.PLAYER
        self.hand: int | None = None
        self._hands = 1
        self._fresh = False  # nothing lies on the table yet, and a round has just ended
        self._floor = 0  # typed cards have falling ids: those below this were added with this picker
        self._newest: int | None = None
        self.hand_keys = [
            Key(self, str(n + 1), look=Looks.ON_PAPER, name=f"Destination: Hand {n + 1}") for n in range(4)
        ]
        self.you = Key(self, "You", look=Looks.ON_PAPER, name="Destination: You")
        self.dealer = Key(self, "Dealer", look=Looks.ON_PAPER, name="Destination: Dealer")
        self.others = Key(self, "Others", look=Looks.ON_PAPER, name="Destination: Others")
        self.off_table = Key(self, "Off table", size=12, look=Looks.ON_PAPER, name="Destination: Off table")
        self.off_table.setToolTip("A card that has left the table without having been entered")
        for n, key in enumerate(self.hand_keys):
            key.clicked.connect(lambda _=False, n=n: self._go_to(Zone.PLAYER, n))
        self.you.clicked.connect(lambda: self._go_to(Zone.PLAYER, None))
        self.dealer.clicked.connect(lambda: self._go_to(Zone.DEALER, None))
        self.others.clicked.connect(lambda: self._go_to(Zone.OTHER, None))
        self.off_table.clicked.connect(lambda: self._go_to(None, None))
        self.ranks = [
            Key(self, label, size=18, weight=theme.STRONG, look=Looks.ON_PAPER) for label in VALUE_LABELS
        ]
        for value, key in enumerate(self.ranks, start=1):
            key.clicked.connect(lambda _=False, value=value: self.add(value))
            key.setToolTip("Add a 10, J, Q or K" if value == 10 else f"Add {key.text()}")
        self.note = Text(self, 13, ink=theme.INK)
        self.take_back = Key(self, "Take back", look=Looks.ON_PAPER)
        self.take_back.clicked.connect(self._take_back)
        self.done = Key(self, "Done", look=Looks.ON_PAPER_STRONG)
        self.done.clicked.connect(self.closed)

    def start(self, zone: Zone, hand: int | None, *, round: int | None, added: Sequence[CardView]) -> None:
        """A new choice of where. ``added`` are the cards typed so far, so that the new ones can be told."""
        self.zone, self.hand, self.round = zone, hand, round
        self._floor = min((card.card_id for card in added), default=0)

    def show_state(self, hands: int, active: int, added: Sequence[CardView], *, fresh: bool = False) -> None:
        """``hands`` of mine are on the table (of the round in question), ``active`` is the one being played.
        ``fresh``: the table is clear after a round, so what is added now begins a new one.
        """
        self._hands, self._fresh = hands, fresh
        if self.zone is Zone.PLAYER:
            if hands < 2:
                self.hand = None
            elif self.hand is None or self.hand >= hands:
                self.hand = min(active, hands - 1)
        new = sorted((c for c in added if c.card_id < self._floor), key=lambda c: -c.card_id)
        self._newest = new[-1].card_id if new else None
        self._say([card.label for card in new])
        self._show_places()
        self._arrange()

    def add(self, value: int) -> None:
        if self.zone is None:
            self.command.emit(CountCard(value))
        else:
            self.command.emit(AddCard(value, self.zone, self.hand, self.round))

    def _go_to(self, zone: Zone | None, hand: int | None) -> None:
        self.zone, self.hand = zone, hand
        self._show_places()
        self._arrange()

    def _take_back(self) -> None:
        if self._newest is not None:
            self.command.emit(CorrectCard(self._newest, None))

    def _say(self, labels: list[str]) -> None:
        self.take_back.setVisible(bool(labels))
        if not labels:
            self.note.set_ink(theme.INK_SOFT)
            self.note.setText("Tap each card")
            return
        self.note.set_ink(theme.INK)
        metrics, shown = self.note.fontMetrics(), labels
        text = f"Added: {', '.join(shown)}"
        while len(shown) > 1 and metrics.horizontalAdvance(text) > _NOTE_WIDTH - 2:
            shown = shown[1:]  # the newest cards matter
            text = f"Added: \u2026, {', '.join(shown)}"
        self.note.setText(text)

    def _show_places(self) -> None:
        split = self._hands > 1
        self.you.setVisible(not split)
        for n, key in enumerate(self.hand_keys):
            key.setVisible(split and n < self._hands)
        self.off_table.setVisible(self.round is None)  # a round that is over has nothing off the table
        chosen = {
            (Zone.PLAYER, None): self.you,
            (Zone.DEALER, None): self.dealer,
            (Zone.OTHER, None): self.others,
            (None, None): self.off_table,
        }.get((self.zone, self.hand))
        if chosen is None and self.hand is not None:
            chosen = self.hand_keys[self.hand]
        for key in (*self.hand_keys, self.you, self.dealer, self.others, self.off_table):
            key.set_look(Looks.ON_PAPER_STRONG if key is chosen else Looks.ON_PAPER)
        match self.zone:
            case Zone.PLAYER:
                where = "your hand" if self.hand is None else f"hand {self.hand + 1}"
            case Zone.DEALER:
                where = "the dealer"
            case Zone.OTHER:
                where = "the others"
            case None:
                self.title.setText("Count a card off the table")
                return
        new = ", new round" if self._fresh else ""
        self.title.setText(f"Add to {where}{new}")

    # .. looks ..

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._arrange()

    def _arrange(self) -> None:
        """Keys as large as the room allows. Where there is very little, the title goes first: the lit
        place says where the cards go."""
        titled = self.height() >= MIN_HEIGHT
        self.title.setVisible(titled)
        self.title.put(LEFT_EDGE, 18, WIDTH)
        top = 24 if titled else 4

        shown = [k for k in (*self.hand_keys, self.you) if not k.isHidden()]
        wide = [k for k in (self.dealer, self.others, self.off_table) if not k.isHidden()]
        narrow = 23 if self._hands > 1 else 0
        if narrow:
            x = LEFT_EDGE
            for key in shown:
                key.setGeometry(x, top, narrow, 22)
                x += narrow + 2
        else:
            x, wide = LEFT_EDGE, [*shown, *wide]
        room = LEFT_EDGE + WIDTH - x - 2 * (len(wide) - 1)
        for n, key in enumerate(wide):
            left = x + n * 2 + n * room // len(wide)
            key.setGeometry(left, top, (n + 1) * room // len(wide) - n * room // len(wide), 22)

        ranks_top, note_top = top + 26, self.height() - 23
        tall = min(48, max(18, (note_top - 3 - ranks_top - 2) // 2))
        for n, key in enumerate(self.ranks):
            row, column = divmod(n, 5)
            key.setGeometry(LEFT_EDGE + column * 55, ranks_top + row * (tall + 2), 52, tall)

        self.note.put(LEFT_EDGE, note_top + 15, _NOTE_WIDTH)
        self.take_back.setGeometry(LEFT_EDGE + _NOTE_WIDTH + 4, note_top, 78, 20)
        self.done.setGeometry(LEFT_EDGE + WIDTH - 60, note_top, 60, 20)


def _pixmap(picture: np.ndarray | None) -> QPixmap | None:
    if picture is None or picture.size == 0:
        return None
    pixels = np.ascontiguousarray(picture)
    high, wide = pixels.shape[:2]
    image = QImage(pixels.data, wide, high, 3 * wide, QImage.Format.Format_BGR888)
    return QPixmap.fromImage(image)  # copies, so the array may go
