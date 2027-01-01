"""The review of the mistakes: what cost most, and the same hands once more.

There are two pages. The first has the totals, the kinds of mistakes that cost most in all, and the single ones that
cost most. The second asks for such a hand again, with the same words and keys as "Test me" on the panel, and then
shows what every move was worth.

What the answers are judged by is what the log says: the values of the moves for the cards that were left at that time.
Nothing that is answered here is written down.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtGui import QKeySequence, QPainter, QPaintEvent, QShortcut
from PySide6.QtWidgets import QWidget

from ..interfaces import (
    Action,
    DecisionRecord,
    ForgetDecisions,
    Guess,
    Habit,
    Review,
    ReviewState,
    value_label,
)
from . import review_words as words
from . import theme
from .parts import RIGHT, Cards, Icon, IconButton, Key, Looks, Text
from .sections import LEFT_EDGE, RIGHT_EDGE, Band, OptionList
from .sections import WIDTH as ROOM
from .windows import ToolWindow

WIDTH, HEIGHT = 300, 560
_HEADER = 34


@dataclass(frozen=True, slots=True)
class Question:
    """A hand from the log, to be played once more."""

    record: DecisionRecord
    times: int = 1  # that this mistake was made


class ReviewWindow(ToolWindow):
    """Shows a ``ReviewState``. Whether of all sessions, and the practice, is its own affair."""

    command = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Review my mistakes", parent)
        self.setFixedSize(WIDTH, HEIGHT)
        self.state = ReviewState()
        self._whole = True  # all sessions

        self.this = Key(self, "This session")
        self.all = Key(self, "All sessions")
        for choice, whole, x in ((self.this, False, LEFT_EDGE - 6), (self.all, True, LEFT_EDGE + 82)):
            choice.setGeometry(x, 6, 86, 22)
            choice.setCheckable(True)
            choice.clicked.connect(lambda _=False, whole=whole: self.look(whole=whole))
        self.back = Key(self, "Back", name="Leave the practice")
        self.back.setGeometry(LEFT_EDGE - 6, 6, 50, 22)
        self.back.clicked.connect(self._to_the_lists)
        self.progress = Text(self, 13, ink=theme.DUST)
        self.progress.put(LEFT_EDGE + 54, 22, 150)
        self.close_button = IconButton(self, Icon.CLOSE, "Close (Ctrl+W)")
        self.close_button.setGeometry(RIGHT_EDGE - 20, 4, 26, 26)
        self.close_button.clicked.connect(self.close)

        self.mistakes = Mistakes(self)
        self.practice = Practice(self)
        for page in (self.mistakes, self.practice):
            page.setGeometry(0, _HEADER, WIDTH, HEIGHT - _HEADER)
        self.mistakes.wanted.connect(self.begin)
        self.practice.asking.connect(self.progress.setText)
        self.practice.finished.connect(self._finish)
        self.practice.command.connect(self.command)
        QShortcut(QKeySequence("Escape"), self).activated.connect(self._escape)
        self._to_the_lists()
        self.render(self.state)

    def render(self, state: ReviewState) -> None:
        """Show ``state``. A practice goes on undisturbed, with the hands that it began with.

        The part of ``QWidget.render`` that paints elsewhere is not needed here.
        """
        self.state = state
        self.this.setChecked(not self._whole)
        self.all.setChecked(self._whole)
        self.mistakes.show_state(state, whole=self._whole)

    def look(self, *, whole: bool) -> None:
        """At the mistakes of all sessions, or of this one alone."""
        self._whole = whole
        self.render(self.state)

    def begin(self, questions: Sequence[Question]) -> None:
        """Ask for these hands, one after the other."""
        self._turn_to(self.practice)
        self.practice.begin(questions)

    def _finish(self, score: str) -> None:
        self._to_the_lists()
        self.mistakes.score.setText(score)

    def _to_the_lists(self) -> None:
        self.mistakes.score.setText("")
        self._turn_to(self.mistakes)

    def _turn_to(self, page: QWidget) -> None:
        practising = page is self.practice
        self.setFocus()  # the key that was pressed may be on the other page
        for part in (self.practice, self.back, self.progress):
            part.setVisible(practising)
        for part in (self.mistakes, self.this, self.all):
            part.setVisible(not practising)

    def _escape(self) -> None:
        if self.practice.isVisibleTo(self):
            self._to_the_lists()
        else:
            self.close()


class Mistakes(QWidget):
    """The first page: the totals, and what has cost most."""

    #: The hands to be played once more.
    wanted = Signal(object)

    ROWS = 5
    _SUMMARY = 66

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._review: Review | None = None
        self.share = Text(self, 34, weight=theme.STRONG)
        self.moves = Text(self, 12, ink=theme.DUST)
        self.lost = Text(self, 34, weight=theme.STRONG, align=RIGHT)
        self._lost_name = Text(self, 12, ink=theme.DUST, align=RIGHT)
        self._lost_name.setText("bets given up")
        self.share.put(LEFT_EDGE, 36, 120)
        self.moves.put(LEFT_EDGE, 55, 180)
        self.lost.put(RIGHT_EDGE - 150, 36, 150)
        self._lost_name.put(RIGHT_EDGE - 80, 55, 80)

        self.note = Text(self, 14, lines=4)
        self.note.put(LEFT_EDGE, self._SUMMARY + 26, ROOM)
        self._titles = []
        self.habits = self._list("Costliest habits", self._SUMMARY)
        self.worst = self._list("Costliest hands", self._SUMMARY + 28 + self.ROWS * Row.HEIGHT)
        self.practise = Key(self, "")
        self.practise.clicked.connect(self._practise)
        self.score = Text(self, 12, ink=theme.DUST, align=RIGHT)
        self.score.put(RIGHT_EDGE - 112, 507, 112)

    def _list(self, name: str, y: int) -> list[Row]:
        title, unit = Text(self, 14, weight=theme.STRONG), Text(self, 12, ink=theme.DUST, align=RIGHT)
        title.setText(name)
        unit.setText("cost in bets")
        title.put(LEFT_EDGE, y + 20, 120)
        unit.put(Row.NUMBERS_END - 80, y + 20, 80)
        self._titles += [title, unit]
        rows = [Row(self) for _ in range(self.ROWS)]
        for n, row in enumerate(rows):
            row.setGeometry(0, y + 27 + n * Row.HEIGHT, WIDTH, Row.HEIGHT)
            row.wanted.connect(lambda question: self.wanted.emit((question,)))
        return rows

    def show_state(self, state: ReviewState, *, whole: bool) -> None:
        review = state.everything if whole else state.session
        if review != self._review:
            self.score.setText("")  # it was about other hands
        self._review = review
        self.share.setText(words.share(review))
        self.moves.setText(words.moves(review))
        self.lost.setText(words.given_up(review))
        self.note.setText(words.nothing_here(review, logging=state.logging, unreadable=state.unreadable))
        habits, hands = (review.habits, review.worst) if review else ((), ())
        for n, row in enumerate(self.habits):
            row.setVisible(n < len(habits))
            if n < len(habits):
                row.show_habit(habits[n])
        for n, row in enumerate(self.worst):
            row.setVisible(n < len(hands))
            if n < len(hands):
                row.show_hand(hands[n])
        questions = self._questions()
        for part in (*self._titles, self.practise):
            part.setVisible(bool(questions))
        self.practise.setText(words.practise(len(questions)))
        self.practise.setAccessibleName(self.practise.text())
        self.practise.setGeometry(LEFT_EDGE, 488, round(self.practise.label_width()) + 24, 28)

    def _questions(self) -> list[Question]:
        """Every hand of both lists, once."""
        if self._review is None:
            return []
        found = [Question(habit.example, habit.times) for habit in self._review.habits]
        for record in self._review.worst:
            if all(record != question.record for question in found):
                found.append(Question(record))
        return found

    def _practise(self) -> None:
        questions = self._questions()
        self.wanted.emit(tuple(random.sample(questions, len(questions))))

    def paintEvent(self, event: QPaintEvent) -> None:
        QPainter(self).fillRect(0, 0, self.width(), self._SUMMARY, theme.color(theme.CUSHION))


class Row(QWidget):
    """One mistake: the hand, what was done instead of what, what it cost, and a key to try the hand again."""

    HEIGHT = 36
    #: Where the column with the numbers ends.
    NUMBERS_END = RIGHT_EDGE - 56
    _NUMBERS = 58
    _ROOM = NUMBERS_END - _NUMBERS - LEFT_EDGE

    wanted = Signal(object)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._question: Question | None = None
        self.name = Text(self, 14, weight=theme.MEDIUM)
        self.name.put(LEFT_EDGE, 15, self._ROOM)
        self.cards, self.dealer = Cards(self, (16, 19)), Cards(self, (16, 19))
        self._against = Text(self, 12, ink=theme.DUST)
        self._against.setText("against")
        self.swap = tuple(Text(self, 12) for _ in range(3))
        self.cost = Text(self, 14, weight=theme.STRONG, align=RIGHT)
        self.cost.put(self.NUMBERS_END - self._NUMBERS, 15, self._NUMBERS)
        self.note = Text(self, 12, ink=theme.DUST, align=RIGHT)
        self.note.put(self.NUMBERS_END - self._NUMBERS, 31, self._NUMBERS)
        self.retry = Key(self, "Try it", size=12)
        self.retry.setGeometry(RIGHT_EDGE - 46, 6, 46, 24)
        self.retry.clicked.connect(lambda: self.wanted.emit(self._question))

    def show_habit(self, habit: Habit) -> None:
        name = words.name(habit)
        self.name.setText(name)
        self._show(Question(habit.example, habit.times), name, habit.ev_lost, words.often(habit.times))

    def show_hand(self, record: DecisionRecord) -> None:
        mine, up = [value_label(c) for c in record.cards], value_label(record.dealer_up)
        against = self._against.fontMetrics().horizontalAdvance("against")
        x = self.cards.show_cards(mine, LEFT_EDGE, 1, self._ROOM - against - 28)
        self._against.put(x + 6, 15, against + 1)
        self.dealer.show_cards((up,), x + against + 12, 1, 16)
        self._show(Question(record), f"{', '.join(mine)} against {up}", record.ev_loss, words.day(record.t))

    def _show(self, question: Question, name: str, cost: float, note: str) -> None:
        single = name != self.name.text()
        self._question = question
        self.name.setVisible(not single)
        for part in (self.cards, self._against, self.dealer):
            part.setVisible(single)
        self.retry.setAccessibleName(f"Try it: {name}")
        self.cost.setText(words.cost(cost))
        self.note.setText(note)
        record, x = question.record, LEFT_EDGE
        said = words.swap(record.chosen, record.best)
        inks = theme.MOVE_COLORS.get(record.chosen), theme.DUST, theme.MOVE_COLORS.get(record.best)
        for text, ink, piece in zip(self.swap, inks, said, strict=True):
            text.setText(piece)
            text.set_ink(ink if ink and said[1] else theme.CHALK)
            wide = text.fontMetrics().horizontalAdvance(piece)
            text.put(x, 31, wide + 1)
            x += wide + 3


class Practice(QWidget):
    """The second page: asks for hands of the log once more. What was wrong comes again at the end."""

    command = Signal(object)
    #: Which hand it is at, in words.
    asking = Signal(str)
    #: How many were right, in words.
    finished = Signal(str)

    _CARD = (38, 50)
    _CARDS_X = 62
    _OPTIONS = 252

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.question: Question | None = None
        self._guess: Guess | None = None
        self._left: list[Question] = []
        self._asked: list[Question] = []  # those that had their turn
        self._first_tries: list[bool] = []  # which of them were right at once
        self._hands = 0

        self.band = Band(self)
        self.band.setGeometry(0, 0, WIDTH, Band.HEIGHT)
        self._owners = []
        for owner, y in (("Dealer", 92), ("You", 148)):
            text = Text(self, 13, weight=theme.MEDIUM, ink=theme.DUST)
            text.setText(owner)
            text.put(LEFT_EDGE, y + 30, 46)
            self._owners.append(text)
        self.dealer, self.mine = Cards(self, self._CARD), Cards(self, self._CARD)
        self.around = Text(self, 12, ink=theme.DUST, lines=2)
        self.around.put(LEFT_EDGE, 218, ROOM)

        self.options = OptionList(self)
        self.options.setGeometry(0, self._OPTIONS, WIDTH, 140)
        self.options.command.connect(lambda said: self.answer(said.action))
        self._caption = Text(self, 12)
        self._caption.setText("Tap what you would do")
        self._caption.put(LEFT_EDGE, self._OPTIONS + 20, 200)
        self.yes = Key(self, "Take insurance", size=14)
        self.no = Key(self, "No insurance", size=14)
        for n, (key, move) in enumerate(((self.yes, Action.INSURANCE), (self.no, Action.STAND))):
            key.setGeometry(LEFT_EDGE + n * 138, self._OPTIONS + 28, 134, 24)
            key.clicked.connect(lambda _=False, move=move: self.answer(move))

        self.then = Text(self, 13, lines=3)
        self.misread = Key(self, "", size=12, look=Looks.QUIET)
        self.misread.clicked.connect(self.say_misread)
        self._sure = False  # that the cards were read wrong
        self.next = Key(self, "")
        self.next.clicked.connect(self.ask_next)

    def begin(self, questions: Sequence[Question]) -> None:
        self._left, self._hands = list(questions), len(questions)
        self._asked, self._first_tries = [], []
        self.ask_next()

    def ask_next(self) -> None:
        """Ask for the next hand, or say how it went if there is none."""
        if not self._left:
            self.question = None
            self.finished.emit(words.score(sum(self._first_tries), self._hands) if self._hands else "")
            return
        self.question = self._left.pop(0)
        self._guess, self._sure = None, False
        again = self.question in self._asked
        self.asking.emit("Once more" if again else words.place(len(self._asked) + 1, self._hands))
        self.setFocus()
        self._show()

    def answer(self, move: Action) -> None:
        """This is what the user would do. Only the first answer to a question counts."""
        if self._guess is not None or self.question is None:
            return
        self._guess = words.guess(self.question.record, move)
        if self.question not in self._asked:
            self._asked.append(self.question)
            self._first_tries.append(self._guess.right)
        if not self._guess.right and self._left:
            self._left.append(self.question)
        self._show()

    def say_misread(self) -> None:
        """Ask whether that is so, and the second time take the whole round out of the log."""
        assert self.question is not None
        if not self._sure:
            self._sure = True
            self._show()
            return
        gone = self.question.record
        place = self._asked.index(self.question)
        del self._asked[place], self._first_tries[place]

        def same_round(question: Question) -> bool:
            r = question.record
            return (r.t, r.shoe, r.round) == (gone.t, gone.shoe, gone.round)

        self._left = [question for question in self._left if not same_round(question)]
        self._hands = len(self._asked) + sum(question not in self._asked for question in self._left)
        self.command.emit(ForgetDecisions(gone.t, gone.shoe, gone.round))
        self.ask_next()

    def _show(self) -> None:
        question, guess = self.question, self._guess
        assert question is not None
        record = question.record
        insurance, answered = words.is_insurance(record), guess is not None
        self.band.show_call(words.ask(record) if guess is None else words.answer(record, guess))
        room = RIGHT_EDGE - self._CARDS_X
        self.dealer.show_cards((value_label(record.dealer_up),), self._CARDS_X, 92, room)
        self.mine.show_cards([value_label(c) for c in record.cards], self._CARDS_X, 148, room)
        self.around.setText(words.around(record))

        self.options.setVisible(not insurance)
        if not insurance:
            self.options.show_advice(
                record, pending=False, stale=False, source="", guidance="", ask=not answered
            )
        for part in (self._caption, self.yes, self.no):
            part.setVisible(insurance and not answered)

        for part in (self.then, self.misread, self.next):
            part.setVisible(answered)
        below = 0 if insurance else self.options.height_needed()
        self.then.put(LEFT_EDGE, self._OPTIONS + below + 18, ROOM)
        self.then.setText(words.MISREAD if self._sure else words.back_then(record, question.times))
        self.misread.setText("Take it out of the log" if self._sure else "Cards read wrong?")
        self.misread.setAccessibleName(
            "Take this round out of the log" if self._sure else self.misread.text()
        )
        self.next.setText("Next hand" if self._left else "Back to the list")
        self.next.setAccessibleName(self.next.text())
        y = self.height() - 40
        self.misread.setGeometry(LEFT_EDGE, y, round(self.misread.label_width()) + 20, 28)
        wide = round(self.next.label_width()) + 28
        self.next.setGeometry(RIGHT_EDGE - wide, y, wide, 28)
