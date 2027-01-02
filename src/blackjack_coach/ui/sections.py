"""The horizontal strips the side panel is made of, top to bottom.

Each strip is built once and then only updated. Everything is placed on a fixed grid (14 px margins, 272 px of
content), because the panel has a fixed width and a bundled typeface: nothing has to be negotiated at run
time, nothing jumps, and an update costs next to nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import ClassVar

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QFontMetricsF, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QWidget

from ..interfaces import (
    LABEL_TO_VALUE,
    VALUE_LABELS,
    Action,
    Advice,
    AnswerMove,
    AppCommand,
    CardView,
    DecisionRecord,
    HandView,
    Level,
    Mode,
    MoveView,
    PanelState,
    PickHand,
    RoundView,
    SayMove,
    Zone,
    hand_total,
)
from . import theme
from .parts import CENTER, RIGHT, AddChip, Button, CardChip, Icon, IconButton, Key, Looks, Text
from .wording import (
    DONE,
    MOVE_NAMES,
    UNKNOWN,
    AdviceMemory,
    Call,
    InsuranceLine,
    Tone,
    active_number,
    balance_text,
    bet_text,
    decisions_text,
    edge_text,
    hand_name,
    heat_text,
    last_text,
    options,
    percent,
    signed,
    stake_text,
)

LEFT_EDGE = 14
WIDTH = 272
RIGHT_EDGE = LEFT_EDGE + WIDTH

PLAY_MONEY_NOTE = "For your own play-money simulator only"
#: Who worked out the advice, in words for the user.
SOURCES = {"engine": "maths engine", "challenger": "trained model"}


class Header(QWidget):
    """Which mode the app is in, and the way to everything that is not about the current hand."""

    HEIGHT = 34
    command = Signal(object)
    _FOLD, _UNFOLD = "Small panel", "Full panel"

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.screen_mode = Key(self, "Screen", name="Watch the screen")
        self.manual_mode = Key(self, "Manual", name="Enter cards by hand")
        for key, mode, x in (
            (self.screen_mode, AppCommand.MODE_SCREEN, LEFT_EDGE - 6),
            (self.manual_mode, AppCommand.MODE_MANUAL, LEFT_EDGE + 50),
        ):
            key.setGeometry(x, 6, 54, 22)
            key.setCheckable(True)
            key.setToolTip(key.accessibleName())
            key.clicked.connect(lambda _=False, mode=mode: self.command.emit(mode))
        self.pause = IconButton(self, Icon.PAUSE, "Pause")
        self.pad = IconButton(self, Icon.PAD, "Show or hide the card pad")
        self.menu_button = IconButton(self, Icon.MENU, "More")
        self.fold = IconButton(self, Icon.FOLD, self._FOLD)
        self.close_button = IconButton(self, Icon.CLOSE, "Quit (Ctrl+W)")
        buttons = (self.pause, self.pad, self.menu_button, self.fold, self.close_button)
        for n, button in enumerate(buttons, -len(buttons)):
            button.setGeometry(RIGHT_EDGE + 6 + n * 28, 4, 26, 26)
        self.pause.clicked.connect(lambda: self.command.emit(AppCommand.TOGGLE_PAUSE))
        self.pad.clicked.connect(lambda: self.command.emit(AppCommand.SHOW_PAD))
        self.menu_button.clicked.connect(self._open_menu)
        self.fold.clicked.connect(lambda: self.command.emit(AppCommand.COMPACT))
        self.close_button.clicked.connect(lambda: self.window().close())
        self.menu = self._build_menu()

    def _build_menu(self) -> QMenu:
        menu = QMenu(self)
        modes = QActionGroup(menu)
        self._mode_actions = {}
        for mode, text, command in (
            (Mode.SCREEN, "Watch the screen", AppCommand.MODE_SCREEN),
            (Mode.MANUAL, "Enter cards by hand", AppCommand.MODE_MANUAL),
        ):
            action = self._add(menu, text, command)
            action.setCheckable(True)
            modes.addAction(action)
            self._mode_actions[mode] = action
        menu.addSeparator()
        self.compact = self._add(menu, self._FOLD, AppCommand.COMPACT)
        self.compact.setCheckable(True)
        self.compact.setToolTip("Only the move, the count and the bet")
        self.test_me = self._add(menu, "Test me", AppCommand.TEST_ME)
        self.test_me.setCheckable(True)
        self.test_me.setToolTip("Say what you would do before the panel shows the best move")
        self.voice = self._add(menu, "Say the move", AppCommand.VOICE)
        self.voice.setCheckable(True)
        self.voice.setToolTip("Hear the best move without looking at the panel")
        self._add(menu, "Review my mistakes", AppCommand.REVIEW)
        self._add(menu, "Session report", AppCommand.REPORT)
        menu.addSeparator()
        self._add(menu, "Choose the table on the screen", AppCommand.CALIBRATE)
        self._add(menu, "Retrain card recognition", AppCommand.RETRAIN)
        self._add(menu, "Settings", AppCommand.SETTINGS)
        self._add(menu, "Set up for blackjacktrainer.fyi", AppCommand.TRAINER_RULES)
        menu.addSeparator()
        self._add(menu, "Correct the balance", AppCommand.CORRECT_BALANCE)
        self._add(menu, "I bet something else", AppCommand.CHANGE_BET)
        menu.addSeparator()
        self._add(menu, "Report a problem", AppCommand.PROBLEM)
        self._add(menu, "Quit", AppCommand.QUIT)
        return menu

    def _add(self, menu: QMenu, text: str, command: AppCommand) -> QAction:
        action = menu.addAction(text)
        action.triggered.connect(lambda: self.command.emit(command))
        return action

    def _open_menu(self) -> None:
        self.menu.popup(self.menu_button.mapToGlobal(self.menu_button.rect().bottomLeft()))

    def show_state(self, state: PanelState) -> None:
        self.screen_mode.setChecked(state.mode is Mode.SCREEN)
        self.manual_mode.setChecked(state.mode is Mode.MANUAL)
        self._mode_actions[state.mode].setChecked(True)
        self.test_me.setChecked(state.test_me)
        self.voice.setVisible(state.voice is not None)
        self.voice.setChecked(bool(state.voice))
        self.compact.setChecked(state.compact)
        if state.compact:
            self.fold.set_icon(Icon.UNFOLD, self._UNFOLD)
        else:
            self.fold.set_icon(Icon.FOLD, self._FOLD)
        # There is nothing to pause while cards are entered by hand.
        self.pause.setVisible(state.paused or state.mode is Mode.SCREEN)
        if state.paused:
            self.pause.set_icon(Icon.RESUME, "Resume")
        else:
            self.pause.set_icon(Icon.PAUSE, "Pause")


class Band(QWidget):
    """What to do now: one word, as large as the panel allows, in the colour of the move."""

    HEIGHT = 80
    #: Sizes of the word: calls to act are large, everything else is quieter.
    LOUD, QUIET, SMALL = 44, 34, 28

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._fill = theme.CUSHION
        self._size = self.QUIET
        self.word = Text(self, 44, weight=theme.STRONG)
        self.ev = Text(self, 22, weight=theme.STRONG, align=RIGHT)
        self.detail = Text(self, 14, weight=theme.MEDIUM)

    def show_call(self, call: Call) -> None:
        if call.tone is Tone.MOVE and call.action is not None:
            fill, ink, soft = theme.MOVE_COLORS[call.action], theme.INK, theme.INK
        elif call.tone is Tone.ACT:
            fill, ink, soft = theme.PAPER, theme.INK, theme.INK
        else:
            fill, ink, soft = theme.CUSHION, theme.CHALK, theme.DUST
        self._size = self.QUIET if call.tone is Tone.QUIET else self.LOUD
        if fill != self._fill:
            self._fill = fill
            self.update()
        for text, shown, colour in (
            (self.word, call.word, ink),
            (self.ev, f"EV {call.ev_text}" if call.ev_text else "", ink),
            (self.detail, call.detail, soft),
        ):
            text.setText(shown)
            text.set_ink(colour)
        self._arrange()
        if call.short and self.detail.is_cut():
            self.detail.setText(call.short)
            self._arrange()

    def _arrange(self) -> None:
        """One word and one line. If the line is really two, the word makes room for them."""
        self.detail.put(LEFT_EDGE, 69, WIDTH, lines=1)
        two_lines = self.detail.is_cut()
        if two_lines:
            self.detail.put(LEFT_EDGE, 54, WIDTH, lines=2)
        baseline = 33 if two_lines else 46
        room = WIDTH - (92 if self.ev.text() else 0)
        for size in (self.LOUD, self.QUIET, self.SMALL):
            if size > self._size or (two_lines and size > self.SMALL):
                continue
            self.word.set_size(size)
            self.word.put(LEFT_EDGE, baseline, room)
            if not self.word.is_cut():
                break
        self.ev.put(RIGHT_EDGE - 92, baseline, 92)

    def paintEvent(self, event: QPaintEvent) -> None:
        QPainter(self).fillRect(self.rect(), theme.color(self._fill))


class OptionRow(QWidget):
    """One legal move: its name, what it costs against the best one, its EV."""

    HEIGHT = 19
    #: A loss of this many bets fills the bar. Fixed, so that a short bar means a close decision on every hand.
    FULL_BAR = 0.5
    _BAR_X, _BAR_WIDTH = 96, 74

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._action = Action.HIT
        self._bar = 0
        self._cut = False
        self.name = Text(self, 14, weight=theme.MEDIUM)
        self.loss = Text(self, 12, ink=theme.DUST)
        self.ev = Text(self, 14, weight=theme.STRONG, align=RIGHT)
        self.name.put(LEFT_EDGE + 14, 14, 66)
        self.ev.put(RIGHT_EDGE - 56, 14, 56)

    def show_option(self, action: Action, loss: float, loss_text: str, ev_text: str, *, stale: bool) -> None:
        self._action = action
        self._bar = 0 if loss == 0 else max(2, round(self._BAR_WIDTH * min(1.0, loss / self.FULL_BAR)))
        self._cut = loss > self.FULL_BAR
        self.name.setText(MOVE_NAMES[action])
        self.loss.setText(loss_text)
        x = self._BAR_X + (self._bar + 5 if self._bar else 0)
        self.loss.put(x, 14, self.ev.x() - x)
        self.ev.setText(ev_text)
        self.ev.set_ink(theme.DUST if stale else theme.CHALK)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(LEFT_EDGE, 5, 8, 9, theme.color(theme.MOVE_COLORS[self._action]))
        if self._bar:
            painter.fillRect(self._BAR_X, 6, self._bar, 7, theme.color(theme.DUST))
        if self._cut:  # a break in the bar: the loss is larger than the bar can show
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(theme.color(theme.RAIL), 2))
            for x in (self._BAR_X + self._bar - 16, self._BAR_X + self._bar - 11):
                painter.drawLine(QPointF(x, 14), QPointF(x + 5, 5))


class OptionList(QWidget):
    """Why: every option with its EV, best first. Or, while the best move is held back, a key for every option."""

    _TOP = 28
    #: Room for this many is always kept, so that nothing below moves from hand to hand.
    USUAL = 4

    _CAPTION = "Average result of each option, in bets"
    _QUESTION = "Tap what you would do"
    #: Every move has its own place, whether the others can be played or not.
    _MOVES = (Action.HIT, Action.STAND, Action.DOUBLE, Action.SPLIT, Action.SURRENDER)

    command = Signal(object)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.caption = Text(self, 12, ink=theme.DUST)
        self.caption.setText(self._CAPTION)
        self.caption.put(LEFT_EDGE, 20, 200)
        self.note = Text(self, 12, ink=theme.DUST, align=RIGHT)
        self.note.put(RIGHT_EDGE - 72, 20, 72)
        self.guidance = Text(self, 13, ink=theme.DUST, lines=4)
        self.guidance.put(LEFT_EDGE, 24, WIDTH)
        self.rows = [OptionRow(self) for _ in range(5)]
        for n, row in enumerate(self.rows):
            row.setGeometry(0, self._TOP + n * OptionRow.HEIGHT, RIGHT_EDGE + LEFT_EDGE, OptionRow.HEIGHT)
        self.keys = []
        for n, move in enumerate(self._MOVES):
            name = MOVE_NAMES[move]
            key = Key(self, name, size=14, name=f"I would {name.lower()}")
            key.set_tick(theme.MOVE_COLORS[move])
            key.setGeometry(LEFT_EDGE + n % 2 * 138, self._TOP + n // 2 * 26, 134, 24)
            key.clicked.connect(lambda _=False, move=move: self.command.emit(AnswerMove(move)))
            self.keys.append(key)
        self.count = 0

    def height_needed(self) -> int:
        return self._TOP + max(self.USUAL, self.count) * OptionRow.HEIGHT + 5

    def show_advice(
        self,
        advice: Advice | DecisionRecord | None,
        *,
        pending: bool,
        stale: bool,
        source: str,
        guidance: str,
        why: str = "",
        ask: bool = False,
    ) -> None:
        """While the engine is ``pending`` the caption stays, so that only the numbers come and go.

        ``why`` takes the caption's place where the best move is not basic strategy, so that nothing moves.
        ``ask``: do not show the advice, but ask for the user's move.
        """
        found = options(advice) if advice is not None else ()
        self.count = len(found)
        asked = ask and advice is not None
        for move, key in zip(self._MOVES, self.keys, strict=True):
            key.setVisible(asked and move in advice.evs)
        if asked:
            found, why = (), self._QUESTION
        for row, option in zip(self.rows, found, strict=False):
            row.show_option(option.action, option.loss, option.loss_text, option.ev_text, stale=stale)
        for n, row in enumerate(self.rows):
            row.setVisible(n < len(found))
        self.guidance.setText(guidance)
        self.guidance.setVisible(bool(guidance))
        self.caption.setVisible(bool(found) or pending or asked)
        why = why if found or asked else ""
        self.caption.setText(why or self._CAPTION)
        self.caption.set_ink(theme.CHALK if why else theme.DUST)
        self.caption.put(LEFT_EDGE, 20, WIDTH if why else 200)
        self.note.setVisible(bool(found) and not why)
        self.note.setText("updating" if stale else SOURCES.get(source, source))


class InsuranceStrip(QWidget):
    """The side bet, only while it is on offer. Worth taking is rare, so then it is printed on paper."""

    HEIGHT = 27

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._take = False
        self.text = Text(self, 15, weight=theme.STRONG)
        self.ev = Text(self, 14, weight=theme.MEDIUM, align=RIGHT)
        self.text.put(LEFT_EDGE, 18, 120)
        self.ev.put(RIGHT_EDGE - 146, 18, 146)

    def show_line(self, line: InsuranceLine) -> None:
        self._take = line.take
        self.text.setText(line.text)
        self.ev.setText(f"{line.ev_text} per unit insured")
        self.text.set_ink(theme.INK if line.take else theme.CHALK)
        self.ev.set_ink(theme.INK if line.take else theme.DUST)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._take:
            QPainter(self).fillRect(self.rect(), theme.color(theme.PAPER))


class MoveTag(Button):
    """The advice for one of several split hands, small. Filled for the hand being played. A click goes to that
    hand: its numbers are shown, or its question in test me. That makes no sense once the hand is over.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, "hand")
        self.setFont(theme.font(13, theme.STRONG))
        self.ink = theme.DUST
        self._fill: str | None = None
        self._outline: str | None = None

    def show_move(self, owner: str, text: str, action: Action | None, over: bool, *, active: bool) -> None:
        asked = text == "?"
        self.setEnabled(not over)
        self.setToolTip("" if over else "Go to this hand")
        self.setCursor(Qt.CursorShape.ArrowCursor if over else Qt.CursorShape.PointingHandCursor)
        self.setText(text)
        self.setAccessibleName(f"{owner}: {'your move?' if asked else text}")
        colour = theme.MOVE_COLORS[action] if action else None
        self._fill, self._outline = (colour, None) if active else (None, colour)
        self.ink = theme.INK if active and action else (colour or theme.DUST)
        if asked:  # looks like the + beside the cards, which can be clicked as well
            self._outline, self.ink = theme.DUST, theme.CHALK
        self.update()

    def label_width(self) -> float:
        return QFontMetricsF(self.font()).horizontalAdvance(self.text())

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        lit = self.isEnabled() and (self.underMouse() or self.isDown())
        face = self._fill or (theme.CUSHION_LIT if lit else None)
        painter.setPen(QPen(theme.color(self._outline), 1) if self._outline else Qt.PenStyle.NoPen)
        painter.setBrush(theme.color(face) if face else Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(theme.color(self.ink))
        painter.drawText(box, CENTER | Qt.AlignmentFlag.AlignVCenter, self.text())
        self.paint_ring(painter, self.ink, radius=3)


class CardRow(QWidget):
    """Somebody's cards: whose, the cards themselves, a place for one more, the total, and for split hands
    the advice."""

    picked = Signal(int)
    add = Signal()
    _CARDS_X = 62

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._active = False
        self._chips: list[CardChip] = []
        self.plus = AddChip(self)
        self.plus.asked.connect(self.add)
        self.owner = Text(self, 13, weight=theme.MEDIUM, ink=theme.DUST)
        self.total = Text(self, 16, weight=theme.STRONG, align=RIGHT)
        self.tag = MoveTag(self)
        self.earlier = Text(self, 11, ink=theme.DUST)

    def show_cards(
        self,
        owner: str,
        cards: Sequence[CardView],
        *,
        total: str = "",
        tag: tuple[str, Action | None, bool] | None = None,
        active: bool = False,
        chip: tuple[int, int],
        lines: int = 1,
        chosen: int | None = None,
    ) -> None:
        """``chip`` is the size of one card. Long hands overlap like a fan rather than run out of room."""
        self._active = active
        self.owner.setText(owner)
        self.owner.set_ink(theme.CHALK if active else theme.DUST)
        self.total.setText(total)
        middle = (self.height() - 2) // 2 + 6 if lines == 1 else 17
        self.owner.put(LEFT_EDGE, middle - 1, 46)
        end = RIGHT_EDGE
        self.tag.setVisible(tag is not None)
        if tag is not None:
            self.tag.show_move(owner, *tag, active=active)
            self.tag.setGeometry(end - 52, (self.height() - 18) // 2, 52, 18)
            end -= 60
        if total:
            wide = self.total.fontMetrics().horizontalAdvance(total) + 2
            self.total.put(end - wide, middle, wide)
            end -= wide + 8
        self._lay_chips(cards, owner, chip, end, lines, chosen)
        self.update()

    def _lay_chips(self, cards, owner, chip, end, lines, chosen) -> None:
        wide, high = chip
        x0, room = self._CARDS_X, end - self._CARDS_X - wide - 2  # the + comes after the last card
        in_view = 15  # what must be seen of an overlapped card to read a "10"
        fits = lines * (1 + (room - wide) // in_view)
        folded = max(0, len(cards) - fits)
        if folded:  # keep the newest cards, count the rest
            x0, room = x0 + 26, room - 26
            fits = lines * (1 + (room - wide) // in_view)
            folded = len(cards) - fits
            cards = cards[folded:]
            self.earlier.setText(f"+{folded}")
            self.earlier.put(self._CARDS_X, 17, 24)
        self.earlier.setVisible(folded > 0)
        while len(self._chips) < len(cards):
            made = CardChip(self)
            made.picked.connect(self.picked)
            self._chips.append(made)
        per_line = max(1, -(-len(cards) // lines))
        top = (self.height() - lines * high - (lines - 1) * 2) // 2
        place = (float(x0), top)  # of the +
        for start in range(0, len(cards), per_line):
            line = cards[start : start + per_line]
            widths = [wide + 8 if card.unsure else wide for card in line]
            spare = room - sum(widths) - 2 * (len(line) - 1)
            squeeze = min(0.0, spare / max(1, len(line) - 1))
            x = float(x0)
            for n, (card, width) in enumerate(zip(line, widths, strict=True), start=start):
                view = self._chips[n]
                view.setGeometry(round(x), top + (start // per_line) * (high + 2), width, high)
                view.show_card(
                    card.card_id, card.label, unsure=card.unsure, chosen=card.card_id == chosen, owner=owner
                )
                x += width + 2 + squeeze
            place = (x - squeeze, top + (start // per_line) * (high + 2))
        for n, view in enumerate(self._chips):
            view.setVisible(n < len(cards))
        self.plus.show_for(owner)
        self.plus.setGeometry(round(place[0]), place[1], wide, high)

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._active:
            painter = QPainter(self)
            painter.fillRect(self.rect(), theme.color(theme.CUSHION))
            painter.fillRect(0, 0, 4, self.height(), theme.color(theme.CHALK))


class TableView(QWidget):
    """The cards of this round. Every card can be clicked to correct it, and every row takes one more."""

    picked = Signal(int)
    #: (Zone, which of my hands after a split or None)
    add = Signal(object, object)
    command = Signal(object)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._split = False
        self.dealer = CardRow(self)
        self.mine = [CardRow(self) for _ in range(4)]
        self.others = CardRow(self)
        for row in (self.dealer, *self.mine, self.others):
            row.picked.connect(self.picked)
        self.dealer.add.connect(lambda: self.add.emit(Zone.DEALER, None))
        self.others.add.connect(lambda: self.add.emit(Zone.OTHER, None))
        for n, row in enumerate(self.mine):
            row.add.connect(lambda n=n: self.add.emit(Zone.PLAYER, n if self._split else None))
            row.tag.clicked.connect(lambda _=False, n=n: self.command.emit(PickHand(n)))

    def show_state(
        self, state: PanelState, memory: AdviceMemory, *, room: Callable[[int], bool], chosen: int | None
    ) -> int:
        """Lay the rows out and return the height they take. ``room`` tells if a height is acceptable."""
        split = self._split = len(state.hands) > 1
        high, chip = (25, (18, 21)) if split else (31, (22, 27))
        y = 4
        up = state.dealer
        self._row(self.dealer, y, high)
        self.dealer.show_cards(
            "Dealer", up, total=_total_text(up) if len(up) > 1 else "", chip=chip, chosen=chosen
        )
        y += high
        number = active_number(state)
        for n, row in enumerate(self.mine):
            row.setVisible(n < max(1, len(state.hands)))
            if n >= len(state.hands):
                if n == 0:
                    self._row(row, y, high)
                    row.show_cards("You", (), chip=chip)
                    y += high
                continue
            hand = state.hands[n]
            self._row(row, y, high)
            row.show_cards(
                hand_name(n, len(state.hands)) if split else "You",
                hand.cards,
                total=f"Soft {hand.total}"
                if hand.soft and hand.total < 21 and not split
                else str(hand.total),
                tag=_tag(hand, state, memory) if split else None,
                active=split and n == number,
                chip=chip,
                chosen=chosen,
            )
            y += high
        small = (17, 20)
        lines = 2 if len(state.others) > 12 and room(y + 46 + 4) else 1
        self._row(self.others, y, 46 if lines == 2 else 24)
        self.others.show_cards("Others", state.others, chip=small, lines=lines, chosen=chosen)
        return y + self.others.height() + 4

    @staticmethod
    def _row(row: CardRow, y: int, height: int) -> None:
        row.setGeometry(0, y, RIGHT_EDGE + LEFT_EDGE, height)


_OFFERED = {
    Action.STAND: "I stood",
    Action.SURRENDER: "I surrendered",
    Action.HIT: "I only hit",
    Action.DOUBLE: "I doubled",
}


class MoveLine(QWidget):
    """Under a hand of a finished round whose cards leave two moves open: which one was taken, and a key for the
    other."""

    HEIGHT = 22
    said = Signal(object)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._say: SayMove | None = None
        self.text = Text(self, 12, ink=theme.DUST)
        self.key = Key(self, "", size=12, look=Looks.QUIET)
        self.key.clicked.connect(self._clicked)

    def show_move(self, round_: int, move: MoveView, hand: str) -> None:
        """``hand``: the name of the hand, if I have more than one."""
        self._say = SayMove(round_, move.hand, move.other)
        self.text.setText(f"{'Counted as' if move.assumed else 'You'} {DONE[move.counted]}")
        self.text.put(LEFT_EDGE, 15, 160)
        self.key.setText(_OFFERED[move.other])
        self.key.setAccessibleName(f"{hand}: {self.key.text()}" if hand else self.key.text())
        wide = int(self.key.label_width()) + 18
        self.key.setGeometry(RIGHT_EDGE - wide, 1, wide, 20)
        self.key.update()

    def _clicked(self) -> None:
        if self._say is not None:
            self.said.emit(self._say)


class PastView(TableView):
    """A round that is over, shown where the present one stands, so that a card that was missed or misread can
    still be put right after the table has moved on. The cards work as they do in the present round."""

    HEADER = 30
    older = Signal()
    newer = Signal()
    back = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.title = Text(self, 14, weight=theme.STRONG)
        self.older_key = Key(self, "\u2039", size=17, weight=theme.STRONG, name="Older round")
        self.newer_key = Key(self, "\u203a", size=17, weight=theme.STRONG, name="Newer round")
        self.back_key = Key(self, "Back", name="Back to this round")
        self.older_key.setToolTip("The round before this one")
        self.newer_key.setToolTip("The round after this one")
        self.older_key.clicked.connect(self.older)
        self.newer_key.clicked.connect(self.newer)
        self.back_key.clicked.connect(self.back)
        self.lines = [MoveLine(self) for _ in self.mine]
        for line in self.lines:
            line.said.connect(self.command)

    def show_round(
        self, past: RoundView, *, ago: int, rounds: int, chosen: int | None, moves: bool = True
    ) -> int:
        """Show ``past``, which ended ``ago`` rounds before the last one; return the height taken."""
        self.title.setText("Last round" if not ago else f"{ago + 1} rounds ago")
        self.title.put(LEFT_EDGE, 20, 140)
        self.older_key.setGeometry(156, 4, 30, 22)
        self.newer_key.setGeometry(190, 4, 30, 22)
        self.older_key.setVisible(ago + 1 < rounds)
        self.newer_key.setVisible(ago > 0)
        self.back_key.setGeometry(RIGHT_EDGE - 58, 4, 58, 22)

        split = self._split = len(past.hands) > 1
        high, chip = (25, (18, 21)) if split else (31, (22, 27))
        y = self.HEADER
        self._row(self.dealer, y, high)
        self.dealer.show_cards(
            "Dealer", past.dealer, total=_total_text(past.dealer), chip=chip, chosen=chosen
        )
        y += high
        offered = {move.hand: move for move in past.moves} if moves else {}
        for n, (row, line) in enumerate(zip(self.mine, self.lines, strict=True)):
            row.setVisible(n < max(1, len(past.hands)))
            line.setVisible(n in offered)
            if not row.isHidden():
                mine = past.hands[n] if n < len(past.hands) else ()
                self._row(row, y, high)
                row.show_cards(
                    hand_name(n, len(past.hands)) if split else "You",
                    mine,
                    total=_total_text(mine),
                    chip=chip,
                    chosen=chosen,
                )
                y += high
                if n in offered:
                    line.setGeometry(0, y, RIGHT_EDGE + LEFT_EDGE, MoveLine.HEIGHT)
                    line.show_move(past.number, offered[n], hand_name(n, len(past.hands)) if split else "")
                    y += MoveLine.HEIGHT
        lines = 2 if len(past.others) > 12 else 1
        self._row(self.others, y, 46 if lines == 2 else 24)
        self.others.show_cards("Others", past.others, chip=(17, 20), lines=lines, chosen=chosen)
        return y + self.others.height() + 4


def _total_text(cards: Sequence[CardView]) -> str:
    return str(hand_total(LABEL_TO_VALUE[c.label] for c in cards)[0]) if cards else ""


def _tag(hand: HandView, state: PanelState, memory: AdviceMemory) -> tuple[str, Action | None, bool]:
    """The word beside a split hand, the move that it names, and whether the hand is over."""
    if hand.hidden:
        return "?", None, False
    if hand.status == "playing":
        advice, _ = memory.advice(hand, state)
        return (MOVE_NAMES[advice.best], advice.best, False) if advice else ("...", None, False)
    if hand.status == "waiting":
        return "Dealing", None, False
    return "Bust" if hand.status == "bust" else "Done", None, True


class OddsView(QWidget):
    """Chance of each card next, and what that means for a hit."""

    BUST_ROW = 28
    #: The tens make up about 31% of a shoe; this leaves room for a rich one.
    FULL_SCALE = 0.36
    #: The cards of the rounds that are over are wanted, to put them right.
    past_wanted = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._odds: tuple[float, ...] = ()
        self._busts_from = 11
        self.title = Text(self, 12, ink=theme.DUST)
        self.title.setText("Chance of each card next, in %")
        self.my_bust = Text(self, 13, ink=theme.DUST)
        self.my_bust_value = Text(self, 15, weight=theme.STRONG)
        self.dealer_bust = Text(self, 13, ink=theme.DUST, align=RIGHT)
        self.dealer_bust_value = Text(self, 15, weight=theme.STRONG, align=RIGHT)
        self.my_bust.setText("Bust if you hit")
        self.dealer_bust.setText("Dealer busts")
        self.past = Key(self, "Last round \u203a", size=12, look=Looks.QUIET, name="Show the last round")
        self.past.setToolTip("Fix a card of the last round, or add one that was missed")
        self.past.clicked.connect(self.past_wanted)
        self.past.hide()

    def show_odds(self, odds: tuple[float, ...], hand: HandView | None, advice: Advice | None) -> None:
        busts_from = 11
        if hand is not None and hand.status == "playing":
            hard = sum(LABEL_TO_VALUE[c.label] for c in hand.cards)
            busts_from = max(1, 22 - hard)
        if (odds, busts_from) != (self._odds, self._busts_from):
            self._odds, self._busts_from = odds, busts_from
            chances = ", ".join(f"{rank} {percent(p)}" for rank, p in zip(VALUE_LABELS, odds, strict=False))
            self.setAccessibleName(f"Chance of each card next: {chances or 'not known yet'}")
            self.update()
        self.my_bust_value.setText(percent(advice.bust_if_hit) if advice else UNKNOWN)
        self.dealer_bust_value.setText(percent(advice.dealer.bust) if advice else UNKNOWN)

    def resizeEvent(self, event) -> None:
        self.title.put(LEFT_EDGE, 16, WIDTH - 90)
        self.past.setGeometry(RIGHT_EDGE - 84, 2, 84, 21)
        line = self.height() - 9
        self.my_bust.put(LEFT_EDGE + 14, line, 80)
        self.my_bust_value.put(LEFT_EDGE + 96, line, 50)
        self.dealer_bust.put(RIGHT_EDGE - 124, line, 72)
        self.dealer_bust_value.put(RIGHT_EDGE - 50, line, 50)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        bottom = self.height() - self.BUST_ROW - 20
        top = 42
        pitch, wide = WIDTH / 10, 20
        scale = (bottom - top) / max(self.FULL_SCALE, *self._odds) if self._odds else 0
        for n, label in enumerate(VALUE_LABELS):
            x = round(LEFT_EDGE + n * pitch + (pitch - wide) / 2)
            painter.setPen(theme.color(theme.CHALK))
            painter.setFont(theme.font(14, theme.STRONG))
            painter.drawText(QRectF(x - 4, bottom + 2, wide + 8, 17), CENTER, label)
            if not self._odds:
                painter.fillRect(x, bottom - 1, wide, 1, theme.color(theme.SEAM))
                continue
            high = max(1, round(self._odds[n] * scale))
            bar = QRectF(x, bottom - high, wide, high)
            if n + 1 >= self._busts_from:
                _hatch(painter, bar)
            else:
                painter.fillRect(bar, theme.color(theme.DUST))
            painter.setPen(theme.color(theme.CHALK))
            painter.setFont(theme.font(12))
            painter.drawText(
                QRectF(x - 4, bar.top() - 16, wide + 8, 15), CENTER, f"{100 * self._odds[n]:.1f}"
            )
        _hatch(painter, QRectF(LEFT_EDGE, self.height() - 18, 9, 9))


def _hatch(painter: QPainter, box: QRectF) -> None:
    """The mark of a card that would bust you: an outline with slanted lines."""
    ink = theme.color(theme.DUST)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(ink, 1.2))
    painter.setClipRect(box.adjusted(1, 1, -1, -1))
    x = box.left() - box.height()
    while x < box.right():
        painter.drawLine(QPointF(x, box.bottom()), QPointF(x + box.height(), box.top()))
        x += 4
    painter.setClipping(False)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(ink, 1))
    painter.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))
    painter.restore()


class Figures(QWidget):
    """The count, the edge, the next bet and the money: what matters between two rounds.

    A click on the balance or on the bet asks for what it really is, and one on the last round shows its cards.
    The small panel has room for two rows of them.
    """

    HEIGHT, SMALL_HEIGHT = 128, 80
    command = Signal(object)
    past_wanted = Signal()
    #: Where each of them goes: from the left, the line of its name, and the room it has.
    _PLACES: ClassVar = {
        "Running count": (0, 18, 90),
        "True count": (100, 18, 88),
        "Cards left": (192, 18, 80),
        "Edge next round": (0, 58, 90),
        "Next bet": (100, 58, 172),
        "Balance": (0, 98, 96),
        "Your bet": (100, 98, 54),
        "Last round": (158, 98, 66),
        "Table": (228, 98, 44),
    }
    _SMALL_PLACES: ClassVar = {
        "Running count": (0, 16, 86),
        "True count": (92, 16, 84),
        "Edge next round": (182, 16, 90),
        "Next bet": (0, 54, 86),
        "Balance": (92, 54, 84),
        "Last round": (182, 54, 90),
    }

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._names: dict[str, Text] = {}
        self._values: dict[str, Text] = {}
        figures = [self._figure(name) for name in self._PLACES]
        (
            self.running,
            self.true,
            self.left,
            self.edge,
            self.bet,
            self.balance,
            self.stake,
            self.last,
            self.heat,
        ) = figures
        self.last_name = self._names["Last round"]
        self._compact: bool | None = None
        self._arrange(compact=False)
        self.last.installEventFilter(self)
        self._past = False
        self.edge.setToolTip("Your edge on the next round, from the cards left in the shoe")
        self.heat.setToolTip(
            "Hot: the cards left favour you. Cold: they favour the dealer. It says nothing about any one hand."
        )
        self._asks = {self.balance: AppCommand.CORRECT_BALANCE, self.stake: AppCommand.CHANGE_BET}
        for text in self._asks:
            text.setCursor(Qt.CursorShape.PointingHandCursor)
            text.installEventFilter(self)

    def eventFilter(self, thing: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.MouseButtonRelease and event.button() is Qt.MouseButton.LeftButton:
            if thing is not self.last:
                self.command.emit(self._asks[thing])
            elif self._past:
                self.past_wanted.emit()
        return super().eventFilter(thing, event)

    def _figure(self, name: str) -> Text:
        """What it is called, and below that the number."""
        self._names[name] = Text(self, 12, ink=theme.DUST)
        self._names[name].setText(name)
        self._values[name] = Text(self, 19, weight=theme.STRONG)
        return self._values[name]

    def _arrange(self, *, compact: bool) -> None:
        if compact == self._compact:
            return
        self._compact = compact
        places = self._SMALL_PLACES if compact else self._PLACES
        for name, value in self._values.items():
            label = self._names[name]
            for text in (label, value):
                text.setVisible(name in places)
            if name in places:
                x, baseline, room = places[name]
                label.put(LEFT_EDGE + x, baseline, min(room, 90))
                value.put(LEFT_EDGE + x, baseline + 20, room)

    def show_state(self, state: PanelState) -> None:
        self._arrange(compact=state.compact)
        self.running.setText(signed(state.running_count, 0))
        self.true.setText(signed(state.true_count, 1))
        self.left.setText(f"{state.cards_left:,}")
        self.left.setToolTip(f"{state.cards_seen:,} cards seen since the last shuffle")
        self.edge.setText(edge_text(state))
        _fit(self.bet, bet_text(state))
        self.bet.setToolTip(state.bet.reason if state.bet else "")
        self.heat.setText(heat_text(state))
        for text in (self.edge, self.bet, self.heat):
            text.set_ink(theme.DUST if state.edge_pending else theme.CHALK)
        _fit(self.balance, balance_text(state))
        self.balance.setToolTip("What there is to bet with. Click to correct it.")
        _fit(self.stake, stake_text(state))
        self.stake.setToolTip("What you are taken to have bet. Click if you bet something else.")
        _fit(self.last, last_text(state))
        unseen = state.last_round is not None and state.last_round.net is None
        assumed = state.last_round.assumed if state.last_round else None
        self.last_name.setText(
            {Action.DOUBLE: "Doubled", Action.SURRENDER: "Surrender"}.get(assumed, "Last round")
        )
        self._past = bool(state.past)
        self.last.setCursor(Qt.CursorShape.PointingHandCursor if self._past else Qt.CursorShape.ArrowCursor)
        self.last.setToolTip(
            "The cards did not show how the round ended, so it is not counted."
            if unseen
            else f"Counted as a {'double' if assumed is Action.DOUBLE else 'surrender'}. If you did not, say so on the"
            " pad while the cards are out, or click here once the next round has begun."
            if assumed
            else "Won or lost in the last round, worked out from the cards"
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        QPainter(self).fillRect(self.rect(), theme.color(theme.CUSHION))


def _fit(value: Text, text: str) -> None:
    """An amount too large for its column is written smaller rather than cut off."""
    value.setText(text)
    for size in (19, 15, 12, 10):
        value.set_size(size)
        if not value.is_cut():
            return


class Footer(QWidget):
    """What the app itself has to say, and two quiet lines. In the small panel there is room for one of them."""

    HEIGHT, SMALL_HEIGHT = 58, 44

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._level = Level.OK
        self._mark = QPointF()  # where the sign of the level goes
        self._paper: QRectF | None = None  # the part of a warning that is printed on card stock
        self.status = Text(self, 13)
        self.decisions = Text(self, 12, ink=theme.DUST)
        self.note = Text(self, 12, ink=theme.DUST)
        self.note.setText(PLAY_MONEY_NOTE)

    def show_state(self, state: PanelState, status: str) -> None:
        """A long message takes the line of the decision log. The height never changes."""
        self._level = state.level if status else Level.OK
        loud = self._level in (Level.WARN, Level.ERROR)
        self.status.setText(status)
        self.status.setAccessibleName(f"{state.level.value}: {status}" if status else "")
        self.status.set_ink(theme.INK if loud else theme.CHALK)
        self.status.put(LEFT_EDGE + 16, 17, WIDTH - 16, lines=1)
        long = self.status.is_cut()
        lower = 2 if long and state.compact else 0  # in the middle of its paper
        if long:
            self.status.put(LEFT_EDGE + 16, 16 + lower, WIDTH - 16, lines=2)
        self._mark = QPointF(LEFT_EDGE + 5, 12 + lower)
        self.decisions.setText(decisions_text(state))
        if state.compact:  # how many answers were right is worth a line
            self.decisions.setVisible(state.test_me and not long)
            self.note.setVisible(not (state.test_me or long))
            self.note.put(LEFT_EDGE, self.SMALL_HEIGHT - 9, WIDTH)
            self.decisions.put(LEFT_EDGE, self.SMALL_HEIGHT - 9, WIDTH)
        else:
            self.decisions.setVisible(not long)
            self.note.setVisible(True)
            self.note.put(LEFT_EDGE, self.HEIGHT - 8, WIDTH)
            self.decisions.put(LEFT_EDGE, self.HEIGHT - 23, WIDTH)
        high = 22 if not long else self.SMALL_HEIGHT if state.compact else 38
        self._paper = QRectF(0, 0, self.width(), high) if loud else None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color(theme.CUSHION))
        if self._paper is not None:
            painter.fillRect(self._paper, theme.color(theme.PAPER))
        if self.status.text():
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            _paint_level(painter, self._mark, self._level)


def _paint_level(painter: QPainter, center: QPointF, level: Level) -> None:
    """Each level has its own shape: dot, dots, triangle, square."""
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(theme.color(theme.INK if level in (Level.WARN, Level.ERROR) else theme.DUST))
    match level:
        case Level.OK:
            painter.drawEllipse(center, 3, 3)
        case Level.BUSY:
            for dx in (-4, 0, 4):
                painter.drawEllipse(center + QPointF(dx, 0), 1.5, 1.5)
        case Level.WARN | Level.ERROR:
            if level is Level.WARN:
                corners = [QPointF(0, -6), QPointF(6.5, 5), QPointF(-6.5, 5)]
                painter.drawPolygon(QPolygonF([center + c for c in corners]))
            else:
                painter.drawRect(QRectF(center.x() - 5.5, center.y() - 5.5, 11, 11))
            painter.setBrush(theme.color(theme.PAPER))
            painter.drawRect(QRectF(center.x() - 0.8, center.y() - 2.5, 1.6, 4))
            painter.drawRect(QRectF(center.x() - 0.8, center.y() + 2.4, 1.6, 1.5))
