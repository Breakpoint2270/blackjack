"""The side panel: one column beside the simulator that answers "what now?" at a glance.

Reading order, top to bottom: the call (one word), the options behind it, insurance when it is offered, the
cards of the round, the chance of each card next, the count, and the next bet. The window never changes its
size and the strips at the top and the bottom never move. Only the middle gives way: more split hands make the
odds chart lower, and a question or a picker takes its place. While a round that is over is looked at, its
cards stand where the options and the present cards were.

The small panel is the call and, below it, the count, the edge and the next bet. What needs the user takes the
place of those: a question, or the keys of test me. It has one size, too, so it never grows over the table.

``render`` takes a complete ``PanelState`` and nothing else. It creates no widgets, asks nobody and never
touches the focus, so it can be called many times a second.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QCloseEvent, QKeySequence, QPaintEvent, QShortcut
from PySide6.QtWidgets import QWidget

from ..interfaces import AddCard, AppCommand, CardView, PanelState, RoundView, UserCommand, Zone
from . import hotkeys
from .question import MIN_HEIGHT, AddPicker, QuestionCard, RankPicker
from .sections import (
    Band,
    Figures,
    Footer,
    Header,
    InsuranceStrip,
    OddsView,
    OptionList,
    PastView,
    TableView,
)
from .windows import ToolWindow
from .wording import (
    AdviceMemory,
    active_number,
    call_for,
    footer_status,
    guidance,
    insurance_line,
    small_status,
    why_line,
    with_insurance,
    with_warning,
)

PANEL_WIDTH = 300
PANEL_HEIGHT = 692
SMALL_HEIGHT = Header.HEIGHT + Band.HEIGHT + Figures.SMALL_HEIGHT + Footer.SMALL_HEIGHT


class SidePanel(ToolWindow):
    """Shows a ``PanelState``; everything the user does comes out of ``command``."""

    command = Signal(object)
    #: (version, time.monotonic()) once, right after the first paint that shows that version.
    painted = Signal(int, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Blackjack Coach", parent)
        self.setFixedSize(PANEL_WIDTH, PANEL_HEIGHT)
        self._memory = AdviceMemory()
        self._state = PanelState()
        self._correcting: int | None = None  # id of the card whose rank picker is open
        self._adding = False  # the picker for cards that were missed is open
        self._viewing: int | None = None  # number of the round that is over and on show
        self._newest: int | None = None  # number of the round that ended last
        self._shoe = 1
        self._unreported: int | None = None  # version rendered but not painted yet
        self.small = False
        #: Where the full and the small panel (True) were last, or are to be.
        self.places: dict[bool, tuple[int, int] | None] = {}

        self.header = Header(self)
        self.band = Band(self)
        self.options = OptionList(self)
        self.insurance = InsuranceStrip(self)
        self.table = TableView(self)
        self.past = PastView(self)
        self.odds = OddsView(self)
        self.question = QuestionCard(self)
        self.picker = RankPicker(self)
        self.adding = AddPicker(self)
        self.figures = Figures(self)
        self.footer = Footer(self)

        self.header.setGeometry(0, 0, PANEL_WIDTH, Header.HEIGHT)
        self.band.setGeometry(0, Header.HEIGHT, PANEL_WIDTH, Band.HEIGHT)
        self._middle_end = PANEL_HEIGHT - Footer.HEIGHT - Figures.HEIGHT

        for source in (self.header, self.options, self.question, self.picker, self.adding, self.figures):
            source.command.connect(self.command)
        for view in (self.table, self.past):
            view.command.connect(self.command)
            view.picked.connect(self._open_picker)
            view.add.connect(self._open_adding)
        self.past.older.connect(lambda: self._step(1))
        self.past.newer.connect(lambda: self._step(-1))
        self.past.back.connect(self._close_past)
        self.figures.past_wanted.connect(self._open_past)
        self.odds.past_wanted.connect(self._open_past)
        self.picker.closed.connect(self._close_picker)
        self.adding.closed.connect(self._close_adding)
        hotkeys.install(self, self._hotkey)
        QShortcut(QKeySequence("Escape"), self).activated.connect(self._escape)
        self.render(self._state)
        self._unreported = None  # nobody asked for this one

    def render(self, state: PanelState) -> None:
        """Show ``state``. The part of ``QWidget.render`` that paints elsewhere is not needed here."""
        self.fold(state.compact)
        self._follow(state)
        self._state = state
        self._memory.update(state)
        call = call_for(state, self._memory)
        hand = state.hands[active_number(state)] if state.hands else None
        advice, stale = self._memory.advice(hand, state) if hand is not None else (None, False)
        ask = hand is not None and hand.hidden

        why = why_line(advice, state.true_count)
        self.header.show_state(state)
        self.options.show_advice(
            advice,
            pending=hand is not None and hand.pending,
            stale=stale,
            source=state.advice_source,
            guidance=guidance(state),
            why=why,
            ask=ask,
        )
        if ask:  # from here on nothing may give the answer away
            advice, why = None, ""
        self.odds.show_odds(state.next_card, hand, advice)
        self.figures.show_state(state)
        line = insurance_line(advice)
        self.question.ask(state.question, state.questions_waiting, small=self.small)
        if self.small:
            # A question about other cards than those on which the move hangs can wait until that has been made.
            urgent = state.question is not None and (call.doubtful or not ask)
            front = self.question if urgent else self.options if ask else None
            call = with_insurance(call, line)
            self.band.show_call(call if front is None else with_warning(call, state))
            self.footer.show_state(state, small_status(state, call, why))
            self._arrange_small(front)
        else:
            self.band.show_call(call)
            self.footer.show_state(state, footer_status(state, call))
            self.insurance.setVisible(line is not None)
            if line is not None:
                self.insurance.show_line(line)
            self._arrange()

        self._unreported = state.version
        self.update(0, 0, 1, 1)  # makes sure there is a paint to report, even if nothing changed

    def fold(self, small: bool) -> None:
        """Make it small, or full again. Each of the two has its own place on the screen. As long as it has none, it
        stays in the corner where the other one is."""
        if small == self.small:
            return
        self._report_now()  # as the place of the one that it has been
        own = self.own_place
        self.places[self.small] = own.x(), own.y()
        self.give_way(own)
        self.small = small
        if small:
            self._viewing, self._adding, self._correcting = None, False, None
        self._change_height(SMALL_HEIGHT if small else PANEL_HEIGHT)
        self._go_back(self.places.get(small))

    def _arrange_small(self, front: QWidget | None) -> None:
        """Below the call comes what needs the user, or else the figures."""
        y = Header.HEIGHT + Band.HEIGHT
        others = (self.insurance, self.table, self.past, self.odds, self.picker, self.adding)
        for part in (self.options, self.question, *others):
            part.setVisible(part is front)
        if front is not None:
            front.setGeometry(0, y, PANEL_WIDTH, SMALL_HEIGHT - y)
        self._lay_base(y, Figures.SMALL_HEIGHT, Footer.SMALL_HEIGHT)
        self.figures.setVisible(front is None)
        self.footer.setVisible(front is None)

    def _lay_base(self, y: int, figures: int, footer: int) -> None:
        self.figures.setGeometry(0, y, PANEL_WIDTH, figures)
        self.footer.setGeometry(0, y + figures, PANEL_WIDTH, footer)

    def _arrange(self) -> None:
        """Stack the strips and give the middle whatever is left."""
        self._lay_base(self._middle_end, Figures.HEIGHT, Footer.HEIGHT)
        self.figures.setVisible(True)
        self.footer.setVisible(True)
        y = Header.HEIGHT + Band.HEIGHT
        past = self._viewed()
        self.options.setVisible(past is None)
        if past is None:
            height = self.options.height_needed()
            self.options.setGeometry(0, y, PANEL_WIDTH, height)
            y += height
        if not self.insurance.isHidden():
            self.insurance.setGeometry(0, y, PANEL_WIDTH, InsuranceStrip.HEIGHT)
            y += InsuranceStrip.HEIGHT
        card = self._card(self._correcting)
        if card is None:
            self._correcting = None  # the card is gone: a new round has begun
        chosen = card.card_id if card else None
        self.table.setVisible(past is None)
        self.past.setVisible(past is not None)
        self.odds.past.setVisible(past is None and bool(self._state.past))
        if past is None:
            view = self.table
            height = self.table.show_state(
                self._state,
                self._memory,
                room=lambda wanted: self._middle_end - y - wanted >= MIN_HEIGHT,
                chosen=chosen,
            )
        else:
            view = self.past
            ago, rounds = self._state.past.index(past), len(self._state.past)
            busy = self._adding or card is not None  # the pickers need the room
            height = self.past.show_round(past, ago=ago, rounds=rounds, chosen=chosen, moves=not busy)
        view.setGeometry(0, y, PANEL_WIDTH, height)
        y += height
        parts = (self.odds, self.question, self.picker, self.adding)
        for part in parts:
            part.setGeometry(0, y, PANEL_WIDTH, self._middle_end - y)
        if card is not None:
            self.picker.open(card)
        if self._adding:
            hands = len(past.hands) if past else len(self._state.hands)
            active = 0 if past else active_number(self._state)
            table = (*(h.cards for h in self._state.hands), self._state.dealer, self._state.others)
            fresh = past is None and bool(self._state.past) and not any(table)
            self.adding.show_state(hands, active, self._state.added, fresh=fresh)
        front = (
            self.adding
            if self._adding
            else self.picker
            if card
            else self.question
            if self._state.question
            else self.odds
        )
        for part in parts:
            part.setVisible(part is front)

    # .. putting cards right ..

    def _viewed(self) -> RoundView | None:
        return next((r for r in self._state.past if r.number == self._viewing), None)

    def _card(self, card_id: int | None) -> CardView | None:
        """The card with this id among those on show."""
        past = self._viewed()
        if past is None:
            state = self._state
            piles = (*(h.cards for h in state.hands), state.dealer, state.others)
        else:
            piles = (*past.hands, past.dealer, past.others)
        return next((c for pile in piles for c in pile if c.card_id == card_id), None)

    def _follow(self, state: PanelState) -> None:
        """The table moves on quickly. What is being put right stays in view, and what is being added still goes
        to the round it was meant for, which has just become the last one."""
        newest = state.past[0].number if state.past else None
        ended = newest is not None and (self._newest is None or newest > self._newest)
        self._newest = newest
        if state.shoe != self._shoe:  # what was open belongs to the old cards
            self._shoe = state.shoe
            self._viewing, self._adding, self._correcting = None, False, None
        elif self._viewing is not None:
            if all(r.number != self._viewing for r in state.past):  # the shoe was shuffled, or Undo
                self._viewing, self._adding, self._correcting = None, False, None
        elif ended:
            last = state.past[0]
            cards = (*last.hands, last.dealer, last.others)
            if self._adding and self.adding.zone is not None:
                self._viewing = self.adding.round = last.number
            elif any(c.card_id == self._correcting for pile in cards for c in pile):
                self._viewing = last.number

    def _open_picker(self, card_id: int) -> None:
        self._adding, self._correcting = False, card_id
        self._arrange()

    def _close_picker(self) -> None:
        self._correcting = None
        self._arrange()

    def _open_adding(self, zone: Zone, hand: int | None) -> None:
        self._adding, self._correcting = True, None
        self.adding.start(zone, hand, round=self._viewing, added=self._state.added)
        self._arrange()

    def _close_adding(self) -> None:
        self._adding = False
        self._arrange()

    def _open_past(self) -> None:
        if not self._state.past:
            return
        if self.small:  # there is no room for it, so first the full panel has to come back
            self._viewing = self._state.past[0].number
            self.command.emit(AppCommand.COMPACT)
        else:
            self._show_round(self._state.past[0].number)

    def _step(self, older: int) -> None:
        past = self._viewed()
        if past is not None:
            n = self._state.past.index(past) + older
            if 0 <= n < len(self._state.past):
                self._show_round(self._state.past[n].number)

    def _close_past(self) -> None:
        self._show_round(None)

    def _show_round(self, number: int | None) -> None:
        self._viewing, self._adding, self._correcting = number, False, None
        self._arrange()

    def _hotkey(self, command: UserCommand) -> None:
        """A number key adds to where the picker points. While a round that is over is looked at without it,
        a card typed would land in the present round unseen, so the key does nothing."""
        if isinstance(command, AddCard):
            if self._adding:
                self.adding.add(command.value)
                return
            if self._viewing is not None:
                return
        self.command.emit(command)

    def _escape(self) -> None:
        if self._adding:
            self._close_adding()
        elif self._correcting is not None:
            self._close_picker()
        elif self._viewing is not None:
            self._close_past()

    # .. window ..

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self._unreported is not None:
            version, self._unreported = self._unreported, None
            # The strips paint right after this; the timer fires when all of it is on its way to the screen.
            QTimer.singleShot(0, self, lambda: self.painted.emit(version, time.monotonic()))

    def closeEvent(self, event: QCloseEvent) -> None:
        super().closeEvent(event)
        self.command.emit(AppCommand.QUIT)
