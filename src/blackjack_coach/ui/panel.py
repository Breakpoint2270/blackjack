"""The side panel: one column beside the simulator that answers "what now?" at a glance.

Reading order, top to bottom: the call (one word), the options behind it, insurance when it is offered, the
cards of the round, the chance of each card next, the count, and the next bet. The window never changes its
size and the strips at the top and the bottom never move. Only the middle gives way: more split hands make the
odds chart lower, and a question takes its place.

``render`` takes a complete ``PanelState`` and nothing else. It creates no widgets, asks nobody and never
touches the focus, so it can be called many times a second.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QCloseEvent, QPaintEvent
from PySide6.QtWidgets import QWidget

from ..interfaces import AppCommand, CardView, PanelState
from . import hotkeys
from .question import MIN_HEIGHT, QuestionCard, RankPicker
from .sections import Band, Figures, Footer, Header, InsuranceStrip, OddsView, OptionList, TableView
from .windows import ToolWindow
from .wording import AdviceMemory, active_number, call_for, footer_status, guidance, insurance_line

PANEL_WIDTH = 300
PANEL_HEIGHT = 692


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
        self._unreported: int | None = None  # version rendered but not painted yet

        self.header = Header(self)
        self.band = Band(self)
        self.options = OptionList(self)
        self.insurance = InsuranceStrip(self)
        self.table = TableView(self)
        self.odds = OddsView(self)
        self.question = QuestionCard(self)
        self.picker = RankPicker(self)
        self.figures = Figures(self)
        self.footer = Footer(self)

        self.header.setGeometry(0, 0, PANEL_WIDTH, Header.HEIGHT)
        self.band.setGeometry(0, Header.HEIGHT, PANEL_WIDTH, Band.HEIGHT)
        self._middle_end = PANEL_HEIGHT - Footer.HEIGHT - Figures.HEIGHT
        self.figures.setGeometry(0, self._middle_end, PANEL_WIDTH, Figures.HEIGHT)
        self.footer.setGeometry(0, self._middle_end + Figures.HEIGHT, PANEL_WIDTH, Footer.HEIGHT)

        for source in (self.header, self.question, self.picker, self.figures):
            source.command.connect(self.command)
        self.table.picked.connect(self._open_picker)
        self.picker.closed.connect(self._close_picker)
        hotkeys.install(self, self.command.emit)
        self.render(self._state)
        self._unreported = None  # nobody asked for this one

    def render(self, state: PanelState) -> None:
        """Show ``state``. The part of ``QWidget.render`` that paints elsewhere is not needed here."""
        self._state = state
        self._memory.update(state)
        call = call_for(state, self._memory)
        hand = state.hands[active_number(state)] if state.hands else None
        advice, stale = self._memory.advice(hand, state) if hand is not None else (None, False)

        self.header.show_state(state)
        self.band.show_call(call)
        self.options.show_advice(
            advice,
            pending=hand is not None and hand.pending,
            stale=stale,
            source=state.advice_source,
            guidance=guidance(state),
        )
        self.odds.show_odds(state.next_card, hand, advice)
        self.figures.show_state(state)
        self.footer.show_state(state, footer_status(state, call))
        line = insurance_line(advice)
        self.insurance.setVisible(line is not None)
        if line is not None:
            self.insurance.show_line(line)
        self._arrange()

        self._unreported = state.version
        self.update(0, 0, 1, 1)  # makes sure there is a paint to report, even if nothing changed

    def _arrange(self) -> None:
        """Stack the strips and give the middle whatever is left."""
        y = Header.HEIGHT + Band.HEIGHT
        height = self.options.height_needed()
        self.options.setGeometry(0, y, PANEL_WIDTH, height)
        y += height
        if not self.insurance.isHidden():
            self.insurance.setGeometry(0, y, PANEL_WIDTH, InsuranceStrip.HEIGHT)
            y += InsuranceStrip.HEIGHT
        card = self._card(self._correcting)
        height = self.table.show_state(
            self._state,
            self._memory,
            room=lambda wanted: self._middle_end - y - wanted >= MIN_HEIGHT,
            chosen=card.card_id if card else None,
        )
        self.table.setGeometry(0, y, PANEL_WIDTH, height)
        y += height
        for part in (self.odds, self.question, self.picker):
            part.setGeometry(0, y, PANEL_WIDTH, self._middle_end - y)
        if card is None:
            self._correcting = None  # the card is gone: a new round has begun
        else:
            self.picker.open(card)
        self.question.ask(self._state.question, self._state.questions_waiting)
        front = self.picker if card else self.question if self._state.question else self.odds
        for part in (self.odds, self.question, self.picker):
            part.setVisible(part is front)

    # .. correcting a card ..

    def _card(self, card_id: int | None) -> CardView | None:
        piles = (*(h.cards for h in self._state.hands), self._state.dealer, self._state.others)
        return next((c for pile in piles for c in pile if c.card_id == card_id), None)

    def _open_picker(self, card_id: int) -> None:
        self._correcting = card_id
        self._arrange()

    def _close_picker(self) -> None:
        self._correcting = None
        self._arrange()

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
