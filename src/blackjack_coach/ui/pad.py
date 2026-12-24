"""The manual pad: a small keyboard for cards that sits in a corner of the screen.

With it the whole app works without looking at the screen at all. The one thing that goes wrong when cards
are typed in is giving a card to the wrong person, so the current target is the brightest spot of the pad.
Every key shows its hotkey. Shuffle stands apart from the keys used all the time; pressed by accident it can
be undone like everything else.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget

from ..interfaces import (
    Action,
    AddCard,
    NextHand,
    PanelState,
    ReportAction,
    Rules,
    SetTarget,
    Shuffle,
    StartNewRound,
    SurrenderRule,
    Undo,
    UserCommand,
    Zone,
    value_label,
)
from . import hotkeys, theme
from .parts import HintPlace, Icon, IconButton, Key, Looks, Text
from .windows import ToolWindow
from .wording import MOVE_NAMES, AdviceMemory, insurance_line, pad_echo

PAD_WIDTH = 240
PAD_HEIGHT = 226

_LEFT, _WIDTH = 8, PAD_WIDTH - 16
_GAP = 4
_TARGETS = {Zone.PLAYER: "Player", Zone.DEALER: "Dealer", Zone.OTHER: "Other"}
_MOVES = (Action.HIT, Action.STAND, Action.DOUBLE, Action.SPLIT, Action.SURRENDER)


class ManualPad(ToolWindow):
    """Turns clicks and keys into commands. What was entered comes back through ``render``."""

    command = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Blackjack Coach pad", parent)
        self.setFixedSize(PAD_WIDTH, PAD_HEIGHT)
        # Closing the pad only puts it away; the button on the panel brings it back.
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self._memory = AdviceMemory()

        self.echo = Text(self, 13, ink=theme.DUST)
        self.next_hand = self._key("Next hand", NextHand(), size=12)
        self.insured = self._key("Insured", ReportAction(Action.INSURANCE), size=12, name="I took insurance")
        self.close_button = IconButton(self, Icon.CLOSE, "Hide the pad (Ctrl+W)")
        self.close_button.clicked.connect(self.close)
        self.targets = {zone: self._key(name, SetTarget(zone)) for zone, name in _TARGETS.items()}
        for key in self.targets.values():
            key.setCheckable(True)
        self.ranks = [self._rank(value) for value in range(1, 11)]
        self._did = Text(self, 12, ink=theme.DUST)
        self._did.setText("I did")
        self.moves = {action: self._move(action) for action in _MOVES}
        self.undo = self._key("Undo", Undo())
        self.new_round = self._key("New round", StartNewRound())
        self.shuffle = self._key("Shuffle", Shuffle(), look=Looks.QUIET)

        self._lay_out()
        self.set_rules(Rules())
        hotkeys.install(self, self.command.emit)
        self.render(PanelState())

    # .. building ..

    def _key(self, label: str, command: UserCommand, *, name: str | None = None, **looks) -> Key:
        key = Key(self, label, hint=looks.pop("hint", hotkeys.hint(command)), name=name, **looks)
        key.setToolTip(f"{key.accessibleName()} ({hotkeys.all_keys(command)})")
        key.clicked.connect(lambda: self.command.emit(command))
        return key

    def _rank(self, value: int) -> Key:
        command, label = AddCard(value), value_label(value)
        shown = hotkeys.hint(command)
        return self._key(
            label,
            command,
            size=20,
            weight=theme.STRONG,
            hint="" if shown == label else shown,  # most ranks are their own hotkey
            hint_place=HintPlace.CORNER,
        )

    def _move(self, action: Action) -> Key:
        name = MOVE_NAMES[action]
        key = self._key(
            name, ReportAction(action), size=12, hint_place=HintPlace.BELOW, name=f"I did: {name}"
        )
        key.set_tick(theme.MOVE_COLORS[action])
        return key

    def _lay_out(self) -> None:
        self.close_button.setGeometry(PAD_WIDTH - 28, 4, 24, 24)
        for key in (self.next_hand, self.insured):
            wide = round(key.label_width()) + 14
            key.setGeometry(PAD_WIDTH - 32 - wide, 5, wide, 22)
        third = (_WIDTH + _GAP) / 3
        for n, key in enumerate(self.targets.values()):
            x = round(n * third)
            key.setGeometry(_LEFT + x, 32, round((n + 1) * third) - x - _GAP, 26)
        fifth = (_WIDTH + _GAP) / 5
        for n, key in enumerate(self.ranks):
            row, column = divmod(n, 5)
            x = round(column * fifth)
            key.setGeometry(_LEFT + x, 64 + row * 40, round((column + 1) * fifth) - x - _GAP, 36)
        self._did.put(_LEFT + 2, 166, 26)
        self.undo.setGeometry(_LEFT, 190, 58, 28)
        self.new_round.setGeometry(_LEFT + 62, 190, 84, 28)
        self.shuffle.setGeometry(PAD_WIDTH - 8 - 62, 190, 62, 28)

    def set_rules(self, rules: Rules) -> None:
        """Offer "Surrender" only at a table that has it."""
        self.moves[Action.SURRENDER].setVisible(rules.surrender is not SurrenderRule.NONE)
        shown = [key for key in self.moves.values() if not key.isHidden()]
        _spread(shown, _LEFT + 28, _WIDTH - 28, y=148, height=34)

    # .. showing ..

    def render(self, state: PanelState) -> None:
        self._memory.update(state)
        for zone, key in self.targets.items():
            key.setChecked(zone is state.target)
        split = len(state.hands) > 1
        self.next_hand.setVisible(split)
        offered = not split and any(insurance_line(self._memory.advice(h, state)[0]) for h in state.hands)
        self.insured.setVisible(offered)
        self.undo.setEnabled(state.can_undo)
        neighbour = self.next_hand if split else self.insured if offered else self.close_button
        self.echo.setText(pad_echo(state, insurance=offered))
        self.echo.put(_LEFT + 2, 21, neighbour.x() - _LEFT - 8)


def _spread(keys: Sequence[Key], left: int, width: int, *, y: int, height: int) -> None:
    """Place ``keys`` side by side. Each gets what its label needs and an equal share of the rest."""
    gap = 2
    needed = [max(22.0, key.label_width()) for key in keys]  # "Hit" is a short word, but not a small target
    share = (width - sum(needed) - gap * (len(keys) - 1)) / len(keys)
    x = float(left)
    for key, wide in zip(keys, needed, strict=True):
        key.setGeometry(round(x), y, round(x + wide + share) - round(x), height)
        x += wide + share + gap
