"""The hotkeys as SPEC.md section 6 lists them, written out by hand so that the tests do not simply repeat
the table in the code."""

from PySide6.QtCore import Qt

from blackjack_coach.interfaces import (
    Action,
    AddCard,
    NextHand,
    ReportAction,
    SetTarget,
    Shuffle,
    StartNewRound,
    Undo,
    Zone,
)

K = Qt.Key

SPEC_KEYS = [
    (K.Key_A, AddCard(1)),
    (K.Key_1, AddCard(1)),
    (K.Key_2, AddCard(2)),
    (K.Key_3, AddCard(3)),
    (K.Key_4, AddCard(4)),
    (K.Key_5, AddCard(5)),
    (K.Key_6, AddCard(6)),
    (K.Key_7, AddCard(7)),
    (K.Key_8, AddCard(8)),
    (K.Key_9, AddCard(9)),
    (K.Key_0, AddCard(10)),
    (K.Key_T, AddCard(10)),
    (K.Key_J, AddCard(10)),
    (K.Key_Q, AddCard(10)),
    (K.Key_K, AddCard(10)),
    (K.Key_P, SetTarget(Zone.PLAYER)),
    (K.Key_D, SetTarget(Zone.DEALER)),
    (K.Key_O, SetTarget(Zone.OTHER)),
    (K.Key_U, Undo()),
    (K.Key_Backspace, Undo()),
    (K.Key_N, StartNewRound()),
    (K.Key_Return, StartNewRound()),
    (K.Key_Enter, StartNewRound()),
    (K.Key_S, Shuffle()),
    (K.Key_F1, ReportAction(Action.HIT)),
    (K.Key_F2, ReportAction(Action.STAND)),
    (K.Key_F3, ReportAction(Action.DOUBLE)),
    (K.Key_F4, ReportAction(Action.SPLIT)),
    (K.Key_F5, ReportAction(Action.SURRENDER)),
    (K.Key_F6, ReportAction(Action.INSURANCE)),
    (K.Key_Tab, NextHand()),
]

KEY_IDS = [key.name for key, _ in SPEC_KEYS]
