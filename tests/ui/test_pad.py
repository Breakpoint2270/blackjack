"""The manual pad: with this alone the whole app must be usable."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton

from blackjack_coach.interfaces import (
    Action,
    AddCard,
    Mode,
    NextHand,
    PanelState,
    ReportAction,
    Rules,
    SetTarget,
    Shuffle,
    StartNewRound,
    SurrenderRule,
    Undo,
    Zone,
)
from blackjack_coach.ui.pad import ManualPad
from blackjack_coach.ui.samples import panel_samples

from .builders import advice, cards, hand, sixteen_against_ten
from .inspection import hard_to_read, key, overflow, texts, unnamed, visible
from .spec_keys import KEY_IDS, SPEC_KEYS

LEFT_BUTTON = Qt.MouseButton.LeftButton
LATE = Rules(surrender=SurrenderRule.LATE)

SPLIT = PanelState(hands=(hand("8", "3", from_split=True), hand("8", from_split=True)), can_undo=True)
ACE_UP = PanelState(
    hands=(hand("10", "9", advice=advice(("10", "9"), "A", {Action.STAND: 0.27}, insurance=-0.07)),),
    dealer=cards("A", first_id=90),
    can_undo=True,
)

MANY = cards(*["2", "10", "K", "5"] * 4, first_id=500)

BUTTONS = [
    ("A", AddCard(1)),
    *((str(n), AddCard(n)) for n in range(2, 11)),
    ("Player", SetTarget(Zone.PLAYER)),
    ("Dealer", SetTarget(Zone.DEALER)),
    ("Other", SetTarget(Zone.OTHER)),
    ("Undo", Undo()),
    ("New round", StartNewRound()),
    ("Shuffle", Shuffle()),
    ("I did: Hit", ReportAction(Action.HIT)),
    ("I did: Stand", ReportAction(Action.STAND)),
    ("I did: Double", ReportAction(Action.DOUBLE)),
    ("I did: Split", ReportAction(Action.SPLIT)),
]


@pytest.fixture
def pad(shown):
    pad = shown(ManualPad())
    pad.render(PanelState(can_undo=True))
    pad.got = []
    pad.command.connect(pad.got.append)
    return pad


class TestButtons:
    @pytest.mark.parametrize(("name", "command"), BUTTONS, ids=[name for name, _ in BUTTONS])
    def test_each_button_gives_its_command_and_only_that(self, pad, name, command):
        QTest.mouseClick(key(pad, name), LEFT_BUTTON)
        assert pad.got == [command]

    def test_these_are_all_the_buttons(self, pad):
        names = {b.accessibleName() for b in visible(pad, QAbstractButton)}
        assert names == {name for name, _ in BUTTONS} | {"Hide the pad (Ctrl+W)"}

    def test_surrender_only_where_the_rules_have_it(self, pad):
        pad.set_rules(LATE)
        QTest.mouseClick(key(pad, "I did: Surrender"), LEFT_BUTTON)
        assert pad.got == [ReportAction(Action.SURRENDER)]
        pad.set_rules(Rules())
        assert "I did: Surrender" not in {b.accessibleName() for b in visible(pad, QAbstractButton)}

    def test_next_hand_only_with_split_hands(self, pad):
        pad.render(SPLIT)
        QTest.mouseClick(key(pad, "Next hand"), LEFT_BUTTON)
        assert pad.got == [NextHand()]
        pad.render(sixteen_against_ten())
        assert not pad.next_hand.isVisible()

    def test_insurance_only_while_it_is_offered(self, pad):
        pad.render(ACE_UP)
        QTest.mouseClick(key(pad, "I took insurance"), LEFT_BUTTON)
        assert pad.got == [ReportAction(Action.INSURANCE)]
        pad.render(sixteen_against_ten())
        assert not pad.insured.isVisible()

    def test_undo_needs_something_to_undo(self, pad):
        pad.render(PanelState(can_undo=False))
        QTest.mouseClick(pad.undo, LEFT_BUTTON)
        assert pad.got == []

    def test_close_only_hides_the_pad(self, pad, qtbot):
        QTest.mouseClick(key(pad, "Hide the pad (Ctrl+W)"), LEFT_BUTTON)
        assert not pad.isVisible() and pad.got == []
        assert not pad.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose)
        pad.show()  # and it can come back
        assert pad.isVisible()


class TestKeys:
    @pytest.mark.parametrize(("pressed", "command"), SPEC_KEYS, ids=KEY_IDS)
    def test_each_hotkey(self, pad, pressed, command):
        QTest.keyClick(pad, pressed)
        assert pad.got == [command]

    @pytest.mark.parametrize(("pressed", "command"), SPEC_KEYS, ids=KEY_IDS)
    def test_right_after_a_click_on_a_button(self, pad, pressed, command):
        QTest.mouseClick(key(pad, "7"), LEFT_BUTTON)
        QTest.keyClick(pad.focusWidget(), pressed)
        assert pad.got == [AddCard(7), command]

    def test_the_space_bar_does_not_repeat_a_click(self, pad):
        QTest.mouseClick(key(pad, "7"), LEFT_BUTTON)
        QTest.keyClick(pad.focusWidget(), Qt.Key.Key_Space)
        assert pad.got == [AddCard(7)]

    def test_the_key_on_each_button_is_the_right_one(self, pad):
        """What the button says must really press the same command."""
        pad.set_rules(LATE)
        for state in (SPLIT, ACE_UP):
            pad.render(state)
            for button in visible(pad, QAbstractButton):
                if button is pad.close_button:
                    continue
                shown = button.hint or button.text()
                pad.got.clear()
                QTest.mouseClick(button, LEFT_BUTTON)
                QTest.keyClick(pad, getattr(Qt.Key, f"Key_{shown}"))
                assert len(pad.got) == 2 and pad.got[0] == pad.got[1], (
                    f"{button.accessibleName()} says {shown}"
                )
                assert shown in button.toolTip()


class TestShows:
    @pytest.mark.parametrize("target", list(Zone))
    def test_exactly_the_current_target_is_lit(self, pad, target):
        pad.render(PanelState(target=target))
        assert [zone for zone, k in pad.targets.items() if k.isChecked()] == [target]

    def test_the_target_follows_the_state_and_not_the_click(self, pad):
        QTest.mouseClick(key(pad, "Dealer"), LEFT_BUTTON)
        assert pad.targets[Zone.PLAYER].isChecked() and not pad.targets[Zone.DEALER].isChecked()

    def test_the_lit_target_differs_in_brightness_not_only_in_hue(self, pad):
        pad.render(PanelState(target=Zone.DEALER))
        shot = pad.grab().toImage()

        def face(zone):
            corner = (pad.targets[zone].pos() + QPoint(6, 5)) * shot.devicePixelRatio()
            return shot.pixelColor(corner).lightness()

        assert face(Zone.DEALER) > 200 and face(Zone.PLAYER) < 80 and face(Zone.OTHER) < 80

    @pytest.mark.parametrize(
        ("state", "echo"),
        [
            (PanelState(), "Nothing dealt yet"),
            (PanelState(hands=(hand("10", status="waiting"),)), "You 10"),
            (PanelState(dealer=cards("K")), "Dealer K"),
            (sixteen_against_ten(), "16 against 10"),
            (sixteen_against_ten(others=cards("5", first_id=50)), "16 against 10, 1 other"),
            (sixteen_against_ten(dealer=cards("K", "7", first_id=90)), "16 against 17"),
            (PanelState(others=cards("5", "6")), "2 others"),
            (PanelState(dealer=cards("K", "7"), others=cards("5", first_id=50)), "Dealer 17, 1 other"),
            (ACE_UP, "19 against an ace"),
            (replace(ACE_UP, others=MANY), "19, 16 others"),
            (replace(SPLIT, active_hand=1), "Right hand: 8"),
            (
                replace(SPLIT, hands=(*SPLIT.hands, hand("9", from_split=True)), active_hand=2),
                "Hand 3 of 3: 9",
            ),
            (replace(SPLIT, others=MANY), "Left: 11, 16 others"),
            (replace(SPLIT, dealer=cards("7", "K", first_id=90), others=MANY), "Dealer 17, 16 others"),
            (
                sixteen_against_ten(dealer=cards("K", "7", first_id=90), round_done=True),
                "Done: 16 against 17",
            ),
            (
                sixteen_against_ten(dealer=cards("K", "7", first_id=90), others=MANY, round_done=True),
                "Done: 16 against 17, 16 others",
            ),
            (
                replace(SPLIT, dealer=cards("7", "K", first_id=90), round_done=True),
                "Done: dealer 17",
            ),
            (
                PanelState(dealer=cards("K", "7"), others=cards("5", first_id=50), round_done=True),
                "Done: dealer 17, 1 other",
            ),
        ],
    )
    def test_echoes_what_was_entered(self, pad, state, echo):
        pad.render(state)
        assert texts(pad)[0] == echo
        assert overflow(pad) == []

    def test_the_insurance_key_does_not_blink_while_the_engine_works(self, pad):
        """Every card typed for somebody else sends the engine back to work on the same decision."""
        thinking = replace(ACE_UP.hands[0], advice=None, pending=True)
        pad.render(ACE_UP)
        pad.render(replace(ACE_UP, hands=(thinking,), others=cards("5", first_id=50)))
        assert pad.insured in visible(pad, QAbstractButton)
        assert texts(pad)[0] == "19, 1 other"

    def test_the_insurance_key_goes_with_the_first_decision(self, pad):
        pad.render(ACE_UP)
        pad.render(replace(ACE_UP, hands=(replace(hand("10", "4", "3"), pending=True),)))
        assert pad.insured not in visible(pad, QAbstractButton)


class TestFits:
    def states(self):
        crowd = cards(*["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"] * 5, first_id=500)
        four = tuple(hand("A", "8", "2", "10", from_split=True) for _ in range(4))
        yield from panel_samples().values()
        yield sixteen_against_ten(others=crowd, mode=Mode.MANUAL)
        yield PanelState(hands=four, active_hand=3, dealer=cards("A"), others=crowd)
        yield ACE_UP

    @pytest.mark.parametrize("rules", [Rules(), LATE], ids=["usual", "with surrender"])
    def test_nothing_is_cut_and_everything_is_readable(self, pad, rules, qtlog):
        pad.set_rules(rules)
        for state in self.states():
            pad.render(state)
            assert overflow(pad) == []
            assert hard_to_read(pad) == []
            assert unnamed(pad) == []
        assert [r.message for r in qtlog.records] == []

    def test_is_compact(self, pad):
        assert pad.width() <= 240 and pad.height() <= 230

    def test_keys_are_large_enough_to_hit(self, pad):
        pad.set_rules(LATE)
        pad.render(SPLIT)
        for button in visible(pad, QAbstractButton):
            assert min(button.width(), button.height()) >= 22, button.accessibleName()

    def test_shuffle_keeps_its_distance(self, pad):
        others = [b for b in visible(pad, QAbstractButton) if b is not pad.shuffle]
        near = pad.shuffle.geometry().adjusted(-12, -7, 12, 7)
        assert [b.accessibleName() for b in others if near.intersects(b.geometry())] == []


def test_every_button_can_be_reached_with_the_arrow_keys(pad):
    pad.set_rules(LATE)
    pad.render(SPLIT)
    pad.setFocus()
    wanted, reached = set(visible(pad, QAbstractButton)), set()
    for arrow in (Qt.Key.Key_Right, Qt.Key.Key_Down):
        for _ in range(3 * len(wanted)):
            QTest.keyClick(pad.focusWidget(), arrow)
            reached.add(pad.focusWidget())
    assert reached >= wanted, [b.accessibleName() for b in wanted - reached]


def test_pad_and_panel_do_not_cover_each_other(pad, shown):
    from blackjack_coach.ui.panel import SidePanel

    panel = shown(SidePanel())
    panel.place(None)
    pad.place(None)
    assert not panel.geometry().intersects(pad.geometry())
