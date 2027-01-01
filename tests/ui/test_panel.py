"""The side panel: every state readable, steady, reachable by keyboard, cheap to update."""

import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton

from blackjack_coach import engine
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    AnswerMove,
    AppCommand,
    BetAdvice,
    CorrectCard,
    EdgeEstimate,
    Guess,
    HandQuery,
    LastRound,
    Level,
    Mode,
    PanelState,
    PickHand,
    Rules,
    ShuffleQuestion,
)
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.parts import CardChip
from blackjack_coach.ui.samples import FIRST_START, LONG_WARNING, MISSED_SHUFFLE, SAME_ROUND, panel_samples
from blackjack_coach.ui.sections import PLAY_MONEY_NOTE

from .builders import advice, cards, hand, sixteen_against_ten
from .inspection import hard_to_read, key, overflow, texts, unnamed, visible

LEFT_BUTTON = Qt.MouseButton.LeftButton


@pytest.fixture
def panel(shown):
    panel = shown(SidePanel())
    panel.got = []
    panel.command.connect(panel.got.append)
    return panel


@pytest.fixture(scope="module")
def samples(themed):
    return panel_samples()


#: What must be on the panel in each state. The first text is the call: the largest word.
IMPORTANT = {
    "first-start": ["Getting ready", FIRST_START],
    "idle-manual": ["Sit out", "The house has the edge (−0.61%).", "−0.61%", "416"],
    "idle-screen": ["Bet 25", "Edge +0.65%, half Kelly suggests 25.", "+0.65%", "+10", "+2.1"],
    "sitting-out": ["Sit out", "−1.18%", "−7", "−1.4"],
    "waiting-manual": ["Dealing", "Enter the dealer's card"],
    "waiting-screen": ["Dealing", "Waiting for the dealer's card"],
    "thinking": ["Thinking", "18 against 10"],
    "test-me": ["Your move?", "16 against 10", "Tap what you would do", "Test me: 7 of 9 right"],
    "test-me-answered": [
        "Stand",
        "You said hit. Stand is 0.006 better.",
        "EV −0.555",
        "Test me: 7 of 10 right",
    ],
    "stand": ["Stand", "EV −0.555", "16 against 10", "−0.561", "−1.123", "62.0%", "22.3%", "maths engine"],
    "double": ["Double", "EV +0.737", "11 against 6", "+0.368", "−0.136", "0.0%", "43.2%"],
    "soft-hit": ["Hit", "Soft 18 against 9", "Soft 18"],
    "split": ["Split", "EV −0.508", "−0.549", "−0.562", "−1.124"],
    "five-options": ["Split", "Surrender", "−0.500"],
    "insurance-bad": ["Stand", "Skip insurance", "−0.070 per unit insured", "19 against an ace"],
    "insurance-good": ["Stand", "Take insurance", "+0.087 per unit insured"],
    "blackjack": ["Blackjack", "Nothing to decide", "26"],
    "blackjack-ace": ["Blackjack", "Skip insurance"],
    "bust": ["Bust", "25 is over 21"],
    "two-hands": ["Hit", "Left hand: 11 against 7", "Left", "Right", "Stand", "18"],
    "four-hands": ["Double", "Hand 2: 11 against 7", "Hand 1", "Hand 2", "Hand 3", "Hand 4", "Hit", "Stand"],
    "others": ["Hit", "12 against 4", "Others"],
    "question": ["Stand", "19 against 7, check the marked card", "Which card is this?", "2 more to ask"],
    "shuffle-question": ["Stand", "Was the shoe shuffled?", MISSED_SHUFFLE],
    "round-question": ["Stand", "Is it still the same round?", SAME_ROUND],
    "same-card-question": [
        "Stand",
        "The card you added?",
        "You added a 6 to your cards, and now the screen shows one there. It is counted once.",
    ],
    "total-question": [
        "Hit",
        "12 against 4, check the cards",
        "The table says 17",
        "Your 10 and 2 make 12. Was a 5 missed?",
    ],
    "paused": ["Paused", "Cards on the table are not being followed"],
    "warning": ["Stand", LONG_WARNING],
    "error": ["Needs attention", "The screen could not be captured. Trying again."],
    "fullest": ["Hit", "Hand 3: 15 against 7, check the marked card", "3 more to ask", LONG_WARNING, "+9"],
}


class TestEveryState:
    @pytest.fixture(params=list(IMPORTANT))
    def rendered(self, request, panel, samples, qtlog, qapp):
        panel.render(samples[request.param])
        qapp.processEvents()
        panel.name = request.param
        yield panel
        assert [r.message for r in qtlog.records] == []

    def test_the_list_above_is_complete(self, samples):
        assert set(IMPORTANT) == set(samples)

    def test_says_what_matters(self, rendered):
        shown = texts(rendered)
        assert rendered.band.word.text() == IMPORTANT[rendered.name][0]
        missing = [text for text in IMPORTANT[rendered.name] if text not in shown]
        assert not missing, f"missing in {shown}"
        assert {"Running count", "True count", "Cards left", "Edge next round", "Next bet"} <= set(shown)
        assert PLAY_MONEY_NOTE in shown

    def test_nothing_is_cut_or_overlaps(self, rendered):
        assert overflow(rendered, may_be_cut=(rendered.footer.status,)) == []

    def test_everything_is_readable(self, rendered):
        assert hard_to_read(rendered) == []

    def test_the_call_is_by_far_the_largest_text(self, rendered):
        others = [t for t in visible(rendered, type(rendered.band.word)) if t is not rendered.band.word]
        assert rendered.band.word.font().pixelSize() >= 1.25 * max(t.font().pixelSize() for t in others)

    def test_every_control_has_a_name_and_can_be_reached_with_the_arrow_keys(self, rendered):
        assert unnamed(rendered) == []
        wanted = set(visible(rendered, QAbstractButton))
        reached = set()
        rendered.setFocus()
        for _ in range(3 * len(wanted)):
            QTest.keyClick(rendered.focusWidget(), Qt.Key.Key_Right)
            reached.add(rendered.focusWidget())
        assert reached >= wanted, [b.accessibleName() for b in wanted - reached]

    def test_the_window_keeps_its_size(self, rendered):
        assert (rendered.width(), rendered.height()) == (300, 692)


def test_no_promise_about_the_next_card(panel, samples):
    """The app shows odds. It must never sound as if it knew what comes (SPEC, ground rule 1)."""
    for state in samples.values():
        panel.render(state)
        said = " ".join(
            [*texts(panel), *(b.accessibleName() for b in visible(panel, QAbstractButton))]
        ).lower()
        for word in ("predict", "will be", "is next", "comes next", "guarantee", "sure win", "due"):
            assert word not in said
    panel.render(samples["stand"])
    assert "Chance of each card next, in %" in texts(panel)


def test_nothing_breaks_with_extreme_values(panel, qapp):
    many = ["10", "A", "2", "3", "A", "2", "A", "A", "A", "4", "A", "A"]
    hands = tuple(hand(*many[:n], from_split=True, first_id=100 * n) for n in (12, 11, 10, 9))
    state = PanelState(
        mode=Mode.SCREEN,
        status="Unbelievablylongwordwithoutanyspaceinit " * 8,
        level=Level.ERROR,
        hands=hands,
        active_hand=3,
        dealer=cards(*["A", "A", "A", "A", "A", "A", "A", "2", "2", "2", "2"], first_id=1000, unsure={3}),
        others=cards(*(["10", "K"] * 40), first_id=2000, unsure={70, 77, 79}),
        next_card=(0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0),
        cards_left=1,
        running_count=-160,
        true_count=-1040.0,
        edge=EdgeEstimate(-0.7564, 1.3, "exact"),
        bet=BetAdvice(12_345_678.5, False, 0.2, 1.0, "A very long reason " * 12),
        question=ShuffleQuestion("An even longer reason to ask this question " * 12),
        questions_waiting=999,
        decisions_logged=1_234_567,
        ev_lost=123_456.789,
    )
    panel.render(state)
    qapp.processEvents()
    cut = overflow(panel, may_be_cut=(panel.footer.status, panel.question.reason))
    assert cut == []
    panel.render(replace(state, hands=(), dealer=(), others=(), question=None))
    assert overflow(panel, may_be_cut=(panel.footer.status, panel.band.detail)) == []
    panel.render(PanelState())  # and the emptiest state there is
    assert overflow(panel) == []


class TestSteady:
    """The eye finds things by their place, so places do not change while the numbers do."""

    def places(self, panel):
        parts = (panel.band, panel.options, panel.table, panel.odds, panel.figures, panel.footer)
        return [part.geometry() for part in parts]

    def test_from_the_first_card_to_the_answer(self, panel):
        ten, six = hand("10"), hand("10", "6")
        steps = [
            PanelState(),
            PanelState(hands=(replace(ten, status="waiting"),)),
            PanelState(hands=(replace(ten, status="waiting"),), dealer=cards("K", first_id=90)),
            PanelState(hands=(replace(six, pending=True),), dealer=cards("K", first_id=90)),
            sixteen_against_ten(),
        ]
        places = []
        for state in steps:
            panel.render(state)
            places.append(self.places(panel))
        assert all(place == places[0] for place in places)

    def test_the_answer_stays_while_it_is_refreshed(self, panel):
        """Another player gets a card: same decision, new odds. The advice must not blink."""
        state = sixteen_against_ten(others=cards("5", first_id=50))
        panel.render(state)
        before, places = texts(panel), self.places(panel)
        waiting = replace(state.hands[0], advice=None, pending=True)
        panel.render(replace(state, hands=(waiting,), others=cards("5", "9", first_id=50)))
        after = texts(panel)
        assert self.places(panel) == places
        assert "updating" in after
        assert [t for t in before if t not in after] == ["maths engine"]

    def test_an_old_answer_is_never_shown_for_new_cards(self, panel):
        panel.render(sixteen_against_ten())
        drawn = hand("10", "6", "2", pending=True)
        panel.render(PanelState(hands=(drawn,), dealer=cards("K", first_id=90)))
        assert panel.band.word.text() == "Thinking"
        assert not [t for t in texts(panel) if "0.536" in t or "0.541" in t]

    def test_no_widget_is_created_by_an_update(self, panel, samples):
        def widgets():
            return {id(w) for w in panel.findChildren(QAbstractButton)}

        for state in samples.values():
            panel.render(state)
        before = widgets()
        for state in samples.values():
            panel.render(state)
        assert widgets() == before


class TestPainted:
    def test_reports_the_version_once_it_is_on_the_screen(self, panel, qtbot):
        start = time.monotonic()
        with qtbot.waitSignal(panel.painted, timeout=2000) as painted:
            panel.render(sixteen_against_ten(version=7))
        version, when = painted.args
        assert version == 7
        assert start <= when <= time.monotonic()

    def test_only_the_newest_of_several_updates_is_reported(self, panel, qtbot):
        got = []
        panel.painted.connect(lambda version, _: got.append(version))
        for version in (1, 2, 3):
            panel.render(sixteen_against_ten(version=version))
        qtbot.wait(50)
        assert got == [3]

    def test_every_version_is_reported_even_if_nothing_else_changed(self, panel, qtbot):
        for version in (4, 5):
            with qtbot.waitSignal(panel.painted, timeout=2000) as painted:
                panel.render(sixteen_against_ten(version=version))
            assert painted.args[0] == version

    def test_repaints_without_an_update_are_not_reported(self, panel, qtbot):
        with qtbot.waitSignal(panel.painted, timeout=2000):
            panel.render(sixteen_against_ten(version=1))
        with qtbot.assertNotEmitted(panel.painted, wait=50):
            panel.repaint()

    def test_nothing_is_reported_while_the_panel_is_hidden(self, panel, qtbot):
        panel.hide()
        with qtbot.assertNotEmitted(panel.painted, wait=50):
            panel.render(sixteen_against_ten(version=9))
        with qtbot.waitSignal(panel.painted, timeout=2000) as painted:
            panel.show()
        assert painted.args[0] == 9


class TestHeader:
    @pytest.mark.parametrize(
        ("name", "command"),
        [
            ("Watch the screen", AppCommand.MODE_SCREEN),
            ("Enter cards by hand", AppCommand.MODE_MANUAL),
            ("Pause", AppCommand.TOGGLE_PAUSE),
            ("Show or hide the card pad", AppCommand.SHOW_PAD),
        ],
    )
    def test_buttons(self, panel, name, command):
        panel.render(PanelState(mode=Mode.SCREEN))
        QTest.mouseClick(key(panel, name), LEFT_BUTTON)
        assert panel.got == [command]

    def test_a_click_on_the_balance_or_the_bet_asks_to_change_it(self, panel):
        panel.render(PanelState(balance=10_000.0, stake=25.0))
        QTest.mouseClick(panel.figures.balance, LEFT_BUTTON)
        QTest.mouseClick(panel.figures.stake, LEFT_BUTTON)
        assert panel.got == [AppCommand.CORRECT_BALANCE, AppCommand.CHANGE_BET]

    def test_shows_the_money_and_whether_the_table_is_hot(self, panel, qapp):
        edge = EdgeEstimate(0.006, 1.3, "exact")
        panel.render(
            PanelState(balance=1_234_567.5, stake=500.0, last_round=LastRound(-1_000.0, 500.0), edge=edge)
        )
        qapp.processEvents()
        shown = texts(panel)
        assert {"Balance", "1,234,567.50", "Your bet", "500", "Last round", "−1,000", "Table", "Hot"} <= set(
            shown
        )
        assert overflow(panel, may_be_cut=(panel.footer.status,)) == []

    @pytest.mark.parametrize(
        "ask",
        [
            lambda: engine.next_round_edge((9, 0, 0, 0, 0, 0, 0, 0, 0, 2), Rules()),
            lambda: engine.advise(HandQuery((10, 6), 1, (0,) * 9 + (20,)), Rules()),
        ],
        ids=["hardly a card left", "a certain blackjack"],
    )
    def test_says_in_full_why_the_maths_has_no_answer(self, panel, qapp, ask):
        with pytest.raises(ValueError) as refusal:
            ask()
        panel.render(PanelState(level=Level.WARN, status=str(refusal.value)))
        qapp.processEvents()
        assert overflow(panel) == []

    def test_menu_offers_every_command_of_the_app(self, panel):
        actions = [a for a in panel.header.menu.actions() if not a.isSeparator()]
        for action in actions:
            action.trigger()
        assert panel.got == [
            AppCommand.MODE_SCREEN,
            AppCommand.MODE_MANUAL,
            AppCommand.COMPACT,
            AppCommand.TEST_ME,
            AppCommand.VOICE,
            AppCommand.REVIEW,
            AppCommand.REPORT,
            AppCommand.CALIBRATE,
            AppCommand.RETRAIN,
            AppCommand.SETTINGS,
            AppCommand.TRAINER_RULES,
            AppCommand.CORRECT_BALANCE,
            AppCommand.CHANGE_BET,
            AppCommand.PROBLEM,
            AppCommand.QUIT,
        ]
        assert all(a.text() for a in actions)

    def test_the_voice_is_offered_only_where_there_is_one(self, panel):
        (voice,) = [a for a in panel.header.menu.actions() if a.text() == "Say the move"]
        for state, seen, ticked in ((None, False, False), (False, True, False), (True, True, True)):
            panel.render(PanelState(voice=state))
            assert (voice.isVisible(), voice.isChecked()) == (seen, ticked)

    def test_the_menu_opens_by_mouse_and_by_keyboard(self, panel, qtbot):
        button = key(panel, "More")
        QTest.mouseClick(button, LEFT_BUTTON)
        qtbot.waitUntil(panel.header.menu.isVisible)
        panel.header.menu.close()
        button.setFocus()
        QTest.keyClick(button, Qt.Key.Key_Space)
        qtbot.waitUntil(panel.header.menu.isVisible)
        panel.header.menu.close()

    def test_the_lit_mode_follows_the_state_and_not_the_click(self, panel):
        panel.render(PanelState(mode=Mode.SCREEN))
        QTest.mouseClick(panel.header.manual_mode, LEFT_BUTTON)
        assert (panel.header.screen_mode.isChecked(), panel.header.manual_mode.isChecked()) == (True, False)
        panel.render(PanelState(mode=Mode.MANUAL))
        assert (panel.header.screen_mode.isChecked(), panel.header.manual_mode.isChecked()) == (False, True)

    def test_pause_becomes_resume(self, panel):
        panel.render(PanelState(mode=Mode.SCREEN, paused=True))
        QTest.mouseClick(key(panel, "Resume"), LEFT_BUTTON)
        assert panel.got == [AppCommand.TOGGLE_PAUSE]

    def test_no_pause_button_where_there_is_nothing_to_pause(self, panel):
        panel.render(PanelState(mode=Mode.MANUAL))
        assert not panel.header.pause.isVisible()
        panel.render(PanelState(mode=Mode.MANUAL, paused=True))
        assert panel.header.pause.isVisible(), "there must be a way out"

    @pytest.mark.parametrize("how", ["button", "keyboard"])
    def test_closing_the_panel_quits_the_app(self, panel, how):
        if how == "button":
            QTest.mouseClick(key(panel, "Quit (Ctrl+W)"), LEFT_BUTTON)
        else:
            QTest.keyClick(panel, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
        assert panel.got == [AppCommand.QUIT]


@pytest.mark.parametrize("how", ["panel.close", "app.quit"])
def test_quitting_happens_once_and_ends_the_app(how):
    """Qt closes all windows when an app quits, and closing the panel asks to quit. That must not go round."""
    code = f"""
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from blackjack_coach.interfaces import AppCommand
from blackjack_coach.ui import SidePanel, apply_theme
app = QApplication([])
app.setQuitOnLastWindowClosed(False)
apply_theme(app)
panel, got = SidePanel(), []
panel.command.connect(lambda command: (got.append(command.name), app.quit()))
panel.show()
QTimer.singleShot(20, {how})
print(app.exec(), got)
"""
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "0 ['QUIT']", done.stderr


class TestCorrectingACard:
    def chip(self, panel, name):
        return next(c for c in visible(panel, CardChip) if c.accessibleName() == name)

    def test_click_a_card_and_name_it(self, panel):
        panel.render(sixteen_against_ten())
        QTest.mouseClick(self.chip(panel, "You: 6"), LEFT_BUTTON)
        assert "Change this 6 to" in texts(panel)
        assert overflow(panel) == []
        QTest.mouseClick(panel.picker.ranks[11], LEFT_BUTTON)
        assert panel.got == [CorrectCard(2, "Q")]
        assert panel.odds.isVisible() and not panel.picker.isVisible()

    @pytest.mark.parametrize(
        ("chip", "card_id"), [("You: 10", 1), ("Dealer: K", 90), ("Others: 5, not sure", 51)]
    )
    def test_every_pile_can_be_corrected(self, panel, chip, card_id):
        panel.render(sixteen_against_ten(others=cards("9", "5", first_id=50, unsure={1})))
        QTest.mouseClick(self.chip(panel, chip), LEFT_BUTTON)
        QTest.mouseClick(panel.picker.not_a_card, LEFT_BUTTON)
        assert panel.got == [CorrectCard(card_id, None)]

    def test_by_keyboard(self, panel):
        panel.render(sixteen_against_ten())
        chip = self.chip(panel, "You: 6")
        chip.setFocus()
        QTest.keyClick(chip, Qt.Key.Key_Space)
        rank = panel.picker.ranks[0]
        rank.setFocus()
        QTest.keyClick(rank, Qt.Key.Key_Space)
        assert panel.got == [CorrectCard(2, "A")]

    def test_leave_it(self, panel):
        panel.render(sixteen_against_ten())
        QTest.mouseClick(self.chip(panel, "You: 6"), LEFT_BUTTON)
        QTest.mouseClick(panel.picker.keep, LEFT_BUTTON)
        assert panel.got == [] and panel.odds.isVisible()

    def test_updates_do_not_close_the_picker_but_a_new_round_does(self, panel):
        panel.render(sixteen_against_ten())
        QTest.mouseClick(self.chip(panel, "You: 6"), LEFT_BUTTON)
        panel.render(sixteen_against_ten(others=cards("9", first_id=50)))
        assert panel.picker.isVisible()
        panel.render(PanelState())
        assert not panel.picker.isVisible()
        panel.render(sixteen_against_ten())
        assert not panel.picker.isVisible(), "the old choice is forgotten"

    def test_an_unsure_card_is_marked_with_more_than_a_colour(self, panel, qapp):
        sure = sixteen_against_ten()
        view = hand("10", "6", unsure={1}, advice=sure.hands[0].advice)
        panel.render(replace(sure, hands=(view,)))
        chip = self.chip(panel, "You: 6, not sure")
        plain = self.chip(panel, "You: 10")
        assert chip.width() > plain.width(), "there is a question mark next to the rank"
        assert "check the marked card" in panel.band.detail.text()


class TestManners:
    def test_a_mouse_click_leaves_the_keyboard_where_it_was(self, panel):
        panel.render(sixteen_against_ten(mode=Mode.SCREEN))
        QTest.mouseClick(key(panel, "Pause"), LEFT_BUTTON)
        QTest.keyClick(panel.focusWidget(), Qt.Key.Key_5)
        QTest.keyClick(panel.focusWidget(), Qt.Key.Key_Space)  # must not press "Pause" again
        assert panel.got == [AppCommand.TOGGLE_PAUSE, AddCard(5)]

    def test_an_update_is_cheap(self, panel, samples, qapp):
        states = list(samples.values())
        panel.render(states[0])
        took = []
        for _ in range(5):
            for state in states:
                start = time.perf_counter()
                panel.render(state)
                took.append(1000 * (time.perf_counter() - start))
                qapp.processEvents()
        typical, slow = statistics.median(took), sorted(took)[math.floor(0.9 * len(took))]
        print(f"render: median {typical:.2f} ms, 90% under {slow:.2f} ms")
        assert typical < 10

    def test_an_update_touches_no_file_network_or_clock(self, panel, samples, qapp):
        """Anything that could block goes through one of these audit events."""
        heard = []
        watching = [True]

        def listen(event, args):
            if watching and event.split(".")[0] in (
                "open",
                "socket",
                "subprocess",
                "time",
                "os",
                "shutil",
                "sqlite3",
            ):
                heard.append((event, args))

        for state in samples.values():
            panel.render(state)  # whatever is loaded on first use is loaded now
        sys.addaudithook(listen)  # hooks cannot be removed, only told to be quiet
        for state in samples.values():
            panel.render(state)
        watching.clear()
        assert heard == []

    def test_the_ui_does_not_pull_in_engine_vision_or_learning(self):
        code = (
            "import sys, blackjack_coach.ui;"
            "print(*{m.split('.')[1] for m in sys.modules if m.startswith('blackjack_coach.')})"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
        )
        assert set(done.stdout.split()) <= {"config", "interfaces", "paths", "ui"}


def test_the_four_split_hands_show_their_own_advice(panel, samples):
    panel.render(samples["four-hands"])
    rows = [row for row in panel.table.mine if row.isVisible()]
    assert [(r.owner.text(), r.total.text(), r.tag.text()) for r in rows] == [
        ("Hand 1", "18", "Stand"),
        ("Hand 2", "11", "Double"),
        ("Hand 3", "15", "Hit"),
        ("Hand 4", "17", "Stand"),
    ]
    image = panel.grab().toImage()

    def edge(row):
        return image.pixelColor(row.mapTo(panel, QPoint(1, row.height() // 2)))

    lit = [edge(row) != edge(panel.table.dealer) for row in rows]
    assert lit == [False, True, False, False], "only the hand being played has the bar at its left"


def test_a_split_hand_is_picked_by_the_move_beside_it(panel, samples, qtbot):
    panel.render(samples["four-hands"])
    tag = key(panel, "Hand 3: Hit")
    assert tag.toolTip() == "Go to this hand"
    with qtbot.waitSignal(panel.command, timeout=1000) as said:
        tag.click()
    assert said.args == [PickHand(2)]


@pytest.mark.parametrize("status", ["done", "bust", "21"])
def test_a_split_hand_that_is_over_cannot_be_picked(panel, samples, qtbot, status):
    """There is nothing to see there, and the next card that is typed would go to it."""
    state = samples["four-hands"]
    over = replace(state.hands[0], status=status, advice=None)
    panel.render(replace(state, hands=(over, *state.hands[1:])))
    tag = panel.table.mine[0].tag
    assert not tag.isEnabled() and tag.toolTip() == ""
    with qtbot.assertNotEmitted(panel.command):
        tag.click()
    panel.render(state)
    assert tag.isEnabled()


def test_a_split_hand_that_i_have_not_answered_yet_says_so(panel, samples):
    state = samples["four-hands"]
    asked = tuple(replace(hand, hidden=True) for hand in state.hands)
    panel.render(replace(state, test_me=True, hands=asked))
    assert key(panel, "Hand 3: your move?").text() == "?"


class TestWhyTheMoveIsNotTheBooks:
    def state(self, basic, true_count=3.0):
        ready = sixteen_against_ten()
        view = ready.hands[0]
        answer = replace(view.advice, basic=basic)
        return replace(ready, hands=(replace(view, advice=answer),), true_count=true_count)

    def test_it_stands_above_the_options(self, panel, qapp):
        panel.render(self.state(Action.STAND))
        qapp.processEvents()
        assert "Basic strategy: stand. Count +3.0: hit." in texts(panel)
        assert "Average result of each option, in bets" not in texts(panel)
        assert overflow(panel, may_be_cut=(panel.footer.status,)) == []

    def test_and_goes_when_there_is_nothing_to_say(self, panel, qapp):
        panel.render(self.state(Action.STAND))
        panel.render(self.state(Action.HIT))
        qapp.processEvents()
        assert "Average result of each option, in bets" in texts(panel)
        assert not any(t.startswith("Basic strategy") for t in texts(panel))

    def test_the_longest_line_fits(self, panel, qapp):
        answer = advice(("8", "8"), "10", {Action.HIT: -0.4, Action.SURRENDER: -0.5}, source="engine")
        view = hand("8", "8", advice=replace(answer, basic=Action.SURRENDER))
        panel.render(PanelState(hands=(view,), dealer=cards("K", first_id=90), true_count=-12.5))
        qapp.processEvents()
        assert overflow(panel, may_be_cut=(panel.footer.status,)) == []
        assert any(t.endswith(": hit.") for t in texts(panel))


class TestTestMe:
    """The best move is held back until the user has said what they would do."""

    FIVE = {
        Action.SURRENDER: -0.5,
        Action.SPLIT: -0.508,
        Action.HIT: -0.549,
        Action.STAND: -0.562,
        Action.DOUBLE: -1.124,
    }

    def held_back(self, **more):
        ready = sixteen_against_ten(test_me=True)
        return replace(ready, hands=(replace(ready.hands[0], hidden=True, **more),))

    def eights(self):
        answer = advice(("8", "8"), "10", self.FIVE, insurance=0.05)
        view = hand("8", "8", advice=answer, hidden=True)
        return PanelState(test_me=True, hands=(view,), dealer=cards("K", first_id=90))

    def moves(self, panel):
        return {k.text(): k.geometry() for k in panel.options.keys if not k.isHidden()}

    def test_the_moves_are_keys_and_no_number_gives_the_answer_away(self, panel):
        panel.render(self.held_back())
        assert list(self.moves(panel)) == ["Hit", "Stand", "Double"]  # not by what they are worth
        assert all(row.isHidden() for row in panel.options.rows)
        shown = texts(panel)
        assert "Your move?" in shown and "Tap what you would do" in shown
        assert not any("0.5" in text or "61.6" in text or "23.0" in text for text in shown)
        assert overflow(panel) == []

    def test_every_move_has_its_own_place(self, panel):
        panel.render(self.eights())
        five = self.moves(panel)
        assert list(five) == ["Hit", "Stand", "Double", "Split", "Surrender"]
        assert panel.insurance.isHidden()  # to take it or not is said afterwards, too
        assert overflow(panel) == [] and hard_to_read(panel) == []
        height = panel.options.height()
        panel.render(replace(self.eights(), hands=(replace(self.eights().hands[0], hidden=False),)))
        assert panel.options.height() == height and not panel.insurance.isHidden()
        panel.render(self.held_back())
        three = self.moves(panel)
        assert all(three[move] == five[move] for move in three)

    def test_a_tap_is_an_answer(self, panel):
        panel.render(self.held_back())
        QTest.mouseClick(key(panel, "I would stand"), LEFT_BUTTON)
        assert panel.got == [AnswerMove(Action.STAND)]

    def test_after_the_answer_the_numbers_are_back_with_what_was_said(self, panel):
        guess = Guess(Action.DOUBLE, Action.HIT, 0.536)
        ready = sixteen_against_ten(test_me=True, score=(0, 1))
        panel.render(replace(ready, hands=(replace(ready.hands[0], guess=guess),)))
        assert self.moves(panel) == {}
        shown = texts(panel)
        assert "Hit" in shown and "You said double. Hit is 0.536 better." in shown
        assert "Test me: 0 of 1 right" in shown
        assert overflow(panel) == []

    def test_what_was_shown_before_does_not_show_while_the_maths_is_busy(self, panel):
        panel.render(self.held_back())
        panel.render(self.held_back(advice=None, pending=True))  # another player's card
        assert list(self.moves(panel)) == ["Hit", "Stand", "Double"]
        assert not any("0.5" in text for text in texts(panel))

    def test_a_split_hand_that_is_not_answered_shows_no_move(self, panel):
        ready = sixteen_against_ten(test_me=True)
        other = replace(ready.hands[0], hidden=True, from_split=True)
        panel.render(replace(ready, hands=(replace(ready.hands[0], from_split=True), other)))
        assert key(panel, "Left: Hit").text() == "Hit"
        assert key(panel, "Right: your move?").text() == "?"

    def test_the_menu_shows_whether_it_is_on(self, panel):
        item = next(a for a in panel.header.menu.actions() if a.text() == "Test me")
        panel.render(PanelState(test_me=True))
        assert item.isCheckable() and item.isChecked()
        panel.render(PanelState())
        assert not item.isChecked()
