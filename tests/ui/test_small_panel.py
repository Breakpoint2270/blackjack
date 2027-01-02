"""The small panel: the move, the count and the bet in a third of the room, and nothing that needs the user is lost."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton

from blackjack_coach.app import eyes
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    AnswerMove,
    AppCommand,
    CorrectCard,
    EdgeEstimate,
    LastRound,
    Level,
    Mode,
    PanelState,
    ShuffleQuestion,
    Zone,
)
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import panel_samples
from blackjack_coach.ui.sections import PLAY_MONEY_NOTE

from .builders import advice, cards, hand, sixteen_against_ten
from .inspection import hard_to_read, key, overflow, texts, unnamed, visible

LEFT_BUTTON = Qt.MouseButton.LeftButton
LARGE, SMALL = (300, 692), (300, 238)
OUT_OF_SIGHT = (
    "The table is out of sight. I am looking for it. If it looks different now, choose it again in the menu."
)

#: The longest ones.
WARNINGS = [
    eyes._ANOTHER_TABLE,
    eyes._WRONG_BOXES,
    "The screen cannot be captured (XGetImage() failed).",
    "One of my windows covers part of the table. Please move it aside.",
    "The balance could not be saved: No space left on device",
    "12 decisions cannot be saved for now. Is the disk full? I will go on trying.",
]


@pytest.fixture
def panel(shown):
    panel = shown(SidePanel())
    panel.got = []
    panel.command.connect(panel.got.append)
    return panel


@pytest.fixture(scope="module")
def samples(themed):
    return panel_samples()


def small(state, **more):
    return replace(state, compact=True, **more)


def size(panel):
    return panel.width(), panel.height()


def test_every_state_fits_and_can_be_read(panel, samples, qapp, subtests):
    for name, state in samples.items():
        with subtests.test(name):
            panel.render(state)
            word = panel.band.word.text()
            panel.render(small(state))
            qapp.processEvents()
            assert size(panel) == SMALL
            assert panel.band.word.text() == word
            assert overflow(panel, may_be_cut=(panel.footer.status,)) == []
            assert hard_to_read(panel) == [] and unnamed(panel) == []


def test_the_count_the_edge_and_the_bet_are_there(panel, samples):
    panel.render(small(samples["stand"]))
    shown = texts(panel)
    wanted = {"Running count", "+9", "True count", "+1.9", "Edge next round", "+0.53%", "Next bet", "20"}
    assert wanted | {"Balance", "10,250", "Last round", "+25"} <= set(shown)
    assert "16 against 10" in shown and "EV −0.555" in shown
    assert PLAY_MONEY_NOTE in shown


def test_what_does_not_fit_is_away_and_comes_back(panel, samples):
    state = samples["stand"]
    panel.render(state)
    large = [(type(w), w.accessibleName(), w.geometry()) for w in visible(panel, QAbstractButton)]
    said = texts(panel)
    panel.render(small(state))
    assert not any(part.isVisible() for part in (panel.options, panel.table, panel.odds, panel.insurance))
    panel.render(state)
    assert size(panel) == LARGE
    assert texts(panel) == said
    assert [
        (type(w), w.accessibleName(), w.geometry())
        for w in visible(panel, QAbstractButton)
        if "anel" not in w.accessibleName()
    ] == [one for one in large if "anel" not in one[1]]


def test_every_control_can_be_reached_with_the_arrow_keys(panel, samples):
    for name in ("stand", "question", "test-me", "total-question"):
        panel.render(small(samples[name]))
        wanted, reached = set(visible(panel, QAbstractButton)), set()
        panel.setFocus()
        for _ in range(3 * len(wanted)):
            QTest.keyClick(panel.focusWidget(), Qt.Key.Key_Right)
            reached.add(panel.focusWidget())
        assert reached >= wanted, name


class TestWhatNeedsTheUser:
    def test_a_question_is_asked_at_once_and_answered_with_one_click(self, panel, samples, qtbot):
        state = samples["question"]
        panel.render(small(state))
        assert "Which card is this?" in texts(panel) and "2 more to ask" in texts(panel)
        qtbot.wait(400)  # a click may not hit a question that has just turned up
        QTest.mouseClick(key(panel, "9, 71%"), LEFT_BUTTON)
        assert panel.got == [CorrectCard(3, "9")]
        panel.render(small(state, question=None))
        assert "Running count" in texts(panel) and size(panel) == SMALL

    def test_test_me_has_its_keys(self, panel, samples):
        panel.render(small(samples["test-me"]))
        shown = texts(panel)
        assert "Your move?" in shown and "Tap what you would do" in shown
        assert not any("0.5" in text for text in shown)
        QTest.mouseClick(key(panel, "I would stand"), LEFT_BUTTON)
        assert panel.got == [AnswerMove(Action.STAND)]

    def test_the_score_of_test_me(self, panel, samples):
        panel.render(small(samples["test-me-answered"]))
        assert "Test me: 7 of 10 right" in texts(panel)

    def test_my_move_comes_before_a_question_about_something_else(self, panel, samples):
        state = small(samples["test-me"], question=ShuffleQuestion("The shoe looks full again."))
        panel.render(state)
        assert panel.options.isVisible() and not panel.question.isVisible()
        answered = replace(state, hands=(replace(state.hands[0], hidden=False),))
        panel.render(answered)
        assert panel.question.isVisible() and not panel.options.isVisible()

    def test_a_question_about_the_cards_of_the_decision_comes_before_my_move(self, panel, samples):
        state = samples["question"]
        panel.render(small(state, hands=(replace(state.hands[0], hidden=True),), test_me=True))
        assert panel.question.isVisible() and not panel.options.isVisible()

    @pytest.mark.parametrize(
        ("name", "said"),
        [
            ("insurance-good", "Take insurance first. 19 against an ace"),
            ("insurance-bad", "Skip insurance. 19 against an ace"),
            ("blackjack-ace", "Skip insurance. Nothing to decide"),
        ],
    )
    def test_insurance_is_said_with_the_call(self, panel, samples, name, said):
        panel.render(small(samples[name]))
        assert panel.band.detail.text() == said
        panel.render(samples[name])
        assert "insurance" not in panel.band.detail.text()

    def test_nothing_is_said_about_insurance_while_my_move_is_awaited(self, panel):
        answer = advice(("10", "9"), "A", {Action.HIT: -0.7, Action.STAND: 0.2}, insurance=0.05)
        view = hand("10", "9", advice=answer, hidden=True)
        panel.render(PanelState(compact=True, test_me=True, hands=(view,), dealer=cards("A", first_id=90)))
        assert not any("nsurance" in text for text in texts(panel))

    def test_a_warning_has_two_lines(self, panel):
        warning = "One of my windows covers part of the table. Please move it aside."
        panel.render(sixteen_against_ten(compact=True, level=Level.WARN, status=warning))
        assert warning in texts(panel) and not panel.footer.status.is_cut()

    @pytest.mark.parametrize("name", ["question", "round-question", "total-question", "test-me"])
    @pytest.mark.parametrize("level", [Level.WARN, Level.ERROR])
    def test_a_warning_is_said_with_the_call_while_something_is_asked(self, panel, samples, name, level):
        """The line for it has to make room for the question, and nobody has to answer that."""
        state = small(samples[name])
        panel.render(state)
        before = panel.band.detail.text()
        warning = {"level": level, "status": OUT_OF_SIGHT}
        panel.render(replace(state, **warning))
        assert panel.band.detail.text() == f"The table is out of sight. {before}"
        assert not panel.band.detail.is_cut() and overflow(panel) == []
        panel.render(replace(state, compact=False, **warning))
        assert panel.band.detail.text() == before and OUT_OF_SIGHT in texts(panel)

    def test_a_warning_is_said_only_once(self, panel, samples):
        state = small(samples["question"], question=None, level=Level.ERROR, status=OUT_OF_SIGHT)
        panel.render(state)
        assert OUT_OF_SIGHT in texts(panel) and "out of sight" not in panel.band.detail.text()
        between = replace(state, hands=(), dealer=(), others=(), question=samples["question"].question)
        panel.render(between)
        assert panel.band.detail.text() == OUT_OF_SIGHT, "the call says all of it already"

    def test_what_is_no_warning_waits_until_the_question_is_answered(self, panel, samples):
        state = samples["question"]
        panel.render(small(state, status="Your 10 is a 9 now.", level=Level.OK))
        assert not any("now" in text for text in texts(panel))

    @pytest.mark.parametrize("what", ["_OUT_OF_SIGHT", "_ANOTHER_TABLE", "_WRONG_BOXES", "_FAILED"])
    def test_what_keeps_the_app_from_seeing_fits_above_a_question(self, panel, samples, what):
        """Even beside the longest line that there is about a hand."""
        state = small(samples["fullest"], level=Level.ERROR, status=getattr(eyes, what))
        panel.render(state)
        said = panel.band.detail
        assert (
            getattr(eyes, what).startswith(said.text().split(". ")[0])
            and "Hand 3: 15 against 7" in said.text()
        )
        assert not said.is_cut()

    @pytest.mark.parametrize("warning", WARNINGS)
    @pytest.mark.parametrize("hands", [1, 2, 4])
    def test_no_warning_hides_that_a_card_of_mine_has_to_be_checked(self, panel, samples, warning, hands):
        """Nor what to do about insurance. If all of it does not fit, it is said in fewer words."""
        insurance = -0.05 if hands == 1 else None
        answer = advice(("10", "6"), "A", {Action.HIT: -0.5, Action.STAND: -0.6}, insurance=insurance)
        view = hand("10", "6", unsure={1}, advice=answer, from_split=hands > 1)
        state = PanelState(
            compact=True,
            hands=(view,) * hands,
            active_hand=hands - 1,
            dealer=cards("A", first_id=90),
            question=samples["question"].question,
            level=Level.WARN,
            status=warning,
        )
        panel.render(state)
        said = panel.band.detail.text()
        assert said.startswith(" ".join(warning.split()[:5])) and not panel.band.detail.is_cut()
        assert "heck the marked card" in said
        assert ("Skip insurance." if hands == 1 else ("Right hand: " if hands == 2 else "Hand 4: ")) in said
        panel.render(replace(state, level=Level.OK, status=""))
        assert "16 against an ace, check the marked card" in panel.band.detail.text(), "there is room"
        assert not panel.band.detail.is_cut()

    def test_why_the_best_move_is_not_basic_strategy(self, panel):
        answer = replace(
            advice(("10", "6"), "10", {Action.HIT: -0.56, Action.STAND: -0.55}), basic=Action.HIT
        )
        state = PanelState(
            compact=True,
            mode=Mode.SCREEN,
            hands=(hand("10", "6", advice=answer),),
            dealer=cards("K", first_id=90),
            true_count=2.1,
        )
        panel.render(state)
        why = "Basic strategy: hit. Count +2.1: stand."
        assert why in texts(panel) and not panel.footer.status.is_cut()
        panel.render(replace(state, status="The table has moved. I am following it."))
        assert why not in texts(panel) and "The table has moved. I am following it." in texts(panel)


def test_large_amounts_are_written_smaller(panel, qapp):
    panel.render(
        PanelState(
            compact=True,
            balance=12_345_678.5,
            stake=500.0,
            last_round=LastRound(-1_234_567.0, 500.0),
            running_count=-160,
            true_count=-1040.0,
            edge=EdgeEstimate(-0.7564, 1.3, "exact"),
        )
    )
    qapp.processEvents()
    assert overflow(panel) == []


class TestTheWayThereAndBack:
    def test_a_button_and_the_menu_ask_for_it(self, panel, samples):
        panel.render(samples["stand"])
        QTest.mouseClick(key(panel, "Small panel"), LEFT_BUTTON)
        item = next(a for a in panel.header.menu.actions() if a.text() == "Small panel")
        item.trigger()
        assert panel.got == [AppCommand.COMPACT] * 2
        assert size(panel) == LARGE, "a click only asks"
        panel.render(small(samples["stand"]))
        assert item.isCheckable() and item.isChecked()
        QTest.mouseClick(key(panel, "Full panel"), LEFT_BUTTON)
        assert panel.got == [AppCommand.COMPACT] * 3

    def test_a_click_on_the_last_round_opens_it_in_the_full_panel(self, panel, samples):
        state = samples["stand"]
        panel.render(small(state))
        QTest.mouseClick(panel.figures.last, LEFT_BUTTON)
        assert panel.got == [AppCommand.COMPACT]
        panel.render(state)
        assert panel.past.isVisible()

    def test_what_was_open_is_put_away(self, panel, samples):
        state = samples["stand"]
        panel.render(state)
        panel.table.add.emit(Zone.DEALER, None)
        panel.render(small(state))
        QTest.keyClick(panel, Qt.Key.Key_5)
        assert panel.got == [AddCard(5)], "a card typed goes to where the pad points"
        panel.render(state)
        assert panel.odds.isVisible() and not panel.adding.isVisible()


class TestPlace:
    def area(self, panel):
        return panel.screen().availableGeometry()

    def test_the_corner_stays_where_it_is(self, panel, samples):
        state, area = samples["stand"], self.area(panel)
        for y in (area.top() + 12, area.bottom() + 1 - 692 - 12):
            panel.places.clear()
            panel.move(area.right() - 320, y)
            at_the_top = y < area.center().y() - 346
            panel.render(small(state))
            assert panel.x() == area.right() - 320
            assert panel.y() == (y if at_the_top else y + 692 - 238)
            panel.render(state)
            assert panel.pos() == QPoint(area.right() - 320, y)

    def test_each_of_the_two_goes_back_to_where_it_was(self, panel, samples):
        state = samples["stand"]
        panel.move(40, 30)
        panel.render(small(state))
        panel.move(400, 420)
        panel.render(state)
        assert panel.pos() == QPoint(40, 30)
        panel.render(small(state))
        assert panel.pos() == QPoint(400, 420)

    def test_what_gave_way_for_now_goes_back_to_its_own_place(self, panel, samples):
        """It was made small while it stood aside."""
        state = samples["stand"]
        panel.move(40, 30)
        panel.give_way(QPoint(300, 30))
        panel.render(small(state))
        assert panel.own_place == panel.pos() == QPoint(40, 30), "the corner that it had as its own"
        panel.move(400, 420)
        panel.give_way(QPoint(40, 30))
        panel.render(state)
        assert panel.own_place == panel.pos() == QPoint(40, 30)
        panel.render(small(state))
        assert panel.pos() == QPoint(400, 420)

    def test_the_full_panel_does_not_hang_out_of_the_screen(self, panel, samples):
        area = self.area(panel)
        panel.render(small(samples["stand"]))
        panel.places.clear()
        panel.move(area.left() + 50, area.center().y() - 119)
        panel.render(samples["stand"])
        assert panel.y() >= area.top() and (panel.geometry().bottom() <= area.bottom() or area.height() < 692)

    def test_a_move_just_before_is_reported_for_the_right_one(self, panel, samples):
        got = []
        panel.moved.connect(lambda x, y: got.append((panel.small, x, y)))
        panel.move(44, 33)
        panel.render(small(samples["stand"]))
        assert got == [(False, 44, 33)]
