"""The question inside the panel: quick to answer, hard to answer by accident."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton

from blackjack_coach.interfaces import (
    FACE_LABELS,
    AddCard,
    AnswerRound,
    AnswerSameCard,
    AnswerShuffle,
    AppCommand,
    CardQuestion,
    CardView,
    CorrectCard,
    LeaveTotal,
    PanelState,
    RoundQuestion,
    SameCardQuestion,
    ShuffleQuestion,
    TotalQuestion,
    Zone,
)
from blackjack_coach.ui import question
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import card_corner

from .builders import cards, sixteen_against_ten
from .inspection import hard_to_read, key, overflow, texts, visible

LEFT_BUTTON = Qt.MouseButton.LeftButton
UNSURE = CardQuestion(7, "9", (("9", 0.71), ("8", 0.16), ("6", 0.07), ("3", 0.02)))


@pytest.fixture
def clock(monkeypatch):
    """The time as the question card sees it, moved by hand."""

    class Clock:
        now = 100.0

        def monotonic(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(question, "time", clock)
    return clock


@pytest.fixture
def panel(shown, clock):
    panel = shown(SidePanel())
    panel.got = []
    panel.command.connect(panel.got.append)

    def ask(asked, waiting=0):
        panel.render(sixteen_against_ten(question=asked, questions_waiting=waiting))
        clock.now += 1  # the user has seen it

    panel.ask = ask
    return panel


def names(panel):
    return [b.accessibleName() for b in visible(panel.question, QAbstractButton)]


def test_the_best_guesses_come_first_with_their_chance(panel):
    panel.ask(replace(UNSURE, picture=card_corner("9")), waiting=2)
    assert names(panel)[:3] == ["9, 71%", "8, 16%", "6, 7%"]
    assert "2 more to ask" in texts(panel)
    assert not panel.odds.isVisible()
    assert overflow(panel) == [] and hard_to_read(panel) == []


def test_every_rank_is_offered_once(panel):
    panel.ask(UNSURE)
    offered = [name.split(",")[0] for name in names(panel)]
    assert sorted(offered) == sorted([*FACE_LABELS, "Not a card"])


@pytest.mark.parametrize(
    "name", ["9, 71%", "8, 16%", "6, 7%", *(["A", "2", "3", "4", "5", "7", "10", "J", "Q", "K"])]
)
def test_each_rank_answers_with_that_rank(panel, name):
    panel.ask(UNSURE)
    QTest.mouseClick(key(panel.question, name), LEFT_BUTTON)
    assert panel.got == [CorrectCard(7, name.split(",")[0])]


def test_not_a_card(panel):
    panel.ask(UNSURE)
    QTest.mouseClick(key(panel.question, "Not a card"), LEFT_BUTTON)
    assert panel.got == [CorrectCard(7, None)]


@pytest.mark.parametrize(("name", "shuffled"), [("Yes, shuffled", True), ("No", False)])
def test_shuffle(panel, name, shuffled):
    panel.ask(ShuffleQuestion("300 cards are out, more than usual."))
    assert {"Was the shoe shuffled?", "300 cards are out, more than usual."} <= set(texts(panel))
    assert names(panel) == ["Yes, shuffled", "No"]
    QTest.mouseClick(key(panel, name), LEFT_BUTTON)
    assert panel.got == [AnswerShuffle(shuffled)]


@pytest.mark.parametrize(("name", "same"), [("Yes, the same", True), ("No, new", False)])
def test_same_round(panel, name, same):
    panel.ask(ShuffleQuestion("300 cards are out, more than usual."))
    panel.ask(RoundQuestion("Counted before: 10 4 against 9."))
    assert {"Is it still the same round?", "Counted before: 10 4 against 9."} <= set(texts(panel))
    assert names(panel) == ["Yes, the same", "No, new"]
    QTest.mouseClick(key(panel, name), LEFT_BUTTON)
    assert panel.got == [AnswerRound(same)]
    assert overflow(panel) == [] and hard_to_read(panel) == []


@pytest.mark.parametrize(("name", "same"), [("Yes, the same", True), ("No, another", False)])
def test_same_card(panel, name, same):
    panel.ask(SameCardQuestion(7, "5", Zone.DEALER))
    said = texts(panel)
    assert "The card you added?" in said
    assert any("5" in text and "dealer" in text for text in said), said
    assert overflow(panel) == [] and hard_to_read(panel) == []
    QTest.mouseClick(key(panel, name), LEFT_BUTTON)
    assert panel.got == [AnswerSameCard(7, same)]


@pytest.mark.parametrize(("zone", "place"), [(Zone.PLAYER, "your"), (Zone.OTHER, "others")])
def test_same_card_says_where_it_turned_up(panel, zone, place):
    panel.ask(SameCardQuestion(7, "5", zone))
    assert any(place in text for text in texts(panel)), texts(panel)
    assert overflow(panel) == []


def test_among_the_others_both_count_until_it_is_said(panel):
    panel.ask(SameCardQuestion(7, "8", Zone.OTHER))
    said = " ".join(texts(panel))
    assert "an 8" in said and "Both count" in said and "counted once" not in said
    assert overflow(panel) == [] and hard_to_read(panel) == []
    panel.ask(SameCardQuestion(8, "8", Zone.DEALER))
    assert any("counted once" in text for text in texts(panel))


TEN_TWO = (CardView(1, "10"), CardView(3, "2"))


@pytest.mark.parametrize(
    ("zone", "fix", "reason", "yes"),
    [
        (Zone.PLAYER, AddCard(5, Zone.PLAYER, 0), "Your 10 and 2 make 12. Was a 5 missed?", "Add a 5"),
        (Zone.DEALER, AddCard(8, Zone.DEALER), "The dealer's 10 and 2 make 12. Was an 8 missed?", "Add an 8"),
        (Zone.OTHER, AddCard(1, Zone.OTHER), "Another player's 10 and 2 make 12. Was an ace missed?", "Add an ace"),
        (Zone.PLAYER, CorrectCard(3, "7"), "Your 10 and 2 make 12. Is the 2 a 7?", "It is a 7"),
        (Zone.PLAYER, CorrectCard(3, None), "Your 10 and 2 make 12. Was the 2 counted twice?", "Take it out"),
    ],
)  # fmt: skip
def test_a_total_that_does_not_fit(panel, zone, fix, reason, yes):
    panel.ask(TotalQuestion(zone, TEN_TWO, "17", fix))
    assert {"The table says 17", reason} <= set(texts(panel))
    assert names(panel) == [yes, "Leave it"]
    assert overflow(panel) == [] and hard_to_read(panel) == []
    QTest.mouseClick(key(panel.question, yes), LEFT_BUTTON)
    assert panel.got == [fix]


def test_the_cards_may_be_right_whatever_the_table_says(panel):
    panel.ask(TotalQuestion(Zone.PLAYER, TEN_TWO, "17", AddCard(5, Zone.PLAYER, 0)))
    QTest.mouseClick(key(panel.question, "Leave it"), LEFT_BUTTON)
    assert panel.got == [LeaveTotal(1)]


def test_a_total_that_nothing_explains(panel):
    cards = (CardView(1, "A"), CardView(2, "3"), CardView(4, "4"))
    panel.ask(TotalQuestion(Zone.PLAYER, cards, "13"))
    reason = "Your A, 3 and 4 make 8/18. If one of these cards is wrong, click it above."
    assert {"The table says 13", reason} <= set(texts(panel)) and names(panel) == ["Leave it"]
    panel.ask(TotalQuestion(Zone.DEALER, cards[:1], "13", past=True))
    reason = "The dealer's A made 1/11 in the last round. If that is wrong, click Last round to change it."
    assert {"The table said 13", reason} <= set(texts(panel)) and names(panel) == ["Leave it"]
    assert overflow(panel) == []


def test_the_small_panel_has_no_cards_to_click(panel, clock):
    """It opens the full one for that."""

    def show(state):
        panel.render(state)
        clock.now += 1

    cards = (CardView(1, "A"), CardView(2, "3"), CardView(4, "4"))
    small = PanelState(compact=True, question=TotalQuestion(Zone.PLAYER, cards, "13"))
    show(small)
    reason = "Your A, 3 and 4 make 8/18. If one of these cards is wrong, click it in the full panel."
    assert {"The table says 13", reason} <= set(texts(panel))
    assert names(panel) == ["Open the full panel", "Leave it"] and overflow(panel) == []
    QTest.mouseClick(key(panel.question, "Open the full panel"), LEFT_BUTTON)
    assert panel.got == [AppCommand.COMPACT]
    show(replace(small, compact=False))
    assert names(panel) == ["Leave it"] and "click it above" in " ".join(texts(panel))

    show(replace(small, question=TotalQuestion(Zone.DEALER, cards[:1], "13", past=True)))
    reason = "The dealer's A made 1/11 in the last round. If that is wrong, change it under Last round in the full panel."
    assert reason in texts(panel) and names(panel) == ["Open the full panel", "Leave it"]
    assert overflow(panel) == []


def test_a_total_of_the_last_round(panel):
    panel.ask(TotalQuestion(Zone.DEALER, TEN_TWO, "22", AddCard(10, Zone.DEALER, None, 7), past=True))
    reason = "The dealer's 10 and 2 made 12 in the last round. Was a 10 missed?"
    assert {"The table said 22", reason} <= set(texts(panel))
    assert names(panel) == ["Add a 10", "Leave it"]


def test_a_total_beside_a_long_hand(panel):
    cards = tuple(
        CardView(n, label) for n, label in enumerate(["A", "2", "A", "2", "A", "3", "A", "2", "3", "4"])
    )
    panel.ask(TotalQuestion(Zone.OTHER, cards, "10/20", CorrectCard(9, "3"), past=True), waiting=3)
    assert overflow(panel) == []


def test_by_keyboard(panel):
    panel.ask(UNSURE)
    guess = key(panel.question, "8, 16%")
    guess.setFocus()
    QTest.keyClick(guess, Qt.Key.Key_Space)
    assert panel.got == [CorrectCard(7, "8")]


@pytest.mark.parametrize(
    ("candidates", "first_keys"),
    [
        ((), ["9, best guess"]),
        ((("9", 0.97),), ["9, 97%"]),
        ((("junk", 0.5), ("9", 0.3), ("6", 0.2)), ["9, 30%", "6, 20%"]),
    ],
)
def test_few_or_odd_guesses(panel, candidates, first_keys):
    """The recogniser may offer nothing, or "this is no rank at all" as a guess."""
    panel.ask(CardQuestion(7, "9", candidates))
    got = names(panel)
    assert got[: len(first_keys)] == first_keys
    assert sorted(n.split(",")[0] for n in got) == sorted([*FACE_LABELS, "Not a card"])
    assert overflow(panel) == []


class TestPicture:
    def test_is_shown_in_its_true_colours(self, panel, qapp):
        red = np.zeros((40, 30, 3), np.uint8)
        red[:, :, 2] = 255  # BGR
        panel.ask(replace(UNSURE, picture=red))
        shot = panel.question.grab().toImage()
        centre = panel.question._picture_box.center() * shot.devicePixelRatio()
        assert shot.pixelColor(centre.toPoint()).getRgb()[:3] == (255, 0, 0)

    @pytest.mark.parametrize("picture", [None, np.zeros((0, 0, 3), np.uint8)])
    def test_a_missing_picture_is_no_problem(self, panel, picture, qtlog):
        panel.ask(replace(UNSURE, picture=picture))
        panel.grab()
        assert [r.message for r in qtlog.records] == []

    def test_a_view_into_a_larger_frame_works(self, panel):
        """A cut-out of a captured frame is not contiguous in memory."""
        frame = np.zeros((200, 300, 3), np.uint8)
        frame[50:90, 100:130] = (10, 200, 30)
        panel.ask(replace(UNSURE, picture=frame[50:90, 100:130]))
        shot = panel.question.grab().toImage()
        centre = panel.question._picture_box.center() * shot.devicePixelRatio()
        assert shot.pixelColor(centre.toPoint()).getRgb()[:3] == (30, 200, 10)


class TestNoAccidents:
    """The next question appears in the same place as the last one, under a finger that may still click."""

    def test_a_double_click_answers_only_one_question(self, panel, clock):
        panel.ask(UNSURE, waiting=1)
        spot = key(panel.question, "9, 71%")
        QTest.mouseClick(spot, LEFT_BUTTON)
        panel.render(sixteen_against_ten(question=replace(UNSURE, card_id=8)))
        clock.now += 0.15
        QTest.mouseClick(spot, LEFT_BUTTON)
        assert panel.got == [CorrectCard(7, "9")]
        clock.now += 0.3
        QTest.mouseClick(spot, LEFT_BUTTON)
        assert panel.got == [CorrectCard(7, "9"), CorrectCard(8, "9")]

    def test_the_same_answer_is_not_sent_twice(self, panel, clock):
        panel.ask(UNSURE)
        spot = key(panel.question, "9, 71%")
        QTest.mouseClick(spot, LEFT_BUTTON)
        clock.now += 0.1
        QTest.mouseClick(spot, LEFT_BUTTON)
        assert panel.got == [CorrectCard(7, "9")]

    def test_an_update_does_not_make_the_buttons_deaf(self, panel):
        panel.ask(UNSURE)
        panel.render(sixteen_against_ten(question=UNSURE, others=cards("5", first_id=50)))
        QTest.mouseClick(key(panel.question, "9, 71%"), LEFT_BUTTON)
        assert panel.got == [CorrectCard(7, "9")]

    def test_a_question_never_takes_the_keyboard(self, panel):
        before = panel.focusWidget()
        panel.ask(UNSURE)
        assert panel.focusWidget() is before


def test_no_question_no_paper(panel):
    panel.ask(UNSURE)
    panel.render(PanelState())
    assert not panel.question.isVisible() and panel.odds.isVisible()


def test_correcting_another_card_comes_first(panel):
    """The user clicked a card on purpose: show that, the question waits behind it."""
    panel.ask(UNSURE)
    chip = next(c for c in panel.table.mine[0]._chips if c.accessibleName() == "You: 6")
    QTest.mouseClick(chip, LEFT_BUTTON)
    assert panel.picker.isVisible() and not panel.question.isVisible()
    QTest.mouseClick(panel.picker.ranks[3], LEFT_BUTTON)
    assert panel.got == [CorrectCard(2, "4")]
    assert panel.question.isVisible()
