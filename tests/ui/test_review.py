"""The review window: it says what cost most, and asks for those hands once more without giving the answer away."""

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton

from blackjack_coach.interfaces import Action, AnswerMove, ForgetDecisions, Review, ReviewState
from blackjack_coach.ui import review_words as words
from blackjack_coach.ui import theme
from blackjack_coach.ui.review import ReviewWindow
from blackjack_coach.ui.samples import review_samples
from blackjack_coach.ui.sections import OptionRow
from blackjack_coach.ui.wording import MOVE_NAMES

from .inspection import hard_to_read, key, overflow, texts, unnamed, visible

LEFT_BUTTON = Qt.MouseButton.LeftButton
SAMPLES = review_samples()
NORMAL = SAMPLES["normal"]


@pytest.fixture
def window(shown):
    return shown(ReviewWindow())


@pytest.fixture
def told(window):
    """Every command of the window."""
    found = []
    window.command.connect(found.append)
    return found


def click(button: QAbstractButton) -> None:
    assert button.isVisible() and button.isEnabled()
    QTest.mouseClick(button, LEFT_BUTTON)


def asked(window):
    """The decision that the practice is about at the moment."""
    return window.practice.question.record


def answer(window, move: Action) -> None:
    """Say what I would do."""
    if move is Action.INSURANCE or words.is_insurance(asked(window)):
        click(key(window, "Take insurance" if move is Action.INSURANCE else "No insurance"))
    else:
        click(key(window, f"I would {MOVE_NAMES[move].lower()}"))


def answer_right(window) -> None:
    answer(window, asked(window).best)


def answer_wrong(window) -> None:
    record = asked(window)
    answer(window, min(record.evs, key=record.evs.get))


def same(one, two) -> bool:
    return (one.t, one.shoe, one.round, one.hand) == (two.t, two.shoe, two.round, two.hand)


class TestEveryState:
    @pytest.fixture(params=[(name, whole) for name in SAMPLES for whole in (True, False)], ids=str)
    def rendered(self, request, window, qapp, qtlog):
        name, whole = request.param
        window.render(SAMPLES[name])
        if not whole:
            click(window.this)
        qapp.processEvents()
        window.review = SAMPLES[name].everything if whole else SAMPLES[name].session
        window.logging, window.unreadable = SAMPLES[name].logging, SAMPLES[name].unreadable
        yield window
        assert [r.message for r in qtlog.records] == []

    def test_says_what_there_is_to_say(self, rendered):
        review, said = rendered.review, texts(rendered)
        wanted = [words.share(review), words.given_up(review), words.moves(review)]
        wanted.append(words.nothing_here(review, logging=rendered.logging, unreadable=rendered.unreadable))
        for habit in review.habits if review else ():
            wanted += [words.name(habit), words.often(habit.times), words.cost(habit.ev_lost)]
        for record in review.worst if review else ():
            wanted += [words.day(record.t), words.cost(record.ev_loss)]
        for mistake in (*review.habits, *review.worst) if review else ():
            wanted += words.swap(mistake.chosen, mistake.best)
        assert [text for text in wanted if text and text not in said] == []

    def test_nothing_is_cut_or_overlaps(self, rendered):
        assert overflow(rendered) == []

    def test_everything_is_readable(self, rendered):
        assert hard_to_read(rendered) == []

    def test_every_control_has_a_name_and_can_be_reached_with_the_arrow_keys(self, rendered):
        assert unnamed(rendered) == []
        wanted, reached = set(visible(rendered, QAbstractButton)), set()
        rendered.setFocus()
        for _ in range(3 * len(wanted)):
            QTest.keyClick(rendered.focusWidget(), Qt.Key.Key_Down)
            reached.add(rendered.focusWidget())
        assert reached >= wanted

    def test_the_window_keeps_its_size(self, rendered):
        assert (rendered.width(), rendered.height()) == (300, 560)


class TestTheLists:
    def test_all_sessions_at_first_and_only_this_one_on_request(self, window):
        window.render(NORMAL)
        assert window.all.isChecked() and not window.this.isChecked()
        assert words.moves(NORMAL.everything) in texts(window)
        click(window.this)
        assert window.this.isChecked() and not window.all.isChecked()
        assert words.moves(NORMAL.session) in texts(window)
        click(window.all)
        assert words.moves(NORMAL.everything) in texts(window)

    def test_the_choice_outlasts_the_next_move(self, window):
        window.render(NORMAL)
        click(window.this)
        window.render(SAMPLES["long"])
        assert words.moves(SAMPLES["long"].session) in texts(window)

    def test_there_is_a_row_for_every_mistake_the_costliest_first(self, window):
        window.render(NORMAL)
        shown = [row for row in window.mistakes.habits if row.isVisible()]
        assert [row.name.text() for row in shown] == [words.name(h) for h in NORMAL.everything.habits]
        shown = [row for row in window.mistakes.worst if row.isVisible()]
        assert [row.cards.accessibleName() for row in shown] == [
            "A, A", "6, 5", "2, A, 3, 2, 4, 4", "5, 4", "A, 7",
        ]  # fmt: skip
        click(window.this)
        assert [row.isVisible() for row in window.mistakes.habits] == [True, True, False, False, False]

    def test_a_move_is_written_in_its_own_colour(self, window):
        window.render(NORMAL)
        row = window.mistakes.habits[1]  # 11 against 6: hit instead of doubling
        assert [t.text() for t in row.swap] == ["Hit", "instead of", "doubling"]
        hit, double = theme.MOVE_COLORS[Action.HIT], theme.MOVE_COLORS[Action.DOUBLE]
        assert [t.ink for t in row.swap] == [hit, theme.DUST, double]

    def test_without_a_mistake_there_is_nothing_to_practise(self, window):
        for name in ("reading", "unreadable", "empty", "no-mistake"):
            window.render(SAMPLES[name])
            assert not window.mistakes.practise.isVisible()


class TestTryIt:
    """One hand, from the key in its row."""

    @pytest.fixture
    def sixteen(self, window):
        """16 against a king, where the count makes hitting right, and standing was the mistake."""
        window.render(NORMAL)
        click(key(window, "Try it: Hard 16 against 10"))
        return window

    def test_it_asks_for_the_hand_as_it_was(self, sixteen):
        assert same(asked(sixteen), NORMAL.everything.habits[4].example)
        said = texts(sixteen)
        assert {"Your move?", "16 against 10", "One hand"} <= set(said)
        assert words.around(asked(sixteen)) in said
        assert sixteen.practice.mine.accessibleName() == "10, 6"
        assert sixteen.practice.dealer.accessibleName() == "10"

    def test_nothing_gives_the_answer_away(self, sixteen):
        said = " ".join(texts(sixteen)).lower()
        assert not any(word in said for word in ("stood", "instead", "better", "best", "0.5", "table you"))
        assert visible(sixteen, OptionRow) == []

    def test_every_move_that_was_possible_has_a_key_and_no_other(self, sixteen):
        names = {b.accessibleName() for b in visible(sixteen, QAbstractButton)}
        assert {n for n in names if n.startswith("I would")} == {
            "I would hit",
            "I would stand",
            "I would double",
        }

    def test_the_answer_shows_what_every_move_is_worth(self, sixteen):
        answer(sixteen, Action.STAND)
        said = texts(sixteen)
        assert "You said stand. Hit is 0.018 better." in said
        assert words.back_then(asked(sixteen), 11) in said
        assert [row.name.text() for row in visible(sixteen, OptionRow)] == ["Hit", "Stand", "Double"]
        assert sixteen.practice.band.word.text() == "Hit"
        assert overflow(sixteen) == [] and hard_to_read(sixteen) == []

    def test_only_the_first_answer_counts(self, sixteen):
        answer(sixteen, Action.STAND)
        sixteen.practice.options.command.emit(AnswerMove(Action.HIT))
        assert "You said stand. Hit is 0.018 better." in texts(sixteen)

    def test_then_it_goes_back_to_the_lists(self, sixteen):
        answer_right(sixteen)
        assert "You said hit. That is best." in texts(sixteen)
        click(key(sixteen, "Back to the list"))
        assert sixteen.mistakes.isVisible() and not sixteen.practice.isVisible()
        assert "Right first time" in texts(sixteen)

    def test_escape_leaves_the_hand_and_then_the_window(self, sixteen):
        QTest.keyClick(sixteen, Qt.Key.Key_Escape)
        assert sixteen.isVisible() and sixteen.mistakes.isVisible()
        QTest.keyClick(sixteen, Qt.Key.Key_Escape)
        assert not sixteen.isVisible()

    def test_a_single_hand_is_asked_from_its_own_row(self, window):
        window.render(NORMAL)
        click(key(window, "Try it: 5, 4 against 5"))
        assert same(asked(window), NORMAL.everything.worst[3])
        answer_wrong(window)
        assert words.back_then(asked(window), 1) in texts(window)

    def test_insurance_is_yes_or_no(self, window):
        window.render(NORMAL)
        click(key(window, "Try it: Insurance"))
        assert {"Insurance?", "You have 19 against an ace"} <= set(texts(window))
        names = {b.accessibleName() for b in visible(window, QAbstractButton)}
        assert {"Take insurance", "No insurance"} <= names and not any(n.startswith("I would") for n in names)
        assert overflow(window) == []
        answer(window, Action.INSURANCE)
        assert {"Skip insurance", "You said yes. Skipping it is 0.035 better."} <= set(texts(window))
        assert words.back_then(asked(window), 9) in texts(window)
        assert overflow(window) == [] and hard_to_read(window) == []


class TestPractise:
    """All hands of both lists, one after the other."""

    def hands(self, window) -> list:
        """What is asked, answering everything right."""
        found = []
        while window.practice.isVisible():
            found.append(asked(window))
            answer_right(window)
            click(window.practice.next)
        return found

    def test_every_hand_is_asked_once(self, window):
        window.render(NORMAL)
        click(key(window, "Practise these 8 hands"))  # two of the ten are in both lists
        found = self.hands(window)
        everything = [h.example for h in NORMAL.everything.habits] + list(NORMAL.everything.worst)
        assert len(found) == 8
        assert all(any(same(record, one) for one in found) for record in everything)
        assert "All 8 right first time" in texts(window)

    def test_it_says_which_hand_it_is_at(self, window):
        window.render(NORMAL)
        click(window.mistakes.practise)
        seen = []
        while window.practice.isVisible():
            seen.append(window.progress.text())
            answer_right(window)
            click(window.practice.next)
        assert seen == [f"Hand {n} of 8" for n in range(1, 9)]

    def test_what_was_wrong_comes_again_at_the_end_until_it_is_right(self, window):
        window.render(NORMAL)
        click(window.mistakes.practise)
        missed = asked(window)
        answer_wrong(window)
        click(window.practice.next)
        for _ in range(7):
            assert not same(asked(window), missed)
            answer_right(window)
            click(window.practice.next)
        assert same(asked(window), missed) and window.progress.text() == "Once more"
        answer_wrong(window)
        click(window.practice.next)  # it is the last one, and asking at once again would teach nothing
        assert window.mistakes.isVisible()
        assert "7 of 8 right first time" in texts(window)

    def test_the_order_is_a_new_one_every_time(self, window):
        window.render(NORMAL)
        orders = set()
        for _ in range(12):
            click(window.mistakes.practise)
            orders.add(tuple(record.ev_loss for record in self.hands(window)))
        assert len(orders) > 6

    def test_only_what_is_listed_is_practised(self, window):
        window.render(NORMAL)
        click(window.this)
        click(key(window, "Practise these 2 hands"))
        assert len(self.hands(window)) == 2

    def test_a_game_that_goes_on_does_not_disturb_it(self, window):
        window.render(NORMAL)
        click(window.mistakes.practise)
        answer_wrong(window)
        before = texts(window)
        window.render(SAMPLES["long"])
        assert texts(window) == before
        click(window.back)
        assert words.moves(SAMPLES["long"].everything) in texts(window)

    def test_leaving_early_says_nothing_about_a_score(self, window):
        window.render(NORMAL)
        click(window.mistakes.practise)
        answer_right(window)
        click(window.back)
        assert not any("first time" in text for text in texts(window))

    def test_the_score_goes_when_the_lists_change(self, window):
        window.render(NORMAL)
        click(key(window, "Try it: Insurance"))
        answer_right(window)
        click(window.practice.next)
        window.render(replace(NORMAL))  # the same once more
        assert "Right first time" in texts(window)
        click(window.this)
        assert "Right first time" not in texts(window)


class TestMisread:
    """Cards that were read wrong make mistakes that nobody has made."""

    def test_it_takes_two_clicks_to_take_a_round_out_of_the_log(self, window, told):
        window.render(NORMAL)
        click(key(window, "Try it: Hard 16 against 10"))
        record = asked(window)
        answer_right(window)
        click(key(window, "Cards read wrong?"))
        assert told == [] and overflow(window) == [] and hard_to_read(window) == []
        assert any("out of the log" in text for text in texts(window))
        click(key(window, "Take this round out of the log"))
        assert told == [ForgetDecisions(record.t, record.shoe, record.round)]
        assert window.mistakes.isVisible()  # there was no other hand to ask for

    def test_nothing_is_offered_before_the_answer(self, window):
        window.render(NORMAL)
        click(window.mistakes.practise)
        assert not window.practice.misread.isVisible()

    def test_the_next_hand_starts_afresh(self, window, told):
        window.render(NORMAL)
        click(window.mistakes.practise)
        answer_right(window)
        click(window.practice.misread)
        click(window.practice.next)
        answer_right(window)
        assert window.practice.misread.accessibleName() == "Cards read wrong?" and told == []

    def test_the_other_hands_of_that_round_are_not_asked_any_more(self, window, told):
        one = NORMAL.everything.worst[1]
        other = replace(one, hand=1, chosen=Action.STAND)
        third = NORMAL.everything.worst[3]
        review = Review(3, 0, 1.0, (), (one, other, third))
        window.render(ReviewState(review, review))
        click(window.mistakes.practise)
        left = 3
        while same(asked(window), third):
            answer_right(window)
            click(window.practice.next)
            left -= 1
        answer_right(window)
        click(window.practice.misread)
        click(window.practice.misread)
        assert len(told) == 1
        if left == 3:
            assert same(asked(window), third)
        else:
            assert window.mistakes.isVisible()

    def test_a_hand_that_was_misread_is_no_part_of_the_score(self, window, told):
        window.render(NORMAL)
        click(window.this)
        click(window.mistakes.practise)
        answer_wrong(window)
        click(window.practice.misread)
        click(window.practice.misread)
        answer_right(window)
        click(window.practice.next)
        assert "Right first time" in texts(window)


class TestTheWholeWay:
    """Every sample, every hand of it, answered wrong once and then right."""

    @pytest.mark.parametrize("name", ["normal", "long", "first-mistake"])
    @pytest.mark.parametrize("right", [True, False])
    def test_everything_always_fits_and_can_be_read(self, window, name, right, qtlog):
        window.render(SAMPLES[name])
        click(window.mistakes.practise)
        for _ in range(30):
            if not window.practice.isVisible():
                break
            assert overflow(window) == [] and hard_to_read(window) == [] and unnamed(window) == []
            (answer_right if right or window.progress.text() == "Once more" else answer_wrong)(window)
            assert overflow(window) == [] and hard_to_read(window) == [] and unnamed(window) == []
            click(window.practice.misread)
            assert overflow(window) == [] and hard_to_read(window) == []
            click(window.practice.next)
        else:
            pytest.fail("the practice does not end")
        assert [r.message for r in qtlog.records] == []
