"""What the review says. Every sentence is checked here without a window."""

from dataclasses import replace
from datetime import datetime

import pytest

from blackjack_coach.interfaces import Action, DecisionRecord, Guess, Habit, Review
from blackjack_coach.ui import review_words as words
from blackjack_coach.ui.wording import MINUS, Tone

S, H, D, P, R, INS = (
    Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT, Action.SURRENDER, Action.INSURANCE,
)  # fmt: skip

#: By the clock of wherever this runs.
CHRISTMAS = datetime(2026, 12, 24, 12).timestamp()


def made(cards=(10, 6), up=10, *, chosen=S, evs=None, **kw) -> DecisionRecord:
    evs = evs or {S: -0.540, H: -0.486, D: -1.08}
    best = max(evs, key=evs.get)
    known = {
        "t": CHRISTMAS, "shoe": 1, "round": 4, "hand": 0, "unseen": (30,) * 9 + (120,),
        "chosen_from": "reported", "true_count": 3.14,
        "rules": {"decks": 6, "hit_soft_17": True},
    }  # fmt: skip
    return DecisionRecord(
        cards=cards, dealer_up=up, evs=evs, best=best, chosen=chosen, ev_loss=evs[best] - evs[chosen],
        **(known | kw),
    )  # fmt: skip


def insured(chosen=INS, *, ev=-0.039) -> DecisionRecord:
    return made((10, 9), 1, chosen=chosen, evs={INS: ev, S: 0.0})


def habit(**kw) -> Habit:
    example = kw.pop("example", made())
    known = {"hand": "hard 16", "dealer_up": 10, "chosen": S, "best": H, "times": 5, "ev_lost": 0.306}
    return Habit(**(known | kw), example=example)


class TestTheTotals:
    def test_how_many_moves_were_best(self):
        review = Review(decisions=424, best=412, ev_lost=8.207)
        assert (words.share(review), words.moves(review)) == ("97.1%", "412 of 424 moves were best")
        assert words.given_up(review) == "8.21"

    def test_all_of_them(self):
        review = Review(decisions=1, best=1)
        assert (words.share(review), words.moves(review)) == ("100%", "1 of 1 move was best")
        assert words.given_up(review) == "0.00"

    def test_with_a_mistake_it_is_never_all_of_them(self):
        assert words.share(Review(decisions=5000, best=4999, ev_lost=0.004)) == "99.9%"

    def test_something_given_up_is_never_nothing(self):
        assert words.given_up(Review(decisions=5000, best=4999, ev_lost=0.004)) == "<0.01"

    def test_without_moves_there_is_nothing_to_count(self):
        for nothing in (None, Review()):
            assert words.share(nothing) == words.given_up(nothing) == "\u2013"
            assert words.moves(nothing) == ""


class TestWhyTheListsAreEmpty:
    def test_the_log_has_not_answered_yet(self):
        assert words.nothing_here(None, logging=True) == "Reading the log."
        assert words.nothing_here(None, logging=True, unreadable=True) == (
            "The log of your moves cannot be read. Open this window again to try once more."
        )

    def test_nothing_was_decided(self):
        assert words.nothing_here(Review(), logging=True) == (
            "No move is on file yet. Your moves show up here once their round has ended."
        )

    def test_nothing_is_being_logged(self):
        said = words.nothing_here(Review(), logging=False)
        assert said == (
            "Your moves are not being logged. Turn on \u201cLog my decisions and what they cost\u201d in the settings."
        )

    def test_there_was_no_mistake(self):
        assert words.nothing_here(Review(decisions=30, best=30), logging=True) == (
            "Not one mistake. There is nothing to practise."
        )

    def test_with_mistakes_there_is_no_need_for_words(self):
        review = Review(decisions=30, best=29, ev_lost=0.1, habits=(habit(),), worst=(made(),))
        assert words.nothing_here(review, logging=True) == ""
        assert words.nothing_here(review, logging=False) == ""


class TestTheLists:
    @pytest.mark.parametrize(
        ("hand", "up", "said"),
        [
            ("hard 16", 10, "Hard 16 against 10"),
            ("soft 18", 1, "Soft 18 against an ace"),
            ("pair of 8s", 6, "Pair of 8s against 6"),
            ("insurance", 1, "Insurance"),
        ],
    )
    def test_a_habit_has_the_name_of_its_hand(self, hand, up, said):
        assert words.name(habit(hand=hand, dealer_up=up)) == said

    @pytest.mark.parametrize(
        ("chosen", "best", "said"),
        [
            (S, H, "Stood instead of hitting"),
            (H, S, "Hit instead of standing"),
            (R, D, "Surrendered instead of doubling"),
            (D, P, "Doubled instead of splitting"),
            (P, R, "Split instead of surrendering"),
            (INS, S, "Took insurance"),
            (S, INS, "Declined insurance"),
        ],
    )
    def test_what_was_done_and_what_is_right(self, chosen, best, said):
        assert " ".join(words.swap(chosen, best)).strip() == said

    def test_how_often(self):
        assert [words.often(n) for n in (1, 2, 3, 1234)] == ["once", "twice", "3 times", "1,234 times"]

    def test_what_it_cost(self):
        assert [words.cost(c) for c in (0.3061, 0.05, 0.0005, 0.0004, 12.3)] == [
            "0.306", "0.050", "0.001", "<0.001", "12.300",
        ]  # fmt: skip

    def test_when(self):
        assert words.day(CHRISTMAS) == "24 Dec"


class TestTheQuestion:
    def test_it_gives_nothing_away(self):
        call = words.ask(made((10, 6), 10))
        assert (call.word, call.detail, call.tone) == ("Your move?", "16 against 10", Tone.ACT)
        assert (call.action, call.ev_text) == (None, "")

    def test_a_soft_hand_and_an_ace(self):
        assert words.ask(made((1, 7), 1)).detail == "Soft 18 against an ace"

    def test_insurance(self):
        call = words.ask(insured())
        assert (call.word, call.detail, call.tone) == ("Insurance?", "You have 19 against an ace", Tone.ACT)

    def test_what_else_there_is_to_know(self):
        assert words.around(made()) == "True count +3.1, 6 decks, dealer hits soft 17"
        after = made(from_split=True, true_count=-0.04, rules={"decks": 1, "hit_soft_17": False})
        assert words.around(after) == "True count 0.0, 1 deck, dealer stands on soft 17. Hand after a split"

    def test_a_record_that_says_nothing_about_the_rules(self):
        assert words.around(made(rules={})) == "True count +3.1"


class TestTheAnswer:
    def test_wrong(self):
        record = made()
        call = words.answer(record, Guess(S, H, 0.054))
        assert (call.word, call.action, call.tone) == ("Hit", H, Tone.MOVE)
        assert call.ev_text == f"{MINUS}0.486"
        assert call.detail == "You said stand. Hit is 0.054 better."

    def test_right(self):
        assert words.answer(made(), Guess(H, H, 0.0)).detail == "You said hit. That is best."

    @pytest.mark.parametrize(
        ("ev", "said", "word", "detail", "tone"),
        [
            (-0.039, INS, "Skip insurance", "You said yes. Skipping it is 0.039 better.", Tone.QUIET),
            (-0.039, S, "Skip insurance", "You said no. That is best.", Tone.QUIET),
            (0.021, S, "Take insurance", "You said no. Taking it is 0.021 better.", Tone.ACT),
            (0.021, INS, "Take insurance", "You said yes. That is best.", Tone.ACT),
        ],
    )
    def test_insurance(self, ev, said, word, detail, tone):
        record = insured(ev=ev)
        call = words.answer(record, words.guess(record, said))
        assert (call.word, call.detail, call.tone, call.action) == (word, detail, tone, None)

    def test_a_guess_is_judged_by_what_the_log_says(self):
        assert words.guess(made(), S) == Guess(S, H, pytest.approx(0.054))
        assert words.guess(made(), H).right and not words.guess(made(), D).right

    def test_what_was_done_at_the_table(self):
        assert words.back_then(made(), 1) == "At the table you stood, on 24 Dec."
        assert words.back_then(made(), 5) == "At the table you stood, 5 times so far."
        assert words.back_then(made(chosen=D), 2) == "At the table you doubled, twice so far."
        assert words.back_then(insured(), 1) == "At the table you took it, on 24 Dec."
        assert words.back_then(insured(S, ev=0.02), 3) == "At the table you declined it, 3 times so far."


class TestThePractice:
    def test_where_it_is(self):
        assert words.place(3, 8) == "Hand 3 of 8"
        assert words.place(1, 1) == "One hand"

    def test_how_it_went(self):
        assert words.score(6, 8) == "6 of 8 right first time"
        assert words.score(8, 8) == "All 8 right first time"
        assert words.score(1, 1) == "Right first time"
        assert words.score(0, 1) == "Not right yet"

    def test_what_there_is_to_practise(self):
        assert words.practise(8) == "Practise these 8 hands"
        assert words.practise(1) == "Practise this hand"


def test_a_hand_after_a_split_is_named_like_any_other():
    assert words.ask(replace(made((8, 3), 6), from_split=True)).detail == "11 against 6"
