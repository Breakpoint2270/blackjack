"""What a total that the table prints beside a hand says about the cards in it."""

from __future__ import annotations

import pytest

from blackjack_coach.totals import Misread, Missed, Surplus, fits, judge, numbers_in

SURE_3, SURE_10 = {"3": 1.0}, {"10": 1.0}


@pytest.mark.parametrize(
    "text, numbers",
    [
        ("17", (17,)),
        ("7/17", (7, 17)),
        ("17/7", (7, 17)),
        ("2+", (2,)),
        ("1/11+", (1, 11)),
        ("26", (26,)),
    ],
)
def test_what_a_total_says(text, numbers):
    assert numbers_in(text) == numbers


@pytest.mark.parametrize("text", ["", "0", "1.5", "-3", "+5", "312", "7/18", "/", "7/", "75", "1/2/3"])
def test_other_numbers_are_no_totals(text):
    assert numbers_in(text) is None


@pytest.mark.parametrize(
    "text, cards",
    [("17", [10, 7]), ("7/17", [1, 6]), ("17", [1, 6]), ("7", [1, 6]), ("21", [1, 10]), ("11/21", [1, 10]), ("2/12", [1, 1]),
     ("12", [1, 1]), ("26", [10, 6, 10]), ("2+", [2]), ("11", [1]), ("13", [1, 10, 2])],
)  # fmt: skip
def test_totals_that_fit(text, cards):
    assert fits(numbers_in(text), cards)


@pytest.mark.parametrize(
    "text, cards",
    [("17", [10, 5]), ("7/17", [10, 7]), ("23", [1, 10, 2]), ("27", [1, 10, 6]), ("7", [10, 7])],
)
def test_totals_that_do_not_fit(text, cards):
    assert not fits(numbers_in(text), cards)


def test_a_total_that_fits_settles_what_was_in_doubt():
    verdict = judge((13,), [SURE_10, {"3": 0.6, "5": 0.4}])
    assert verdict.fits
    assert verdict.settled == {0: "10", 1: "3"}


def test_a_total_settles_nothing_that_it_cannot_tell():
    # 3 and 5, or 5 and 3: whichever it is, the total is the same.
    verdict = judge((8,), [{"3": 0.6, "5": 0.4}, {"5": 0.6, "3": 0.4}])
    assert verdict.fits and verdict.settled == {}
    # A queen or a king
    assert judge((20,), [SURE_10, {"Q": 0.6, "K": 0.4}]).settled[1] == "Q"  # the value is certain


def test_a_misread_card_is_found():
    verdict = judge((15,), [SURE_10, {"3": 0.7, "5": 0.3}])
    assert not verdict.fits
    assert verdict.best == Misread(1, "5") and verdict.chance > 0.9


def test_the_card_that_could_be_it_is_the_one():
    verdict = judge((12,), [{"4": 0.999, "A": 0.001}, {"6": 0.9, "8": 0.1}])
    assert verdict.best == Misread(1, "8") and verdict.chance > 0.9


def test_two_misread_cards_at_once():
    verdict = judge((16,), [SURE_10, {"5": 0.6, "3": 0.4}, {"5": 0.55, "3": 0.45}])
    assert verdict.settled == {0: "10", 1: "3", 2: "3"}


def test_a_soft_hand():
    verdict = judge((8, 18), [{"A": 1.0}, {"3": 0.5, "7": 0.5}])
    assert verdict.settled == {0: "A", 1: "7"}
    assert judge((18,), [{"A": 1.0}, {"3": 0.5, "7": 0.5}]).settled == {0: "A", 1: "7"}


def test_a_missed_card_is_likelier_than_a_clear_card_that_was_misread():
    verdict = judge((17,), [SURE_10, {"2": 0.9999}])
    assert verdict.best == Missed("5")
    assert verdict.chance < 0.9  # not for certain: the user is asked


def test_a_missed_ten():
    assert judge((22,), [SURE_10, {"2": 1.0}]).best == Missed("10")


def test_a_missed_ace_can_be_one_or_eleven():
    assert judge((13,), [SURE_10, {"2": 1.0}]).best == Missed("A")
    assert judge((7, 17), [{"6": 1.0}]).best == Missed("A")


def test_a_card_that_was_counted_twice():
    verdict = judge((17,), [SURE_10, {"7": 1.0}, {"7": 1.0}])
    assert verdict.best == Surplus(2)  # the later one of the two


def test_a_total_that_nothing_explains():
    verdict = judge((9,), [SURE_10, {"9": 1.0}, {"9": 1.0}])
    assert verdict.best is None and not verdict.fits


def test_nothing_is_certain_if_the_total_does_not_fit():
    assert judge((18,), [SURE_10, {"6": 1.0}]).settled == {}


def test_what_the_user_has_said_is_not_doubted():
    verdict = judge((15,), [SURE_10, {"3": 0.7, "5": 0.3}], known={1: "3"})
    assert verdict.best == Missed("2")


def test_a_card_that_the_user_typed_may_be_a_slip():
    """That is likelier than that a clear card was misread. But it is only asked, and cards are missed more often."""
    cards = [SURE_10, {"2": 1.0}, {"6": 1.0}]
    verdict = judge((17,), cards, known={2: "6"}, typed={2})
    assert verdict.best == Misread(2, "5") and verdict.settled == {}
    assert judge((21,), cards, known={2: "6"}, typed={2}).best == Missed("3")
    assert judge((18,), cards, known={2: "6"}, typed={2}).fits


def test_without_cards_nothing_is_wrong():
    assert judge((9,), []).best == Missed("9")
