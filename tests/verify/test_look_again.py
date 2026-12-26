"""The table is looked at again, after it was watched or typed in before: how often is the count wrong, unasked?"""

from blackjack_coach.verify import look_again
from blackjack_coach.verify.look_again import (
    ANOTHER,
    ANOTHER_AFTER_NEW_ROUND,
    KINDS,
    SAME,
    TYPED_THEN_ANOTHER,
    measure,
)


def test_the_same_round_is_recognised():
    result = measure(SAME, cases=600, seed=1)
    assert (result.cases, result.silently_wrong) == (600, 0)


def test_another_round_is_now_and_then_taken_for_the_one_before_and_new_round_helps():
    plain, pressed = measure(ANOTHER, 1500, 1), measure(ANOTHER_AFTER_NEW_ROUND, 1500, 1)
    assert 0 < plain.silently_wrong < 0.08 * plain.cases  # about 1 in 30
    assert pressed.silently_wrong < 0.5 * plain.silently_wrong


def test_cards_can_have_been_typed_the_first_time():
    result = measure(TYPED_THEN_ANOTHER, 300, 1)
    assert result.silently_wrong < 0.15 * result.cases
    assert result.asked + result.silently_wrong < result.cases


def test_the_same_seed_gives_the_same_numbers():
    assert measure(ANOTHER, 200, 7) == measure(ANOTHER, 200, 7)


def test_the_command_prints_every_kind(capsys):
    assert look_again.main(["--cases", "50", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert all(kind.name in out for kind in KINDS) and "50 cases of each kind, seed 3" in out
