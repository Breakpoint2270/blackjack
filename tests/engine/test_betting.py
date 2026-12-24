"""Bet sizing: every branch of the Kelly rule in SPEC section 4, by hand."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from blackjack_coach.engine import suggest_bet
from blackjack_coach.interfaces import BettingConfig, EdgeEstimate


def bet(edge, variance=1.25, **config):
    """Advice for a bankroll of 10,000, bets 10 to 500 in steps of 5, half Kelly, at most 2%."""
    return suggest_bet(EdgeEstimate(edge, variance, "exact"), BettingConfig(**config))


def test_half_kelly_rounded_down():
    # Full Kelly: 0.0042 / 1.25 * 10,000 = 33.6. Half: 16.8. In steps of 5: 15.
    got = bet(0.0042)
    assert (got.stake, got.sit_out, got.edge) == (15.0, False, 0.0042)
    assert got.full_kelly == pytest.approx(33.6)
    assert got.reason == "Edge +0.42%, half Kelly suggests 15."


@pytest.mark.parametrize(
    ("fraction", "stake", "reason"),
    [
        (1.0, 30.0, "Edge +0.42%, full Kelly suggests 30."),
        (0.5, 15.0, "Edge +0.42%, half Kelly suggests 15."),
        (0.3, 10.0, "Edge +0.42%, 30% Kelly suggests 10."),
    ],
)
def test_the_kelly_fraction(fraction, stake, reason):
    got = bet(0.0042, kelly_fraction=fraction)
    assert (got.stake, got.reason) == (stake, reason)


def test_an_exact_multiple_of_the_step_is_not_rounded_away():
    # 0.5 * 0.0075 / 1.25 * 100 = 0.3, which divided by 0.1 is 2.9999999999999996 for a computer.
    got = bet(0.0075, bankroll=100, min_bet=0.1, bet_step=0.1)
    assert got.stake == pytest.approx(0.3)


def test_capped_by_the_share_of_the_bankroll():
    got = bet(0.06)  # half Kelly would be 240
    assert got.stake == 200
    assert got.full_kelly == pytest.approx(480)
    assert got.reason == "Edge +6.00%, limited to 2% of your bankroll: 200."


def test_capped_by_the_table_maximum():
    got = bet(0.06, max_bet=125)
    assert got.stake == 125
    assert got.reason == "Edge +6.00%, half Kelly would go above the table maximum of 125."


@pytest.mark.parametrize("edge", [-0.0061, 0.0])
def test_no_edge_means_sitting_out(edge):
    got = bet(edge)
    assert (got.stake, got.sit_out, got.full_kelly) == (0.0, True, 0.0)
    assert got.reason.endswith("Sit this one out.")


def test_the_sentence_for_a_house_edge():
    assert bet(-0.0061).reason == "The house has the edge (-0.61%). Sit this one out."


def test_who_cannot_sit_out_bets_the_minimum():
    got = bet(-0.0061, can_sit_out=False)
    assert (got.stake, got.sit_out) == (10.0, False)
    assert got.reason == "The house has the edge (-0.61%). Bet the minimum of 10."


def test_below_the_minimum_but_covered_by_full_kelly():
    # Full Kelly 12, half Kelly 6: the minimum of 10 is less than full Kelly, so it is still a good bet.
    got = bet(0.0015)
    assert (got.stake, got.sit_out) == (10.0, False)
    assert got.reason == "Edge +0.15% is small: bet the table minimum of 10."


def test_edge_too_small_for_this_bankroll_and_minimum():
    # Full Kelly 8 is below the minimum of 10.
    got = bet(0.001)
    assert (got.stake, got.sit_out) == (0.0, True)
    assert got.full_kelly == pytest.approx(8)
    assert got.reason == (
        "Edge +0.10% is too small for a bankroll of 10,000 and a table minimum of 10. Sit this one out."
    )
    assert bet(0.001, can_sit_out=False).stake == 10.0


def test_a_bankroll_below_the_minimum_cannot_bet_at_all():
    for can_sit_out in (True, False):
        got = bet(0.02, bankroll=8, can_sit_out=can_sit_out)
        assert (got.stake, got.sit_out) == (0.0, True)
        assert got.reason == "A bankroll of 8 does not cover the table minimum of 10."


def test_a_bankroll_of_exactly_the_minimum_can_still_bet_it():
    assert bet(-0.01, bankroll=10, can_sit_out=False).stake == 10
    assert bet(-0.01, bankroll=10).stake == 0


def test_a_sure_win_is_limited_like_any_other_bet():
    # An impossible shoe can have an edge without any risk; Kelly would then bet everything.
    got = bet(0.5, variance=0.0)
    assert (got.stake, got.full_kelly) == (200, 10_000)


def test_an_edge_that_is_not_a_number_is_refused():
    with pytest.raises(ValueError, match="not a number"):
        bet(float("nan"))


@given(
    edge=st.floats(-1, 1),
    variance=st.floats(0, 3),
    bankroll=st.floats(0, 1e6),
    limits=st.tuples(st.floats(0.5, 100), st.floats(1, 50)),
    step=st.sampled_from([0.1, 0.5, 1.0, 5.0, 25.0]),
    fraction=st.floats(0.05, 1),
    share=st.floats(0.001, 1),
    can_sit_out=st.booleans(),
)
def test_limits_hold_for_every_setting(edge, variance, bankroll, limits, step, fraction, share, can_sit_out):
    low, spread = limits
    config = BettingConfig(bankroll, low, low * spread, step, fraction, share, can_sit_out)
    got = suggest_bet(EdgeEstimate(edge, variance, "exact"), config)
    assert got.sit_out == (got.stake == 0)
    assert got.stake <= bankroll
    assert got.stake == 0 or low <= got.stake <= config.max_bet
    assert got.full_kelly <= bankroll
    if can_sit_out:
        assert got.stake <= got.full_kelly
        assert edge > 0 or got.sit_out
    else:
        assert got.sit_out == (bankroll < low)
    assert got.reason.endswith(".")
