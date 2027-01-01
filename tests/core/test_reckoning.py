"""What came of the rounds: what the bets were worth, what mistakes cost, and what was luck."""

from __future__ import annotations

import math
import random

import pytest

from blackjack_coach.interfaces import PlayedRound
from blackjack_coach.reckoning import reckon


def played(net: float | None, **more) -> PlayedRound:
    return PlayedRound(
        **{"shoe": 1, "number": 1, "stake": 10.0, "edge": -0.005, "variance": 1.3, **more}, net=net
    )


def test_the_result_is_made_of_the_bets_the_mistakes_and_luck() -> None:
    rounds = [
        played(15.0),
        played(-20.0, stake=20.0, edge=0.01, moves=2, mistakes=1, ev_lost=0.05),
        played(0.0, moves=1),
    ]
    found = reckon(rounds)

    assert found.counted == 3 and found.left_out == 0
    assert found.staked == 40.0
    assert found.result == -5.0
    assert found.worth == pytest.approx(10 * -0.005 + 20 * 0.01 + 10 * -0.005)
    assert found.lost == pytest.approx(20 * 0.05)
    assert found.expected == pytest.approx(0.1 - 1.0)
    assert found.luck == pytest.approx(-5.0 - (0.1 - 1.0))
    assert (found.moves, found.mistakes) == (3, 1)


def test_nothing_played_yet() -> None:
    nothing = reckon([])
    assert (nothing.counted, nothing.left_out, nothing.staked, nothing.result) == (0, 0, 0.0, 0.0)
    assert (nothing.worth, nothing.lost, nothing.luck, nothing.spread) == (0.0, 0.0, 0.0, 0.0)
    assert nothing.curve == ()


def test_a_round_whose_end_was_not_seen_is_left_out_of_every_number() -> None:
    seen = [played(15.0), played(-10.0, moves=1, mistakes=1, ev_lost=0.1)]
    unseen = played(None, stake=500.0, edge=0.02, moves=3, mistakes=2, ev_lost=0.7, unjudged=1)
    with_it, without = reckon([seen[0], unseen, seen[1]]), reckon(seen)

    assert with_it.left_out == 1 and with_it.counted == 2
    assert with_it.rounds == (seen[0], unseen, seen[1])  # the list still shows it
    for name in (
        "staked", "result", "worth", "lost", "luck", "spread", "moves", "mistakes", "unjudged", "curve",
    ):  # fmt: skip
        assert getattr(with_it, name) == getattr(without, name), name


def test_the_curve_ends_where_the_totals_are() -> None:
    rounds = [played(15.0), played(-20.0, stake=20.0, ev_lost=0.05, moves=1, mistakes=1), played(10.0)]
    found = reckon(rounds)

    assert [point.result for point in found.curve] == [15.0, -5.0, 5.0]
    assert found.curve[0].expected == pytest.approx(-0.05)
    assert found.curve[1].expected == pytest.approx(-0.05 - 0.1 - 1.0)
    last = found.curve[-1]
    assert (last.result, last.expected) == (found.result, pytest.approx(found.expected))
    assert last.spread == found.spread


def test_luck_adds_up_like_chance_does() -> None:
    """Variances add up, so after four times as many rounds it reaches twice as far. A bet twice as large counts four
    times."""
    assert reckon([played(10.0)]).spread == pytest.approx(10 * math.sqrt(1.3))
    assert reckon([played(10.0)] * 100).spread == pytest.approx(100 * math.sqrt(1.3))
    assert reckon([played(10.0)] * 400).spread == pytest.approx(200 * math.sqrt(1.3))
    assert reckon([played(10.0, stake=20.0)]).spread == pytest.approx(20 * math.sqrt(1.3))


def test_a_round_that_began_before_the_maths_was_ready_takes_the_odds_of_the_one_after_it() -> None:
    not_yet = played(10.0, edge=None, variance=None)
    found = reckon([not_yet, not_yet, played(10.0, edge=0.02, variance=1.1), played(10.0, edge=-0.01)])

    assert found.counted == 4
    assert found.worth == pytest.approx(10 * (0.02 + 0.02 + 0.02 - 0.01))


def test_a_round_at_the_end_without_odds_takes_those_of_the_one_before() -> None:
    found = reckon([played(10.0, edge=0.02), played(10.0, edge=None, variance=None)])
    assert found.worth == pytest.approx(10 * 0.04)


def test_without_any_odds_at_all_nothing_can_be_said() -> None:
    found = reckon([played(10.0, edge=None, variance=None)] * 3)
    assert (found.counted, found.left_out) == (0, 3)


def test_too_many_rounds_left_out_make_the_rest_look_worse_than_it_was() -> None:
    """A bust always shows. Where the other ends are not seen, mostly lost rounds are left."""
    assert not reckon([played(10.0)] * 9 + [played(None)]).lopsided
    assert reckon([played(10.0)] * 8 + [played(None)] * 2).lopsided
    assert not reckon([]).lopsided


def test_19_of_20_sessions_end_inside_normal_luck() -> None:
    """The results here have the chances of a real round: about 43% won, 48% lost, 9% drawn, doubles and blackjacks."""
    choose = random.Random(3)
    outcomes, weights = (-2.0, -1.0, 0.0, 1.0, 1.5, 2.0), (4.2, 43.9, 8.6, 33.3, 4.5, 5.5)
    edge = sum(o * w for o, w in zip(outcomes, weights, strict=True)) / 100
    variance = sum(w * (o - edge) ** 2 for o, w in zip(outcomes, weights, strict=True)) / 100
    inside = 0
    for _ in range(2000):
        nets = [10 * o for o in choose.choices(outcomes, weights, k=60)]
        found = reckon([played(net, edge=edge, variance=variance) for net in nets])
        inside += abs(found.luck) <= found.reach
    assert 0.935 < inside / 2000 < 0.965


def test_the_sums_go_on_from_an_earlier_session() -> None:
    """All sessions together are what one session with all the rounds would have been."""
    choose = random.Random(8)
    rounds = [
        played(
            choose.choice((None, -10.0, 10.0, 15.0)),
            edge=choose.uniform(-0.02, 0.02),
            moves=2,
            mistakes=1,
            ev_lost=0.1,
            unjudged=choose.choice((0, 0, 3)),
        )
        for _ in range(40)
    ]
    parts, whole = reckon(rounds[25:], reckon(rounds[10:25], reckon(rounds[:10]))), reckon(rounds)
    assert (parts.rounds, parts.left_out, parts.moves, parts.mistakes, parts.unjudged) == (
        (whole.rounds, whole.left_out, whole.moves, whole.mistakes, whole.unjudged)
    )
    assert whole.unjudged == sum(r.unjudged for r in rounds if r.net is not None) > 0
    for name in ("staked", "result", "worth", "lost", "spread"):
        assert getattr(parts, name) == pytest.approx(getattr(whole, name)), name
    for one, other in zip(parts.curve, whole.curve, strict=True):
        assert (one.result, one.expected, one.spread) == pytest.approx(
            (other.result, other.expected, other.spread)
        )
