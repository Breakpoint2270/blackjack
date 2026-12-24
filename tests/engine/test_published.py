"""The engine against the published composition-dependent table (see ``published.py`` for the source)."""

import numpy as np
import pytest

from blackjack_coach.engine import advise, next_round_edge
from blackjack_coach.engine.play import Split
from blackjack_coach.interfaces import Action, full_shoe

from . import published

PAIRS = [row for row in published.TABLE if Action.SPLIT in row[2]]


@pytest.mark.parametrize(("name", "query", "expected"), published.TABLE, ids=lambda x: str(x)[:9])
def test_stand_hit_and_double_agree_to_the_last_published_digit(name, query, expected):
    evs = advise(query, published.RULES).evs
    for action in (Action.STAND, Action.HIT, Action.DOUBLE):
        assert evs[action] == pytest.approx(expected[action], abs=1.1e-6), f"{name} {action}"


def test_the_whole_game_agrees_with_the_published_return():
    assert next_round_edge(full_shoe(8), published.RULES).edge == pytest.approx(published.OVERALL, abs=2e-6)


class SplitsWheneverAllowed(Split):
    """The published table splits a new pair again even where standing on it would be better."""

    def _splits_again(self, hands, gone):
        if self.pair == 1 or hands >= self.rules.max_split_hands:
            return False
        return bool(self.shoe[self.pair - 1] > gone)


@pytest.mark.parametrize(("name", "query", "expected"), PAIRS, ids=lambda x: str(x)[:9])
def test_split_agrees_within_a_thousandth(name, query, expected):
    """Largest gap: 0.0005 for 8,8 v 10. One billion Monte Carlo rounds of that hand side with the engine."""
    shoe = np.array(query.unseen, float)
    no_blackjack = 1 - {1: shoe[9], 10: shoe[0]}.get(query.dealer_up, 0) / shoe.sum()
    split = SplitsWheneverAllowed(shoe, query.cards[0], query.dealer_up, published.RULES)
    assert split.value(2) / no_blackjack == pytest.approx(expected[Action.SPLIT], abs=1e-3), name


def test_the_engine_itself_does_not_split_nines_again_against_a_seven():
    """Standing on 9,9 v 7 is worth 0.40, splitting 0.34. So a 9,9 that comes after a split is left alone, and
    the split is worth more than in the published table (0.334482). It is the only such row."""
    for name, query, expected in PAIRS:
        gap = advise(query, published.RULES).evs[Action.SPLIT] - expected[Action.SPLIT]
        assert (gap > 0.005) if name == "9,9 v 7" else (abs(gap) < 1e-3), name
