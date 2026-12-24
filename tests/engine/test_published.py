"""The engine against the published composition-dependent table (see ``published.py`` for the source)."""

import pytest

from blackjack_coach.engine import advise, next_round_edge
from blackjack_coach.interfaces import Action, full_shoe

from . import published


@pytest.mark.parametrize(("name", "query", "expected"), published.TABLE, ids=lambda x: str(x)[:9])
def test_stand_hit_and_double_agree_to_the_last_published_digit(name, query, expected):
    evs = advise(query, published.RULES).evs
    for action in (Action.STAND, Action.HIT, Action.DOUBLE):
        assert evs[action] == pytest.approx(expected[action], abs=1.1e-6), f"{name} {action}"


def test_the_whole_game_agrees_with_the_published_return():
    assert next_round_edge(full_shoe(8), published.RULES).edge == pytest.approx(published.OVERALL, abs=2e-6)
