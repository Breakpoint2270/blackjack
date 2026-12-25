"""The Monte Carlo checker is itself checked, against published numbers and against arithmetic."""

import math

import pytest

from blackjack_coach.interfaces import (
    Action,
    HandQuery,
    Rules,
    full_shoe,
    hand_total,
    legal_actions,
    remove_cards,
)
from blackjack_coach.verify.montecarlo import estimate_ev, estimate_insurance

# https://wizardofodds.com/games/blackjack/appendix/9/8ds17r4/
# 8 decks, dealer stands on soft 17, no double after split, resplit to four hands except aces.
PUBLISHED_RULES = Rules(max_split_hands=4)
S, H, D, P = Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT
PUBLISHED = [
    ((10, 6), 10, S, -0.540827),
    ((10, 6), 10, H, -0.535975),
    ((10, 6), 1, S, -0.665364),
    ((10, 6), 7, H, -0.410173),
    ((7, 1), 6, D, 0.382506),
    ((7, 1), 9, H, -0.099039),
    ((8, 8), 10, P, -0.487742),
    ((8, 8), 1, P, -0.366507),
    ((8, 8), 5, P, 0.199232),
    ((9, 9), 9, P, -0.092854),
    ((1, 1), 6, P, 0.678612),
    ((7, 7), 2, P, -0.198732),
]


def query(cards, up, **kw):
    return HandQuery(tuple(cards), up, remove_cards(full_shoe(8), (*cards, up)), **kw)


def simple_policy(q):
    """Plain basic strategy for the later hands in the table above."""
    total, soft = hand_total(q.cards)
    if Action.SPLIT in legal_actions(q, PUBLISHED_RULES):
        return Action.SPLIT
    if soft:
        return S if total >= 19 or (total == 18 and q.dealer_up in range(2, 9)) else H
    if total >= 17 or (total >= 13 and 2 <= q.dealer_up <= 6) or (total == 12 and 4 <= q.dealer_up <= 6):
        return S
    return H


@pytest.mark.parametrize(("cards", "up", "action", "published"), PUBLISHED)
def test_agrees_with_published_values(cards, up, action, published):
    got = estimate_ev(query(cards, up), PUBLISHED_RULES, action, simple_policy, 1_000_000, seed=5, workers=2)
    assert got.sem < 0.0025
    # Twelve comparisons: 3.5 standard errors keeps the chance of a false alarm below 1 in 150.
    assert abs(got.z(published)) < 3.5


def test_same_seed_same_answer():
    args = (query((10, 6), 10), Rules(), H, simple_policy, 50_000)
    assert estimate_ev(*args, seed=1) == estimate_ev(*args, seed=1)
    assert estimate_ev(*args, seed=1) != estimate_ev(*args, seed=2)


def test_a_forced_outcome_is_exact():
    # Only tens unseen: dealer 10 up always ends on 20, so 19 always loses and 21 always wins.
    tens = (0,) * 9 + (30,)
    lose = estimate_ev(HandQuery((10, 9), 10, tens), Rules(), S, simple_policy, 1_000, seed=1)
    win = estimate_ev(HandQuery((7, 7, 7), 10, tens), Rules(), S, simple_policy, 1_000, seed=1)
    double = estimate_ev(HandQuery((5, 6), 10, tens), Rules(), D, simple_policy, 1_000, seed=1)
    assert (lose.mean, win.mean, double.mean) == (-1.0, 1.0, 2.0)


@pytest.mark.parametrize(
    ("hands_in_play", "most", "won"),
    [(1, 4, 4), (1, 3, 3), (1, 2, 2), (2, 4, 3), (2, 3, 2), (3, 4, 2)],
)
def test_split_hands_already_on_the_table_count_towards_the_limit(hands_in_play, most, won):
    # Only eights unseen: every new hand is a pair again, 16 always stands and the dealer (6, 14, 22) always
    # busts. So the result is simply the number of hands that this pair may still become.
    eights = (0,) * 7 + (60, 0, 0)
    pair = HandQuery((8, 8), 6, eights, from_split=hands_in_play > 1, hands_in_play=hands_in_play)

    def split_while_allowed(q):
        return P if P in legal_actions(q, rules) else S

    rules = Rules(max_split_hands=most)
    got = estimate_ev(pair, rules, P, split_while_allowed, 100, seed=1)
    assert (got.mean, got.sem) == (won, 0.0)


def test_natural_pays_the_bonus_and_pushes_against_blackjack():
    peek = estimate_ev(query((1, 10), 10), Rules(), S, simple_policy, 10_000, seed=1)
    assert (peek.mean, peek.sem) == (1.5, 0.0)
    # Without a peek the dealer can still turn over an ace: 31 aces left in 413 cards.
    no_peek = estimate_ev(query((1, 10), 10), Rules(dealer_peeks=False), S, simple_policy, 400_000, seed=1)
    assert abs(no_peek.z(1.5 * (1 - 31 / 413))) < 4


def test_no_peek_loses_the_whole_double_to_blackjack():
    # Unseen: only aces. Dealer 10 up always makes blackjack.
    aces = (30,) + (0,) * 9
    got = estimate_ev(HandQuery((5, 6), 10, aces), Rules(dealer_peeks=False), D, simple_policy, 100, seed=1)
    assert got.mean == -2.0


def test_insurance():
    unseen = remove_cards(full_shoe(8), (1,))
    got = estimate_insurance(unseen, 1_000_000, seed=2)
    assert abs(got.z(3 * 128 / 415 - 1)) < 4


def test_the_95_percent_interval_covers_95_percent():
    """The interval itself has to be honest, or 'inside the interval' means nothing."""
    q, truth, inside, runs = query((10, 6), 10), -0.540827, 0, 400
    for seed in range(runs):
        low, high = estimate_ev(q, PUBLISHED_RULES, S, simple_policy, 4_000, seed=seed).ci95
        inside += low <= truth <= high
    spread = math.sqrt(runs * 0.95 * 0.05)
    assert abs(inside - 0.95 * runs) < 4 * spread
