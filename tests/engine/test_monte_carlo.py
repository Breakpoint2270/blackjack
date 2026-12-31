"""The engine against the independent Monte Carlo of ``verify/montecarlo.py``, in the middle of real shoes.

Every legal move of 14 hands under different rules is compared, 49 comparisons in all. Each allows the claimed
EV to be 4.5 standard errors away from the estimate. For a correct engine that happens once in 150,000
comparisons, so the chance of a false alarm in the whole file is about 1 in 3,000. The seeds are fixed: it
either happens always or never.
"""

import numpy as np
import pytest

from blackjack_coach.engine import advise
from blackjack_coach.interfaces import (
    Action,
    DoubleRule,
    HandQuery,
    Rules,
    SurrenderRule,
    full_shoe,
    remove_cards,
)
from blackjack_coach.verify.montecarlo import estimate_ev, estimate_insurance

ROUNDS = 300_000
MAX_Z = 4.5

CASES = {
    "default, 16 v 10": (Rules(), (10, 6), 10),
    "default, pair of eights v ace": (Rules(), (8, 8), 1),
    "dealer hits soft 17": (Rules(hit_soft_17=True), (1, 6), 1),
    "no peek, eleven v 10": (Rules(dealer_peeks=False), (6, 5), 10),
    "no peek, pair v ace": (Rules(dealer_peeks=False, double_after_split=True), (8, 8), 1),
    "double after split": (Rules(double_after_split=True), (4, 4), 6),
    "late surrender": (Rules(surrender=SurrenderRule.LATE, hit_soft_17=True), (9, 7), 10),
    "restricted doubling": (Rules(double_rule=DoubleRule.NINE_TO_ELEVEN), (5, 4), 4),
    "resplit to four": (Rules(max_split_hands=4), (8, 8), 6),
    "resplit to four with double": (Rules(max_split_hands=4, double_after_split=True), (3, 3), 5),
    "resplit aces": (Rules(max_split_hands=4, resplit_aces=True), (1, 1), 10),
    "hit split aces": (Rules(max_split_hands=3, resplit_aces=True, hit_split_aces=True), (1, 1), 9),
    "two decks, three cards": (Rules(decks=2), (2, 3, 8), 3),
    "one deck, soft hand": (Rules(decks=1, hit_soft_17=True), (1, 2), 5),
    "early surrender, 16 v 10": (Rules(surrender=SurrenderRule.EARLY), (10, 6), 10),
    "early surrender, pair v ace": (Rules(surrender=SurrenderRule.EARLY, hit_soft_17=True), (8, 8), 1),
    "late surrender, no peek": (Rules(surrender=SurrenderRule.LATE, dealer_peeks=False), (10, 6), 1),
}


def mid_shoe(rules: Rules, cards: tuple[int, ...], up: int, seed: int) -> HandQuery:
    """The hand, dealt from a shoe of which a random 10 to 60% of the other cards are gone."""
    unseen = remove_cards(full_shoe(rules.decks), (*cards, up))
    rng = np.random.default_rng(seed)
    gone = rng.multivariate_hypergeometric(unseen, int(sum(unseen) * rng.uniform(0.1, 0.6)))
    return HandQuery(cards, up, tuple(int(n) for n in np.array(unseen) - gone))


@pytest.mark.parametrize("name", CASES)
def test_every_move_agrees_with_monte_carlo(name):
    rules, cards, up = CASES[name]
    seed = list(CASES).index(name)
    q = mid_shoe(rules, cards, up, seed)

    def policy(hand: HandQuery) -> Action:
        return advise(hand, rules).best

    for n, (action, ev) in enumerate(advise(q, rules).evs.items()):
        estimate = estimate_ev(q, rules, action, policy, ROUNDS, seed=100 * seed + n, workers=2)
        assert abs(estimate.z(ev)) < MAX_Z, f"{q} {action}: engine {ev:.5f}, simulated {estimate}"


def test_insurance_agrees_with_monte_carlo():
    q = mid_shoe(Rules(), (10, 9), 1, seed=77)
    estimate = estimate_insurance(q.unseen, 1_000_000, seed=1)
    assert abs(estimate.z(advise(q, Rules()).insurance_ev)) < MAX_Z
