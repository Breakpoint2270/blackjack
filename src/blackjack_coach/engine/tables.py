"""The two lists all the maths runs on. They depend on the rules of the game only, never on the shoe.

* Every hand a player can hold without busting. The order of the cards does not matter, so a hand is just
  "how many of each value"; there are only 3,083 of them with at most 21 pips (an ace counts as one pip).
* Every way the dealer can finish on 17 to 21. Again the order does not matter for the chance of drawing
  those cards, only the number of orders in which the dealer would really have drawn them.
"""

from __future__ import annotations

from collections import Counter
from functools import cache
from typing import NamedTuple

import numpy as np

#: The dealer never draws more cards than this in one round, and so never more of one value either.
MAX_DEALER_DRAWS = 12


class PlayerHands(NamedTuple):
    """All sets of cards with at most 21 pips, fewest pips first. Set 0 is "no cards"."""

    cards: np.ndarray  # [hand, value - 1] how many cards of that value
    size: np.ndarray  # [hand] number of cards
    pips: np.ndarray  # [hand] sum of the values, aces as 1
    after: np.ndarray  # [hand, value - 1] the hand after one more card, -1 if that is more than 21 pips
    within: np.ndarray  # [pips] how many hands have at most that many pips: they are the first ones


class DealerFinishes(NamedTuple):
    """All sets of cards that take one upcard to a final total of 17 to 21, blackjack left out.

    The chance of drawing a set, in any order the dealer could have drawn it, is::

        orders * product over values of c(c-1)(c-2)...   /  n(n-1)(n-2)...

    with one factor per card drawn, ``c`` cards of that value and ``n`` cards in total. ``factor`` lists
    which of the products in the numerator each set needs, as ``(value - 1) * MAX_DEALER_DRAWS + number - 1``.
    """

    orders: np.ndarray  # [set] in how many orders the dealer can draw it
    total: np.ndarray  # [set] final total minus 17
    size: np.ndarray  # [set] number of cards drawn
    start: np.ndarray  # [set] where its entries in ``factor`` begin; one extra entry at the end
    factor: np.ndarray


@cache
def player_hands() -> PlayerHands:
    found: list[tuple[int, ...]] = []

    def extend(value: int, pips_left: int, counts: tuple[int, ...]) -> None:
        if value == 0:
            found.append(counts)
            return
        for number in range(pips_left // value + 1):
            extend(value - 1, pips_left - number * value, (number, *counts))

    extend(10, 21, ())
    pips = {hand: sum(v * k for v, k in enumerate(hand, start=1)) for hand in found}
    found.sort(key=lambda hand: (pips[hand], hand))
    index = {hand: i for i, hand in enumerate(found)}
    after = [[index.get((*hand[:v], hand[v] + 1, *hand[v + 1 :]), -1) for v in range(10)] for hand in found]
    sums = np.array([pips[hand] for hand in found], np.int64)
    return PlayerHands(
        cards=np.array(found, np.float64),
        size=np.array([sum(hand) for hand in found], np.int64),
        pips=sums,
        after=np.array(after, np.int64),
        within=np.searchsorted(sums, np.arange(22), side="right").astype(np.int64),
    )


def dealer_stands(hard: int, has_ace: bool, hits_soft_17: bool) -> bool:
    """Does the dealer stop on this hand? ``hard`` counts every ace as 1."""
    soft = has_ace and hard <= 11
    total = hard + 10 if soft else hard
    return total > 17 or (total == 17 and not (soft and hits_soft_17))


@cache
def dealer_finishes(up: int, hits_soft_17: bool) -> DealerFinishes:
    # Draw one card at a time and keep, for every set of cards the dealer still draws on, the number of
    # orders that lead to it.
    drawing = Counter({(0,) * 10: 1})
    finished: dict[tuple[int, ...], tuple[int, int]] = {}
    while drawing:
        longer: Counter[tuple[int, ...]] = Counter()
        for hand, orders in drawing.items():
            for v in range(10):
                longer[(*hand[:v], hand[v] + 1, *hand[v + 1 :])] += orders
        drawing = Counter()
        for hand, orders in longer.items():
            hard = up + sum(v * k for v, k in enumerate(hand, start=1))
            has_ace = up == 1 or hand[0] > 0
            if not dealer_stands(hard, has_ace, hits_soft_17):
                drawing[hand] = orders
            elif hard <= 21:
                total = hard + 10 if has_ace and hard <= 11 else hard
                blackjack = total == 21 and sum(hand) == 1
                if not blackjack:
                    finished[hand] = (orders, total)

    factors, start = [], [0]
    for hand in finished:
        factors += [v * MAX_DEALER_DRAWS + number - 1 for v, number in enumerate(hand) if number]
        start.append(len(factors))
    assert max(sum(hand) for hand in finished) <= MAX_DEALER_DRAWS
    return DealerFinishes(
        orders=np.array([orders for orders, _ in finished.values()], np.float64),
        total=np.array([total - 17 for _, total in finished.values()], np.int64),
        size=np.array([sum(hand) for hand in finished], np.int64),
        start=np.array(start, np.int64),
        factor=np.array(factors, np.int64),
    )
