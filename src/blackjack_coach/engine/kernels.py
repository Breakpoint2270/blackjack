"""The compiled loops: dealer odds for many hands at once, playing a hand out, how often hands come up.

They all look at one *starting hand* and a shoe from which its cards are already gone. "Hand i" then means
the starting hand plus card set i of ``tables.player_hands()``, with those cards gone from the shoe too.
Drawing a card always leads to a hand with more pips, and hands are numbered by pips, so walking through the
numbers backwards has every follow-up hand ready when it is needed.

**Dealer blackjack.** With a peek the player only acts when the dealer does not have blackjack. Instead of
carrying conditional chances around, every result here is counted as 0 when the dealer has blackjack: it is
the expected result *times the chance of no blackjack*. These numbers can simply be averaged over the next
card, because "no blackjack" is the same event before and after the draw. Dividing by the chance of no
blackjack once, at the very end, gives the conditional EV. Without a peek a blackjack is just a loss.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from .tables import MAX_DEALER_DRAWS

STAND, HIT, DOUBLE = 0, 1, 2

#: Hands handled together, so that the processor can work on several with one instruction.
_BATCH = 64


class Start(NamedTuple):
    """The hand before any further card."""

    hard: int  # total with aces as 1
    ace: bool
    cards: int


@njit(nogil=True, cache=True)
def dealer_odds(shoe, hands, n, finishes, odds):
    """Fill ``odds[hand, total - 17]`` for the first ``n`` hands: the dealer ends on 17 .. 21, no blackjack.

    The rest up to 1 is a dealer bust or a blackjack.
    """
    product = np.empty((10 * MAX_DEALER_DRAWS, _BATCH))  # c, c(c-1), c(c-1)(c-2), ... for each value
    per_draw = np.empty((MAX_DEALER_DRAWS + 1, _BATCH))  # 1 / (n(n-1)...) for 0, 1, 2 ... cards drawn
    chance = np.empty(_BATCH)
    sums = np.empty((5, _BATCH))
    in_shoe = shoe.sum()
    for first in range(0, n, _BATCH):
        m = min(_BATCH, n - first)
        for v in range(10):
            for h in range(m):
                count = shoe[v] - hands.cards[first + h, v]
                x = 1.0
                for j in range(MAX_DEALER_DRAWS):
                    x *= count - j
                    product[v * MAX_DEALER_DRAWS + j, h] = x
        for h in range(m):
            left = in_shoe - hands.size[first + h]
            x = 1.0
            per_draw[0, h] = x
            for j in range(MAX_DEALER_DRAWS):
                x = x / (left - j) if left > j else 0.0
                per_draw[j + 1, h] = x
        sums[:] = 0.0
        for s in range(finishes.size.shape[0]):
            orders = finishes.orders[s]
            draws = per_draw[finishes.size[s]]
            for h in range(m):
                chance[h] = orders * draws[h]
            for f in range(finishes.start[s], finishes.start[s + 1]):
                factor = product[finishes.factor[f]]
                for h in range(m):
                    chance[h] *= factor[h]
            total = sums[finishes.total[s]]
            for h in range(m):
                total[h] += chance[h]
        for h in range(m):
            for t in range(5):
                odds[first + h, t] = sums[t, h]


@njit(nogil=True, cache=True)
def _total(hands, i, start):
    """Best total of a hand that has not bust."""
    hard = start.hard + hands.pips[i]
    return hard + 10 if (start.ace or hands.cards[i, 0] > 0) and hard <= 11 else hard


@njit(nogil=True, cache=True)
def play_out(
    shoe, hands, n, start, odds, blackjack_with, peeks, may_double, choose, move, ev, value, square
):  # fmt: skip
    """Expected results of the first ``n`` hands, from the last to the first.

    ``blackjack_with``: the hole card that gives the dealer blackjack (10, 1, or 0 for "impossible").
    ``may_double[hard, soft]``: doubling is allowed on these two-card hands.
    ``choose``: True picks the best move for each hand and writes it to ``move``; False follows ``move``.
    Results, all in units of the bet and all counted as 0 on a peeked dealer blackjack:
    ``ev[hand, STAND | HIT | DOUBLE]`` (-inf where not allowed), ``value`` (the EV of the move made) and
    ``square`` (expected square of the result, for the variance).
    """
    in_shoe = shoe.sum()
    stand_square = np.empty(n)
    for i in range(n - 1, -1, -1):
        missing = False
        for v in range(10):
            missing |= hands.cards[i, v] >= shoe[v] + 1  # an average shoe can hold fractions of cards
        if missing:
            ev[i, :] = 0.0
            value[i] = square[i] = stand_square[i] = 0.0
            if choose:
                move[i] = STAND
            continue
        hard = start.hard + hands.pips[i]
        total = _total(hands, i, start)
        soft = total != hard
        held = start.cards + hands.size[i]
        left = in_shoe - hands.size[i]
        completing = shoe[blackjack_with - 1] - hands.cards[i, blackjack_with - 1] if blackjack_with else 0.0
        blackjack = completing / left if left > 0 else 0.0

        dealer_lower = 0.0
        dealer_higher = 0.0
        dealer_same = 0.0
        for t in range(5):
            if 17 + t < total:
                dealer_lower += odds[i, t]
            elif 17 + t > total:
                dealer_higher += odds[i, t]
            else:
                dealer_same += odds[i, t]
        dealer_bust = 1.0 - blackjack - dealer_lower - dealer_same - dealer_higher
        win = dealer_bust + dealer_lower
        lose = dealer_higher if peeks else dealer_higher + blackjack
        ev[i, STAND] = win - lose
        stand_square[i] = win + lose

        ev[i, HIT] = -np.inf
        ev[i, DOUBLE] = -np.inf
        hit_square = 0.0
        double_square = 0.0
        if total < 21:
            two_cards = held == 2 and may_double[hard, int(soft)]
            hit = 0.0
            double = 0.0
            for v in range(10):
                count = shoe[v] - hands.cards[i, v]
                if count <= 0:
                    continue
                p = count / left
                after = hands.after[i, v]
                if 0 <= after < n:
                    hit += p * value[after]
                    hit_square += p * square[after]
                    double += p * ev[after, STAND]
                    double_square += p * stand_square[after]
                else:
                    lost = 1.0
                    if peeks and blackjack_with and left > 1:
                        lost -= (completing - (v == blackjack_with - 1)) / (left - 1)
                    hit -= p * lost
                    hit_square += p * lost
                    double -= p * lost
                    double_square += p * lost
            ev[i, HIT] = hit
            if two_cards:
                ev[i, DOUBLE] = 2.0 * double
                double_square *= 4.0

        if choose:
            move[i] = STAND
            if held < 2:
                move[i] = HIT  # the deal goes on
            else:
                if ev[i, HIT] > ev[i, STAND]:
                    move[i] = HIT
                if ev[i, DOUBLE] > ev[i, move[i]]:
                    move[i] = DOUBLE
        value[i] = ev[i, move[i]]
        square[i] = (stand_square[i], hit_square, double_square)[move[i]]


@njit(nogil=True, cache=True)
def how_often(shoe, hands, n, start, move, reached, staked):
    """Follow ``move`` from the starting hand on. Only the cards count here, not what the dealer has.

    ``reached[hand]``: chance that the hand comes up. ``staked[total]``: chance that the hand ends on this
    total times the stake then on the table, 2 after a double; ``staked[22]`` is for busts.
    """
    in_shoe = shoe.sum()
    reached[:n] = 0.0
    staked[:] = 0.0
    reached[0] = 1.0
    for i in range(n):
        if reached[i] == 0.0:
            continue
        if move[i] == STAND:
            staked[_total(hands, i, start)] += reached[i]
            continue
        left = in_shoe - hands.size[i]
        for v in range(10):
            count = shoe[v] - hands.cards[i, v]
            if count <= 0:
                continue
            p = reached[i] * count / left
            after = hands.after[i, v]
            alive = 0 <= after < n
            if move[i] == DOUBLE:
                staked[_total(hands, after, start) if alive else 22] += 2.0 * p
            elif alive:
                reached[after] += p
            else:
                staked[22] += p
