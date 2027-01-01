"""One round of blackjack dealt card by card from a real shoe, compiled, for the simulator.

``play_round`` is the whole game: it deals, plays a chart (with or without the count), draws for the dealer
and settles. It knows nothing about bankrolls and takes no EV from the engine, so what comes out of millions
of rounds is an independent measurement of the charts and the rules.

A shoe is an array of card values 1 .. 10 in the order in which they are dealt.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from ..interfaces import HILO_TAGS, Rules, SurrenderRule, full_shoe
from .play import double_table
from .strategy import ENTRIES, SOFT, Strategy

#: The cut card lies at most this share of the shoe away from the usual penetration.
CUT_SPREAD = 0.05

_TAGS = np.array([0, *HILO_TAGS], np.int64)


# -- Random numbers and shuffling ---------------------------------------------------------------------------

_1, _3, _11, _24, _40 = (np.uint64(n) for n in (1, 3, 11, 24, 40))


def random_streams(seed: int, number: int) -> list[np.ndarray]:
    """The state of ``number`` independent generators that depend on nothing but the seed."""
    seeds = np.random.SeedSequence(seed).spawn(number)
    return [np.random.SFC64(s).state["state"]["state"].copy() for s in seeds]


@njit(nogil=True, cache=True)
def uniform(rng):
    """A random number from 0 up to, not including, 1.

    This is numpy's SFC64 generator written out, on a state that numpy seeded. Compiled code can also use a
    numpy ``Generator``, but handing one from function to function takes longer than dealing the cards.
    """
    a, b, c, count = rng[0], rng[1], rng[2], rng[3]
    bits = a + b + count
    rng[0] = b ^ (b >> _11)
    rng[1] = c + (c << _3)
    rng[2] = ((c << _24) | (c >> _40)) + bits
    rng[3] = count + _1
    return (bits >> _11) * 2.0**-53


@njit(nogil=True, cache=True)
def shuffle(cards, start, rng):
    """Fisher-Yates, for the cards from ``start`` on."""
    for i in range(len(cards) - 1, start, -1):
        j = start + int(uniform(rng) * (i - start + 1))
        cards[i], cards[j] = cards[j], cards[i]


@njit(nogil=True, cache=True)
def cut_card(cards, penetration, rng):
    """How many cards lie in front of the cut card. The round in which it comes out is the last one."""
    share = penetration + CUT_SPREAD * (2.0 * uniform(rng) - 1.0)
    return min(max(int(share * cards), 1), cards)


def fresh_shoe(rules: Rules) -> np.ndarray:
    return np.repeat(np.arange(1, 11), full_shoe(rules.decks)).astype(np.int64)


# -- Hands --------------------------------------------------------------------------------------------------

# Here a hand is one number, its entry in the chart: the total, plus SOFT if an ace counts as 11. 0 is a hand
# without cards, and also a bust. So ``hand % SOFT`` is the total.
_SOFT_21 = SOFT + 21


def _every_hand() -> list[tuple[int, int, bool]]:
    """(hand, pips with every ace as 1, soft) for all hands that are not bust."""
    hard = [(pips, pips, False) for pips in range(22)]
    return hard + [(pips + 10 + SOFT, pips, True) for pips in range(1, 12)]


def _one_more_card() -> np.ndarray:
    after = np.zeros((ENTRIES, 11), np.int64)
    for hand, pips, soft in _every_hand():
        for card in range(1, 11):
            now = pips + card
            if (soft or card == 1) and now <= 11:
                after[hand, card] = now + 10 + SOFT
            elif now <= 21:
                after[hand, card] = now
    return after


#: [hand, card]: the hand with that card added.
_AFTER = _one_more_card()


# -- The rules and the player, in the form the compiled code needs ------------------------------------------


class Table(NamedTuple):
    hit_soft_17: bool
    peeks: bool
    early: bool  # surrender is decided before the dealer looks for blackjack
    payout: float
    max_hands: int
    resplit_aces: bool
    one_card_on_aces: bool


def table_for(rules: Rules) -> Table:
    return Table(
        rules.hit_soft_17, rules.dealer_peeks, rules.surrender is SurrenderRule.EARLY,
        float(rules.blackjack_payout), rules.max_split_hands, rules.resplit_aces, not rules.hit_split_aces,
    )  # fmt: skip


# What a chart says about a hand, as bits of one number.
_HIT, _DOUBLE, _DOUBLE_AFTER_SPLIT, _GIVE_UP, _SPLIT = 1, 2, 4, 8, 16
#: Pairs have entries of their own behind those of the hands.
_PAIR = ENTRIES


class Player(NamedTuple):
    """How somebody plays: a strategy reduced to what the rules allow."""

    moves: np.ndarray  # [row, hand or _PAIR + value of the pair, upcard]
    lowest_count: float  # true count of the first row; basic strategy has a single row
    rows_per_count: float
    insurance_from: float


def player_for(strategy: Strategy) -> Player:
    rules, chart, counts = strategy.rules, strategy.chart, strategy.counts
    give_up = _GIVE_UP if rules.surrender is not SurrenderRule.NONE else 0
    split = _SPLIT if rules.max_split_hands > 1 else 0
    hands = chart.hit * _HIT + chart.surrender * give_up
    for from_split, bit in ((False, _DOUBLE), (True, _DOUBLE_AFTER_SPLIT)):
        allowed = double_table(rules, from_split)
        for hand, pips, soft in _every_hand():
            hands[:, hand] += chart.double[:, hand] * (allowed[pips, int(soft)] * bit)
    hands[:, [0, 21, _SOFT_21]] = 0  # nothing to decide
    pairs = chart.split * split + chart.surrender_pair * give_up
    moves = np.ascontiguousarray(np.concatenate([hands, pairs], axis=1), np.uint8)
    rows_per_count = 1.0 / (counts[1] - counts[0]) if len(counts) > 1 else 0.0
    return Player(moves, float(counts[0]), float(rows_per_count), float(strategy.insurance_from))


# -- The round ----------------------------------------------------------------------------------------------


# Two things below look roundabout and are there for speed. Numba counts the users of an array whenever a
# function receives one, and that takes longer than dealing a card. So functions get numbers instead of arrays
# where they can, and the smallest ones are inlined.


class _Deal(NamedTuple):
    """Where dealing stands."""

    at: int  # the next card
    first: int  # the first card of this round
    running: int  # Hi-Lo count of the cards seen
    size: int  # of the whole shoe
    luck: int  # a random number that matters only if the shoe runs out


@njit(nogil=True, cache=True)
def _count(deal, tag):
    return _Deal(deal.at, deal.first, deal.running + tag, deal.size, deal.luck)


@njit(nogil=True, cache=True)
def _shuffle_the_rest(shoe, deal):
    """Out of cards in the middle of a round: as at a real table, all that is not on the table is shuffled.

    The cards on the table go to the front, and dealing goes on behind them. They are also all that has been
    seen of the new shoe, less the hole card, which is the fourth one.
    """
    on_table = deal.size - deal.first
    running = 0
    for n in range(on_table):
        shoe[n], shoe[deal.first + n] = shoe[deal.first + n], shoe[n]
        if n != 3:
            running += _TAGS[shoe[n]]
    rng = np.array([deal.luck, deal.luck, deal.luck, 1], np.uint64)
    for _ in range(12):  # the usual way to start this generator from one number
        uniform(rng)
    shuffle(shoe, on_table, rng)
    return _Deal(on_table, 0, running, deal.size, deal.luck)


@njit(nogil=True, cache=True)
def _next_card(shoe, deal):
    if deal.at == deal.size:
        deal = _shuffle_the_rest(shoe, deal)
    card = shoe[deal.at]
    return card, _Deal(deal.at + 1, deal.first, deal.running + _TAGS[card], deal.size, deal.luck)


@njit(nogil=True, cache=True, inline="always")
def _true_count(deal):
    """While the hole card is unseen: it has been dealt, but it still belongs to the unseen cards."""
    return deal.running * 52.0 / (deal.size - deal.at + 1)


@njit(nogil=True, cache=True, inline="always")
def _says(player, deal, entry, up):
    """What the chart says at the current count: the row with the nearest true count, the lower one if tied."""
    rows, row = player.moves.shape[0], 0
    if rows > 1:
        row = int(np.ceil((_true_count(deal) - player.lowest_count) * player.rows_per_count - 0.5))
        row = min(max(row, 0), rows - 1)
    return player.moves[row, entry, up]


@njit(nogil=True, cache=True, inline="always")
def _play_hand(shoe, deal, player, up, hand, double):
    """Play a hand out. ``double``: the bit that stands for doubling here, 0 if the player cannot double.

    Returns the final hand, its stake and the deal.
    """
    if _says(player, deal, hand, up) & double:
        card, deal = _next_card(shoe, deal)
        return _AFTER[hand, card], 2, deal
    while _says(player, deal, hand, up) & _HIT:
        card, deal = _next_card(shoe, deal)
        hand = _AFTER[hand, card]
    return hand, 1, deal


@njit(nogil=True, cache=True)
def play_round(shoe, at, running, luck, table, player, purse, finals):
    """Deal one round from ``shoe[at:]`` to a single seat: player, upcard, player, hole card, then the play.

    ``running``: the Hi-Lo count of ``shoe[:at]``.
    ``luck``: any random whole number. It decides the new order if the shoe runs out during the round.
    ``purse``: how many bets the player owns. Doubling, splitting and insurance need the money for it.
    ``finals``: scratch space for four hands, [number, (final hand, stake)].

    Returns the result in bets, the position of the next card and the running count, which has every card of
    the round in it. If the cards ran out, the position is the end of the shoe, so that it is shuffled next.
    """
    deal = _Deal(at, at, running, len(shoe), luck)
    first, deal = _next_card(shoe, deal)
    up, deal = _next_card(shoe, deal)
    second, deal = _next_card(shoe, deal)
    hole, deal = _next_card(shoe, deal)
    deal = _count(deal, -_TAGS[hole])  # nobody has seen the hole card yet
    hand = _AFTER[_AFTER[0, first], second]
    dealer = _AFTER[_AFTER[0, up], hole]
    dealer_blackjack = dealer == _SOFT_21

    result = 0.0
    paid = 1.0
    if up == 1 and purse >= 1.5 and _true_count(deal) >= player.insurance_from:
        result += 1.0 if dealer_blackjack else -0.5
        paid = 1.5

    hands = 0  # that wait for the dealer's cards
    if hand == _SOFT_21:
        result += 0.0 if dealer_blackjack else table.payout
    else:
        says = _says(player, deal, _PAIR + first if first == second else hand, up)
        if says & _GIVE_UP and table.early:
            result -= 0.5  # before the dealer looks, so it is safe from a blackjack too
        elif dealer_blackjack and table.peeks:
            result -= 1.0
        elif says & _GIVE_UP:
            result -= 1.0 if dealer_blackjack else 0.5  # without a peek a late one can come too late
        elif says & _SPLIT and purse >= paid + 1.0:
            paid += 1.0
            hands = 2
            done = 0
            while done < hands:
                card, deal = _next_card(shoe, deal)
                if (
                    card == first
                    and hands < table.max_hands
                    and (first != 1 or table.resplit_aces)
                    and purse >= paid + 1.0
                    and _says(player, deal, _PAIR + first, up) & _SPLIT
                ):
                    paid += 1.0
                    hands += 1
                    continue  # one more hand to come, and this one is back to a single card
                hand, stake = _AFTER[_AFTER[0, first], card], 1
                if first != 1 or not table.one_card_on_aces:
                    double = _DOUBLE_AFTER_SPLIT if purse >= paid + 1.0 else 0
                    hand, stake, deal = _play_hand(shoe, deal, player, up, hand, double)
                paid += stake - 1.0
                finals[done, 0], finals[done, 1] = hand, stake
                done += 1
        else:
            double = _DOUBLE if purse >= paid + 1.0 else 0
            hand, stake, deal = _play_hand(shoe, deal, player, up, hand, double)
            finals[0, 0], finals[0, 1] = hand, stake
            hands = 1

    alive = False
    for n in range(hands):
        alive |= finals[n, 0] != 0
    while alive and (0 < dealer % SOFT < 17 or (dealer == SOFT + 17 and table.hit_soft_17)):
        card, deal = _next_card(shoe, deal)
        dealer = _AFTER[dealer, card]
    for n in range(hands):
        total, stake = finals[n, 0] % SOFT, finals[n, 1]
        if total == 0 or total < dealer % SOFT or dealer_blackjack:
            result -= stake
        elif total > dealer % SOFT:
            result += stake
    # The first card of the round only ever moves when the cards ran out. By now the hole card has been seen.
    return result, (deal.at if deal.first == at else len(shoe)), deal.running + _TAGS[hole]
