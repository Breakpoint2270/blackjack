"""The answers the app asks for: the EV of every move, the next-card odds, the edge on the next round."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from numbers import Integral
from time import perf_counter

import numpy as np

from ..interfaces import (
    Action,
    Advice,
    Counts,
    DealerOdds,
    EdgeEstimate,
    HandQuery,
    Rules,
    full_shoe,
    is_natural,
    legal_actions,
    remove_cards,
)
from .kernels import DOUBLE, HIT, STAND, Start
from .play import (
    DEALER_PIPS,
    Split,
    blackjack_with,
    dealer_blackjack,
    double_table,
    pips,
    play,
    without,
)
from .tables import player_hands


def advise(q: HandQuery, rules: Rules) -> Advice:
    """Exact EV of every legal move on this hand, given the unseen cards.

    Raises ValueError, with a sentence fit for the panel, if the query makes no sense or if too few cards
    are left. "Enough" means: even if every hand the player can end up with (up to the split limit) grows
    to 21, at least 16 pips (aces as 1) stay in the shoe for the dealer. Then no hand can run out of cards,
    whatever comes.
    """
    began = perf_counter()
    shoe = _checked_shoe(q.unseen)
    _check_values((*q.cards, q.dealer_up))
    if len(q.cards) < 2:
        raise ValueError("There is nothing to decide before the hand has two cards.")
    up = q.dealer_up
    actions = legal_actions(q, rules)
    hard = sum(q.cards)
    hands_after_split = q.hands_in_play + 1

    grow = max(0, 21 - hard)
    if Action.SPLIT in actions:
        most_hands = rules.max_split_hands - q.hands_in_play + 1
        grow = max(grow, 21 * most_hands - hard)
    _require_pips(shoe, DEALER_PIPS + grow)
    no_blackjack = _chance_to_act(shoe, up, rules)

    start = Start(min(hard, 21), 1 in q.cards, len(q.cards))
    played = play(shoe, up, rules, start, double_table(rules, q.from_split))
    evs: dict[Action, float] = {}
    for action in actions:
        match action:
            case Action.STAND if hard > 21:
                ev = -no_blackjack
            case Action.STAND if is_natural(q):
                ev = rules.blackjack_payout * (1.0 - dealer_blackjack(shoe, up))
            case Action.STAND:
                ev = played.ev[0, STAND]
            case Action.HIT:
                ev = played.ev[0, HIT]
            case Action.DOUBLE:
                ev = played.ev[0, DOUBLE]
            case Action.SPLIT:
                ev = Split(shoe, q.cards[0], up, rules).value(hands_after_split)
            case Action.SURRENDER:
                ev = -0.5 * no_blackjack
        evs[action] = float(ev / no_blackjack)

    next_card = _next_card(shoe, up, rules)
    odds = played.odds[0] / no_blackjack
    blackjack = 0.0 if rules.dealer_peeks else dealer_blackjack(shoe, up)
    first_decision = len(q.cards) == 2 and not q.from_split
    return Advice(
        query=q,
        best=max(evs, key=evs.__getitem__),
        evs=evs,
        next_card=next_card,
        bust_if_hit=sum(p for v, p in enumerate(next_card, start=1) if hard + v > 21),
        dealer=DealerOdds(
            *map(float, odds), bust=max(0.0, float(1.0 - odds.sum() - blackjack)), blackjack=blackjack
        ),
        insurance_ev=_insurance_ev(shoe) if up == 1 and first_decision else None,
        compute_ms=(perf_counter() - began) * 1000.0,
    )


def next_card_odds(unseen: Counts, dealer_up: int | None, rules: Rules) -> tuple[float, ...]:
    """Exact chance of each value for the next card dealt from the shoe.

    If the dealer shows an ace or a ten and has already checked for blackjack, the hole card is known not
    to complete one. That makes the card in question slightly more likely to be next.
    """
    shoe = _checked_shoe(unseen)
    if dealer_up is None:
        dealer_up = 0
    else:
        _check_values((dealer_up,))
    if shoe.sum() < (2 if rules.dealer_peeks and blackjack_with(dealer_up) else 1):
        raise ValueError("There is no unseen card left that could come next.")
    _chance_to_act(shoe, dealer_up, rules)
    return _next_card(shoe, dealer_up, rules)


def next_round_edge(unseen: Counts, rules: Rules) -> EdgeEstimate:
    """The player's advantage on a round dealt from ``unseen``: the average over all possible deals.

    Best play on every hand, and insurance whenever it is worth it. Raises ValueError if too few cards are
    left for a round that cannot run out of cards: 16 pips for the dealer, 10 for the upcard and 21 for
    every hand the split limit allows.
    """
    began = perf_counter()
    shoe = _checked_shoe(unseen)
    _require_pips(shoe, DEALER_PIPS + 10 + 21 * rules.max_split_hands)
    edge, variance = round_result(shoe, rules)
    return EdgeEstimate(edge, variance, "exact", (perf_counter() - began) * 1000.0)


def warm_up(rules: Rules) -> None:
    """Compile or load everything once, so that the first real question is answered at full speed."""
    shoe = full_shoe(rules.decks)
    next_round_edge(shoe, rules)
    for cards, up in (((8, 8), 10), ((10, 6), 6)):
        advise(HandQuery(cards, up, remove_cards(shoe, (*cards, up))), rules)


def round_result(shoe: np.ndarray, rules: Rules) -> tuple[float, float]:
    """(expected result, variance) of one round with perfect play, per unit bet. No checks."""
    first = second = 0.0
    for up in range(1, 11):
        if shoe[up - 1] > 0:
            for chance, ev, square in _deals(without(shoe, up), up, rules):
                weight = chance * shoe[up - 1] / shoe.sum()
                first += weight * ev
                second += weight * square
    return float(first), float(second - first * first)


def _deals(shoe: np.ndarray, up: int, rules: Rules) -> Iterable[tuple[float, float, float]]:
    """(chance, EV, expected square of the result) for every two cards the player can get."""
    hands = player_hands()
    played = play(shoe, up, rules, Start(0, False, 0), double_table(rules, False))
    left = shoe.sum()
    for a in range(1, 11):
        for b in range(a, 11):
            after_a = without(shoe, a)
            if shoe[a - 1] <= 0 or after_a[b - 1] <= 0:
                continue
            chance = shoe[a - 1] / left * after_a[b - 1] / (left - 1) * (1 if a == b else 2)
            hand = int(hands.after[hands.after[0, a - 1], b - 1])
            rest = without(after_a, b)
            blackjack = dealer_blackjack(rest, up)
            act = 1.0 - blackjack if rules.dealer_peeks else 1.0
            if (a, b) == (1, 10):
                payout, lost = rules.blackjack_payout, 0.0
                ev, square = payout * (1.0 - blackjack), payout**2 * (1.0 - blackjack)
            else:
                ev, square = float(played.value[hand]), float(played.square[hand])
                lost = 2.0 if played.move[hand] == DOUBLE else 1.0
                if a == b and rules.max_split_hands >= 2 and act > 0:
                    split = Split(rest, a, up, rules)
                    if split.value(2) > ev:
                        ev, square, lost = split.value(2), split.square(2), 2.0
                if rules.surrender != "none" and -0.5 * act > ev:
                    ev, square, lost = -0.5 * act, 0.25 * act, 0.5
                if rules.dealer_peeks:
                    # The dealer's blackjack ends the round before the player can add to the bet.
                    ev, square, lost = ev - blackjack, square + blackjack, 1.0
            if up == 1 and _insurance_ev(rest) > 0:
                # Half a bet more: +1 with a dealer blackjack, -1/2 without.
                with_blackjack = -lost * blackjack
                square += 2.0 * (with_blackjack - 0.5 * (ev - with_blackjack))
                square += blackjack + 0.25 * (1.0 - blackjack)
                ev += 0.5 * _insurance_ev(rest)
            yield float(chance), ev, square


def _insurance_ev(shoe: np.ndarray) -> float:
    """Per unit staked on insurance. It pays 2 to 1 if the hole card is a ten."""
    return float(3.0 * shoe[9] / shoe.sum() - 1.0)


def _next_card(shoe: np.ndarray, up: int, rules: Rules) -> tuple[float, ...]:
    left = shoe.sum()
    hole = blackjack_with(up) if rules.dealer_peeks else 0
    if not hole:
        return tuple(float(count / left) for count in shoe)
    # P(next | no blackjack) = P(next) * P(no blackjack | next drawn) / P(no blackjack)
    odds = []
    for v, count in enumerate(shoe, start=1):
        completing = shoe[hole - 1] - (v == hole)
        no_blackjack_then = 1.0 - completing / (left - 1)
        odds.append(float(count / left * no_blackjack_then / (1.0 - shoe[hole - 1] / left)))
    return tuple(odds)


def _chance_to_act(shoe: np.ndarray, up: int, rules: Rules) -> float:
    """Chance that the dealer has no blackjack where that is checked first, otherwise 1."""
    if not rules.dealer_peeks:
        return 1.0
    chance = 1.0 - dealer_blackjack(shoe, up)
    if chance <= 0.0:
        shown = "an ace" if up == 1 else "a ten"
        rest = "a ten" if up == 1 else "an ace"
        raise ValueError(
            f"The dealer shows {shown} and every unseen card is {rest}: the dealer must have blackjack."
        )
    return chance


def _checked_shoe(unseen: Sequence[int]) -> np.ndarray:
    if len(unseen) != 10 or not all(isinstance(n, Integral) and n >= 0 for n in unseen):
        raise ValueError("The unseen cards must be ten whole numbers, none of them negative.")
    return np.array(unseen, np.float64)


def _check_values(values: Iterable[int]) -> None:
    for v in values:
        if not isinstance(v, Integral) or not 1 <= v <= 10:
            raise ValueError(f"{v!r} is not a card value. Values go from 1 (ace) to 10.")


def _require_pips(shoe: np.ndarray, needed: float) -> None:
    if pips(shoe) < needed:
        cards = int(shoe.sum())
        raise ValueError(
            f"Only {cards} unseen card{'' if cards == 1 else 's'} left. That is not enough to be sure the "
            "round can be finished, so there is no exact answer."
        )
