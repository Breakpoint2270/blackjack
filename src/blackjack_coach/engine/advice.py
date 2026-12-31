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
    SurrenderRule,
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
    are left. "Enough" means: whatever the hands grow to that the player can end up with (up to the split limit), at
    least 16 pips (aces as 1) stay in the shoe for the dealer. Then no hand can run out of cards, whatever comes.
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
        one_card_each = hard == 2 and not rules.hit_split_aces
        grow = max(grow, (11 * most_hands if one_card_each else _most_pips(most_hands)) - hard)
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
                # Without a peek the dealer may turn out to have blackjack, and a late surrender is then none.
                theirs = 0.0 if rules.dealer_peeks else dealer_blackjack(shoe, up)
                ev = -0.5 * no_blackjack - 0.5 * theirs
        evs[action] = float(ev / no_blackjack)
    if rules.surrender is SurrenderRule.EARLY and Action.SURRENDER in evs:
        # It is chosen before anybody knows of a blackjack, so every move carries the risk of one. (Without
        # a peek the figures carry it already, and ``no_blackjack`` is 1.)
        evs = {a: ev * no_blackjack - (1.0 - no_blackjack) for a, ev in evs.items()}
        evs[Action.SURRENDER] = -0.5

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
        insurance_ev=insurance_ev(shoe) if up == 1 and first_decision else None,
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
    left for a round that cannot run out of cards: 16 pips for the dealer, 10 for the upcard and as many as the
    hands can use that the split limit allows.
    """
    began = perf_counter()
    shoe = _checked_shoe(unseen)
    _require_pips(shoe, DEALER_PIPS + 10 + _most_pips(rules.max_split_hands))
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
            chance = shoe[up - 1] / shoe.sum()
            rest = without(shoe, up)
            ev, square = AgainstUpcard(rest, up, rules).average()
            first += chance * ev
            second += chance * square
    return float(first), float(second - first * first)


class AgainstUpcard:
    """Every way to play every hand against one upcard. ``shoe``: what is unseen before the player's cards."""

    def __init__(self, shoe: np.ndarray, up: int, rules: Rules) -> None:
        self.shoe, self.up, self.rules = shoe, up, rules
        self.start = Start(0, False, 0)
        self.played = play(shoe, up, rules, self.start, double_table(rules, False))
        self.splits: dict[int, Split] = {}
        if rules.max_split_hands >= 2:
            for v in range(1, 11):
                rest = without(shoe, v, 2)
                if rest[v - 1] >= 0 and self.chance_to_act(rest) > 0:
                    self.splits[v] = Split(rest, v, up, rules)

    def chance_to_act(self, unseen: np.ndarray) -> float:
        return 1.0 - dealer_blackjack(unseen, self.up) if self.rules.dealer_peeks else 1.0

    def average(self) -> tuple[float, float]:
        """(EV, expected square of the result) over all two cards the player can get, with best play."""
        first = second = 0.0
        for a in range(1, 11):
            for b in range(a, 11):
                after_a = without(self.shoe, a)
                if self.shoe[a - 1] > 0 and after_a[b - 1] > 0:
                    left = self.shoe.sum()
                    chance = self.shoe[a - 1] / left * after_a[b - 1] / (left - 1) * (1 if a == b else 2)
                    ev, square = self._deal(a, b, without(after_a, b))
                    first += chance * ev
                    second += chance * square
        return first, second

    def _deal(self, a: int, b: int, unseen: np.ndarray) -> tuple[float, float]:
        rules, played = self.rules, self.played
        blackjack = dealer_blackjack(unseen, self.up)
        act = self.chance_to_act(unseen)
        if (a, b) == (1, 10):
            ev = rules.blackjack_payout * (1.0 - blackjack)
            square, lost = rules.blackjack_payout * ev, 0.0
        else:
            hand = two_card_hand(a, b)
            ev, square = float(played.value[hand]), float(played.square[hand])
            lost = 2.0 if played.move[hand] == DOUBLE else 1.0  # what a dealer blackjack takes
            if a == b and a in self.splits and self.splits[a].value(2) > ev:
                ev, square, lost = self.splits[a].value(2), self.splits[a].square(2), 2.0
            if rules.surrender is SurrenderRule.LATE:
                # Without a peek the dealer may turn out to have blackjack, which takes the whole bet after all.
                theirs = 0.0 if rules.dealer_peeks else blackjack
                if -0.5 * act - 0.5 * theirs > ev:
                    ev, square, lost = -0.5 * act - 0.5 * theirs, 0.25 * act + 0.75 * theirs, 1.0
            if rules.dealer_peeks:
                # The dealer's blackjack ends the round before the player can add to the bet.
                ev, square, lost = ev - blackjack, square + blackjack, 1.0
            if rules.surrender is SurrenderRule.EARLY and ev < -0.5:
                ev, square, lost = -0.5, 0.25, 0.5  # half is safe even from a blackjack
        if self.up == 1 and insurance_ev(unseen) > 0:
            # Half a bet more: +1 with a dealer blackjack, -1/2 without.
            with_blackjack = -lost * blackjack
            square += 2.0 * (with_blackjack - 0.5 * (ev - with_blackjack))
            square += blackjack + 0.25 * (1.0 - blackjack)
            ev += 0.5 * insurance_ev(unseen)
        return ev, square


def two_card_hand(a: int, b: int) -> int:
    """The number of this hand in ``player_hands()``."""
    after = player_hands().after
    return int(after[after[0, a - 1], b - 1])


def insurance_ev(shoe: np.ndarray) -> float:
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


def _most_pips(hands: int) -> int:
    """What so many hands can use while the dealer still has to draw: one with 21, the others gone over with 30."""
    return 21 + 30 * (hands - 1)


def _require_pips(shoe: np.ndarray, needed: float) -> None:
    if pips(shoe) < needed:
        cards = int(shoe.sum())
        raise ValueError(
            f"Only {cards} unseen card{'' if cards == 1 else 's'} left. That is not enough to be sure the "
            "round can be finished, so there is no exact answer."
        )
