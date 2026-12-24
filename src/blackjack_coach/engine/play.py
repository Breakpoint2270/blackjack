"""What one hand is worth when it is played out perfectly, and what splitting a pair is worth.

Everything here works on a shoe of unseen cards given as ten floats, and returns results in units of the
bet *times the chance that the dealer has no blackjack* where the dealer peeks (see ``kernels``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from ..interfaces import Action, HandQuery, Rules, legal_actions
from . import kernels
from .kernels import HIT, STAND, Start
from .tables import dealer_finishes, player_hands

#: Pips (aces as 1) that must stay unseen for the dealer. Enough to take any upcard to 17, and always at
#: least two cards, so that there is a hole card and a next card.
DEALER_PIPS = 16

_PIPS = np.arange(1.0, 11.0)


class Played(NamedTuple):
    """Every hand that can grow out of one starting hand, numbered as in ``tables.player_hands()``."""

    odds: np.ndarray  # [hand, total - 17] chance of the dealer's final totals 17 .. 21
    ev: np.ndarray  # [hand, STAND | HIT | DOUBLE]
    value: np.ndarray  # [hand] EV of the move made
    square: np.ndarray  # [hand] expected square of the result
    move: np.ndarray  # [hand] STAND, HIT or DOUBLE


def pips(shoe: np.ndarray) -> float:
    return float(shoe @ _PIPS)


def without(shoe: np.ndarray, value: int, number: int = 1) -> np.ndarray:
    """The shoe after ``number`` more cards of one value are gone."""
    left = shoe.copy()
    left[value - 1] -= number
    return left


def blackjack_with(up: int) -> int:
    """The hole card that makes a blackjack with this upcard, 0 if none does."""
    return {1: 10, 10: 1}.get(up, 0)


def dealer_blackjack(shoe: np.ndarray, up: int) -> float:
    """Chance that the hole card gives the dealer blackjack."""
    hole = blackjack_with(up)
    return float(shoe[hole - 1] / shoe.sum()) if hole else 0.0


@lru_cache(maxsize=64)
def double_table(rules: Rules, from_split: bool) -> np.ndarray:
    """``[hard total, soft]``: may a two-card hand with that total be doubled?"""
    table = np.zeros((22, 2), np.bool_)
    for a in range(1, 11):
        for b in range(1, a + 1):
            # The ace goes last: a first card that is an ace would mean split aces.
            q = HandQuery((a, b), 2, (0,) * 10, from_split=from_split, hands_in_play=rules.max_split_hands)
            table[a + b, int(b == 1)] = Action.DOUBLE in legal_actions(q, rules)
    return table


def dealer_odds(shoe: np.ndarray, up: int, rules: Rules, hands: int) -> np.ndarray:
    odds = np.empty((hands, 5))
    kernels.dealer_odds(shoe, player_hands(), hands, dealer_finishes(up, rules.hit_soft_17), odds)
    return odds


def play(
    shoe: np.ndarray,
    up: int,
    rules: Rules,
    start: Start,
    may_double: np.ndarray,
    *,
    move: np.ndarray | None = None,
    odds: np.ndarray | None = None,
) -> Played:
    """Play the starting hand out: perfectly, or by the given ``move`` of every hand."""
    hands = player_hands()
    n = int(hands.within[21 - start.hard])
    if odds is None:
        odds = dealer_odds(shoe, up, rules, n)
    choose = move is None
    if move is None:
        move = np.empty(n, np.int64)
    ev, value, square = np.empty((n, 3)), np.empty(n), np.empty(n)
    kernels.play_out(
        shoe, hands, n, start, odds, blackjack_with(up), rules.dealer_peeks, may_double, choose,
        move, ev, value, square,
    )  # fmt: skip
    return Played(odds, ev, value, square, move)


def how_often(shoe: np.ndarray, start: Start, move: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(chance that each hand comes up, chance times stake of each final total 0 .. 22, 22 being a bust)."""
    reached, staked = np.empty(len(move)), np.empty(23)
    kernels.how_often(shoe, player_hands(), len(move), start, move, reached, staked)
    return reached, staked


class Split:
    """Splitting one pair against one upcard. ``shoe`` is what is unseen, both cards of the pair gone.

    **Split once.** Each of the two hands starts with one card of the pair and is played by the best policy
    that looks only at its own cards. The second hand is dealt later, but in a shuffled shoe later cards are
    as random as earlier ones: whatever the first hand drew, on average the second hand and the dealer face
    the same shoe. So the split is worth exactly twice one hand. The two results are not independent, but
    that does not matter for an average.

    **Split again.** Now a hand's result does depend on the others, because how many hands there are depends
    on their second cards. Every hand still follows the same policy, the one made for ``shoe``. Take any
    order in which second cards that are "pair cards" and "others" can come. The value of one hand in that
    case is its expected result *times* the indicator that the other second cards are what they are, and by
    the same argument as above it does not matter when those cards are dealt:

    * a pair card that is known to come is simply one card less in the shoe (``gone`` counts them);
    * "m other second cards are not pair cards" follows by inclusion and exclusion:
      ``A(m, gone) = A(m-1, gone) - P(pair card | gone) * A(m-1, gone + 1)``.

    That is exact. Whether to split a new pair again is decided by comparing the two EVs, and ``advise``
    uses the same comparison for a pair that came from a split.
    """

    def __init__(self, shoe: np.ndarray, pair: int, up: int, rules: Rules) -> None:
        self.shoe, self.pair, self.up, self.rules = shoe, pair, up, rules
        self._start = Start(pair, pair == 1, 1)
        self._one_card_only = pair == 1 and not rules.hit_split_aces
        self._pair_hand = int(player_hands().after[0, pair - 1])
        # Several ways to split again are compared, and they need the same numbers over and over.
        self._known: dict[tuple, Any] = {}

    def _once(self, key: tuple, compute: Callable[[], Any]) -> Any:
        if key not in self._known:
            self._known[key] = compute()
        return self._known[key]

    def _shoe(self, gone: int) -> np.ndarray:
        return without(self.shoe, self.pair, gone)

    def _pair_chance(self, gone: int) -> float:
        """Chance that a second card is a pair card once ``gone`` of them have come."""
        left = self.shoe[self.pair - 1] - gone
        return float(left / (self.shoe.sum() - gone)) if left > 0 else 0.0

    def _odds(self, gone: int) -> np.ndarray:
        hands = int(player_hands().within[21 - self.pair])
        return self._once(("odds", gone), lambda: dealer_odds(self._shoe(gone), self.up, self.rules, hands))

    def _play(self, gone: int, move: np.ndarray | None) -> Played:
        may_double = double_table(self.rules, True)
        return play(
            self._shoe(gone), self.up, self.rules, self._start, may_double, move=move, odds=self._odds(gone)
        )

    def _best(self, gone: int) -> Played:
        """One split hand, played as well as possible by somebody who sees only its own cards."""

        def compute() -> Played:
            if not self._one_card_only:
                return self._play(gone, None)
            move = np.full(len(self._odds(gone)), STAND, np.int64)
            move[0] = HIT
            return self._play(gone, move)

        return self._once(("best", gone), compute)

    def _one_hand(self, policy: int, gone: int) -> tuple[float, float]:
        """Expected result of one hand, and the part of it from second cards that are not pair cards.

        ``policy`` names the shoe its moves were worked out for, ``gone`` the shoe it is dealt from.
        """

        def compute() -> tuple[float, float]:
            played = self._best(gone) if policy == gone else self._play(gone, self._best(policy).move)
            with_pair_card = self._pair_chance(gone) * played.value[self._pair_hand]
            return float(played.value[0]), float(played.value[0] - with_pair_card)

        return self._once(("one hand", policy, gone), compute)

    def value(self, hands: int, gone: int = 0) -> float:
        """Expected total result of the split. ``hands``: how many hands are in play right after it."""

        def one_hand(more_gone: int) -> tuple[float, float]:
            return self._one_hand(gone, gone + more_gone)

        return self._once(("value", hands, gone), lambda: self._over_all_hands(one_hand, hands, gone))

    def _splits_again(self, hands: int, gone: int) -> bool:
        """A split hand got a pair card and there are ``hands`` hands: is it worth splitting again?"""
        if (
            hands >= self.rules.max_split_hands
            or (self.pair == 1 and not self.rules.resplit_aces)
            or self._pair_chance(gone) == 0.0
        ):
            return False
        return self.value(hands + 1, gone + 1) > self._best(gone).value[self._pair_hand]

    def _over_all_hands(
        self,
        one_hand: Callable[[int], tuple[float, float]],
        hands: int,
        gone: int = 0,
        weight: Callable[[int], float] = lambda final_hands: 1.0,
    ) -> float:
        """Sum of a per-hand quantity over all hands the split ends up with.

        ``one_hand(g)`` gives its expectation for any second card, and only for second cards that are not
        pair cards, when ``g`` more pair cards are gone.
        """
        again = 0
        while self._splits_again(hands + again, gone):
            again += 1

        def given_others(kind: int, others: int, g: int) -> float:
            """``one_hand(g)[kind]`` times the indicator that ``others`` more cards are not pair cards."""
            if others == 0:
                return one_hand(g)[kind]
            p = self._pair_chance(gone + g)
            result = given_others(kind, others - 1, g)
            return result - p * given_others(kind, others - 1, g + 1) if p else result

        any_card, no_pair_card = 0, 1
        total = 0.0
        # ways[done] = in how many orders ``extra`` pair cards and ``done`` finished hands can have come.
        ways = {0: 1}
        chance = 1.0  # that the first ``extra`` second cards are pair cards
        for extra in range(again + 1):
            if chance == 0.0:
                break
            count = 2 + extra
            if extra == again:
                # No more splitting: the unfinished hands take whatever comes.
                for done, orders in ways.items():
                    part = (count - done) * given_others(any_card, done, extra)
                    if done:
                        part += done * given_others(no_pair_card, done - 1, extra)
                    total += orders * chance * weight(count) * part
                break
            next_ways: dict[int, int] = defaultdict(int)
            orders = 0
            for done in range(count):
                orders += ways.get(done, 0)  # the previous hand was finished, or a pair card came
                next_ways[done] = orders
            # All hands finished without another pair card.
            total += orders * chance * weight(count) * count * given_others(no_pair_card, count - 1, extra)
            ways = next_ways
            chance *= self._pair_chance(gone + extra)
        return total

    def square(self, hands: int) -> float:
        """Expected square of the total result, for the variance. An approximation.

        Exact are each hand's own square and the average number of hands. The product of two hands' results
        is taken as if, *once the dealer's final total is known*, the hands were independent. They nearly
        are: what is left is that they draw from the same few hundred cards.
        """
        best = self._best(0)
        _, staked = how_often(self.shoe, self._start, best.move)
        blackjack = dealer_blackjack(self.shoe, self.up)
        dealer = [(17 + t, p) for t, p in enumerate(best.odds[0])]
        dealer.append((0, 1.0 - blackjack - float(best.odds[0].sum())))  # a bust loses to every total
        if not self.rules.dealer_peeks:
            dealer.append((22, blackjack))  # beats every total
        totals = np.arange(23)
        together = 0.0
        for final, p in dealer:
            result = np.where(totals == 22, -1, np.sign(totals - final))
            together += p * float(result @ staked) ** 2

        def number(gone: int) -> tuple[float, float]:
            return 1.0, 1.0 - self._pair_chance(gone)

        average_hands = self._over_all_hands(number, hands)
        pairs_of_hands = self._over_all_hands(number, hands, weight=lambda final_hands: final_hands - 1)
        return average_hands * float(best.square[0]) + pairs_of_hands * together
