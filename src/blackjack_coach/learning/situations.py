"""Decision situations as they really come up at the table.

Training and gate both need positions a player meets: first decisions, hands after a hit, hands after a split,
at every depth of the shoe, and each as often as it occurs. The simplest way to get exactly that is to play.
So this module shuffles a shoe, starts somewhere in it, deals a few rounds and follows the engine's advice.

It never works out who won. The dealer's hand is played only because its cards leave the shoe, and nothing
in here compares it with the player's. What comes back is the engine's advice for every decision met.
"""

from __future__ import annotations

import numpy as np

from ..interfaces import (
    Action,
    Advice,
    HandQuery,
    Rules,
    StrategyEngine,
    full_shoe,
    hand_total,
    legal_actions,
)

#: Shoes are named by their seed. These two ranges must never touch: the gate is only worth something on
#: shoes the challenger has not seen in training.
TRAINING_SEEDS = range(0, 1_000_000)
GATE_SEEDS = range(2_000_000, 1_000_000_000)

#: Real tables do not reshuffle at exactly the same card every time.
_CUT_JITTER = 0.05
#: A round is only started if this many cards are left, so that it can be finished.
_ENOUGH_FOR_A_ROUND = 30


class _ShoeIsEmpty(Exception):
    pass


class _Shoe:
    """A shuffled shoe, started at a random depth. ``unseen`` is all that nobody has seen face up."""

    def __init__(self, seed: int, rules: Rules) -> None:
        rng = np.random.default_rng(seed)
        size = 52 * rules.decks
        self._cards: list[int] = rng.permutation(np.repeat(np.arange(1, 11), full_shoe(rules.decks))).tolist()
        self._cut = min(size * (rules.penetration + rng.uniform(-_CUT_JITTER, _CUT_JITTER)), size)
        self._unseen = list(full_shoe(rules.decks))
        self._dealt = 0
        for _ in range(rng.integers(0, max(1, int(min(self._cut, size - _ENOUGH_FOR_A_ROUND))))):
            self.deal()

    @property
    def unseen(self) -> tuple[int, ...]:
        return tuple(self._unseen)

    @property
    def another_round(self) -> bool:
        return self._dealt < self._cut and len(self._cards) - self._dealt >= _ENOUGH_FOR_A_ROUND

    def deal(self, *, face_down: bool = False) -> int:
        if self._dealt == len(self._cards):
            raise _ShoeIsEmpty
        card = self._cards[self._dealt]
        self._dealt += 1
        if not face_down:
            self.turn_up(card)
        return card

    def turn_up(self, card: int) -> None:
        self._unseen[card - 1] -= 1


def play_shoe(seed: int, rules: Rules, engine: StrategyEngine, rounds: int) -> list[Advice]:
    """Play up to ``rounds`` rounds from a random depth of shoe number ``seed``; stop at the cut card.

    Returns the engine's advice for every situation with more than one legal move, in the order met. The
    engine's best move is also the one that is played.
    """
    shoe = _Shoe(seed, rules)
    met: list[Advice] = []
    try:
        for _ in range(rounds):
            if not shoe.another_round:
                break
            _play_round(shoe, rules, engine, met)
    except _ShoeIsEmpty:
        pass  # possible only with several splits at the very end of a small shoe
    return met


def _play_round(shoe: _Shoe, rules: Rules, engine: StrategyEngine, met: list[Advice]) -> None:
    first = shoe.deal()
    up = shoe.deal()
    second = shoe.deal()
    hole = shoe.deal(face_down=True)
    if not (rules.dealer_peeks and {up, hole} == {1, 10}):  # otherwise the round is already over
        _play_hands((first, second), up, shoe, rules, engine, met)
    shoe.turn_up(hole)
    dealer = [up, hole]
    while _dealer_draws(dealer, rules):
        dealer.append(shoe.deal())


def _play_hands(
    dealt: tuple[int, int], up: int, shoe: _Shoe, rules: Rules, engine: StrategyEngine, met: list[Advice]
) -> None:
    waiting: list[tuple[int, ...]] = [dealt]
    hands = 1
    while waiting:
        cards = waiting.pop()
        while True:
            if len(cards) == 1:
                cards += (shoe.deal(),)  # a split card gets its second card
            q = HandQuery(cards, up, shoe.unseen, from_split=hands > 1, hands_in_play=hands)
            if len(legal_actions(q, rules)) == 1:
                break  # nothing to decide: 21, bust or split aces
            advice = engine.advise(q, rules)
            met.append(advice)
            if advice.best is Action.SPLIT:
                hands += 1
                waiting.append(cards[1:])
                cards = cards[:1]
            elif advice.best is Action.HIT:
                cards += (shoe.deal(),)
            else:
                if advice.best is Action.DOUBLE:
                    shoe.deal()
                break


def _dealer_draws(cards: list[int], rules: Rules) -> bool:
    total, soft = hand_total(cards)
    return total < 17 or (total == 17 and soft and rules.hit_soft_17)
