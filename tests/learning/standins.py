"""Small, honest stand-ins for the maths engine, so that the learning tests run in seconds.

``ToyEngine`` really works out expected values. It takes one shortcut the maths engine must not take: every
card is drawn from the same proportions, as if it were put back. The others are ways of being wrong.

Everything in here can be sent to a worker process.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from functools import cache, lru_cache

from blackjack_coach.interfaces import (
    Action,
    Advice,
    Counts,
    DealerOdds,
    EdgeEstimate,
    HandQuery,
    Rules,
    hand_total,
    is_natural,
    legal_actions,
)

VALUES = range(1, 11)


def _add(hard: int, ace: bool, value: int) -> tuple[int, bool]:
    return hard + value, ace or value == 1


def _best(hard: int, ace: bool) -> int:
    return hard + 10 if ace and hard <= 11 else hard


@lru_cache(maxsize=4096)
def _dealer(unseen: Counts, up: int, hits_soft_17: bool, peeks: bool) -> tuple[float, ...]:
    """Chance of 17, 18, 19, 20, 21, bust, blackjack."""
    n = sum(unseen)
    p = [c / n for c in unseen]

    @cache
    def ends(hard: int, ace: bool) -> tuple[float, ...]:
        total = _best(hard, ace)
        if total > 21:
            return (0, 0, 0, 0, 0, 1)
        if total > 17 or (total == 17 and not (hits_soft_17 and total != hard)):
            return (*(float(total == t) for t in (17, 18, 19, 20, 21)), 0.0)
        parts = [(p[v - 1], ends(*_add(hard, ace, v))) for v in VALUES if p[v - 1]]
        return tuple(sum(w * e[i] for w, e in parts) for i in range(6))

    completes = {1: 10, 10: 1}.get(up)
    blackjack = p[completes - 1] if completes else 0.0
    parts = [(p[v - 1], ends(*_add(up, up == 1, v))) for v in VALUES if p[v - 1] and v != completes]
    known = [sum(w * e[i] for w, e in parts) for i in range(6)]
    if peeks and blackjack < 1:
        return (*(k / (1 - blackjack) for k in known), 0.0)
    return (*known, blackjack)


@dataclass(frozen=True)
class ToyEngine:
    """Best play and its EVs if every card were put back after it is drawn."""

    def advise(self, q: HandQuery, rules: Rules) -> Advice:
        return _toy_advice(q, rules)

    def next_round_edge(self, unseen: Counts, rules: Rules) -> EdgeEstimate:
        return EdgeEstimate(edge=-0.005, variance=1.3, method="exact")

    def warm_up(self, rules: Rules) -> None:
        pass


@lru_cache(maxsize=100_000)
def _toy_advice(q: HandQuery, rules: Rules) -> Advice:
    n = sum(q.unseen)
    p = [c / n for c in q.unseen]
    odds = _dealer(q.unseen, q.dealer_up, rules.hit_soft_17, rules.dealer_peeks)

    def stand(hard: int, ace: bool) -> float:
        total = _best(hard, ace)
        if total > 21:
            return -1.0
        below = sum(odds[t - 17] for t in range(17, 22) if t < total)
        above = sum(odds[t - 17] for t in range(17, 22) if t > total)
        return odds[5] + below - above - odds[6]

    @cache
    def play(hard: int, ace: bool) -> float:
        """Best of hit and stand."""
        if _best(hard, ace) > 21:
            return -1.0
        return stand(hard, ace) if _best(hard, ace) == 21 else max(stand(hard, ace), hit(hard, ace))

    def hit(hard: int, ace: bool) -> float:
        return sum(p[v - 1] * play(*_add(hard, ace, v)) for v in VALUES)

    def double(hard: int, ace: bool) -> float:
        return 2 * sum(p[v - 1] * stand(*_add(hard, ace, v)) for v in VALUES)

    def split(card: int) -> float:
        one_card = card == 1 and not rules.hit_split_aces
        total = 0.0
        for v in VALUES:
            hand = _add(card, card == 1, v)
            options = [stand(*hand)] if one_card else [play(*hand)]
            if rules.double_after_split and not one_card:
                options.append(double(*hand))
            total += p[v - 1] * max(options)
        return 2 * total

    me = (sum(q.cards), 1 in q.cards)
    value = {
        Action.STAND: lambda: rules.blackjack_payout * (1 - odds[6]) if is_natural(q) else stand(*me),
        Action.HIT: lambda: hit(*me),
        Action.DOUBLE: lambda: double(*me),
        Action.SPLIT: lambda: split(q.cards[0]),
        Action.SURRENDER: lambda: -0.5,
    }
    evs = {a: value[a]() for a in legal_actions(q, rules)}
    return Advice(
        query=q,
        best=max(evs, key=evs.__getitem__),
        evs=evs,
        next_card=tuple(p),
        bust_if_hit=sum(p[v - 1] for v in VALUES if hand_total((*q.cards, v))[0] > 21),
        dealer=DealerOdds(*odds),
        insurance_ev=3 * p[9] - 1 if q.dealer_up == 1 and len(q.cards) == 2 and not q.from_split else None,
    )


@dataclass(frozen=True)
class AlwaysStands(ToyEngine):
    """A terrible player with correct numbers."""

    def advise(self, q: HandQuery, rules: Rules) -> Advice:
        return replace(super().advise(q, rules), best=Action.STAND)


@dataclass(frozen=True)
class PlaysAtRandom(ToyEngine):
    seed: int = 0

    def advise(self, q: HandQuery, rules: Rules) -> Advice:
        options = legal_actions(q, rules)
        return replace(super().advise(q, rules), best=random.Random(f"{self.seed}{q}").choice(options))


@dataclass(frozen=True)
class DiffersOnNearTies(ToyEngine):
    """Plays like ToyEngine, except that it takes the second best move when that is almost as good."""

    within: float = 0.004

    def advise(self, q: HandQuery, rules: Rules) -> Advice:
        advice = super().advise(q, rules)
        ranked = sorted(advice.evs, key=advice.evs.__getitem__, reverse=True)
        if len(ranked) > 1 and advice.evs[ranked[0]] - advice.evs[ranked[1]] < self.within:
            return replace(advice, best=ranked[1])
        return advice
