"""Independent Monte Carlo estimate of the EV of one blackjack decision.

This module was written before the maths engine and shares no code with it, so agreement between the two
means something. It works the way a real table does:

1. the dealer's hole card is dealt first, face down;
2. with a peeking dealer, deals where the dealer turns out to have blackjack are thrown away, because
   the player would never have had this decision. Where an early surrender is on offer the decision comes
   before the look, so they count instead, as a lost bet;
3. the player acts, drawing real cards without replacement;
4. the dealer plays out the hand and bets are settled.

The engine instead reasons with conditional probabilities and never simulates anything.

The one thing taken from outside is the *policy*: which move to make on the hands reached later. An EV is
only defined for a given way of playing on, so both sides have to value the same one. The policy sees only
the hand's own cards, never the other split hand's.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from ..interfaces import Action, Counts, HandQuery, Rules, remove_cards

type Policy = Callable[[HandQuery], Action]

_STAND, _HIT, _DOUBLE = 0, 1, 2
_CODE = {Action.STAND: _STAND, Action.HIT: _HIT, Action.DOUBLE: _DOUBLE}


@dataclass(frozen=True, slots=True)
class McEstimate:
    mean: float
    sem: float  # standard error of the mean
    n: int

    @property
    def ci95(self) -> tuple[float, float]:
        return self.mean - 1.959964 * self.sem, self.mean + 1.959964 * self.sem

    def z(self, claimed: float) -> float:
        """How many standard errors the claimed value is away from this estimate."""
        return (claimed - self.mean) / self.sem if self.sem else (0.0 if claimed == self.mean else np.inf)


def _total(cards: tuple[int, ...]) -> int:
    """Best total, counting one ace as 11 if that does not bust."""
    s = sum(cards)
    return s + 10 if 1 in cards and s <= 11 else s


@dataclass(slots=True)
class _Table:
    """Every hand reachable from a start hand: its total, the policy's move, and where each card leads."""

    total: np.ndarray
    move: np.ndarray
    after: np.ndarray  # after[hand, value - 1] is the next hand, or -1 for a bust


def _reachable(start: HandQuery, policy: Policy, first: Action | None, ask_at_start: bool) -> _Table:
    """Walk through all hands that can come up. ``first`` forces the move on the start hand."""
    ids: dict[tuple[int, ...], int] = {}
    todo: list[HandQuery] = []

    def index(q: HandQuery) -> int:
        key = tuple(sorted(q.cards))
        if key not in ids:
            ids[key] = len(ids)
            todo.append(q)
        return ids[key]

    index(start)
    totals, moves, afters = [], [], []
    done = 0
    while done < len(todo):
        q = todo[done]
        total = _total(q.cards)
        if done == 0 and first is not None:
            move = _CODE[first]
        elif (done == 0 and not ask_at_start) or len(q.cards) == 1:
            move = _HIT  # a lone split card always gets its second card
        elif total >= 21:
            move = _STAND
        else:
            move = _CODE[policy(q)]
        row = [-1] * 10
        if move != _STAND:
            for v in range(1, 11):
                if q.unseen[v - 1] > 0 and _total((*q.cards, v)) <= 21:
                    row[v - 1] = index(replace(q, cards=(*q.cards, v), unseen=remove_cards(q.unseen, (v,))))
        totals.append(total)
        moves.append(move)
        afters.append(row)
        done += 1
    return _Table(np.array(totals, np.int64), np.array(moves, np.int64), np.array(afters, np.int64))


@njit(nogil=True, cache=True)
def _draw(cards, left):
    """Take one random card out of ``cards`` (which holds ``left`` cards) and return its value."""
    k = np.random.randint(0, left)
    v = 0
    while k >= cards[v]:
        k -= cards[v]
        v += 1
    cards[v] -= 1
    return v + 1


@njit(nogil=True, cache=True)
def _dealer_plays(up, hole, cards, left, hits_soft_17):
    """Final dealer total; anything above 21 is a bust."""
    hard = up + hole
    ace = up == 1 or hole == 1
    while True:
        soft = ace and hard + 10 <= 21
        total = hard + 10 if soft else hard
        if total > 17 or (total == 17 and not (soft and hits_soft_17)):
            return total
        v = _draw(cards, left)
        left -= 1
        hard += v
        ace = ace or v == 1


@njit(nogil=True, cache=True)
def _run(
    unseen, up, hits_soft_17, peeks, early, natural, payout,
    total, move, after,
    pair, others, max_hands, resplit_ok, one_card_only,
    n, seed,
):  # fmt: skip
    """Play ``n`` rounds; return the sum and the sum of squares of the results.

    ``pair`` is 0 for an ordinary hand. For a split it is the pair's value and hand 0 of the table is a
    single card of that value. ``others`` is how many hands an earlier split has put beside this one: they
    are not played here, but they count towards ``max_hands``.
    """
    np.random.seed(seed)
    n_unseen = unseen.sum()
    cards = np.empty(10, np.int64)
    finals = np.empty(8, np.int64)  # final total of each hand, 0 for a bust
    stakes = np.empty(8, np.float64)
    s1 = 0.0
    s2 = 0.0
    done = 0
    while done < n:
        cards[:] = unseen
        left = n_unseen
        hole = 0
        if peeks:
            hole = _draw(cards, left)
            left -= 1
            if (up == 1 and hole == 10) or (up == 10 and hole == 1):
                if early:  # what the move is weighed against: it is never made, and the bet is lost
                    s1 -= 1.0
                    s2 += 1.0
                    done += 1
                continue  # dealer blackjack: the round is over before the player can act

        hands = 2 if pair else 1
        h = 0
        while h < hands:
            stake = 1.0
            node = 0
            alive = True
            if pair:
                v = _draw(cards, left)
                left -= 1
                if v == pair and hands + others < max_hands and resplit_ok[hands + others]:
                    hands += 1
                    continue  # this hand is one card again and gets a new second card
                node = after[0, v - 1]
            while not (pair and one_card_only):
                m = move[node]
                if m == 0:
                    break
                v = _draw(cards, left)
                left -= 1
                node = after[node, v - 1]
                if m == 2:
                    stake = 2.0
                if node < 0:
                    alive = False
                    break
                if m == 2:
                    break
            finals[h] = total[node] if alive else 0
            stakes[h] = stake
            h += 1

        dealer_blackjack = False
        if not peeks:
            hole = _draw(cards, left)
            left -= 1
            dealer_blackjack = (up == 1 and hole == 10) or (up == 10 and hole == 1)

        result = 0.0
        if natural:
            result = 0.0 if dealer_blackjack else payout
        elif dealer_blackjack:
            for i in range(hands):
                result -= stakes[i]
        else:
            anyone_left = False
            for i in range(hands):
                anyone_left = anyone_left or finals[i] > 0
            dealer = _dealer_plays(up, hole, cards, left, hits_soft_17) if anyone_left else 0
            for i in range(hands):
                if finals[i] == 0:
                    result -= stakes[i]
                elif dealer > 21 or finals[i] > dealer:
                    result += stakes[i]
                elif finals[i] < dealer:
                    result -= stakes[i]
        s1 += result
        s2 += result * result
        done += 1
    return s1, s2


def estimate_ev(
    q: HandQuery, rules: Rules, action: Action, policy: Policy, n: int, seed: int, workers: int = 1
) -> McEstimate:
    """Average result, per unit bet, of taking ``action`` on ``q`` and then following ``policy``.

    ``policy`` is asked with exact HandQuery objects: for later hands of an ordinary hand their
    ``unseen`` has this hand's extra cards removed; for split hands ``from_split`` is set.
    """
    if action is Action.SURRENDER:
        if rules.surrender == "late" and not rules.dealer_peeks:
            # Half the bet comes back, unless the dealer turns out to have blackjack.
            completing = {1: q.unseen[9], 10: q.unseen[0]}.get(q.dealer_up, 0)
            lost = _how_often(completing, sum(q.unseen), n, seed)
            return _summary(-0.5 * (n - lost) - lost, 0.25 * (n - lost) + lost, n)
        return McEstimate(-0.5, 0.0, n)
    if action is Action.INSURANCE:
        raise ValueError("use estimate_insurance")

    pair = 0
    one_card_only = False
    resplit_ok = np.zeros(8, np.bool_)
    if action is Action.SPLIT:
        pair = q.cards[0]
        if len(q.cards) != 2 or q.cards[1] != pair:
            raise ValueError("only a pair can be split")
        one_card_only = pair == 1 and not rules.hit_split_aces
        # The policy for a split hand that cannot be split any further.
        single = HandQuery(
            (pair,), q.dealer_up, q.unseen, from_split=True, hands_in_play=rules.max_split_hands
        )
        table = _reachable(single, policy, None, ask_at_start=False)
        if q.unseen[pair - 1] > 0 and (pair != 1 or rules.resplit_aces):
            again = remove_cards(q.unseen, (pair,))
            for hands in range(q.hands_in_play + 1, rules.max_split_hands):
                resplit_ok[hands] = (
                    policy(HandQuery((pair, pair), q.dealer_up, again, from_split=True, hands_in_play=hands))
                    is Action.SPLIT
                )
    else:
        table = _reachable(q, policy, action, ask_at_start=True)

    natural = action is Action.STAND and not q.from_split and sorted(q.cards) == [1, 10]
    two_cards = len(q.cards) == 2 and not q.from_split and sorted(q.cards) != [1, 10]
    early = rules.surrender == "early" and two_cards
    seeds = np.random.SeedSequence(seed).generate_state(workers, np.uint32)
    shares = [n // workers + (i < n % workers) for i in range(workers)]

    def job(i: int) -> tuple[float, float]:
        return _run(
            np.array(q.unseen, np.int64), q.dealer_up, rules.hit_soft_17, rules.dealer_peeks, early, natural,
            rules.blackjack_payout, table.total, table.move, table.after, pair, q.hands_in_play - 1,
            rules.max_split_hands, resplit_ok, one_card_only, shares[i], int(seeds[i]),
        )  # fmt: skip

    if workers == 1:
        parts = [job(0)]
    else:
        with ThreadPoolExecutor(workers) as pool:
            parts = list(pool.map(job, range(workers)))
    return _summary(sum(p[0] for p in parts), sum(p[1] for p in parts), n)


@njit(nogil=True, cache=True)
def _how_often(wanted, n_unseen, n, seed):
    """Of ``n`` draws from ``n_unseen`` cards, how many give one of the ``wanted`` ones?"""
    np.random.seed(seed)
    found = 0
    for _ in range(n):
        if np.random.randint(0, n_unseen) < wanted:
            found += 1
    return found


def estimate_insurance(unseen: Counts, n: int, seed: int) -> McEstimate:
    """Average result per unit staked on insurance (pays 2:1 when the hole card is a ten)."""
    wins = _how_often(unseen[9], sum(unseen), n, seed)
    return _summary(2.0 * wins - (n - wins), 4.0 * wins + (n - wins), n)


def _summary(s1: float, s2: float, n: int) -> McEstimate:
    mean = s1 / n
    return McEstimate(mean, float(np.sqrt(max(s2 / n - mean * mean, 0.0) / (n - 1))), n)
