"""Compares the engine's expected values with an independent Monte Carlo simulation, hand by hand.

``python -m blackjack_coach.verify.ev_check`` takes the hands below, asks the engine for the EV of every legal
move, plays each of these moves a few million times with ``montecarlo.py`` (which shares no code with the
engine) and prints every single comparison.

The hands, their shoes and the seeds were written down before the first run. Nothing is left out afterwards.

What to expect: a 95% confidence interval misses the truth once in twenty times, *by design*. So with about a
hundred comparisons a few engine values must lie outside their interval even if every one of them is right.
The check therefore passes only if all of this holds:

1. on at least 20 hands the EV of **every** move lies inside its own plain 95% interval;
2. the number of values outside is not more than chance explains (1% level);
3. no value lies so far outside that chance cannot explain it, given how many were compared (5% level).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from scipy import stats

from .. import engine
from ..interfaces import (
    Action,
    DoubleRule,
    HandQuery,
    Rules,
    SurrenderRule,
    full_shoe,
    remove_cards,
    true_count,
    value_label,
)
from .montecarlo import McEstimate, estimate_ev, estimate_insurance

ROUNDS = 4_000_000
SEED = 20_261_225
#: "At least 20 varied hands".
WANTED = 20

_YOURS = Rules()


@dataclass(frozen=True, slots=True)
class Case:
    cards: tuple[int, ...]
    up: int
    #: Share of the shoe's other cards that are already out, drawn at random (from a fixed seed).
    dealt: float = 0.0
    #: Cards that are out besides, to make a shoe unusually rich or poor in something.
    out: tuple[tuple[int, int], ...] = ()  # (value, how many)
    rules: Rules = _YOURS
    rules_name: str = "your table"
    from_split: bool = False
    hands_in_play: int = 1

    def query(self, number: int) -> HandQuery:
        unseen = remove_cards(full_shoe(self.rules.decks), (*self.cards, self.up))
        unseen = remove_cards(unseen, (value for value, n in self.out for _ in range(n)))
        gone = np.random.default_rng(number).multivariate_hypergeometric(
            unseen, round(self.dealt * sum(unseen))
        )
        left = tuple(int(n) for n in np.array(unseen) - gone)
        return HandQuery(self.cards, self.up, left, self.from_split, self.hands_in_play)


_LOW_CARDS_GONE = tuple((value, 20) for value in range(2, 7))
_TENS_GONE = ((10, 60), (1, 10))

CASES: tuple[Case, ...] = (
    # Hard hands
    Case((10, 6), 10),
    Case((10, 6), 10, dealt=0.45),
    Case((10, 6), 10, out=_LOW_CARDS_GONE),
    Case((10, 2), 3, dealt=0.3),
    Case((10, 2), 4, out=_TENS_GONE),
    Case((9, 7), 1, dealt=0.2),
    Case((10, 5), 7, dealt=0.4),
    Case((6, 5), 6, dealt=0.1),
    Case((6, 5), 10, dealt=0.35),
    Case((6, 4), 9, dealt=0.25),
    Case((5, 4), 3, dealt=0.45),
    Case((5, 3), 6, out=_LOW_CARDS_GONE),
    Case((10, 10), 6, dealt=0.3),
    # Three cards and more
    Case((2, 3, 8), 3, dealt=0.3),
    Case((2, 2, 2, 4, 5), 10, dealt=0.2),
    Case((1, 1, 4, 1), 9, dealt=0.45),
    # Soft hands
    Case((7, 1), 3, dealt=0.15),
    Case((7, 1), 9, dealt=0.4),
    Case((6, 1), 2),
    Case((2, 1), 5, dealt=0.45),
    Case((8, 1), 6, out=_LOW_CARDS_GONE),
    # Pairs
    Case((8, 8), 10, dealt=0.1),
    Case((8, 8), 1, dealt=0.4),
    Case((9, 9), 7, dealt=0.2),
    Case((9, 9), 9),
    Case((1, 1), 10, dealt=0.3),
    Case((2, 2), 4, dealt=0.45),
    Case((7, 7), 2),
    # After a split
    Case((8, 3), 6, dealt=0.2, from_split=True, hands_in_play=2),
    # Other tables
    Case((1, 6), 1, dealt=0.3, rules=Rules(hit_soft_17=True), rules_name="dealer hits soft 17"),
    Case((6, 5), 10, dealt=0.2, rules=Rules(dealer_peeks=False), rules_name="dealer does not peek"),
    Case(
        (8, 8), 1, dealt=0.3,
        rules=Rules(dealer_peeks=False, double_after_split=True), rules_name="no peek, double after split",
    ),
    Case((4, 4), 6, dealt=0.2, rules=Rules(double_after_split=True), rules_name="double after split"),
    Case(
        (9, 7), 10, dealt=0.3,
        rules=Rules(surrender=SurrenderRule.LATE, hit_soft_17=True), rules_name="late surrender, hits soft 17",
    ),
    Case(
        (5, 4), 4, dealt=0.3,
        rules=Rules(double_rule=DoubleRule.NINE_TO_ELEVEN), rules_name="double on 9-11 only",
    ),
    Case((8, 8), 6, dealt=0.3, rules=Rules(max_split_hands=4), rules_name="split to four hands"),
    Case(
        (8, 8), 6, dealt=0.3, rules=Rules(max_split_hands=4), rules_name="split to four hands",
        from_split=True, hands_in_play=2,
    ),
    Case(
        (1, 1), 10, dealt=0.2,
        rules=Rules(max_split_hands=4, resplit_aces=True), rules_name="split aces to four hands",
    ),
    Case((1, 2), 5, dealt=0.2, rules=Rules(decks=1, hit_soft_17=True), rules_name="one deck, hits soft 17"),
    Case((2, 3, 8), 3, dealt=0.35, rules=Rules(decks=2), rules_name="two decks"),
    # Insurance as well, in a shoe where it is good and in one where it is bad
    Case((10, 9), 1, out=_LOW_CARDS_GONE, dealt=0.2),
    Case((10, 9), 1, out=_TENS_GONE, dealt=0.2),
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Comparison:
    case: int  # position in the list, from 1
    move: Action
    engine: float
    simulated: McEstimate

    @property
    def z(self) -> float:
        return self.simulated.z(self.engine)

    @property
    def inside(self) -> bool:
        low, high = self.simulated.ci95
        return low <= self.engine <= high


@dataclass(frozen=True, slots=True)
class Verdict:
    comparisons: list[Comparison] = field(repr=False)
    hands: int
    hands_inside: int  # every move of the hand inside its interval
    outside: int
    #: Chance that a perfect engine has at least so many values outside.
    chance_of_outside: float
    largest_z: float
    #: No |z| above this is expected in the whole table, 19 times out of 20.
    limit_z: float

    @property
    def passed(self) -> bool:
        return (
            self.hands_inside >= WANTED and self.chance_of_outside >= 0.01 and self.largest_z <= self.limit_z
        )


def judge(comparisons: Sequence[Comparison]) -> Verdict:
    """Moves without any randomness (a sure win) take part, but have to agree exactly."""
    outside = [c for c in comparisons if not c.inside]
    uncertain = sum(c.simulated.sem > 0 for c in comparisons)
    cases = {c.case for c in comparisons}
    return Verdict(
        comparisons=list(comparisons),
        hands=len(cases),
        hands_inside=len(cases - {c.case for c in outside}),
        outside=len(outside),
        chance_of_outside=float(stats.binom.sf(len(outside) - 1, uncertain, 0.05)),
        largest_z=max(abs(c.z) for c in comparisons),
        limit_z=float(stats.norm.isf(0.05 / 2 / max(1, uncertain))),
    )


def compare(number: int, case: Case, *, rounds: int, seed: int, workers: int) -> list[Comparison]:
    """Every legal move of one hand, and insurance if it is offered."""
    q = case.query(number)

    @cache
    def policy(later: HandQuery) -> Action:
        return engine.advise(later, case.rules).best

    advice = engine.advise(q, case.rules)
    found = []
    for n, (move, ev) in enumerate(advice.evs.items()):
        one_seed = 1000 * seed + 10 * number + n
        estimate = estimate_ev(q, case.rules, move, policy, rounds, seed=one_seed, workers=workers)
        found.append(Comparison(number, move, ev, estimate))
    if advice.insurance_ev is not None:
        estimate = estimate_insurance(q.unseen, rounds, seed=1000 * seed + 10 * number + 9)
        found.append(Comparison(number, Action.INSURANCE, advice.insurance_ev, estimate))
    return found


def describe(number: int, case: Case) -> str:
    q = case.query(number)
    cards = " ".join(value_label(v) for v in case.cards)
    split = ", from a split" if case.from_split else ""
    return (
        f"{number:>2}. {cards} against {value_label(case.up)}{split}  "
        f"[{case.rules_name}; {sum(q.unseen)} cards unseen, "
        f"true count {true_count(q.unseen, case.rules.decks):+.1f}]"
    )


def line(c: Comparison) -> str:
    low, high = c.simulated.ci95
    mark = "inside" if c.inside else f"OUTSIDE (z = {c.z:+.2f})"
    return (
        f"      {c.move:<9} engine {c.engine:+.5f}   simulated {c.simulated.mean:+.5f}   "
        f"95% interval {low:+.5f} .. {high:+.5f}   {mark}"
    )


def summary(v: Verdict, rounds: int, seed: int) -> str:
    n = len(v.comparisons)
    return "\n".join(
        [
            f"{v.hands} hands, {n} expected values, {rounds:,} simulated rounds for each, seed {seed}",
            f"  hands with every value inside its 95% interval: {v.hands_inside} (at least {WANTED} wanted)",
            f"  values outside: {v.outside} of {n}; about {0.05 * n:.1f} are expected from a perfect engine, and "
            f"{v.outside} or more happen with a chance of {v.chance_of_outside:.0%}",
            f"  furthest from the simulation: {v.largest_z:.2f} standard errors; up to {v.limit_z:.2f} is chance",
            "PASS" if v.passed else "FAIL",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.verify.ev_check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="simulated rounds for each value")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path, metavar="FILE", help="also write the result to a file")
    options = parser.parse_args(argv)
    began = time.perf_counter()
    comparisons = []
    for number, case in enumerate(CASES, start=1):
        print(describe(number, case), flush=True)
        for c in compare(number, case, rounds=options.rounds, seed=options.seed, workers=options.workers):
            print(line(c), flush=True)
            comparisons.append(c)
    verdict = judge(comparisons)
    print(f"\n{summary(verdict, options.rounds, options.seed)}  ({time.perf_counter() - began:.0f} s)")
    if options.json is not None:
        numbers = {
            "passed": verdict.passed,
            "hands": verdict.hands,
            "hands_inside": verdict.hands_inside,
            "values": len(comparisons),
            "outside": verdict.outside,
            "chance_of_outside": verdict.chance_of_outside,
            "largest_z": verdict.largest_z,
            "limit_z": verdict.limit_z,
            "rounds": options.rounds,
            "seed": options.seed,
        }
        options.json.write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
