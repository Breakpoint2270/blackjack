"""Play millions of rounds, to see what the strategy and the bet sizes are worth.

* ``flat``: basic strategy, one unit on every round. Measures the house edge.
* ``counting``: a Hi-Lo counter with index plays who bets the way the app advises, with many independent
  bankrolls. Measures what counting earns, how far a bankroll falls on the way and how often it is ruined.

Every round is dealt card by card from a shuffled shoe (``rounds.py``). A cut card goes in at the penetration
plus or minus 5 percentage points, and the shoe is shuffled after the round in which it comes out. The engine
only provides the charts and, for the bets, its edge at every true count. Both are worked out before the first
card is dealt and take nothing from the simulated rounds.

The counter only has the count, which stands for the average shoe with that count. The app itself looks at
every card that is left, so its edge is a little more precise.

The same seed gives the same result, whatever the number of workers::

    python -m blackjack_coach.engine.simulate flat --rounds 10000000 --seed 1
    python -m blackjack_coach.engine.simulate counting --paths 2000 --rounds-per-path 10000 --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, is_dataclass
from math import isfinite, nan, prod, sqrt
from pathlib import Path
from textwrap import fill
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numba import njit

from ..interfaces import BettingConfig, Rules, full_shoe
from .advice import next_round_edge
from .betting import kelly_stake, money
from .rounds import (
    CUT_SPREAD,
    cut_card,
    fresh_shoe,
    play_round,
    player_for,
    random_streams,
    shuffle,
    table_for,
    uniform,
)
from .strategy import add_rule_options, basic_strategy, count_tables, describe, rules_from

_Z95 = 1.959964

# The two compiled loops below are not cached on disk: numba would not notice a change in the functions that
# they call from other files. Those are cached, so compiling the loops takes a second or two.


class Estimate(NamedTuple):
    """A measured value and its 95% confidence interval."""

    value: float
    low: float
    high: float


def _estimate(value: float, standard_error: float) -> Estimate:
    return Estimate(float(value), float(value - _Z95 * standard_error), float(value + _Z95 * standard_error))


def _in_threads(job: Callable[[int], object], number: int, workers: int) -> list:
    """``job(0)``, ``job(1)``, ... The compiled loops let go of the interpreter, so threads really share work."""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(job, range(number)))


# -- Flat betting -------------------------------------------------------------------------------------------

#: Rounds with one random stream. A fixed number, so that the number of workers changes nothing.
_PIECE = 1_000_000


@njit(nogil=True)
def _flat_rounds(shoe, rng, table, player, penetration, rounds):
    """Return the number of shoes, the sum of x*x over all rounds, and the sums of x, x*x, x*n and n*n over
    all shoes, where x is the result of a round or shoe and n the number of rounds in a shoe."""
    finals = np.empty((4, 2), np.int64)
    shoes = 0
    round_squares = xs = xx = xn = nn = 0.0
    left = rounds
    while left > 0:
        shuffle(shoe, 0, rng)
        cut = cut_card(len(shoe), penetration, rng)
        luck = int(uniform(rng) * 2.0**53)
        at = running = n = 0
        x = 0.0
        while at < cut and left > 0:
            result, at, running = play_round(shoe, at, running, luck, table, player, np.inf, finals)
            x += result
            round_squares += result * result
            n += 1
            left -= 1
        shoes += 1
        xs += x
        xx += x * x
        xn += x * n
        nn += n * n
    return shoes, round_squares, xs, xx, xn, nn


@dataclass(frozen=True, slots=True)
class FlatResult:
    rules: Rules
    seed: int
    rounds: int
    shoes: int
    #: Result per round, in bets, with its standard error.
    ev: Estimate
    standard_error: float
    #: Standard deviation of a single round.
    sd: float
    seconds: float


def simulate_flat(rules: Rules, rounds: int, seed: int, workers: int = 1) -> FlatResult:
    """Basic strategy, one unit on every round.

    Expect a result slightly below the engine's edge for a fresh shoe. When the high cards come early, rounds
    take fewer cards, so more rounds fit in before the cut card, and those are dealt from a shoe that has lost
    its high cards. With the default rules this "cut card effect" is 0.02 points: a billion rounds came to
    -0.631% (+- 0.007), and 760 million with a fixed 38 rounds from every shoe to -0.613% (+- 0.008). The
    exact value for a fresh shoe is -0.609% for this chart and -0.607% for perfect play.
    """
    if rounds < 2 or workers < 1:
        raise ValueError("a simulation needs at least 2 rounds and 1 worker")
    table, player = table_for(rules), player_for(basic_strategy(rules))
    pieces = [min(_PIECE, rounds - done) for done in range(0, rounds, _PIECE)]
    streams = random_streams(seed, len(pieces))

    def job(i: int) -> tuple:
        return _flat_rounds(fresh_shoe(rules), streams[i], table, player, rules.penetration, pieces[i])

    _flat_rounds(fresh_shoe(rules), random_streams(0, 1)[0], table, player, rules.penetration, 1)  # compile
    began = perf_counter()
    shoes, round_squares, xs, xx, xn, nn = np.sum(_in_threads(job, len(pieces), workers), axis=0)
    ev = xs / rounds
    # Rounds from the same shoe are not quite independent, but whole shoes are. So the error comes from how
    # far the result of each shoe is from what its number of rounds would give on average.
    error = sqrt(max(xx - 2 * ev * xn + ev * ev * nn, 0.0)) / rounds
    return FlatResult(
        rules, seed, rounds, int(shoes), _estimate(ev, error), error, sqrt(round_squares / rounds - ev * ev),
        perf_counter() - began,
    )  # fmt: skip


# -- A bankroll -------------------------------------------------------------------------------------------


class Purse(NamedTuple):
    bankroll: float
    peak: float
    fall: float  # the deepest fall from a peak so far
    fall_share: float  # the deepest fall as a share of the peak before it


@njit(nogil=True, cache=True)
def settle(purse, profit):
    bankroll = purse.bankroll + profit
    peak = max(purse.peak, bankroll)
    fall = peak - bankroll
    return Purse(bankroll, peak, max(purse.fall, fall), max(purse.fall_share, fall / peak))


class Limits(NamedTuple):
    """``BettingConfig`` without the bankroll and without the choice of sitting out, for ``kelly_stake``."""

    min_bet: float
    max_bet: float
    bet_step: float
    kelly_fraction: float
    max_bankroll_fraction: float


class Edges(NamedTuple):
    """The engine's edge and variance for every whole true count from ``lowest`` on."""

    lowest: float
    edge: np.ndarray
    variance: np.ndarray


class Way(NamedTuple):
    """What to do with bad counts."""

    sit_out_below: float  # a true count
    can_sit_out: bool  # leave it to the bet formula, as the app does


#: Which rounds the counter plays. The last way is what the app advises.
WAYS = {
    "every round": Way(-np.inf, False),
    "true count 0 and up": Way(0.0, False),
    "only with an edge": Way(-np.inf, True),
}


@njit(nogil=True, cache=True)
def edge_at(edges, true_count):
    """(edge, variance), on a straight line between whole counts. Beyond the last count nothing changes."""
    place = min(max(true_count - edges.lowest, 0.0), len(edges.edge) - 1.0)
    n = min(int(place), len(edges.edge) - 2)
    share = place - n
    return (
        edges.edge[n] + share * (edges.edge[n + 1] - edges.edge[n]),
        edges.variance[n] + share * (edges.variance[n + 1] - edges.variance[n]),
    )


#: The table by true count has a line for every whole count up to this one, and the last lines hold the rest.
_LAST_COUNT = 6


@njit(nogil=True)
def _follow_bankroll(shoe, rng, table, counter, others, penetration, edges, limits, way, bankroll, rounds):
    """Play up to ``rounds`` rounds with one bankroll.

    Returns the purse, the number of rounds dealt and played, the sum of the stakes, and for each true count
    (rounds played, sum of results in bets, sum of their squares, sum of stakes, sum of the engine's edge).
    """
    finals = np.empty((4, 2), np.int64)
    by_count = np.zeros((2 * _LAST_COUNT + 1, 5))
    purse = Purse(bankroll, bankroll, 0.0, 0.0)
    dealt = played = at = cut = running = luck = 0
    staked = 0.0
    while dealt < rounds and purse.bankroll >= limits.min_bet:
        if at >= cut:
            shuffle(shoe, 0, rng)
            cut = cut_card(len(shoe), penetration, rng)
            luck = int(uniform(rng) * 2.0**53)
            at = running = 0
        true_count = running * 52.0 / (len(shoe) - at)
        edge, variance = edge_at(edges, true_count)
        stake = 0.0
        if true_count >= way.sit_out_below:
            stake = kelly_stake(
                edge, variance, purse.bankroll, limits.min_bet, limits.max_bet, limits.bet_step,
                limits.kelly_fraction, limits.max_bankroll_fraction, way.can_sit_out,
            )[0]  # fmt: skip
        dealt += 1
        if stake == 0.0:  # somebody else takes the seat and plays basic strategy
            _, at, running = play_round(shoe, at, running, luck, table, others, np.inf, finals)
            continue
        bets = purse.bankroll / stake
        result, at, running = play_round(shoe, at, running, luck, table, counter, bets, finals)
        purse = settle(purse, result * stake)
        played += 1
        staked += stake
        n = min(max(int(np.round(true_count)), -_LAST_COUNT), _LAST_COUNT) + _LAST_COUNT
        by_count[n, 0] += 1.0
        by_count[n, 1] += result
        by_count[n, 2] += result * result
        by_count[n, 3] += stake
        by_count[n, 4] += edge
    return purse, dealt, played, staked, by_count


# -- Many bankrolls -----------------------------------------------------------------------------------------


class CountLine(NamedTuple):
    """The rounds at one true count (the last lines: and beyond)."""

    true_count: int
    share: float  # of all rounds
    average_bet: float
    result: Estimate  # in bets
    engine_edge: float  # what the bets were based on


@dataclass(frozen=True, slots=True)
class WayResult:
    """What one way of handling bad counts came to, over all bankrolls.

    "Per round" counts every round that was dealt, played or not. "In bets" means in units of the average bet.
    """

    way: str
    rounds: int
    played_share: float
    average_bet: float
    per_round: Estimate
    per_round_in_bets: Estimate
    per_played_round: Estimate
    per_played_round_in_bets: Estimate
    #: Deepest fall from a peak, in money and as a share of the peak: median, 95th percentile, worst.
    drawdown: tuple[float, float, float]
    drawdown_share: tuple[float, float, float]
    #: 5th percentile, median, 95th percentile.
    final_bankroll: tuple[float, float, float]
    ended_lower: float
    ruined: int
    risk_of_ruin: Estimate


@dataclass(frozen=True, slots=True)
class CountingResult:
    rules: Rules
    betting: BettingConfig
    seed: int
    paths: int
    rounds_per_path: int
    ways: tuple[WayResult, ...]
    #: From the first way, which plays at every count.
    by_count: tuple[CountLine, ...]
    seconds: float


def ratio(top: list[np.ndarray], bottom: list[np.ndarray]) -> Estimate:
    """The sums of the arrays in ``top``, multiplied, over those in ``bottom``. One array item per bankroll.

    Bankrolls are independent of each other, rounds are not. So the error is worked out from how far each
    bankroll moves the value: its items times the slope of the value in each sum (the delta method).
    """
    above, below = [float(x.sum()) for x in top], [float(x.sum()) for x in bottom]
    if 0.0 in below:
        return Estimate(nan, nan, nan)
    value = prod(above) / prod(below)
    moves = np.zeros(len(top[0]))
    for k, x in enumerate(top):
        moves += x * (prod(above[:k] + above[k + 1 :]) / prod(below))
    for x, total in zip(bottom, below, strict=True):
        moves -= x * (value / total)
    moves -= moves.mean()
    return _estimate(value, sqrt(len(moves) / (len(moves) - 1) * float(moves @ moves)))


def share_of(hits: int, n: int) -> Estimate:
    """``hits`` out of ``n`` with the Wilson interval, which stays sensible for 0 hits."""
    share, z2 = hits / n, _Z95**2
    middle = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z95 * sqrt(share * (1 - share) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return Estimate(share, middle - half if hits else 0.0, middle + half if hits < n else 1.0)


def simulate_counting(
    rules: Rules, betting: BettingConfig, paths: int, rounds_per_path: int, seed: int, workers: int = 1
) -> CountingResult:
    """Every way of ``WAYS`` with ``paths`` bankrolls. All of them get the same shoes."""
    if paths < 2 or rounds_per_path < 1 or workers < 1:
        raise ValueError("a simulation needs at least 2 bankrolls, 1 round and 1 worker")
    if betting.bankroll < betting.min_bet:
        raise ValueError("the bankroll does not cover the table minimum")
    tables = count_tables(rules)
    counter, others = player_for(tables.strategy), player_for(basic_strategy(rules))
    edges = Edges(float(tables.counts[0]), tables.edge, tables.variance)
    fixed = table_for(rules), counter, others, rules.penetration, edges, limits_for(betting)
    bankroll = float(betting.bankroll)

    def follow(way: Way) -> list[tuple]:
        streams = random_streams(seed, paths)

        def one(i: int) -> tuple:
            return _follow_bankroll(fresh_shoe(rules), streams[i], *fixed, way, bankroll, rounds_per_path)

        return _in_threads(one, paths, workers)

    _follow_bankroll(
        fresh_shoe(rules), random_streams(0, 1)[0], *fixed, Way(0.0, True), bankroll, 0
    )  # compile
    began = perf_counter()
    runs = {name: follow(way) for name, way in WAYS.items()}
    seconds = perf_counter() - began
    ways = tuple(_summary(name, run, betting) for name, run in runs.items())
    by_count = _count_lines(sum(path[-1] for path in runs["every round"]))
    return CountingResult(rules, betting, seed, paths, rounds_per_path, ways, by_count, seconds)


def limits_for(betting: BettingConfig) -> Limits:
    return Limits(*(float(getattr(betting, name)) for name in Limits._fields))


def _summary(name: str, runs: list[tuple], betting: BettingConfig) -> WayResult:
    purses = [run[0] for run in runs]
    final = np.array([p.bankroll for p in purses])
    profit = final - betting.bankroll
    dealt, played, staked = (np.array([run[k] for run in runs], np.float64) for k in (1, 2, 3))
    ruined = int((final < betting.min_bet).sum())

    def three(values: list[float], *percentiles: int) -> tuple[float, float, float]:
        return tuple(float(x) for x in np.percentile(values, percentiles))

    return WayResult(
        way=name,
        rounds=int(dealt.sum()),
        played_share=float(played.sum() / dealt.sum()),
        average_bet=float(staked.sum() / played.sum()) if played.sum() else 0.0,
        per_round=ratio([profit], [dealt]),
        per_round_in_bets=ratio([profit, played], [dealt, staked]),
        per_played_round=ratio([profit], [played]),
        per_played_round_in_bets=ratio([profit], [staked]),
        drawdown=three([p.fall for p in purses], 50, 95, 100),
        drawdown_share=three([p.fall_share for p in purses], 50, 95, 100),
        final_bankroll=three(final, 5, 50, 95),
        ended_lower=float((profit < 0).mean()),
        ruined=ruined,
        risk_of_ruin=share_of(ruined, len(runs)),
    )


def _count_lines(by_count: np.ndarray) -> tuple[CountLine, ...]:
    lines, everything = [], float(by_count[:, 0].sum())
    for line, (n, x, xx, stakes, edge) in enumerate(by_count.tolist()):
        if n > 1:
            ev = x / n
            result = _estimate(ev, sqrt(max(xx / n - ev * ev, 0.0) / (n - 1)))
            lines.append(CountLine(line - _LAST_COUNT, n / everything, stakes / n, result, edge / n))
    return tuple(lines)


# -- Reports ------------------------------------------------------------------------------------------------


def _head(rules: Rules) -> list[str]:
    return [
        fill(describe(rules), 100, initial_indent="Rules    ", subsequent_indent=" " * 9),
        f"Shoe     shuffled after {rules.penetration:.0%} of the cards, give or take {100 * CUT_SPREAD:.0f} points",
    ]


def flat_report(r: FlatResult) -> str:
    exact = next_round_edge(full_shoe(r.rules.decks), r.rules).edge
    return "\n".join(
        [
            "Flat betting: basic strategy, one unit on every round",
            "",
            *_head(r.rules),
            f"Sample   {r.rounds:,} rounds from {r.shoes:,} shoes, seed {r.seed}",
            "",
            f"EV per round             {r.ev.value:+.4%} of the bet",
            f"95% confidence interval  {r.ev.low:+.4%} to {r.ev.high:+.4%}",
            f"Standard deviation       {r.sd:.4f} bets per round",
            "",
            f"For comparison, the engine's exact edge for a fresh shoe and perfect play: {exact:+.4%}",
            "Real shoes come out slightly lower: when high cards come early, rounds take fewer cards, and more",
            "of them are dealt before the cut card, from a shoe that has lost its high cards.",
            f"Time     {r.seconds:.1f} s, {r.rounds / max(r.seconds, 1e-9) / 1e6:.1f} million rounds per second",
        ]
    )


def counting_report(r: CountingResult) -> str:
    b, rounds = r.betting, f"{r.rounds_per_path:,} rounds"
    lines = [
        "Counting: Hi-Lo with index plays, bets by the same formula as in the app",
        "",
        *_head(r.rules),
        f"Bets     bankroll {money(b.bankroll)}, table {money(b.min_bet)} to {money(b.max_bet)} in steps of "
        f"{money(b.bet_step)}, {b.kelly_fraction:.0%} of Kelly, at most {b.max_bankroll_fraction:.1%} of the bankroll",
        f"Sample   {r.paths:,} bankrolls x {rounds} = {r.paths * r.rounds_per_path:,} rounds for each column, "
        f"seed {r.seed}",
        "         The columns differ in the rounds that the counter plays, and get the same shoes. The last",
        "         one is what the app advises. A round that the counter sits out is played by another seat.",
        "",
    ]

    def row(name: str, cell: Callable[[WayResult], str]) -> None:
        lines.append(f"{name:34}" + "".join(f"{cell(way):>21}" for way in r.ways))

    def measured(name: str, field: str, form: str) -> None:
        def value(way: WayResult) -> str:
            e = getattr(way, field)
            return format(e.value, form) if isfinite(e.value) else "never played"

        def interval(way: WayResult) -> str:
            e = getattr(way, field)
            return f"{e.low:{form}} to {e.high:{form}}" if isfinite(e.value) else ""

        row(name, value)
        row("    95% confidence interval", interval)

    def three(names: tuple[str, str, str], field: str, share: str = "") -> None:
        for k, name in enumerate(names):
            row(
                f"  {name}",
                lambda way, k=k: (
                    f"{getattr(way, field)[k]:,.0f}" + (f" ({getattr(way, share)[k]:.0%})" if share else "")
                ),
            )

    def verdict(way: WayResult) -> str:
        return "wins" if way.per_round.low > 0 else "loses" if way.per_round.high < 0 else "not clear yet"

    row("Rounds that the counter plays", lambda way: way.way)
    row("In the long run this", verdict)
    row("Share of rounds played", lambda way: f"{way.played_share:.1%}")
    row("Average bet", lambda way: f"{way.average_bet:.2f}")
    lines.append("EV per round dealt, played or not")
    measured("  money", "per_round", "+.4f")
    measured("  in average bets", "per_round_in_bets", "+.3%")
    lines.append("EV per round played")
    measured("  money", "per_played_round", "+.4f")
    measured("  in average bets", "per_played_round_in_bets", "+.3%")
    lines.append(f"Max drawdown within {rounds} (share of the peak before it)")
    three(("median", "95th percentile", "worst"), "drawdown", "drawdown_share")
    lines.append(f"Bankroll at the end, from {money(b.bankroll)}")
    three(("5th percentile", "median", "95th percentile"), "final_bankroll")
    row("  bankrolls that ended lower", lambda way: f"{way.ended_lower:.1%}")
    lines.append(f"Risk of ruin within {rounds}: cannot cover the minimum bet any more")
    row(f"  ruined out of {r.paths:,}", lambda way: f"{way.ruined:,}")
    measured("  risk", "risk_of_ruin", ".2%")

    lines += [
        "",
        f'By true count before the deal (column "{r.ways[0].way}"; results in bets)',
        f"{'count':>8}{'rounds':>10}{'average bet':>14}{'measured EV':>14}{'95% interval':>20}{'engine':>10}",
    ]
    for c in r.by_count:
        end = {-_LAST_COUNT: "<= ", _LAST_COUNT: ">= "}.get(c.true_count, "")
        interval = f"{c.result.low:+.2%} to {c.result.high:+.2%}"
        lines.append(
            f"{end + format(c.true_count, '+d' if c.true_count else 'd'):>8}{c.share:>10.2%}{c.average_bet:>14.2f}"
            f"{c.result.value:>+14.2%}{interval:>20}{c.engine_edge:>+10.2%}"
        )
    rate = len(r.ways) * r.paths * r.rounds_per_path / max(r.seconds, 1e-9) / 1e6
    lines += [
        "The engine column is what the bets are based on. It was worked out before the run, not from it.",
        "",
        f"Time     {r.seconds:.1f} s, {rate:.1f} million rounds per second",
    ]
    return "\n".join(lines)


def as_json(result: FlatResult | CountingResult) -> str:
    return json.dumps(_plain(result), indent=2, allow_nan=False)


def _plain(thing: object) -> object:
    """Results as dictionaries, lists and numbers. JSON has no "not a number", so that becomes null."""
    if is_dataclass(thing):
        return {f.name: _plain(getattr(thing, f.name)) for f in fields(thing)}
    if hasattr(thing, "_asdict"):
        return {name: _plain(value) for name, value in thing._asdict().items()}
    if isinstance(thing, tuple):
        return [_plain(value) for value in thing]
    return None if isinstance(thing, float) and not isfinite(thing) else thing


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Simulate blackjack from real shoes.")
    kinds = parser.add_subparsers(dest="kind", required=True)
    flat = kinds.add_parser("flat", help="basic strategy with one unit on every round")
    flat.add_argument("--rounds", type=int, default=10_000_000)
    counting = kinds.add_parser("counting", help="a card counter with a bankroll, many times over")
    counting.add_argument("--paths", type=int, default=2_000, help="number of independent bankrolls")
    counting.add_argument("--rounds-per-path", type=int, default=10_000)
    for kind in (flat, counting):
        kind.add_argument("--seed", type=int, default=1)
        kind.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="threads")
        kind.add_argument("--json", type=Path, metavar="FILE", help="write the numbers to this file as well")
        add_rule_options(kind)
    args = parser.parse_args(argv)
    try:
        rules = rules_from(args)
        if args.kind == "flat":
            result = simulate_flat(rules, args.rounds, args.seed, args.workers)
        else:
            result = simulate_counting(
                rules, BettingConfig(), args.paths, args.rounds_per_path, args.seed, args.workers
            )
    except ValueError as problem:
        parser.error(str(problem))
    print(flat_report(result) if args.kind == "flat" else counting_report(result))
    if args.json:
        args.json.write_text(as_json(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
