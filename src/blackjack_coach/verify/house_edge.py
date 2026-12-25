"""Compares simulated flat betting with the published house edge for the same rules.

``python -m blackjack_coach.verify.house_edge`` plays basic strategy with one unit on every round, many millions
of times, dealt card by card from real shoes, and puts the result next to two published figures. Both sources
describe 8 decks, dealer stands on soft 17, blackjack pays 3:2, no double after a split, no surrender. They
differ in one rule that the user's description leaves open: how often a pair may be split.

It passes if both results are within 0.1 percentage points of the published ones.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..engine.simulate import FlatResult, simulate_flat
from ..interfaces import Rules

ROUNDS = 100_000_000
SEED = 20_261_225
#: Percentage points.
TOLERANCE = 0.1


@dataclass(frozen=True, slots=True)
class Published:
    rules: Rules
    what: str
    player_edge: float  # percent of the bet
    source: str
    url: str


PUBLISHED = (
    Published(
        Rules(max_split_hands=4),
        "pairs may be split to four hands, aces once",
        -0.5721,
        "Wizard of Odds, blackjack appendix 9, 8 decks, dealer stands on soft 17",
        "https://wizardofodds.com/games/blackjack/appendix/9/8ds17r4/",
    ),
    Published(
        Rules(),
        "pairs may be split once, as set in the app",
        -0.61,
        "Las Vegas Advisor, The House Edge at Blackjack: -0.57% for these rules, another -0.04% for no resplits",
        "https://www.lasvegasadvisor.com/gambling-with-an-edge/the-house-edge-at-blackjack/",
    ),
)


def distance(result: FlatResult, published: Published) -> float:
    """Simulated minus published, in percentage points."""
    return 100 * result.ev.value - published.player_edge


def report(result: FlatResult, published: Published) -> str:
    away = distance(result, published)
    ev = result.ev
    return "\n".join(
        [
            f"8 decks, dealer stands on soft 17, 3:2, no double after split, no surrender; {published.what}",
            f"  simulated  {ev.value:+.4%} of the bet per round, 95% interval {ev.low:+.4%} to {ev.high:+.4%}",
            f"             {result.rounds:,} rounds from {result.shoes:,} shoes, seed {result.seed}",
            f"  published  {published.player_edge:+.4f}%  ({published.source})",
            f"             {published.url}",
            f"  apart      {away:+.4f} percentage points, allowed are {TOLERANCE}: "
            f"{'within' if abs(away) <= TOLERANCE else 'NOT WITHIN'}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.verify.house_edge",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="for each set of rules")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--json", type=Path, metavar="FILE", help="also write the result to a file")
    options = parser.parse_args(argv)
    rows, passed = [], True
    for published in PUBLISHED:
        result = simulate_flat(published.rules, options.rounds, options.seed, options.workers)
        print(report(result, published), end="\n\n", flush=True)
        away = distance(result, published)
        passed &= abs(away) <= TOLERANCE
        rows.append(
            {
                "rules": published.what,
                "published": published.player_edge,
                "source": published.url,
                "simulated": 100 * result.ev.value,
                "low": 100 * result.ev.low,
                "high": 100 * result.ev.high,
                "rounds": result.rounds,
                "seed": result.seed,
            }
        )
    print("PASS" if passed else "FAIL")
    if options.json is not None:
        text = json.dumps({"passed": passed, "tolerance": TOLERANCE, "results": rows}, indent=2)
        options.json.write_text(text + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
