"""What the decision log says about the way you play, as plain text.

    python -m blackjack_coach.learning.report [--log FILE] [--csv FILE]

Costs are expected values in units of the original bet: 0.05 means that the move gives up 5% of a bet on
average. Whether the hand was then won or lost is not in the log and does not matter for this.

The log is opened for reading only, so this can run while the app does.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .. import paths
from ..interfaces import Action, describe_hand, value_label
from .decision_log import DecisionSummary, Tally, leaks, summarise, worst, write_csv

ROWS = 10


def render(db: sqlite3.Connection) -> str:
    """The whole report."""
    summary = summarise(db)
    if not summary.decisions:
        return "No decisions have been logged yet."
    lines = [*_totals(summary), "", "Most expensive decisions"]
    for d in worst(db, ROWS):
        when = f"{datetime.fromtimestamp(d.t):%Y-%m-%d %H:%M}"
        cards = ",".join(value_label(c) for c in d.cards)
        hand = "insurance" if Action.INSURANCE in d.evs else f"{describe_hand(d.cards)} ({cards})"
        where = f"{hand} v {value_label(d.dealer_up)}"
        lines.append(f"  {when}  {where:<28} {_swap(d.chosen, d.best):<28} {d.ev_loss:.4f}")
    lines += ["", "Costliest habits"]
    for leak in leaks(db, ROWS):
        where = f"{leak.hand} v {value_label(leak.dealer_up)}"
        times = f"{leak.times} time{'s' if leak.times != 1 else ''}"
        lines.append(f"  {where:<22} {_swap(leak.chosen, leak.best):<28} {times:<10} {leak.ev_lost:.4f}")
    return "\n".join(lines)


def _totals(s: DecisionSummary) -> list[str]:
    return [
        f"Decisions     {s.decisions}"
        f"  ({s.reported.decisions} reported, {s.inferred.decisions} worked out from the cards)",
        f"Best move     {_share(s)}  (reported {_share(s.reported)}, worked out {_share(s.inferred)})",
        f"EV given up   {s.ev_lost:.4f} bets in total, {s.ev_lost_per_decision:.4f} bets per decision",
    ]


def _share(tally: Tally) -> str:
    return f"{tally.best_share:.1%}" if tally.decisions else "-"


def _swap(chosen: Action, best: Action) -> str:
    if Action.INSURANCE in (chosen, best):
        return "taken instead of declined" if chosen is Action.INSURANCE else "declined instead of taken"
    return f"{chosen} instead of {best}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.learning.report", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--log", type=Path, help="decision log to read (default: the app's own)")
    parser.add_argument("--csv", type=Path, help="also write every decision to this CSV file")
    args = parser.parse_args(argv)
    path: Path = args.log or paths.decision_log()
    if not path.is_file():
        print(f"There is no decision log at {path}.", file=sys.stderr)
        return 1
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            print(f"Decision log: {path}\n\n{render(db)}")
            if args.csv:
                write_csv(db, args.csv)
                print(f"\nAll decisions written to {args.csv}")
    except sqlite3.Error as problem:
        print(f"Cannot read {path} as a decision log: {problem}", file=sys.stderr)
        return 1
    except OSError as problem:
        print(f"Cannot write {args.csv}: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
