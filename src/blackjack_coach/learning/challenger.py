"""Train a strategy challenger, judge it, and see whether it is in use.

    python -m blackjack_coach.learning.challenger train      learn from the maths engine's expected values
    python -m blackjack_coach.learning.challenger evaluate   compete with the maths engine on new shoes
    python -m blackjack_coach.learning.challenger status     what there is, and who gives the advice

The table rules are those in the app's settings. ``train`` and ``evaluate`` take a minute or two each.

The maths engine is exact, so "not used" is the expected verdict and a good result. Judge a model once:
repeating ``evaluate`` with other shoes until it says yes would only prove patience.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

from .. import config, paths
from ..interfaces import DoubleRule, Rules, SurrenderRule, value_label
from . import gate, training
from .situations import GATE_SEEDS, TRAINING_SEEDS
from .strategy_model import StrategyModel


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    folder: Path = args.folder or paths.models_dir()
    try:
        rules = config.load().rules
        print(f"Strategy challenger in {folder}\n")
        _show([("Table", describe_rules(rules))])
        {"train": _train, "evaluate": _evaluate, "status": _status}[args.command](folder, rules, args)
    except FileNotFoundError as problem:
        print(f"There is no challenger yet ({problem.filename}): train one first.", file=sys.stderr)
        return 1
    except ValueError as problem:  # impossible numbers, a damaged model, a broken settings file
        print(problem, file=sys.stderr)
        return 1
    except ImportError as problem:  # training needs scikit-learn, which a computer may refuse to load
        print(f"Training needs a library that cannot be loaded here: {problem}", file=sys.stderr)
        return 1
    return 0


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    everywhere = argparse.ArgumentParser(add_help=False)
    everywhere.add_argument(
        "--folder", type=Path, help="where the challenger is kept (default: the app's own)"
    )
    everywhere.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="processes to use (default: %(default)s)",
    )
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.learning.challenger",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, shoes, seeds, what in (
        ("train", training.TRAINING_SHOES, TRAINING_SEEDS, "learn from the maths engine"),
        ("evaluate", gate.GATE_SHOES, GATE_SEEDS, "compete with the maths engine"),
    ):
        command = commands.add_parser(name, parents=[everywhere], help=what)
        command.add_argument("--shoes", type=int, default=shoes, help="shoes to play (default: %(default)s)")
        command.add_argument(
            "--seed", type=int, default=seeds.start, help="number of the first shoe (default: %(default)s)"
        )
    commands.add_parser("status", parents=[everywhere], help="what there is, and who gives the advice")
    return parser.parse_args(argv)


def _train(folder: Path, rules: Rules, args: argparse.Namespace) -> None:
    _show([("Shoes", _shoes(args.shoes, args.seed))])
    print("\nTraining ...\n", flush=True)
    began = perf_counter()
    path = training.train_challenger(rules, folder, shoes=args.shoes, seed=args.seed, workers=args.workers)
    _show([*_trained(StrategyModel.load(path)), ("Time", f"{perf_counter() - began:.0f} s")])
    print("\nThe app does not use it unless it passes the gate. Next step:")
    print(f"  {_this_python()} -m blackjack_coach.learning.challenger evaluate")


def _this_python() -> str:
    """What to type in this folder to start the Python that has the app. Just "python" may be another one."""
    python = Path(sys.executable)
    with contextlib.suppress(ValueError):
        python = python.relative_to(Path.cwd())
    return f'"{python}"' if " " in str(python) else str(python)


def _evaluate(folder: Path, rules: Rules, args: argparse.Namespace) -> None:
    _show([("Shoes", f"{_shoes(args.shoes, args.seed)}, never used in training")])
    print("\nPlaying ...\n", flush=True)
    report = gate.evaluate_challenger(folder, rules, shoes=args.shoes, seed=args.seed, workers=args.workers)
    _show([*_judged(report), ("Time", f"{report.seconds:.0f} s")])
    if report.contested:
        print("\nWhere the choices differ most")
    for c in report.contested:
        situation = f"{c.hand} v {value_label(c.dealer_up)}"
        choice = f"{c.challenger_move} instead of {c.engine_move}"
        print(f"  {situation:<22}{choice:<28}{_times(c.times):>9}{c.gain:>+10.4f} bets")
    print(f"\nVerdict: {'USED' if report.promoted else 'NOT USED'}, because {report.reason}.")


def _status(folder: Path, rules: Rules, args: argparse.Namespace) -> None:
    path = folder / training.MODEL_FILE
    if path.exists():
        model = StrategyModel.load(path)
        report = gate.stored_report(folder, rules)
        _show(_trained(model))
        if model.rules != rules:
            _show([("Verdict", f"none, it was trained for other rules: {describe_rules(model.rules)}")])
        elif report is None:
            _show([("Verdict", "none yet")])
        else:
            verdict = f"{'used' if report.confirmed else 'not used'}, because {report.reason}"
            _show([("Verdict", verdict), *_judged(report)])
    else:
        _show([("Challenger", "none yet")])
    in_use = gate.load_advisor(folder, rules) is not None
    print(f"\nAdvice comes from the {'challenger' if in_use else 'maths engine'}.")


# -- Wording --


def describe_rules(rules: Rules) -> str:
    """The table in one line."""
    facts = [
        f"{rules.decks} deck{'s' if rules.decks > 1 else ''}",
        f"dealer {'hits' if rules.hit_soft_17 else 'stands on'} soft 17",
        f"blackjack pays {rules.blackjack_payout:g} to 1",
        f"{'double' if rules.double_after_split else 'no double'} after a split",
        f"at most {rules.max_split_hands} hand{'s' if rules.max_split_hands > 1 else ''}",
        {SurrenderRule.NONE: "no surrender", SurrenderRule.LATE: "surrender"}.get(
            rules.surrender, "early surrender"
        ),
    ]
    if rules.double_rule is not DoubleRule.ANY:
        facts.append(f"doubling on {rules.double_rule} only")
    if not rules.dealer_peeks:
        facts.append("dealer does not check for blackjack")
    return ", ".join(facts)


def _show(facts: Iterable[tuple[str, str]]) -> None:
    for name, value in facts:
        print(f"  {name:<32}{value}")


def _shoes(shoes: int, seed: int) -> str:
    return f"{shoes:,} (numbers {seed:,} to {seed + shoes - 1:,})"


def _times(n: int) -> str:
    return f"{n:,} time{'s' if n != 1 else ''}"


def _trained(model: StrategyModel) -> list[tuple[str, str]]:
    about = model.about
    return [
        ("Trained on", f"{about['situations']:,} decisions from {about['shoes']:,} shoes"),
        ("Tried on", f"{about['held_out_situations']:,} decisions from shoes kept aside"),
        ("Same move as the maths engine", f"{about['same_move']:.2%}"),
        ("Typical error of an EV", f"{about['ev_error']:.4f} bets"),
        ("EV given up", f"{about['ev_lost']:.7f} bets per decision, by the engine's numbers"),
    ]


def _judged(report: gate.GateReport) -> list[tuple[str, str]]:
    return [
        ("Decisions", f"{report.decisions:,} in {report.shoes:,} shoes"),
        ("Disagreements", f"{report.disagreements:,}, both moves played out {report.samples:,} times each"),
        ("Gain per decision", f"{report.gain:+.7f} bets"),
        ("95% interval", f"{report.ci_low:+.7f} to {report.ci_high:+.7f} bets"),
    ]


if __name__ == "__main__":
    sys.exit(main())
