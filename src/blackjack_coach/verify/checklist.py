"""Runs every check of the quality bar and sums up what they printed in one PASS/FAIL table.

    python -m blackjack_coach.verify.checklist run              every check, one after the other
    python -m blackjack_coach.verify.checklist run counting     only this one
    python -m blackjack_coach.verify.checklist show             the table

``run`` keeps everything that a check prints in ``evidence/<check>.txt``, with the command, the version of the
code and the exit code. ``show`` believes nothing but these files: a check without one has not passed, and
neither has one whose code has changed since, or that ran with other seeds or amounts than are asked for now.

Both work in the folder of the source code. The checks need the "dev" extra, see README.md.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

EVIDENCE = Path("evidence")

_PACKAGE = "src/blackjack_coach/"
_ENGINE = (_PACKAGE + "engine", _PACKAGE + "interfaces.py")
_VISION = (_PACKAGE + "vision", _PACKAGE + "interfaces.py")
_END_TO_END = "blackjack_coach.verify.end_to_end"


@dataclass(frozen=True)
class Check:
    #: What follows "python -m".
    module: str
    #: The files it is about. If one of them changes, the check has to be run again.
    about: tuple[str, ...]

    @property
    def command(self) -> str:
        return f"python -m {self.module}"


@dataclass(frozen=True)
class Claim:
    """Something that is asked for, and where it is proven.

    ``proof`` maps a check, or a document, to regular expressions. Each has to be found in what the check
    printed; what it finds is shown in the table.
    """

    text: str
    proof: Mapping[str, tuple[str, ...]]


#: The seeds and the amounts were written down before the first run with them. DECISIONS.md lists the earlier checks,
#: with other seeds, and what became of them.
CHECKS = {
    "tests": Check("pytest -q -n 4", ("src", "tests", "pyproject.toml")),
    "engine-values": Check(
        "blackjack_coach.verify.ev_check",
        (*_ENGINE, _PACKAGE + "verify/ev_check.py", _PACKAGE + "verify/montecarlo.py"),
    ),
    "house-edge": Check("blackjack_coach.verify.house_edge", (*_ENGINE, _PACKAGE + "verify/house_edge.py")),
    "counting": Check(
        "blackjack_coach.engine.simulate counting --paths 10000 --rounds-per-path 10000 --seed 20261225",
        _ENGINE,
    ),
    "recognition-single-pictures": Check(
        "blackjack_coach.vision.evaluate --seed 9000000 --processes 2 --notes 80", _VISION
    ),
    "recognition-whole-shoes": Check("blackjack_coach.vision.replay --seed 9500000 --processes 2", _VISION),
    "moved-window": Check(
        "blackjack_coach.verify.moved_window --seed 9300000 --processes 4",
        (*_VISION, _PACKAGE + "app", _PACKAGE + "verify/moved_window.py", _PACKAGE + "verify/whose.py"),
    ),
    "moving-cards": Check(
        "blackjack_coach.verify.moving_cards --seed 9200000 --processes 4",
        (
            *_VISION,
            _PACKAGE + "app/session.py",
            _PACKAGE + "verify/moving_cards.py",
            _PACKAGE + "verify/whose.py",
        ),
    ),
    "screen-mode": Check(f"{_END_TO_END} --mode screen --theme random --seats 1 --seed 9400000", ("src",)),
    "screen-mode-no-animation": Check(
        f"{_END_TO_END} --mode screen --theme random --seats 3 --no-animation --seed 9400001", ("src",)
    ),
    "manual-mode": Check(f"{_END_TO_END} --mode manual --seats 1 --seed 9400002", ("src",)),
}

_PLAYED = (r"^\w+ mode, .*", r"^  cards  .*", r"^  shuffles  .*", r"^  advice  .*", r"^PASS$")

CLAIMS = (
    Claim("The full test suite exits 0", {"tests": (r"^\d+ passed.*",)}),
    Claim(
        "Engine EVs match an independent Monte Carlo check within its 95% confidence interval on 20 hands",
        {
            "engine-values": (
                r"^\d+ hands, .*",
                r"^  hands with every value inside .*",
                r"^  values outside: .*",
            )
        },
    ),
    Claim(
        "Flat-bet basic strategy is within 0.1 percentage points of a cited house edge",
        {
            "house-edge": (
                r"^8 decks, .*to four hands.*\n(?:.*\n)*?  apart .*",
                r"^8 decks, .*split once.*\n(?:.*\n)*?  apart .*",
            )
        },
    ),
    Claim(
        "A counting simulation reports EV, 95% interval, max drawdown and risk of ruin, for playing every "
        "round and for sitting out",
        {
            "counting": (
                r"^Sample  .*",
                r"^Rounds that the counter plays .*",
                r"^EV per round dealt.*\n(?:.*\n){3}.*",
                r"^Max drawdown .*\n(?:.*\n)*?  worst .*",
                r"^Risk of ruin .*\n(?:.*\n)*?  risk .*\n.*",
            )
        },
    ),
    Claim(
        "Recognition is at least 99% accurate on unseen pictures, and whole shoes have no missed or "
        "double-counted card",
        {
            "recognition-single-pictures": (
                r"^known fonts and layouts: .*",
                r"^fonts never seen in training: .*",
                r"^layouts never seen in training: .*",
                r"^large windows: .*",
            ),
            "recognition-whole-shoes": (r"^\d+ shoes, .*: missed 0, counted twice 0, .*",),
        },
    ),
    Claim(
        "Advice appears within 1 second of a card",
        {
            "screen-mode": (r"^  time to advice  .*PASS.*",),
            "screen-mode-no-animation": (r"^  time to advice  .*PASS.*",),
        },
    ),
    Claim(
        "An end-to-end run passes in screen mode and in manual mode",
        {"screen-mode": _PLAYED, "screen-mode-no-animation": _PLAYED, "manual-mode": _PLAYED},
    ),
    Claim("The reviewer reports no open critical bug", {"REVIEW.md": (r"^Open critical bugs: 0$",)}),
    Claim(
        "README.md gives the steps to install, start, calibrate and use manual mode",
        {
            "README.md": (
                r"^## Install.*",
                r"^## Start.*",
                r"^## Choose the table.*",
                r"^## Manual mode.*",
            )
        },
    ),
)

#: Not asked for, so these are shown as well but do not decide whether everything has passed.
MORE = (
    Claim(
        "The count stays right when the simulator's window is moved, minimised or covered",
        {"moved-window": (r"^all together, .*", r"^(?:PASS|FAIL.*)$")},
    ),
    Claim(
        "Cards are counted once when the simulator stutters, draws few pictures or is watched slowly",
        {"moving-cards": (r"^all together: .*", r"^(?:PASS|FAIL.*)$")},
    ),
)


# -- Running a check --


def run(name: str, folder: Path = EVIDENCE) -> int:
    """Run one check, show and keep all that it prints, and return its exit code."""
    check = CHECKS[name]
    folder.mkdir(exist_ok=True)
    with (folder / f"{name}.txt").open("w", encoding="utf-8") as file:

        def say(text: str) -> None:
            for stream in (file, sys.stdout):
                stream.write(text)
                stream.flush()

        say(f"$ {check.command}\n{_version()}, started {_now()}\n")
        process = subprocess.Popen(
            [sys.executable, "-m", *check.module.split()],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            say(line)
        code = process.wait()
        say(f"exit code {code}, finished {_now()}\n")
    return code


def _now() -> str:
    return f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC"


def _version() -> str:
    commit = _git("rev-parse", "--short", "HEAD")
    if commit is None:
        return "unknown version"
    changed = _git("status", "--porcelain", "--", "src", "tests", "pyproject.toml")
    return f"commit {commit}" + (" and changes that are not in it" if changed else "")


def _git(*arguments: str) -> str | None:
    """What git says, or None if it has nothing to say about this folder."""
    try:
        done = subprocess.run(["git", *arguments], capture_output=True, text=True)
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


# -- The table --


@dataclass(frozen=True)
class Finding:
    #: "PASS", or why not.
    result: str
    lines: tuple[str, ...]


def look_up(source: str, patterns: Sequence[str], folder: Path = EVIDENCE) -> Finding:
    """What a check has printed, or a document says, about a claim."""
    document = source.endswith(".md")
    path = Path(source) if document else folder / f"{source}.txt"
    if not path.exists():
        return Finding("MISSING", (f"there is no {path.as_posix()}",))
    text = path.read_text(encoding="utf-8")
    found = [re.search(pattern, text, re.MULTILINE) for pattern in patterns]
    lines = tuple(line for match in found if match for line in match[0].splitlines())
    if document:
        return Finding("PASS" if all(found) else "FAIL", (*lines, f"({path.as_posix()})"))

    command, version, *_ = text.splitlines()
    about = version.partition(", started ")[0]
    end = re.search(r"^exit code (-?\d+), finished (.*)\Z", text.rstrip(), re.MULTILINE)
    lines = (command, *lines, f"({path.as_posix()}, {about}, {end[2] if end else ''})")
    if end is None:
        return Finding("NOT FINISHED", lines)
    if end[1] != "0" or not all(found):
        return Finding("FAIL", (*lines, f"exit code {end[1]}"))
    asked = f"$ {CHECKS[source].command}"
    if command != asked:
        return Finding("OUT OF DATE", (*lines, f"asked for now: {asked}"))
    changed = _changed_since(about, CHECKS[source].about)
    if changed:
        return Finding("OUT OF DATE", (*lines, f"changed since then: {changed}"))
    return Finding("PASS", lines)


def _changed_since(version: str, paths: Sequence[str]) -> str:
    """The files that a check has not seen as they are now. Outside git nobody can tell."""
    if _git("rev-parse", "HEAD") is None:
        return ""
    if not re.fullmatch(r"commit \w+", version):
        return "it ran with code that is in no commit"
    files = _git("diff", "--name-only", version.removeprefix("commit "), "--", *paths)
    return "its commit is not here" if files is None else ", ".join(files.splitlines())


def show(folder: Path = EVIDENCE) -> bool:
    """Print the table. Returns whether everything that was asked for has passed."""
    passed = sum(_show(str(number), claim, folder) for number, claim in enumerate(CLAIMS, 1))
    for claim in MORE:
        _show("+", claim, folder)
    print(f"{passed} of {len(CLAIMS)} passed" + ", and + was not asked for" * bool(MORE))
    return passed == len(CLAIMS)


def _show(mark: str, claim: Claim, folder: Path) -> bool:
    findings = [look_up(source, patterns, folder) for source, patterns in claim.proof.items()]
    result = next((f.result for f in findings if f.result != "PASS"), "PASS")
    print(f"{mark}  {result:<12} {claim.text}")
    for finding in findings:
        print(*(f"     {line}" for line in finding.lines), sep="\n")
    print()
    return result == "PASS"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.verify.checklist",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="run checks and keep what they print")
    runner.add_argument("checks", nargs="*", metavar="CHECK", help=f"one or more of: {', '.join(CHECKS)}")
    commands.add_parser("show", help="print the table")
    options = parser.parse_args(argv)
    if options.command == "show":
        return 0 if show() else 1
    unknown = set(options.checks) - set(CHECKS)
    if unknown:
        parser.error(f"there is no check called {', '.join(sorted(unknown))}")
    codes = [run(name) for name in options.checks or CHECKS]
    return 1 if any(codes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
