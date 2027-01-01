"""Every word and number of the session report. Pure functions without Qt, like ``wording`` for the panel.

Two things are kept apart throughout: what happened, which is known to the cent, and what was to be expected, which
is an average over countless sessions like this one. A short session says next to nothing about skill, and the words
here never pretend otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

from ..interfaces import Report
from .wording import MINUS, UNKNOWN, money, signed

#: From this many rounds on, the average of the rounds so far says something about others like them.
_ENOUGH = 20


def won(amount: float) -> str:
    """Won or lost, to the cent: +85, −12.50, 0."""
    amount = round(amount, 2)
    if not amount:
        return "0"
    return ("+" if amount > 0 else MINUS) + money(abs(amount))


def _rough(amount: float) -> str:
    """An average or a limit: no cents where they mean nothing."""
    return _signed(amount, 0 if abs(amount) >= 100 else 2)


def _signed(amount: float, decimals: int) -> str:
    text = signed(amount, decimals)
    sign = text[0] if text[0] in f"+{MINUS}" else ""
    return f"{sign}{float(text.removeprefix(sign)):,.{decimals}f}"


def _about(number: float) -> str:
    """Two figures are all that an estimate has to offer."""
    size = 10 ** max(0, math.floor(math.log10(number)) - 1)
    return f"{round(number / size) * size:,}"


def _several(number: int, one: str) -> str:
    return f"{number:,} {one}{'' if number == 1 else 's'}"


# -- The result and what it is made of --


def result(report: Report) -> str:
    return won(report.result) if report.counted else UNKNOWN


def extent(report: Report) -> str:
    """How much play the result comes from."""
    if not report.counted:
        return "No round has ended yet"
    staked = f"{money(round(report.staked, 2))} bet"
    return f"{_several(report.counted, 'round')}, {staked}{' in all' if report.counted > 1 else ''}"


def parts(report: Report) -> list[tuple[str, str]]:
    """(name, amount) of the three parts of the result. As written, they add up to it."""
    largest = max(abs(report.worth), report.lost, abs(report.luck))
    decimals = 0 if largest >= 1000 else 2
    worth, lost = round(report.worth, decimals), round(report.lost, decimals)
    luck = round(report.result, decimals) - worth + lost
    if report.moves:
        what = _several(report.mistakes, "mistake") if report.mistakes else "No mistake"
        mistakes = f"{what} in {_several(report.moves, 'move')}", _signed(-lost, decimals)
    else:
        mistakes = "Mistakes: not logged" if report.unjudged else "No move judged yet", UNKNOWN
    shown = [
        ("Expected from your bets", _signed(worth, decimals)),
        mistakes,
        ("Luck", _signed(luck, decimals)),
    ]
    return shown if report.counted else [(name, UNKNOWN) for name, _ in shown]


# -- What that means --


def verdict(report: Report) -> str:
    """Was it luck?"""
    if not report.counted:
        nothing = "No round has shown yet how it ended."
        return nothing if report.left_out else "A round shows up here as soon as it has ended."
    if report.lopsided:
        return (
            "Too many rounds are left out to tell luck from skill. A bust always shows, other ends may not, so this "
            "looks worse than it was."
        )
    if report.blind:
        return "Too many moves were not logged to tell luck from mistakes."
    if abs(report.luck) <= report.reach:
        low, high = report.expected - report.reach, report.expected + report.reach
        after = f"after {_several(report.counted, 'round')}"
        return f"Normal luck: {after}, 19 of 20 results lie between {_rough(low)} and {_rough(high)}."
    so_far_out = math.erfc(abs(report.luck) / report.spread / math.sqrt(2)) / 2
    seldom = (
        "fewer than 1 in 10,000 results are"
        if so_far_out < 1e-4
        else f"only about 1 in {_about(1 / so_far_out)} results is"
    )
    return f"Rare luck: {seldom} as {'good' if report.luck > 0 else 'bad'} as this."


def outlook(report: Report) -> str:
    """After how many rounds the average is as large as what luck adds or takes. Players of cards call that N0."""
    if report.counted < _ENOUGH or report.lopsided or report.blind or not report.expected:
        return ""
    rounds = report.counted * (report.spread / report.expected) ** 2
    if rounds <= report.counted:
        return "With so many rounds, skill weighs more than luck."
    number = "more than a million" if rounds > 1e6 else f"about {_about(rounds)}"
    return f"It takes {number} rounds like these before skill weighs as much as luck."


def small_print(report: Report) -> str:
    said = []
    if report.left_out:
        one = report.left_out == 1
        left_out = f"{_several(report.left_out, 'round')} {'is' if one else 'are'} left out"
        said.append(f"{left_out}, because the cards did not show how {'it' if one else 'they'} ended.")
    if report.unjudged:
        moves = f"{_several(report.unjudged, 'move')} {'was' if report.unjudged == 1 else 'were'} not logged"
        said.append(f"{moves}: a mistake there counts as luck.")
    said.append("It is taken for granted that you bet what was suggested, unless you named another bet.")
    return " ".join(said)


# -- The chart --

LEGEND = ("Result", "Expected", "Normal luck, 19 of 20")


def ending(report: Report) -> str:
    """The result once more, where its line ends. There is no room for thousands and cents."""
    return won(report.result if abs(report.result) < 1000 else round(report.result))


def reading(report: Report, number: int) -> str:
    """The values after so many rounds."""
    if not 0 < number <= report.counted:
        return "Before the first round"
    point = report.curve[number - 1]
    low, high = (point.expected + way * report.NORMAL * point.spread for way in (-1, 1))
    expected = _rough(point.expected)
    return (
        f"Round {number:,}: {won(point.result)}, expected {expected}, normal {_rough(low)} to {_rough(high)}"
    )


def round_marks(report: Report) -> list[tuple[int, str]]:
    """What to write below the chart, and at which round. The last one says what is counted."""
    numbers = [int(n) for n in marks(0, report.counted, whole=True)]
    return [*((n, f"{n:,}") for n in numbers[:-1]), (numbers[-1], _several(numbers[-1], "round"))]


def marks(low: float, high: float, *, whole: bool = False) -> list[float]:
    """Round numbers to write on an axis from ``low`` to ``high``: as many as there can be, but at most five."""
    size = 10.0 ** math.floor(math.log10((high - low) / 10))
    steps = (factor * size * scale for scale in (1, 10, 100) for factor in (1, 2, 2.5, 5))
    for step in steps:
        if whole and not step.is_integer():
            continue
        first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
        if last - first < 5:
            return [n * step for n in range(first, last + 1)]
    raise AssertionError("one of the steps is always wide enough")


# -- The table --

ROUND_COLUMNS = ("Round", "Bet", "Expected", "Mistakes", "Result", "So far")
SESSION_COLUMNS = ("Session", "Rounds", "Expected", "Mistakes", "Result", "So far")


def _cost(lost: float, unjudged: int) -> str:
    """Nothing is written only where it is known that nothing was given up."""
    return _rough(-lost) if lost else UNKNOWN if unjudged else ""


def round_rows(report: Report) -> list[tuple[str, ...]]:
    """One row for every round, newest first. Those that do not count have no number."""
    rows, number = [], 0
    for r in report.rounds:
        bet = money(round(r.stake, 2))
        if report.counted and r.net is not None:
            number += 1
            so_far = won(report.curve[number - 1].result)
            expected = _rough(r.stake * r.edge) if r.edge is not None else UNKNOWN
            lost = _cost(r.stake * r.ev_lost, r.unjudged)
            rows.append((f"{number:,}", bet, expected, lost, won(r.net), so_far))
        else:
            rows.append(("", bet, "", "", "unclear" if r.net is None else won(r.net), ""))
    return rows[::-1]


def session_rows(sessions: Sequence[tuple[float, Report]]) -> list[tuple[str, ...]]:
    """One row for every session, newest first. ``sessions``: when each began, and what came of it, oldest first."""
    rows, total = [], 0.0
    for started, report in sessions:
        total += report.result
        expected, lost = _rough(report.worth), _cost(report.lost, report.unjudged)
        day = datetime.fromtimestamp(started)
        when = f"{day.day} {day:%b} {day:%H:%M}"
        rows.append((when, f"{report.counted:,}", expected, lost, won(report.result), won(total)))
    return rows[::-1]
