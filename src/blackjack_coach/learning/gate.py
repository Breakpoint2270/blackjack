"""The gate: may the strategy challenger give advice instead of the maths engine?

It plays shoes that were never used in training and looks at every decision that comes up. Where both choose
the same move the challenger gains nothing. Where they differ, both moves are valued by playing them out a
great many times with ``verify.montecarlo``, which shares no code and no numbers with the engine. The
challenger is used only if its average gain per decision is above zero beyond reasonable doubt: the low end
of the 95% interval has to be positive, on at least ``MIN_SHOES`` shoes.

The maths engine is exact, so the expected verdict is "not used". That is a good result, not a failure.

The verdict is stored next to the model, tied to the exact model file and the exact rules. A model that has
been retrained, or a table with other rules, starts again without an approval.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..interfaces import Action, HandQuery, Rules, StrategyEngine, legal_actions
from ..verify.montecarlo import McEstimate, Policy, estimate_ev
from . import parallel
from .decision_log import describe_hand
from .maths_engine import MathsEngine
from .situations import GATE_SEEDS, play_shoe
from .strategy_model import Challenger, StrategyModel
from .training import MODEL_FILE, check_seeds

log = logging.getLogger(__name__)

#: Fewer shoes than this never lead to an approval. Mistakes made once in 3,000 decisions would show up
#: with a probability of 95%. Fixed on 24 December 2026, before the first model was judged.
MIN_SHOES = 1_000
#: What is played if nothing else is asked for: about 38,000 decisions.
GATE_SHOES = 4_000
ROUNDS_PER_SHOE = 8
#: Hands played for each valuation; two valuations for every disagreement.
SAMPLES = 1_000_000

_FEWEST_SAMPLES = 1_000
_Z95 = 1.959964
_FORMAT = 1
_SHOES_PER_TASK = 25
_CONTESTED_SHOWN = 10

#: Values a move: (hand, rules, move, how to play on, number of hands, seed) -> estimate.
type Valuation = Callable[[HandQuery, Rules, Action, Policy, int, int], McEstimate]


@dataclass(frozen=True, slots=True)
class Difference:
    """A decision on which the two do not agree."""

    query: HandQuery
    engine_move: Action
    challenger_move: Action
    #: Value of the challenger's move minus value of the engine's, and the standard error of that.
    gain: float = math.nan
    noise: float = math.nan


@dataclass(frozen=True, slots=True)
class Shoe:
    """What one shoe of the gate has to say."""

    seed: int
    decisions: int
    differences: tuple[Difference, ...]


@dataclass(frozen=True, slots=True)
class Contested:
    """A situation in which the challenger plays differently, and what that gained in total."""

    hand: str
    dealer_up: int
    engine_move: Action
    challenger_move: Action
    times: int
    gain: float


@dataclass(frozen=True, slots=True)
class GateReport:
    """The verdict and the numbers behind it. Gains are in bets."""

    promoted: bool
    reason: str
    shoes: int
    decisions: int
    disagreements: int
    #: Average gain per decision over the maths engine, and its 95% interval.
    gain: float
    ci_low: float
    ci_high: float
    #: Where most was won or lost, biggest first.
    contested: tuple[Contested, ...] = ()
    #: Number of the first shoe; the others follow it.
    seed: int = 0
    #: Hands played for each valuation.
    samples: int = 0
    seconds: float = field(default=0.0, compare=False)

    @property
    def confirmed(self) -> bool:
        """Promoted, and the numbers agree. Nobody knows what has happened to a stored report."""
        numbers = (self.ci_low, self.gain, self.ci_high)
        return (
            self.promoted is True
            and isinstance(self.shoes, int)
            and self.shoes >= MIN_SHOES
            and all(isinstance(number, float) and math.isfinite(number) for number in numbers)
            and 0 < self.ci_low <= self.gain <= self.ci_high
        )


# -- The verdict --


def judge(
    challenger: StrategyEngine,
    engine: StrategyEngine,
    rules: Rules,
    *,
    shoes: int,
    seed: int,
    rounds: int,
    samples: int,
    workers: int = 1,
    value: Valuation = estimate_ev,
) -> GateReport:
    """Let ``challenger`` compete with ``engine`` on the shoes ``seed`` to ``seed + shoes - 1``."""
    began = perf_counter()
    check_seeds(seed, shoes, GATE_SEEDS, "The gate")
    if samples < _FEWEST_SAMPLES:
        raise ValueError(f"a valuation needs at least {_FEWEST_SAMPLES:,} hands, not {samples:,}")
    seeds = range(seed, seed + shoes)
    tasks = [
        _Task(seeds[i : i + _SHOES_PER_TASK], challenger, engine, rules, rounds, samples, value)
        for i in range(0, shoes, _SHOES_PER_TASK)
    ]
    weighed = [shoe for part in parallel.run(_play_and_weigh, tasks, workers) for shoe in part]
    return replace(decide(weighed), seed=seed, samples=samples, seconds=perf_counter() - began)


@dataclass(frozen=True, slots=True)
class _Task:
    seeds: range
    challenger: StrategyEngine
    engine: StrategyEngine
    rules: Rules
    rounds: int
    samples: int
    value: Valuation


def _play_and_weigh(t: _Task) -> list[Shoe]:
    shoes = (compare_shoe(seed, t.challenger, t.engine, t.rules, t.rounds) for seed in t.seeds)
    return [weigh(shoe, t.engine, t.rules, value=t.value, samples=t.samples) for shoe in shoes]


def compare_shoe(
    seed: int, challenger: StrategyEngine, engine: StrategyEngine, rules: Rules, rounds: int
) -> Shoe:
    """Play a shoe the engine's way and note where the challenger would have done something else."""
    met = play_shoe(seed, rules, engine, rounds)
    differences = []
    for advice in met:
        q = advice.query
        move = challenger.advise(q, rules).best
        if move not in legal_actions(q, rules):
            raise ValueError(f"the challenger wants to {move} on {q.cards}, which is not allowed")
        if move is not advice.best:
            differences.append(Difference(q, advice.best, move))
    return Shoe(seed, len(met), tuple(differences))


def weigh(shoe: Shoe, engine: StrategyEngine, rules: Rules, *, value: Valuation, samples: int) -> Shoe:
    """Value both moves of every disagreement by playing them out ``samples`` times.

    Later decisions of the same hand are played the engine's way in both cases, so that the two values
    differ by nothing but the move in question. Every valuation has a seed of its own.
    """
    if not shoe.differences:
        return shoe

    @cache
    def play_on(q: HandQuery) -> Action:
        return engine.advise(q, rules).best

    weighed = []
    for n, d in enumerate(shoe.differences):
        first_seed = (shoe.seed << 32) + 2 * n
        mine = value(d.query, rules, d.challenger_move, play_on, samples, first_seed)
        theirs = value(d.query, rules, d.engine_move, play_on, samples, first_seed + 1)
        weighed.append(replace(d, gain=mine.mean - theirs.mean, noise=math.hypot(mine.sem, theirs.sem)))
    return replace(shoe, differences=tuple(weighed))


def decide(shoes: Sequence[Shoe]) -> GateReport:
    """The verdict on shoes that have been played and weighed."""
    decisions = np.array([shoe.decisions for shoe in shoes])
    gains, noise = np.zeros(len(shoes)), np.zeros(len(shoes))
    for n, shoe in enumerate(shoes):
        for d in shoe.differences:
            gains[n] += d.gain
            noise[n] += d.noise**2
    gain, low, high = interval(decisions, gains, noise)
    promoted = len(shoes) >= MIN_SHOES and low > 0
    differences = sum(len(s.differences) for s in shoes)
    if len(shoes) < MIN_SHOES:
        reason = f"only {len(shoes):,} shoes were played, and a verdict needs at least {MIN_SHOES:,}"
    elif not differences:
        reason = "it made the same move as the maths engine every time, so there is nothing to gain"
    elif promoted:
        reason = "it gains on the maths engine, and by more than luck can explain"
    elif high < 0:
        reason = "it loses against the maths engine, and by more than luck can explain"
    else:
        reason = "a gain over the maths engine was not proven: the 95% interval includes zero"
    return GateReport(
        promoted=promoted,
        reason=reason,
        shoes=len(shoes),
        decisions=int(decisions.sum()),
        disagreements=differences,
        gain=gain,
        ci_low=low,
        ci_high=high,
        contested=_contested(shoes),
    )


def interval(decisions: np.ndarray, gains: np.ndarray, noise: np.ndarray) -> tuple[float, float, float]:
    """(average gain per decision, low end, high end of its 95% interval).

    One entry per shoe: its number of decisions, their total gain, and the variance of that total that
    comes from the valuation.

    The shoe is the unit, not the decision, because decisions made with nearly the same cards left tend to
    be right or wrong together. The noise of the valuation is part of the gains and so of their spread. But
    with a handful of disagreements that spread can turn out small by chance, so the interval is never made
    narrower than the noise alone requires.
    """
    n, total = len(decisions), int(decisions.sum())
    if total == 0:
        return 0.0, -math.inf, math.inf
    mean = float(gains.sum()) / total
    if n < 2:
        return mean, -math.inf, math.inf
    spread = n / (n - 1) * float(((gains - mean * decisions) ** 2).sum())
    error = math.sqrt(max(spread, float(noise.sum()))) / total
    return mean, mean - _Z95 * error, mean + _Z95 * error


def _contested(shoes: Sequence[Shoe]) -> tuple[Contested, ...]:
    groups: dict[tuple[str, int, Action, Action], list[float]] = defaultdict(list)
    for d in (d for s in shoes for d in s.differences):
        groups[describe_hand(d.query.cards), d.query.dealer_up, d.engine_move, d.challenger_move].append(
            d.gain
        )
    found = [Contested(*where, times=len(g), gain=sum(g)) for where, g in groups.items()]
    return tuple(sorted(found, key=lambda c: -abs(c.gain))[:_CONTESTED_SHOWN])


# -- The stored verdict --


def evaluate_challenger(
    folder: Path,
    rules: Rules,
    *,
    shoes: int = GATE_SHOES,
    seed: int = GATE_SEEDS.start,
    workers: int = 1,
    engine: StrategyEngine | None = None,
    value: Valuation = estimate_ev,
) -> GateReport:
    """Judge the challenger in ``folder`` and write the verdict next to it.

    Raises FileNotFoundError if there is no challenger, ValueError if it was trained for other rules.
    """
    check_seeds(seed, shoes, GATE_SEEDS, "The gate")
    path = Path(folder) / MODEL_FILE
    data = path.read_bytes()
    model = StrategyModel.parse(data, path)
    if model.rules != rules:
        raise ValueError(f"{path} was trained for other rules; train a new one first")
    engine = engine or MathsEngine()
    log.info("Playing %s new shoes and valuing every disagreement ...", f"{shoes:,}")
    report = judge(
        Challenger(model, engine), engine, rules,
        shoes=shoes, seed=seed, rounds=ROUNDS_PER_SHOE, samples=SAMPLES, workers=workers, value=value,
    )  # fmt: skip
    verdict = {
        "format": _FORMAT,
        "model": fingerprint(data),
        "rules": asdict(rules),
        "report": asdict(report),
    }
    target = verdict_file(folder)
    unfinished = target.with_name(target.name + ".tmp")
    unfinished.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    os.replace(unfinished, target)
    return report


def load_advisor(
    folder: Path, rules: Rules, *, engine: StrategyEngine | None = None
) -> StrategyEngine | None:
    """The challenger, if this very model has passed the gate for these very rules. Otherwise None."""
    path = Path(folder) / MODEL_FILE
    try:
        data = path.read_bytes()
    except OSError:
        return None
    report = _matching_report(folder, data, rules)
    if report is None or report.promoted is False:
        return None
    if not report.confirmed:
        log.warning("Not using the challenger: its verdict %s contradicts itself", verdict_file(folder))
        return None
    try:
        return Challenger(StrategyModel.parse(data, path), engine or MathsEngine())
    except ValueError as problem:
        log.warning("Not using the challenger: %s", problem)
        return None


def stored_report(folder: Path, rules: Rules) -> GateReport | None:
    """The report behind the verdict on the present model for these rules, if there is one."""
    try:
        return _matching_report(folder, (Path(folder) / MODEL_FILE).read_bytes(), rules)
    except OSError:
        return None


def verdict_file(folder: Path) -> Path:
    return Path(folder) / "challenger_verdict.json"


def fingerprint(model: bytes) -> str:
    return hashlib.sha256(model).hexdigest()


def _matching_report(folder: Path, model: bytes, rules: Rules) -> GateReport | None:
    """The stored report, but only if it is about exactly this model file and these rules."""
    try:
        verdict = json.loads(verdict_file(folder).read_text(encoding="utf-8"))
        report = _report(verdict["report"])
        about = (verdict["format"], verdict["model"], verdict["rules"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as problem:
        log.warning("Ignoring the unreadable verdict %s: %r", verdict_file(folder), problem)
        return None
    return report if about == (_FORMAT, fingerprint(model), asdict(rules)) else None


def _report(raw: dict[str, Any]) -> GateReport:
    contested = tuple(
        Contested(
            **{
                **c,
                "engine_move": Action(c["engine_move"]),
                "challenger_move": Action(c["challenger_move"]),
            }
        )
        for c in raw["contested"]
    )
    return GateReport(**{**raw, "contested": contested})
