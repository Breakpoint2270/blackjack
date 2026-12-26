"""Train the strategy challenger on expected values worked out by the maths engine.

The lessons are the decisions met while playing the training shoes. For each of them the engine says what
*every* legal move is worth on average, over everything that can still happen. That is what the networks
learn to predict.

How a hand ended is not among the lessons and cannot be: ``fit`` takes nothing but ``Advice`` objects and
refuses one that does not value every legal move. A played hand has a result for one move only.

Only the fitting needs scikit-learn, and it is loaded there. The app judges a challenger, loads it and asks
it without scikit-learn, which Windows may refuse to load.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..interfaces import Advice, Rules, StrategyEngine, legal_actions
from . import parallel
from .maths_engine import MathsEngine
from .situations import TRAINING_SEEDS, play_shoe
from .strategy_model import LEARNT, Network, StrategyModel, encode

log = logging.getLogger(__name__)

MODEL_FILE = "challenger.npz"

#: Enough for about 95,000 decisions.
TRAINING_SHOES = 10_000
#: Few rounds from each of many shoes: neighbouring rounds see almost the same cards.
ROUNDS_PER_SHOE = 8

HIDDEN_LAYERS = (64, 64)
BATCH = 256
#: Step size and number of steps, from coarse to fine.
SCHEDULE: tuple[tuple[float, int], ...] = ((3e-3, 20_000), (1e-3, 20_000), (3e-4, 15_000), (1e-4, 5_000))

#: A move seen less often than this cannot be learnt.
_FEWEST_EXAMPLES = 30
#: One shoe in this many is kept out of the fitting, to see how well the model does on new ones.
_ONE_IN = 10
_SHOES_PER_TASK = 100


def train_challenger(
    rules: Rules,
    folder: Path,
    *,
    shoes: int = TRAINING_SHOES,
    seed: int = 0,
    workers: int = 1,
    engine: StrategyEngine | None = None,
) -> Path:
    """Play the training shoes ``seed`` to ``seed + shoes - 1``, fit a challenger, and save it in ``folder``.

    The new model replaces the old one. It is not used by the app before it has passed the gate.
    """
    check_seeds(seed, shoes, TRAINING_SEEDS, "Training")
    import sklearn.neural_network  # noqa: F401  (if it cannot be loaded, say so before the long part)

    engine = engine or MathsEngine()
    log.info("Playing %s training shoes and valuing every decision with the engine ...", f"{shoes:,}")
    seeds = range(seed, seed + shoes)
    tasks = [(seeds[i : i + _SHOES_PER_TASK], rules, engine) for i in range(0, shoes, _SHOES_PER_TASK)]
    played = [shoe for part in parallel.run(_play, tasks, workers) for shoe in part]
    lessons = [a for n, shoe in enumerate(played) if n % _ONE_IN for a in shoe]
    held_out = [a for n, shoe in enumerate(played) if n % _ONE_IN == 0 for a in shoe]
    log.info("Fitting one network per move to %s decisions ...", f"{len(lessons):,}")
    model = fit(lessons, rules, seed=seed, workers=workers)
    about = {
        "shoes": shoes,
        "seed": seed,
        "situations": len(lessons),
        "held_out_situations": len(held_out),
        **_compare(model, held_out),
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    replace(model, about=about).save(folder / MODEL_FILE)
    return folder / MODEL_FILE


def fit(
    lessons: Sequence[Advice],
    rules: Rules,
    *,
    seed: int,
    schedule: Sequence[tuple[float, int]] | None = None,
    workers: int = 1,
) -> StrategyModel:
    """Fit one network per move to the EVs in ``lessons``."""
    for lesson in lessons:
        _check(lesson, rules)
    inputs = np.array([encode(a.query, rules.decks) for a in lessons], np.float32)
    moves = [move for move in LEARNT if any(move in a.evs for a in lessons)]
    tasks = []
    for n, move in enumerate(moves):
        rows = [i for i, a in enumerate(lessons) if move in a.evs]
        if len(rows) < _FEWEST_EXAMPLES:
            raise ValueError(f"only {len(rows)} situations where {move} is possible: train on more shoes")
        evs = np.array([lessons[i].evs[move] for i in rows], np.float32)
        tasks.append((inputs[rows], evs, seed * len(LEARNT) + n, tuple(schedule or SCHEDULE)))
    if not tasks:
        raise ValueError("no decisions to learn from: train on more shoes")
    networks = dict(zip(moves, parallel.run(_fit_network, tasks, workers), strict=True))
    return StrategyModel(rules, networks, fewest_unseen=min(sum(a.query.unseen) for a in lessons))


def check_seeds(seed: int, shoes: int, allowed: range, what: str) -> None:
    """Training and gate each have their own shoes, and stay on them."""
    if shoes < 1 or seed not in allowed or seed + shoes - 1 not in allowed:
        raise ValueError(
            f"{what} uses shoes {allowed.start:,} to {allowed.stop:,} (exclusive), "
            f"so it cannot use {shoes:,} from {seed:,} on"
        )


def _check(lesson: Advice, rules: Rules) -> None:
    if not isinstance(lesson, Advice):
        raise TypeError(f"only the engine's Advice can be learnt from, not {type(lesson).__name__}")
    if set(lesson.evs) != set(legal_actions(lesson.query, rules)):
        raise ValueError("a lesson must hold the expected value of every legal move, not one result")
    if not all(math.isfinite(ev) for ev in lesson.evs.values()):
        raise ValueError("expected values must be finite")


def _play(task: tuple[range, Rules, StrategyEngine]) -> list[list[Advice]]:
    seeds, rules, engine = task
    return [play_shoe(seed, rules, engine, ROUNDS_PER_SHOE) for seed in seeds]


def _fit_network(task: tuple[np.ndarray, np.ndarray, int, Iterable[tuple[float, int]]]) -> Network:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor

    inputs, evs, seed, schedule = task
    batch = min(BATCH, len(inputs))
    regressor = MLPRegressor(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="tanh",
        batch_size=batch,
        random_state=seed,
        warm_start=True,  # each stage goes on from where the last one ended
        tol=0.0,
        n_iter_no_change=1_000_000_000,  # the schedule decides when to stop
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # said after every stage, because it was cut off
        for rate, steps in schedule:
            passes = max(1, round(steps * batch / len(inputs)))
            regressor.set_params(learning_rate_init=rate, max_iter=passes).fit(inputs, evs)
    return Network(regressor.coefs_, regressor.intercepts_)


def _compare(model: StrategyModel, lessons: Sequence[Advice]) -> dict[str, float]:
    """How close the model comes to the engine's own numbers on shoes it was not fitted to."""
    same, squares, values, lost = 0, 0.0, 0, 0.0
    for truth in lessons:
        evs = model.evs(truth.query)
        choice = max(evs, key=evs.__getitem__)
        same += choice is truth.best
        lost += truth.evs[truth.best] - truth.evs[choice]
        squares += sum((evs[move] - truth.evs[move]) ** 2 for move in evs)
        values += len(evs)
    n = max(1, len(lessons))
    return {"same_move": same / n, "ev_error": math.sqrt(squares / max(1, values)), "ev_lost": lost / n}
