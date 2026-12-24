"""Learning and logging: saved corrections, retraining, the decision log, and the strategy challenger.

Two principles hold everywhere in here:

* **Nothing learns from how one hand ended.** Targets are expected values, or the rank a person has named.
  No function takes a win or a loss, and the decision log has no place for one.
* **The verdict is reported as it is.** The maths engine is exact, so the challenger will probably never be
  good enough to replace it. That is a valid result.

The names below are loaded when they are first used. Some of them need scikit-learn or numba, which take a
second to load, and the app's window should not have to wait for that.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .corrections import CorrectionStore
    from .decision_log import DecisionLog, DecisionSummary, Leak
    from .gate import GateReport, evaluate_challenger, load_advisor
    from .retraining import RetrainReport, retrain, use_built_in_model
    from .strategy_model import Challenger
    from .training import train_challenger

_HOMES = {
    "Challenger": "strategy_model",
    "CorrectionStore": "corrections",
    "DecisionLog": "decision_log",
    "DecisionSummary": "decision_log",
    "GateReport": "gate",
    "Leak": "decision_log",
    "RetrainReport": "retraining",
    "evaluate_challenger": "gate",
    "load_advisor": "gate",
    "retrain": "retraining",
    "train_challenger": "training",
    "use_built_in_model": "retraining",
}

__all__ = [
    "Challenger",
    "CorrectionStore",
    "DecisionLog",
    "DecisionSummary",
    "GateReport",
    "Leak",
    "RetrainReport",
    "evaluate_challenger",
    "load_advisor",
    "retrain",
    "train_challenger",
    "use_built_in_model",
]


def __getattr__(name: str) -> Any:
    if name not in _HOMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_HOMES[name]}", __name__), name)
