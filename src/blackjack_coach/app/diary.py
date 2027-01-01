"""The diary: the rounds of every session, in a file of its own, so that the report can look back.

The file is written anew after every round, because a round that is over can still turn out otherwise. It is small: a
hundred rounds are about ten kilobytes. A file that cannot be read is passed over and left where it is.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import MISSING, astuple, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import paths
from ..interfaces import PlayedRound

log = logging.getLogger(__name__)

_VERSION = 1
_COLUMNS = tuple(f.name for f in fields(PlayedRound))
#: Those that may be unknown.
_OPEN = {"net", "edge", "variance"}
#: In the year 2286. The calendar of some systems ends soon after.
_END_OF_TIME = 1e10


@dataclass(frozen=True, slots=True)
class Session:
    """From one start of the app to its end."""

    started: float  # wall clock, seconds since 1970
    rounds: tuple[PlayedRound, ...]


class Diary:
    """Every call reads or writes files, so none of them belongs on the window's thread."""

    def __init__(self, folder: Path, started: float) -> None:
        self._folder = folder
        self._started = started
        self._path: Path | None = None  # from the first round on

    def write(self, rounds: Sequence[PlayedRound]) -> None:
        """These are the rounds of this session, in place of what was written before."""
        self._folder.mkdir(parents=True, exist_ok=True)
        if self._path is None:
            self._path = self._free_name()
        rows = ",\n".join(json.dumps(astuple(r)) for r in rounds)
        head = json.dumps({"version": _VERSION, "started": self._started, "columns": _COLUMNS})
        paths.replace_file(self._path, f'{head[:-1]}, "rounds": [\n{rows}\n]}}\n')

    def earlier(self) -> list[Session]:
        """All sessions but this one, oldest first."""
        found = []
        for path in self._folder.glob("*.json"):
            if path == self._path:
                continue
            give_way()
            try:
                found.append(_read(path))
            except (OSError, ValueError, KeyError, TypeError, RecursionError) as problem:
                log.warning("Leaving out the session in %s, which cannot be read: %s", path, problem)
        return sorted((s for s in found if s.rounds), key=lambda s: s.started)

    def _free_name(self) -> Path:
        name = f"{datetime.fromtimestamp(self._started):%Y-%m-%d-%H%M%S}"
        path, n = self._folder / f"{name}.json", 2
        while path.exists():
            path, n = self._folder / f"{name}-{n}.json", n + 1
        return path


def give_way() -> None:
    """Between two steps of a long job on another thread: the window gets its turn at once. Otherwise every step of
    painting it would have to wait, which adds up."""
    time.sleep(0.001)


def _read(path: Path) -> Session:
    content = json.loads(path.read_text(encoding="utf-8"))
    if content["version"] != _VERSION:
        raise ValueError(f"it has format {content['version']}, this version of the app reads {_VERSION}")
    started = _number(content["started"])
    if not 0 <= started < _END_OF_TIME:
        raise ValueError(f"it began {started:,.0f} seconds after 1970")
    columns = content["columns"]
    rounds = tuple(_round(dict(zip(columns, row, strict=True))) for row in content["rounds"])
    return Session(started, rounds)


def _round(row: dict[str, Any]) -> PlayedRound:
    known = {}
    for field in fields(PlayedRound):
        if field.name not in row and field.default is not MISSING:
            continue  # written by a version that did not know it
        value = row[field.name]
        if value is None and field.name in _OPEN:
            known[field.name] = None
        else:
            known[field.name] = _number(value, whole=field.type == "int")
    made = PlayedRound(**known)
    if min(made.stake, made.moves, made.mistakes, made.ev_lost, made.unjudged, made.variance or 0.0) < 0:
        raise ValueError(f"{made} cannot be")
    return made


def _number(value: Any, *, whole: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
        raise TypeError(f"{value!r} is no number")
    if abs(value) > 1e15 or not math.isfinite(value):
        raise ValueError(f"{value!r} is no amount")
    return value if whole else float(value)
