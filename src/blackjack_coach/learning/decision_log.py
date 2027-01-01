"""Every decision the player made and what it cost in expected value, in an SQLite file.

The window must never wait for a disk, so ``record`` only drops the decision into a queue. One thread owns
the file and does everything that touches it, reading included. It writes each decision within moments and
in WAL mode, where a crash can cost what was still in the queue but never what is already on file.

Things that can go wrong with a file, and what happens then:

* locked, read-only, disk full: decisions wait in memory and are tried again; if that has not worked by the
  time the app closes, they go to a new file next to the log;
* damaged, or written by another version: the file is renamed, never deleted, and a new one is started.

The log records what was decided, not how the hand ended. There is no column for a win or a loss, because one
result says nothing about whether the decision was right.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import queue
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..interfaces import NOTHING, Action, DecisionRecord, Habit, Review, describe_hand

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

#: How long SQLite waits for another program to let go of the file.
BUSY_S = 1.0
#: How long to wait before writing is tried again after it failed.
RETRY_S = 1.0
#: How long closing the log keeps trying to write before it uses a file of its own.
CLOSE_PATIENCE_S = 3.0

_SCHEMA = """
CREATE TABLE decisions (
    id            INTEGER PRIMARY KEY,
    t             REAL    NOT NULL,  -- wall clock, seconds since 1970
    shoe          INTEGER NOT NULL,  -- counted from the start of the app
    round         INTEGER NOT NULL,
    hand          INTEGER NOT NULL,
    situation     TEXT    NOT NULL,  -- "hard 16", "soft 18", "pair of 8s", "insurance"
    cards         TEXT    NOT NULL,  -- "10,6"
    dealer_up     INTEGER NOT NULL,
    unseen        TEXT    NOT NULL,  -- cards of each value not seen yet, ace first
    evs           TEXT    NOT NULL,  -- JSON: the EV of every option, in bets
    best          TEXT    NOT NULL,
    chosen        TEXT    NOT NULL,
    ev_loss       REAL    NOT NULL CHECK (ev_loss >= 0),
    chosen_from   TEXT    NOT NULL CHECK (chosen_from IN ('reported', 'inferred')),
    true_count    REAL    NOT NULL,
    from_split    INTEGER NOT NULL,
    hands_in_play INTEGER NOT NULL,
    advice_source TEXT    NOT NULL,
    rules         TEXT    NOT NULL   -- JSON
)
"""
_COLUMNS = (
    "t", "shoe", "round", "hand", "situation", "cards", "dealer_up", "unseen", "evs", "best", "chosen",
    "ev_loss", "chosen_from", "true_count", "from_split", "hands_in_play", "advice_source", "rules",
)  # fmt: skip
_INSERT = f"INSERT INTO decisions ({', '.join(_COLUMNS)}) VALUES ({', '.join(':' + c for c in _COLUMNS)})"
_ROUND = "WHERE t = :t AND shoe = :shoe AND round = :round"

#: All decisions, or those with the numbers in this JSON list.
_AMONG = "(:ids IS NULL OR id IN (SELECT value FROM json_each(:ids)))"

type _Row = dict[str, Any]


# -- What the log can tell --


@dataclass(frozen=True, slots=True)
class Tally:
    """How a group of decisions turned out, in expected value."""

    decisions: int = 0
    #: How many of them were the best move, or one exactly as good.
    best: int = 0
    #: EV given up, in bets.
    ev_lost: float = 0.0

    @property
    def best_share(self) -> float:
        return self.best / self.decisions if self.decisions else 0.0

    @property
    def ev_lost_per_decision(self) -> float:
        return self.ev_lost / self.decisions if self.decisions else 0.0


@dataclass(frozen=True, slots=True)
class DecisionSummary(Tally):
    """All decisions together, and separately those the user reported and those worked out from the cards."""

    reported: Tally = field(default_factory=Tally)
    inferred: Tally = field(default_factory=Tally)


def summarise(db: sqlite3.Connection, ids: str | None = None) -> DecisionSummary:
    groups = {
        chosen_from: Tally(decisions, best, ev_lost)
        for chosen_from, decisions, best, ev_lost in db.execute(
            f"SELECT chosen_from, COUNT(*), SUM(ev_loss <= :nothing), SUM(ev_loss) FROM decisions WHERE {_AMONG}"
            " GROUP BY 1",
            {"nothing": NOTHING, "ids": ids},
        )
    }
    both = groups.values()
    return DecisionSummary(
        decisions=sum(t.decisions for t in both),
        best=sum(t.best for t in both),
        ev_lost=sum(t.ev_lost for t in both),
        reported=groups.get("reported", Tally()),
        inferred=groups.get("inferred", Tally()),
    )


def worst(db: sqlite3.Connection, n: int, ids: str | None = None) -> list[DecisionRecord]:
    """The ``n`` most expensive single decisions."""
    found = db.execute(
        f"SELECT {', '.join(_COLUMNS)} FROM decisions WHERE ev_loss > :nothing AND {_AMONG}"
        " ORDER BY ev_loss DESC, id LIMIT :n",
        {"nothing": NOTHING, "ids": ids, "n": n},
    )
    return [_to_record(dict(zip(_COLUMNS, row, strict=True))) for row in found]


def leaks(db: sqlite3.Connection, n: int, ids: str | None = None) -> list[Habit]:
    """The ``n`` situations that have cost most in total: habits, not single slips."""
    found = db.execute(
        # With a single MAX in the query, SQLite takes the plain columns from the row that has the maximum.
        f"SELECT COUNT(*), SUM(ev_loss) AS total, MAX(ev_loss), {', '.join(_COLUMNS)} FROM decisions"
        f" WHERE ev_loss > :nothing AND {_AMONG} GROUP BY situation, dealer_up, chosen, best"
        " ORDER BY total DESC, situation, dealer_up LIMIT :n",
        {"nothing": NOTHING, "ids": ids, "n": n},
    )
    habits = []
    for times, ev_lost, _, *row in found:
        known = dict(zip(_COLUMNS, row, strict=True))
        example = _to_record(known)
        habits.append(
            Habit(
                known["situation"], example.dealer_up, example.chosen, example.best, times, ev_lost, example
            )
        )
    return habits


def review(db: sqlite3.Connection, n: int, ids: str | None = None) -> Review:
    summary = summarise(db, ids)
    return Review(
        decisions=summary.decisions,
        best=summary.best,
        ev_lost=summary.ev_lost,
        habits=tuple(leaks(db, n, ids)),
        worst=tuple(worst(db, n, ids)),
    )


def write_csv(db: sqlite3.Connection, path: Path) -> None:
    """Every decision as one line of a spreadsheet. The file appears only once it is complete."""
    path = Path(path)
    plain = [c for c in _COLUMNS if c not in ("t", "evs")]
    unfinished = path.with_name(path.name + ".tmp")
    try:
        with open(unfinished, "w", newline="", encoding="utf-8") as f:
            table = csv.writer(f)
            table.writerow(["time", *plain, *(f"ev_{action}" for action in Action)])
            for row in db.execute(f"SELECT {', '.join(_COLUMNS)} FROM decisions ORDER BY id"):
                known = dict(zip(_COLUMNS, row, strict=True))
                when = datetime.fromtimestamp(known["t"]).astimezone().isoformat(timespec="seconds")
                evs = json.loads(known["evs"])
                table.writerow([when, *(known[c] for c in plain), *(evs.get(a, "") for a in Action)])
        os.replace(unfinished, path)
    finally:
        unfinished.unlink(missing_ok=True)


# -- Writing --


class DecisionLog:
    """Record decisions from any thread without ever waiting; ask for the results when needed.

    The questions (``summary``, ``worst``, ``leaks``, ``review``, ``export_csv``) are answered after everything recorded
    before them has been written, so they do wait for the disk: do not ask from the window's thread.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        #: Decisions that could not be written so far, although it was tried: how many, and what they cost.
        self.waiting: tuple[int, float] = (0, 0.0)
        self._inbox: queue.SimpleQueue[_Row | _Forget | _Question | _Close] = queue.SimpleQueue()
        self._closed = False
        self._gate = threading.Lock()  # nothing may enter the inbox after the _Close
        self._file = _LogFile(self.path)  # opened and used by the log's own thread alone
        # A daemon, so that forgetting to close the log cannot keep the app from quitting.
        self._thread = threading.Thread(target=self._work, name="decision-log", daemon=True)
        self._thread.start()

    def record(self, decision: DecisionRecord) -> None:
        """Queue one decision. Returns at once. Refuses (TypeError, ValueError) what is not a decision."""
        self._send(_to_row(decision))

    def forget(self, t: float, shoe: int, round: int) -> None:
        """Take out the decisions of a round that were recorded with the time ``t``, because the round has turned out
        otherwise. Returns at once. ``record`` what takes their place afterwards.
        """
        self._send(_Forget(t, shoe, round))

    def summary(self) -> DecisionSummary:
        return self._ask(summarise)

    def worst(self, n: int = 10) -> list[DecisionRecord]:
        return self._ask(lambda db: worst(db, n))

    def leaks(self, n: int = 10) -> list[Habit]:
        return self._ask(lambda db: leaks(db, n))

    def review(self, n: int = 5, *, mine: bool = False) -> Review:
        """The totals, and the ``n`` costliest habits and single decisions. ``mine``: only of what was recorded here,
        not before or by another copy of the app."""
        return self._ask(lambda db: review(db, n, json.dumps(sorted(self._file.mine)) if mine else None))

    def export_csv(self, path: Path) -> None:
        self._ask(lambda db: write_csv(db, path))

    def close(self) -> None:
        """Write everything that is queued, then let go of the file."""
        with self._gate:
            if not self._closed:
                self._closed = True
                self._inbox.put(_Close())
        self._thread.join()

    def _send(self, message: _Row | _Forget | _Question) -> None:
        with self._gate:
            if self._closed:
                raise ValueError("the decision log is closed")
            self._inbox.put(message)

    def _ask[T](self, work: Callable[[sqlite3.Connection], T]) -> T:
        question = _Question(work)
        self._send(question)
        return question.answer.result()

    # .. from here on: the log's own thread ..

    def _work(self) -> None:
        file = self._file
        unsaved: list[_Row] = []
        gone: list[_Forget] = []  # still to be taken out of the file
        in_trouble = False
        give_up_at = math.inf
        while time.monotonic() < give_up_at:
            messages = self._next_messages(timeout=RETRY_S if unsaved or gone else None)
            for message in messages:
                if isinstance(message, dict):
                    unsaved.append(message)
                elif isinstance(message, _Forget):
                    unsaved = [row for row in unsaved if not message.covers(row)]
                    gone.append(message)
            if any(isinstance(m, _Close) for m in messages):
                # Whatever has kept it from writing for a while will not be over in a few seconds.
                give_up_at = time.monotonic() + (RETRY_S if in_trouble else CLOSE_PATIENCE_S)
            if unsaved or gone:
                try:
                    if gone:
                        file.delete(gone)
                        gone = []
                    if unsaved:
                        file.save(unsaved)
                    unsaved = []
                    in_trouble = False
                except Exception as problem:  # whatever it is: others wait for this thread's answers
                    if not in_trouble:
                        log.warning(
                            "Cannot write to %s (%s); trying again until it works", self.path, problem
                        )
                    in_trouble = True
                self.waiting = len(unsaved), math.fsum(row["ev_loss"] for row in unsaved)
            for message in messages:
                if isinstance(message, _Question):
                    message.reply(file)
            if give_up_at < math.inf and not unsaved and not gone:
                break
        file.close()
        if gone:
            log.warning("Could not take what has turned out otherwise out of %s", self.path)
        if unsaved:
            self._rescue(unsaved)

    def _next_messages(self, timeout: float | None) -> list[_Row | _Forget | _Question | _Close]:
        """Sleep until something arrives (or the timeout), then take all there is: one write for many."""
        messages = []
        try:
            messages.append(self._inbox.get(timeout=timeout))
            while True:
                messages.append(self._inbox.get_nowait())
        except queue.Empty:
            return messages

    def _rescue(self, unsaved: list[_Row]) -> None:
        """The app is closing and the log still cannot be written: use a file of its own."""
        n = f"{len(unsaved)} decision{'s' if len(unsaved) != 1 else ''}"
        elsewhere = _LogFile(_free_name(self.path, "unsaved"))
        try:
            elsewhere.save(unsaved)
            log.warning("Could not write %s to %s; saved them in %s instead", n, self.path, elsewhere.path)
        except Exception as problem:
            log.warning("Could not write %s to %s (%s); they are lost", n, self.path, problem)
        finally:
            elsewhere.close()


class _Close:
    """The last message."""


@dataclass(frozen=True, slots=True)
class _Forget:
    """Which decisions are to be taken out again."""

    t: float
    shoe: int
    round: int

    def covers(self, row: _Row) -> bool:
        return (row["t"], row["shoe"], row["round"]) == (self.t, self.shoe, self.round)


class _Question:
    """Something to look up in the file, and a place for the answer."""

    def __init__(self, work: Callable[[sqlite3.Connection], Any]) -> None:
        self.work = work
        self.answer: Future[Any] = Future()

    def reply(self, file: _LogFile) -> None:
        try:
            self.answer.set_result(file.run(self.work))
        except Exception as problem:  # whoever asked gets it, not this thread
            self.answer.set_exception(problem)


class _Unusable(Exception):
    """The file opens, but it is not a decision log this version can use."""


class _LogFile:
    """The SQLite file. Opened when needed, replaced when damaged. For one thread only."""

    def __init__(self, path: Path) -> None:
        self.path = path
        #: The numbers of the rows that were saved through this object and are still there.
        self.mine: set[int] = set()
        self._db: sqlite3.Connection | None = None

    def save(self, rows: list[_Row]) -> None:
        """Write all rows or none."""
        self.mine |= self.run(lambda db: {db.execute(_INSERT, row).lastrowid for row in rows}, writing=True)

    def delete(self, gone: list[_Forget]) -> None:
        """SQLite gives the numbers of rows that are gone to new ones, which may be another program's."""

        def take_out(db: sqlite3.Connection) -> set[int]:
            numbers: set[int] = set()
            for round_ in map(asdict, gone):
                numbers.update(n for (n,) in db.execute(f"SELECT id FROM decisions {_ROUND}", round_))
                db.execute(f"DELETE FROM decisions {_ROUND}", round_)
            return numbers

        self.mine -= self.run(take_out, writing=True)

    def run[T](self, work: Callable[[sqlite3.Connection], T], *, writing: bool = False) -> T:
        try:
            return self._try(work, writing)
        except (sqlite3.DatabaseError, _Unusable) as problem:
            if not _is_damage(problem):
                raise
            aside = self._set_aside()
            log.warning("%s is unusable (%s); moved it to %s, starting a new one", self.path, problem, aside)
            return self._try(work, writing)

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def _try[T](self, work: Callable[[sqlite3.Connection], T], writing: bool) -> T:
        try:
            if self._db is None:
                self._open()
            assert self._db is not None
            self._db.execute("BEGIN IMMEDIATE" if writing else "BEGIN")
            result = work(self._db)
            self._db.execute("COMMIT")
            return result
        except BaseException:
            self.close()  # rolls back, and the next try starts from a clean slate
            raise

    def _open(self) -> None:
        db = self._db = sqlite3.connect(self.path, timeout=BUSY_S, autocommit=True)
        [(state,)] = db.execute("PRAGMA quick_check(1)")
        if state != "ok":
            raise _Unusable(state)
        [(version,)] = db.execute("PRAGMA user_version")
        if version == 0:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("BEGIN IMMEDIATE")
            # Ask again, now that nobody else can write: a second copy of the app may have been faster.
            [(version,)] = db.execute("PRAGMA user_version")
            if version == 0:
                db.execute(_SCHEMA)
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                version = SCHEMA_VERSION
            db.execute("COMMIT")
        if version != SCHEMA_VERSION:
            raise _Unusable(f"it has format {version}, this version of the app uses {SCHEMA_VERSION}")
        db.execute("PRAGMA synchronous = NORMAL")

    def _set_aside(self) -> Path:
        """Rename the file, together with the journal that belongs to it."""
        self.close()
        self.mine.clear()
        aside = _free_name(self.path, "damaged")
        for ending in ("-wal", "-shm", ""):
            old = self.path.with_name(self.path.name + ending)
            if old.exists():
                os.replace(old, aside.with_name(aside.name + ending))
        return aside


def _is_damage(problem: Exception) -> bool:
    if isinstance(problem, _Unusable):
        return True
    code = getattr(problem, "sqlite_errorcode", 0) & 0xFF  # the low byte is the kind of error
    return code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)


def _free_name(path: Path, why: str) -> Path:
    """An unused name next to ``path``, such as decisions.damaged-20261224-101530.sqlite."""
    stamp = f"{path.stem}.{why}-{datetime.now():%Y%m%d-%H%M%S}"
    name, n = path.with_name(f"{stamp}{path.suffix}"), 2
    while name.exists():
        name, n = path.with_name(f"{stamp}-{n}{path.suffix}"), n + 1
    return name


# -- Decisions as rows --


def _to_row(d: DecisionRecord) -> _Row:
    """Check a decision and turn it into plain values, here and now, where a mistake can still be traced."""
    if not isinstance(d, DecisionRecord):
        raise TypeError(f"only a DecisionRecord can be logged, not {type(d).__name__}")
    evs = {str(Action(action)): _finite("EV", ev) for action, ev in d.evs.items()}
    if d.ev_loss < 0:
        raise ValueError(f"an EV loss cannot be negative, got {d.ev_loss}")
    if d.chosen_from not in ("reported", "inferred"):
        raise ValueError(f"a decision is 'reported' or 'inferred', not {d.chosen_from!r}")
    cards = tuple(int(c) for c in d.cards)
    return {
        "t": _finite("time", d.t),
        "shoe": int(d.shoe),
        "round": int(d.round),
        "hand": int(d.hand),
        "situation": "insurance" if Action.INSURANCE in d.evs else describe_hand(cards),
        "cards": _join(cards),
        "dealer_up": int(d.dealer_up),
        "unseen": _join(d.unseen),
        "evs": json.dumps(evs),
        "best": str(Action(d.best)),
        "chosen": str(Action(d.chosen)),
        "ev_loss": _finite("EV loss", d.ev_loss),
        "chosen_from": d.chosen_from,
        "true_count": _finite("true count", d.true_count),
        "from_split": int(d.from_split),
        "hands_in_play": int(d.hands_in_play),
        "advice_source": str(d.advice_source),
        "rules": json.dumps(dict(d.rules)),
    }


def _to_record(row: Mapping[str, Any]) -> DecisionRecord:
    return DecisionRecord(
        t=row["t"],
        shoe=row["shoe"],
        round=row["round"],
        hand=row["hand"],
        cards=_split(row["cards"]),
        dealer_up=row["dealer_up"],
        unseen=_split(row["unseen"]),  # type: ignore[arg-type]
        evs={Action(action): ev for action, ev in json.loads(row["evs"]).items()},
        best=Action(row["best"]),
        chosen=Action(row["chosen"]),
        ev_loss=row["ev_loss"],
        chosen_from=row["chosen_from"],
        true_count=row["true_count"],
        from_split=bool(row["from_split"]),
        hands_in_play=row["hands_in_play"],
        advice_source=row["advice_source"],
        rules=json.loads(row["rules"]),
    )


def _finite(what: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"the {what} must be a finite number, got {value}")
    return float(value)


def _join(values: tuple[int, ...]) -> str:
    return ",".join(str(int(v)) for v in values)


def _split(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.split(","))
