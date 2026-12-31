"""Answers from the maths engine, without waiting for them.

``Brain`` remembers what it was asked. A question it cannot answer yet is passed on to a worker process; the
caller gets None and asks again when ``news`` says that something has come in. An answer is always looked up
by the exact hand and cards it was worked out for, so a late one can never be shown for another hand.

If a process fails, that says nothing about the hand. So the question is asked again as soon as the process has
answered another one.

There are two processes. One deals with hands, where every millisecond counts. The other works out the edge on
the next round, which takes a hundred times as long and must not get in the way.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..interfaces import Advice, Counts, EdgeEstimate, HandQuery, Rules, StrategyEngine
from .workers import Question, Refusal, Worker

log = logging.getLogger(__name__)

#: So many answers are remembered. A shoe has a few hundred cards, and each asks a few questions.
_MEMORY = 3000


@dataclass(frozen=True, slots=True)
class WarmUp:
    """Load everything, and on the very first start compile it."""

    rules: Rules
    #: As in ``AboutHand``.
    models: Path | None = None

    def answer(self) -> bool:
        from .. import engine
        from ..engine.strategy import basic_strategy

        engine.warm_up(self.rules)
        basic_strategy(self.rules)
        if self.models is not None:
            _challenger(self.models, self.rules)
        return True


@dataclass(frozen=True, slots=True)
class AboutHand:
    """What is every move worth?"""

    query: HandQuery
    rules: Rules
    #: Where a trained challenger may lie. It is only asked if it has passed its test for these rules. None: ask
    #: the maths engine in any case.
    models: Path | None = None

    def answer(self) -> Advice:
        from .. import engine
        from ..engine.strategy import basic_strategy

        advisor = _challenger(self.models, self.rules) if self.models is not None else None
        advice = (advisor or engine).advise(self.query, self.rules)
        return replace(advice, basic=basic_strategy(self.rules).choose(self.query))


@dataclass(frozen=True, slots=True)
class AboutNextRound:
    """Who has the edge if a round is dealt from these cards?"""

    unseen: Counts
    rules: Rules

    def answer(self) -> EdgeEstimate:
        from .. import engine

        return engine.next_round_edge(self.unseen, self.rules)


@lru_cache(maxsize=8)
def _challenger(models: Path, rules: Rules) -> StrategyEngine | None:
    """Looked up once per process and set of rules. A new verdict counts from the next start of the app.

    The challenger is an extra. If anything about it cannot be loaded, the maths engine advises.
    """
    try:
        from ..learning import load_advisor

        return load_advisor(models, rules)
    except Exception:
        log.warning("Not using the challenger, because it cannot be loaded", exc_info=True)
        return None


class Brain(QObject):
    """Ask ``about_hand`` and ``about_next_round`` as often as you like."""

    #: Something that was asked for can be answered now.
    news = Signal()

    def __init__(self, models: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        #: Whether hands are answered at full speed. On the very first start that takes a few seconds.
        self.ready = False
        self._models = models
        self._rules = Rules()
        self._began = 0.0
        self._known: dict[Question, object] = {}
        #: Answered by a failure, for the time being.
        self._failed: dict[Question, Refusal] = {}
        self._hands = Worker("advice", self)
        self._rounds = Worker("next round", self)
        self._hands.answered.connect(self._hands_awake)
        for worker in (self._hands, self._rounds):
            worker.answered.connect(self._learn)

    def start(self, rules: Rules) -> None:
        self._began = time.monotonic()
        self.use_rules(rules)
        self._hands.ask(WarmUp(rules, self._models))
        self._rounds.ask(WarmUp(rules))

    def use_rules(self, rules: Rules) -> None:
        self._rules = rules

    def close(self) -> None:
        for worker in (self._hands, self._rounds):
            worker.close()

    # .. questions ..

    def about_hand(self, query: HandQuery) -> Advice | Refusal | None:
        """The advice for the panel. None: not known yet, but being worked out."""
        return self._look_up(AboutHand(query, self._rules, self._models), self._hands.ask)

    def cost_of_moves(self, query: HandQuery) -> Advice | Refusal | None:
        """The same from the maths engine, whoever advises. Decisions are always judged by its exact numbers."""
        advice = self.about_hand(query)
        if isinstance(advice, Advice) and advice.source != "engine":
            return self._look_up(AboutHand(query, self._rules), self._hands.ask)
        return advice

    def about_next_round(self, unseen: Counts) -> EdgeEstimate | Refusal | None:
        """Only the latest question is pursued: with every card the last one is out of date."""
        return self._look_up(AboutNextRound(unseen, self._rules), self._rounds.ask_instead)

    def _look_up(self, question: Question, ask: Callable[[Question], None]) -> Any:
        if question in self._failed:
            return self._failed[question]
        if question not in self._known:
            ask(question)
        return self._known.get(question)

    def _hands_awake(self) -> None:
        if not self.ready:
            self.ready = True
            log.info("The maths is ready after %.1f seconds", time.monotonic() - self._began)

    def _learn(self, question: Question, answer: object) -> None:
        if isinstance(answer, Refusal) and answer.passing:
            self._failed[question] = answer
        else:
            # That process works again, so whatever it failed at can be asked once more.
            kind = AboutNextRound if isinstance(question, AboutNextRound) else AboutHand
            self._failed = {q: why for q, why in self._failed.items() if not isinstance(q, kind)}
        if not isinstance(question, WarmUp) and question not in self._failed:
            self._known[question] = answer
            if len(self._known) > _MEMORY:
                del self._known[next(iter(self._known))]
        self.news.emit()
