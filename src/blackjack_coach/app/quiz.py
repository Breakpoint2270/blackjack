"""Test me: what the user would do with a hand, said before they have seen the best move.

An answer belongs to the cards it was given for. A new card is a new question, and the same cards are not asked about
twice. An answer is judged by what was known of the shoe when it was given, here as well as in the log: cards that
somebody else gets afterwards make nobody's answer wrong.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Set
from dataclasses import replace
from typing import NamedTuple

from ..interfaces import Action, Advice, Guess, HandQuery, Rules, legal_actions
from .session import Draft


class Question(NamedTuple):
    """One of my hands, as long as no card is added to it or read anew."""

    cards: frozenset[tuple[int, int]]  # the number that each was counted under first, and its value
    dealer_up: int


def question(numbers: Iterable[int], values: Iterable[int], dealer_up: int) -> Question:
    return Question(frozenset(zip(numbers, values, strict=True)), dealer_up)


class Quiz:
    """All answers since the app was started."""

    def __init__(self) -> None:
        self._answers: dict[Question, tuple[HandQuery, Action]] = {}
        self._guesses: dict[Question, Guess] = {}

    def answer(self, asked: Question, query: HandQuery, action: Action, rules: Rules) -> bool:
        """Is this an answer? Only the first one is, and only where there is something to choose from."""
        moves = legal_actions(query, rules)
        if asked in self._answers or action not in moves or len(moves) < 2:
            return False
        self._answers[asked] = query, action
        return True

    def take_back(self, asked: Question) -> None:
        """That answer was not meant. It counts for nothing."""
        self._answers.pop(asked, None)
        self._guesses.pop(asked, None)

    def judge(self, advice: Callable[[HandQuery], Advice | None]) -> None:
        """Hold the answers against the best moves, as far as these are known."""
        for asked, (query, action) in self._answers.items():
            if asked not in self._guesses and (found := advice(query)) is not None:
                cost = max(0.0, found.evs[found.best] - found.evs[action])
                self._guesses[asked] = Guess(action, found.best, cost)

    def said(self, asked: Question) -> Action | None:
        """The answer, if there is one."""
        _, action = self._answers.get(asked, (None, None))
        return action

    def guess(self, asked: Question) -> Guess | None:
        return self._guesses.get(asked)

    def split(self, half: Question, halves: Set[tuple[int, int]]) -> Guess | None:
        """What was said about the pair that this single card comes from, as long as its other card is among the
        ``halves`` as well: the cards that wait for their second one."""
        for asked, guess in reversed(self._guesses.items()):
            if guess.chosen is Action.SPLIT and half.cards < asked.cards <= halves:
                return guess
        return None

    @property
    def score(self) -> tuple[int, int]:
        """How many answers were right, and how many there were."""
        return sum(guess.right for guess in self._guesses.values()), len(self._guesses)

    def as_said(self, draft: Draft) -> Draft:
        """A decision for the log. Where the user has said what they would do, that is what they decided: what they did
        after the best move was on show says nothing about what they know."""
        if draft.insurance:
            return draft
        said = self._answers.get(question(draft.numbers, draft.query.cards, draft.query.dealer_up))
        if said is None:
            return draft
        query, action = said
        return replace(draft, query=query, chosen=action, reported=True, settled=True)
