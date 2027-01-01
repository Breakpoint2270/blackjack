"""Test me: what the user would do with a hand, said before they have seen the best move.

An answer belongs to the cards it was given for. A new card is a new question, and the same cards are not asked about
twice. An answer is judged by what was known of the shoe when it was given, here as well as in the log: cards that
somebody else gets afterwards make nobody's answer wrong.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import NamedTuple

from ..interfaces import Action, Advice, Guess, HandQuery, Rules, legal_actions
from .session import Draft


class Question(NamedTuple):
    """One of my hands, as long as no card is added to it."""

    shoe: int
    round: int
    hand: int
    cards: tuple[int, ...]  # by value, in no order
    dealer_up: int
    from_split: bool


def question(
    shoe: int, round_: int, hand: int, cards: Sequence[int], dealer_up: int, from_split: bool
) -> Question:
    return Question(shoe, round_, hand, tuple(sorted(cards)), dealer_up, from_split)


class Quiz:
    """All answers since the app was started."""

    def __init__(self) -> None:
        self._answers: dict[Question, tuple[HandQuery, Action]] = {}
        self._guesses: dict[Question, Guess] = {}

    def answer(self, asked: Question, query: HandQuery, action: Action, rules: Rules) -> None:
        """Only the first answer counts, and only where there is something to choose from."""
        moves = legal_actions(query, rules)
        if action in moves and len(moves) > 1:
            self._answers.setdefault(asked, (query, action))

    def judge(self, advice: Callable[[HandQuery], Advice | None]) -> None:
        """Hold the answers against the best moves, as far as these are known."""
        for asked, (query, action) in self._answers.items():
            if asked not in self._guesses and (found := advice(query)) is not None:
                cost = max(0.0, found.evs[found.best] - found.evs[action])
                self._guesses[asked] = Guess(action, found.best, cost)

    def is_answered(self, asked: Question) -> bool:
        return asked in self._answers

    def guess(self, asked: Question) -> Guess | None:
        return self._guesses.get(asked)

    @property
    def score(self) -> tuple[int, int]:
        """How many answers were right, and how many there were."""
        return sum(guess.right for guess in self._guesses.values()), len(self._guesses)

    def as_said(self, shoe: int, draft: Draft) -> Draft:
        """A decision for the log. Where the user has said what they would do, that is what they decided: what they did
        after the best move was on show says nothing about what they know."""
        if draft.insurance:
            return draft
        q = draft.query
        said = self._answers.get(question(shoe, draft.round, draft.hand, q.cards, q.dealer_up, q.from_split))
        if said is None:
            return draft
        query, action = said
        return replace(draft, query=query, chosen=action, reported=True, settled=True)
