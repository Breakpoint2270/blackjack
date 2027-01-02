"""The totals that the table prints beside its hands, compared with the cards that were counted.

What the total of a hand can settle by itself the screen's tracker has settled already. Here are the hands for which it
still does not fit: a card was missed, misread or counted twice, and the user can put that right with one click.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from ..interfaces import (
    LABEL_TO_VALUE,
    AddCard,
    CardView,
    CorrectCard,
    HandTotal,
    TotalQuestion,
    Zone,
    value_label,
)
from ..totals import Misread, Missed, Surplus, fits, judge, numbers_in

#: So many hands are remembered. There are fewer in two rounds.
_KEPT = 30


@dataclass(frozen=True, slots=True)
class Counted:
    """A card as it was counted."""

    view: CardView
    #: How likely each label is, for the one who read it.
    chances: Mapping[str, float]
    #: The user has named it or typed it in.
    certain: bool


@dataclass(frozen=True, slots=True)
class Lying:
    """A hand as it was counted. Those of all other players are one."""

    zone: Zone
    cards: tuple[Counted, ...]
    hand: int | None = None  # which one of mine
    round: int | None = None  # None: the present one


@dataclass(frozen=True, slots=True)
class _Said:
    total: HandTotal
    #: The cards that the user had typed in by then. Others, which came later, may not be in it.
    typed: frozenset[int]
    #: An earlier total of this hand has told that this card was missed, and the user has not added any since then.
    missed: str | None = None


class PrintedTotals:
    def __init__(self) -> None:
        self._said: dict[int, _Said] = {}  # by the first card of the hand
        #: What cards are that have made a total.
        self._agreed: dict[int, str] = {}

    def note(self, said: HandTotal, hands: Sequence[Lying]) -> None:
        """The table prints this beside a hand now. ``hands``: those that lie there."""
        if said.cards:
            before = self._said.pop(said.cards[0], None)
            now = _Said(said, frozenset(c.view.card_id for hand in hands for c in hand.cards if c.view.typed))
            for hand in hands:
                if any(c.view.card_id == said.cards[0] for c in hand.cards):
                    added = {c.view.card_id for c in hand.cards if c.view.typed}
                    if before is not None and added <= before.typed:
                        now = replace(now, missed=before.missed)
                    question = self._compare(hand, now)
                    fix = question.fix if question is not None else None
                    now = replace(now, missed=value_label(fix.value) if isinstance(fix, AddCard) else None)
            self._said[said.cards[0]] = now
        while len(self._said) > _KEPT:
            del self._said[next(iter(self._said))]

        known = {c.view.card_id: c.view.label for hand in hands for c in hand.cards}
        self._agreed = {i: label for i, label in self._agreed.items() if i in known}
        made_by = [i for i in said.cards if i in known]
        # Those of the same hand that the user has typed in may be in it, too. Nobody knows to which hand of the other
        # players one belongs.
        typed = [
            c.view.card_id
            for hand in hands
            if hand.zone is not Zone.OTHER and any(c.view.card_id in made_by for c in hand.cards)
            for c in hand.cards
            if c.view.typed
        ]
        numbers = numbers_in(said.total)
        for more in range(len(typed) + 1):
            makes = [*made_by, *typed[:more]]
            if numbers and fits(numbers, [LABEL_TO_VALUE[known[i]] for i in makes]):
                self._agreed.update((i, known[i]) for i in makes)
                break

    def in_question(
        self, hands: Sequence[Lying], left: Container[int] = ()
    ) -> list[tuple[Lying, TotalQuestion]]:
        """The hands whose total does not fit, in the order of ``hands``. ``left``: the user has said of these cards
        that they are right, whatever the table prints."""
        where = {card.view.card_id: n for n, hand in enumerate(hands) for card in hand.cards}
        found = []
        for said in self._said.values():
            places = {
                where[i] for i in said.total.cards if i in where
            }  # others are no cards, as the user says
            if len(places) == 1:
                hand = hands[n := places.pop()]
                if any(card.view.card_id in left for card in hand.cards):
                    continue
                if question := self._compare(hand, said):
                    found.append((n, question))
        return [(hands[n], question) for n, question in sorted(found, key=lambda pair: pair[0])]

    def _compare(self, hand: Lying, said: _Said) -> TotalQuestion | None:
        numbers = numbers_in(said.total.total)
        named = set(said.total.cards)
        typed = [card for card in hand.cards if card.view.typed and card.view.card_id not in named]
        cards = [card for card in hand.cards if card.view.card_id in named]
        if numbers is None:
            return None
        if hand.zone is Zone.OTHER:
            # Nobody knows to which of their hands a typed card belongs.
            if any(fits(numbers, [*_values(cards), *_values([one])]) for one in typed):
                return None
        elif len(cards) + len(typed) < len(hand.cards):
            return None  # there is another card by now
        else:
            later = [card for card in typed if card.view.card_id not in said.typed]
            cards = [card for card in hand.cards if card not in later]
            for card in later:  # the table may not have counted this one yet
                if fits(numbers, _values(cards)):
                    return None
                cards.append(card)
        if any(card.view.unsure for card in cards):
            return None  # the user is asked about that one
        chances = [card.chances for card in cards]
        certain = {n: card.view.label for n, card in enumerate(cards) if card.certain}
        before = {
            n: card.view.label
            for n, card in enumerate(cards)
            if self._agreed.get(card.view.card_id) == card.view.label
        }
        by_hand = {n for n, card in enumerate(cards) if card.view.typed}
        verdict = judge(numbers, chances, before | certain, by_hand - before.keys())
        if not verdict.fits and verdict.best is None:  # then the total before may have been read wrong
            verdict = judge(numbers, chances, certain, by_hand)
        if verdict.fits:
            return None
        best = verdict.best
        if said.missed is not None and fits(numbers, [*_values(cards), LABEL_TO_VALUE[said.missed]]):
            best = Missed(said.missed)
        fix: AddCard | CorrectCard | None = None
        match best:
            case Missed(label=label):
                fix = AddCard(LABEL_TO_VALUE[label], hand.zone, hand.hand, hand.round)
            case Misread(card=n, label=label):
                fix = CorrectCard(cards[n].view.card_id, label)
            case Surplus(card=n):
                fix = CorrectCard(cards[n].view.card_id, None)
        views = tuple(card.view for card in cards)
        return TotalQuestion(hand.zone, views, said.total.total, fix, hand.round is not None)


def _values(cards: Iterable[Counted]) -> list[int]:
    return [LABEL_TO_VALUE[card.view.label] for card in cards]
