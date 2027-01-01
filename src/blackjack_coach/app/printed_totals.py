"""The totals that the table prints beside its hands, compared with the cards that were counted.

What the total of a hand can settle by itself the screen's tracker has settled already. Here are the hands for which it
still does not fit: a card was missed, misread or counted twice, and the user can put that right with one click.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..interfaces import LABEL_TO_VALUE, AddCard, CardView, CorrectCard, HandTotal, TotalQuestion, Zone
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


class PrintedTotals:
    def __init__(self) -> None:
        self._said: dict[int, HandTotal] = {}  # by the first card of the hand
        self._left: set[int] = set()

    def note(self, said: HandTotal) -> None:
        """The table prints this beside a hand now."""
        if said.cards:
            self._said.pop(said.cards[0], None)
            self._said[said.cards[0]] = said
        while len(self._said) > _KEPT:
            del self._said[next(iter(self._said))]

    def leave(self, card_id: int) -> None:
        """The cards of the hand with this one are right, whatever the table prints."""
        self._left.add(card_id)

    def in_question(self, hands: Sequence[Lying]) -> list[tuple[Lying, TotalQuestion]]:
        """The hands whose total does not fit, in the order of ``hands``."""
        where = {card.view.card_id: n for n, hand in enumerate(hands) for card in hand.cards}
        found = []
        for said in self._said.values():
            places = {where[i] for i in said.cards if i in where}  # others are no cards, as the user says
            if len(places) == 1 and (question := self._compare(hands[n := places.pop()], said)):
                found.append((n, question))
        return [(hands[n], question) for n, question in sorted(found, key=lambda pair: pair[0])]

    def _compare(self, hand: Lying, said: HandTotal) -> TotalQuestion | None:
        numbers = numbers_in(said.total)
        named = set(said.cards)
        typed = [card for card in hand.cards if card.view.typed and card.view.card_id not in named]
        cards = [card for card in hand.cards if card.view.card_id in named]
        if numbers is None or self._left.intersection(card.view.card_id for card in hand.cards):
            return None
        if hand.zone is Zone.OTHER:
            # Nobody knows to which of their hands a typed card belongs.
            if any(fits(numbers, [*_values(cards), *_values([one])]) for one in typed):
                return None
        elif len(cards) + len(typed) < len(hand.cards):
            return None  # there is another card by now
        else:
            cards = list(hand.cards)
        if any(card.view.unsure for card in cards):
            return None  # the user is asked about that one
        certain = {n: card.view.label for n, card in enumerate(cards) if card.certain}
        verdict = judge(numbers, [card.chances for card in cards], certain)
        if verdict.fits:
            return None
        fix: AddCard | CorrectCard | None = None
        match verdict.best:
            case Missed(label=label):
                fix = AddCard(LABEL_TO_VALUE[label], hand.zone, hand.hand, hand.round)
            case Misread(card=n, label=label):
                fix = CorrectCard(cards[n].view.card_id, label)
            case Surplus(card=n):
                fix = CorrectCard(cards[n].view.card_id, None)
        views = tuple(card.view for card in cards)
        return TotalQuestion(hand.zone, views, said.total, fix, hand.round is not None)


def _values(cards: Iterable[Counted]) -> list[int]:
    return [LABEL_TO_VALUE[card.view.label] for card in cards]
