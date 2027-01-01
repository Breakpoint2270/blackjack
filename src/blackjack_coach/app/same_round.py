"""Is what lies on the table the round that is known already?

When watching begins, cards may lie there that were counted before: typed in, or seen before the table was chosen
again. They must not count twice. But they can look a little different now. One was mistyped, or misread then or now. One
is covered by the mouse pointer. Mine were taken for those of another player, because the chosen
part of the table was too small. And while nobody looked, new cards may have been dealt, or a whole new round.

So the cards are compared one by one, and how well they fit is weighed against what chance would do.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import product

from ..interfaces import LABEL_TO_VALUE, Zone

#: If it is the same round, a known card is there again so often, or not.
_FOUND, _NOT_FOUND = 0.95, 0.05
#: So often the parts of the table were marked, or cards typed, in such a way that they say nothing about whose card
#: it is.
_WRONG_PLACES = 0.1
#: How often the round has not changed while nobody looked: usually; if the user said that it was over; if there was
#: nothing at first, because the table was cleared or not in sight yet; and if its cards had been seen to go.
NOT_CHANGED, SAID_TO_BE_OVER, NOTHING_AT_FIRST, SEEN_TO_END = 0.9, 0.5, 0.5, 0.02
#: More certain than this, one way or the other, and the user need not be asked.
SURE = 0.9


@dataclass(frozen=True, slots=True)
class Counted:
    """A card of the known round."""

    id: int
    #: What it counts as. None: the user said that it is no card.
    label: str | None
    zone: Zone
    #: What the recogniser took it for. None: it was typed, so a ten may be any card worth ten.
    read_as: str | None = None
    #: The user has said so.
    certain: bool = False
    #: It was typed in while the screen was watched, so the screen may not be able to see it.
    unseen_by_screen: bool = False

    def fits(self, card: Shown) -> bool:
        if self.read_as is None:
            return self.label is not None and LABEL_TO_VALUE[self.label] == LABEL_TO_VALUE[card.label]
        return card.label in (self.label, self.read_as)

    @property
    def chance(self) -> float:
        """How likely any card fits by accident."""
        if self.read_as is None:
            return 4 / 13 if self.label is not None and LABEL_TO_VALUE[self.label] == 10 else 1 / 13
        return len({self.label, self.read_as} - {None}) / 13


@dataclass(frozen=True, slots=True)
class Shown:
    """A card that lies on the table now."""

    id: int
    label: str
    zone: Zone


def pair_up(known: Sequence[Counted], shown: Sequence[Shown]) -> dict[int, Shown]:
    """Which of the cards on the table is which of the known ones, by the id of the known one.

    Both are in the order in which they lie in their hands.
    """
    left = list(shown)
    pairs: dict[int, Shown] = {}

    def match(cards: Iterable[Counted], fit: Callable[[Counted, Shown], bool]) -> None:
        for card in cards:
            partner = next((s for s in left if fit(card, s)), None) if card.id not in pairs else None
            if partner is not None:
                pairs[card.id] = partner
                left.remove(partner)

    cards = [card for card in known if card.label is not None]
    # A card is mostly read as before, even if that was wrong. If fewer are read as this now, it is those that the user
    # has put right that may be read rightly at last.
    for zone, label in dict.fromkeys((s.zone, s.label) for s in shown):
        now = [s for s in shown if (s.zone, s.label) == (zone, label)]
        before = [c for c in cards if (c.zone, c.read_as) == (zone, label)]
        likely = sorted(before, key=lambda c: c.label != label)[: len(now)]
        match((c for c in before if c in likely), lambda card, s, now=now: s in now)
    match(cards, lambda card, s: s.zone is card.zone and card.fits(s))
    # What the user has called no card is still none when it is read again.
    match(set(known) - set(cards), lambda card, s: s.zone is card.zone and card.fits(s))
    match(cards, lambda card, s: card.fits(s))
    # A king read as a queen, and then a slip of the finger.
    match(cards, lambda card, s: s.zone is card.zone and _value(card.label) == _value(s.label))
    # What is left over on both sides is the same card, mistyped or misread then or now. That a card is covered and at
    # the same time a new one has come is much rarer. Not so for a card that was typed in because the screen cannot
    # see it: a card of another value beside it is a new one.
    for zone in Zone:
        before = [
            (n, c)
            for n, c in enumerate(c for c in cards if c.zone is zone)
            if c.id not in pairs and not c.unseen_by_screen
        ]
        now = [(n, s) for n, s in enumerate(s for s in shown if s.zone is zone) if s in left]
        while before and now:
            one, other = min(product(before, now), key=lambda pair: abs(pair[0][0] - pair[1][0]))
            pairs[one[1].id] = other[1]
            before.remove(one)
            now.remove(other)
    return pairs


def how_sure(
    known: Sequence[Counted], shown: Sequence[Shown], pairs: dict[int, Shown], before: float
) -> float:
    """The probability that it is the same round, if that was ``before`` without looking at the cards."""
    sure = _by_the_cards(known, shown, pairs, before)
    # A card that was typed in because the screen cannot see it is no sign of another round if it is not there to be
    # seen. But whether that is why it is missing is for the user to say.
    hidden = {c.id for c in known if c.unseen_by_screen and not (c.id in pairs and c.fits(pairs[c.id]))}
    found = any(c.read_as is not None and c.id in pairs and c.fits(pairs[c.id]) for c in known)
    unsettled = sure < 0.5 and hidden and found
    if unsettled and _by_the_cards([c for c in known if c.id not in hidden], shown, pairs, before) >= SURE:
        return 0.5
    return sure


def _by_the_cards(
    known: Sequence[Counted], shown: Sequence[Shown], pairs: dict[int, Shown], before: float
) -> float:

    def weight(anywhere: bool) -> float:
        """How much better the same round explains the cards than another one does."""
        ratio = 1.0
        for card in known:
            if card.label is None:
                continue
            there = sum(anywhere or s.zone is card.zone for s in shown)
            by_accident = 1 - (1 - card.chance) ** there
            partner = pairs.get(card.id)
            if partner is not None and card.fits(partner) and (anywhere or partner.zone is card.zone):
                ratio *= _FOUND / by_accident
            else:
                ratio *= _NOT_FOUND / (1 - by_accident)
        return ratio

    odds = (1 - _WRONG_PLACES) * weight(anywhere=False) + _WRONG_PLACES * weight(anywhere=True)
    odds *= before / (1 - before)
    return odds / (1 + odds)


def _value(label: str | None) -> int:
    return LABEL_TO_VALUE[label] if label is not None else 0
