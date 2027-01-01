"""Finds out where a table prints the totals of its hands, and reads them there.

Every table prints them somewhere else: above the cards or below them, on a dark badge or on the bare cloth, and next
to other numbers such as bets. Nobody has to say where. A number beside a hand that has been right several times, for
hands that made different totals, is no accident. From then on the number at this place is what the table says about a
hand, also when it does not agree with the cards.

A place is known by how far it is above or below the cards of its hand, measured in heights of a card, because hands
move and grow. My hands, the dealer's and those of the other players are looked at separately.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..interfaces import HandTotal, Rect, Zone
from ..totals import fits, numbers_in
from .numbers import Number, read_numbers
from .tracker import HandThere

#: A hand is looked at when nothing about it has changed for so many seconds, and what is printed there counts when it
#: has been the same for so long. If it does not fit the cards it has to be there longer, because some tables count up
#: a moment after the card has landed.
_AT_REST, _SAME, _LONGER = 0.4, 0.3, 0.9
#: If a number changes the next look comes after so many seconds. If nothing was found it does, too, and each time after
#: twice as many. There are no more looks than that.
_AGAIN, _LOOKS = 0.5, 5
#: A number has to be read so surely.
_SURE = 0.9
#: How far from its hand a total may be, and how far its place may vary up and down, in heights of a card.
_AROUND, _NEAR = 0.9, 0.08
#: The same print is between so many times as high and as low: a stroke between two numbers is higher than these.
_AS_HIGH = 1.45
#: What lies deeper in a card than this share of its height is printed on the card.
_INSIDE = 0.1
#: A place is trusted if the number there has been right for so many hands, with so many different totals, and for such
#: a share of the latest hands.
_HITS, _DIFFERENT, _SHARE, _LATEST = 4, 3, 0.75, 16
#: So many places are kept in mind for each kind of hand, most of which had a number only once. And of so many hands
#: it is known what was said about them.
_SPOTS, _KEPT = 40, 60
#: After so many hands without a right number this table seems to print none. Then one hand out of so many is looked at
#: once.
_IN_VAIN, _NOW_AND_THEN = 12, 4
#: A pixel that differs by more than this has changed.
_CHANGED = 40


@dataclass(slots=True)
class _Spot:
    """A place where a number has been found beside a hand."""

    #: From the upper edge of the hand or from the lower one.
    from_top: bool
    offset: float  # heights of a card
    size: float  # likewise
    #: Whether the number there was right, and what it was, for the latest hands by their cards.
    votes: dict[tuple[int, ...], tuple[bool, str]] = field(default_factory=dict)

    @property
    def hits(self) -> int:
        return sum(right for right, _ in self.votes.values())

    @property
    def trusted(self) -> bool:
        different = {text for right, text in self.votes.values() if right}
        return self.hits >= max(_HITS, _SHARE * len(self.votes)) and len(different) >= _DIFFERENT

    def vote(self, hand: tuple[int, ...], right: bool, text: str) -> None:
        if right or not self.votes.get(hand, (False,))[0]:  # what comes after the right one is something else
            self.votes[hand] = right, text
        while len(self.votes) > _LATEST:
            del self.votes[next(iter(self.votes))]

    def is_at(self, number: Number, hand: HandThere) -> bool:
        offset, size = _measures(number, hand, self.from_top)
        return abs(offset - self.offset) <= _NEAR and 1 / _AS_HIGH <= size / self.size <= _AS_HIGH


@dataclass(slots=True)
class _Look:
    """What was printed beside a hand when it was looked at last."""

    t: float
    numbers: list[Number]
    #: What the places of these numbers looked like.
    pictures: list[np.ndarray]
    looks: int
    #: There was a number where one was to be expected. If that is not known: one that fits.
    found: bool
    #: The total among these numbers, once they have been compared with the cards, and whether it fits.
    weighed: bool = False
    total: str = ""
    right: bool = False


class Totals:
    """What the table says its hands make. Gets every picture, and the hands that lie there."""

    def __init__(self, read: Callable[[np.ndarray], list[Number]] = read_numbers) -> None:
        self._read = read
        self.forget()

    def forget(self) -> None:
        """Another table may come now."""
        self._spots: dict[Zone, list[_Spot]] = {zone: [] for zone in Zone}
        self._looks: dict[tuple[int, ...], _Look] = {}
        #: So many hands have come since a number was right.
        self._in_vain = dict.fromkeys(Zone, 0)
        #: The total that was said last for a hand, and whether it fits.
        self._said: dict[tuple[int, ...], tuple[str, bool]] = {}

    def look(
        self, picture: np.ndarray, t: float, hands: Sequence[HandThere], covered: Sequence[Rect] = ()
    ) -> list[HandTotal]:
        """What the table says about these hands, if it has not been said before."""
        here = {hand.cards for hand in hands}
        self._looks = {cards: look for cards, look in self._looks.items() if cards in here}
        out = []
        may_read = True  # once in each picture, because it takes time
        for hand in hands:
            look = self._looks.get(hand.cards)
            total, right = self._said.get(hand.cards, ("", False))
            if right:
                continue  # what comes there later is something else, such as what the hand has won
            if t - hand.since < _AT_REST:
                self._looks.pop(hand.cards, None)  # it has moved
                continue
            if look is None and self._is_hopeless(hand):
                look = self._looks[hand.cards] = _Look(t, [], [], _LOOKS, False)
            elif may_read and (look is None or self._is_due(picture, t, hand, look)):
                may_read = False
                looks = look.looks + 1 if look is not None else 1
                look = self._looks[hand.cards] = self._look_at(picture, t, hand, hands, covered, looks)
            if look is None or t - look.t < _SAME:
                continue
            if not look.weighed:
                self._weigh(hand, look)
            if look.total not in ("", total) and (look.right or t - look.t >= _LONGER):
                self._say(hand, look)
                out.append(HandTotal(hand.cards, look.total))
        return out

    def _say(self, hand: HandThere, look: _Look) -> None:
        self._said[hand.cards] = look.total, look.right
        while len(self._said) > _KEPT:
            del self._said[next(iter(self._said))]

    def _is_hopeless(self, hand: HandThere) -> bool:
        """This table seems to print no totals, so a new hand is only looked at now and then."""
        if self._in_vain[hand.zone] < _IN_VAIN:
            return False
        self._in_vain[hand.zone] += 1
        return self._in_vain[hand.zone] % _NOW_AND_THEN != 0

    def _is_due(self, picture: np.ndarray, t: float, hand: HandThere, look: _Look) -> bool:
        """Is this the time to read what is printed beside a hand once more?"""
        if self._in_vain[hand.zone] >= _IN_VAIN:
            return False
        changed = bool(look.numbers) and not _looks_the_same(picture, look)
        wait = _AGAIN if changed else _AGAIN * 2 ** (look.looks - 1)
        return look.looks < _LOOKS and t - look.t >= wait and (changed or not look.found)

    def _look_at(
        self,
        picture: np.ndarray,
        t: float,
        hand: HandThere,
        hands: Sequence[HandThere],
        covered: Sequence[Rect],
        looks: int,
    ) -> _Look:
        """Reads the numbers beside a hand."""
        spot = self._trusted(hand.zone)
        part = _within(_surroundings(hand, spot), picture)
        numbers = []
        for found in self._read(picture[part.y : part.bottom, part.x : part.right]):
            box = Rect(found.box.x + part.x, found.box.y + part.y, found.box.w, found.box.h)
            number = Number(found.text, box, found.confidence)
            if (
                number.confidence >= _SURE
                and numbers_in(number.text) is not None
                and not any(_touch(box, window) for window in covered)
                and not any(_is_on_a_card(box, other) for other in hands)
                and min(hands, key=lambda h: _distance(box, h.place)) is hand
            ):
                numbers.append(number)
        expected = (_fits(n, hand) if spot is None else spot.is_at(n, hand) for n in numbers)
        return _Look(t, numbers, [_cut(picture, n.box).copy() for n in numbers], looks, any(expected))

    def _weigh(self, hand: HandThere, look: _Look) -> None:
        """Compares these numbers with the cards, and notes which places are right."""
        look.weighed = True
        if look.looks == 1:
            self._in_vain[hand.zone] += 1
        if any(_fits(n, hand) for n in look.numbers):
            self._in_vain[hand.zone] = 0
        trusted = self._trusted(hand.zone)
        there = [n for n in look.numbers if trusted is not None and trusted.is_at(n, hand)]
        right = {id(n): _fits(n, hand) for n in look.numbers}
        for from_top in (True, False):
            by_spot: dict[int, tuple[_Spot, list[Number]]] = {}
            for number in look.numbers:
                spot = self._spot_of(number, hand, from_top)
                by_spot.setdefault(id(spot), (spot, []))[1].append(number)
            for spot, some in by_spot.values():
                best = next((n for n in some if right[id(n)]), some[0])
                spot.vote(hand.cards, right[id(best)], best.text)
        # If there are two and one of them is right, that is the total. If none is, nobody knows which one it is.
        if len(there) > 1:
            there = [n for n in there if right[id(n)]]
        if there:
            look.total, look.right = there[0].text, right[id(there[0])]

    def _spot_of(self, number: Number, hand: HandThere, from_top: bool) -> _Spot:
        """The place where this number has been found, which may be a new one."""
        spots = self._spots[hand.zone]
        spot = next((s for s in spots if s.from_top is from_top and s.is_at(number, hand)), None)
        if spot is None:
            spot = _Spot(from_top, *_measures(number, hand, from_top))
        else:
            spots.remove(spot)
        spots.append(spot)  # the latest one comes last
        del spots[:-_SPOTS]
        return spot

    def _trusted(self, zone: Zone) -> _Spot | None:
        """Where the totals of these hands are printed."""
        known = [spot for spot in self._spots[zone] if spot.trusted]
        return max(known, key=lambda spot: spot.hits, default=None)


def _fits(number: Number, hand: HandThere) -> bool:
    return fits(numbers_in(number.text) or (), hand.values)


def _measures(number: Number, hand: HandThere, from_top: bool) -> tuple[float, float]:
    """How far the middle of a number is from this edge of the hand, and how high it is, in heights of a card."""
    edge = hand.place.y if from_top else hand.place.bottom
    return (number.box.y + number.box.h / 2 - edge) / hand.card_height, number.box.h / hand.card_height


def _surroundings(hand: HandThere, spot: _Spot | None) -> Rect:
    """Where the total of this hand can be: anywhere beside it, or only at a known height."""
    place, far = hand.place, round(_AROUND * hand.card_height)
    top, bottom = place.y - far, place.bottom + far
    if spot is not None:
        middle = (place.y if spot.from_top else place.bottom) + spot.offset * hand.card_height
        around = 1.6 * spot.size * hand.card_height + 6
        top, bottom = round(middle - around), round(middle + around)
    return Rect(place.x - far, top, place.w + 2 * far, bottom - top)


def _within(place: Rect, picture: np.ndarray) -> Rect:
    x, y = max(0, place.x), max(0, place.y)
    right, bottom = min(picture.shape[1], place.right), min(picture.shape[0], place.bottom)
    return Rect(x, y, max(0, right - x), max(0, bottom - y))


def _cut(picture: np.ndarray, place: Rect) -> np.ndarray:
    return picture[place.y : place.bottom, place.x : place.right]


def _looks_the_same(picture: np.ndarray, look: _Look) -> bool:
    """Are these numbers still there?"""
    return all(
        cv2.norm(_cut(picture, number.box), before, cv2.NORM_INF) <= _CHANGED
        for number, before in zip(look.numbers, look.pictures, strict=True)
    )


def _is_on_a_card(number: Rect, hand: HandThere) -> bool:
    """Is it printed on a card, such as its rank?"""
    if any(_touch(number, rank) for rank in hand.ranks):
        return True
    rim = _INSIDE * hand.card_height
    (x, y), place = number.center, hand.place
    return place.x < x < place.right and place.y + rim < y < place.bottom - rim


def _touch(a: Rect, b: Rect) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


def _distance(a: Rect, b: Rect) -> float:
    """The space between two places, and if there is none, a little by how far their middles are apart."""
    across = max(a.x - b.right, b.x - a.right, 0)
    down = max(a.y - b.bottom, b.y - a.bottom, 0)
    (ax, ay), (bx, by) = a.center, b.center
    return float(np.hypot(across, down) + 0.01 * np.hypot(ax - bx, ay - by))
