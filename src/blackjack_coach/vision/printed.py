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
#: If it was right for these cards until now, there is another card. Tables count that one while it flies in, and the
#: camera needs a moment to read it. And if it is what the hand made without its latest card, the table may be slow.
_ANOTHER, _BEHIND = 1.5, 2.5
#: If a number changes the next look comes after so many seconds. If nothing was found it does, too, and each time after
#: twice as many, but not more often than that.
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
#: a share of the latest hands. No other number beside a hand is right half the time. But if many cards are missed, the
#: total seems to be wrong as often as that, and that is when it is needed most.
_HITS, _DIFFERENT, _SHARE, _LATEST = 4, 3, 0.5, 16
#: So many places are kept in mind for each kind of hand, most of which had a number only once. And of so many hands
#: it is known what was said about them.
_SPOTS, _KEPT = 40, 60
#: After so many hands without a right number this table seems to print none. Then one hand out of so many is looked at
#: once.
_IN_VAIN, _NOW_AND_THEN = 12, 4
#: A pixel that differs by more than this has changed.
_CHANGED = 40
#: The space beside a number that is looked at as well, in heights of the number. A whole number has at least so much free
#: space on both sides, and hardly more on one than on the other.
_BESIDE, _FREE, _ASKEW = 1.0, 0.35, 0.18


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

    def is_trusted(self, hand: tuple[int, ...]) -> bool:
        """Is this where the totals are? That it is wrong for this hand does not count: then a card is wrong."""
        others = [right for cards, (right, _) in self.votes.items() if right or cards != hand]
        different = {text for right, text in self.votes.values() if right}
        return self.hits >= max(_HITS, _SHARE * len(others)) and len(different) >= _DIFFERENT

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
    #: What these numbers looked like, with the space beside them.
    pictures: list[np.ndarray]
    looks: int
    #: There was a number where one was to be expected. If that is not known: one that fits.
    found: bool
    #: The total that was there before, from when until when.
    before: tuple[str, float, float] = ("", 0.0, 0.0)
    #: The total among these numbers, once they have been compared with cards of these values, whether it fits, and from
    #: when until when it has been there. If there is none now, it is the one before.
    weighed: tuple[int, ...] | None = None
    total: str = ""
    right: bool = False
    since: float = 0.0
    until: float = 0.0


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
        #: For a card that has lain in a pair: both of its cards.
        self._pairs: dict[int, tuple[int, ...]] = {}
        #: When the dealer began to draw, if he has.
        self._over: float | None = None

    def look(
        self,
        picture: np.ndarray,
        t: float,
        hands: Sequence[HandThere],
        covered: Sequence[Rect] = (),
        *,
        playing: bool = True,
        busy: bool = False,
    ) -> list[HandTotal]:
        """What the table says about these hands, if it has not been said before.

        ``playing``: the dealer has not drawn yet, so the others can still get cards. ``busy``: nothing is read now.
        """
        if playing:
            self._over = None
        elif self._over is None:
            self._over = t
        for hand in hands:
            if len(hand.cards) == 2 and hand.values[0] == hand.values[1]:
                self._pairs |= dict.fromkeys(hand.cards, hand.cards)
        while len(self._pairs) > _KEPT:
            del self._pairs[next(iter(self._pairs))]
        here = {hand.cards for hand in hands}
        self._looks = {cards: look for cards, look in self._looks.items() if cards in here}
        out = []
        may_read = not busy  # once in each picture, because it takes time
        for hand in hands:
            total, right = self._said.get(hand.cards, ("", False))
            look = self._looks.get(hand.cards)
            may_grow = _may_grow(hand) and (hand.zone is Zone.DEALER or self._is_in_time(t, look))
            if right and not may_grow:
                continue  # what comes there now is something else, such as what the hand has won
            if t - hand.since < _AT_REST:
                self._looks.pop(hand.cards, None)  # it has moved
                continue
            if look is None and self._is_hopeless(hand):
                self._looks[hand.cards] = _Look(t, [], [], _LOOKS, False)
                continue
            same = look is not None and _looks_the_same(picture, look)
            if look is not None and t - look.t >= _SAME:
                if look.weighed != hand.values:  # not yet, or the cards have been corrected since then
                    self._weigh(hand, look)
                if same and look.numbers:
                    look.until = t
                if look.total and self._is_believed(hand, look, may_grow):
                    self._said[hand.cards] = look.total, look.right
                    if look.total != total:
                        out.append(HandTotal(hand.cards, look.total))
            if may_read and (look is None or self._is_due(t, hand, look, same, right)):
                may_read = False
                self._looks[hand.cards] = self._look_at(picture, t, hand, hands, covered, look)
        while len(self._said) > _KEPT:
            del self._said[next(iter(self._said))]
        return out

    def _is_in_time(self, t: float, look: _Look | None) -> bool:
        """Was this printed before the dealer began to draw? A number that is new by then cannot have been read yet."""
        if self._over is None or t < self._over + _AGAIN:
            return True
        if look is None:
            return False
        # As long as these numbers have not been compared with the cards the total may be the one before.
        began = look.since if look.total else look.before[1] if look.before[0] else look.t
        return began < self._over + _AGAIN

    def _is_believed(self, hand: HandThere, look: _Look, may_grow: bool) -> bool:
        """Is this the total of the hand?"""
        last, agreed = self._said.get(hand.cards, ("", False))
        if look.total == last:
            return look.right  # or nothing new
        if agreed and not _fits_with_another(look.total, hand):
            return False
        if look.right:
            patience = _SAME
        elif last and not may_grow:
            return False  # what comes there now is something else, such as what the hand has won
        elif self._may_be_behind(look.total, hand):
            patience = _BEHIND
        else:
            patience = _ANOTHER if agreed else _LONGER
        # It may be gone by now, but nothing else may have come. Whether it has is only known until the last look.
        return look.until - look.since >= _SAME and max(look.until, look.t) - look.since >= patience

    def _may_be_behind(self, total: str, hand: HandThere) -> bool:
        """Is this what it made before its latest card came, or before it was split?"""
        numbers, values = numbers_in(total) or (), hand.values
        split = len(values) <= 2 and self._pairs.get(hand.cards[0], hand.cards) != hand.cards
        return fits(numbers, values[:-1]) or (split and fits(numbers, values[:1] * 2))

    def _is_hopeless(self, hand: HandThere) -> bool:
        """This table seems to print no totals, so a new hand is only looked at now and then."""
        if self._in_vain[hand.zone] < _IN_VAIN:
            return False
        self._in_vain[hand.zone] += 1
        return self._in_vain[hand.zone] % _NOW_AND_THEN != 0

    def _is_due(self, t: float, hand: HandThere, look: _Look, same: bool, agreed: bool) -> bool:
        """Is this the time to read what is printed beside a hand once more?

        ``same``: what was read there looks the same, and nothing beside it has changed either, such as the mouse
        pointer that covered the rest of the number. ``agreed``: it was the right total.
        """
        if t - look.t < _AGAIN or self._in_vain[hand.zone] >= _IN_VAIN:
            return False
        if not same or (agreed and not look.numbers):  # it was there a moment ago
            return True
        return not look.found and look.looks < _LOOKS and t - look.t >= _AGAIN * 2 ** (look.looks - 1)

    def _look_at(
        self,
        picture: np.ndarray,
        t: float,
        hand: HandThere,
        hands: Sequence[HandThere],
        covered: Sequence[Rect],
        before: _Look | None,
    ) -> _Look:
        """Reads the numbers beside a hand."""
        spot = self._trusted(hand)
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
        pictures = [_cut(picture, _with_sides(n.box, picture)).copy() for n in numbers]
        look = _Look(t, numbers, pictures, 1, any(expected))
        if before is not None:
            look.looks, look.before = before.looks + 1, (before.total, before.since, before.until)
        return look

    def _weigh(self, hand: HandThere, look: _Look) -> None:
        """Compares these numbers with the cards, and notes which places are right."""
        if look.looks == 1 and look.weighed is None:
            self._in_vain[hand.zone] += 1
        look.weighed, look.total, look.right = hand.values, "", False
        numbers = [
            n for n, seen in zip(look.numbers, look.pictures, strict=True) if not _is_half(n, seen, hand)
        ]
        if any(_fits(n, hand) for n in numbers):
            self._in_vain[hand.zone] = 0
        trusted = self._trusted(hand)
        there = [n for n in numbers if trusted is not None and trusted.is_at(n, hand)]
        right = {id(n): _fits(n, hand) for n in numbers}
        for from_top in (True, False):
            by_spot: dict[int, tuple[_Spot, list[Number]]] = {}
            for number in numbers:
                spot = self._spot_of(number, hand, from_top)
                by_spot.setdefault(id(spot), (spot, []))[1].append(number)
            for spot, some in by_spot.values():
                best = next((n for n in some if right[id(n)]), some[0])
                spot.vote(hand.cards, right[id(best)], best.text)
        total, since, until = look.before
        if not there and trusted is not None:  # a total that is gone was still the last one
            look.total, look.since, look.until = total, since, until
            look.right = fits(numbers_in(total) or (), hand.values)
        # If there are two and one of them is right, that is the total. If none is, nobody knows which one it is.
        if len(there) > 1:
            there = [n for n in there if right[id(n)]]
        if there:
            look.total, look.right = there[0].text, right[id(there[0])]
            look.since, look.until = since if total == look.total else look.t, look.t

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

    def _trusted(self, hand: HandThere) -> _Spot | None:
        """Where the total of this hand is printed."""
        known = [spot for spot in self._spots[hand.zone] if spot.is_trusted(hand.cards)]
        return max(known, key=lambda spot: spot.hits, default=None)


def _may_grow(hand: HandThere) -> bool:
    """Can it get another card, as long as it is its turn?"""
    hard = sum(hand.values)
    best = hard + 10 if 1 in hand.values and hard <= 11 else hard
    return best < 21 if hand.zone is not Zone.DEALER else best < 17 or hard < best == 17


def _fits(number: Number, hand: HandThere) -> bool:
    return fits(numbers_in(number.text) or (), hand.values)


def _fits_with_another(total: str, hand: HandThere) -> bool:
    """Is this what it makes together with one more card?"""
    return any(fits(numbers_in(total) or (), (*hand.values, value)) for value in range(1, 11))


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


def _with_sides(number: Rect, picture: np.ndarray) -> Rect:
    """The place of a number with the space on both sides of it."""
    more = round(_BESIDE * number.h)
    return _within(Rect(number.x - more, number.y, number.w + 2 * more, number.h), picture)


def _looks_the_same(picture: np.ndarray, look: _Look) -> bool:
    """Are these numbers still there, and the space beside them as it was?"""
    return all(
        cv2.norm(_cut(picture, _with_sides(number.box, picture)), before, cv2.NORM_INF) <= _CHANGED
        for number, before in zip(look.numbers, look.pictures, strict=True)
    )


def _is_half(number: Number, seen: np.ndarray, hand: HandThere) -> bool:
    """Is this one end of what the cards make, while the mouse pointer or something else covers the rest?

    ``seen``: the number with the space on both sides of it.
    """
    hard = sum(hand.values)
    makes = [str(total) for total in (hard, hard + 10) if total == hard or 1 in hand.values]
    ends = any(total.startswith(number.text) or total.endswith(number.text) for total in makes)
    return ends and not _fits(number, hand) and not _is_whole(number, seen)


def _is_whole(number: Number, seen: np.ndarray) -> bool:
    """A whole number lies in the middle of some free space, also on a small disc. If something covers a part of it, the
    rest has that close to it, or more space on one side than on the other."""
    left = min(number.box.x, round(_BESIDE * number.box.h))
    spaces = [_free(seen[:, :left][:, ::-1]), _free(seen[:, left + number.box.w :])]
    return min(spaces) >= _FREE * number.box.h and max(spaces) - min(spaces) <= _ASKEW * number.box.h


def _free(side: np.ndarray) -> int:
    """So many columns of this look like the first ones. They are next to a number, and the very first is blurred."""
    rim = round(0.2 * side.shape[0])
    rows = side[rim : side.shape[0] - rim].astype(np.int16)
    if rows.shape[1] < 2:
        return 0
    other = np.abs(rows - np.median(rows[:, 1], axis=0)).max(axis=(0, 2)) > _CHANGED
    there = np.flatnonzero(other[1:])
    return int(there[0]) + 1 if len(there) else rows.shape[1]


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
