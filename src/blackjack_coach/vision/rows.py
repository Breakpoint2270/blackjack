"""Where the cards lie: the dealer's above, those of the players below.

The boxes that the user draws say whose card is whose. At a blackjack table the dealer's cards lie in a row of
their own, higher up than anybody else's. So the app can offer boxes that fit the cards it sees, and can tell
when the boxes that were drawn cannot be right.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from statistics import median

import numpy as np

from ..interfaces import Calibration, DetectedCard, Rect, Zone
from .ranks import load_rank_model
from .reader import CardReader

#: Cards whose ranks lie more than so many times a rank's height below each other are in different rows. A card is
#: at least three and a half ranks high, and a hand that is laid like a staircase has smaller steps.
_APART = 3.0
#: Cards of one row whose ranks are further than so many times a rank's height from each other, side by side, lie at
#: different places.
_PLACES = 7.0
#: The dealer's hand lies about the middle of the table. A hand far to one side is somebody else's.
_MIDDLE = (0.3, 0.7)
#: So far to the side of the dealer's hand, in ranks, a card below is still taken to be in front of the dealer, where
#: my hand is. Also the room that is left beside the cards.
_NEAR, _ROOM = 6.0, 2.0
#: Only cards that are read this surely are gone by.
_SURE = 0.9

#: Left, top, right, bottom as fractions of the table, as in ``Calibration``.
type Zone4 = tuple[float, float, float, float]


def look_at(
    picture: np.ndarray, dealer: Zone4, mine: Zone4
) -> tuple[list[DetectedCard], tuple[Zone4, Zone4] | None]:
    """The cards on a BGR picture of a table, and the boxes that fit them as ``zones_for`` gives them."""
    height, width = picture.shape[:2]
    everywhere = Calibration(Rect(0, 0, width, height), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0))
    reader = CardReader(everywhere, load_rank_model())
    cards = [card for card in reader.observe(picture, 0.0).cards if card.confidence >= _SURE]
    return cards, zones_for(cards, (width, height), dealer, mine)


def rows(cards: Sequence[DetectedCard]) -> list[list[DetectedCard]]:
    """The cards in rows, from the top row down."""
    return _groups(cards, lambda c: c.box.center[1], _APART)


def zones_for(
    cards: Sequence[DetectedCard], table: tuple[int, int], dealer: Zone4, mine: Zone4
) -> tuple[Zone4, Zone4] | None:
    """Boxes for the dealer's cards and for mine that fit the ``cards`` on a ``table`` of that width and height,
    or None if the cards do not tell. ``dealer`` and ``mine`` are the boxes that would be offered otherwise.

    They are told apart by height: the dealer's box ends and mine begins half way between the top row and the next.
    So nothing is offered unless the top row is one hand near the middle, as the dealer's is. From side to side the
    boxes stay as they would be. They only grow to take in the dealer's cards, and cards of mine that lie in front
    of the dealer: cards further to the side may belong to others.
    """
    found = rows(cards)
    if len(found) < 2 or not _is_dealer(found[0], table[0]):
        return None
    split = (found[0][-1].box.center[1] + found[1][0].box.center[1]) / 2 / table[1]
    room = median(c.box.h for c in cards)
    top = _widened(dealer, found[0], table[0], _ROOM * room)
    bottom = _widened(mine, _in_front(found), table[0], _ROOM * room)
    return (top[0], 0.0, top[2], split), (bottom[0], split, bottom[2], 1.0)


def misplaced(cards: Sequence[DetectedCard], width: int, had_mine: bool) -> bool | None:
    """Do the boxes take the ``cards`` on a table of this width for what they cannot be? Their zones say for what
    the boxes take them. None if the cards do not tell. ``had_mine``: has a card ever been in my box?

    The dealer's cards lie on top. They are in nobody else's box, and no card further down is in the dealer's. As
    long as no card has ever been mine, a single hand right in front of the dealer's is taken to be mine.
    """
    found = rows([c for c in cards if c.confidence >= _SURE])
    if len(found) < 2 or not _is_dealer(found[0], width):
        return None
    below = [c for row in found[1:] for c in row]
    if any(c.zone is not Zone.DEALER for c in found[0]) or any(c.zone is Zone.DEALER for c in below):
        return True
    if had_mine or any(c.zone is Zone.PLAYER for c in below):
        return False
    alone = len(found) == 2 and len(_groups(below, lambda c: c.box.center[0], _PLACES)) == 1
    return True if alone and len(_in_front(found)) == len(below) else None


def _in_front(found: Sequence[Sequence[DetectedCard]]) -> list[DetectedCard]:
    """The cards of the lower rows that lie in front of the dealer's hand, which is the top row."""
    room = median(c.box.h for row in found for c in row)
    left = min(c.box.x for c in found[0]) - _NEAR * room
    right = max(c.box.right for c in found[0]) + _NEAR * room
    return [c for row in found[1:] for c in row if left <= c.box.center[0] <= right]


def _is_dealer(row: Sequence[DetectedCard], width: int) -> bool:
    across = [c.box.center[0] / width for c in row]
    low, high = _MIDDLE
    one_place = len(_groups(row, lambda c: c.box.center[0], _PLACES)) == 1
    return one_place and low <= (min(across) + max(across)) / 2 <= high


def _widened(box: Zone4, cards: Sequence[DetectedCard], width: int, room: float) -> Zone4:
    if not cards:
        return box
    left = min(box[0], (min(c.box.x for c in cards) - room) / width)
    right = max(box[2], (max(c.box.right for c in cards) + room) / width)
    return max(0.0, left), box[1], min(1.0, right), box[3]


def _groups(
    cards: Sequence[DetectedCard], along: Callable[[DetectedCard], float], apart: float
) -> list[list[DetectedCard]]:
    """Sorted along one direction, and cut wherever two neighbours are far apart."""
    if not cards:
        return []
    far = apart * median(c.box.h for c in cards)
    ordered = sorted(cards, key=along)
    groups = [[ordered[0]]]
    for before, card in pairwise(ordered):
        if along(card) - along(before) > far:
            groups.append([])
        groups[-1].append(card)
    return groups
