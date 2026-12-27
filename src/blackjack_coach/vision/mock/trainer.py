"""Where blackjacktrainer.fyi lays its cards.

The numbers were read from the script of its page in December 2026, for the width of a desktop browser. All are
CSS pixels, sideways from the middle of the table.

* My cards and the dealer's are 72 by 104. Two of them stand side by side, further ones overlap.
* A split makes two columns far apart, each with a fan of its own. The right one is played first.
* The card of a double, and the one card of a split ace, lie on their side across the card before.
* AI players sit left and right of me with smaller cards, 56 by 80, of which the next one covers more than half.
  They move apart when my hands need the room.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

#: Width and height of my cards and the dealer's, and of the AI players'.
MINE = (72.0, 104.0)
SEAT = (56.0, 80.0)
#: The table of the recording, in CSS pixels, and where the tops of the cards are on it, as shares of its height.
TABLE = (1104.0, 588.0)
DEALER_TOP, MY_TOP, SEAT_TOP = 176 / 588, 366 / 588, 357 / 588

_GAP = 8.0  # between two cards that stand side by side
_COLUMN_GAP = 16.0  # between the columns of a split
_PADDING = 12.0  # inside a column, on each side of its cards
_ELBOW = 74.0  # room that a column of a split keeps beside itself for a card on its side
_SEAT_PITCH, _SEAT_BOX, _SEAT_APART = 24.0, 84.0, 24.0

#: Left edge and top of the space a card takes on the table, and whether the card lies on its side in it.
type Places = list[tuple[float, float, bool]]


def fan(
    count: int,
    sideways: int | None,
    *,
    pitch: float,
    open_pitch: float,
    reserve: int,
    max_width: float,
    full_fan_at: int | None = None,
    min_pitch: float = 8.0,
) -> Places:
    """The cards of one hand, from the left edge of its row. ``sideways`` is the number of the card on its side."""
    width, height = MINE
    wanted = sideways if sideways is not None and 1 <= sideways < count else -1
    room = max(width + max(0, reserve - 1) * open_pitch, max_width)

    def fitted(cards: int, apart: float) -> float:
        if cards <= 1:
            return apart
        most = (room - width) / (cards - 1)
        return max(min_pitch, math.floor(10 * most) / 10) if most < apart else apart

    lies = wanted
    if lies >= 0 and (lies - 1) * fitted(count - 1, pitch) + 0.45 * width + height > room + 0.5:
        lies = -1  # there is no room for it on its side
    upright = count - 1 if lies >= 0 else count
    full = full_fan_at if full_fan_at is not None else reserve
    apart = pitch
    if wanted < 0 and reserve < count < full:
        apart = round(open_pitch + (pitch - open_pitch) * (count - reserve) / (full - reserve))
    step = open_pitch if lies < 0 and count <= reserve else fitted(upright, apart)
    places: Places = []
    for n in range(count):
        if n == lies:
            before = places[n - 1][0]
            places.append((max(before + 0.45 * width, min(before + step, room - height)), 0.0, True))
        else:
            places.append((len([p for p in places if not p[2]]) * step, 0.0, False))
    return places


def my_hands(hands: Sequence[tuple[int, int | None]], *, alone: bool) -> list[Places]:
    """My hands from left to right, each given by its number of cards and the one that lies on its side.

    ``alone``: no AI players sit at the table.
    """
    width = MINE[0]
    if len(hands) == 1:
        [(count, sideways)] = hands
        row = width + width + _GAP  # the room for two cards, which is centred
        places = fan(
            count,
            sideways,
            pitch=round(0.66 * width),
            open_pitch=width + _GAP,
            reserve=2,
            max_width=width + 5 * round(0.66 * width) if alone else row + 56,
            full_fan_at=5,
            min_pitch=16,
        )
        return [[(x - row / 2, y, side) for x, y, side in places]]
    pitch = round(0.55 * width)
    row = width + pitch
    elbow = _ELBOW if len(hands) == 2 else 0.0
    outer = [row + 2 * _PADDING + elbow + (elbow if n == 0 else 0.0) for n in range(len(hands))]
    start = -(sum(outer) + _COLUMN_GAP * (len(hands) - 1)) / 2
    columns = []
    for n, (count, sideways) in enumerate(hands):
        places = fan(
            count,
            sideways,
            pitch=pitch,
            open_pitch=pitch,
            reserve=2,
            max_width=row + 30 + elbow,
        )
        left = start + (elbow if n == 0 else 0.0) + _PADDING
        columns.append([(left + x, y, side) for x, y, side in places])
        start += outer[n] + _COLUMN_GAP
    return columns


def seat_gap(hands: Sequence[tuple[int, int | None]]) -> float:
    """How far apart the AI players on my two sides sit."""
    if len(hands) > 1:
        return {2: 360.0, 3: 460.0}.get(len(hands), 540.0)
    longest = max((count for count, _ in hands), default=0)
    return 300.0 if longest >= 4 else 280.0 if longest == 3 else 250.0


def seats(counts: Sequence[int], *, my_place: int, gap: float) -> list[list[float]]:
    """The left edges of the cards of each AI player, in the order in which they are dealt to.

    ``my_place`` of them sit left of me. A player with no card yet takes the room of an empty seat.
    """
    width = SEAT[0]

    def row(count: int) -> tuple[float, float, float]:
        apart = _SEAT_PITCH if count <= 4 else max(8.0, 3 * _SEAT_PITCH / (count - 1))
        cards = width + apart * max(0, count - 1)
        return apart, cards, max(_SEAT_BOX, cards + 8)

    placed: list[list[float]] = [[] for _ in counts]
    edge = -gap / 2
    for n in reversed(range(my_place)):  # the nearest first
        apart, cards, box = row(counts[n])
        placed[n] = [edge - box + (box - cards) / 2 + apart * k for k in range(counts[n])]
        edge -= box + _SEAT_APART
    edge = gap / 2
    for n in range(my_place, len(counts)):
        apart, cards, box = row(counts[n])
        placed[n] = [edge + (box - cards) / 2 + apart * k for k in range(counts[n])]
        edge += box + _SEAT_APART
    return placed


def dealer(count: int) -> list[float]:
    """The left edges of the dealer's cards."""
    width = MINE[0]
    apart = width + _GAP if count <= 3 else round(width * (0.85 if count == 4 else 0.7))
    places = fan(count, None, pitch=apart, open_pitch=width + _GAP, reserve=2, max_width=312, min_pitch=20)
    return [x - width - _GAP / 2 for x, _, _ in places]
