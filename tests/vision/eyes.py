"""Stand-ins for the recogniser: they see what lies on the mock table without looking at pixels.

``Eyes`` sees perfectly. ``TiredEyes`` drops pictures, misses and misreads cards, wobbles by a pixel, and has
things pass in front of the table, all decided by a seed. Like the watcher, both can also be asked whether
something of a card that was not found is still visible at its place, and like the watcher they cannot tell a
piece of that card from the same piece of another one.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from blackjack_coach.interfaces import FACE_LABELS, DetectedCard, FrameObservation, Rect
from blackjack_coach.vision.mock.scene import VisibleCard
from blackjack_coach.vision.recogniser import ReadCard

RED = {"h", "d"}


@dataclass(frozen=True, slots=True)
class SeenCard(ReadCard):
    suit: str = field(default="", compare=False)
    #: The rank of the half covered card that this is, although it reads as another one.
    truly: str = field(default="", compare=False)


def read_card(
    card: VisibleCard, label: str | None = None, confidence: float = 0.99, wobble=(0, 0)
) -> SeenCard:
    x, y, w, h = card.rank
    label = label or card.label
    return SeenCard(
        box=Rect(round(x) + wobble[0], round(y) + wobble[1], round(w), round(h)),
        label=label,
        confidence=confidence,
        zone=card.zone,
        candidates=((label, confidence),),
        face=Rect(*(round(v) for v in card.face)),
        turned=card.face[2] > card.face[3],
        suit=card.suit,
    )


class Eyes:
    #: What lies on the table in the latest picture.
    _table: Sequence[VisibleCard] = ()

    def look(self, t: float, cards: Sequence[VisibleCard]) -> FrameObservation | None:
        """What is recognised in the picture at ``t``; None if there was no picture."""
        self._table = cards
        return FrameObservation(t, tuple(read_card(c) for c in cards if c.flat and c.clear >= 0.85))

    def still_there(self, card: DetectedCard) -> bool:
        return any(
            abs(c.rank[0] - card.box.x) <= 2 and abs(c.rank[1] - card.box.y) <= 2 and c.clear >= 0.3
            for c in self._table
        )

    def alike(self, one: SeenCard, other: SeenCard) -> bool | None:
        """They tell red from black, but not the two of a colour."""
        if not (one.suit and other.suit):
            return None
        if one.suit == other.suit:
            return True
        return False if (one.suit in RED) != (other.suit in RED) else None


class TiredEyes(Eyes):
    def __init__(self, seed: int, size: tuple[int, int], *, trouble: float = 1.0) -> None:
        self._rng = random.Random(f"tired eyes {seed}")
        self._size = size
        self._trouble = trouble
        self._no_picture_until = -1.0
        #: Something in front of the table: from, until, and the area it hides.
        self._cover = (0.0, 0.0, (0, 0, 0, 0))
        #: In how many pictures in a row each card was read rightly, now and at best. Nobody can count a card
        #: that is covered until it is taken away.
        self._good: Counter[int] = Counter()
        self.best_view: Counter[int] = Counter()

    def look(self, t: float, cards: Sequence[VisibleCard]) -> FrameObservation | None:
        rng = self._rng
        if t < self._no_picture_until:
            return None
        if rng.random() < 0.02 * self._trouble:
            self._no_picture_until = t + rng.uniform(0.05, 0.4)
        self._pass_by(t)
        self._table = [c for c in cards if not self._hidden(t, c)]
        seen, good = [], Counter()
        for card in cards:
            if (
                not card.flat
                or card.clear < 0.85
                or self._hidden(t, card)
                or rng.random() < 0.01 * self._trouble
            ):
                continue
            label, confidence = card.label, rng.uniform(0.95, 1.0)
            if rng.random() < 0.01 * self._trouble:
                label, confidence = rng.choice(FACE_LABELS), rng.uniform(0.5, 0.97)
            wobble = (rng.choice((0, 0, 0, 1, -1)), rng.choice((0, 0, 0, 1, -1)))
            seen.append(read_card(card, label, confidence, wobble))
            if label == card.label and card.resting:
                good[card.number] = self._good[card.number] + 1
                self.best_view[card.number] = max(self.best_view[card.number], good[card.number])
        self._good = good
        return FrameObservation(t, tuple(seen))

    def _pass_by(self, t: float) -> None:
        rng = self._rng
        if t > self._cover[1] and rng.random() < 0.02 * self._trouble:
            w, h = self._size
            wide, tall = rng.choice(((30, 40), (30, 40), (90, 60), (240, 60), (500, 90)))
            x, y = rng.uniform(0, w - wide), rng.uniform(0, h - tall)
            self._cover = (t, t + rng.uniform(0.1, 1.5), (x, y, x + wide, y + tall))

    def _hidden(self, t: float, card: VisibleCard) -> bool:
        start, end, (left, top, right, bottom) = self._cover
        x, y = card.rank[0] + card.rank[2] / 2, card.rank[1] + card.rank[3] / 2
        return start <= t <= end and left <= x <= right and top <= y <= bottom
