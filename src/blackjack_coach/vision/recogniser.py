"""Reads one picture of the table: which face-up cards are there, and where.

Everything the detector finds in card corners is cut out, brought to a standard form and shown to the
classifier, all at once. One card usually gives several finds: "1", "0" and "10", or a rank with and without
its suit. Of those that share a place or a card corner only the clearest is kept.

A strip of card that shows little more than the rank could just as well be a white badge with a number. It
counts only if the card that covers the rest of it is there, too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..interfaces import FACE_LABELS, Calibration, DetectedCard, FrameObservation, RankModel, Rect
from .patches import cut_patch
from .symbols import Symbol, darkness_image, find_symbols

#: Finds that are less likely a rank than this are left out.
LEAST_CHANCE = 0.45
#: How much less clear the index may be than another symbol of the same card and still be the one that counts.
_INDEX_BONUS = 0.3
#: The same for a whole symbol, compared with a part of it that looks like a rank, too.
_WHOLE_BONUS = 0.05
#: How many guesses a card keeps for the question to the user.
_GUESSES = 3


@dataclass(frozen=True, slots=True)
class ReadCard(DetectedCard):
    """A detected card, and what else the tracker and the watcher want to know."""

    #: Where the card itself lies, as far as it can be seen.
    face: Rect | None = field(default=None, compare=False)
    #: Where the rank stands in ``picture``.
    inset: tuple[int, int] = field(default=(0, 0), compare=False)


class Recogniser:
    """Cards in single pictures. Knows nothing about what was on the table before."""

    def __init__(self, calibration: Calibration, model: RankModel) -> None:
        self._calibration = calibration
        self.model = model

    def observe(self, frame: np.ndarray, t: float) -> FrameObservation:
        """All face-up cards in a BGR picture, from left to right."""
        dark = darkness_image(frame)
        symbols = find_symbols(dark)
        if not symbols:
            return FrameObservation(t, ())
        patches = np.stack([cut_patch(dark, s.box, s.paper) for s in symbols])
        chances = self.model.predict_proba(patches)
        labels = tuple(self.model.labels)
        ranks = [labels.index(label) for label in FACE_LABELS]
        chances = chances[:, ranks]
        chosen = _with_neighbours(symbols, _clearest(symbols, chances.max(axis=1)))
        cards = [self._card(frame, symbols[n], patches[n], chances[n]) for n in chosen]
        return FrameObservation(t, tuple(sorted(cards, key=lambda c: (c.box.x, c.box.y))))

    def _card(self, frame: np.ndarray, symbol: Symbol, patch: np.ndarray, chances: np.ndarray) -> ReadCard:
        height, width = frame.shape[:2]
        x, y = symbol.box.center
        best = np.argsort(-chances, kind="stable")[:_GUESSES]
        # The card's corner with rank and suit, for showing it to the user.
        left, top = max(0, symbol.face.x - 2), max(0, symbol.face.y - 2)
        right, bottom = symbol.box.right + symbol.box.h, symbol.box.bottom + round(1.4 * symbol.box.h)
        picture = frame[top:bottom, left:right].copy()  # not a view, which would keep the whole frame alive
        return ReadCard(
            box=symbol.box,
            label=FACE_LABELS[best[0]],
            confidence=float(chances[best[0]]),
            zone=self._calibration.zone_at(x / width, y / height),
            candidates=tuple((FACE_LABELS[n], float(chances[n])) for n in best),
            patch=patch,
            picture=picture,
            face=symbol.face,
            inset=(symbol.box.x - left, symbol.box.y - top),
        )


def _clearest(symbols: list[Symbol], clearness: np.ndarray) -> list[int]:
    """The finds that look most like a rank, one for each place and card corner."""
    kept: list[int] = []
    for n in np.argsort(-clearness, kind="stable"):
        if clearness[n] < LEAST_CHANCE:
            break
        rivals = [k for k in kept if _same_card(symbols[n], symbols[k])]
        if not rivals:
            kept.append(int(n))
        elif all(clearness[n] + _bonus(symbols[n], symbols[k]) > clearness[k] for k in rivals):
            kept = [k for k in kept if k not in rivals] + [int(n)]
    return kept


def _bonus(symbol: Symbol, rival: Symbol) -> float:
    """How much less clear ``symbol`` may be than ``rival``, which belongs to the same card, and still win."""
    a, b = symbol.box, rival.box
    if a.right <= b.x + 1 or b.right <= a.x + 1 or a.bottom <= b.y + 1 or b.bottom <= a.y + 1:
        # Two symbols. Court cards often show their letter a second time in the middle.
        return _INDEX_BONUS if a.x + a.y < b.x + b.y else 0.0
    # One is a part of the other. The upper half of a 3 can look like a Q.
    return _WHOLE_BONUS if a.h > 1.2 * b.h else 0.0


def _same_card(a: Symbol, b: Symbol) -> bool:
    """Two finds that cannot be the ranks of two different cards."""
    wide = min(a.box.right, b.box.right) - max(a.box.x, b.box.x)
    high = min(a.box.bottom, b.box.bottom) - max(a.box.y, b.box.y)
    if wide > 0 and high > 0 and wide * high > 0.2 * min(a.box.w * a.box.h, b.box.w * b.box.h):
        return True
    return abs(a.face.x - b.face.x) <= 4 and abs(a.face.y - b.face.y) <= 4


def _with_neighbours(symbols: list[Symbol], chosen: list[int]) -> list[int]:
    """Drops narrow strips unless they end where another card begins."""
    # The same symbol is often found several times. It is enough if one of these finds could see the card.
    sure = [n for n in chosen if any(s.sure and _same_symbol(s.box, symbols[n].box) for s in symbols)]
    doubtful = [n for n in chosen if n not in sure]
    while found := [n for n in doubtful if any(_covers(symbols[k], symbols[n]) for k in sure)]:
        sure += found
        doubtful = [n for n in doubtful if n not in found]
    return sure


def _same_symbol(a: Rect, b: Rect) -> bool:
    slack = 2 + 0.1 * a.h
    sides = (a.x - b.x, a.y - b.y, a.right - b.right, a.bottom - b.bottom)
    return all(abs(side) <= slack for side in sides)


def _covers(card: Symbol, strip: Symbol) -> bool:
    """Is this a card of the same kind whose upper edge lies where the strip ends?"""
    slack = 2 + 0.12 * strip.box.h
    left, middle, top = (
        abs(a - b)
        for a, b in zip(
            *((s.box.x - s.face.x, s.box.center[0] - s.face.x, s.box.y - s.face.y) for s in (card, strip)),
            strict=True,
        )
    )
    alike = (
        0.72 <= card.box.h / strip.box.h <= 1.38  # the tail of a Q makes it higher
        and strip.face.w >= 0.6 * card.face.w  # above the next card the whole width is free
        and min(left, middle) <= slack  # ranks of different widths stand flush left or in the middle
        and top <= slack
        and abs(card.paper - strip.paper) <= 0.08 * strip.paper
    )
    shift = card.face.x - strip.face.x
    wide = max(strip.box.w, strip.box.h)
    return alike and -5 <= card.face.y - strip.face.bottom <= 8 and -6 <= shift <= 1.5 * wide
