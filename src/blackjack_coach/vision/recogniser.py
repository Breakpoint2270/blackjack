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
#: How many guesses a card keeps for the question to the user.
_GUESSES = 3


@dataclass(frozen=True, slots=True)
class ReadCard(DetectedCard):
    """A detected card, and where the card itself lies as far as it can be seen."""

    face: Rect | None = field(default=None, compare=False)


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
        return ReadCard(
            box=symbol.box,
            label=FACE_LABELS[best[0]],
            confidence=float(chances[best[0]]),
            zone=self._calibration.zone_at(x / width, y / height),
            candidates=tuple((FACE_LABELS[n], float(chances[n])) for n in best),
            patch=patch,
            picture=_corner_picture(frame, symbol),
            face=symbol.face,
        )


def _clearest(symbols: list[Symbol], clearness: np.ndarray) -> list[int]:
    """The finds that look most like a rank, one for each place and card corner."""
    kept: list[int] = []
    for n in np.argsort(-clearness, kind="stable"):
        if clearness[n] < LEAST_CHANCE:
            break
        if not any(_same_card(symbols[n], symbols[k]) for k in kept):
            kept.append(int(n))
    return kept


def _same_card(a: Symbol, b: Symbol) -> bool:
    """Two finds that cannot be the ranks of two different cards."""
    wide = min(a.box.right, b.box.right) - max(a.box.x, b.box.x)
    high = min(a.box.bottom, b.box.bottom) - max(a.box.y, b.box.y)
    if wide > 0 and high > 0 and wide * high > 0.2 * min(a.box.w * a.box.h, b.box.w * b.box.h):
        return True
    return abs(a.face.x - b.face.x) <= 4 and abs(a.face.y - b.face.y) <= 4


def _with_neighbours(symbols: list[Symbol], chosen: list[int]) -> list[int]:
    """Drops narrow strips unless they end where another card begins."""
    sure = [n for n in chosen if symbols[n].sure]
    doubtful = [n for n in chosen if not symbols[n].sure]
    while found := [n for n in doubtful if any(_covers(symbols[k], symbols[n]) for k in sure)]:
        sure += found
        doubtful = [n for n in doubtful if n not in found]
    return sure


def _covers(card: Symbol, strip: Symbol) -> bool:
    """Does the card's upper edge lie where the strip ends?"""
    return abs(
        card.face.y - strip.face.bottom
    ) <= 5 and strip.face.x - 6 <= card.face.x <= strip.face.x + 1.5 * max(strip.box.w, strip.box.h)


def _corner_picture(frame: np.ndarray, symbol: Symbol) -> np.ndarray:
    """The card's corner with rank and suit, for showing it to the user."""
    box, face = symbol.box, symbol.face
    left, top = max(0, face.x - 2), max(0, face.y - 2)
    right, bottom = box.right + box.h, box.bottom + round(1.4 * box.h)
    return frame[top:bottom, left:right].copy()  # not a view, which would keep the whole frame alive
