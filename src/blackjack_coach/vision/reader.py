"""Reads the cards in pictures of any size.

On a high-resolution screen a window can be so large that its ranks are higher than those that the recogniser
looks for. Such a picture is read in a smaller copy, which is also done much sooner. But a large window can
hold small cards as well, and those cannot be read in the copy. So as long as nobody knows how large the cards of
this table are, a large picture is read both ways. Then only one look is needed, in the smallest copy that is good
enough for these cards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import cv2
import numpy as np

from ..interfaces import Calibration, DetectedCard, FrameObservation, RankModel, Rect
from .recogniser import ReadCard, Recogniser

#: The copy is at least so high. In a lower one the cards would be smaller than the recogniser expects.
_USUAL = 720
#: Ranks that are at least so high in the copy are read there just as well as in the picture itself.
_LARGE = 11
#: So many cards must have been read beyond doubt in one picture to say how large the cards of the table are.
_ENOUGH, _CERTAIN = 3, 0.97


class CardReader:
    """Cards in single pictures. From one to the next it remembers only what the cards look like."""

    def __init__(self, calibration: Calibration, model: RankModel) -> None:
        self._full, self._small = Recogniser(calibration, model), Recogniser(calibration, model)
        #: The usual height of a rank in the pictures, as soon as it is known.
        self._height: int | None = None
        #: The size of the copies from which ``_small`` knows the cards.
        self._learned = 0
        #: The last picture, so many times smaller that everything on it has about the usual size.
        self.copy = np.zeros((0, 0, 3), np.uint8)
        self.times = 1

    @property
    def model(self) -> RankModel:
        return self._full.model

    @model.setter
    def model(self, model: RankModel) -> None:
        self._full.model = self._small.model = model

    def forget(self) -> None:
        """Another table may come now."""
        self._full.forget()
        self._small.forget()
        self._height = None

    def in_copy(self, place: Rect) -> Rect:
        """Where this part of the last picture is in the copy."""
        left, top = place.x // self.times, place.y // self.times
        return Rect(left, top, -(-place.right // self.times) - left, -(-place.bottom // self.times) - top)

    def observe(self, frame: np.ndarray, t: float) -> FrameObservation:
        """All face-up cards in a BGR picture, from left to right."""
        self.times = max(1, frame.shape[0] // _USUAL)
        if self._height is not None:
            self.times = max(1, min(self.times, self._height // _LARGE))
        self.copy = _smaller(frame, self.times)
        if self.times == 1:
            return self._full.observe(frame, t)
        if self.times != self._learned:
            self._small.forget()
            self._learned = self.times
        from_afar = _enlarged(self._small.observe(self.copy, t), frame, self.times)
        large = [card for card in from_afar.cards if card.rank_height >= _LARGE * self.times]
        if self._height is not None or self._measure(large):
            return from_afar
        closer = self._full.observe(frame, t)
        if len(closer.cards) <= len(large):
            return from_afar
        self._measure(closer.cards)
        return closer

    def _measure(self, cards: Sequence[DetectedCard]) -> bool:
        """Do these cards say how high the ranks are?"""
        heights = sorted(card.rank_height for card in cards if card.confidence >= _CERTAIN)
        if len(heights) < _ENOUGH:
            return False
        self._height = heights[len(heights) // 2]
        return True


def _smaller(frame: np.ndarray, times: int) -> np.ndarray:
    if times == 1:
        return frame
    height, width = (side // times for side in frame.shape[:2])
    return cv2.resize(frame[: height * times, : width * times], (width, height), interpolation=cv2.INTER_AREA)


def _enlarged(seen: FrameObservation, frame: np.ndarray, times: int) -> FrameObservation:
    """What was seen in the copy, as if it had been seen in the picture itself."""

    def larger(place: Rect) -> Rect:
        return Rect(*(times * side for side in (place.x, place.y, place.w, place.h)))

    def card_there(card: ReadCard) -> ReadCard:
        left, top = card.box.x - card.inset[0], card.box.y - card.inset[1]

        def cut(part: np.ndarray) -> np.ndarray:
            bottom, right = top + part.shape[0], left + part.shape[1]
            return frame[times * top : times * bottom, times * left : times * right].copy()

        return replace(
            card,
            box=larger(card.box),
            face=larger(card.face),
            inset=(times * card.inset[0], times * card.inset[1]),
            laid_on=tuple((times * x, times * y) for x, y in card.laid_on),
            picture=cut(card.picture),
            whole=cut(card.whole),
        )

    return replace(seen, cards=tuple(card_there(card) for card in seen.cards))
