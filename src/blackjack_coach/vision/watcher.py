"""Watches the table: gets one picture after the other and says what happened.

It joins the parts of this package: the reader finds the cards in a picture, the tracker compares them with the
cards it knows, and the shuffle spotter looks for signs that the shoe is being shuffled. If the table prints what each
hand makes, that is read, too, as a second opinion on its cards.

What it gets is whatever is on the screen in the chosen region, so nothing about a picture is taken for granted.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..config import VisionConfig
from ..interfaces import (
    Calibration,
    CardSeen,
    DetectedCard,
    FrameObservation,
    RankModel,
    Rect,
    ShuffleSeen,
    TableEvent,
    Zone,
)
from .memory import TableMemory
from .pieces import piece_of
from .printed import Totals
from .ranks import load_rank_model
from .reader import CardReader
from .recogniser import ReadCard
from .shuffles import ShuffleSpotter
from .suits import alike
from .tracker import Stage, Tracker, _touch, around

log = logging.getLogger(__name__)

#: Pictures smaller than this cannot show a table.
_LEAST_SIDE = 48
#: Something of a hidden card is still there if this share of its printed details looks as before. Colours may
#: differ by so much, because a soft shadow may fall on it.
_LEAST_LEFT, _SAME_COLOUR = 0.25, 14
#: A place looks as before if the two pictures agree so well, 1.0 being the best, or do so a few pixels aside.
_LEAST_ALIKE, _ASIDE = 0.93, 2
#: Details are compared in squares of this many pixels.
_SQUARE = 4
#: Of a picture that may show something else, only cards count that are read as surely as this.
_SURELY = 0.9
#: The details of so many cards are remembered. Three other players and the dealer can have about as many.
_KEPT = 40
#: If the last picture was longer ago than so many of them take, some have been left out, because this computer is slow.
#: Then whatever can wait has to until the cards lie still, but for no longer than so many seconds.
_LEFT_OUT, _PATIENCE = 1.5, 2.0


class TableWatcher:
    """Turns pictures of the table into table events. To be used from one thread."""

    def __init__(
        self, calibration: Calibration, vision: VisionConfig, model: RankModel | None = None
    ) -> None:
        damaged: list[Path] = []
        held: list[Path] = []
        self._calibration = calibration
        if model is None:
            model = load_rank_model(damaged=damaged, held=held)
        self._reader = CardReader(calibration, model)
        self._tracker = Tracker(vision)
        self._shuffles = ShuffleSpotter()
        self._totals = Totals()
        #: What the user should know about saved files, in whole sentences.
        self.complaints: tuple[str, ...] = ()
        if damaged:
            self.complaints += (f"{damaged[0].name} is damaged. Please retrain the card recognition again.",)
        if self._shuffles.damaged:
            self.complaints += (f"{self._shuffles.damaged[0].name}, the look of a shuffle, is damaged.",)
        for path in (*held, *self._shuffles.held):
            self.complaints += (
                f"{path.name} cannot be read now, so I go on without it. Please start me again.",
            )
        self._frame: np.ndarray | None = None
        self._observation: FrameObservation | None = None
        #: For cards that are not found, and by the number that Python gives them: whether a part of them can be seen in
        #: this picture, and their details. Both are asked for many times, so they are found out only once.
        self._parts: dict[int, tuple[DetectedCard, bool]] = {}
        self._corners: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        #: What the table looks like. Before a picture is processed, it can be asked whether that shows the table.
        self.table = TableMemory()
        self._interval = 1 / vision.fps
        #: Since when other work has been waiting for the cards.
        self._waiting_since: float | None = None

    @property
    def last_observation(self) -> FrameObservation | None:
        """What was recognised in the last picture."""
        return self._observation

    @property
    def places(self) -> dict[int, Rect]:
        """Where each counted card is now: its id, and the place of its rank in the picture."""
        return self._tracker.places

    @property
    def known_cards(self) -> list[tuple[str, Rect]]:
        """The rank and the place of each counted card, also of those that cannot be seen right now."""
        return self._tracker.known

    def cards_in(self, picture: np.ndarray) -> list[tuple[str, Rect]]:
        """The rank and the place of each card in a picture that may show something else. Nothing is learned from it."""
        reader = CardReader(self._calibration, self._reader.model)
        return [(c.label, c.box) for c in reader.observe(picture, 0.0).cards if c.confidence >= _SURELY]

    def process(self, frame: np.ndarray, t: float, covered: Sequence[Rect] = ()) -> list[TableEvent]:
        """What happened since the last picture, in causal order. ``frame`` is a BGR picture of the region. Our own
        windows have ``covered`` these places."""
        picture = _usable(frame)
        if picture is None:
            return []
        self._parts.clear()
        known = self._frame
        if known is not None and picture.shape != known.shape:
            known = None
            self._tracker.forget_sizes()
        same = known is not None and cv2.norm(picture, known, cv2.NORM_INF) == 0
        if same and self._observation is not None:
            observation = replace(self._observation, t=t, shuffle_cue=None)
        else:
            self._frame = picture.copy()  # the caller may use the same memory for the next picture
            observation = self._reader.observe(self._frame, t)
        picture = self._frame  # as long as nothing changes, it is always the same one

        cards = [_extent(card) for card in observation.cards]
        is_over = self.table.laid_over(picture, covered, cards, same=same)

        def under(card: DetectedCard) -> bool:
            # One of our own windows is known for certain, whatever is known about the table under it.
            return any(_touch(card.box, window) for window in covered) or is_over(_extent(card))

        # In the dark no card of mine or of the dealer may be readable. That says nothing about where they are.
        in_the_dark = self.table.dark and all(c.zone is Zone.OTHER for c in observation.cards)

        stage, hidden = self._tracker.stage, self._tracker.hidden_cards
        cards_first = self._tracker.update(
            observation,
            self._still_there,
            self._unchanged,
            alike,
            (lambda card: True) if in_the_dark else under,
            lambda card, place: piece_of(picture, card, place),
        )
        busy = self._is_busy(observation)
        events = self._shuffles.look(
            self._reader.copy,  # words are about as large as the ranks
            t,
            changed=not same,
            cards=[
                self._reader.in_copy(c.face or c.box) for c in observation.cards if isinstance(c, ReadCard)
            ],
            stage=stage,
            covered=any(under(card) for card in hidden),
            events=cards_first,
            busy=busy,
        )
        self.table.remember(picture, t, cards, covered, busy=busy)
        for event in events:
            if isinstance(event, ShuffleSeen):
                observation = replace(observation, shuffle_cue=(event.reason, event.confidence))
                if not event.needs_confirmation:
                    self._tracker.shuffled()
        playing = self._tracker.stage is Stage.PLAYING
        for total in self._totals.look(picture, t, self._tracker.hands, covered, playing=playing, busy=busy):
            settled = self._tracker.compare(total)
            missed = (e.card_id for e in settled if isinstance(e, CardSeen))  # it is the total with these
            events += [*settled, replace(total, cards=(*total.cards, *missed))]
        self._observation = observation
        return events

    def _is_busy(self, seen: FrameObservation) -> bool:
        """Are cards on the move or not counted yet, while this computer is too slow to read every picture?"""
        before, t = self._observation, seen.t
        if before is None or t - before.t <= _LEFT_OUT * self._interval:
            waits = False
        else:
            then, now = ([(card.label, card.box) for card in each.cards] for each in (before, seen))
            waits = now != then or self._tracker.is_about_to_count
        if not waits or t - (self._waiting_since or t) >= _PATIENCE:
            self._waiting_since = None
            return False
        self._waiting_since = self._waiting_since or t
        return True

    def set_model(self, model: RankModel) -> None:
        """Use another recogniser from the next picture on."""
        self._reader.model = model
        self._observation = None

    def settle(self, card_id: int, label: str | None) -> None:
        """The user says what this card is. None: it is no card."""
        self._tracker.settle(card_id, label)

    def teach_shuffle(self, t: float) -> None:
        """The user says that the shoe is being shuffled or was just now. Remember what that looks like."""
        self._shuffles.teach(t)
        self._tracker.shuffled()

    def reset(self) -> None:
        """Forget the table, for example after a pause or when another region was chosen."""
        self._reader.forget()
        self._tracker.reset()
        self._shuffles.reset()
        self._totals.forget()
        self.table.forget()
        self._frame = self._observation = None

    def _still_there(self, card: DetectedCard) -> bool:
        """Can a part of this card still be seen at its place, although its rank is not found?"""
        known = self._parts.get(id(card))
        if known is None:  # the card is kept, too, so that no other one gets its number
            known = self._parts[id(card)] = card, self._is_a_part_there(card)
        return known[1]

    def _is_a_part_there(self, card: DetectedCard) -> bool:
        if not isinstance(card, ReadCard) or card.whole is None or self._frame is None:
            return False
        height, width = np.minimum(card.picture.shape[:2], card.whole.shape[:2])  # its corner
        before = card.whole[:height, :width]
        left, top = card.box.x - card.inset[0], card.box.y - card.inset[1]
        if left < 0 or top < 0:
            return False
        now = self._frame[top : top + height, left : left + width]
        if now.shape != before.shape:
            return False
        details = self._details_of(card.whole, before).copy()
        for x, y in card.laid_on:  # the other card may still be there when this one has gone
            details[max(0, y) // _SQUARE :, max(0, x) // _SQUARE :] = False
        same = _in_squares(cv2.absdiff(now, before).max(axis=2)) <= _SAME_COLOUR
        left_over = np.count_nonzero(details & same)
        return left_over > 0 and left_over >= _LEAST_LEFT * np.count_nonzero(details)

    def _details_of(self, whole: np.ndarray, corner: np.ndarray) -> np.ndarray:
        """What can be recognised in this corner of a card."""
        if id(whole) not in self._corners:
            self._corners[id(whole)] = whole, _details(corner)
            while len(self._corners) > _KEPT:
                del self._corners[next(iter(self._corners))]
        return self._corners[id(whole)][1]

    def _unchanged(self, card: DetectedCard, place: Rect) -> bool:
        """Did this place look the same when the card was read? One or two pixels aside are all right, and as many may
        lie beyond the edge of what could be seen of the card.
        """
        if not isinstance(card, ReadCard) or card.whole is None or self._frame is None:
            return False
        x, y = place.x - card.box.x + card.inset[0], place.y - card.box.y + card.inset[1]
        high, wide = min(place.h, card.whole.shape[0] - y), min(place.w, card.whole.shape[1] - x)
        if min(x, y) < 0 or high < place.h - _ASIDE or wide < place.w - _ASIDE:
            return False
        before = card.whole[max(0, y - _ASIDE) : y + high + _ASIDE, max(0, x - _ASIDE) : x + wide + _ASIDE]
        now = self._frame[place.y : place.y + high, place.x : place.x + wide]
        return cv2.matchTemplate(before, now, cv2.TM_CCOEFF_NORMED).max() >= _LEAST_ALIKE


def _extent(card: DetectedCard) -> Rect:
    """Where the card lies, as far as it can be seen, or about so."""
    if isinstance(card, ReadCard) and card.face is not None:
        return card.face
    return around(card.box)


def _usable(frame: np.ndarray) -> np.ndarray | None:
    """The picture as three bytes per pixel, or None if there is nothing to be seen in it."""
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        return None
    if frame.ndim == 2:
        frame = np.repeat(frame[:, :, None], 3, axis=2)
    if frame.ndim != 3 or frame.shape[2] < 3 or min(frame.shape[:2]) < _LEAST_SIDE:
        return None
    return np.ascontiguousarray(frame[:, :, :3])


def _in_squares(picture: np.ndarray) -> np.ndarray:
    """The largest value in each small square."""
    height, width = (side // _SQUARE for side in picture.shape)
    squares = picture[: height * _SQUARE, : width * _SQUARE].reshape(height, _SQUARE, width, _SQUARE)
    return squares.max(axis=(1, 3))


def _details(picture: np.ndarray) -> np.ndarray:
    """The small squares with a detail in print, by which a place can be recognised.

    They show both paper and ink, because a dark thing on top cannot look the same there. And they show more
    than a straight line. The edge of a card looks the same when the card has been moved along it.
    """
    dark = picture.min(axis=2)
    paper = np.percentile(dark, 80)
    across, down = np.zeros_like(dark), np.zeros_like(dark)
    across[:, 1:] = cv2.absdiff(dark[:, 1:], dark[:, :-1])
    down[1:] = cv2.absdiff(dark[1:], dark[:-1])
    brightest, darkest = _in_squares(dark), 255 - _in_squares(255 - dark)
    steps = np.minimum(_in_squares(across), _in_squares(down))
    return (brightest > 0.85 * paper) & (darkest < 0.6 * paper) & (steps > 0.15 * paper)
