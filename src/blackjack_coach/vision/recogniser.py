"""Reads one picture of the table: which face-up cards are there, and where.

Everything the detector finds in card corners is cut out, brought to a standard form and shown to the
classifier, all at once. One card usually gives several finds: "1", "0" and "10", or a rank with and without
its suit. Of those that share a place or a card corner only the clearest is kept.

A piece of card that shows little more than the rank could just as well be a white badge with a number. It
counts only if there is a suit beside the rank, or if the card that covers the rest of it is there, too.

Some tables lay the card of a double, and the second card of a split ace, on its side. So the picture around my
box is read once more, turned either way. Only what has the shape of a card lying down counts: as long as an
upright card of the picture is high, less high than that, and printed as large. Turned around, a mouse pointer
or the writing on a button can look like a rank too, but not on something of that shape.

What this overlooks is found by a second look, as soon as it is known how the cards of this table are printed
(see ``familiar``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..interfaces import FACE_LABELS, Calibration, DetectedCard, FrameObservation, RankModel, Rect, Zone
from .corners import Corner, find_corners
from .familiar import Familiar, Find, same_place
from .patches import cut_patches
from .sheets import Finds, Sheet, Sheets
from .symbols import BLOCK, MIN_PAPER, darkest_in_blocks, darkness_image
from .tens import made_whole

#: Finds that are less likely a rank than this are left out.
LEAST_CHANCE = 0.45
#: How much less clear the index may be than another symbol of the same card and still be the one that counts.
_INDEX_BONUS = 0.3
#: The same for a whole symbol, compared with a part of it that looks like a rank, too.
_WHOLE_BONUS = 0.02
#: A row of pixels is blank if nothing in it is darker than this share of the paper. The next card throws its shadow
#: on the edge of some.
_BLANK = 0.7
#: Of smaller symbols, in pixels, nobody can say whether they are suits.
_LEAST_SUIT = 8
#: How wide a rank can be, compared with its height. What is wider is a rank together with something else.
_WIDEST = {"10": 1.9, "A": 1.4, "K": 1.4, "Q": 1.25, "J": 1.25}
_WIDEST_DIGIT = 1.1
#: And how narrow. Scraps of a card's border can look like a 7. A J can be a mere line.
_NARROWEST, _NARROWEST_DIGIT = {"J": 0.0}, 0.18
#: How many guesses a card keeps for the question to the user.
_GUESSES = 3
#: The edges of two cards that lie flush are found so many pixels apart at most.
_FLUSH = 3
#: What ranks look like when they are upside down, if not like themselves.
_TURNED = {"6": "9", "9": "6"}
#: A card that is read with this chance shows how the others are printed. Below the other one it is worth to look for
#: something at the same place that suits this table better.
_CERTAIN, _DOUBTFUL = 0.97, 0.9
_TEN = FACE_LABELS.index("10")
#: A card that lies on its side is at least so much wider than high.
_ON_ITS_SIDE = 1.15
#: It is looked for where the upright cards leave at least so many blocks of paper in both directions, and so many of
#: the blocks there are blank. Of digits and letters none is.
_LEAST_LEFT, _LEAST_BLANK = 3, 9
#: Next to an upright card it is this long and this high, as shares of how high that one is, and its rank is this
#: large as a share of the other's rank.
_LONG, _HIGH, _SAME_PRINT = (0.85, 1.15), (0.55, 0.85), (0.75, 1.3)
#: A card that is smaller than this share of the largest one belongs to another player. Mine is laid right beside one
#: that is not: no more than so many blocks are between what that one leaves of its paper and that one itself.
_AS_LARGE, _BESIDE = 0.9, 4


@dataclass(frozen=True, slots=True)
class ReadCard(DetectedCard):
    """A detected card, and what else the tracker and the watcher want to know."""

    #: Where the card itself lies, as far as it can be seen.
    face: Rect | None = field(default=None, compare=False)
    #: Where the rank stands in ``picture``, and in ``whole``.
    inset: tuple[int, int] = field(default=(0, 0), compare=False)
    #: All of the card that can be seen, from the same corner on as ``picture``.
    whole: np.ndarray | None = field(default=None, compare=False, repr=False)
    #: The upper left corners of the cards that lie on it, in ``whole``. All to the right and below is theirs.
    laid_on: tuple[tuple[int, int], ...] = field(default=(), compare=False)


@dataclass(frozen=True, slots=True, eq=False)
class _Shape:
    """Something in the corner of a piece of paper, and how it reads."""

    symbol: Corner
    patch: np.ndarray
    #: How likely it is each of the ranks, in the order of ``FACE_LABELS``.
    chances: np.ndarray
    #: Its height, or only that of the upper part if blank paper goes right across it. See ``_rows_of_first_part``.
    rows: int
    #: The next card hides a part of it, and that was filled in for the reading.
    made_whole: bool
    #: Beside it there is something solid that is no rank.
    with_suit: bool

    def moved(self, x: int, y: int) -> _Shape:
        """The same shape so many pixels farther to the right and down."""
        return replace(self, symbol=self.symbol.moved(x, y))


class Recogniser:
    """Cards in single pictures. From one to the next it remembers only how the cards are printed, and what was found
    where nothing has happened since."""

    def __init__(self, calibration: Calibration, model: RankModel) -> None:
        self._calibration = calibration
        self._model = model
        self.forget()

    @property
    def model(self) -> RankModel:
        return self._model

    @model.setter
    def model(self, model: RankModel) -> None:
        self._model = model
        self.forget()  # it may read them differently

    def forget(self) -> None:
        """Another table may come now."""
        self._familiar = Familiar()
        self._sheets = Sheets()
        self._upright: Finds[_Shape] = Finds()
        #: For each way in which a card can lie on its side.
        self._sideways: tuple[Finds[_Shape], ...] = tuple(Finds() for _ in _TURNS)

    def observe(self, frame: np.ndarray, t: float) -> FrameObservation:
        """All face-up cards in a BGR picture, from left to right."""
        dark = darkness_image(frame)
        self._sheets.show(frame, dark)

        def read(shapes: list[tuple[Rect, float]]) -> tuple[np.ndarray, np.ndarray]:
            return self._read(dark, shapes)

        def search(sheets: list[Sheet]) -> Iterator[tuple[Rect, _Shape]]:
            part, where = self._sheets.together(sheets)
            for shape in self._shapes(part, len(frame)):
                shape = shape.moved(where.x, where.y)
                yield shape.symbol.box, shape

        found = self._first_look(self._upright.on(self._sheets, self._sheets.all, search))
        for find in found:
            if find.symbol.sure and find.chance >= _CERTAIN and not find.made_whole:
                self._familiar.learn(dark, find)
        found = [
            replace(find, chances=find.chances * self._familiar.plausible(find.symbol.box.h))
            for find in found
        ]
        clear = [find for find in found if find.chance >= _DOUBTFUL]
        doubtful = [
            find for find in found if LEAST_CHANCE <= find.chance < _DOUBTFUL and not find.symbol.endless
        ]
        known = [find.symbol for find in clear]
        overlooked = self._familiar.overlooked(frame, dark, self._sheets, known, read)
        found = _without_repeats(clear + _likelier(doubtful, overlooked))
        # What shows of a card under the next one of a column has the shape of a card that lies down, and turned,
        # its rank may read as another one. A rank that is read clearly as it stands is not on its side.
        turned = [card for card in self._turned(frame, dark, found) if not _reads_upright(card, found)]
        faces = [find.symbol.face for find in found] + [card.face for card in turned]
        cards = [self._card(frame, find, faces) for find in found]
        cards = [card for card in cards if not any(_meet(card.box, other.box) for other in turned)]
        return FrameObservation(t, tuple(sorted(cards + turned, key=lambda c: (c.box.x, c.box.y))))

    def _turned(self, frame: np.ndarray, dark: np.ndarray, found: list[Find]) -> list[ReadCard]:
        """The cards in my box that lie on their side, if these were ``found`` upright.

        A card is only laid sideways beside others, so without an upright card there is none.
        """
        if not found:
            return []
        upright = frozenset((find.symbol.face.h, find.symbol.box.h) for find in found)
        places = self._left_over(dark, found)
        if not places:
            return []
        height, width = frame.shape[:2]
        cards: list[ReadCard] = []
        for turn, finds in zip(_TURNS, self._sideways, strict=True):

            def search(sheets: list[Sheet], turn: _Turn = turn) -> Iterator[tuple[Rect, _Shape]]:
                part, where = self._sheets.together(sheets)
                there = turn.there(where, frame.shape)
                for shape in self._shapes(cv2.rotate(part, turn.way), height):
                    shape = shape.moved(there.x, there.y)
                    yield turn.back(shape.symbol.box, frame.shape), shape

            for find in self._first_look(finds.on(self._sheets, places, search)):
                box, face = (turn.back(part, frame.shape) for part in (find.symbol.box, find.symbol.face))
                if not find.symbol.sure or not _lies_down(face, find.symbol.box.h, upright):
                    continue
                chances = find.chances * self._familiar.plausible(find.symbol.box.h)
                x, y = box.center
                zone = self._calibration.zone_at(x / width, y / height)
                if chances.max() < LEAST_CHANCE or zone is not Zone.PLAYER:
                    continue
                card = self._turned_card(frame, box, face, chances, find.patch)
                same = [c for c in cards if _meet(c.box, card.box)]
                if all(card.confidence > c.confidence for c in same):
                    cards = [c for c in cards if c not in same] + [card]
        return cards

    def _left_over(self, dark: np.ndarray, found: list[Find]) -> list[Sheet]:
        """The pieces of paper on which there is so much more than these upright cards that one of mine can lie there
        on its side."""
        paper = self._sheets.paper.astype(np.uint8)
        for face in (find.symbol.face for find in found):
            # It can seem too wide: the paper of a card that lies on it goes on where its own ends.
            right = face.x + min(face.w, round(_HIGH[1] * face.h))
            top, left = max(0, face.y // BLOCK - 1), max(0, face.x // BLOCK - 1)
            paper[top : face.bottom // BLOCK + 2, left : right // BLOCK + 2] = 0
        paper = cv2.erode(paper, np.ones((_LEAST_LEFT, _LEAST_LEFT), np.uint8))
        number, parts, boxes, _ = cv2.connectedComponentsWithStats(paper, connectivity=8)
        blank = np.bincount(parts[darkest_in_blocks(dark) >= MIN_PAPER], minlength=number)
        high = max(find.symbol.face.h for find in found)
        mine, others = self._as_large_as_mine(found, dark.shape)
        places = [
            place
            for n, box in enumerate(boxes[1:, :4].tolist(), start=1)
            if blank[n] >= _LEAST_BLANK
            and self._can_be_mine(place := Rect(*(BLOCK * v for v in box)), high, dark.shape)
            # It is laid beside one of mine. The cards of another player who has many of them, pushed so close together
            # that little of each can be seen, leave a lot of paper, too.
            and (_is_beside(place, mine) or not _is_beside(place, others))
        ]
        # Its rank is on the same piece, and in my box.
        mine = self._my_box(dark.shape)
        return [
            sheet
            for sheet in self._sheets.all
            if any(sheet.reaches(place) for place in places) and sheet.reaches(mine)
        ]

    def _my_box(self, shape: tuple[int, int]) -> Rect:
        """All the pixels of it, in a picture of this height and width."""
        height, width = shape
        left, top, right, bottom = self._calibration.player_zone
        x, y = math.floor(left * width), math.floor(top * height)
        return Rect(x, y, math.ceil(right * width) - x, math.ceil(bottom * height) - y)

    def _as_large_as_mine(self, found: list[Find], shape: tuple[int, int]) -> tuple[list[Rect], list[Rect]]:
        """Which of these cards can be mine, by how large they are, and which are surely not?

        Mine are the largest ones, or all are of one size. Where they lie says less: the box that the user has drawn may
        end anywhere between them. What has not the shape of an upright card is neither: a card on its side may read as
        something, too.
        """
        height, width = shape
        dealers, rest = [], []
        for box, face in ((find.symbol.box, find.symbol.face) for find in found):
            zone = self._calibration.zone_at(box.center[0] / width, box.center[1] / height)
            (dealers if zone is Zone.DEALER else rest).append(face)
        whole = [face for face in rest if _HIGH[0] * face.h <= face.w <= _HIGH[1] * face.h]
        high = _AS_LARGE * max((face.h for face in whole or rest), default=0)
        others = [*dealers, *(face for face in rest if face.h < high)]
        return [face for face in rest if face.h >= high], [f for f in others if f.w <= _HIGH[1] * f.h]

    def _can_be_mine(self, place: Rect, far: int, shape: tuple[int, int]) -> bool:
        """Can this be a part of a card with its rank in my box, if that is no ``far``ther away?"""
        height, width = shape
        corners = [(x / width, y / height) for x in (place.x, place.right) for y in (place.y, place.bottom)]
        if all(self._calibration.zone_at(*corner) is Zone.DEALER for corner in corners):
            return False  # such as the back of the dealer's other card
        mine = self._my_box(shape)
        return (
            place.x - far <= mine.right
            and place.right + far >= mine.x
            and place.y - far <= mine.bottom
            and place.bottom + far >= mine.y
        )

    def _turned_card(
        self, frame: np.ndarray, box: Rect, face: Rect, chances: np.ndarray, patch: np.ndarray
    ) -> ReadCard:
        best = np.argsort(-chances, kind="stable")[:_GUESSES]
        left, top = max(0, face.x - 2), max(0, face.y - 2)
        whole = frame[top : face.bottom, left : face.right].copy()
        return ReadCard(
            box=box,
            label=FACE_LABELS[best[0]],
            confidence=float(chances[best[0]]),
            zone=Zone.PLAYER,
            candidates=tuple((FACE_LABELS[n], float(chances[n])) for n in best),
            patch=patch,
            picture=whole,
            face=face,
            inset=(box.x - left, box.y - top),
            whole=whole,
            turned=True,
        )

    def _first_look(self, shapes: list[_Shape]) -> list[Find]:
        """The cards that can be found without knowing the table."""
        if not shapes:
            return []
        symbols, chances = [shape.symbol for shape in shapes], np.stack([shape.chances for shape in shapes])
        chosen = _clearest(shapes, chances.max(axis=1))
        chosen = _without_second_index(symbols, chosen, chances.argmax(axis=1))
        chosen = _without_pictures(symbols, chosen)
        beside_suits = [shape.symbol.box for shape in shapes if shape.with_suit]
        with_suit = {n for n in chosen if any(_same_symbol(box, symbols[n].box) for box in beside_suits)}
        chosen = _with_neighbours(symbols, chosen, with_suit)
        return [
            Find(symbols[n], shapes[n].patch, chances[n], made_whole=shapes[n].made_whole) for n in chosen
        ]

    def _shapes(self, frame: np.ndarray, height: int) -> list[_Shape]:
        """Everything in the corners of cards, in a part of a picture of this height."""
        dark = darkness_image(frame)
        symbols = find_corners(
            frame, dark, lambda some: self._read(dark, some)[1].max(axis=1) >= LEAST_CHANCE, height
        )
        if not symbols:
            return []
        patches, chances = self._read(dark, [(s.box, s.paper) for s in symbols])
        tens, with_suit = self._covered_tens(dark, symbols, patches, chances), self._with_suit(dark, symbols)
        return [
            _Shape(
                symbol,
                patches[n],
                chances[n],
                rows=_rows_of_first_part(dark, symbol),
                made_whole=n in tens,
                with_suit=n in with_suit,
            )
            for n, symbol in enumerate(symbols)
        ]

    def _covered_tens(
        self, dark: np.ndarray, symbols: list[Corner], patches: np.ndarray, chances: np.ndarray
    ) -> set[int]:
        """Reads each symbol that looks like no rank once more, if it may be a 10 with the next card on its 0.

        Changes the patches and chances of those that are, and tells which ones. A K that looks like one is left alone:
        the covered arms of some would make a 0, too.
        """
        found = set()
        for n in np.flatnonzero(chances.max(axis=1) < LEAST_CHANCE):
            symbol = symbols[n]
            for edge in {s.face.x for s in symbols if symbol.sure and _cuts_off(s, symbol)}:
                picture, places = made_whole(dark, symbol.box, edge, symbol.paper)
                if not places:
                    continue
                as_tens, likely = self._read(picture, [(place, symbol.paper) for place in places])
                best = likely[:, _TEN].argmax()
                if likely[best, _TEN] >= max(_DOUBTFUL, chances[n, _TEN]):
                    patches[n], chances[n] = as_tens[best], likely[best]
                    found.add(int(n))
        return found

    def _read(self, dark: np.ndarray, symbols: list[tuple[Rect, float]]) -> tuple[np.ndarray, np.ndarray]:
        """The patch of each symbol, and how likely it shows each of the ranks, in the order of ``FACE_LABELS``.

        A symbol is given by its place and the brightness of its paper. The same one often comes several times.
        """
        different = {symbol: n for n, symbol in enumerate(dict.fromkeys(symbols))}
        patches = cut_patches(dark, list(different))
        labels = tuple(self._model.labels)
        chances = self._model.predict_proba(patches)[:, [labels.index(label) for label in FACE_LABELS]]
        shapes = np.array([(box.w - 1) / box.h for box, _ in different])
        widest = np.array([_WIDEST.get(label, _WIDEST_DIGIT) for label in FACE_LABELS])
        narrowest = np.array([_NARROWEST.get(label, _NARROWEST_DIGIT) for label in FACE_LABELS])
        chances = np.where((shapes[:, None] <= widest) & (shapes[:, None] >= narrowest), chances, 0.0)
        numbers = [different[symbol] for symbol in symbols]
        return patches[numbers], chances[numbers]

    def _with_suit(self, dark: np.ndarray, symbols: list[Corner]) -> set[int]:
        """Those beside which there is a suit: something solid that is no rank.

        If the paper ends right behind it, it can as well be half a digit, cut off by the edge of a chip.
        """
        suits = [
            (n, (s.beside, s.paper))
            for n, s in enumerate(symbols)
            if s.beside is not None
            and s.beside.h >= _LEAST_SUIT
            and s.face.right >= s.beside.right + 0.2 * s.beside.w
        ]
        if not suits:
            return set()
        _, chances = self._read(dark, [suit for _, suit in suits])
        return {n for (n, _), chance in zip(suits, chances.sum(axis=1), strict=True) if chance < 0.1}

    def _card(self, frame: np.ndarray, find: Find, faces: list[Rect]) -> ReadCard:
        symbol, chances = find.symbol, find.chances
        height, width = frame.shape[:2]
        x, y = symbol.box.center
        best = np.argsort(-chances, kind="stable")[:_GUESSES]
        # The card's corner with rank and suit, for showing it to the user.
        left, top = max(0, symbol.face.x - 2), max(0, symbol.face.y - 2)
        right, bottom = symbol.box.right + symbol.box.h, symbol.box.bottom + round(1.4 * symbol.box.h)
        # Copies, because a view would keep the whole frame alive.
        picture = frame[top:bottom, left:right].copy()
        whole = frame[top : symbol.face.bottom, left : symbol.face.right].copy()
        return ReadCard(
            box=symbol.box,
            label=FACE_LABELS[best[0]],
            confidence=float(chances[best[0]]),
            zone=self._calibration.zone_at(x / width, y / height),
            candidates=tuple((FACE_LABELS[n], float(chances[n])) for n in best),
            patch=find.patch,
            picture=picture,
            face=symbol.face,
            inset=(symbol.box.x - left, symbol.box.y - top),
            whole=whole,
            laid_on=tuple((f.x - left, f.y - top) for f in faces if _lies_on(f, symbol.face)),
        )


def _reads_upright(card: ReadCard, found: list[Find]) -> bool:
    """Is what is taken for a card on its side read at least as clearly without turning it?"""
    enough = max(card.confidence, _DOUBTFUL)
    return any(find.chance >= enough and _meet(card.box, find.symbol.box) for find in found)


@dataclass(frozen=True, slots=True)
class _Turn:
    """A way to turn the picture, so that cards on their side stand upright in it."""

    way: int
    #: Where a part of the turned picture is in the picture of this shape itself, and the other way round.
    back: Callable[[Rect, tuple[int, ...]], Rect]
    there: Callable[[Rect, tuple[int, ...]], Rect]


_TURNS = (
    _Turn(
        cv2.ROTATE_90_CLOCKWISE,
        back=lambda part, shape: Rect(part.y, shape[0] - part.right, part.h, part.w),
        there=lambda part, shape: Rect(shape[0] - part.bottom, part.x, part.h, part.w),
    ),
    _Turn(
        cv2.ROTATE_90_COUNTERCLOCKWISE,
        back=lambda part, shape: Rect(shape[1] - part.bottom, part.x, part.h, part.w),
        there=lambda part, shape: Rect(part.y, shape[1] - part.right, part.h, part.w),
    ),
)


def _lies_down(face: Rect, rank: int, upright: frozenset[tuple[int, int]]) -> bool:
    """Has what shows of this card the shape of one of the upright cards, laid on its side?

    ``face`` is in the picture itself, ``rank`` is how high the rank is as printed, so across the picture.
    """
    return face.w >= _ON_ITS_SIDE * face.h and any(
        _LONG[0] * high <= face.w <= _LONG[1] * high
        and _HIGH[0] * high <= face.h <= _HIGH[1] * high
        and _SAME_PRINT[0] * other <= rank <= _SAME_PRINT[1] * other
        for high, other in upright
    )


def _is_beside(place: Rect, faces: list[Rect]) -> bool:
    far = _BESIDE * BLOCK
    return any(
        _meet(Rect(face.x - far, face.y - far, face.w + 2 * far, face.h + 2 * far), place) for face in faces
    )


def _meet(a: Rect, b: Rect) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


def _lies_on(card: Rect, other: Rect) -> bool:
    """Does the card cover a part of the other one? Cards are laid to the right of each other, or downwards."""
    across, down = card.x - other.x, card.y - other.y
    after = across > _FLUSH or (abs(across) <= _FLUSH and down > _FLUSH)
    return after and card.x < other.right and card.y < other.bottom and other.y < card.bottom


def _rows_of_first_part(dark: np.ndarray, symbol: Corner) -> int:
    """How many rows of pixels a symbol has until blank paper goes right across it, with more ink below.

    All of them, if it is a single piece. Its edges may be blurred, though.
    """
    box = symbol.box
    ink = np.flatnonzero(dark[box.y : box.bottom, box.x : box.right].min(axis=1) < _BLANK * symbol.paper)
    ends = ink[:-1][np.diff(ink) > 1]
    return int(ends[0]) + 1 if len(ends) else box.h


def _clearest(shapes: list[_Shape], clearness: np.ndarray) -> list[int]:
    """The finds that look most like a rank, one for each place and card corner."""
    kept: list[int] = []
    for n in np.argsort(-clearness, kind="stable"):
        if clearness[n] < LEAST_CHANCE:
            break
        rivals = [k for k in kept if _same_card(shapes[n].symbol, shapes[k].symbol)]
        if not rivals:
            kept.append(int(n))
        elif all(clearness[n] + _bonus(shapes[n], shapes[k]) > clearness[k] for k in rivals):
            kept = [k for k in kept if k not in rivals] + [int(n)]
    return kept


def _bonus(shape: _Shape, other: _Shape) -> float:
    """How much less clear ``shape`` may be than ``other``, which belongs to the same card, and still win."""
    symbol, rival = shape.symbol, other.symbol
    a, b = symbol.box, rival.box
    if _frames(symbol, rival) or _frames(rival, symbol):
        return 1.0 if _frames(rival, symbol) else -1.0
    if a.right <= b.x + 1 or b.right <= a.x + 1 or a.bottom <= b.y + 1 or b.bottom <= a.y + 1:
        # Two symbols. Court cards often show their letter a second time in the middle, on the same paper.
        first = a.x + a.y < b.x + b.y and a.x > rival.face.x and a.y >= rival.face.y
        return _INDEX_BONUS if first else 0.0
    # One is a part of the other. The upper half of a 3 can look like a Q. But a rank joined with its suit by a shadow
    # is no better than the rank by itself.
    larger, smaller = (shape, other) if a.h > b.h else (other, shape)
    if not 1.2 * smaller.symbol.box.h < larger.symbol.box.h <= 3 * smaller.symbol.box.h:
        return 0.0
    whole = smaller if _is_first_of_two(smaller, larger) else larger
    return _WHOLE_BONUS if shape is whole else 0.0


def _is_first_of_two(part: _Shape, shape: _Shape) -> bool:
    """Does blank paper go right across the larger one where the smaller one ends?"""
    box = shape.symbol.box
    return shape.rows < box.h and abs(box.y + shape.rows - part.symbol.box.bottom) <= 1


def _frames(outer: Corner, inner: Corner) -> bool:
    """Does the larger symbol contain the card's corner with the smaller one? Then it is the card's border.

    That runs along the whole card. A rank has a part that seems to stand in a corner sometimes, too.
    """
    a, b, face = outer.box, inner.box, inner.face
    starts_there = a.x <= face.x + 1 and a.y <= face.y + 1 and a.x + 2 <= b.x and a.y + 2 <= b.y
    contains = a.right >= b.right and a.bottom >= b.bottom
    goes_on = a.right >= face.right - 3 or a.bottom >= face.bottom - 3
    return inner.sure and starts_there and contains and goes_on


def _likelier(doubtful: list[Find], overlooked: list[Find]) -> list[Find]:
    """All of these, but where both have found something, only what is more likely.

    Cutting off a part of a rank does not make it any clearer. The left half of a 3 can look like a J.
    """
    whole = [
        find
        for find in overlooked
        if not any(_is_left_part(find.symbol.box, other.symbol.box) for other in doubtful)
    ]
    kept: list[Find] = []
    for find in sorted((*doubtful, *whole), key=lambda find: -find.chance):
        if not any(same_place(find.symbol, other.symbol) for other in kept):
            kept.append(find)
    return kept


def _is_left_part(part: Rect, symbol: Rect) -> bool:
    same = max(abs(part.x - symbol.x), abs(part.y - symbol.y), abs(part.bottom - symbol.bottom)) <= 1
    return same and symbol.right - part.right > max(1, 0.1 * symbol.w)


def _without_repeats(finds: list[Find]) -> list[Find]:
    """The cards without what only repeats the rank of one, in one of its other corners or further down.

    Next to a line in the picture of a court card, or at the card's left edge, that can look like another card.
    But another card would hide a part of the first one.
    """

    def repeats(find: Find, card: Find) -> bool:
        (a, face), (b, other) = ((f.symbol.box, f.symbol.face) for f in (card, find))
        same, turned = find.label == card.label, find.label == _TURNED.get(card.label, card.label)
        if not (same or turned) or not (b.right <= face.right and b.bottom <= face.bottom):
            return False
        in_the_corner = abs(other.y - face.y) <= _FLUSH and face.right - b.right <= a.x - face.x + 4
        if card.symbol.supposed and not find.symbol.supposed:
            in_the_corner &= other.right <= face.right + _FLUSH  # or it is a card that lies on it
        further_down = b.y >= a.bottom and abs(other.x - face.x) <= 1 and other.bottom <= face.bottom + 1
        # The lower corner is the upper one turned upside down.
        at_the_end = abs((face.bottom - b.bottom) - (a.y - face.y)) <= 2 + 0.1 * a.h
        return (same and b.x > a.x and (in_the_corner or further_down)) or (
            turned and further_down and at_the_end
        )

    return [find for find in finds if not any(repeats(find, card) for card in finds if card is not find)]


def _same_card(a: Corner, b: Corner) -> bool:
    """Two finds that cannot be the ranks of two different cards."""
    wide = min(a.box.right, b.box.right) - max(a.box.x, b.box.x)
    high = min(a.box.bottom, b.box.bottom) - max(a.box.y, b.box.y)
    if wide > 0 and high > 0 and wide * high > 0.2 * min(a.box.w * a.box.h, b.box.w * b.box.h):
        return True
    return abs(a.face.x - b.face.x) <= 4 and abs(a.face.y - b.face.y) <= 4


def _without_second_index(symbols: list[Corner], chosen: list[int], labels: np.ndarray) -> list[int]:
    """Some cards show their rank in both upper corners. Left of the second one the paper ends at the first.

    In a fan of equal cards a rank can stand there, too. But then it is as far from the edge as the first.
    """

    def is_second(n: int, k: int) -> bool:
        a, b, edge = symbols[k].box, symbols[n].box, symbols[n].face.x
        slack = 2 + 0.1 * a.h
        return (
            labels[n] == labels[k]
            and abs(a.right - edge) <= 2
            and abs(a.y - b.y) <= slack
            and abs(a.h - b.h) <= slack
            and abs((b.x - edge) - (a.x - symbols[k].face.x)) > slack
        )

    return [n for n in chosen if not any(is_second(n, k) for k in chosen if k != n)]


def _without_pictures(symbols: list[Corner], chosen: list[int]) -> list[int]:
    """Lines and flowers in the picture of a court card can look like a rank, too.

    A card that lies on another one has a rank of about the same size, and it is moved a little to the right or
    downwards. If it is far down on the right side, there are cards in between, or else it can be seen as a whole.
    """
    if not chosen:
        return []
    # How large the cards are is seen best where there is the least print.
    wide, high = (
        max(size) for size in zip(*((symbols[n].face.w, symbols[n].face.h) for n in chosen), strict=True)
    )

    def fits(n: int, k: int) -> bool:
        a, b, face = symbols[k], symbols[n], symbols[n].face
        across, down = (face.x - a.face.x) / wide, (face.y - a.face.y) / high
        as_a_whole = face.w >= 0.6 * wide or face.h >= 0.6 * high
        return 0.6 <= b.box.h / a.box.h <= 1.65 and (as_a_whole or across <= 0.4 or down <= 0.3)

    cards: list[int] = []
    # What is printed on a card comes after the card itself in this order.
    for n in sorted(chosen, key=lambda n: symbols[n].face.x + symbols[n].face.y):
        face = symbols[n].face
        under = [
            k
            for k in cards
            if _FLUSH < face.x - symbols[k].face.x <= wide - face.w + _FLUSH
            and _FLUSH < face.y - symbols[k].face.y <= high - face.h + _FLUSH
        ]
        if not under or any(fits(n, k) for k in under):
            cards.append(n)
    return [n for n in chosen if n in cards]


def _with_neighbours(symbols: list[Corner], chosen: list[int], with_suit: set[int]) -> list[int]:
    """Drops narrow strips unless they have a suit or end where another card begins."""

    # The same symbol is often found several times. It is enough if one of these finds could see the card. But half
    # of the number in the middle of a chip has more paper on its right, too.
    def is_sure(box: Rect) -> bool:
        return any(
            s.sure and _same_symbol(s.box, box) and not (s.leaning and s.box.right + 1 < box.right)
            for s in symbols
        )

    sure = [n for n in chosen if n in with_suit or is_sure(symbols[n].box)]
    doubtful = [n for n in chosen if n not in sure]
    while found := [n for n in doubtful if any(_covers(symbols[k], symbols[n]) for k in sure)]:
        sure += found
        doubtful = [n for n in doubtful if n not in found]
    return sure


def _same_symbol(a: Rect, b: Rect) -> bool:
    slack = 2 + 0.1 * a.h
    sides = (a.x - b.x, a.y - b.y, a.right - b.right, a.bottom - b.bottom)
    return all(abs(side) <= slack for side in sides)


def _cuts_off(card: Corner, rank: Corner) -> bool:
    """Is this a card whose left edge goes through the other symbol, so that only a part of that can be seen?"""
    slack = 2 + 0.1 * rank.box.h  # its corner is round
    return (
        card.sure
        and -slack <= card.face.x - rank.box.right <= 3
        and card.face.y <= rank.box.y + 2
        and card.face.bottom >= rank.box.bottom
        and 0.67 <= card.box.h / rank.box.h <= 1.5
    )


def _covers(card: Corner, strip: Corner) -> bool:
    """Is this a card of the same kind whose upper or left edge lies where the strip ends?"""
    slack = 2 + 0.12 * strip.box.h
    left, middle, top = (
        abs(a - b)
        for a, b in zip(
            *((s.box.x - s.face.x, s.box.center[0] - s.face.x, s.box.y - s.face.y) for s in (card, strip)),
            strict=True,
        )
    )
    alike = (
        0.67 <= card.box.h / strip.box.h <= 1.5  # the tail of a Q or J makes it higher
        and min(left, middle) <= slack  # ranks of different widths stand flush left or in the middle
        and top <= slack
        and abs(card.paper - strip.paper) <= 0.08 * strip.paper
    )
    across, down = card.face.x - strip.face.x, card.face.y - strip.face.y
    wide = max(strip.box.w, strip.box.h)
    above_it = (
        -5 <= card.face.y - strip.face.bottom <= 8
        and -6 <= across <= 1.5 * wide
        and strip.face.w >= 0.6 * card.face.w  # above the next card the whole width is free
    )
    beside_it = -5 <= card.face.x - strip.face.right <= 8 and abs(down) <= 3
    return alike and (above_it or beside_it)
