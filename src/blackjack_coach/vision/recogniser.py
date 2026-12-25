"""Reads one picture of the table: which face-up cards are there, and where.

Everything the detector finds in card corners is cut out, brought to a standard form and shown to the
classifier, all at once. One card usually gives several finds: "1", "0" and "10", or a rank with and without
its suit. Of those that share a place or a card corner only the clearest is kept.

A piece of card that shows little more than the rank could just as well be a white badge with a number. It
counts only if there is a suit beside the rank, or if the card that covers the rest of it is there, too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..interfaces import FACE_LABELS, Calibration, DetectedCard, FrameObservation, RankModel, Rect
from .corners import Corner, find_corners
from .patches import cut_patches
from .symbols import darkness_image

#: Finds that are less likely a rank than this are left out.
LEAST_CHANCE = 0.45
#: How much less clear the index may be than another symbol of the same card and still be the one that counts.
_INDEX_BONUS = 0.3
#: The same for a whole symbol, compared with a part of it that looks like a rank, too.
_WHOLE_BONUS = 0.02
#: Of smaller symbols, in pixels, nobody can say whether they are suits.
_LEAST_SUIT = 8
#: How wide a rank can be, compared with its height. What is wider is a rank together with something else.
_WIDEST = {"10": 1.9, "A": 1.4, "K": 1.4, "Q": 1.25, "J": 1.25}
_WIDEST_DIGIT = 1.1
#: How many guesses a card keeps for the question to the user.
_GUESSES = 3
#: The edges of two cards that lie flush are found so many pixels apart at most.
_FLUSH = 3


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


class Recogniser:
    """Cards in single pictures. Knows nothing about what was on the table before."""

    def __init__(self, calibration: Calibration, model: RankModel) -> None:
        self._calibration = calibration
        self.model = model

    def observe(self, frame: np.ndarray, t: float) -> FrameObservation:
        """All face-up cards in a BGR picture, from left to right."""
        dark = darkness_image(frame)
        symbols = find_corners(
            frame, dark, lambda shapes: self._read(dark, shapes)[1].max(axis=1) >= LEAST_CHANCE
        )
        if not symbols:
            return FrameObservation(t, ())
        patches, chances = self._read(dark, [(s.box, s.paper) for s in symbols])
        chosen = _clearest(symbols, chances.max(axis=1))
        chosen = _without_second_index(symbols, chosen, chances.argmax(axis=1))
        chosen = _without_suits(symbols, chosen)
        chosen = _without_pictures(symbols, chosen)
        chosen = _with_neighbours(symbols, chosen, self._with_suit(dark, symbols, chosen))
        faces = [symbols[n].face for n in chosen]
        cards = [self._card(frame, symbols[n], patches[n], chances[n], faces) for n in chosen]
        return FrameObservation(t, tuple(sorted(cards, key=lambda c: (c.box.x, c.box.y))))

    def _read(self, dark: np.ndarray, symbols: list[tuple[Rect, float]]) -> tuple[np.ndarray, np.ndarray]:
        """The patch of each symbol, and how likely it shows each of the ranks, in the order of ``FACE_LABELS``.

        A symbol is given by its place and the brightness of its paper. The same one often comes several times.
        """
        different = {symbol: n for n, symbol in enumerate(dict.fromkeys(symbols))}
        patches = cut_patches(dark, list(different))
        labels = tuple(self.model.labels)
        chances = self.model.predict_proba(patches)[:, [labels.index(label) for label in FACE_LABELS]]
        shapes = np.array([(box.w - 1) / box.h for box, _ in different])
        widest = np.array([_WIDEST.get(label, _WIDEST_DIGIT) for label in FACE_LABELS])
        chances = np.where(shapes[:, None] <= widest, chances, 0.0)
        numbers = [different[symbol] for symbol in symbols]
        return patches[numbers], chances[numbers]

    def _with_suit(self, dark: np.ndarray, symbols: list[Corner], chosen: list[int]) -> set[int]:
        """Those of the chosen finds beside which there is a suit: something solid that is no rank.

        If the paper ends right behind it, it can as well be half a digit, cut off by the edge of a chip.
        """
        beside = [
            (n, s)
            for n in chosen
            for s in symbols
            if s.beside is not None
            and s.beside.h >= _LEAST_SUIT
            and s.face.right >= s.beside.right + 0.5 * s.beside.w
            and _same_symbol(s.box, symbols[n].box)
        ]
        if not beside:
            return set()
        _, chances = self._read(dark, [(s.beside, s.paper) for _, s in beside])
        return {n for (n, _), chance in zip(beside, chances.sum(axis=1), strict=True) if chance < 0.1}

    def _card(
        self, frame: np.ndarray, symbol: Corner, patch: np.ndarray, chances: np.ndarray, faces: list[Rect]
    ) -> ReadCard:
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
            patch=patch,
            picture=picture,
            face=symbol.face,
            inset=(symbol.box.x - left, symbol.box.y - top),
            whole=whole,
            laid_on=tuple((f.x - left, f.y - top) for f in faces if _lies_on(f, symbol.face)),
        )


def _lies_on(card: Rect, other: Rect) -> bool:
    """Does the card cover a part of the other one? Cards are laid to the right of each other, or downwards."""
    across, down = card.x - other.x, card.y - other.y
    after = across > _FLUSH or (abs(across) <= _FLUSH and down > _FLUSH)
    return after and card.x < other.right and card.y < other.bottom and other.y < card.bottom


def _clearest(symbols: list[Corner], clearness: np.ndarray) -> list[int]:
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


def _bonus(symbol: Corner, rival: Corner) -> float:
    """How much less clear ``symbol`` may be than ``rival``, which belongs to the same card, and still win."""
    a, b = symbol.box, rival.box
    if _frames(symbol, rival) or _frames(rival, symbol):
        return 1.0 if _frames(rival, symbol) else -1.0
    if a.right <= b.x + 1 or b.right <= a.x + 1 or a.bottom <= b.y + 1 or b.bottom <= a.y + 1:
        # Two symbols. Court cards often show their letter a second time in the middle.
        return _INDEX_BONUS if a.x + a.y < b.x + b.y else 0.0
    # One is a part of the other. The upper half of a 3 can look like a Q.
    return _WHOLE_BONUS if 1.2 * b.h < a.h <= 3 * b.h else 0.0


def _frames(outer: Corner, inner: Corner) -> bool:
    """Does the larger symbol contain the card's corner with the smaller one? Then it is the card's border."""
    a, b, face = outer.box, inner.box, inner.face
    starts_there = a.x <= face.x + 1 and a.y <= face.y + 1 and a.x + 2 <= b.x and a.y + 2 <= b.y
    return inner.sure and starts_there and a.right >= b.right and a.bottom >= b.bottom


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


def _without_suits(symbols: list[Corner], chosen: list[int]) -> list[int]:
    """A club without its stem looks like an ace, and the lower end of the rank above it like the edge of a card.

    In a cascade the next card can begin there, too. But then the card above ends there, and the ranks are of
    about the same size.
    """

    def is_suit(n: int, k: int) -> bool:
        rank, suit = symbols[k], symbols[n]
        return (
            abs(rank.box.bottom - suit.face.y) <= 3
            and rank.box.x < suit.box.right
            and suit.box.x < rank.box.right
            and suit.box.h < 0.8 * rank.box.h
            and abs(rank.face.x - suit.face.x) <= _FLUSH
            and rank.face.bottom > suit.face.y + _FLUSH
        )

    return [n for n in chosen if not any(is_suit(n, k) for k in chosen if k != n)]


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
    # The same symbol is often found several times. It is enough if one of these finds could see the card.
    sure = [
        n
        for n in chosen
        if n in with_suit or any(s.sure and _same_symbol(s.box, symbols[n].box) for s in symbols)
    ]
    doubtful = [n for n in chosen if n not in sure]
    while found := [n for n in doubtful if any(_covers(symbols[k], symbols[n]) for k in sure)]:
        sure += found
        doubtful = [n for n in doubtful if n not in found]
    return sure


def _same_symbol(a: Rect, b: Rect) -> bool:
    slack = 2 + 0.1 * a.h
    sides = (a.x - b.x, a.y - b.y, a.right - b.right, a.bottom - b.bottom)
    return all(abs(side) <= slack for side in sides)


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
