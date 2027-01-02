"""Remembers what the table looks like. So it can tell whether the table can be seen, and where its window has gone.

The user marks the table once, as a part of the screen. But the simulator's window can be moved or minimised, and
other windows can lie over it. What is seen at the chosen place then is not the table, and nothing may be concluded
from it, least of all that the round is over. So it is remembered what the table looks like:

* its *print*: all fine details that are there apart from the cards. It is learned once, when the watching begins.
  What was under a card then is added when it comes to light. Nothing else is, because a window that lies over the
  table for a while is no part of it. But if a card lies where something else was, that was no part of the table
  either, and the place around the card is learned anew. So is the place of what lay there at first and has gone.
  But where a card has lain and the table around it looked as it was learned, that is the table for certain.
* its colours, roughly. On a table with hardly any print, they have to do. If hardly any of them is there any more, but
  its print is, or cards lie there, the table has got another felt, and all of it is learned anew.
* the cards that lie there now.

If the print is not where it was, it is looked for in a wider picture. When the window has been moved, all of the
print is at one other place, and none is left at the old one.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise

import cv2
import numpy as np

from ..interfaces import Rect

#: The table is divided into so many columns and rows, and of each at most so many details are compared.
_COLUMNS, _ROWS = 6, 4
_MOST = 300
#: A detail is a pixel that differs so much from the next one. It is the same if it differs by no more than that.
_EDGE, _SAME = 40, 14
#: A part of the table, or a card, counts if it has so many details. A table has print if so many parts count.
_LEAST, _LEAST_PARTS = 25, 4
#: Less print than that is of use, too, if there are so many parts and all of them are found.
_LITTLE = 2
#: While this share of the print is where it was, the table is, too. The rest may be covered, by cards or by another
#: window. After a move, hardly any of it is still there by chance. If the print is found nowhere else, and more than
#: that is still there, the table has not moved.
_IN_PLACE, _STILL_THERE = 0.2, 0.12
#: If less than that is there from one picture to the next, something has come to lie over the table, or it is another
#: one that has some of its print.
_DOUBTFUL = 0.5
#: A part of the table, or a card, is where so much of its details is.
_FITS = 0.6
#: The window has been moved if so many of all parts and cards are found at another place, and at the old one at most so
#: many of that.
_MOST_OF_IT, _LEFT = 0.6, 0.25
#: With fewer parts than that, the print of those found must fit so well, detail for detail.
_TO_THE_LETTER = 0.65
#: Some simulators darken the table for a message. Then every step in brightness gets smaller, but at most by so much,
#: and that share of them is still there. If they get larger by so much, the table was dark before.
_FAINTEST, _FAINT, _BRIGHTER = 0.25, 0.4, 1.3
#: No message is shown for so many seconds. A table that stays dark for longer has got another look.
_FOR_A_MESSAGE = 30.0
#: The colours are compared in squares of so many pixels, and are the same if they differ by no more than that.
_CELL, _SAME_COLOUR = 24, 12
#: They speak for the table if so many are the same, and they outweigh a print that has gone, if so many are. At least
#: so many must be known.
_COLOURED, _SURELY_COLOURED, _LEAST_COLOURS = 0.5, 0.8, 0.1
#: The table has got another felt if so many of its squares do not have their colour, and the outlines of so much of the
#: print there are where they were. Or if cards lie there, and no more than that of its border is new.
_ANOTHER_FELT, _OUTLINES, _NEW_EDGES = 0.7, 0.65, 0.15
#: Whatever its colours are, this is the table if the outlines of so much of all its print are there.
_ALL_OUTLINES = 0.6
#: Something lies where a card was if so many of its squares, at least so many, do not have the colour of the table.
_LAID_OVER, _LEAST_CELLS = 0.5, 2
#: The shadow of a card reaches so far, in heights of the card.
_SHADOW = 0.12
#: The first search is done at a quarter of the size, for so many squares of this side. A square can look much the same
#: in several places, such as the edge of a card, so each names so many. The best of all places are looked at closely.
_SCALE, _SQUARES, _SIDE = 4, 10, 32
_ALIKE, _PLACES, _BEST = 0.7, 8, 5
#: That is done with only so many details.
_ROUGHLY = 1000
#: What was learned about the place around a card is wrong if so much of it looks different.
_WRONG = 0.7
#: Something that lay over the table when it was learned has gone if its edge has gone, with at least so many pairs of
#: squares on both sides of it. Of all the pairs around that place it must be this share, and for each so many at most
#: may have got an edge since then.
_LEAST_OF_AN_EDGE, _MOST_OF_THE_EDGE, _OTHER_EDGE = 6, 0.5, 0.7
#: A square is the same to the letter if so much of it is.
_UNCHANGED = 0.98
#: What comes to light is the table if the bare table around it, so many squares wide, looks as it was learned. At
#: most this share of it may differ, such as for chips and the totals of hands.
_AROUND, _ODD_AROUND = 2, 0.2
#: What lies around a hand is the table if so much of it is one even stretch.
_ALL_AROUND = 0.7
#: A card throws a shadow, so it can seem to be so many times its size.
_CARD_AND_SHADOW = 1.25
#: How often it is noted what the table looks like, in seconds.
_EVERY = 1.0


@dataclass(frozen=True, slots=True, eq=False)
class TableLook:
    """What a table looks like without cards. Kept in a file, it tells on another day which table it is."""

    picture: np.ndarray  # BGR
    #: Not known is what a card or one of our own windows has always covered.
    known: np.ndarray

    def as_png(self) -> bytes:
        """What is not known is transparent."""
        known = self.known.astype(np.uint8) * 255
        ok, content = cv2.imencode(".png", np.dstack([self.picture, known]))
        if not ok:
            raise ValueError("The picture of the table could not be written")
        return content.tobytes()

    @classmethod
    def from_png(cls, content: bytes) -> TableLook | None:
        """None if that is not such a picture."""
        try:
            picture = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
        except cv2.error:
            return None
        if picture is None or picture.dtype != np.uint8 or picture.ndim != 3 or picture.shape[2] != 4:
            return None
        return cls(picture[:, :, :3].copy(), picture[:, :, 3] > 0)


@dataclass(frozen=True, slots=True, eq=False)
class _Details:
    """The fine details of a picture: where they are, how bright, and in which part of the table."""

    y: np.ndarray
    x: np.ndarray
    #: Where the pixel is that it is compared with: above it or to the left.
    up: np.ndarray
    left: np.ndarray
    #: How bright both are.
    grey: np.ndarray
    beside: np.ndarray
    part: np.ndarray

    @property
    def parts(self) -> int:
        """How many parts of the table have enough of them."""
        return int((np.bincount(self.part, minlength=1) >= _LEAST).sum())

    def outside(self, places: np.ndarray) -> _Details:
        """Only those that are in none of these places."""
        some = ~places[self.y, self.x]
        return _Details(*(getattr(self, name)[some] for name in self.__slots__))

    def fewer(self, number: int) -> _Details:
        """Only every so manieth of them."""
        some = np.s_[:: max(1, len(self.y) // number)]
        return _Details(*(getattr(self, name)[some] for name in self.__slots__))

    def compare(
        self,
        picture: np.ndarray,
        hidden: np.ndarray,
        dx: int = 0,
        dy: int = 0,
        *,
        faint: bool = False,
        either_way: bool = False,
    ) -> _Compared:
        """How much of it is there after such a move? If it may be ``faint``, only the direction of each step in
        brightness counts, or not even that."""
        y, x = self.y + dy, self.x + dx
        seen = np.nonzero((y > 0) & (x > 0) & (y < picture.shape[0]) & (x < picture.shape[1]))[0]
        seen = seen[~hidden[y[seen], x[seen]]]
        y, x, upright = y[seen], x[seen], self.left[seen] == 1
        here = picture[y, x].astype(np.int16)
        beside = picture[y - self.up[seen], x - self.left[seen]].astype(np.int16)
        if faint:
            step, now = self.grey[seen] - self.beside[seen], here - beside
            same = (np.abs(now) if either_way else now * np.sign(step)) >= _FAINTEST * np.abs(step)
        else:
            same = np.abs(here - self.grey[seen]) <= _SAME
            same &= np.abs(beside - self.beside[seen]) <= _SAME
        return _Compared(same, upright, self.part[seen], seen)

    def lit(self, picture: np.ndarray, hidden: np.ndarray) -> float:
        """How much of it is there, to the letter, if all of it was darker before? By how much is what most of those say
        that are there."""
        found = self.compare(picture, hidden, faint=True)
        if not found.same.any():
            return 0.0
        y, x, up, left = (values[found.seen] for values in (self.y, self.x, self.up, self.left))
        then = np.stack([self.grey[found.seen], self.beside[found.seen]])
        now = np.stack([picture[y, x], picture[y - up, x - left]]).astype(np.float32)
        steps = [np.abs(a - b)[found.same] for a, b in (now, then)]
        times = float(np.median(steps[0] / np.maximum(1, steps[1])))
        same = (np.abs(now - np.minimum(255, times * then)) <= _SAME).all(axis=0)
        return replace(found, same=same).share if times >= _BRIGHTER else 0.0

    def brighter(self, picture: np.ndarray) -> float:
        """How much larger the steps in brightness are in this picture of the same place."""
        now = picture[self.y, self.x].astype(np.int16) - picture[self.y - self.up, self.x - self.left]
        then = self.grey - self.beside
        return float(np.median(now * np.sign(then) / np.maximum(1, np.abs(then)))) if len(now) else 1.0


@dataclass(frozen=True, slots=True, eq=False)
class _Compared:
    """Which of the details that could be seen are the same."""

    same: np.ndarray
    upright: np.ndarray
    part: np.ndarray
    #: Which of all the details these are.
    seen: np.ndarray

    @property
    def share(self) -> float:
        """A long line looks the same after a move along it. So upright and level edges have to fit, each by
        themselves."""
        kinds = (self.upright, ~self.upright)
        return float(min((self.same[k].mean() for k in kinds if np.count_nonzero(k) >= _LEAST), default=0.0))

    @property
    def parts(self) -> tuple[int, int]:
        """The number of parts of the table that are there, and of all that could be."""
        number_of_parts = _COLUMNS * _ROWS
        there, visible = np.ones(number_of_parts, bool), np.zeros(number_of_parts, bool)
        for kind in (self.upright, ~self.upright):
            number = np.bincount(self.part[kind], minlength=number_of_parts)
            fitting = np.bincount(self.part[kind & self.same], minlength=number_of_parts)
            counts = number >= _LEAST
            there &= ~counts | (fitting >= _FITS * number)
            visible |= counts
        return int(np.count_nonzero(there & visible)), int(np.count_nonzero(visible))


@dataclass(frozen=True, slots=True, eq=False)
class _Print:
    """What is on the table apart from the cards."""

    table: np.ndarray
    #: Not known is what a card or one of our own windows has covered ever since.
    known: np.ndarray
    details: _Details
    #: The colour of each small square, and which of them are known. The others have about the colour of those around.
    colours: np.ndarray
    plain: np.ndarray
    #: Which of these squares show the table for certain, because cards have lain there.
    proven: np.ndarray

    @classmethod
    def of(cls, table: np.ndarray, known: np.ndarray, proven: np.ndarray | None = None) -> _Print:
        colours, plain = _colours(table, known)
        proven = np.zeros(plain.shape, bool) if proven is None else proven
        return cls(table, known, _details(_grey(table), ~known), _filled_up(colours, plain), plain, proven)

    @property
    def enough(self) -> bool:
        """Can the table be told by its print?"""
        return self.details.parts >= _LEAST_PARTS

    def coloured(self, table: np.ndarray, hidden: np.ndarray, *, faint: bool = False) -> float:
        """The share of the table that has the colour it should have. If it may be ``faint``, all of them may be darker
        by the same factor."""
        colours, plain = _colours(table, ~hidden)
        both = plain & self.plain
        if np.count_nonzero(both) < _LEAST_COLOURS * both.size:
            return 0.0
        now, then = colours[both], self.colours[both]
        if faint:
            factor = float(np.median(now.sum(axis=1) / np.maximum(1, then.sum(axis=1))))
            if not _FAINTEST <= factor <= 1:
                return 0.0
            then = then * factor
        return float((np.abs(now - then).max(axis=1) <= _SAME_COLOUR).mean())

    def there(self, table: np.ndarray, grey: np.ndarray, hidden: np.ndarray, *, faint: bool = False) -> float:
        """The share of its print that is there, with the right colours around it. Other tables have words and lines,
        too, and some of these always look the same. If it may be ``faint``, all the colours may be darker or brighter
        by the same factor."""
        found = self.details.compare(grey, hidden, faint=faint)
        share = found.share
        if share == 0 or (share >= _ALL_OUTLINES and not faint):  # that is never so by chance
            return share
        (high, wide), (rows, columns) = grey.shape, self.plain.shape
        square = self.details.y[found.seen] * rows // high, self.details.x[found.seen] * columns // wide
        now, then = _mean_colours(table)[square], self.colours[square]
        if faint:
            brightness = now[found.same].sum(axis=1) / np.maximum(1, then[found.same].sum(axis=1))
            then = then * np.median(brightness)
        right = np.abs(now - then).max(axis=1) <= _SAME_COLOUR
        return replace(found, same=found.same & right).share

    def looks_right(
        self,
        table: np.ndarray,
        grey: np.ndarray,
        hidden: np.ndarray,
        *,
        faint: bool = False,
        cards: bool = False,
    ) -> bool:
        """For a table with hardly any print. Has it the right colours, and is there anything else that belongs to it?"""
        coloured = self.coloured(table, hidden, faint=faint)
        if coloured >= _SURELY_COLOURED and not faint:
            return True
        there = self.details.compare(grey, hidden, faint=faint)
        return coloured >= _COLOURED and (cards or (there.share >= _FAINT if faint else there.parts[0] > 0))


class TableMemory:
    """Remembers what the table looks like. To be used from one thread.

    ``covered`` are always the places in the picture where our own windows are.
    """

    def __init__(self, look: TableLook | None = None) -> None:
        """Is it known from another day what the table looks like?"""
        self.forget()
        if look is not None:
            self._print = _Print.of(look.picture, look.known)

    def forget(self) -> None:
        """What was seen until now is not the table. The next picture to ``remember`` shows it."""
        self._print: _Print | None = None
        #: Where the cards are now, the picture of them in grey, and what they look like.
        self._places: list[Rect] = []
        self._latest: np.ndarray | None = None
        self._covered: list[Rect] = []
        self._looks: list[_Details] | None = []
        #: The last picture for which the colours of its squares were needed, and these colours.
        self._table: np.ndarray | None = None
        self._colours: np.ndarray | None = None
        self._since = -np.inf
        self._dark = False
        #: Since when it is.
        self._dark_since: float | None = None
        #: So much of the print must be in place. And it is known that there is so little of it that this is doubtful.
        self._least, self._is_little = _IN_PLACE, False
        #: There was only a little print, it is gone now, and it is nowhere else.
        self._little_is_gone = False

    @property
    def look(self) -> TableLook | None:
        """What the table looks like, as far as it is known. None if there is too little print on it to tell it by. For
        any thread."""
        known = self._print
        return None if known is None or not known.enough else TableLook(known.table, known.known)

    @property
    def dark(self) -> bool:
        """Is the table darkened, as some simulators do while they show a message?"""
        return self._dark

    # .. at its place ..

    def in_place(
        self, table: np.ndarray, covered: Iterable[Rect] = (), may_be_it: Callable[[], bool] = lambda: True
    ) -> bool:
        """Is this the table? If nothing is known about it yet, it is taken to be. When half of its print has gone from
        one picture to the next, the answer depends on whether it ``may_be_it`` for all that the caller knows."""
        known = self._print
        if known is None or known.table.shape != table.shape:
            self.forget()
            return True
        grey, hidden = _grey(table), _mask(table, covered)
        if known.enough:
            share = known.there(table, grey, hidden)
            if share >= self._least:
                if share < _DOUBTFUL and not self._is_little and not may_be_it():
                    return False
                self._is_little = share < _DOUBTFUL
                self._dark = False
                self._least = _IN_PLACE if share >= _IN_PLACE else self._least
                return True
            if self._dark and known.there(table, grey, hidden, faint=True) >= _FAINT:
                return True
            if known.details.compare(grey, hidden, faint=True).share >= _ALL_OUTLINES:
                return self._is_changed(known, table, grey, hidden)
            rest = known.details.outside(_gone(known, _compare(known, table, ~hidden), table))
            if rest.compare(grey, hidden).share >= _FITS:
                return True
        if any(card.compare(grey, hidden).share >= _FITS for card in self._cards):
            self._dark = False  # as bright as it was
            return True
        if known.enough or (self._cards and not self._dark):
            return False
        if not known.looks_right(table, grey, hidden, faint=self._dark):
            return False
        there, visible = known.details.compare(grey, hidden).parts
        if there:
            self._little_is_gone = False
        # If the little print is gone, the window may have been moved by a little.
        return there > 0 or visible < _LITTLE or self._dark or self._little_is_gone

    def remember(
        self,
        table: np.ndarray,
        t: float,
        cards: Iterable[Rect] = (),
        covered: Iterable[Rect] = (),
        *,
        busy: bool = False,
    ) -> None:
        """This is the table, and there are its cards. ``busy``: what takes time is done with a later picture."""
        if self._print is not None and self._print.table.shape != table.shape:
            self.forget()
        if not self._dark:
            self._dark_since = None
        else:
            self._dark_since = t if self._dark_since is None else self._dark_since
            if t - self._dark_since < _FOR_A_MESSAGE:
                return
            self.forget()
        cards, covered = list(cards), list(covered)
        known = self._print
        if known is None or (t - self._since >= _EVERY and not busy):
            self._since = t
            visible = ~(_mask(table, covered) | _mask(table, map(_with_shadow, cards)))
            if known is None:
                known = self._print = _Print.of(table.copy(), visible)
            squares = _compare(known, table, visible)
            if _has_another_felt(known, squares, table, cards):
                known = self._print = _Print.of(table.copy(), visible)
                squares = _compare(known, table, visible)
            _prove(known, squares, table, cards)
            wrong = _mask(table, self._wrong_places(known, squares, table, cards))
            wrong |= _gone(known, squares, table)
            new = visible & wrong | _come_to_light(known, squares, visible)
            if np.count_nonzero(new) > _CELL * _CELL or np.any(wrong & known.known):
                now = np.where(new[:, :, None], table, known.table)
                self._print = _Print.of(now, known.known & ~wrong | new, known.proven)
        if cards != self._places:
            self._places, self._latest, self._covered, self._looks = cards, _grey(table), covered, None

    @property
    def _cards(self) -> list[_Details]:
        """What the cards look like. It is hardly ever asked for, so it is found out only then."""
        if self._looks is None:
            hidden = _mask(self._latest, self._covered)
            looks = [_details_of(self._latest, hidden, card) for card in self._places]
            self._looks = [look for look in looks if len(look.y) >= _LEAST]
        return self._looks

    def _wrong_places(
        self, known: _Print, squares: _Squares, table: np.ndarray, cards: Iterable[Rect]
    ) -> Iterator[Rect]:
        """The places around cards where the table looks different from what was learned. The cards do lie on the
        table, so that was something else, such as a window that lay there at first.

        It may just as well be what is seen now that is not the table, such as a message, or the lower part of a card
        of which only the upper part is told. So what is seen there now has to be more like the rest of the table
        than what was learned is. Squares where it is not are left as they were."""
        colours, both, strange = squares
        same = both & ~strange
        if np.count_nonzero(same) < _LEAST_CELLS:
            return  # nothing to compare with
        usual = np.median(colours[same], axis=0)
        now, then = (np.abs(picture - usual).max(axis=2) for picture in (colours, known.colours))
        better = strange & (now < then)
        rows, columns = strange.shape
        high, wide = table.shape[0] / rows, table.shape[1] / columns
        for around in (_squares_around(card, table) for card in cards):
            top, left = (part.start for part in around)
            number, odd = np.count_nonzero(both[around]), np.count_nonzero(strange[around])
            if (
                number < _LEAST_CELLS
                or odd < _WRONG * number
                or np.count_nonzero(better[around]) < _WRONG * odd
            ):
                continue
            for row, column in np.ndindex(strange[around].shape):
                if not (strange[top + row, left + column] and not better[top + row, left + column]):
                    x, y = round((left + column) * wide), round((top + row) * high)
                    yield Rect(x, y, round((left + column + 1) * wide) - x, round((top + row + 1) * high) - y)

    def _colours_of(self, table: np.ndarray, same: bool) -> np.ndarray:
        """The mean colour of each square. While nothing moves, the same picture is given again and again."""
        if not same or self._table is not table:
            self._table, self._colours = table, _mean_colours(table)
        return self._colours

    def laid_over(
        self,
        table: np.ndarray,
        covered: Iterable[Rect] = (),
        cards: Iterable[Rect] = (),
        *,
        same: bool = False,
    ) -> Callable[[Rect], bool]:
        """Tells of a place, where a card was, whether something else lies there now, apart from the ``cards`` that
        are seen now. If not, it is bare. Where nobody has seen the table yet, it is taken to go on as it does around.

        Only what is larger than a card counts as lying over it, besides our own windows (``covered``). What is no
        larger can be a card that lies face down there, such as the dealer's in the next round. ``same``: nothing in
        this picture has changed since the last time it was given."""
        known = self._print
        if known is None or known.table.shape != table.shape or self._dark or not known.plain.any():
            return lambda place: False
        cards, covered = list(cards), list(covered)
        columns, rows = _cells(table)
        high, wide = table.shape[0] / rows, table.shape[1] / columns
        widest = max((c.w for c in cards), default=0)
        tallest = max((c.h for c in cards), default=0)

        @cache  # for most pictures nobody asks
        def squares() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """The colour of each, whether it is seen, and whether something strange is there."""
            colours, seen = self._colours_of(table, same), _untouched(table, covered)
            strange = ~seen | (np.abs(colours - known.colours).max(axis=2) > _SAME_COLOUR)
            return colours, seen, strange & _untouched(table, map(_with_shadow, cards))

        def is_over(place: Rect) -> bool:
            colours, seen, strange = squares()
            # The squares with their middle in this place.
            top, bottom = (max(0, round(y / high)) for y in (place.y, place.bottom))
            left, right = (max(0, round(x / wide)) for x in (place.x, place.right))
            over = strange[top:bottom, left:right]
            if over.size < _LEAST_CELLS:
                return False
            # What looks like the table around it is not covered, whatever was learned there: a card that lay face down
            # when the watching began was taken for a part of the table.
            usual = _colour_around(known, top, bottom, left, right)
            if usual is not None:
                alike = np.abs(colours[top:bottom, left:right] - usual).max(axis=2) <= _SAME_COLOUR
                over = over & ~(seen[top:bottom, left:right] & alike)
            if over.mean() < _LAID_OVER:
                return False
            if (~seen[top:bottom, left:right]).mean() >= _LAID_OVER:
                return True
            # A card can reach into one square more than it is wide or high.
            across = math.ceil(_CARD_AND_SHADOW * max(place.w, widest) / wide) + 1
            down = math.ceil(_CARD_AND_SHADOW * max(place.h, tallest) / high) + 1
            large = _in_a_stretch(strange, across + 1, down + 1)
            return bool((large[top:bottom, left:right] & over).any())

        return is_over

    # .. elsewhere ..

    def find(
        self,
        picture: np.ndarray,
        was: tuple[int, int] | None,
        covered: Iterable[Rect] = (),
        may_be_it: Callable[[], bool] = lambda: True,
    ) -> tuple[int, int] | None:
        """Where the upper left corner of the table is in this wider picture. Before, it ``was`` there, or somewhere
        else if that is None. If only little of its print is left there, the answer depends on whether it ``may_be_it``
        for all that the caller knows."""
        known = self._print
        if known is None:
            return None
        grey, hidden = _grey(picture), _mask(picture, covered)
        for place in self._search(known, grey, hidden):
            if self._is_there(known, picture, grey, hidden, place, was):
                return place
        if was is None:
            return None
        (x, y), (high, wide) = was, known.table.shape[:2]
        here = np.s_[y : y + high, x : x + wide]
        return was if self._is_changed(known, picture[here], grey[here], hidden[here], may_be_it) else None

    def _is_changed(
        self,
        known: _Print,
        table: np.ndarray,
        grey: np.ndarray,
        hidden: np.ndarray,
        may_be_it: Callable[[], bool] = lambda: True,
    ) -> bool:
        """Is that the table, although it does not look as it did?"""
        if not known.enough:
            if known.looks_right(table, grey, hidden):  # its cards are gone or have moved
                self._looks, self._places = [], []
                self._little_is_gone = True
                return True
            faint = any(card.compare(grey, hidden, faint=True).share >= _FAINT for card in self._cards)
            self._dark = known.looks_right(table, grey, hidden, faint=True, cards=faint)
            return self._dark
        faint = known.there(table, grey, hidden, faint=True) >= _FAINT
        still_there = known.there(table, grey, hidden) >= _STILL_THERE
        # If it was dark, there may have been a message on it, too, such as a start page.
        lit = known.details.lit(grey, hidden) >= _IN_PLACE
        # With all those outlines it is the table, if perhaps with another felt.
        outlined = known.details.compare(grey, hidden, faint=True).share >= _ALL_OUTLINES
        if not outlined and not ((faint or still_there or lit) and may_be_it()):
            return False
        if (faint and known.details.brighter(grey) >= _BRIGHTER) or lit:  # it was dark at first
            self.forget()
        elif faint:
            self._dark = True
        elif still_there:
            self._least, self._is_little = _STILL_THERE, True
        return True

    def has_the_colours(self, table: np.ndarray, covered: Iterable[Rect] = ()) -> bool:
        """Of a place where nothing of the table's print is to be seen: is this its felt all the same? Then there may be
        other print on it now. But it may just as well be shown in another size."""
        known = self._print
        if known is None or not known.enough or known.table.shape != table.shape:
            return False
        return known.coloured(table, _mask(table, covered)) >= _SURELY_COLOURED

    def _search(self, known: _Print, grey: np.ndarray, hidden: np.ndarray) -> Iterator[tuple[int, int]]:
        """Where the table could be, the likeliest place first."""
        cards = [(int(np.median(card.y)), int(np.median(card.x))) for card in self._cards][: _SQUARES // 2]
        squares = _squares(_grey(known.table), _middles(known.details)[: _SQUARES - len(cards)])
        if self._latest is not None:
            squares += _squares(self._latest, cards)
        details = [known.details.fewer(_ROUGHLY), *(card.fewer(_LEAST) for card in self._cards)]

        def like(dx: int, dy: int) -> int:
            return sum(int(np.count_nonzero(d.compare(grey, hidden, dx, dy).same)) for d in details)

        near = range(-_SCALE - 1, _SCALE + 2)
        for x, y in _alike_places(squares, grey):
            yield max(((x + dx, y + dy) for dx in near for dy in near), key=lambda place: like(*place))

    def _is_there(
        self,
        known: _Print,
        picture: np.ndarray,
        grey: np.ndarray,
        hidden: np.ndarray,
        place: tuple[int, int],
        was: tuple[int, int] | None,
    ) -> bool:
        """Does this place show the whole table, and the old one nothing of it?"""

        def count(place: tuple[int, int]) -> tuple[int, int, int]:
            cards = sum(card.compare(grey, hidden, *place).share >= _FITS for card in self._cards)
            return *known.details.compare(grey, hidden, *place).parts, cards

        parts, visible, cards = count(place)
        by_print = parts >= max(_LEAST_PARTS, _MOST_OF_IT * visible)
        by_all = parts + cards >= _MOST_OF_IT * (visible + len(self._cards)) and (cards >= 2 or parts >= 2)
        # Or there is hardly any print, but all of it is there, and other cards have been dealt.
        by_little = _LITTLE <= parts == visible
        # Or new cards lie on a part of it, but what else there is fits detail for detail.
        by_detail = (
            parts >= max(_LITTLE, _MOST_OF_IT * visible)
            and known.details.compare(grey, hidden, *place).share >= _TO_THE_LETTER
        )
        if not (by_print or by_all or by_little or by_detail):
            return False
        if was is not None and was != place:
            left_parts, _, left_cards = count(was)
            if left_parts + left_cards > _LEFT * (parts + cards) or left_cards > max(1, cards):
                return False
        # Finally the colours. A part of the table may lie beyond the edge of the picture.
        (x, y), (high, wide) = place, known.table.shape[:2]
        left, top = max(0, x), max(0, y)
        right, bottom = min(picture.shape[1], x + wide), min(picture.shape[0], y + high)
        part = np.s_[top - y : bottom - y, left - x : right - x]
        table, over = np.zeros_like(known.table), np.ones((high, wide), bool)
        table[part], over[part] = picture[top:bottom, left:right], hidden[top:bottom, left:right]
        return known.coloured(table, over) >= (_COLOURED if by_print or by_all else _SURELY_COLOURED)


# --------------------------------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------------------------------


def _grey(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)


def _mask(picture: np.ndarray, places: Iterable[Rect]) -> np.ndarray:
    inside = np.zeros(picture.shape[:2], bool)
    for place in places:
        inside[max(0, place.y) : max(0, place.bottom), max(0, place.x) : max(0, place.right)] = True
    return inside


def _colour_around(known: _Print, top: int, bottom: int, left: int, right: int) -> np.ndarray | None:
    """The usual colour of the squares right around these, as it was learned."""
    above, before = max(0, top - 1), max(0, left - 1)
    outer = np.s_[above : bottom + 1, before : right + 1]
    ring = known.plain[outer].copy()
    ring[top - above : bottom - above, left - before : right - before] = False
    return np.median(known.colours[outer][ring], axis=0) if ring.any() else None


#: The colour of each small square, those squares that are both seen and known, and of them those that look different
#: now.
type _Squares = tuple[np.ndarray, np.ndarray, np.ndarray]


def _compare(known: _Print, table: np.ndarray, visible: np.ndarray) -> _Squares:
    colours, plain = _colours(table, visible)
    both = plain & known.plain
    return colours, both, both & (np.abs(colours - known.colours).max(axis=2) > _SAME_COLOUR)


def _prove(known: _Print, squares: _Squares, table: np.ndarray, cards: Iterable[Rect]) -> None:
    """Cards lie on the table. So what is all around a hand, without an edge in it, is the table. If it looks as it was
    learned, that was the table, too."""
    colours, both, strange = squares
    near = np.zeros(both.shape, np.uint8)
    for card in cards:
        near[_squares_around(card, table)] = 1
    number, hands = cv2.connectedComponents(near)
    for n in range(1, number):
        around = (hands == n) & both
        stretch = _largest_stretch(colours, around)
        if np.count_nonzero(stretch) >= max(_LEAST_CELLS, _ALL_AROUND * np.count_nonzero(around)):
            known.proven[stretch & ~strange] = True


def _has_another_felt(known: _Print, squares: _Squares, table: np.ndarray, cards: Iterable[Rect]) -> bool:
    """Has hardly any of it the colour that was learned, although this is the table and not a window that lies over it?"""
    colours, both, strange = squares
    number = np.count_nonzero(both)
    if number < _LEAST_COLOURS * both.size or np.count_nonzero(strange) < _ANOTHER_FELT * number:
        return False
    # Its print is still there, if perhaps darker than the felt now and not brighter. The edge of a window can go through
    # a square in which there is print, too. So the squares around must look different as well.
    inside = strange & (cv2.erode((strange | ~both).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    size = table.shape[1::-1]
    elsewhere = cv2.resize((~inside).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    if known.details.compare(_grey(table), elsewhere, faint=True, either_way=True).share >= _OUTLINES:
        return True
    # Or cards lie there, and it ends where it has always ended.
    places = [_squares_around(card, table) for card in cards]
    lie_there = [
        np.count_nonzero(strange[p]) >= max(_LEAST_CELLS, _WRONG * np.count_nonzero(both[p])) for p in places
    ]
    if len(lie_there) < 2 or not all(lie_there):
        return False
    borders = [(then, now) for _, then, now in _borders(known, colours, strange, both & ~strange)]
    new = sum(np.count_nonzero(now & ~then) for then, now in borders)
    return new <= _NEW_EDGES * sum(len(now) for _, now in borders)


def _borders(
    known: _Print, colours: np.ndarray, strange: np.ndarray, same: np.ndarray
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """All pairs of a square that looks different and one beside it that does not, in each of the four directions: which
    squares those are that look different, and whether there was an edge between the two, and whether there is one now."""
    place = np.arange(strange.size).reshape(strange.shape)
    down, across = (np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])
    for inside, outside in (down, down[::-1], across, across[::-1]):
        pairs = strange[inside] & same[outside]
        then, now = (
            np.abs(squares[inside] - squares[outside]).max(axis=2)[pairs] > _SAME_COLOUR
            for squares in (known.colours, colours)
        )
        yield place[inside][pairs], then, now


def _come_to_light(known: _Print, squares: _Squares, visible: np.ndarray) -> np.ndarray:
    """Which of the places that were not known can be learned now. What a card has hidden may be seen for the first
    time because another window lies over it. Then something lies on the bare table around that place, too."""
    unknown = visible & ~known.known
    _, both, strange = squares
    rows, columns = both.shape
    touched = cv2.resize(unknown.astype(np.float32), (columns, rows), interpolation=cv2.INTER_AREA) > 0
    number, places = cv2.connectedComponents(touched.astype(np.uint8))
    learnable = np.zeros((rows, columns), np.uint8)
    for n in range(1, number):
        place = (places == n).astype(np.uint8)
        around = cv2.dilate(place, np.ones((3, 3), np.uint8), iterations=_AROUND).astype(bool) & (places != n)
        # Where it was bare. The total of a hand and the frame around it go with its cards.
        bare = _largest_stretch(known.colours, around & both)
        if np.count_nonzero(bare & strange) <= _ODD_AROUND * np.count_nonzero(bare):
            learnable |= place
    height, width = visible.shape
    return unknown & cv2.resize(learnable, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def _gone(known: _Print, squares: _Squares, table: np.ndarray) -> np.ndarray:
    """Which places show the table only now, because something else lay there when they were learned, such as another
    window. It had an edge, and where that was, the table goes on now. If something has come to lie over the table since
    then, it is the other way round. But a window in the colour of the table's rim can hide the edge of its felt. So
    nothing has gone where cards have lain."""
    colours, both, strange = squares
    # Another window that has been moved by a little shows its paper there as before, but not its text.
    as_it_was = cv2.inRange(cv2.absdiff(known.table, table), (0, 0, 0), (_SAME, _SAME, _SAME))
    same = both & ~strange
    same &= cv2.resize(as_it_was, _cells(table), interpolation=cv2.INTER_AREA) >= 255 * _UNCHANGED
    number, places = cv2.connectedComponents(strange.astype(np.uint8), connectivity=4)
    gone, come, neither = np.zeros((3, number), int)
    for beside, then, now in _borders(known, colours, strange, same):
        place = places.flat[beside]
        for count, chosen in ((gone, then & ~now), (come, now & ~then), (neither, ~then & ~now)):
            count += np.bincount(place[chosen], minlength=number)
    chosen = (gone >= _LEAST_OF_AN_EDGE) & (come <= _OTHER_EDGE * gone)
    chosen &= gone >= _MOST_OF_THE_EDGE * (gone + come + neither)
    chosen[places[strange & known.proven]] = False
    wrong = chosen[places]
    # A card may lie there now.
    under = known.plain & ~both
    _, together = cv2.connectedComponents((wrong | under).astype(np.uint8), connectivity=4)
    wrong |= under & np.isin(together, together[wrong])
    # Its edge may reach a little into the next squares.
    wider = cv2.dilate(wrong.astype(np.uint8), np.ones((3, 3), np.uint8))
    height, width = table.shape[:2]
    return cv2.resize(wider, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def _with_shadow(card: Rect) -> Rect:
    more = max(4, round(_SHADOW * card.h))
    return Rect(card.x - more, card.y - more, card.w + 2 * more, card.h + 2 * more)


def _cells(picture: np.ndarray) -> tuple[int, int]:
    """The number of small squares across and down."""
    return max(1, picture.shape[1] // _CELL), max(1, picture.shape[0] // _CELL)


def _squares_around(card: Rect, picture: np.ndarray) -> tuple[slice, slice]:
    """All small squares that it touches, and one more on each side."""
    columns, rows = _cells(picture)
    high, wide = picture.shape[0] / rows, picture.shape[1] / columns
    place = _with_shadow(card)
    top, left = max(0, int(place.y / high) - 1), max(0, int(place.x / wide) - 1)
    return slice(top, int(place.bottom / high) + 2), slice(left, int(place.right / wide) + 2)


def _largest_stretch(colours: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Of these squares, the most that hang together without an edge between two of them."""
    largest = np.zeros(chosen.shape, bool)
    step, flags = (_SAME_COLOUR,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | 1 << 8
    done = np.pad(~chosen, 1, constant_values=True).astype(np.uint8)
    while not done.all():
        before = done.copy()
        y, x = np.argwhere(done == 0)[0] - 1
        cv2.floodFill(colours, done, (int(x), int(y)), 0, step, step, flags)
        stretch = (done != before)[1:-1, 1:-1]
        if np.count_nonzero(stretch) > np.count_nonzero(largest):
            largest = stretch
    return largest


def _mean_colours(picture: np.ndarray) -> np.ndarray:
    return cv2.resize(picture, _cells(picture), interpolation=cv2.INTER_AREA).astype(np.float32)


def _untouched(picture: np.ndarray, places: Iterable[Rect]) -> np.ndarray:
    """Which of the small squares none of these places reaches into."""
    columns, rows = _cells(picture)
    high, wide = picture.shape[0] / rows, picture.shape[1] / columns
    untouched = np.ones((rows, columns), bool)
    for place in places:
        top, left = max(0, int(place.y / high)), max(0, int(place.x / wide))
        bottom, right = max(0, math.ceil(place.bottom / high)), max(0, math.ceil(place.right / wide))
        untouched[top:bottom, left:right] = False
    return untouched


def _in_a_stretch(squares: np.ndarray, across: int, down: int) -> np.ndarray:
    """Which of the set squares lie in a solid stretch of them, so many across or down and two the other way."""
    found = np.zeros(squares.shape, np.uint8)
    for high, wide in ((2, across), (down, 2)):
        stretch = np.ones((high, wide), np.uint8)
        outside = {"borderType": cv2.BORDER_CONSTANT, "borderValue": 0}
        starts = cv2.erode(squares.astype(np.uint8), stretch, anchor=(0, 0), **outside)
        found |= cv2.dilate(starts, stretch, anchor=(wide - 1, high - 1), **outside)
    return found.astype(bool)


def _colours(picture: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean colour of each small square, and whether all of it is known."""
    plain = cv2.resize(known.astype(np.float32), _cells(picture), interpolation=cv2.INTER_AREA) > 0.999
    return _mean_colours(picture), plain


def _filled_up(colours: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """Each square that is not known gets the mean colour of those next to it, from the outside in."""
    if not plain.any():
        return colours
    colours, known = colours.copy(), plain.astype(np.float32)
    while not known.all():
        number, total = (
            cv2.blur(values, (3, 3), borderType=cv2.BORDER_CONSTANT)
            for values in (known, colours * known[:, :, None])
        )
        next_ = (known == 0) & (number > 0.1)
        colours[next_] = total[next_] / number[next_][:, None]
        known[next_] = 1
    return colours


def _details(grey: np.ndarray, hidden: np.ndarray) -> _Details:
    """The pixels that differ from the next one, spread evenly over all parts of the picture."""
    high, wide = grey.shape
    left, up = np.zeros(grey.shape, bool), np.zeros(grey.shape, bool)
    left[:, 1:] = cv2.absdiff(grey[:, 1:], grey[:, :-1]) >= _EDGE
    up[1:] = cv2.absdiff(grey[1:], grey[:-1]) >= _EDGE
    y, x = np.nonzero((left | up) & ~hidden)
    part = (y * _ROWS // high) * _COLUMNS + x * _COLUMNS // wide
    order = np.argsort(part, kind="stable")
    first = np.searchsorted(part[order], np.arange(_COLUMNS * _ROWS + 1))
    chosen = [
        order[a:b][np.linspace(0, b - a - 1, min(_MOST, b - a)).astype(int)]
        for a, b in pairwise(first)
        if b > a
    ]
    some = np.concatenate(chosen) if chosen else np.zeros(0, int)
    y, x = y[some], x[some]
    to_left = left[y, x].astype(int)
    beside = grey[y - (1 - to_left), x - to_left]
    return _Details(
        y, x, 1 - to_left, to_left, grey[y, x].astype(np.int16), beside.astype(np.int16), part[some]
    )


def _details_of(grey: np.ndarray, hidden: np.ndarray, card: Rect) -> _Details:
    """Those of one card, as places in the whole picture."""
    left, top = max(0, card.x), max(0, card.y)
    part = np.s_[top : max(top, card.bottom), left : max(left, card.right)]
    if min(grey[part].shape) < 2:
        part = np.s_[:2, :2]
    details = _details(grey[part], hidden[part])
    return replace(details, y=details.y + top, x=details.x + left)


# --------------------------------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------------------------------


def _middles(details: _Details) -> list[tuple[int, int]]:
    """In the parts of the table with the most details, the one in their middle."""
    middles = []
    numbers = np.bincount(details.part, minlength=_COLUMNS * _ROWS)
    for part in np.argsort(-numbers, kind="stable"):
        if numbers[part] < _LEAST:
            break
        y, x = details.y[details.part == part], details.x[details.part == part]
        n = int(np.argmin(np.abs(y - np.median(y)) + np.abs(x - np.median(x))))
        middles.append((int(y[n]), int(x[n])))
    return middles


def _squares(grey: np.ndarray, middles: Iterable[tuple[int, int]]) -> list[tuple[np.ndarray, int, int]]:
    """What lies around these places, in the small picture, and where that is."""
    small, squares = _small(grey), []
    if min(small.shape) < _SIDE:
        return []
    for middle in middles:
        y, x = (
            min(max(0, place // _SCALE - _SIDE // 2), side - _SIDE)
            for place, side in zip(middle, small.shape, strict=True)
        )
        squares.append((small[y : y + _SIDE, x : x + _SIDE], x, y))
    return squares


def _alike_places(squares: Iterable[tuple[np.ndarray, int, int]], now: np.ndarray) -> list[tuple[int, int]]:
    """The likeliest places for the table to which these squares belong, to about a small pixel."""
    small = _small(now)
    votes: Counter[tuple[int, int]] = Counter()
    for square, x, y in squares:
        for left, top in _alike(small, square):
            votes[left - x, top - y] += 1
    # The squares may differ by one small pixel, so those next to each other belong together.
    together = {
        (x, y): sum(n for (a, b), n in votes.items() if abs(a - x) <= 1 and abs(b - y) <= 1) for x, y in votes
    }
    best = sorted(together, key=together.__getitem__, reverse=True)[:_BEST]
    return [(x * _SCALE, y * _SCALE) for x, y in best if together[x, y] >= 2]


def _alike(picture: np.ndarray, square: np.ndarray) -> list[tuple[int, int]]:
    """Where in the picture something looks most like the square."""
    alike = cv2.matchTemplate(picture, square, cv2.TM_CCOEFF_NORMED)
    peaks = (alike >= max(_ALIKE, float(alike.max()) - 0.1)) & (alike == cv2.dilate(alike, np.ones((5, 5))))
    y, x = np.nonzero(peaks)
    best = np.argsort(-alike[y, x])[:_PLACES]
    return [(int(x[n]), int(y[n])) for n in best]


def _small(grey: np.ndarray) -> np.ndarray:
    return cv2.resize(grey, None, fx=1 / _SCALE, fy=1 / _SCALE, interpolation=cv2.INTER_AREA)
