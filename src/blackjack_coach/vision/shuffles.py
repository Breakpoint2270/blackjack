"""Notices that the shoe is shuffled.

When that happens is different each time, so it must be seen on the table. There are two signs:

* Words such as "Shuffling" or "New shoe". Only lettering that has just appeared counts. A "Shuffle" button
  that is always there says nothing, so whatever stays for a few rounds is no longer noticed.
* Something the user has pointed out before, see ``taught``.

One announcement gives one event, however long it stays and however often it moves or blinks. If it appears
in the middle of a round, it is about what comes after the round, and so the event waits until then. When a
sign is hard to read, or comes again surprisingly soon, the user is asked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from ..interfaces import CardSeen, NewRound, Rect, ShuffleSeen, Source, TableEvent
from . import words
from .network import Network
from .taught import SCALE, Cutting, TaughtShuffles
from .tracker import Stage
from .words import shuffle_phrases

#: Changes are noted in squares of this many pixels. A smaller change of colour than this is just noise.
_SQUARE = 8
_NOISE = 16
#: Lettering is new if its place looks different, at least so much of every third of it, across and down.
_LEAST_NEW = 0.08
#: So many looks of the table without a word about a shuffle are remembered, for comparison.
_HARMLESS_LOOKS = 4
#: Something new is read once it has been still for so many seconds, or has kept changing for so long.
_STILL, _RESTLESS = 0.12, 0.7
#: From this chance on a word counts at all, and from this one on it is certain.
_DOUBTFUL, _CERTAIN = 0.5, 0.95
#: An announcement in the first seconds of a round is probably about the shuffle before it.
_BEGINNING = 3.0
#: Two shuffles are at least this many rounds apart, or else the user is asked.
_LEAST_ROUNDS = 2
#: Lettering that stays for so many rounds, or comes too soon so many times in a row, belongs to the table.
#: So does what the user was asked about so many times without confirming it.
_USUAL_AFTER = 3


@dataclass(frozen=True, slots=True, eq=False)
class New:
    """A part of the picture in which something new has come to rest."""

    place: Rect
    #: Which squares of the whole picture are new.
    squares: np.ndarray
    #: The same part in every look of the table that is already known.
    before: list[np.ndarray]

    def shows(self, frame: np.ndarray, box: Rect) -> bool:
        """Is the lettering in this box new? If a banner covers half a line of print on the cloth, the other half
        is not. Nor is the whole line when the banner has gone.
        """
        rows, columns = np.arange(box.y, box.bottom), np.arange(box.x, box.right)
        fresh = self.squares[np.ix_(rows // _SQUARE, columns // _SQUARE)]
        now = frame[box.y : box.bottom, box.x : box.right]
        x, y = box.x - self.place.x, box.y - self.place.y
        for look in self.before:
            changed = fresh & (cv2.absdiff(now, look[y : y + box.h, x : x + box.w]).max(axis=2) > _NOISE)
            sides = changed.mean(axis=1), changed.mean(axis=0)
            if min(third.mean() for side in sides for third in np.array_split(side, 3)) < _LEAST_NEW:
                return False
        return True


class Areas:
    """Finds the parts of the picture where something new has come to rest."""

    def __init__(self, frame: np.ndarray) -> None:
        self._size = frame.shape
        self._last = _whole_squares(frame).copy()
        #: Every square as it was when it was given out the last time.
        self._known = self._last.copy()
        #: The whole table at moments when it said nothing about a shuffle, the latest last.
        self._harmless: list[np.ndarray] = []
        rows, columns = (side // _SQUARE for side in frame.shape[:2])
        self._new = np.zeros((rows, columns), bool)
        self._since, self._moved = np.zeros((rows, columns)), np.zeros((rows, columns))

    def fits(self, frame: np.ndarray) -> bool:
        return frame.shape == self._size

    @property
    def quiet(self) -> bool:
        """Has everything new been given out?"""
        return not self._new.any()

    def see(self, frame: np.ndarray, t: float) -> None:
        now = _whole_squares(frame)
        squares, pixels = _where_different(now, self._last)
        now, last = now[pixels], self._last[pixels]
        if now.size == 0:
            return
        _, changed = cv2.threshold(cv2.absdiff(now, last), _NOISE, 255, cv2.THRESH_BINARY)
        rows, columns = self._new[squares].shape
        moved = cv2.resize(changed, (columns, rows), interpolation=cv2.INTER_AREA).max(axis=2) > 0
        self._since[squares][moved & ~self._new[squares]] = t
        self._moved[squares][moved] = t
        self._new[squares] |= moved
        self._last = self._last.copy()
        self._last[pixels] = now

    def keep(self) -> None:
        """The table says nothing about a shuffle now. What it shows is no news when it comes to light again."""
        others = [old for old in self._harmless if cv2.norm(self._last, old, cv2.NORM_INF) > _NOISE]
        self._harmless = [*others[1 - _HARMLESS_LOOKS :], self._last]

    def ready(self, t: float) -> list[New]:
        """What can be read now. Everything comes once."""
        if self.quiet:
            return []
        # Letters and words that stand near each other belong together.
        joined = cv2.dilate(self._new.astype(np.uint8), np.ones((3, 5), np.uint8))
        count, spots = cv2.connectedComponents(joined, connectivity=8)
        areas = []
        for n in range(1, count):
            new = (spots == n) & self._new
            if self._moved[new].max() > t - _STILL and self._since[new].min() > t - _RESTLESS:
                continue
            self._new &= ~new
            y, x = np.nonzero(new)
            high, wide = self._last.shape[:2]
            left, top = max(0, int(x.min()) - 1) * _SQUARE, max(0, int(y.min()) - 1) * _SQUARE
            right, bottom = (
                min(wide, (int(x.max()) + 2) * _SQUARE),
                min(high, (int(y.max()) + 2) * _SQUARE),
            )
            part = np.s_[top:bottom, left:right]
            before = [self._known[part].copy(), *(look[part] for look in self._harmless)]
            there = new[top // _SQUARE : bottom // _SQUARE, left // _SQUARE : right // _SQUARE]
            inside = np.kron(there, np.ones((_SQUARE, _SQUARE), bool))
            self._known[part][inside] = self._last[part][inside]
            areas.append(New(Rect(left, top, right - left, bottom - top), new, before))
        return areas


@dataclass(slots=True, eq=False)
class _Sign:
    """Lettering about a shuffle that is on the table."""

    text: str
    box: Rect
    since: int  # the round in which it came
    #: It was there when the watching began, so nobody knows what it means.
    from_start: bool = False
    #: It belongs to the table, like the name of a button.
    usual: bool = False


@dataclass(frozen=True, slots=True)
class _Cue:
    """Something that speaks for a shuffle, and what speaks against it."""

    says: str
    confidence: float
    #: Nobody can say for certain what it is.
    vague: str = ""
    #: It is clear, but it comes at a strange time.
    strange: str = ""
    #: What was seen: lettering, or a look that the user has taught.
    sign: _Sign | None = None
    cutting: Cutting | None = None

    def event(self, t: float) -> ShuffleSeen:
        doubt = self.vague or self.strange
        reason = f"{self.says}, but {doubt}." if doubt else f"{self.says}."
        return ShuffleSeen(t, Source.SCREEN, self.confidence, bool(doubt), reason)


class ShuffleSpotter:
    """Is shown every picture of the table, together with what the tracker made of it."""

    def __init__(self, reader: Network | None = None, taught: TaughtShuffles | None = None) -> None:
        self._reader = reader or words.built_in()
        self._taught = taught or TaughtShuffles()
        #: The user has confirmed that shuffles may follow each other quickly.
        self._quick = False
        #: Where there was something hard to read, and how often the user was asked about it.
        self._asked: list[tuple[Rect, int]] = []
        self.reset()

    def reset(self) -> None:
        """Forget the table, but not what a shuffle looks like."""
        self._areas: Areas | None = None
        self._signs: list[_Sign] = []
        self._small: np.ndarray | None = None
        self._moving = False
        self._cutting: Cutting | None = None  # the one that the table looks like now
        self._held: _Cue | None = None
        self._last: ShuffleSeen | None = None
        self._last_cue: _Cue | None = None  # what the last event was about
        self._rounds = 0
        self._round_began = 0.0
        #: Since the last event. The third counts events that came too soon, one after the other.
        self._cards_since = self._rounds_since = self._hasty = 0
        #: Since the last event with a clear cue.
        self._rounds_since_clear = _LEAST_ROUNDS
        self._taught.forget_table()

    def look(
        self,
        frame: np.ndarray,
        t: float,
        *,
        changed: bool,
        cards: Sequence[Rect],
        stage: Stage,
        events: Sequence[TableEvent],
        covered: bool = False,
        busy: bool = False,
    ) -> list[TableEvent]:
        """The events of this picture, and among them the shuffle if one is announced.

        ``cards`` is where cards lie now, ``stage`` how far the round was before these events. Something may lie over
        cards of the round, so that they are ``covered``. ``busy``: what is new is only read later, as it takes time.
        """
        cleared = next((n + 1 for n, e in enumerate(events) if isinstance(e, NewRound)), None)
        if any(isinstance(e, CardSeen) for e in events) and (cleared or stage is Stage.EMPTY):
            self._round_began = t
        cue = self._announced(frame, t, changed, cards, busy)
        if cue is None and cleared:
            cue, self._held = self._held, None
        elif cue is not None and stage is Stage.PLAYING and not cleared:
            if t - self._round_began <= _BEGINNING:
                cue = replace(cue, strange="this round has already begun")
            else:
                # Would the simulator hide the cards while I play? That looks more like the window of another program.
                strange = "it came in the middle of a hand and hid the cards" if covered else cue.strange
                cue, self._held = None, replace(cue, strange=strange)
        if cue is None:
            before, after = list(events), []
        else:
            place = cleared or (0 if stage is Stage.EMPTY else len(events))
            before, after = [*events[:place], cue.event(t)], events[place:]
            self._last, self._last_cue = before[-1], cue
            self._held = None
            self._cards_since = self._rounds_since = 0
            if not cue.vague:
                self._rounds_since_clear = 0
        self._rounds += cleared is not None
        self._rounds_since += cleared is not None and cue is None
        self._rounds_since_clear += cleared is not None and (cue is None or bool(cue.vague))
        self._cards_since += sum(isinstance(e, CardSeen) for e in (events if cue is None else after))
        return [*before, *after]

    @property
    def damaged(self) -> list[Path]:
        """Saved looks of shuffles that cannot be used."""
        return self._taught.damaged

    @property
    def held(self) -> list[Path]:
        """Saved looks of shuffles that another program holds."""
        return self._taught.held

    def teach(self, t: float) -> None:
        """The user says that the shoe is being shuffled or was just now."""
        asked = self._last is not None and self._last.needs_confirmation and self._rounds_since == 0
        just_told = self._last is not None and self._cards_since == 0
        if asked or just_told or any(not s.usual for s in self._signs):  # what I have seen is right
            self._quick = self._quick or self._hasty > 0
            cue = self._last_cue
            if cue is not None and cue.cutting is not None:
                self._taught.trust(cue.cutting)
            elif asked and cue is not None and cue.vague:  # next time it need not be read
                self._taught.learn()
        else:
            self._taught.learn()
        self._last, self._last_cue = ShuffleSeen(t, Source.MANUAL), None
        self._held = None
        self._cards_since = self._rounds_since = self._rounds_since_clear = self._hasty = 0

    # .. what the table says ..

    def _announced(
        self, frame: np.ndarray, t: float, changed: bool, cards: Sequence[Rect], busy: bool
    ) -> _Cue | None:
        if self._areas is None or not self._areas.fits(frame):
            self._areas = Areas(frame)
            self._signs = [
                _Sign(p.text, p.box, self._rounds, from_start=True)
                for p in shuffle_phrases(frame, self._reader)
                if p.confidence >= _DOUBTFUL
            ]
            if not self._signs:
                self._areas.keep()
            self._small = _small(frame)
            self._cutting = self._taught.recognise(self._small)
            return None
        if changed:
            self._areas.see(frame, t)
        news = [] if busy else self._areas.ready(t)
        cues = [cue for new in news for cue in self._read(frame, new, cards)]
        if news and self._areas.quiet and not cards and all(sign.usual for sign in self._signs):
            self._areas.keep()
        cues += self._compare(frame, t, changed, cards)
        for sign in self._signs:
            sign.usual |= self._rounds - sign.since >= _USUAL_AFTER
        return self._weighed(max(cues, key=lambda cue: cue.confidence, default=None))

    def _read(self, frame: np.ndarray, new: New, cards: Sequence[Rect]) -> list[_Cue]:
        """Reads one part of the picture and compares it with the lettering that is known to be there."""
        place = new.place
        phrases = [
            replace(p, box=Rect(p.box.x + place.x, p.box.y + place.y, p.box.w, p.box.h))
            for p in shuffle_phrases(frame[place.y : place.bottom, place.x : place.right], self._reader)
            if p.confidence >= _DOUBTFUL
        ]
        # Cards in a row can look like the letters of a word.
        phrases = [
            p
            for p in phrases
            if new.shows(frame, p.box) and not any(_is_inside(card, p.box) for card in cards)
        ]
        phrases.sort(key=lambda p: -p.confidence)
        touched = [s for s in self._signs if _share(s.box, new.squares) >= 0.4]
        gone = [s for s in touched if not any(_same_place(s.box, p.box) for p in phrases)]
        cues = []
        for phrase in phrases:
            if any(_same_place(s.box, phrase.box) for s in self._signs):
                continue
            moved = next((s for s in gone if s.text == phrase.text and _same_size(s.box, phrase.box)), None)
            if moved is not None:  # like the lines of a list to which something is added
                moved.box = phrase.box
                gone.remove(moved)
                continue
            sign = _Sign(phrase.text, phrase.box, self._rounds)
            self._signs.append(sign)
            vague = "" if phrase.confidence >= _CERTAIN else "it is hard to read"
            if not vague or self._may_ask_about(phrase.box):
                cues.append(_Cue(f"The table says “{phrase.text}”", phrase.confidence, vague, sign=sign))
        for sign in gone:
            if not sign.usual:
                self._signs.remove(sign)
                if sign.from_start and self._rounds == sign.since and self._cards_since == 0:
                    vague = "that was already there when I began to watch"
                    cues.append(_Cue(f"The table said “{sign.text}”", _DOUBTFUL, vague))
        return cues

    def _may_ask_about(self, box: Rect) -> bool:
        """Something hard to read is there. Has the user not been asked about it too often?"""
        times = 0
        for n, (known, asked) in enumerate(self._asked):
            if _same_place(known, box) and _same_size(known, box):
                times = asked
                del self._asked[n]
                break
        self._asked.append((box, times + 1))
        return times < _USUAL_AFTER

    def _compare(self, frame: np.ndarray, t: float, changed: bool, cards: Sequence[Rect]) -> list[_Cue]:
        """Does the table look like a shuffle that the user has pointed out?"""
        if changed:
            self._small, self._moving = _small(frame), True
            self._taught.see(self._small, t, still=False, cards=cards)
        elif self._moving and self._areas.quiet:
            self._moving = False
            self._taught.see(self._small, t, still=True, cards=cards)
        if not changed:
            return []
        before, self._cutting = self._cutting, self._taught.recognise(self._small)
        cutting = self._cutting
        if cutting is None or cutting is before:
            return []
        says = "The table looks as it did when you told me that the shoe was shuffled"
        if cutting.proven:
            return [_Cue(says, 0.97, cutting=cutting)]
        if cutting.asked == _USUAL_AFTER:  # nobody has ever confirmed it
            self._taught.drop(cutting)
            return []
        cutting.asked += 1
        return [_Cue(says, 0.7, "I have seen that only once", cutting=cutting)]

    def _weighed(self, cue: _Cue | None) -> _Cue | None:
        """Compares a cue with the last shuffle: is it the same one, or does it come suspiciously soon?"""
        if cue is None or self._last is None:
            return cue
        if self._cards_since == 0 and (cue.vague or not self._last.needs_confirmation):
            return None  # the same announcement, moved or blinking or in other words
        # Something that was hard to read may have been nothing at all. It casts no doubt on what is clear.
        rounds = self._rounds_since if cue.vague else self._rounds_since_clear
        if rounds >= _LEAST_ROUNDS or self._quick:
            self._hasty = 0
            return cue
        self._hasty += 1
        if self._hasty >= _USUAL_AFTER:
            if cue.sign is not None:
                cue.sign.usual = True
            return None
        return replace(cue, strange="the last shuffle was hardly a round ago")


def _whole_squares(frame: np.ndarray) -> np.ndarray:
    """The picture without the rest that fills no square."""
    height, width = (side // _SQUARE * _SQUARE for side in frame.shape[:2])
    return frame[:height, :width]


def _where_different(now: np.ndarray, last: np.ndarray) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    """The smallest rectangle of squares outside of which both pictures are the same: in squares, and in pixels."""
    rows = np.flatnonzero((now != last).any(axis=(1, 2)))
    if len(rows) == 0:
        return np.s_[:0, :0], np.s_[:0, :0]
    top, bottom = int(rows[0]) // _SQUARE, int(rows[-1]) // _SQUARE + 1
    part = np.s_[top * _SQUARE : bottom * _SQUARE]
    columns = np.flatnonzero((now[part] != last[part]).any(axis=0).any(axis=1))  # in one step it is slow
    left, right = int(columns[0]) // _SQUARE, int(columns[-1]) // _SQUARE + 1
    return np.s_[top:bottom, left:right], (part, np.s_[left * _SQUARE : right * _SQUARE])


def _small(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (width // SCALE, height // SCALE), interpolation=cv2.INTER_AREA)


def _share(box: Rect, squares: np.ndarray) -> float:
    """How much of a box lies in the marked squares."""
    top, left = box.y // _SQUARE, box.x // _SQUARE
    part = squares[top : (box.bottom - 1) // _SQUARE + 1, left : (box.right - 1) // _SQUARE + 1]
    return float(part.mean()) if part.size else 0.0


def _common(a: Rect, b: Rect) -> int:
    """The area that both cover."""
    wide = min(a.right, b.right) - max(a.x, b.x)
    high = min(a.bottom, b.bottom) - max(a.y, b.y)
    return max(0, wide) * max(0, high)


def _same_place(a: Rect, b: Rect) -> bool:
    return _common(a, b) > 0.5 * min(a.w * a.h, b.w * b.h)


def _is_inside(small: Rect, large: Rect) -> bool:
    return _common(small, large) >= 0.8 * small.w * small.h


def _same_size(a: Rect, b: Rect) -> bool:
    return abs(a.w - b.w) <= 2 + 0.05 * a.w and abs(a.h - b.h) <= 2 + 0.05 * a.h
