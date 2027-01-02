"""Watches the table on threads of its own, so that the window never waits for a picture.

One thread takes pictures, the other recognises what is on them. Between them there is room for exactly one
picture: if recognition needs longer for once, older pictures are dropped and never queue up. So what the panel
says is always about the present.

The first look is special. When watching begins in the middle of a round, some cards already lie on the table and
may have been counted before. So everything that is found in the first moment is handed over together, marked
as a first look, and the session sorts out what is new. If there is no card at first, the window may just not be
there yet, so the first cards to appear are handed over in the same way.

When the simulator's window is moved, the watched part of the screen moves with it. The pictures then look as
they did before, so nobody else has to know. When the table is out of sight, because its window is minimised or
covered, the pictures say nothing about it. The one who knows the table does not get them, and goes on where it
stopped when the table is back. In the meantime somebody else looks at them. If they show another table, with
cards of mine and the dealer's, that is the table from then on.

A table that is out of sight is also looked for on all screens, and in other sizes. If it is found, because the
browser shows it larger now or its window has been opened elsewhere, watching begins anew there. What the table looks
like can be known from another day. Then nothing else is taken for it at the start.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import Any, Protocol

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, Signal

from ..config import VisionConfig
from ..interfaces import (
    Calibration,
    CardSeen,
    DetectedCard,
    NewRound,
    Rect,
    RoundGoesOn,
    ShuffleSeen,
    TableEvent,
    Zone,
)
from ..vision import NotOnScreen, ScreenGrabber, TableWatcher, load_rank_model
from ..vision.finder import TableFinder
from ..vision.memory import TableLook, TableMemory
from ..vision.rows import misplaced

log = logging.getLogger(__name__)

#: Seconds in which the cards that already lie on the table are found. It takes a few pictures more than one card
#: needs, however slowly they come. If cards are seen but none is clear yet, it lasts longer, but not for ever.
FIRST_LOOK, _LONGEST_FIRST_LOOK = 0.8, 3.0
_MORE_PICTURES = 2
#: When the first cards appear later, there may be more of them if the last one was seen less than so many seconds ago.
_MORE_CARDS = 0.25
#: A round has at least so many cards on the table: two of mine and one of the dealer.
_ROUND = 3
#: The table is looked for so long, in seconds. If it is not found by then, it is out of sight, and is looked for once
#: in so many seconds. So long it takes at most until the wider picture for a search is there.
_LONGEST_SEARCH, _BETWEEN_SEARCHES, _LONGEST_WAIT = 0.6, 1.0, 0.5
#: All screens are searched when it gets out of sight, and then again after so many seconds, the last time over and over.
#: It takes about half a second, in which nothing else is looked at.
_WAITS = (2.0, 3.0, 5.0, 8.0, 10.0)
#: Seconds until the next try when no picture can be taken.
_RETRY = 2.0
#: So many of the last pictures in which something happened are kept, and together no more than so many bytes.
_KEPT, _KEPT_BYTES = 14, 64_000_000
#: Our own windows are painted over in this colour before anybody looks at the picture.
_COVER = (64, 64, 64)
_FAILED = "Card recognition failed. Details are in the log file."
_OUT_OF_SIGHT = (
    "The table is out of sight. I am looking for it. If it looks different now, choose it again in the menu."
)
_ANOTHER_TABLE = (
    "Another table lies where yours was. I am not counting it. If it is yours, choose it again in the menu."
)
#: Another table has gone when there have been no cards on it for so many seconds. It may be between two rounds.
_GONE_FOR = 8.0
#: After so many seconds out of sight there may be another round on the table.
_SAME_ROUND = 5.0
#: What is found no farther from the old place than this share of the table's width lies there.
_NEAR = 0.01
#: The boxes are said not to fit when cards have lain for so many seconds where they cannot. Cards that are being
#: dealt pass through other boxes on their way.
_WRONG_FOR = 2.0
_WRONG_BOXES = (
    "Your box or the dealer's does not fit. Choose the table again in the menu, with a round on it."
)


class Camera(Protocol):
    def screens(self) -> Sequence[Rect]: ...

    def grab(self, region: Rect) -> np.ndarray: ...


type CameraMaker = Callable[[], AbstractContextManager[Camera]]
type WatcherMaker = Callable[[Calibration, VisionConfig], TableWatcher]


@dataclass(frozen=True, slots=True)
class Sighting:
    """What happened on the table, in causal order."""

    events: tuple[TableEvent, ...]
    #: These cards lay there when watching began. May be empty.
    first_look: bool = False

    @property
    def cards(self) -> list[CardSeen]:
        return [event for event in self.events if isinstance(event, CardSeen)]


@dataclass(frozen=True, slots=True, eq=False)
class Snapshot:
    """A picture of the table, and what was read in it."""

    t: float  # time.monotonic()
    region: Rect  # of the screen
    picture: np.ndarray  # our own windows are painted over
    cards: tuple[DetectedCard, ...] = ()
    events: tuple[TableEvent, ...] = ()  # what it brought
    failed: bool = False  # it could not be read


class _Album:
    """The last pictures in which something has happened, and the newest one. For any thread.

    They are only looked at if the user says that something was read wrong.
    """

    def __init__(self) -> None:
        self._using = threading.Lock()
        self._kept: deque[Snapshot] = deque()
        self._newest: Snapshot | None = None

    def add(self, shot: Snapshot) -> None:
        with self._using:
            again = shot.failed and self._newest is not None and self._newest.failed
            self._newest = shot
            if not shot.events and (again or not shot.failed):
                return
            self._kept.append(shot)
            while len(self._kept) > 1 and (
                len(self._kept) > _KEPT or sum(s.picture.nbytes for s in self._kept) > _KEPT_BYTES
            ):
                self._kept.popleft()

    @property
    def shots(self) -> tuple[Snapshot, ...]:
        """The oldest first."""
        with self._using:
            kept, newest = tuple(self._kept), self._newest
        return kept if newest is None or newest in kept else (*kept, newest)


class Eyes(QObject):
    """``start`` it with a calibration; everything it notices comes as a signal on the window's thread."""

    saw = Signal(object)  # Sighting
    #: What keeps it from seeing, for the user. Empty when that is over.
    trouble = Signal(str)
    #: Something else that the user should know, once.
    note = Signal(str)
    #: The number of cards in the picture, whenever it changes.
    in_view = Signal(int)
    #: The table lies on another part of the screen now: a Rect.
    moved = Signal(object)
    _said = Signal(object, str, object)  # from the threads: (watch, name of the signal, value)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        camera: CameraMaker = ScreenGrabber,
        watcher: WatcherMaker = TableWatcher,
    ) -> None:
        super().__init__(parent)
        self._camera, self._watcher = camera, watcher
        self._watch: _Watch | None = None
        self._album = _Album()
        self._covered: tuple[Rect, ...] = ()
        self._noted: set[str] = set()
        self._said.connect(self._pass_on, Qt.ConnectionType.QueuedConnection)

    @property
    def open(self) -> bool:
        return self._watch is not None

    @property
    def shots(self) -> tuple[Snapshot, ...]:
        """The last pictures in which something happened, the oldest first, and then the newest one. They are still there
        when watching has ended."""
        return self._album.shots

    @property
    def look(self) -> TableLook | None:
        """What the table looks like without cards. None if that is not certain, or if it can hardly be told by that."""
        return None if self._watch is None else self._watch.look

    def start(
        self,
        calibration: Calibration,
        vision: VisionConfig,
        *,
        just_chosen: bool = False,
        look: TableLook | None = None,
    ) -> None:
        """Watch this region from now on. What was known about the table is forgotten.

        Has the user ``just_chosen`` it? Then it is the table that is seen there now. Otherwise it may be something
        else, for example because the simulator has not been started yet. That can be told if its ``look`` is known
        from another day. It is of no use if the table had another size then.
        """
        self.stop()
        self._watch = _Watch(
            calibration, vision, just_chosen, self._camera, self._watcher, self._said.emit, self._album, look
        )
        self._watch.covered = self._covered
        self._watch.begin()

    def stop(self, *, wait: float = 0.0) -> None:
        """Nothing is reported any more after this call. The threads end within a moment."""
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.end(wait)

    def pause(self, paused: bool) -> None:
        """Take no pictures for a while. What is known about the table is kept."""
        if self._watch is not None:
            self._watch.pause(paused)

    def cover(self, places: Iterable[Rect]) -> None:
        """Our own windows, in screen pixels. The cards drawn on them are not cards on the table."""
        self._covered = tuple(places)
        if self._watch is not None:
            self._watch.covered = self._covered

    def reload_model(self) -> None:
        """Use the newest recogniser from the next picture on."""
        if self._watch is not None:
            self._watch.order(lambda watcher: watcher.set_model(load_rank_model()))

    def teach_shuffle(self, t: float) -> None:
        """The user says that the shoe is being shuffled."""
        if self._watch is not None:
            self._watch.order(lambda watcher: watcher.teach_shuffle(t))

    def settle(self, card_id: int, label: str | None) -> None:
        """The user says what the card with this number is. None: it is no card."""
        if self._watch is not None:
            self._watch.order(lambda watcher: watcher.settle(card_id, label), known_table=True)

    def _pass_on(self, watch: _Watch, name: str, value: Any) -> None:
        if watch is not self._watch:  # a late word from one that was stopped
            return
        if name == "note":
            if value in self._noted:
                return
            self._noted.add(value)
        getattr(self, name).emit(value)


class _Newest:
    """Room for one thing. A newer one takes its place."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._thing: Any = None

    def put(self, thing: Any) -> None:
        with self._changed:
            self._thing = thing
            self._changed.notify()

    def take(self, timeout: float) -> Any:
        with self._changed:
            self._changed.wait_for(lambda: self._thing is not None, timeout)
            thing, self._thing = self._thing, None
            return thing


class _Watch:
    """Both threads from one start to one stop."""

    def __init__(
        self,
        calibration: Calibration,
        vision: VisionConfig,
        just_chosen: bool,
        camera: CameraMaker,
        watcher: WatcherMaker,
        say: Callable[[_Watch, str, Any], None],
        album: _Album | None = None,
        look: TableLook | None = None,
    ) -> None:
        #: Our own windows. Replaced as a whole, so both threads may read it at any time.
        self.covered: tuple[Rect, ...] = ()
        self._calibration, self._vision, self._just_chosen = calibration, vision, just_chosen
        #: From another day, or from the picture in which the table has just been found.
        self._look, self._just_found = look, False
        self._table: _MovingTable | None = None
        self._off_screen = False  # no picture can be taken of its place
        #: Where the table is now. Also replaced as a whole, by the thread that recognises.
        self._region = calibration.region
        self._look_around = threading.Event()  # the next picture should show more than that
        self._look_everywhere = threading.Event()  # or all there is
        self._camera, self._watcher = camera, watcher
        self._say_to = say
        self._album = album or _Album()
        self._over, self._paused = threading.Event(), threading.Event()
        self._pictures = _Newest()
        #: Each with whether it is only about the table that is known.
        self._orders: queue.SimpleQueue[tuple[Callable[[TableWatcher], None], bool]] = queue.SimpleQueue()
        self._troubles: dict[str, str] = {}
        self._told = ""
        self._telling = threading.Lock()
        self._threads = [
            threading.Thread(target=job, name=name, daemon=True)
            for name, job in (("pictures", self._take_pictures), ("recognition", self._recognise))
        ]

    def begin(self) -> None:
        for thread in self._threads:
            thread.start()

    def end(self, wait: float) -> None:
        self._over.set()
        for thread in self._threads:
            if wait:
                thread.join(wait)

    def pause(self, paused: bool) -> None:
        (self._paused.set if paused else self._paused.clear)()

    def order(self, order: Callable[[TableWatcher], None], *, known_table: bool = False) -> None:
        """Something to be done with the watcher, on its own thread. If it is about the ``known_table``, then not with
        the one that looks at what can be seen while that cannot."""
        self._orders.put((order, known_table))

    # .. both threads ..

    def _say(self, name: str, value: Any) -> None:
        if self._over.is_set():
            return
        try:
            self._say_to(self, name, value)
        except RuntimeError:  # the app is quitting and the receiver is no more
            self._over.set()

    def _trouble(self, where: str, text: str) -> None:
        """Say it once, and take it back when neither thread has a problem any more."""
        with self._telling:
            self._troubles[where] = text
            worst = next(filter(None, self._troubles.values()), "")
            if worst != self._told:
                self._told = worst
                self._say("trouble", worst)

    # .. the first thread ..

    def _take_pictures(self) -> None:
        period = 1.0 / self._vision.fps
        while not self._over.is_set():
            try:
                with self._camera() as camera:
                    due = time.monotonic()
                    while not self._over.wait(max(0.0, due - time.monotonic())):
                        if self._paused.is_set():
                            due = time.monotonic() + 0.05
                            continue
                        self._pictures.put(self._picture(camera))
                        # If that took too long, go on from here instead of trying to catch up.
                        due = max(due + period, time.monotonic() + 0.005)
            except NotOnScreen as problem:
                self._trouble("camera", str(problem))
                self._off_screen = True
                self._look_everywhere.set()  # the table may have moved to a screen that is left
                self._over.wait(_RETRY)
            except Exception as problem:  # each system fails in its own way, and it may be over in a moment
                log.warning("No picture of the screen: %r", problem)
                self._trouble("camera", f"The screen cannot be captured ({_first_line(problem)}).")
                self._over.wait(_RETRY)

    def _picture(self, camera: Camera) -> _Taken:
        t, covered = time.monotonic(), self.covered
        if self._look_everywhere.is_set():
            self._look_everywhere.clear()
            if screens := tuple(camera.screens()):
                region = _all_of(screens)
                return _Taken(camera.grab(region), region, t, covered, screens)
        region = self._region
        if self._look_around.is_set():
            self._look_around.clear()
            region = _around(region)
        taken = _Taken(camera.grab(region), region, t, covered)
        self._off_screen = False
        self._trouble("camera", "")
        return taken

    # .. the second thread ..

    def _recognise(self) -> None:
        cv2.setNumThreads(1)  # the pictures are small, and the engine needs the other cores
        while not self._over.is_set():
            try:
                self._follow_the_table()
            except Exception:  # nobody would notice if this thread ended
                log.exception("Recognition has stopped. Starting it again.")
                self._trouble("recognition", _FAILED)
                self._over.wait(_RETRY)

    def _follow_the_table(self) -> None:
        looker = self._new_looker()
        for complaint in looker.watcher.complaints:
            self._say("note", complaint)
        look = self._look
        if look is not None and look.known.shape != (self._region.h, self._region.w):
            look = None
        if look is not None:
            looker.watcher.table = TableMemory(look)
        #: Looks at what can be seen while the table cannot. If that is another table, when there were cards on it last.
        stranger: _Looker | None = None
        other_game: float | None = None
        table = self._table = _MovingTable(
            self,
            looker.watcher.table,
            self._just_chosen,
            known=look is not None,
            just_found=self._just_found,
            same_round=lambda picture: _is_same_round(
                looker.watcher.known_cards, looker.watcher.cards_in(picture)
            ),
        )
        cards = -1
        boxes = _BoxCheck()
        while not self._over.is_set():
            taken = self._pictures.take(0.1)
            while not self._orders.empty():
                order, known_table = self._orders.get()
                for one in filter(None, (looker, None if known_table else stranger)):
                    order(one.watcher)
            taken = table.follow(taken) if taken is not None else None
            if table.elsewhere is not None:
                self._go_to(table.elsewhere)
                return  # and begin anew there
            if taken is None:
                continue
            covered = taken.covered_parts(self.covered)
            _paint_over(taken.picture, covered)
            if not table.lost:
                stranger = other_game = None
            elif stranger is None:
                stranger = self._new_looker(table.is_nowhere_else)
            try:
                sighting = (stranger or looker).look(taken.picture, taken.t, covered)
            except Exception:  # one bad picture must not end the watching
                log.exception("Recognition failed")
                self._trouble("recognition", _FAILED)
                self._album.add(Snapshot(taken.t, taken.region, taken.picture, failed=True))
                continue
            self._trouble("recognition", "")
            observation = (stranger or looker).watcher.last_observation
            shot = Snapshot(
                taken.t, taken.region, taken.picture, () if observation is None else observation.cards
            )
            if stranger is not None:
                self._album.add(shot)  # of something else, so it is only kept as long as it is the newest
                if other_game is not None:
                    if stranger.in_view:
                        other_game = taken.t
                    elif taken.t - other_game > _GONE_FOR:
                        stranger = other_game = None
                        self.out_of_sight(True)
                    continue
                if sighting is None or not (sighting.first_look and sighting.cards):
                    self._doubtful_shuffles(sighting)
                    continue
                if _partly_there(looker.watcher.known_cards, stranger.watcher.known_cards):
                    self._doubtful_shuffles(sighting)
                    stranger = None  # it is the same table: look afresh until something else shows
                    continue
                if table.has_been_seen:  # its cards are in the count, and these are from another shoe
                    other_game = taken.t
                    self._trouble("table", _ANOTHER_TABLE)
                    continue
                looker, stranger = stranger, None
                table.is_another(looker.watcher.table)
                boxes = _BoxCheck()
            self._album.add(replace(shot, events=tuple(looker.events)))
            if looker.is_at_a_table:
                table.is_certain()
            if looker.in_view != cards:
                cards = looker.in_view
                self._say("in_view", cards)
            if sighting is not None:
                self._say("saw", sighting)
            if observation is not None:
                width = taken.picture.shape[1]
                said = boxes.says(observation.cards, width, looker.has_had_mine, taken.t)
                if said is not None:
                    self._trouble("boxes", said)

    def _new_looker(self, may_be_it: Callable[[float], bool] | None = None) -> _Looker:
        watcher = self._watcher(self._calibration, self._vision)
        return _Looker(watcher, self._vision.confirm_frames + _MORE_PICTURES, may_be_it)

    def _doubtful_shuffles(self, sighting: Sighting | None) -> None:
        """The message may cover the whole table. But it may just as well be another window."""
        shuffles = [e for e in sighting.events if isinstance(e, ShuffleSeen)] if sighting is not None else []
        if shuffles:
            reason = f"{shuffles[0].reason.rstrip('.')}, but the table was out of sight."
            doubt = replace(shuffles[0], needs_confirmation=True, reason=reason)
            self._say("saw", Sighting((doubt,)))

    # .. a table that moves ..

    @property
    def look(self) -> TableLook | None:
        """What the table looks like, once that is certain. For any thread."""
        table = self._table
        return None if table is None else table.look

    @property
    def off_screen(self) -> bool:
        return self._off_screen

    def look_around(self) -> None:
        self._look_around.set()

    def look_everywhere(self) -> None:
        self._look_everywhere.set()

    @property
    def region(self) -> Rect:
        return self._region

    def out_of_sight(self, out: bool) -> None:
        if out:  # what was last seen of its cards says nothing any more
            self._trouble("boxes", "")
        self._trouble("table", _OUT_OF_SIGHT if out else "")

    def move_to(self, region: Rect) -> None:
        self._region = region
        self._say("moved", region)

    def _go_to(self, there: _Taken) -> None:
        """The table was found in this picture, perhaps in another size. How it looks without cards has yet to be
        learned there. But if it has gone on moving in the meantime, this is how it can be told."""
        log.info("The table was found at %s, it was at %s", there.region, self._region)
        known = np.ones(there.picture.shape[:2], bool)
        for place in there.covered_parts(()):
            known[place.y : place.bottom, place.x : place.right] = False
        self._look, self._just_found = TableLook(there.picture.copy(), known), True
        self._calibration = replace(self._calibration, region=there.region)
        if there.region != self._region:
            self.move_to(there.region)
        self.out_of_sight(False)


@dataclass(frozen=True, slots=True, eq=False)
class _Taken:
    """A picture of a part of the screen."""

    picture: np.ndarray
    region: Rect
    t: float
    covered: tuple[Rect, ...]  # by our own windows at that moment
    screens: tuple[Rect, ...] = ()  # if it shows all of them

    def part(self, region: Rect) -> _Taken:
        """Only this part of it. What lies outside of it is black."""
        x, y = region.x - self.region.x, region.y - self.region.y
        left, top = max(0, x), max(0, y)
        picture = self.picture[top : max(top, y + region.h), left : max(left, x + region.w)]
        if picture.shape[:2] != (region.h, region.w):
            inside, picture = picture, np.zeros((region.h, region.w, 3), np.uint8)
            picture[top - y :, left - x :][: inside.shape[0], : inside.shape[1]] = inside
        return replace(self, picture=picture, region=region, screens=())

    def covered_parts(self, now: Sequence[Rect]) -> list[Rect]:
        """The parts of the picture where our own windows are, or are by now."""
        parts = []
        for place in dict.fromkeys((*self.covered, *now)):
            left, top = max(0, place.x - self.region.x), max(0, place.y - self.region.y)
            right, bottom = place.right - self.region.x, place.bottom - self.region.y
            if right > left and bottom > top:
                parts.append(Rect(left, top, right - left, bottom - top))
        return parts


class _Looker:
    """Recognises what is in the pictures of one table, and collects what lies there at first."""

    def __init__(
        self, watcher: TableWatcher, pictures: int, may_be_it: Callable[[float], bool] | None = None
    ) -> None:
        """Is it uncertain whether this is the table? Then there have to be cards of mine and of the dealer, and
        ``may_be_it`` is asked about them, and told since when they have been there."""
        self.watcher = watcher
        #: What the latest picture brought.
        self.events: list[TableEvent] = []
        #: The first look takes so many pictures.
        self._enough = pictures
        self._may_be_it = may_be_it
        #: Since when there have been cards of mine and of the dealer.
        self._complete_since: float | None = None
        #: Where cards have been seen, and how many of them lay there at once, at most.
        self._zones: set[Zone] = set()
        self._most = 0
        #: What was seen at first, unless that is over. Since when, and when the latest card came.
        self._first: list[TableEvent] | None = []
        #: And what was seen before that and seems to be over.
        self._over: list[TableEvent] = []
        self._began: float | None = None
        self._latest = 0.0
        self._pictures = 0
        #: Nothing lay there at first, so the first cards are still to come. Or they came later.
        self._empty = self._late = False

    @property
    def is_at_a_table(self) -> bool:
        """Cards of mine and of the dealer have been seen, or as many at once as a round has, wherever the boxes
        put them: one that does not fit must not leave the table unknown. Nothing but the table shows those."""
        return {Zone.PLAYER, Zone.DEALER} <= self._zones or self._most >= _ROUND

    @property
    def has_had_mine(self) -> bool:
        """Has a card of mine been seen?"""
        return Zone.PLAYER in self._zones

    @property
    def in_view(self) -> int:
        """The number of cards in the latest picture."""
        seen = self.watcher.last_observation
        return 0 if seen is None else len(seen.cards)

    def look(self, picture: np.ndarray, t: float, covered: Sequence[Rect]) -> Sighting | None:
        self.events = events = self.watcher.process(picture, t, covered)
        zones = {e.zone for e in events if isinstance(e, CardSeen)}
        back = any(isinstance(e, RoundGoesOn) for e in events)  # cards that were only covered
        cards = bool(zones) or back
        self._zones |= zones
        self._most = max(self._most, len(self.watcher.known_cards))
        if self._first is None and self._empty and cards:
            self._first, self._began, self._empty, self._late = [], t, False, True
            self._complete_since = None
        if self._first is None:
            return Sighting(tuple(events)) if events else None
        self._began = t if self._began is None else self._began
        self._latest = t if cards else self._latest
        self._pictures += 1
        if back:
            self._first, self._over = [*self._over, *self._first], []
        self._first += events
        if not self._is_over(t):
            return None
        first = Sighting(tuple(self._first), first_look=True)
        self._first, self._empty = None, not first.cards
        return first

    def _is_over(self, t: float) -> bool:
        """Has everything been seen that lay there at first?"""
        assert self._first is not None and self._began is not None
        cards = [e for e in self._first if isinstance(e, CardSeen)]
        if self._may_be_it is not None and cards:
            ends = [n for n, e in enumerate(self._first) if isinstance(e, NewRound | RoundGoesOn)]
            if ends and isinstance(self._first[ends[-1]], NewRound):  # they are gone again
                n = ends[-1] + 1
                self._over, self._first = self._first[:n], self._first[n:]
                self._began, self._complete_since = t, None
                return False
            if not {Zone.PLAYER, Zone.DEALER} <= {card.zone for card in cards}:
                return False
            self._complete_since = t if self._complete_since is None else self._complete_since
            if not self._may_be_it(self._complete_since):
                return False
        if self._pictures < self._enough:
            return False
        if self._late and t - self._latest >= _MORE_CARDS:
            return True
        clear = bool(self._first) or not self.in_view or t - self._began >= _LONGEST_FIRST_LOOK
        return clear and t - self._began >= FIRST_LOOK


class _BoxCheck:
    """Notices when cards lie for a while where the boxes cannot have them."""

    def __init__(self) -> None:
        self._since: float | None = None
        self._warned = False

    def says(self, cards: Sequence[DetectedCard], width: int, had_mine: bool, t: float) -> str | None:
        """The warning, "" to take it back, or None to leave things as they are."""
        wrong = misplaced(cards, width, had_mine)
        if wrong is None:  # the cards do not tell
            if not self._warned:
                self._since = None
            return None
        if not wrong:
            self._since, self._warned = None, False
            return ""
        self._since = t if self._since is None else self._since
        if t - self._since < _WRONG_FOR:
            return None
        self._warned = True
        return _WRONG_BOXES


class _MovingTable:
    """Lets the pictures through that show the table at its place. Otherwise it looks where the table is."""

    def __init__(
        self,
        watch: _Watch,
        memory: TableMemory,
        just_chosen: bool,
        *,
        known: bool = False,
        just_found: bool = False,
        same_round: Callable[[np.ndarray], bool | None] = lambda picture: None,
    ) -> None:
        """Is it ``known`` what the table looks like? Then the ``memory`` says so, either from another day or from a
        picture with cards on it, in which the table has been ``just_found``.

        ``same_round``: do the cards in this picture say that it is still the same round? None if they do not tell."""
        self._watch, self._memory = watch, memory
        #: The table is out of sight. The pictures show something else.
        self.lost = False
        #: This is the table for certain, because its cards were seen. Until then, something else may lie there, such as
        #: a window that is about to be dragged aside. So it is not followed to another place, unless the user has just
        #: chosen it.
        self._certain, self._chosen = known, just_chosen
        #: It has not been seen yet since then.
        self._unseen, self._just_found = known, just_found
        #: Since when the table is not at its place, when to search again, when that was in vain the last time, and
        #: when a wider picture was asked for that is not there yet.
        self._missing: float | None = None
        self._next_search, self._searched = 0.0, 0.0
        self._asked: float | None = None
        #: The same for the search on all screens, and how often in a row that was in vain.
        self._next_tour, self._toured, self._vain = 0.0, 0.0, 0
        #: Its felt is still at its place, but not its print.
        self._other_print = False
        #: With the cards of another game on it. None as long as nobody has looked at them. And this table has changed
        #: its print before, with the cards of the round still on it.
        self._other_game: bool | None = None
        self._changes_its_print = False
        self._same_round = same_round
        self._finder: TableFinder | None = None
        #: It was found there. So this one is of no more use.
        self.elsewhere: _Taken | None = None

    @property
    def has_been_seen(self) -> bool:
        """Since watching began, and with cards on it, so that they may have been counted."""
        return self._certain and (self._just_found or not self._unseen)

    @property
    def look(self) -> TableLook | None:
        """What the table looks like, once that is certain."""
        return self._memory.look if self._certain and not (self._unseen and self._just_found) else None

    def follow(self, taken: _Taken) -> _Taken | None:
        """The picture, if it is of use."""
        here = self._watch.region
        if taken.screens:
            return self._search_everywhere(taken, here)
        covered = taken.covered_parts(self._watch.covered)
        if taken.region == _around(here):
            return self._search(taken, here, covered)
        if taken.region != here:
            return None  # that one is from before the table was found at its new place
        waiting = self._asked is not None and taken.t - self._asked < _LONGEST_WAIT
        if waiting and not self.lost:
            return None
        if self._memory.in_place(taken.picture, covered, lambda: not self._is_another_game(taken, here)):
            self._is_found()
            self._is_seen()
            return taken
        self._missing = taken.t if self._missing is None else self._missing
        late = taken.t - self._missing > _LONGEST_SEARCH
        if not self._certain and not (self._chosen and (not late or self._known_by_its_print())):
            self._is_found()  # perhaps the table was not there before
            self._chosen = False
            self._memory.forget()
            return taken
        if late and not self.lost:
            log.info("The table is out of sight")
            self.lost = True
            self._next_tour, self._vain = taken.t, 0
            self._watch.out_of_sight(True)
        tour = self.lost and self._next_tour <= min(
            taken.t, self._next_search
        )  # the one that has waited longer
        if tour and not waiting and self._known_by_its_print():
            self._asked, self._next_tour = taken.t, taken.t + _WAITS[0]
            self._watch.look_everywhere()
        elif not self.lost or (taken.t >= self._next_search and not waiting):
            self._asked, self._next_search = taken.t, taken.t + _BETWEEN_SEARCHES
            self._watch.look_around()
        return taken if self.lost else None

    def _search(self, taken: _Taken, here: Rect, covered: Sequence[Rect]) -> _Taken | None:
        """In a wider picture. If the table is found, that is as good as a picture of its place."""
        self._asked = None
        if self._missing is None:
            return None
        place = self._memory.find(
            taken.picture, (here.w, here.h), covered, lambda: not self._is_another_game(taken, here)
        )
        if place is not None:
            return self._go_on_at(place, taken, here)
        self._searched = taken.t
        self._other_print = self._is_only_felt(taken, here)
        if self._other_print and self._toured < self._missing and self._known_by_its_print():
            self._asked = taken.t
            self._watch.look_everywhere()  # it may be shown in another size
            return None
        return self._with_other_print(taken, here) if self._other_print else None

    def _is_only_felt(self, taken: _Taken, here: Rect) -> bool:
        table = taken.part(here)
        covered = table.covered_parts(self._watch.covered)
        return self._memory.has_the_colours(table.picture, covered) and not self._is_another_game(taken, here)

    def _is_another_game(self, taken: _Taken, here: Rect) -> bool:
        """Is what looks like the table at its place another one? That is decided only once, for more cards may come."""
        if self._other_game is None:
            self._other_game = self._has_another_round(taken.part(here))
        return self._other_game

    def _has_another_round(self, table: _Taken) -> bool:
        """A moment ago there were the cards of a round. Is there another whole round now? A table that changes its
        print when it deals does not have all the cards at once, or it has changed its print before."""
        if not self.has_been_seen or (self._missing is not None and table.t - self._missing > _SAME_ROUND):
            return False
        picture = table.picture.copy()
        _paint_over(picture, table.covered_parts(self._watch.covered))
        same = self._same_round(picture)
        self._changes_its_print |= same is True
        return same is False and not self._changes_its_print

    def _with_other_print(self, taken: _Taken, here: Rect) -> _Taken | None:
        """It is at its place and nowhere else. So this is how it looks from now on."""
        self._memory.forget()
        return self._go_on_at((here.x - taken.region.x, here.y - taken.region.y), taken, here)

    def _go_on_at(self, place: tuple[int, int], taken: _Taken, here: Rect) -> _Taken | None:
        """That is where it is in this wider picture, and nothing else has changed."""
        self._is_seen()
        x, y = place
        there = Rect(taken.region.x + x, taken.region.y + y, here.w, here.h)
        if there != here:
            self._watch.move_to(there)
        self._is_found()  # only now: whoever hears that the table is back knows where it is
        if min(x, y) < 0 or x + here.w > taken.region.w or y + here.h > taken.region.h:
            return None
        return replace(taken, picture=taken.picture[y : y + here.h, x : x + here.w].copy(), region=there)

    def _search_everywhere(self, taken: _Taken, here: Rect) -> _Taken | None:
        """On all screens, and also in other sizes."""
        self._asked = None
        if not (self.lost or self._watch.off_screen or self._other_print):
            return None  # it is back by now
        if not ((self._certain or self._chosen) and self._known_by_its_print()):
            return None
        assert self._finder is not None
        for screen in map(taken.part, taken.screens):
            place = self._finder.find(screen.picture, screen.covered_parts(self._watch.covered))
            if place is not None:
                there = Rect(screen.region.x + place.x, screen.region.y + place.y, place.w, place.h)
                if (there.w, there.h) == (here.w, here.h):
                    wider = taken.part(_around(there))
                    exactly = self._memory.find(wider.picture, None, wider.covered_parts(self._watch.covered))
                    if exactly is not None:
                        return self._go_on_at(exactly, wider, here)
                    if _is_near(there, here) and self._is_another_game(taken, here):
                        continue
                self.elsewhere = taken.part(there)
                return None
        self._toured = taken.t
        self._next_tour = taken.t + _WAITS[min(self._vain, len(_WAITS) - 1)]
        self._vain += 1
        if self._other_print and self._is_only_felt(taken, here):
            return self._with_other_print(taken, here)
        return None

    def _known_by_its_print(self) -> bool:
        """Can it be found in another size?"""
        if self._finder is None and (look := self._memory.look) is not None:
            self._finder = TableFinder(look, cards_on_it=self._just_found and self._unseen)
        return self._finder is not None and self._finder.can_be_found

    def is_nowhere_else(self, since: float) -> bool:
        """Has the table been searched for in vain since then? If not, that is done now."""
        searched, toured = self._searched > since, self._toured > since or not self._known_by_its_print()
        if not searched:
            self._next_search = min(self._next_search, since)
        if not toured:
            self._next_tour = min(self._next_tour, since)
        return searched and toured

    def is_another(self, memory: TableMemory) -> None:
        """What is seen now is the table from now on, and this is how it looks."""
        self._is_found()
        self._memory, self._certain = memory, True

    def is_certain(self) -> None:
        """Its cards were seen."""
        if not (self._certain or self._chosen):
            self._memory.forget()  # what was learned before may be the look of something else
        self._certain = True

    def _is_seen(self) -> None:
        """For the first time? Then this is how it looks today. It is not darkened for a moment, and what lies on it may
        be cards."""
        if self._unseen and (self._just_found or self._memory.dark):
            self._memory.forget()
        self._unseen = False

    def _is_found(self) -> None:
        self._missing = self._asked = self._finder = self._other_game = None
        self._other_print = False
        if self.lost:
            self.lost = False
            self._watch.out_of_sight(False)


def _paint_over(picture: np.ndarray, places: Iterable[Rect]) -> None:
    """Our own windows look like a table in places."""
    for place in places:
        picture[place.y : place.bottom, place.x : place.right] = _COVER


def _partly_there(known: Sequence[tuple[str, Rect]], shown: Sequence[tuple[str, Rect]]) -> bool:
    """Are some of the ``known`` cards among those ``shown``, where they were, but not all of them? Then the same
    table is seen, such as beside another window, and the other cards are still on it."""
    return min(2, len(shown)) <= _still_there(known, shown) < len(known)


def _is_same_round(known: Sequence[tuple[str, Rect]], shown: Sequence[tuple[str, Rect]]) -> bool | None:
    """Do the cards ``shown`` belong to the round of the ``known`` ones? None if they do not tell. In a tenth of all
    other games, and in a third of those of the same maker, one of them is there by chance. Two that are at least half
    of them are there in 1 or 3 of 100, and in 95 of 100 pictures of the same round."""
    there, most = _still_there(known, shown, 2.0), min(len(known), len(shown))
    if there >= max(1, min(2, most), most / 2):
        return True
    return False if known and len(shown) >= _ROUND else None


def _still_there(
    known: Sequence[tuple[str, Rect]], shown: Sequence[tuple[str, Rect]], near: float = 1.0
) -> int:
    """How many of the ``known`` cards are among those ``shown``, about where they were, give or take so many times
    the height of their rank?"""
    there = 0
    for label, place in known:
        (x, y), far = place.center, near * place.h
        there += any(
            other == label and abs(box.center[0] - x) <= far and abs(box.center[1] - y) <= far
            for other, box in shown
        )
    return there


def _is_near(place: Rect, other: Rect) -> bool:
    return max(abs(place.x - other.x), abs(place.y - other.y)) <= _NEAR * other.w


def _around(region: Rect) -> Rect:
    return Rect(region.x - region.w, region.y - region.h, 3 * region.w, 3 * region.h)


def _all_of(screens: Iterable[Rect]) -> Rect:
    left, top = min(s.x for s in screens), min(s.y for s in screens)
    return Rect(left, top, max(s.right for s in screens) - left, max(s.bottom for s in screens) - top)


def _first_line(problem: Exception) -> str:
    text = str(problem).strip() or type(problem).__name__
    return text.splitlines()[0][:60]
