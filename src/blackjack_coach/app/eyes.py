"""Watches the table on threads of its own, so that the window never waits for a picture.

One thread takes pictures, the other recognises what is on them. Between them there is room for exactly one
picture: if recognition needs longer for once, older pictures are dropped and never queue up. So what the panel
says is always about the present.

The first look is special. When watching begins in the middle of a round, some cards already lie on the table and
may have been counted before. So everything that is found in the first moment is handed over together, marked
as a first look, and the session sorts out what is new.

When the simulator's window is moved, the watched part of the screen moves with it. The pictures then look as
they did before, so nobody else has to know.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, Signal

from ..config import VisionConfig
from ..interfaces import Calibration, Rect, TableEvent
from ..vision import NotOnScreen, ScreenGrabber, TableWatcher, WindowFollower, load_rank_model

log = logging.getLogger(__name__)

#: Seconds in which the cards that already lie on the table are found. It takes a few pictures more than one card
#: needs, however slowly they come. If cards are seen but none is clear yet, it lasts longer, but not for ever.
FIRST_LOOK, _LONGEST_FIRST_LOOK = 0.8, 3.0
_MORE_PICTURES = 2
#: The table is looked for so long, in seconds. If it is not found by then, it must have changed its look, and what lies
#: on it is compared with the cards known so far, as if the table had been chosen again. So long it takes at most until
#: the wider picture for a search is there.
_LONGEST_SEARCH, _LONGEST_WAIT = 0.6, 0.5
#: In case the table was only hard to find, its old look is searched for so many times more, once a second.
_MORE_SEARCHES = 10
#: Seconds until the next try when no picture can be taken.
_RETRY = 2.0
#: Our own windows are painted over in this colour before anybody looks at the picture.
_COVER = (64, 64, 64)
_FAILED = "Card recognition failed. Details are in the log file."


class Camera(Protocol):
    def grab(self, region: Rect) -> np.ndarray: ...


type CameraMaker = Callable[[], AbstractContextManager[Camera]]
type WatcherMaker = Callable[[Calibration, VisionConfig], TableWatcher]


@dataclass(frozen=True, slots=True)
class Sighting:
    """What happened on the table, in causal order."""

    events: tuple[TableEvent, ...]
    #: These cards lay there when watching began. May be empty.
    first_look: bool = False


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
        self._covered: tuple[Rect, ...] = ()
        self._noted: set[str] = set()
        self._said.connect(self._pass_on, Qt.ConnectionType.QueuedConnection)

    @property
    def open(self) -> bool:
        return self._watch is not None

    def start(self, calibration: Calibration, vision: VisionConfig) -> None:
        """Watch this region from now on. What was known about the table is forgotten."""
        self.stop()
        self._watch = _Watch(calibration, vision, self._camera, self._watcher, self._said.emit)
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
        camera: CameraMaker,
        watcher: WatcherMaker,
        say: Callable[[_Watch, str, Any], None],
    ) -> None:
        #: Our own windows. Replaced as a whole, so both threads may read it at any time.
        self.covered: tuple[Rect, ...] = ()
        self._calibration, self._vision = calibration, vision
        #: Where the table is now. Also replaced as a whole, by the thread that recognises.
        self._region = calibration.region
        self._look_around = threading.Event()  # the next picture should show more than that
        self._camera, self._watcher = camera, watcher
        self._say_to = say
        self._over, self._paused = threading.Event(), threading.Event()
        self._pictures = _Newest()
        self._orders: queue.SimpleQueue[Callable[[TableWatcher], None]] = queue.SimpleQueue()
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

    def order(self, order: Callable[[TableWatcher], None]) -> None:
        """Something to be done with the watcher, on its own thread."""
        self._orders.put(order)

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
                        t, covered, region = time.monotonic(), self.covered, self._region
                        if self._look_around.is_set():
                            self._look_around.clear()
                            region = _around(region)
                        self._pictures.put(_Taken(camera.grab(region), region, t, covered))
                        self._trouble("camera", "")
                        # If that took too long, go on from here instead of trying to catch up.
                        due = max(due + period, time.monotonic() + 0.005)
            except NotOnScreen as problem:
                self._trouble("camera", str(problem))
                self._over.wait(_RETRY)
            except Exception as problem:  # each system fails in its own way, and it may be over in a moment
                log.warning("No picture of the screen: %r", problem)
                self._trouble("camera", f"The screen cannot be captured ({_first_line(problem)}).")
                self._over.wait(_RETRY)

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
        watcher = self._watcher(self._calibration, self._vision)
        for complaint in watcher.complaints:
            self._say("note", complaint)
        table = _MovingTable(self)
        first: list[TableEvent] | None = []
        began: float | None = None
        pictures, cards = 0, -1
        while not self._over.is_set():
            taken = self._pictures.take(0.1)
            while not self._orders.empty():
                self._orders.get()(watcher)
            taken = table.follow(taken) if taken is not None else None
            if taken is None:
                continue
            if table.look_again:
                table.look_again = False
                watcher.reset()
                first, began, pictures, cards = [], None, 0, -1
            picture, t = taken.picture, taken.t
            for place in taken.covered_parts(self.covered):
                picture[place.y : place.bottom, place.x : place.right] = _COVER
            try:
                events = watcher.process(picture, t)
            except Exception:  # one bad picture must not end the watching
                log.exception("Recognition failed")
                self._trouble("recognition", _FAILED)
                continue
            self._trouble("recognition", "")
            seen = watcher.last_observation
            if seen is not None and len(seen.cards) != cards:
                cards = len(seen.cards)
                self._say("in_view", cards)
            if first is not None:
                began = t if began is None else began
                pictures += 1
                first += events
                enough = pictures >= self._vision.confirm_frames + _MORE_PICTURES
                clear = bool(first) or cards <= 0 or t - began >= _LONGEST_FIRST_LOOK
                if t - began >= FIRST_LOOK and enough and clear:
                    self._say("saw", Sighting(tuple(first), first_look=True))
                    first = None
            elif events:
                self._say("saw", Sighting(tuple(events)))

    # .. a table that moves ..

    def look_around(self) -> None:
        self._look_around.set()

    @property
    def region(self) -> Rect:
        return self._region

    def move_to(self, region: Rect) -> None:
        self._region = region
        self._say("moved", region)


@dataclass(frozen=True, slots=True, eq=False)
class _Taken:
    """A picture of a part of the screen."""

    picture: np.ndarray
    region: Rect
    t: float
    covered: tuple[Rect, ...]  # by our own windows at that moment

    def covered_parts(self, now: Sequence[Rect]) -> list[Rect]:
        """The parts of the picture where our own windows are, or are by now."""
        parts = []
        for place in (*self.covered, *now):
            left, top = max(0, place.x - self.region.x), max(0, place.y - self.region.y)
            right, bottom = place.right - self.region.x, place.bottom - self.region.y
            if right > left and bottom > top:
                parts.append(Rect(left, top, right - left, bottom - top))
        return parts


class _MovingTable:
    """Lets the pictures through that show the table at its place. Otherwise it looks where the table is."""

    def __init__(self, watch: _Watch) -> None:
        self._watch = watch
        self._follower = WindowFollower()
        #: Since when the table is not at its place, and when a wider picture was asked for that is not there yet.
        self._lost: float | None = None
        self._asked: float | None = None
        #: The table was out of sight. Nobody knows what happened to its cards in the meantime.
        self.look_again = False
        self._searches, self._next_search = 0, 0.0

    def follow(self, taken: _Taken) -> _Taken | None:
        """The picture, if it can be recognised."""
        here = self._watch.region
        covered = taken.covered_parts(self._watch.covered)
        if taken.region == here:
            if self._asked is not None and taken.t - self._asked < _LONGEST_WAIT:
                return None
            self._asked = None
            if self._follower.in_place(taken.picture, taken.t, covered):
                self._lost = None
                if self._searches and taken.t >= self._next_search:
                    self._searches, self._next_search = self._searches - 1, taken.t + 1.0
                    self._watch.look_around()
                return taken
            self._lost = taken.t if self._lost is None else self._lost
            if taken.t - self._lost > _LONGEST_SEARCH:
                log.info("The table is not found again")
                self._lost = None
                self._follower.give_up()
                self._searches, self._next_search = _MORE_SEARCHES, taken.t + 1.0
                self.look_again = True
                return taken
            self._asked = taken.t
            self._watch.look_around()
        elif taken.region == _around(here):
            self._asked = None
            if self._lost is not None:
                place = self._follower.find(taken.picture, (here.w, here.h), covered)
            else:
                place = self._follower.find_as_before(taken.picture, covered)
                if place is not None:
                    self._searches, self.look_again = 0, True
            if place is not None:
                self._lost = None
                there = Rect(taken.region.x + place[0], taken.region.y + place[1], here.w, here.h)
                if there != here:
                    self._watch.move_to(there)
        return None  # that was a wider picture, or one from before the table was found at its new place


def _around(region: Rect) -> Rect:
    return Rect(region.x - region.w, region.y - region.h, 3 * region.w, 3 * region.h)


def _first_line(problem: Exception) -> str:
    text = str(problem).strip() or type(problem).__name__
    return text.splitlines()[0][:60]
