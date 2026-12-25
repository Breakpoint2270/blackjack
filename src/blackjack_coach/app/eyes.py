"""Watches the table on threads of its own, so that the window never waits for a picture.

One thread takes pictures, the other recognises what is on them. Between them there is room for exactly one
picture: if recognition needs longer for once, older pictures are dropped and never queue up. So what the panel
says is always about the present.

The first look is special. When watching begins in the middle of a round, some cards already lie on the table and
may have been counted before. So everything that is found in the first moment is handed over together, marked
as a first look, and the session sorts out what is new.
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
from ..vision import ScreenGrabber, TableWatcher, load_rank_model

log = logging.getLogger(__name__)

#: Seconds in which the cards that already lie on the table are found.
FIRST_LOOK = 0.8
#: Seconds until the next try when no picture can be taken.
_RETRY = 2.0
#: Our own windows are painted over in this colour before anybody looks at the picture.
_COVER = (64, 64, 64)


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
    #: The number of cards in the picture, whenever it changes.
    in_view = Signal(int)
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
        if watch is self._watch:  # and not a late word from one that was stopped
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
                        t, covered = time.monotonic(), self.covered
                        self._pictures.put((camera.grab(self._calibration.region), t, covered))
                        self._trouble("camera", "")
                        # If that took too long, go on from here instead of trying to catch up.
                        due = max(due + period, time.monotonic() + 0.005)
            except Exception as problem:  # each system fails in its own way, and it may be over in a moment
                log.warning("No picture of the screen: %r", problem)
                self._trouble("camera", f"The screen cannot be captured ({_first_line(problem)}).")
                self._over.wait(_RETRY)

    # .. the second thread ..

    def _recognise(self) -> None:
        cv2.setNumThreads(1)  # the pictures are small, and the engine needs the other cores
        watcher = self._watcher(self._calibration, self._vision)
        first: list[TableEvent] | None = []
        began: float | None = None
        cards = -1
        while not self._over.is_set():
            taken = self._pictures.take(0.1)
            while not self._orders.empty():
                self._orders.get()(watcher)
            if taken is None:
                continue
            picture, t, covered = taken
            _paint_over(picture, self._calibration.region, (*covered, *self.covered))
            try:
                events = watcher.process(picture, t)
            except Exception:  # one bad picture must not end the watching
                log.exception("Recognition failed")
                self._trouble("recognition", "Card recognition failed. Details are in the log file.")
                continue
            self._trouble("recognition", "")
            seen = watcher.last_observation
            if seen is not None and len(seen.cards) != cards:
                cards = len(seen.cards)
                self._say("in_view", cards)
            if first is not None:
                began = t if began is None else began
                first += events
                if t - began >= FIRST_LOOK:
                    self._say("saw", Sighting(tuple(first), first_look=True))
                    first = None
            elif events:
                self._say("saw", Sighting(tuple(events)))


def _paint_over(picture: np.ndarray, region: Rect, places: Sequence[Rect]) -> None:
    for place in places:
        left, top = max(0, place.x - region.x), max(0, place.y - region.y)
        right, bottom = place.right - region.x, place.bottom - region.y
        if right > left and bottom > top:
            picture[top:bottom, left:right] = _COVER


def _first_line(problem: Exception) -> str:
    text = str(problem).strip() or type(problem).__name__
    return text.splitlines()[0][:60]
