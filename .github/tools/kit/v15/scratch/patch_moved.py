def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/verify/moved_window.py", ('''``python -m blackjack_coach.verify.moved_window`` plays at mock tables on a made-up desktop. Every few seconds the
table's window is moved, dragged, minimised or darkened, or another program's window or our own comes to lie over it
and is dragged aside. Sometimes that is so already when the watching begins, or the simulator has not been started
yet. The code that follows the table, recognises the cards and keeps the count is that of the app. Only the
time is made up, so the result does not depend on how fast this computer is.

Whenever the table has been in sight and at rest for a moment, the count is compared with the cards that were dealt.
The game goes on while its window is moved. While the table is hidden it waits, as it does when it is the user's turn,
and so it does until the user has had a look at it again.

Ends with exit code 1 if the count of a single table is wrong at the end, or if the count or the place of the window
was wrong in between.
''', '''``python -m blackjack_coach.verify.moved_window`` plays at mock tables on a made-up desktop. Every few seconds the
table's window is moved, dragged, minimised or darkened, or the browser's zoom is changed, or another program's window
or our own comes to lie over it and is dragged aside. Sometimes that is so already when the watching begins, or the
simulator has not been started yet, or the table is known from another day and is now somewhere else. The code that
follows the table, recognises the cards and keeps the count is that of the app. Only the time is made up, so the result
does not depend on how fast this computer is.

Whenever the table has been in sight and at rest for a moment, the count is compared with the cards that were dealt.
The game goes on while its window is moved. While the table is hidden it waits, as it does when it is the user's turn,
and so it does until the user has had a look at it again. After a change of the zoom the user waits until the panel no
longer says that the table is out of sight. If it goes on saying so, they choose the table again.

Ends with exit code 1 if the count of a single table is wrong at the end, or if the count or the place of the window
was wrong in between.
'''), ('''from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
''', '''from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from math import inf
'''), ('''from ..vision import TableWatcher
from ..vision.mock.play import mock_scene, workers
''', '''from ..vision import TableWatcher
from ..vision.memory import TableLook
from ..vision.mock.play import Scene, mock_scene, workers
'''), ('''SCREEN, TABLE = (1920, 1080), (1000, 640)
FPS = 15.0
''', '''SCREEN, TABLE = (1920, 1080), (1000, 640)
#: The steps of a browser in which the cards can be read and all of the table is on the screen.
ZOOMS = (0.8, 0.9, 1.0, 1.1, 1.25, 1.5)
FPS = 15.0
'''), ('''#: So long it takes the user to go on with a game that was hidden.
TO_LOOK = 1.5
''', '''#: So long it takes the user to go on with a game that was hidden.
TO_LOOK = 1.5
#: So long the app needs to search all screens, in seconds. Meanwhile it looks at no other picture.
SEARCH = 0.5
#: If the table is not found in so many seconds, the user chooses it again.
PATIENCE = 30.0
#: The place of a table in another size may be wrong by this share of its width.
OFF = 0.006
'''), ('''        self.at = (rng.randint(200, 700), rng.randint(120, 300))
        self.shown, self.brightness = True, 1.0
''', '''        self.at, self.zoom = (rng.randint(200, 700), rng.randint(120, 300)), 1.0
        self.shown, self.brightness = True, 1.0
'''), ('''    def somewhere(self) -> tuple[int, int]:
        """A place where all of the table is on the screen."""
        return self._rng.randint(0, SCREEN[0] - TABLE[0]), self._rng.randint(0, SCREEN[1] - TABLE[1])
''', '''    @property
    def table(self) -> Rect:
        """Where the table is, or was before it was minimised."""
        return Rect(*self.at, round(self.zoom * TABLE[0]), round(self.zoom * TABLE[1]))

    def somewhere(self) -> tuple[int, int]:
        """A place where all of the table is on the screen."""
        return self._rng.randint(0, SCREEN[0] - self.table.w), self._rng.randint(0, SCREEN[1] - self.table.h)

    def zoom_to(self, zoom: float) -> None:
        """Its middle stays where it is, as far as all of it stays on the screen."""
        x, y = self.table.center
        self.zoom = zoom
        w, h = self.table.w, self.table.h
        self.at = (
            min(max(0, round(x - w / 2)), SCREEN[0] - w),
            min(max(0, round(y - h / 2)), SCREEN[1] - h),
        )
'''), ('''def _minimised(desktop: Desktop, rng: random.Random) -> Iterator[None]:
''', '''def _zoomed(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    """One step after the other."""
    goal = rng.choice([zoom for zoom in ZOOMS if zoom != desktop.zoom])
    while desktop.zoom != goal:
        desktop.zoom_to(ZOOMS[ZOOMS.index(desktop.zoom) + (1 if goal > desktop.zoom else -1)])
        yield from _wait(rng.uniform(0.1, 0.8))


def _somewhere_else(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    """Perhaps in another size, and perhaps the simulator has yet to be started."""
    if rng.random() < 0.6:
        desktop.zoom_to(rng.choice(ZOOMS))
    desktop.at = desktop.somewhere()
    yield
    if rng.random() < 0.3:
        yield from _minimised(desktop, rng)


def _minimised(desktop: Desktop, rng: random.Random) -> Iterator[None]:
'''), ('''    #: Is it so when the watching begins? Then the place of the table is known from another day.
    at_once: bool = False
''', '''    #: Is it so when the watching begins? Then the place of the table is known from another day.
    at_once: bool = False
    #: Is it also known what the table looks like?
    known: bool = False
    #: Does the size change, too?
    zooms: bool = False
'''), ('''    "minimised": _Kind(_minimised),
''', '''    "zoomed": _Kind(_zoomed, zooms=True),
    "minimised": _Kind(_minimised),
'''), ('''    "the simulator started later": _Kind(_minimised, at_once=True),
}
''', '''    "the simulator started later": _Kind(_minimised, at_once=True),
    "somewhere else on another day": _Kind(_somewhere_else, at_once=True, known=True, zooms=True),
}
'''), ('''    compared: int
    wrong: int
    questions: int


class _Game:
    """Takes the place of the thread that takes pictures, and of the one who plays."""

    def __init__(self, table: Table) -> None:
        self._rng = rng = random.Random(f"moved window {table.seed}")
        self._scene = mock_scene(
            table.seed,
            seats=rng.randrange(3),
            size=TABLE,
            rounds=table.rounds,
            animated=table.animated,
            decision_delay=2.5,
        )
        line = self._line = self._scene.timeline
        self._mishap = MISHAPS[table.mishap]
''', '''    compared: int
    wrong: int
    questions: int
    #: How long the user has waited for the table to be found, each time, and how often they have chosen it again.
    waited: tuple[float, ...]
    chosen: int


class _Game:
    """Takes the place of the thread that takes pictures, and of the one who plays."""

    def __init__(self, table: Table, *, calm: bool = False) -> None:
        """Nothing happens to a window on a ``calm`` day."""
        self._table = table
        self._rng = rng = random.Random(f"moved window {table.seed}")
        self._seats = rng.randrange(3)
        #: The same game in every zoom that was used so far.
        self._scenes: dict[float, Scene] = {}
        self._played = 0.0  # seconds of the game, which may stand still
        line = self._line = self._in_zoom(1.0).timeline
        self._mishap = MISHAPS[table.mishap]
'''), ('''        self.happened = self.compared = self.wrong = self.questions = 0
        self._round_shown = 0  # when the app last looked
        self._pictures = 0
        self._played = 0.0  # seconds of the game, which may stand still
        self._rest = self._waits_until = 0.0
        self._next = 0.0 if self._mishap.at_once else rng.uniform(4, 7)
        if self._mishap.at_once and rng.random() < 0.7:  # a round has begun
            while len(self.dealt) < 3 or not self._my_turn():
                self._play_on()
            # Nobody can know which cards have gone by then.
            self.dealt = [card.label for card in self._scene.cards_at(self._played)]
        self._frame = self._scene.frame(self._played).copy()
        calibration = Calibration(Rect(*self.desktop.at, *TABLE), line.dealer_zone, line.player_zone)
        self.watch = eyes._Watch(
            calibration,
            VisionConfig(fps=FPS),
            not self._mishap.at_once,
            _no_camera,
            self._watcher,
            self._hear,
        )
        self._watchers: list[TableWatcher] = []
        self.watch._pictures = self  # type: ignore[assignment]

    def play(self) -> None:
        self.watch._follow_the_table()

    def _watcher(self, calibration: Calibration, vision: VisionConfig) -> TableWatcher:
        self._watchers.append(TableWatcher(calibration, vision))
        return self._watchers[-1]

    def take(self, timeout: float) -> eyes._Taken | None:
        """The next picture, as the thread that recognises asks for it."""
        self._pictures += 1
        now = self._pictures / FPS
        self._go_on(now)
        finished = self._line.finished_at is not None and self._played > self._line.finished_at
        if finished and self._rest > AT_REST:
            self.watch._over.set()
            return None
        region = self.watch.region
        if self.watch._look_around.is_set():
            self.watch._look_around.clear()
            region = eyes._around(region)
        self.watch.covered = self.desktop.ours
        return eyes._Taken(self.desktop.picture(self._frame, region), region, now, self.desktop.ours)

    def _go_on(self, now: float) -> None:
        waits = self._mishap.waits
        if self._going_on is None and now >= self._next and (not waits or self._my_turn()):
            self._going_on = self._mishap.happens(self.desktop, self._rng)
            self.happened += 1
        if self._going_on is not None and next(self._going_on, StopIteration) is StopIteration:
            self._going_on, self._next = None, now + self._rng.uniform(3, 8)
            self._waits_until = now + TO_LOOK if waits else 0.0
        if waits and (self._going_on is not None or now < self._waits_until):
            self._rest = 0.0
            return
''', '''        self.happened = self.compared = self.wrong = self.questions = self.chosen = 0
        self._round_shown = 0  # when the app last looked
        self._pictures = 0
        self._busy = 0  # so many pictures go by while all screens are searched
        self._rest = self._waits_until = 0.0
        #: Since when the user has been waiting for the table to be found, and how long that took the other times.
        self._waiting: float | None = None
        self.waited: list[float] = []
        self._next = inf if calm else 0.0 if self._mishap.at_once else rng.uniform(4, 7)
        if self._mishap.at_once and rng.random() < 0.7:  # a round has begun
            while len(self.dealt) < 3 or not self._my_turn():
                self._play_on()
            # Nobody can know which cards have gone by then.
            self.dealt = [card.label for card in self._scene.cards_at(self._played)]
        self._zones = line.dealer_zone, line.player_zone
        self._watchers: list[TableWatcher] = []
        look = _from_another_day(table) if self._mishap.known and not calm else None
        self.watch = self._watch(not self._mishap.at_once, look)
        self._is_over = False

    def _in_zoom(self, zoom: float) -> Scene:
        """The game as it is now. Its cards and their times are the same in every zoom."""
        scene = self._scenes.get(zoom)
        if scene is None:
            scene = self._scenes[zoom] = mock_scene(
                self._table.seed,
                seats=self._seats,
                size=TABLE,
                rounds=self._table.rounds,
                animated=self._table.animated,
                decision_delay=2.5,
                times=zoom,
            )
        scene.timeline.advance(self._played)
        return scene

    @property
    def _scene(self) -> Scene:
        return self._in_zoom(self.desktop.zoom)

    def _watch(self, just_chosen: bool, look: TableLook | None = None) -> eyes._Watch:
        calibration = Calibration(self.desktop.table, *self._zones)
        vision = VisionConfig(fps=FPS)
        watch = eyes._Watch(
            calibration, vision, just_chosen, _no_camera, self._watcher, self._hear, look=look
        )
        watch._pictures = self  # type: ignore[assignment]
        return watch

    def play(self) -> None:
        while not self._is_over:
            self.watch._follow_the_table()
            if self.watch._over.is_set() and not self._is_over:
                self.watch = self._watch(just_chosen=True)
                self.chosen += 1

    def _watcher(self, calibration: Calibration, vision: VisionConfig) -> TableWatcher:
        self._watchers.append(TableWatcher(calibration, vision))
        return self._watchers[-1]

    def take(self, timeout: float) -> eyes._Taken | None:
        """The next picture, as the thread that recognises asks for it."""
        for _ in range(self._busy + 1):
            self._pictures += 1
            self._go_on(self._pictures / FPS)
        self._busy = 0
        now = self._pictures / FPS
        finished = self._line.finished_at is not None and self._played > self._line.finished_at
        self._is_over = finished and self._rest > AT_REST
        if self._is_over or (self._waiting is not None and now - self._waiting > PATIENCE):
            self.watch._over.set()
            return None
        region, screens = self.watch.region, ()
        if self.watch._look_everywhere.is_set():
            self.watch._look_everywhere.clear()
            region = Rect(0, 0, *SCREEN)
            screens = (region,)
            self._busy = round(SEARCH * FPS)
        elif self.watch._look_around.is_set():
            self.watch._look_around.clear()
            region = eyes._around(region)
        ours = self.watch.covered = self.desktop.ours
        picture = self.desktop.picture(self._scene.frame(self._played), region)
        return eyes._Taken(picture, region, now, ours, screens)

    def _go_on(self, now: float) -> None:
        waits = self._mishap.waits
        if self._going_on is None and now >= self._next and (not waits or self._my_turn()):
            self._going_on = self._mishap.happens(self.desktop, self._rng)
            self.happened += 1
        if self._going_on is not None and next(self._going_on, StopIteration) is StopIteration:
            self._going_on, self._next = None, now + self._rng.uniform(3, 8)
            self._waits_until = now + TO_LOOK if waits else 0.0
            self._waiting = now if self._mishap.zooms else None
        if self._waiting is not None and now >= self._waits_until and not self.watch._told:
            self.waited.append(now - self._waiting)
            self._waiting, self._waits_until = None, now + TO_LOOK
        if waits and (self._going_on is not None or self._waiting is not None or now < self._waits_until):
            self._rest = 0.0
            return
'''), ('''        if self._line.moved(before, self._played):
            self._frame = self._scene.frame(self._played).copy()
            self._rest = 0.0
''', '''        if self._line.moved(before, self._played):
            self._rest = 0.0
'''), ('''    def _compare(self) -> None:
        self.compared += 1
        self.wrong += not self.is_right() or self.watch.region != Rect(*self.desktop.at, *TABLE)
''', '''    def _compare(self) -> None:
        self.compared += 1
        self.wrong += not self.is_right() or not self._is_there()

    def _is_there(self) -> bool:
        """Does the app know where the table is?"""
        here, there = self.watch.region, self.desktop.table
        off = OFF * there.w if self._mishap.zooms else 0
        edges = (here.x, there.x), (here.y, there.y), (here.right, there.right), (here.bottom, there.bottom)
        return all(abs(one - other) <= off for one, other in edges)
'''), ('''def _no_camera() -> eyes.AbstractContextManager[eyes.Camera]:
    raise AssertionError("the pictures are made up")
''', '''def _from_another_day(table: Table) -> TableLook | None:
    """What the app has on file about this table after a round in which nothing happened."""
    game = _Game(replace(table, rounds=1), calm=True)
    game.play()
    look = game.watch.look
    return None if look is None else TableLook.from_png(look.as_png())


def _no_camera() -> eyes.AbstractContextManager[eyes.Camera]:
    raise AssertionError("the pictures are made up")
'''), ('''        game.wrong,
        game.questions,
    )
''', '''        game.wrong,
        game.questions,
        tuple(game.waited),
        game.chosen,
    )
'''), ('''    kinds: dict[str, Counter[str]] = {}
    for r in results:
        sums = kinds.setdefault(r.table.mishap, Counter())
''', '''    kinds: dict[str, Counter[str]] = {}
    waited: list[float] = []
    for r in results:
        sums = kinds.setdefault(r.table.mishap, Counter())
        waited += r.waited
'''), ('''            wrong=r.wrong,
            questions=r.questions,
        )
''', '''            wrong=r.wrong,
            questions=r.questions,
            chosen=r.chosen,
        )
'''), ('''            f"{s['wrong']} of {s['compared']} times in between; {s['questions']} questions"
        )
''', '''            f"{s['wrong']} of {s['compared']} times in between; {s['questions']} questions"
            + (f"; chosen again {s['chosen']} times" if s["chosen"] else "")
        )
    if waited:
        print(
            f"After a change of the size the table was back after {median(waited):.1f} seconds, "
            f"at most after {max(waited):.1f}"
        )
'''), ('''from math import inf
''', '''from math import inf
from statistics import median
'''))
