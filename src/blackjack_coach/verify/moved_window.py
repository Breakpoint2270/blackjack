"""Does the count stay right when something happens to the simulator's window?

``python -m blackjack_coach.verify.moved_window`` plays at mock tables on a made-up desktop. Every few seconds the
table's window is moved, dragged, minimised or darkened, or the browser's zoom is changed, or another program's window
or our own comes to lie over it and is dragged aside. Sometimes that is so already when the watching begins, or the
simulator has not been started yet, or the table is known from another day and is now somewhere else. The code that
follows the table, recognises the cards and keeps the count is that of the app. Only the time is made up, so the result
does not depend on how fast this computer is.

Whenever the table has been in sight and at rest for a moment, and when the user goes on with a game that was hidden,
the count is compared with the cards that were dealt, and what everybody has with what lies there. Half of the tables
look and play like that of blackjacktrainer.fyi, the others are made up.

The game goes on while its window is moved. While the table is hidden it waits, as it does when it is the user's turn,
and so it does until the user has had a look at it again. After a change of the zoom the user waits until the panel no
longer says that the table is out of sight. If it goes on saying so, they choose the table again.

Ends with exit code 1 if the count of a single table is wrong at the end, or if the count, the cards that somebody has
or the place of the window were wrong in between.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from math import inf
from statistics import median

import cv2
import numpy as np

from ..app import eyes
from ..app.session import GameSession
from ..config import AppConfig, VisionConfig, for_blackjacktrainer
from ..interfaces import (
    LABEL_TO_VALUE,
    AnswerRound,
    Calibration,
    CardQuestion,
    CorrectCard,
    Rect,
    RoundQuestion,
    Rules,
    full_shoe,
)
from ..vision import TableWatcher
from ..vision.memory import TableLook
from ..vision.mock.looks import themed_look
from ..vision.mock.play import Scene, mock_scene, workers
from ..vision.mock.scene import VisibleCard
from .whose import wrongly_shown

SCREEN, TABLE, TRAINERS_TABLE = (1920, 1080), (1000, 640), (1512, 806)
#: The steps of a browser in which the cards can be read.
ZOOMS = (0.8, 0.9, 1.0, 1.1, 1.25, 1.5)
FPS = 15.0
#: The table must have been in sight and its cards at rest for so many seconds before anything is compared.
AT_REST = 2.0
#: So long it takes the user to go on with a game that was hidden.
TO_LOOK = 1.5
#: So long the app needs to search all screens, in seconds. Meanwhile it looks at no other picture.
SEARCH = 0.5
#: If the table is not found in so many seconds, the user chooses it again.
PATIENCE = 30.0
#: The place of a table in another size may be wrong by this share of its width.
OFF = 0.006

type Mishap = Callable[[Desktop, random.Random], Iterator[None]]


def steps(size: tuple[int, int]) -> list[float]:
    """In these of them all of a table of this size is on the screen."""
    return [zoom for zoom in ZOOMS if all(zoom * side <= end for side, end in zip(size, SCREEN, strict=True))]


class Desktop:
    """A screen with a wallpaper, a few icons, the window of the table, and now and then somebody else's window."""

    def __init__(self, rng: random.Random, size: tuple[int, int] = TABLE) -> None:
        #: Of the table, if it is not enlarged.
        self.size = size
        at = rng.randint(200, 700), rng.randint(120, 300)
        self.at, self.zoom = (min(at[0], SCREEN[0] - size[0]), min(at[1], SCREEN[1] - size[1])), 1.0
        self.shown, self.brightness = True, 1.0
        self.note: tuple[np.ndarray, int, int] | None = None
        #: Is that window our own? The app knows where those are.
        self.note_is_ours = False
        self._rng = rng
        self._wallpaper = np.full((SCREEN[1], SCREEN[0], 3), _colour(rng), np.uint8)
        if rng.random() < 0.7:  # otherwise there is nothing but one colour
            for _ in range(60):
                x, y = rng.randrange(SCREEN[0]), rng.randrange(SCREEN[1])
                cv2.rectangle(self._wallpaper, (x, y), (x + 48, y + 48), _colour(rng), -1)
                _write(self._wallpaper, "Holiday 2024", x - 20, y + 70, (255, 255, 255))

    @property
    def table(self) -> Rect:
        """Where the table is, or was before it was minimised."""
        return Rect(*self.at, round(self.zoom * self.size[0]), round(self.zoom * self.size[1]))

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

    def picture(self, table: np.ndarray, region: Rect) -> np.ndarray:
        """What a picture of this part of the screen shows. Beyond the edge of the screen it is black."""
        things = [(self._wallpaper, 0, 0)]
        if self.shown:
            dark = table if self.brightness == 1 else (table * self.brightness).astype(np.uint8)
            things.append((dark, *self.at))
        if self.note is not None:
            things.append(self.note)
        picture = np.zeros((region.h, region.w, 3), np.uint8)
        for thing, x, y in things:
            _put(picture, thing, x - region.x, y - region.y)
        # Nothing is seen of a window beyond the edge.
        picture[max(0, SCREEN[1] - region.y) :] = 0
        picture[:, max(0, SCREEN[0] - region.x) :] = 0
        picture[: max(0, -region.y)] = 0
        picture[:, : max(0, -region.x)] = 0
        return picture

    @property
    def ours(self) -> tuple[Rect, ...]:
        """Where our own window is."""
        if self.note is None or not self.note_is_ours:
            return ()
        window, x, y = self.note
        return (Rect(x, y, window.shape[1], window.shape[0]),)


def _colour(rng: random.Random) -> tuple[int, int, int]:
    return rng.randrange(256), rng.randrange(256), rng.randrange(256)


def _write(picture: np.ndarray, text: str, x: int, y: int, ink: tuple[int, int, int]) -> None:
    cv2.putText(picture, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1)


def _put(picture: np.ndarray, thing: np.ndarray, x: int, y: int) -> None:
    """Paint it there, as far as it fits."""
    left, top = max(0, x), max(0, y)
    right, bottom = min(picture.shape[1], x + thing.shape[1]), min(picture.shape[0], y + thing.shape[0])
    if left < right and top < bottom:
        picture[top:bottom, left:right] = thing[top - y : bottom - y, left - x : right - x]


# -- What can happen. Every "yield" is one picture. --


def _moved(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    desktop.at = desktop.somewhere()
    yield


def _dragged(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    yield from _drag(desktop, desktop.somewhere(), rng.uniform(0.3, 2.5))


def _nudged(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    x, y = desktop.at
    desktop.at = x + rng.choice((-1, 1)) * rng.randint(1, 25), y + rng.randint(-25, 25)
    yield


def _zoomed(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    """One step after the other."""
    zooms = steps(desktop.size)
    goal = rng.choice([zoom for zoom in zooms if zoom != desktop.zoom])
    while desktop.zoom != goal:
        desktop.zoom_to(zooms[zooms.index(desktop.zoom) + (1 if goal > desktop.zoom else -1)])
        yield from _wait(rng.uniform(0.1, 0.8))


def _somewhere_else(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    """Perhaps in another size, and perhaps the simulator has yet to be started."""
    if rng.random() < 0.6:
        desktop.zoom_to(rng.choice(steps(desktop.size)))
    desktop.at = desktop.somewhere()
    yield
    if rng.random() < 0.3:
        yield from _minimised(desktop, rng)


def _minimised(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    desktop.shown = False
    yield from _wait(rng.uniform(0.2, 12))
    desktop.shown = True


def _restored_elsewhere(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    yield from _minimised(desktop, rng)
    desktop.at = desktop.somewhere()


def _darkened(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    desktop.brightness = rng.uniform(0.3, 0.75)
    yield from _wait(3)
    desktop.brightness = 1.0


def _covered(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    share = rng.choice(((0.4, 0.95), (0.6, 0.8), (1.02, 1.02), (0.35, 0.4), (0.9, 0.9), (1.3, 0.6)))
    width, height = int(desktop.size[0] * share[0]), int(desktop.size[1] * share[1])
    paper = rng.choice((235, 250, 45))
    ink = (30, 30, 30) if paper > 128 else (220, 220, 220)
    window = np.full((height, width, 3), paper, np.uint8)
    for y in range(24, height, 24):
        _write(window, "Dear all, please find the minutes of the last meeting attached. " * 3, 12, y, ink)
    yield from _lie_over_it(desktop, rng, window)


def _covered_by_us(desktop: Desktop, rng: random.Random) -> Iterator[None]:
    width, height = rng.choice(((340, 560), (240, 300), (620, 520)))
    window = np.full((height, width, 3), 30, np.uint8)
    for y in range(24, height, 24):
        _write(window, "Best action: Stand +0.123", 12, y, (220, 220, 220))
    desktop.note_is_ours = True
    yield from _lie_over_it(desktop, rng, window)


def _lie_over_it(desktop: Desktop, rng: random.Random, window: np.ndarray) -> Iterator[None]:
    """For a while. Then the window is dragged aside."""
    height, width = window.shape[:2]
    x = desktop.at[0] + rng.randint(*sorted((0, desktop.size[0] - width)))
    y = desktop.at[1] + rng.randint(*sorted((0, desktop.size[1] - height)))
    desktop.note = window, x, y
    yield from _wait(rng.uniform(0.5, 9))
    away = rng.choice(((1500, 0), (-1500, 0), (0, 1000), (900, 700)))
    for share_of_way in _steps(rng.uniform(0.4, 1.6)):
        desktop.note = window, round(x + share_of_way * away[0]), round(y + share_of_way * away[1])
        yield
    desktop.note = None


def _drag(desktop: Desktop, goal: tuple[int, int], seconds: float) -> Iterator[None]:
    (x, y), (to_x, to_y) = desktop.at, goal
    for share in _steps(seconds):
        desktop.at = round(x + share * (to_x - x)), round(y + share * (to_y - y))
        yield


def _steps(seconds: float) -> Iterator[float]:
    pictures = max(1, round(seconds * FPS))
    return (n / pictures for n in range(1, pictures + 1))


def _wait(seconds: float) -> Iterator[None]:
    for _ in _steps(seconds):
        yield


@dataclass(frozen=True, slots=True)
class _Kind:
    happens: Mishap
    #: Does the game wait meanwhile?
    waits: bool = True
    #: Is it so when the watching begins? Then the place of the table is known from another day.
    at_once: bool = False
    #: Is it also known what the table looks like?
    known: bool = False
    #: Does the size change, too?
    zooms: bool = False


MISHAPS: dict[str, _Kind] = {
    "moved": _Kind(_moved, waits=False),
    "moved a little": _Kind(_nudged, waits=False),
    "dragged": _Kind(_dragged, waits=False),
    "minimised": _Kind(_minimised),
    "minimised, then elsewhere": _Kind(_restored_elsewhere),
    "darkened": _Kind(_darkened),
    "another window over it": _Kind(_covered),
    "our own window over it": _Kind(_covered_by_us),
    "another window over it at first": _Kind(_covered, at_once=True),
    "the simulator started later": _Kind(_minimised, at_once=True),
    "zoomed": _Kind(_zoomed, zooms=True),
    "somewhere else on another day": _Kind(_somewhere_else, at_once=True, known=True, zooms=True),
}


# -- The game --


@dataclass(frozen=True, slots=True)
class Table:
    """What is played."""

    seed: int
    mishap: str
    rounds: int
    animated: bool
    #: One that looks and plays like blackjacktrainer.fyi.
    trainers: bool = False

    @property
    def size(self) -> tuple[int, int]:
        return TRAINERS_TABLE if self.trainers else TABLE

    @property
    def rules(self) -> Rules:
        return for_blackjacktrainer(AppConfig()).rules if self.trainers else Rules()


@dataclass(frozen=True, slots=True)
class Result:
    table: Table
    #: The ranks that were dealt face up, and the cards that the app has counted.
    dealt: int
    counted: int
    right: bool
    happened: int
    #: How often the count, the cards that everybody has and the place of the window were compared, and how often one
    #: of them was wrong.
    compared: int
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
        self._begin()
        self._mishap = MISHAPS[table.mishap]
        self._going_on: Iterator[None] | None = None
        self.desktop = Desktop(rng, table.size)
        self.session = GameSession(table.rules, manual=False)
        self.happened = self.compared = self.wrong = self.questions = self.chosen = 0
        self._round_shown = 0  # when the app last looked
        self._pictures = 0
        self._busy = 0  # so many pictures go by while all screens are searched
        self._rest = self._waits_until = 0.0
        self._lying: list[tuple[int, tuple[float, float, float, float]]] = []
        #: Since when the user has been waiting for the table to be found, and how long that took the other times.
        self._waiting: float | None = None
        self.waited: list[float] = []
        self._next = inf if calm else 0.0 if self._mishap.at_once else rng.uniform(4, 7)
        if self._mishap.at_once and not calm and rng.random() < 0.7:  # a round has begun
            while not self._is_finished() and (len(self.dealt) < 3 or not self._my_turn()):
                self._play_on()
            if self._is_finished():  # without any turn of mine
                self._begin()
            # Nobody can know which cards have gone by then.
            self._seen = {card.number: card for card in self._scene.cards_at(self._played)}
            self.dealt = [card.label for card in self._seen.values()]
        self._zones = self._line.dealer_zone, self._line.player_zone
        self._watchers: list[TableWatcher] = []
        look = _from_another_day(table) if self._mishap.known and not calm else None
        self.watch = self._watch(not self._mishap.at_once, look)
        self._is_over = False

    def _begin(self) -> None:
        #: The same game in every zoom that was used so far.
        self._scenes: dict[float, Scene] = {}
        self._played = 0.0  # seconds of the game, which may stand still
        self._frame: tuple[float, np.ndarray] | None = None  # the table as last drawn, and in which zoom
        self._line = self._in_zoom(1.0).timeline
        self.dealt: list[str] = []
        #: The cards as they lay last. Some tables take a lost hand away before the round is over.
        self._seen: dict[int, VisibleCard] = {}

    def _is_finished(self) -> bool:
        return self._line.finished_at is not None and self._played > self._line.finished_at

    def _in_zoom(self, zoom: float) -> Scene:
        """The game as it is now. Its cards and their times are the same in every zoom."""
        scene = self._scenes.get(zoom)
        if scene is None:
            scene = self._scenes[zoom] = mock_scene(
                self._table.seed,
                seats=self._seats,
                size=self._table.size,
                rules=self._table.rules,
                look=themed_look("trainer", seed=self._table.seed, seats=self._seats)
                if self._table.trainers
                else None,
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

    @property
    def _table_now(self) -> np.ndarray:
        """Drawn anew only if something has changed."""
        if self._frame is None or self._frame[0] != self.desktop.zoom:
            self._frame = self.desktop.zoom, self._scene.frame(self._played).copy()
        return self._frame[1]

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
                self._choose_again()

    def _choose_again(self) -> None:
        now = self._pictures / FPS
        assert self._waiting is not None
        self.waited.append(now - self._waiting)
        self._waiting, self._waits_until = None, now + TO_LOOK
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
        self._is_over = self._is_finished() and self._rest > AT_REST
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
        picture = self.desktop.picture(self._table_now, region)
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
            if self._going_on is None and self._waiting is None and now + 1 / FPS >= self._waits_until:
                self._compare()  # by now the user has looked at what the app shows, and goes on
            return
        before = self._played
        self._play_on()
        if self._line.moved(before, self._played):
            self._frame = None
        cards = self._scene.cards_at(self._played)
        lying = [(card.number, card.rank) for card in cards]
        if self._going_on is not None or lying != self._lying or not all(card.resting for card in cards):
            self._lying, self._rest = lying, 0.0
        else:
            self._rest += 1 / FPS
        if AT_REST <= self._rest < AT_REST + 1 / FPS:
            self._compare()

    def _play_on(self) -> None:
        """Until the next picture."""
        self._played += 1 / FPS
        self._line.advance(self._played)
        self._seen |= {card.number: card for card in self._scene.cards_at(self._played) if card.flat}
        for line in self._line.truth(self._played):
            if line.data["type"] == "card":
                self.dealt.append(line.data["label"])

    def _my_turn(self) -> bool:
        """Nothing moves, and nothing is about to."""
        return not self._line.moved(max(0.0, self._played - 0.8), self._played + 0.1)

    def is_right(self) -> bool:
        left = list(full_shoe(self._table.rules.decks))
        for label in self.dealt:
            left[LABEL_TO_VALUE[label] - 1] -= 1
        return tuple(left) == self.session.unseen

    def _compare(self) -> None:
        self.compared += 1
        self.wrong += not (self.is_right() and self._is_there() and self._has_everybody_their_cards())

    def _has_everybody_their_cards(self) -> bool:
        lying = self._scene.cards_at(self._played)
        if not lying:  # the last round can still be seen in the panel
            return True
        latest = max(card.round for card in lying)
        return not wrongly_shown(self.session, [c for c in self._seen.values() if c.round == latest])

    def _is_there(self) -> bool:
        """Does the app know where the table is?"""
        here, there = self.watch.region, self.desktop.table
        off = OFF * there.w if self._mishap.zooms else 0
        edges = (here.x, there.x), (here.y, there.y), (here.right, there.right), (here.bottom, there.bottom)
        return all(abs(one - other) <= off for one, other in edges)

    def _hear(self, watch: eyes._Watch, name: str, value: object) -> None:
        if not isinstance(value, eyes.Sighting):
            return
        if value.first_look:
            self.session.first_look(value.events)
        else:
            for event in value.events:
                self.session.handle(event)
        round_now = max((card.round for card in self._scene.cards_at(self._played)), default=0)
        for question in self.session.questions():  # the user tells the truth
            if isinstance(question, RoundQuestion):
                self.session.handle(AnswerRound(round_now == self._round_shown))
            elif isinstance(question, CardQuestion) and (place := self._place(question.card_id)):
                self.session.handle(CorrectCard(question.card_id, self._card_at(place)))
            else:
                continue
            self.questions += 1
        if value.cards:
            self._round_shown = round_now

    def _place(self, card_id: int) -> Rect | None:
        """Where the app sees this card now, if it does."""
        return self._watchers[-1].places.get(card_id - self.session._first_id)

    def _card_at(self, place: Rect) -> str | None:
        """What really lies there, if anything. In a tight hand, more than one rank is near."""

        def off(card: VisibleCard) -> float:
            x, y, w, h = card.rank
            across, down = place.x + place.w / 2 - x - w / 2, place.y + place.h / 2 - y - h / 2
            return max(abs(across) / w, abs(down) / h)

        # Of two in the same place, the upper one is asked about.
        nearest = min(reversed(self._scene.cards_at(self._played)), key=off, default=None)
        return nearest.label if nearest is not None and off(nearest) < 1 else None


def _from_another_day(table: Table) -> TableLook | None:
    """What the app has on file about this table after two rounds in which nothing happened."""
    game = _Game(replace(table, rounds=2), calm=True)
    game.play()
    look = game.watch.look
    return None if look is None else TableLook.from_png(look.as_png())


def _no_camera() -> eyes.AbstractContextManager[eyes.Camera]:
    raise AssertionError("the pictures are made up")


def play(table: Table) -> Result:
    cv2.setNumThreads(1)
    game = _Game(table)
    game.play()
    return Result(
        table,
        len(game.dealt),
        game.session.cards_seen,
        game.is_right(),
        game.happened,
        game.compared,
        game.wrong,
        game.questions,
        tuple(game.waited),
        game.chosen,
    )


# -- The report --


def report(results: Iterable[Result]) -> bool:
    """Print a line for each kind of mishap. Returns whether everything was right all the time."""
    kinds: dict[str, Counter[str]] = {}
    waited: list[float] = []
    for r in results:
        sums = kinds.setdefault(r.table.mishap, Counter())
        waited += r.waited
        sums.update(
            tables=1,
            right=r.right,
            happened=r.happened,
            dealt=r.dealt,
            missing=max(0, r.dealt - r.counted),
            extra=max(0, r.counted - r.dealt),
            compared=r.compared,
            wrong=r.wrong,
            questions=r.questions,
            chosen=r.chosen,
        )
    for name, s in [*kinds.items(), ("all together", sum(kinds.values(), Counter()))]:
        print(
            f"{name}, {s['happened']} times: count right at the end of {s['right']} of {s['tables']} tables; "
            f"{s['dealt']:,} cards, {s['missing']} missing, {s['extra']} too many; count, cards or place wrong "
            f"{s['wrong']} of {s['compared']} times in between; {s['questions']} questions"
            + (f"; chosen again {s['chosen']} times" if s["chosen"] else "")
        )
    if waited:
        print(
            f"After a change of the size the table was back after {median(waited):.1f} seconds, "
            f"at most after {max(waited):.1f}"
        )
    return all(s["right"] == s["tables"] and not s["wrong"] for s in kinds.values())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.verify.moved_window", description=__doc__
    )
    parser.add_argument("--tables", type=int, default=10, help="for each kind of mishap")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4_800_000, help="seed of the first table")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--only", choices=MISHAPS, help="one kind of mishap")
    options = parser.parse_args(argv)
    kinds = [options.only] if options.only else list(MISHAPS)
    numbered = ((kind, n) for n in range(options.tables) for kind in kinds)
    tables = [
        # Without its animation the trainer's table takes a lost hand away at the moment when it gets its last card.
        Table(options.seed + number, kind, options.rounds, animated=n % 4 != 2, trainers=n % 2 == 1)
        for number, (kind, n) in enumerate(numbered)
    ]
    results = []
    with workers(options.processes) as pool:
        for result in pool.imap(play, tables):
            results.append(result)
            if not result.right or result.wrong:
                print(f"  not right all the time: {result}", flush=True)
    right = report(results)
    print("PASS" if right else "FAIL: the count, somebody's cards or the place of a table were wrong")
    return 0 if right else 1


if __name__ == "__main__":
    raise SystemExit(main())
