"""The two watching threads, with a camera and a recogniser that do what the test wants."""

import threading
import time

import cv2
import numpy as np
import pytest

from blackjack_coach.app import eyes as eyes_module
from blackjack_coach.app.eyes import Eyes, Sighting
from blackjack_coach.app.session import GameSession
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import (
    Calibration,
    CardRetracted,
    CardSeen,
    DetectedCard,
    FrameObservation,
    NewRound,
    Rect,
    RoundGoesOn,
    Rules,
    ShuffleSeen,
    Zone,
)
from blackjack_coach.vision.memory import TableMemory

REGION = Rect(100, 50, 40, 30)
CALIBRATION = Calibration(REGION, (0.0, 0.0, 1.0, 0.4), (0.0, 0.5, 1.0, 1.0))
VISION = VisionConfig(fps=60)


def seen(card_id: int) -> CardSeen:
    return CardSeen(card_id, "7", Zone.PLAYER, 0.0)


class Table:
    """Hands out pictures with a number in them, and reports for each what ``happens`` says."""

    known_cards = ()

    def __init__(self) -> None:
        self.happens = lambda number, picture, t: []
        self.pictures = self.opened = 0
        self.broken = None
        self.looked: list[tuple[int, float, np.ndarray]] = []
        self.threads: set[str] = set()
        self.told: list = []
        self.cards = 0
        #: If set, these cards are seen lying there.
        self.lying: tuple[DetectedCard, ...] | None = None
        self.watchers = 0
        self.complaints: tuple[str, ...] = ()
        self.table = TableMemory()  # which is told nothing, so every picture is taken for the table

    # .. as a camera ..

    def __enter__(self):
        self.opened += 1
        return self

    def __exit__(self, *_) -> None:
        self.opened -= 1

    def grab(self, region: Rect) -> np.ndarray:
        assert region == REGION
        self.threads.add(threading.current_thread().name)
        if self.broken:
            raise self.broken
        self.pictures += 1
        return np.full((region.h, region.w, 3), self.pictures % 250, np.uint8)

    # .. as a watcher ..

    def watcher(self, calibration: Calibration, vision: VisionConfig) -> "Table":
        assert calibration == CALIBRATION
        self.watchers += 1
        return self

    def process(self, picture: np.ndarray, t: float, covered: list[Rect]) -> list:
        self.covered = covered
        self.threads.add(threading.current_thread().name)
        number = int(picture[0, -1, 0])
        self.looked.append((number, t, picture))
        return self.happens(number, picture, t)

    @property
    def last_observation(self) -> FrameObservation:
        if self.lying is not None:
            return FrameObservation(0.0, self.lying)
        card = DetectedCard(Rect(0, 0, 5, 8), "7", 1.0, Zone.PLAYER)
        return FrameObservation(0.0, (card,) * self.cards)

    def teach_shuffle(self, t: float) -> None:
        self.told.append((threading.current_thread().name, t))

    def settle(self, card_id: int, label: str | None) -> None:
        self.told.append((threading.current_thread().name, card_id, label))


@pytest.fixture
def table() -> Table:
    return Table()


@pytest.fixture
def eyes(qtbot, table, monkeypatch):
    monkeypatch.setattr(eyes_module, "FIRST_LOOK", 0.15)
    monkeypatch.setattr(eyes_module, "_RETRY", 0.05)
    eyes = Eyes(camera=lambda: table, watcher=table.watcher)
    eyes.heard, eyes.troubles, eyes.views = [], [], []
    eyes.saw.connect(eyes.heard.append)
    eyes.trouble.connect(eyes.troubles.append)
    eyes.in_view.connect(eyes.views.append)
    yield eyes
    eyes.stop(wait=2.0)


def test_what_lies_there_when_watching_begins_is_reported_together(qtbot, eyes, table):
    table.happens = lambda number, *_: [seen(number)]
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: len(eyes.heard) >= 4, timeout=3000)
    first, *later = eyes.heard
    assert isinstance(first, Sighting) and first.first_look and len(first.events) >= 3
    assert [e.card_id for e in first.events] == sorted(e.card_id for e in first.events)
    assert all(not s.first_look and len(s.events) == 1 for s in later)
    ids = [e.card_id for s in eyes.heard for e in s.events]
    assert len(set(ids)) == len(ids)


def test_an_empty_table_is_a_first_look_too(qtbot, eyes):
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    qtbot.wait(100)
    assert eyes.heard == [Sighting((), first_look=True)]


def test_pictures_and_recognition_have_threads_of_their_own(qtbot, eyes, table):
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: len(table.looked) > 3, timeout=3000)
    assert table.threads == {"pictures", "recognition"}


def test_when_recognition_is_slow_only_the_latest_picture_is_looked_at(qtbot, eyes, table):
    def slowly(*_):
        time.sleep(0.1)
        return []

    table.happens = slowly
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: len(table.looked) >= 5, timeout=3000)
    numbers = [number for number, _, _ in table.looked]
    assert numbers[-1] - numbers[0] >= 3 * (len(numbers) - 1)
    assert time.monotonic() - table.looked[-1][1] < 0.3


def test_our_own_windows_are_painted_over(qtbot, eyes, table):
    eyes.cover([Rect(REGION.x + 5, REGION.y - 10, 10, 15), Rect(0, 0, 50, 50)])
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(table.looked), timeout=3000)
    number, _, picture = table.looked[-1]
    covered = np.zeros(picture.shape[:2], bool)
    covered[0:5, 5:15] = True
    assert (picture[covered] == 64).all() and (picture[~covered] == number).all()
    assert table.covered == [Rect(5, 0, 10, 5)], "and it is told where they are"


def test_a_pause_takes_no_pictures_and_forgets_nothing(qtbot, eyes, table):
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    eyes.pause(True)
    qtbot.wait(100)
    pictures = table.pictures
    qtbot.wait(150)
    assert table.pictures == pictures
    eyes.pause(False)
    qtbot.waitUntil(lambda: table.pictures > pictures, timeout=3000)
    assert table.watchers == 1 and len(eyes.heard) == 1


def test_a_screen_that_cannot_be_captured_is_reported_until_it_can(qtbot, eyes, table):
    table.broken = OSError("no display\nand more")
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.troubles), timeout=3000)
    qtbot.wait(150)
    assert eyes.troubles == ["The screen cannot be captured (no display)."]
    table.broken = None
    qtbot.waitUntil(lambda: eyes.troubles[-1] == "", timeout=3000)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)


def test_one_bad_picture_does_not_end_the_watching(qtbot, eyes, table):
    def fail_twice(number, *_):
        if number in (2, 3):
            raise RuntimeError("odd picture")
        return []

    table.happens = fail_twice
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    assert eyes.troubles == ["Card recognition failed. Details are in the log file.", ""]


def test_the_number_of_cards_is_told_when_it_changes(qtbot, eyes, table):
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: eyes.views == [0], timeout=3000)
    table.cards = 3
    qtbot.waitUntil(lambda: eyes.views == [0, 3], timeout=3000)
    qtbot.wait(80)
    assert eyes.views == [0, 3]


def test_a_shuffle_is_taught_on_the_thread_that_recognises(qtbot, eyes, table):
    eyes.teach_shuffle(1.0)  # nothing is being watched
    eyes.start(CALIBRATION, VISION)
    eyes.teach_shuffle(12.5)
    qtbot.waitUntil(lambda: bool(table.told), timeout=3000)
    assert table.told == [("recognition", 12.5)]


def test_what_the_user_calls_a_card_reaches_the_thread_that_recognises(qtbot, eyes, table):
    eyes.settle(3, "8")  # nothing is being watched
    eyes.start(CALIBRATION, VISION)
    eyes.settle(4, "9")
    eyes.settle(5, None)
    qtbot.waitUntil(lambda: len(table.told) == 2, timeout=3000)
    assert table.told == [("recognition", 4, "9"), ("recognition", 5, None)]


def test_nothing_is_heard_after_stopping(qtbot, eyes, table):
    table.happens = lambda number, *_: [NewRound(0.0)]
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: len(eyes.heard) > 1, timeout=3000)
    eyes.stop()
    assert not eyes.open
    count = len(eyes.heard)
    qtbot.wait(150)
    assert len(eyes.heard) == count and table.opened == 0


def test_starting_again_looks_with_fresh_eyes(qtbot, eyes, table):
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: len(eyes.heard) == 2, timeout=3000)
    assert table.watchers == 2 and all(s.first_look for s in eyes.heard)
    assert sum(t.name == "recognition" and t.is_alive() for t in threading.enumerate()) == 1


FAILED = "Card recognition failed. Details are in the log file."


def test_the_first_look_takes_enough_pictures_on_a_slow_computer(qtbot, eyes, table):
    """A card is reported when it was seen on three pictures. All that lie there belong to the first look."""

    def slowly(*_):
        time.sleep(0.1)  # so only two pictures fit into the usual time
        return [seen(1), seen(2)] if len(table.looked) == VISION.confirm_frames else []

    table.happens = slowly
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    assert eyes.heard == [Sighting((seen(1), seen(2)), first_look=True)]


def test_the_first_look_waits_for_cards_that_are_still_unclear(qtbot, eyes, table):
    table.cards = 2
    table.happens = lambda *_: [seen(1)] if len(table.looked) == 25 else []
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    assert eyes.heard == [Sighting((seen(1),), first_look=True)]


def test_the_first_look_does_not_wait_for_ever(qtbot, eyes, table, monkeypatch):
    monkeypatch.setattr(eyes_module, "_LONGEST_FIRST_LOOK", 0.4)
    table.cards = 2
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    assert eyes.heard == [Sighting((), first_look=True)]


def test_recognition_starts_again_if_it_has_stopped(qtbot, eyes, table, monkeypatch):
    """For example because a file could not be read at that moment."""
    make, tries = table.watcher, []

    def fail_twice(*of):
        tries.append(of)
        if len(tries) < 3:
            raise RuntimeError("cannot be loaded")
        return make(*of)

    monkeypatch.setattr(table, "watcher", fail_twice)
    eyes = Eyes(camera=lambda: table, watcher=table.watcher)
    heard, troubles = [], []
    eyes.saw.connect(heard.append)
    eyes.trouble.connect(troubles.append)
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: bool(heard), timeout=3000)
    eyes.stop(wait=2.0)
    assert troubles == [FAILED, ""] and heard[0].first_look


def test_what_the_recogniser_complains_about_is_said_once(qtbot, eyes, table):
    notes = []
    eyes.note.connect(notes.append)
    table.complaints = ("ranks-3.npz is damaged.",)
    for _ in range(2):
        heard = len(eyes.heard)
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda n=heard: len(eyes.heard) > n, timeout=3000)
    assert notes == ["ranks-3.npz is damaged."]


def test_cards_that_come_to_an_empty_table_are_a_first_look_again(qtbot, eyes, table):
    """Perhaps the simulator's window was not there yet when the watching began."""
    came = []

    def later(number, picture, t):
        if len(table.looked) in (30, 34, 80):
            came.append(len(came) + 1)
            return [seen(len(came))]
        return []

    table.happens = later
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: len(eyes.heard) == 3, timeout=5000)
    empty, first, third = eyes.heard
    assert empty == Sighting((), first_look=True)
    assert first == Sighting((seen(1), seen(2)), first_look=True)
    assert third == Sighting((seen(3),))


class Desk:
    """A screen with the window of a table on it."""

    SIZE = Rect(0, 0, 1000, 700)
    WINDOW = Rect(0, 0, 420, 300)

    def __init__(self) -> None:
        #: Where the rank of each card is, by its id.
        self.places = {n: Rect(60 * n, 200, 12, 20) for n in range(1, 6)}
        self.place: tuple[int, int] | None = (60, 50)
        self.window = self.drawn(1)
        self.cards = [CardSeen(1, "7", Zone.PLAYER, 0.0), CardSeen(2, "9", Zone.DEALER, 0.0)]
        self.watchers: list[Watcher] = []

    @classmethod
    def drawn(cls, look: int, felt: tuple[int, int, int] = (55, 95, 20)) -> np.ndarray:
        window = np.full((cls.WINDOW.h, cls.WINDOW.w, 3), felt, np.uint8)
        chance = np.random.default_rng(look)
        for x in range(10, 400, 66):
            for y in range(40, 290, 60):
                text = "".join(chance.choice(list("ABCDEFGHKLMN23456789"), 4))
                cv2.putText(window, text, (x, y), 0, 0.6, (255, 255, 255), 1)
        return window

    def screen(self) -> np.ndarray:
        screen = np.full((self.SIZE.h, self.SIZE.w, 3), 90, np.uint8)
        for x in range(0, self.SIZE.w, 40):
            cv2.line(screen, (x, 0), (x, self.SIZE.h), (150, 120, 20), 1)
        if self.place is not None:
            x, y = self.place
            screen[y : y + self.WINDOW.h, x : x + self.WINDOW.w] = self.window
        return screen

    def region(self) -> Rect:
        return Rect(*self.place, self.WINDOW.w, self.WINDOW.h)

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        pass

    def grab(self, region: Rect) -> np.ndarray:
        picture = np.zeros((region.h, region.w, 3), np.uint8)
        left, top = max(0, region.x), max(0, region.y)
        right, bottom = min(self.SIZE.w, region.right), min(self.SIZE.h, region.bottom)
        part = self.screen()[top:bottom, left:right]
        picture[top - region.y : bottom - region.y, left - region.x : right - region.x] = part
        return picture

    def watcher(self, *_) -> "Watcher":
        self.watchers.append(Watcher(self))
        return self.watchers[-1]


class Watcher:
    """Knows its table by the look, and reports each card on it once."""

    complaints = ()
    last_observation = FrameObservation(0.0, ())

    def __init__(self, desk: Desk) -> None:
        self.desk, self.table = desk, TableMemory()
        self.shown: list[np.ndarray] = []
        self.reported: list[CardSeen] = []
        #: Where each of them was when it was reported.
        self.known_cards: list[tuple[str, Rect]] = []
        self.word: ShuffleSeen | None = None

    def process(self, picture: np.ndarray, t: float, covered: list[Rect]) -> list:
        self.shown.append(picture.copy())
        self.table.remember(picture, t, [], covered)
        new = []
        if np.array_equal(picture, self.desk.window):
            new = [card for card in self.desk.cards if card not in self.reported]
            self.reported += new
            self.known_cards += [(card.label, self.desk.places[card.card_id]) for card in new]
        word, self.word = self.word, None
        return new if word is None else [*new, word]


@pytest.fixture
def desk() -> Desk:
    return Desk()


@pytest.fixture
def looking(qtbot, desk, monkeypatch):
    """Eyes that watch the window, and have had their first look."""
    monkeypatch.setattr(eyes_module, "FIRST_LOOK", 0.15)
    monkeypatch.setattr(eyes_module, "_BETWEEN_SEARCHES", 0.3)
    eyes = Eyes(camera=lambda: desk, watcher=desk.watcher)
    eyes.heard, eyes.moves, eyes.troubles = [], [], []
    eyes.saw.connect(eyes.heard.append)
    eyes.moved.connect(eyes.moves.append)
    eyes.trouble.connect(eyes.troubles.append)
    eyes.start(Calibration(desk.region(), CALIBRATION.dealer_zone, CALIBRATION.player_zone), VISION)
    qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
    yield eyes
    eyes.stop(wait=2.0)


BLUE = (120, 60, 20)
OUT_OF_SIGHT = "The table is out of sight. If it looks different now, choose it again in the menu."


def test_a_moved_window_is_followed_and_recognition_never_knows(qtbot, looking, desk):
    watcher = desk.watchers[0]
    for place in ((300, 200), (303, 199), (20, 380)):
        desk.place = place
        qtbot.waitUntil(lambda: bool(looking.moves) and looking.moves[-1] == desk.region(), timeout=3000)
        shown = len(watcher.shown)
        qtbot.waitUntil(lambda n=shown: len(watcher.shown) > n + 3, timeout=3000)
    assert all(np.array_equal(picture, desk.window) for picture in watcher.shown)
    assert len(looking.heard) == 1 and len(desk.watchers) == 1 and looking.troubles == []


def test_a_window_that_is_dragged_slowly_is_followed(qtbot, looking, desk):
    for step in range(30):
        desk.place = (60 + 10 * step, 50 + 8 * step)
        qtbot.wait(20)
    qtbot.waitUntil(lambda: bool(looking.moves) and looking.moves[-1] == desk.region(), timeout=3000)
    assert all(np.array_equal(picture, desk.window) for picture in desk.watchers[0].shown)


def test_the_new_place_is_reported_before_the_table_is_said_to_be_back(qtbot, looking, desk):
    said = []
    looking.moved.connect(lambda _: said.append("moved"))
    looking.trouble.connect(said.append)
    desk.place = None
    qtbot.waitUntil(lambda: said == [OUT_OF_SIGHT], timeout=5000)
    desk.place = (400, 250)
    qtbot.waitUntil(lambda: "" in said and "moved" in said, timeout=5000)
    assert said == [OUT_OF_SIGHT, "moved", ""]


@pytest.mark.parametrize("back_at", [(60, 50), (400, 250)])
def test_when_the_window_is_back_the_game_goes_on_where_it_stopped(qtbot, looking, desk, back_at):
    """What is seen in the meantime says nothing about the table. No card is counted again, and no round is over."""
    known = desk.watchers[0]
    desk.place = None
    qtbot.waitUntil(lambda: looking.troubles == [OUT_OF_SIGHT], timeout=5000)
    qtbot.wait(500)
    assert len(looking.heard) == 1
    desk.place = back_at
    qtbot.waitUntil(lambda: looking.troubles == [OUT_OF_SIGHT, ""], timeout=5000)
    assert looking.moves == ([] if back_at == (60, 50) else [desk.region()])
    third = CardSeen(3, "5", Zone.PLAYER, 0.0)
    desk.cards.append(third)
    qtbot.waitUntil(lambda: len(looking.heard) == 2, timeout=3000)
    assert looking.heard[1] == Sighting((third,))
    assert all(np.array_equal(picture, desk.window) for picture in known.shown)


def test_another_table_at_its_place_is_looked_at_afresh(qtbot, looking, desk):
    """The simulator may have changed its looks. The user is asked whether it is the same round."""
    desk.window = Desk.drawn(2, BLUE)
    qtbot.waitUntil(lambda: len(looking.heard) == 2, timeout=5000)
    assert looking.heard[1] == Sighting(tuple(desk.cards), first_look=True)
    assert looking.troubles == [OUT_OF_SIGHT, ""] and looking.moves == []
    qtbot.wait(300)
    assert len(looking.heard) == 2, "that is what it looks like now"


def test_known_cards_seen_beside_another_window_are_no_other_table(qtbot, looking, desk):
    """Another window lies over much of the table, and some of the cards can still be read beside it, where they were.
    That is not a new table with those cards on it. They have been counted, and the rest are under the window."""
    desk.cards.append(CardSeen(3, "5", Zone.PLAYER, 0.0))
    qtbot.waitUntil(lambda: len(looking.heard) == 2, timeout=3000)
    table, cards = desk.window, list(desk.cards)
    desk.window, desk.cards = Desk.drawn(2, BLUE), cards[:2]
    qtbot.waitUntil(lambda: len(desk.watchers) > 2, timeout=8000)  # it has been looked at afresh, and again
    assert len(looking.heard) == 2 and looking.troubles == [OUT_OF_SIGHT]
    desk.window, desk.cards = table, cards
    qtbot.waitUntil(lambda: looking.troubles == [OUT_OF_SIGHT, ""], timeout=5000)
    assert len(looking.heard) == 2


@pytest.mark.parametrize("other", ["other ranks", "other places"])
def test_another_table_with_fewer_cards_is_looked_at_afresh(qtbot, looking, desk, other):
    desk.cards.append(CardSeen(3, "5", Zone.PLAYER, 0.0))
    qtbot.waitUntil(lambda: len(looking.heard) == 2, timeout=3000)
    if other == "other ranks":
        cards = [CardSeen(1, "K", Zone.PLAYER, 0.0), CardSeen(2, "3", Zone.DEALER, 0.0)]
    else:
        cards = list(desk.cards[:2])
        desk.places = {n: Rect(60 * n, 90, 12, 20) for n in range(1, 6)}
    desk.window, desk.cards = Desk.drawn(2, BLUE), cards
    qtbot.waitUntil(lambda: len(looking.heard) == 3, timeout=8000)
    assert looking.heard[2] == Sighting(tuple(cards), first_look=True)


def test_other_words_on_the_same_felt_are_still_the_same_table(qtbot, looking, desk):
    desk.window = Desk.drawn(2)
    third = CardSeen(3, "5", Zone.PLAYER, 0.0)
    desk.cards.append(third)
    qtbot.waitUntil(lambda: len(looking.heard) == 2, timeout=5000)
    assert looking.heard[1] == Sighting((third,)) and looking.troubles == [] and len(desk.watchers) == 1


def test_a_window_without_cards_of_mine_and_the_dealer_is_no_table(qtbot, looking, desk):
    desk.cards.pop()
    desk.window = Desk.drawn(2, BLUE)
    qtbot.waitUntil(lambda: bool(looking.troubles), timeout=5000)
    qtbot.wait(700)
    assert looking.troubles == [OUT_OF_SIGHT] and len(looking.heard) == 1


@pytest.mark.parametrize("later", [False, True])
def test_a_shuffle_is_only_a_question_while_the_table_is_out_of_sight(qtbot, looking, desk, later):
    """It may be the message of the simulator, or a word in any other window."""
    desk.place = None
    qtbot.waitUntil(lambda: len(desk.watchers) == 2, timeout=5000)
    if later:
        qtbot.wait(400)
    desk.watchers[1].word = ShuffleSeen(1.0, reason="The table says so.")
    qtbot.waitUntil(lambda: len(looking.heard) == 2, timeout=3000)
    (event,) = looking.heard[1].events
    assert event.needs_confirmation and not looking.heard[1].first_look
    assert event.reason == "The table says so, but the table was out of sight."


def test_what_was_there_before_the_table_is_silently_forgotten(qtbot, desk, monkeypatch):
    """The user has chosen the place, and only then the simulator's window appears there."""
    monkeypatch.setattr(eyes_module, "FIRST_LOOK", 0.15)
    table, desk.window, cards, desk.cards = desk.window, Desk.drawn(2, BLUE), desk.cards, []
    eyes = Eyes(camera=lambda: desk, watcher=desk.watcher)
    heard, troubles = [], []
    eyes.saw.connect(heard.append)
    eyes.trouble.connect(troubles.append)
    eyes.start(Calibration(desk.region(), CALIBRATION.dealer_zone, CALIBRATION.player_zone), VISION)
    qtbot.waitUntil(lambda: bool(heard), timeout=3000)
    desk.window, desk.cards = table, cards
    qtbot.waitUntil(lambda: len(heard) == 2, timeout=5000)
    eyes.stop(wait=2.0)
    assert heard == [Sighting((), first_look=True), Sighting(tuple(cards), first_look=True)]
    assert troubles == []


@pytest.fixture
def begin(qtbot, desk, monkeypatch):
    """Starts eyes that watch the place where the table is by then."""
    monkeypatch.setattr(eyes_module, "FIRST_LOOK", 0.15)
    monkeypatch.setattr(eyes_module, "_BETWEEN_SEARCHES", 0.3)
    all_eyes = []

    def start(**how) -> Eyes:
        eyes = Eyes(camera=lambda: desk, watcher=desk.watcher)
        all_eyes.append(eyes)
        eyes.heard, eyes.moves, eyes.troubles = [], [], []
        eyes.saw.connect(eyes.heard.append)
        eyes.moved.connect(eyes.moves.append)
        eyes.trouble.connect(eyes.troubles.append)
        eyes.start(
            Calibration(desk.region(), CALIBRATION.dealer_zone, CALIBRATION.player_zone), VISION, **how
        )
        qtbot.waitUntil(lambda: bool(eyes.heard), timeout=3000)
        return eyes

    yield start
    for eyes in all_eyes:
        eyes.stop(wait=2.0)


def test_what_lies_at_the_remembered_place_at_first_is_not_followed(qtbot, desk, begin):
    """The app was started before the simulator, and another window lies there. It is dragged aside."""
    table, cards = desk.window, desk.cards
    desk.window, desk.cards = Desk.drawn(2, BLUE), []
    eyes, place = begin(), desk.place
    for step in range(1, 21):
        desk.place = place[0] + 25 * step, place[1] + 10 * step
        qtbot.wait(20)
    qtbot.wait(500)
    assert eyes.moves == []
    desk.window, desk.cards, desk.place = table, cards, place
    qtbot.waitUntil(lambda: len(eyes.heard) == 2, timeout=5000)
    assert eyes.heard[1] == Sighting(tuple(cards), first_look=True)
    desk.place = (300, 200)  # by now it is known what the table looks like
    qtbot.waitUntil(lambda: eyes.moves == [desk.region()], timeout=5000)


def test_the_table_that_was_just_chosen_is_followed_before_a_card_was_seen(qtbot, desk, begin):
    desk.cards = []
    eyes = begin(just_chosen=True)
    desk.place = (300, 200)
    qtbot.waitUntil(lambda: eyes.moves == [desk.region()], timeout=5000)


@pytest.mark.parametrize("zone", [Zone.PLAYER, Zone.DEALER])
def test_cards_on_one_side_do_not_make_it_the_table(qtbot, desk, begin, zone):
    """A single rank may be read in anything."""
    desk.cards = [card for card in desk.cards if card.zone is zone]
    eyes = begin()
    desk.place = (300, 200)
    qtbot.wait(800)
    assert eyes.moves == [] and eyes.troubles == []


@pytest.mark.parametrize("zones", [(Zone.OTHER, Zone.OTHER, Zone.DEALER), (Zone.OTHER,) * 3])
def test_three_cards_at_once_make_it_the_table_wherever_the_boxes_put_them(qtbot, desk, begin, zones):
    """With a box that does not fit, my cards are another player's. A minimised window must still be noticed."""
    desk.cards = [
        CardSeen(n, label, zone, 0.0) for n, (label, zone) in enumerate(zip("794", zones, strict=True), 1)
    ]
    eyes = begin()
    desk.place = None
    qtbot.waitUntil(lambda: eyes.troubles == [OUT_OF_SIGHT], timeout=5000)
    assert len(eyes.heard) == 1


def test_what_was_learned_before_the_cards_were_seen_is_forgotten_once(qtbot, desk, begin):
    """A window may have been lying over a part of the table until then."""
    cards, desk.cards = desk.cards, []
    begin()
    memory = desk.watchers[0].table
    qtbot.wait(200)
    before = memory._print
    assert before is not None
    desk.cards = cards
    qtbot.waitUntil(lambda: memory._print is not before and memory._print is not None, timeout=3000)
    after = memory._print
    qtbot.wait(300)
    assert memory._print is after


@pytest.mark.parametrize("one_by_one", [False, True])
def test_the_search_for_the_table_must_be_newer_than_the_cards_at_its_old_place(desk, one_by_one):
    """While the table is out of sight, its cards may be read at its old place: its window has come back a little to
    one side. The search that was in vain while it was away says nothing about that."""
    asked: list[float] = []

    def searched_in_vain(since: float) -> bool:
        asked.append(since)
        return True

    coming = [[card] for card in desk.cards] if one_by_one else [desk.cards]

    class Reads:
        last_observation = FrameObservation(0.0, ())
        known_cards = ()

        def process(self, picture, t, covered) -> list:
            return list(coming.pop(0)) if coming and t >= 20.0 else []

    looker = eyes_module._Looker(Reads(), 3, searched_in_vain)
    picture = np.zeros((4, 4, 3), np.uint8)
    looker.look(picture, 10.0, [])  # nothing to be seen for a long time
    for n in range(60):
        if (sighting := looker.look(picture, 20.0 + n / 15, [])) and sighting.cards:
            break
    assert sighting.first_look and len(sighting.cards) == 2
    assert asked and min(asked) >= 20.0


TWO = (CardSeen(1, "7", Zone.PLAYER, 0.0), CardSeen(2, "9", Zone.DEALER, 0.0))
NEXT = (CardSeen(3, "8", Zone.PLAYER, 0.0), CardSeen(4, "K", Zone.DEALER, 0.0))
NOTHING = [()] * 10


@pytest.mark.parametrize(
    ("story", "known"),
    [
        ([TWO], ["7", "9"]),
        ([TWO, [NewRound(0.0)], NEXT], ["8", "K"]),
        ([TWO, [NewRound(0.0), *NEXT]], ["8", "K"]),
        ([TWO, [NewRound(0.0)], [RoundGoesOn((1, 2))]], ["7", "9"]),
        ([TWO, [NewRound(0.0)], *NOTHING, [RoundGoesOn((1, 2))]], ["7", "9"]),
        ([TWO, [NewRound(0.0)], *NOTHING, NEXT], ["8", "K"]),
        ([TWO, [NewRound(0.0)], [CardSeen(11, "7", Zone.PLAYER, 0.0)], [NewRound(0.0)], NEXT], ["8", "K"]),
        (
            [
                TWO,
                [NewRound(0.0)],
                [CardSeen(11, "7", Zone.PLAYER, 0.0)],
                [RoundGoesOn((1, 2), ((11, 1),)), CardRetracted(11), NewRound(0.0)],
                [RoundGoesOn((1, 2))],
            ],
            ["7", "9"],
        ),
    ],
)
def test_while_it_is_not_certain_that_this_is_the_table_only_what_lies_there_now_counts(story, known):
    """A window may cover the cards before that is certain, until they seem to be gone. Then they are there again."""
    pictures = [list(events) for events in story]

    class Reads:
        last_observation = FrameObservation(0.0, ())
        known_cards = ()

        def process(self, picture, t, covered) -> list:
            return pictures.pop(0) if pictures else []

    looker = eyes_module._Looker(Reads(), 3, lambda since: not pictures)
    for n in range(60):
        sighting = looker.look(np.zeros((4, 4, 3), np.uint8), 20.0 + n / 2, [])
        if sighting and sighting.cards:
            break
    session = GameSession(Rules(), manual=False)
    session.first_look(sighting.events)
    assert [c.label for h in session.hand_views(lambda q: None) for c in h.cards] == known[:1]
    assert [c.label for c in session.dealer_cards] == known[1:]
    assert sighting.first_look and session.cards_seen == 2


WRONG_BOXES = (
    "The dealer's box and yours do not fit this table. Choose it again in the menu, with a round on it."
)


def lying(dealer: Zone, mine: Zone, x: int = 18) -> tuple[DetectedCard, ...]:
    """The dealer's card at the top and mine further down, with these zones."""
    return (DetectedCard(Rect(x, 2, 4, 3), "2", 1.0, dealer), DetectedCard(Rect(x, 20, 4, 3), "9", 1.0, mine))


def test_boxes_that_do_not_fit_the_cards_are_said_and_taken_back(qtbot, eyes, table, monkeypatch):
    monkeypatch.setattr(eyes_module, "_WRONG_FOR", 0.3)
    table.lying = lying(Zone.DEALER, Zone.DEALER)
    began = time.monotonic()
    eyes.start(CALIBRATION, VISION)
    qtbot.waitUntil(lambda: eyes.troubles == [WRONG_BOXES], timeout=3000)
    assert time.monotonic() - began >= 0.3, "not for a card that is only passing"
    table.lying = lying(Zone.DEALER, Zone.PLAYER)
    qtbot.waitUntil(lambda: eyes.troubles == [WRONG_BOXES, ""], timeout=3000)


def test_a_card_that_only_passes_a_box_is_not_taken_for_wrong_boxes(qtbot, eyes, table, monkeypatch):
    monkeypatch.setattr(eyes_module, "_WRONG_FOR", 0.5)

    def passing(number, *_):
        table.lying = lying(Zone.DEALER, Zone.DEALER if number % 40 < 10 else Zone.PLAYER)
        return []

    table.happens = passing
    eyes.start(CALIBRATION, VISION)
    qtbot.wait(1500)
    assert len(table.looked) > 40 and eyes.troubles == []


def test_my_box_may_be_empty_once_it_has_held_cards(qtbot, eyes, table, monkeypatch):
    monkeypatch.setattr(eyes_module, "_WRONG_FOR", 0.2)
    table.happens = lambda number, *_: [seen(1)] if number == 3 else []
    table.lying = lying(Zone.DEALER, Zone.OTHER)
    eyes.start(CALIBRATION, VISION)
    qtbot.wait(800)
    assert eyes.troubles == []


def test_a_table_out_of_sight_matters_more_than_its_boxes(qtbot, looking, desk, monkeypatch):
    monkeypatch.setattr(eyes_module, "_WRONG_FOR", 0.2)
    desk.watchers[0].last_observation = FrameObservation(0.0, lying(Zone.DEALER, Zone.DEALER, x=208))
    qtbot.waitUntil(lambda: looking.troubles == [WRONG_BOXES], timeout=3000)
    desk.place = None
    qtbot.waitUntil(lambda: looking.troubles[-1] == OUT_OF_SIGHT, timeout=5000)


class TestTheLastPictures:
    """They are kept to find out what went wrong, if the user says that something did."""

    def numbers(self, eyes: Eyes) -> list[int]:
        return [int(shot.picture[0, -1, 0]) for shot in eyes.shots]

    def test_there_are_none_before_the_first(self, eyes):
        assert eyes.shots == ()

    def test_those_in_which_something_happened_and_the_newest_one(self, qtbot, eyes, table):
        happened = []

        def twice(number, *_):
            if len(table.looked) not in (3, 5):
                return []
            happened.append(number)
            return [seen(number)]

        table.happens = twice
        table.cards = 2
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda: len(table.looked) > 8, timeout=3000)
        eyes.stop(wait=2.0)
        assert self.numbers(eyes) == [*happened, table.looked[-1][0]]
        first, second, newest = eyes.shots
        assert [s.events for s in eyes.shots] == [(seen(happened[0]),), (seen(happened[1]),), ()]
        assert first.region == REGION and len(first.cards) == 2
        assert first.t < second.t < newest.t <= time.monotonic()

    def test_the_newest_one_counts_once_if_something_happened_in_it(self, qtbot, eyes, table):
        table.happens = lambda number, *_: [seen(number)]
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda: len(table.looked) > 3, timeout=3000)
        eyes.stop(wait=2.0)
        assert self.numbers(eyes) == [number for number, *_ in table.looked]

    def test_so_many_and_no_more(self, qtbot, eyes, table, monkeypatch):
        monkeypatch.setattr(eyes_module, "_KEPT", 4)
        table.happens = lambda number, *_: [seen(number)]
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda: len(table.looked) > 7, timeout=3000)
        eyes.stop(wait=2.0)
        assert self.numbers(eyes) == [number for number, *_ in table.looked[-4:]]

    def test_large_ones_are_fewer(self, qtbot, eyes, table, monkeypatch):
        monkeypatch.setattr(eyes_module, "_KEPT_BYTES", int(2.5 * REGION.w * REGION.h * 3))
        table.happens = lambda number, *_: [seen(number)]
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda: len(table.looked) > 5, timeout=3000)
        eyes.stop(wait=2.0)
        assert self.numbers(eyes) == [number for number, *_ in table.looked[-2:]]

    def test_one_that_is_larger_than_all_of_them_may_be_is_kept_all_the_same(
        self, qtbot, eyes, table, monkeypatch
    ):
        monkeypatch.setattr(eyes_module, "_KEPT_BYTES", 10)
        table.happens = lambda number, *_: [seen(number)]
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda: len(table.looked) > 2, timeout=3000)
        eyes.stop(wait=2.0)
        assert self.numbers(eyes) == [table.looked[-1][0]]

    def test_the_first_one_of_those_that_cannot_be_read(self, qtbot, eyes, table):
        """The next ones look the same, and would push out what led to it."""

        def fails(number, *_):
            if len(table.looked) < 3:
                return [seen(number)]
            if len(table.looked) < 20:
                raise ValueError("cannot be read")
            return []

        table.happens = fails
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda: len(table.looked) > 10, timeout=3000)
        eyes.stop(wait=2.0)
        looked = [number for number, *_ in table.looked]
        assert self.numbers(eyes) == [*looked[:3], looked[-1]]
        assert [shot.failed for shot in eyes.shots] == [False, False, True, True]

    def test_our_own_windows_are_not_on_them(self, qtbot, eyes, table):
        table.happens = lambda number, *_: [seen(number)]
        eyes.cover([Rect(REGION.x, REGION.y, 10, 8)])
        eyes.start(CALIBRATION, VISION)
        qtbot.waitUntil(lambda: len(table.looked) > 1, timeout=3000)
        eyes.stop(wait=2.0)
        assert all((shot.picture[:8, :10] == eyes_module._COVER).all() for shot in eyes.shots)

    def test_what_lies_over_the_table_is_only_kept_while_it_is_the_newest(self, qtbot, looking, desk):
        """It may be another window with something private on it."""
        qtbot.waitUntil(lambda: bool(looking.shots) and bool(looking.shots[0].events), timeout=3000)
        desk.place = None
        qtbot.waitUntil(lambda: looking.troubles[-1:] == [eyes_module._OUT_OF_SIGHT], timeout=5000)
        other = desk.drawn(2)
        desk.window, desk.place = other, (60, 50)
        qtbot.wait(300)
        assert all(shot.events for shot in looking.shots[:-1])
        desk.window, desk.place = desk.drawn(1), (60, 50)
        qtbot.waitUntil(lambda: looking.troubles[-1:] == [""], timeout=5000)
        qtbot.wait(200)
        table = desk.drawn(1)
        assert all((shot.picture[0, 0] == table[0, 0]).all() for shot in looking.shots)
