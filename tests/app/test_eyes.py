"""The two watching threads, with a camera and a recogniser that do what the test wants."""

import threading
import time

import numpy as np
import pytest

from blackjack_coach.app import eyes as eyes_module
from blackjack_coach.app.eyes import Eyes, Sighting
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import (
    Calibration,
    CardSeen,
    DetectedCard,
    FrameObservation,
    NewRound,
    Rect,
    Zone,
)

REGION = Rect(100, 50, 40, 30)
CALIBRATION = Calibration(REGION, (0.0, 0.0, 1.0, 0.4), (0.0, 0.5, 1.0, 1.0))
VISION = VisionConfig(fps=60)


def seen(card_id: int) -> CardSeen:
    return CardSeen(card_id, "7", Zone.PLAYER, 0.0)


class Table:
    """Hands out pictures with a number in them, and reports for each what ``happens`` says."""

    def __init__(self) -> None:
        self.happens = lambda number, picture, t: []
        self.pictures = self.opened = 0
        self.broken = None
        self.looked: list[tuple[int, float, np.ndarray]] = []
        self.threads: set[str] = set()
        self.told: list = []
        self.cards = 0
        self.watchers = 0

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

    def process(self, picture: np.ndarray, t: float) -> list:
        self.threads.add(threading.current_thread().name)
        number = int(picture[0, -1, 0])
        self.looked.append((number, t, picture))
        return self.happens(number, picture, t)

    @property
    def last_observation(self) -> FrameObservation:
        card = DetectedCard(Rect(0, 0, 5, 8), "7", 1.0, Zone.PLAYER)
        return FrameObservation(0.0, (card,) * self.cards)

    def teach_shuffle(self, t: float) -> None:
        self.told.append((threading.current_thread().name, t))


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
