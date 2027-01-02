"""Is the table found again anywhere on a screen, at any size, and is nothing else ever taken for it?"""

import random
import subprocess
import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import Rect
from blackjack_coach.verify.moved_window import SCREEN, Desktop
from blackjack_coach.vision import finder as finder_module
from blackjack_coach.vision.finder import TableFinder
from blackjack_coach.vision.memory import TableLook, TableMemory
from blackjack_coach.vision.mock.looks import THEMES, random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene

SIZE = (1000, 640)
ALL_OF_IT = Rect(0, 0, *SCREEN)


def table(
    theme: str, t: float, times: float = 1.0, *, seed: int = 5, seats: int = 1
) -> tuple[np.ndarray, list[Rect]]:
    """A practice table at this moment of its game, and where its cards lie."""
    look = themed_look(theme, seed=seed, seats=seats)
    scene = mock_scene(seed, seats=seats, size=SIZE, rounds=3, look=look, decision_delay=2.5, times=times)
    for k in range(int(5 * t) + 1):
        scene.timeline.advance(k / 5)
    scene.timeline.advance(t)
    return scene.frame(t).copy(), [Rect(*map(round, card.face)) for card in scene.cards_at(t)]


def look_of(theme: str, **which: int) -> TableLook:
    memory = TableMemory()
    picture, cards = table(theme, 20.0, **which)
    memory.remember(picture, 20.0, cards)
    assert memory.look is not None
    return memory.look


@pytest.fixture(scope="module", params=THEMES)
def theme(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def finder(theme) -> TableFinder:
    return TableFinder(look_of(theme))


def screen(picture: np.ndarray | None, x: int = 0, y: int = 0) -> tuple[np.ndarray, Rect | None]:
    """All of a screen with icons, and where the table is on it."""
    desktop = Desktop(random.Random(3))
    desktop.shown = picture is not None
    desktop.at = (x, y)
    shown = desktop.picture(np.zeros((1, 1, 3), np.uint8) if picture is None else picture, ALL_OF_IT)
    return shown, None if picture is None else Rect(x, y, picture.shape[1], picture.shape[0])


def off(found: Rect | None, place: Rect) -> float:
    """By how many pixels one of its edges is not where it should be."""
    assert found is not None, "not found"
    edges = zip(
        (found.x, found.y, found.right, found.bottom),
        (place.x, place.y, place.right, place.bottom),
        strict=True,
    )
    return max(abs(a - b) for a, b in edges)


@pytest.mark.parametrize("times", [0.8, 0.9, 1.1, 1.25, 1.5])
def test_the_table_is_found_at_any_zoom(theme, finder, times):
    """The game has gone on in the meantime, so other cards lie there."""
    picture, _ = table(theme, 9.0, times)
    shown, place = screen(picture, 400, 60)
    assert off(finder.find(shown), place) <= 4


def as_it_is(picture: np.ndarray) -> TableFinder:
    """All that is known of the table is this picture, with whatever lies on it. So it is after a change of the zoom."""
    return TableFinder(TableLook(picture, np.ones(picture.shape[:2], bool)), cards_on_it=True)


@pytest.mark.parametrize("times", [0.8, 1.0, 1.25])
@pytest.mark.parametrize("since", [12.0, 16.0, 20.0])
def test_a_table_is_found_with_a_message_over_its_words_and_other_cards(theme, since, times):
    now, _ = table(theme, 9.0, times)
    high, wide = now.shape[:2]
    cv2.rectangle(now, (wide // 5, high // 3), (4 * wide // 5, high // 2), (25, 25, 25), -1)
    cv2.putText(now, "DEALER WINS", (wide // 3, int(0.44 * high)), 0, 1.4 * times, (240, 240, 240), 3)
    shown, place = screen(now, 300, 40)
    assert off(as_it_is(table(theme, since)[0]).find(shown), place) <= 4


def page_of_text(wide: int, high: int) -> np.ndarray:
    """Black on white, and nothing stands out more on a screen."""
    page, letters = np.full((high, wide, 3), 250, np.uint8), random.Random(1)
    for x in range(10, wide, 620):
        for y in range(20, high, 22):
            line = "".join(letters.choices("abcdefghijklmnopqrstuvwxyz     ", k=60))
            cv2.putText(page, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40))
    return page


def test_a_table_is_found_beside_a_window_full_of_text(theme, finder):
    picture, _ = table(
        theme, 9.0, 0.8 if theme == "mobile" else 0.6
    )  # that one has less print than any other
    shown, (high, wide) = page_of_text(*SCREEN), picture.shape[:2]
    shown[300 : 300 + high, 700 : 700 + wide] = picture
    assert off(finder.find(shown), Rect(700, 300, wide, high)) <= 3


def test_what_has_not_changed_on_a_screen_is_not_gone_through_again(monkeypatch):
    """While the table is away, somebody may read a page for an hour."""
    gone_through = []
    once = finder_module._clearest
    monkeypatch.setattr(finder_module, "_clearest", lambda *tile: gone_through.append(1) or once(*tile))
    shown, finder = page_of_text(*SCREEN), TableFinder(look_of("casino"))
    assert finder.find(shown) is None
    first = len(gone_through)
    assert finder.find(shown.copy()) is None
    assert len(gone_through) == first > 0
    shown[500:520, 300] = 0  # a cursor
    picture, _ = table("casino", 9.0)
    shown[40 : 40 + picture.shape[0], 900 : 900 + picture.shape[1]] = picture
    assert off(finder.find(shown), Rect(900, 40, picture.shape[1], picture.shape[0])) <= 3


def test_a_large_screen_does_not_take_up_the_memory():
    """All at once, one of 3840 x 2160 pixels needed 1.8 GB."""
    pytest.importorskip("resource")
    code = """
import resource, numpy as np
from blackjack_coach.vision.finder import TableFinder
from tests.vision.test_finder import look_of, page_of_text
finder, screen = TableFinder(look_of("casino")), page_of_text(3840, 2160)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
assert finder.find(screen) is None
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=100)
    assert float(done.stdout or "nan") < 400, done.stderr


@pytest.mark.parametrize(
    "seed, t, before, after",
    [
        (121, 7.43, 0.8, 0.9),
        (149, 24.01, 0.9, 0.8),
        (158, 21.16, 0.9, 0.8),
        (183, 2.5, 0.8, 1.0),
    ],
)
def test_hands_that_grow_out_of_step_do_not_turn_the_table(seed, t, before, after):
    """The gaps between the cards of a hand do not grow with them everywhere. A table that is turned by one degree then
    fits more of what was known than one that is not."""

    def at(times: float) -> np.ndarray:
        seats = random.Random(f"moved window {seed}").randrange(3)
        scene = mock_scene(
            seed, seats=seats, size=SIZE, rounds=3, animated=seed % 3 != 1, decision_delay=2.5, times=times
        )
        for k in range(int(5 * t)):
            scene.timeline.advance(k / 5)
        scene.timeline.advance(t)
        return scene.frame(t).copy()

    shown, place = screen(at(after), 200, 60)
    assert off(as_it_is(at(before)).find(shown), place) <= 4


@pytest.mark.parametrize("at", [(0, 0), (913, 437), (-180, 300), (1200, 600)])
def test_a_table_of_the_same_size_is_found_with_that_size(theme, finder, at):
    """Also if a part of it lies beyond the edge of the screen."""
    shown, place = screen(table(theme, 9.0)[0], *at)
    found = finder.find(shown)
    assert off(found, place) <= 1 and (found.w, found.h) == SIZE


def test_nothing_is_found_if_the_table_is_not_there(finder):
    shown, _ = screen(None)
    assert finder.find(shown) is None
    letter = np.full((SCREEN[1], SCREEN[0], 3), 245, np.uint8)
    for y in range(24, SCREEN[1], 24):
        line = "Blackjack pays 3 to 2. Dealer must stand on all 17s. Hit, stand, double or split? " * 2
        cv2.putText(letter, line, (12, y), 0, 0.5, (30, 30, 30), 1)
    assert finder.find(letter) is None


def another_game(theme: str, seed: int) -> np.ndarray:
    """On the same felt, such as on another page of the same site. Its chips and buttons may look the same, and lie at
    the same places."""
    mine, look = themed_look(theme, seed=5, seats=1).table, random_look(seed, seats=1)
    cloth = replace(
        look.table, felt=mine.felt, felt_edge=mine.felt_edge, texture=mine.texture, rail=mine.rail
    )
    scene = mock_scene(
        seed, seats=1, size=SIZE, rounds=3, look=replace(look, table=cloth), decision_delay=2.5
    )
    for k in range(5 * 9 + 1):
        scene.timeline.advance(k / 5)
    return scene.frame(9.0).copy()


@pytest.mark.parametrize(
    ("mine", "seed"),
    [
        ("classic", 12),
        ("classic", 14),
        ("casino", 12),
        ("casino", 34),
        ("modern", 12),
        ("modern", 36),
        ("mobile", 12),
        ("mobile", 14),
        ("web", 32),
        ("trainer", 14),
        ("trainer", 34),
    ],
)
def test_another_game_on_the_same_felt_is_not_the_table(mine, seed):
    """Much of the print looks like mine. But where only felt is seen, there should be more of it."""
    shown, _ = screen(another_game(mine, seed), 400, 60)
    assert TableFinder(look_of(mine)).find(shown) is None


def test_our_own_windows_are_not_searched(theme, finder):
    """One of them may show a picture of the table."""
    shown, place = screen(table(theme, 9.0)[0], 700, 300)
    assert finder.find(shown, [place]) is None
    small = Rect(place.x + 350, place.y + 200, 300, 250)
    assert off(finder.find(shown, [small, Rect(-50, -50, 90, 90)]), place) <= 1


def test_half_of_a_table_is_not_enough(theme, finder):
    """The other half may be under the bar of the browser. Where that is would be taken for the table."""
    picture, _ = table(theme, 9.0)
    shown, _ = screen(picture, 400, 100)
    shown[100 : 100 + 420, 400:1400] = 230
    assert finder.find(shown) is None


def test_the_back_of_the_dealers_card_is_not_the_table():
    """It has more edges than all the print together, and may lie where four parts of the table meet. It moves aside
    when the next card comes."""
    known = TableFinder(look_of("web", seed=3, seats=0))
    shown, place = screen(table("web", 13.0, 2.0, seed=3, seats=0)[0], -79, -138)
    found = known.find(shown)
    assert found is None or off(found, place) <= 8


def test_a_table_without_print_cannot_be_found():
    plain = TableFinder(
        TableLook(np.full((640, 1000, 3), (50, 90, 30), np.uint8), np.ones((640, 1000), bool))
    )
    assert not plain.can_be_found and plain.find(screen(None)[0]) is None


def test_what_is_not_known_is_not_looked_for(theme):
    look = look_of(theme)
    assert TableFinder(look).can_be_found
    assert not TableFinder(TableLook(look.picture, np.zeros_like(look.known))).can_be_found
