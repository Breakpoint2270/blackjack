"""Is the table found again anywhere on a screen, at any size, and is nothing else ever taken for it?"""

import random

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import Rect
from blackjack_coach.verify.moved_window import SCREEN, Desktop
from blackjack_coach.vision.finder import TableFinder
from blackjack_coach.vision.memory import TableLook, TableMemory
from blackjack_coach.vision.mock.looks import THEMES, themed_look
from blackjack_coach.vision.mock.play import mock_scene

SIZE = (1000, 640)
ALL_OF_IT = Rect(0, 0, *SCREEN)


def table(theme: str, t: float, times: float = 1.0) -> tuple[np.ndarray, list[Rect]]:
    """A practice table at this moment of its game, and where its cards lie."""
    look = themed_look(theme, seed=5, seats=1)
    scene = mock_scene(5, seats=1, size=SIZE, rounds=3, look=look, decision_delay=2.5, times=times)
    for k in range(int(5 * t) + 1):
        scene.timeline.advance(k / 5)
    scene.timeline.advance(t)
    return scene.frame(t).copy(), [Rect(*map(round, card.face)) for card in scene.cards_at(t)]


def look_of(theme: str) -> TableLook:
    memory = TableMemory()
    picture, cards = table(theme, 20.0)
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


def test_a_table_without_print_cannot_be_found():
    plain = TableFinder(
        TableLook(np.full((640, 1000, 3), (50, 90, 30), np.uint8), np.ones((640, 1000), bool))
    )
    assert not plain.can_be_found and plain.find(screen(None)[0]) is None


def test_what_is_not_known_is_not_looked_for(theme):
    look = look_of(theme)
    assert TableFinder(look).can_be_found
    assert not TableFinder(TableLook(look.picture, np.zeros_like(look.known))).can_be_found
