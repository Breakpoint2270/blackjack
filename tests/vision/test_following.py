"""Is a moved window noticed and found again, exactly, and is nothing taken for a move that is none?"""

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import Rect
from blackjack_coach.vision.following import WindowFollower
from blackjack_coach.vision.mock.play import mock_scene

WIDTH, HEIGHT = 1100, 720
WAS = (WIDTH, HEIGHT)  # the table in the middle of a picture three times as wide and high


def round_of(seed: int) -> list[tuple[np.ndarray, float]]:
    """A round of a table that nobody moves: every fifth picture."""
    scene = mock_scene(seed, rounds=2, animated=True, size=(WIDTH, HEIGHT))
    line, pictures, t = scene.timeline, [], 0.0
    while line.finished_at is None or t <= line.finished_at:
        line.advance(t)
        pictures.append((scene.frame(t).copy(), t))
        t += 1 / 3
    return pictures


@pytest.fixture(scope="module", params=[2_900_600, 2_900_601, 2_900_602, 2_900_603])
def pictures(request) -> list[tuple[np.ndarray, float]]:
    return round_of(request.param)


@pytest.fixture(scope="module")
def table() -> np.ndarray:
    """The middle of a round."""
    pictures = round_of(2_900_600)
    return pictures[len(pictures) // 3][0]


def desk(table: np.ndarray | None, dx: int = 0, dy: int = 0) -> np.ndarray:
    """The wider picture, with icons and other windows, and the table so far from its old place."""
    chance = np.random.default_rng(7)
    desk = np.full((3 * HEIGHT, 3 * WIDTH, 3), (120, 90, 60), np.uint8)
    for x, y in chance.integers(0, (3 * WIDTH, 3 * HEIGHT), (150, 2)).tolist():
        cv2.rectangle(desk, (x, y), (x + 48, y + 48), chance.integers(0, 256, 3).tolist(), -1)
        cv2.putText(desk, "Holiday 2024", (x - 20, y + 70), 0, 0.5, (255, 255, 255), 1)
    if table is not None:
        x, y = WAS[0] + dx, WAS[1] + dy
        left, top, right, bottom = (
            max(0, x),
            max(0, y),
            min(3 * WIDTH, x + WIDTH),
            min(3 * HEIGHT, y + HEIGHT),
        )
        desk[top:bottom, left:right] = table[top - y : bottom - y, left - x : right - x]
    return desk


def region(desk: np.ndarray) -> np.ndarray:
    return desk[HEIGHT : 2 * HEIGHT, WIDTH : 2 * WIDTH].copy()


def follower(table: np.ndarray) -> WindowFollower:
    follower = WindowFollower()
    assert follower.in_place(table, 0.0)
    return follower


MOVES = [
    (1, 1),
    (-3, 2),
    (7, 0),
    (0, -6),
    (150, 60),
    (-420, 0),
    (0, 300),
    (-700, -500),
    (900, 100),
    (333, -611),
]


def test_a_table_that_is_played_at_does_not_move(pictures):
    follower = WindowFollower()
    assert all(follower.in_place(picture, t) for picture, t in pictures)


@pytest.mark.parametrize("move", MOVES)
def test_a_moved_window_is_noticed_and_found_exactly(pictures, move):
    middle = len(pictures) // 2
    know = follower(pictures[middle][0])
    # The window is moved in the middle of the game, so another card may have come.
    now = desk(pictures[middle + 1][0], *move)
    assert not know.in_place(region(now), 0.1)
    assert know.find(now, WAS) == (WAS[0] + move[0], WAS[1] + move[1])


def test_after_a_move_its_new_place_is_where_it_belongs(table):
    know = follower(table)
    assert know.find(desk(table, 200, -80), WAS) == (WAS[0] + 200, WAS[1] - 80)
    assert know.in_place(table, 0.2)


def test_a_new_deal_and_a_move_at_the_same_time():
    pictures = round_of(2_900_602)
    know = follower(pictures[len(pictures) // 4][0])
    now = desk(pictures[-1][0], -260, 140)
    assert not know.in_place(region(now), 5.0)
    assert know.find(now, WAS) == (WAS[0] - 260, WAS[1] + 140)


def test_our_own_windows_may_cover_a_part_of_it(table):
    ours = Rect(WAS[0] + 300 + WIDTH - 280, WAS[1], 280, HEIGHT)
    know = follower(table)
    now = desk(table, 300, 50)
    now[ours.y : ours.bottom, ours.x : ours.right] = 64
    assert know.find(now, WAS, [ours]) == (WAS[0] + 300, WAS[1] + 50)


def test_our_own_windows_are_not_a_part_of_the_table(table):
    """A panel that stands on the table and stays when the table moves is no sign that it is still there."""
    ours = Rect(100, 60, 330, 560)
    chance = np.random.default_rng(3)
    panel = chance.integers(0, 256, (ours.h, ours.w, 3), dtype=np.uint8)

    def with_panel(picture: np.ndarray) -> np.ndarray:
        picture = picture.copy()
        picture[ours.y : ours.bottom, ours.x : ours.right] = panel
        return picture

    know = WindowFollower()
    know.in_place(with_panel(table), 0.0, [ours])
    assert not know.in_place(with_panel(region(desk(table, 60, 35))), 0.1, [ours])


def test_a_table_that_gets_dark_for_a_message_has_not_moved(table):
    know = follower(table)
    dark = (table * 0.4).astype(np.uint8)
    cv2.rectangle(dark, (300, 280), (800, 440), (240, 240, 240), -1)
    cv2.putText(dark, "SHUFFLING", (380, 380), 0, 2, (10, 10, 10), 4)
    for picture in (dark, dark, table, table):
        assert know.in_place(picture, 0.1) or know.find(desk(picture), WAS) == WAS


def test_a_closed_window_is_not_found(table):
    know = follower(table)
    empty = desk(None)
    assert not know.in_place(region(empty), 0.1)
    assert know.find(empty, WAS) is None


def test_an_empty_felt_gives_nothing_to_follow():
    felt = np.full((HEIGHT, WIDTH, 3), (55, 95, 20), np.uint8)
    know = follower(felt)
    assert know.in_place(region(desk(None)), 0.1), "it cannot be told, so nothing changes"
    assert know.find(desk(felt, 100, 0), WAS) is None


def test_what_was_given_up_may_come_back(table):
    know = follower(table)
    away = desk(None)
    assert know.find_as_before(away) is None, "nothing was given up yet"
    assert not know.in_place(region(away), 0.1)
    know.give_up()
    assert know.in_place(region(away), 0.8), "what is there now is what it looks like now"
    assert know.find_as_before(away) is None
    assert know.find_as_before(desk(table, -333, 90)) == (WAS[0] - 333, WAS[1] + 90)
    assert know.in_place(table, 2.0)
    assert know.find_as_before(desk(table)) is None, "it is not missing any more"


def test_another_size_is_another_table(table):
    know = follower(table)
    assert know.in_place(table[:500, :800], 0.1)


def test_a_tiny_region_is_no_problem():
    chance = np.random.default_rng(1)
    tiny = chance.integers(0, 256, (60, 60, 3), dtype=np.uint8)
    know = follower(tiny)
    wide = chance.integers(0, 256, (180, 180, 3), dtype=np.uint8)
    know.in_place(wide[60:120, 60:120], 0.1)
    assert know.find(wide, (60, 60)) is None
