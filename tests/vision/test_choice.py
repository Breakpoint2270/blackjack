"""The search finds most ranks several times: as a whole, a part of them, or joined with what is beside. Which one counts?"""

import numpy as np
import pytest

from blackjack_coach.interfaces import Rect
from blackjack_coach.vision.corners import Corner
from blackjack_coach.vision.recogniser import _clearest, _rows_of_first_part, _Shape


def shape(x: int, y: int, w: int, h: int, rows: int | None = None) -> _Shape:
    symbol = Corner(Rect(x, y, w, h), Rect(10, 5, 50, 110), 250.0, sure=True)
    return _Shape(symbol, np.empty(0), np.empty(0), rows or h, made_whole=False, with_suit=False)


@pytest.mark.parametrize("clearer", [True, False])
@pytest.mark.parametrize("half", [shape(20, 10, 23, 16), shape(20, 27, 23, 16)], ids=["upper", "lower"])
def test_half_a_rank_is_not_taken_for_the_rank(half, clearer):
    clearness = np.array([0.98, 0.99] if clearer else [0.99, 0.98])
    assert _clearest([shape(20, 10, 23, 33), half], clearness) == [0]


def test_what_is_hardly_higher_is_no_more_of_a_rank():
    assert _clearest([shape(20, 10, 23, 34), shape(20, 10, 23, 31)], np.array([0.98, 0.99])) == [1]


@pytest.mark.parametrize("clearer", [True, False])
def test_a_rank_joined_with_its_suit_is_not_taken_for_the_rank(clearer):
    clearness = np.array([0.98, 0.99] if clearer else [0.99, 0.98])
    assert _clearest([shape(20, 10, 23, 51, rows=32), shape(20, 10, 23, 31)], clearness) == [1]


@pytest.mark.parametrize(
    ("darkest", "rows"),
    [
        ((0.2, 0.2, 0.2, 0.2), 4),
        ((0.2, 0.2, 1.0, 0.2), 2),
        ((0.2, 1.0, 0.2, 1.0, 0.2), 1),
        ((0.2, 0.2, 0.8, 0.2), 2),  # the shadow of the next card falls on it
        ((0.2, 0.2, 0.6, 0.2), 4),  # a thin stroke
        ((0.9, 0.2, 1.0, 0.2), 2),
        ((0.9, 0.2, 0.2, 0.9), 4),  # its edges are blurred
        ((1.0, 1.0, 1.0, 1.0), 4),
    ],
)
def test_where_blank_paper_goes_right_across_a_symbol(darkest, rows):
    dark = np.full((10, 30), 250, np.uint8)
    for n, share in enumerate(darkest):
        dark[3 + n, 12 + 2 * n] = round(share * 250)
    symbol = Corner(Rect(10, 3, 12, len(darkest)), Rect(5, 0, 25, 10), 250.0, sure=True)
    assert _rows_of_first_part(dark, symbol) == rows
