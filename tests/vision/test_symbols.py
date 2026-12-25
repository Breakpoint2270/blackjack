"""Letters and suits on paper, in pictures made of a few rectangles: where does the search see one, and where not?"""

import cv2
import numpy as np
import pytest

from blackjack_coach.vision.symbols import symbols_on_paper

CLOTH, PAPER, INK = 60, 245, 20

Box = tuple[int, int, int, int]


def cloth(width: int = 200, height: int = 160) -> np.ndarray:
    return np.full((height, width), CLOTH, np.uint8)


def draw(picture: np.ndarray, tone: int, *boxes: Box) -> np.ndarray:
    for x, y, w, h in boxes:
        picture[y : y + h, x : x + w] = tone
    return picture


def found(picture: np.ndarray, slack: int = 1) -> list[Box]:
    """The places of all symbols. The same thing found twice, a pixel apart, counts once."""
    places: list[Box] = []
    for box in symbols_on_paper(picture).boxes.tolist():
        if not any(max(abs(a - b) for a, b in zip(box, other, strict=True)) <= slack for other in places):
            places.append(tuple(box))
    return places


def finds(picture: np.ndarray, box: Box) -> bool:
    return any(max(abs(a - b) for a, b in zip(box, other, strict=True)) <= 1 for other in found(picture))


def seven(x: int, y: int, *, wide: int = 12, high: int = 18, stroke: int = 3) -> list[Box]:
    """Drawn with a stem instead of a slanted stroke."""
    return [(x, y, wide, stroke), (x + wide - 2 * stroke, y, stroke, high)]


# -- Symbols that keep their distance. --


@pytest.mark.parametrize("paper", [250, 170, 115])
def test_ink_with_paper_all_around(paper):
    picture = draw(cloth(), paper, (40, 30, 70, 100))
    draw(picture, 20, *seven(50, 40))
    assert found(picture) == [(50, 40, 12, 18)]


def test_nothing_on_a_table_without_print():
    assert found(cloth()) == []
    assert found(draw(cloth(), PAPER, (40, 30, 70, 100))) == []
    assert found(np.full((90, 90), 255, np.uint8)) == []


@pytest.mark.parametrize("shape", [(1, 1), (1, 80), (3, 3), (7, 40), (40, 7)])
@pytest.mark.parametrize("tone", [0, 120, 255])
def test_pictures_too_small_for_anything(shape, tone):
    assert found(np.full(shape, tone, np.uint8)) == []


def test_two_strokes_that_only_touch_at_a_corner_are_one_letter():
    picture = draw(cloth(), PAPER, (40, 30, 70, 100))
    draw(picture, INK, *((60 - n, 40 + 2 * n, 1, 2) for n in range(9)))
    assert found(picture) == [(52, 40, 9, 18)]


# -- Symbols that touch the edge of the paper. --

CARD = (40, 30, 70, 100)


@pytest.mark.parametrize(
    ("x", "y"),
    [(40, 45), (60, 30), (98, 60), (60, 112)],
    ids=["left", "top", "right", "bottom"],
)
def test_a_letter_that_touches_one_side(x, y):
    picture = draw(draw(cloth(), PAPER, CARD), INK, *seven(x, y))
    assert finds(picture, (x, y, 12, 18))


@pytest.mark.parametrize("tone", [CLOTH, INK])
def test_a_letter_in_the_corner_that_touches_both_sides(tone):
    """Whether the cloth is as dark as the ink makes no difference."""
    picture = draw(np.full((160, 200), tone, np.uint8), PAPER, CARD)
    draw(picture, INK, *seven(40, 30))
    assert finds(picture, (40, 30, 12, 18))


def test_a_letter_with_a_stem_in_the_corner():
    picture = draw(draw(cloth(), PAPER, CARD), INK, (40, 30, 3, 18), (43, 37, 6, 3), (46, 30, 3, 18))
    assert finds(picture, (40, 30, 9, 18))


def test_a_letter_in_the_corner_with_paper_between_it_and_both_sides():
    """A 4, say. It touches the upper side with its tip and the left one with its bar, and encloses a bit of paper."""
    picture = draw(draw(cloth(), PAPER, CARD), INK, (49, 30, 3, 18), (40, 41, 14, 3), (43, 35, 6, 6))
    assert finds(picture, (40, 30, 14, 18))


def test_a_letter_that_the_next_card_cuts_off():
    """The next card has a dark border. Of the letter below it only a part is left, and that is what is found."""
    picture = draw(draw(cloth(), PAPER, CARD), INK, *seven(46, 40))
    draw(draw(picture, INK, (54, 30, 80, 100)), PAPER, (55, 31, 78, 98))
    assert finds(picture, (46, 40, 8, 18))


def card_with_a_round_corner() -> np.ndarray:
    big = np.full((640, 800), CLOTH, np.uint8)
    cv2.rectangle(big, (200, 120), (440, 519), PAPER, -1)
    cv2.rectangle(big, (160, 160), (440, 519), PAPER, -1)
    cv2.circle(big, (200, 160), 40, PAPER, -1)
    return cv2.resize(big, (200, 160), interpolation=cv2.INTER_AREA)


def test_a_letter_in_a_round_corner():
    picture = draw(card_with_a_round_corner(), INK, *seven(43, 32))
    assert finds(picture, (43, 32, 12, 18))


def test_a_letter_that_touches_the_corner_only_where_it_is_apart_from_the_pip():
    """Grey pixels join it to the pip at the higher limits. At the lowest one the tips of two pixels meet."""
    picture = draw(draw(cloth(), PAPER, CARD), CLOTH, (40, 30, 1, 1))
    draw(draw(picture, INK, *seven(41, 31), (56, 31, 14, 16)), 150, (50, 40, 6, 6))
    assert finds(picture, (41, 31, 12, 18))


def test_no_cut_goes_through_a_letter():
    """The K touches the upper edge and a pip, and that touches the next card. So they enclose a piece of paper. The
    arm of the K is a notch in its outline, and the shortest way across that notch is through the K. Letter and pip
    are found in one piece, which ``corners`` divides."""
    picture = draw(draw(cloth(), PAPER, CARD), INK, (43, 30, 2, 20), (53, 40, 10, 14), (63, 30, 60, 100))
    draw(picture, PAPER, (64, 31, 58, 98))
    draw(picture, INK, *((45 + n * 2 // 3, 40 - n, 2, 1) for n in range(9)))
    draw(picture, INK, *((45 + n * 3 // 4, 40 + n, 2, 1) for n in range(10)))
    assert [box for box in found(picture) if box[0] < 53] == [(43, 31, 19, 23)]


def test_the_opposite_corner_is_left_alone():
    """There stands the same index upside down, and an upside-down 6 looks like a 9."""
    picture = draw(card_with_a_round_corner(), INK, *seven(43, 32))
    assert found(picture) and not found(picture[::-1, ::-1].copy())


def test_paper_that_the_border_of_the_picture_cuts_off():
    """The outline of the paper runs just outside of the picture there."""
    picture = draw(draw(cloth(), PAPER, (0, 0, 70, 100)), INK, *seven(1, 1))
    assert finds(picture, (1, 1, 12, 18))


@pytest.mark.parametrize(("x", "y"), [(0, 40), (40, 0), (188, 60), (80, 142)])
def test_a_letter_at_the_border_of_the_picture(x, y):
    """A card that slides in from outside is read as soon as nearly all of its rank can be seen."""
    picture = np.full((160, 200), PAPER, np.uint8)
    assert finds(draw(picture, INK, *seven(x, y)), (x, y, 12, 18))


def test_any_heap_of_rectangles():
    """Whatever touches whatever, there is no error, and what is found lies in the picture."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        picture = cloth(*rng.integers(20, 160, 2))
        height, width = picture.shape
        for tone in rng.choice([PAPER, PAPER, INK, CLOTH, 150, 0, 255], 14):
            x, y = rng.integers(-20, width), rng.integers(-20, height)
            w, h = rng.integers(1, 80, 2) // rng.integers(1, 12, 2) + 1
            draw(picture, tone, (max(0, x), max(0, y), w, h))
        x, y, w, h = symbols_on_paper(picture).boxes.T
        assert (x >= 0).all() and (y >= 0).all() and (x + w <= width).all() and (y + h <= height).all()


# -- Symbols that touch others. --


def test_a_letter_that_touches_the_picture_of_a_court_card():
    picture = draw(draw(cloth(), PAPER, CARD), INK, *seven(43, 36))
    draw(picture, INK, (55, 34, 2, 90), (57, 34, 40, 2), (57, 60, 30, 50))
    assert finds(picture, (43, 36, 12, 18))


def test_a_letter_that_touches_the_frame_of_a_picture_which_the_next_card_covers():
    picture = draw(draw(cloth(), PAPER, CARD), INK, *seven(43, 36), (55, 52, 2, 75), (52, 52, 4, 1))
    draw(draw(picture, INK, (59, 30, 80, 100)), PAPER, (60, 31, 78, 98))
    assert finds(picture, (43, 36, 12, 18))


def test_one_and_zero_are_ten():
    picture = draw(draw(cloth(), PAPER, CARD), INK, (48, 40, 3, 18), (54, 40, 9, 18))
    draw(picture, PAPER, (57, 43, 3, 12))
    assert finds(picture, (48, 40, 15, 18))


def test_a_ten_of_which_each_digit_shows_at_another_brightness_only():
    """The 1 is thin and pale. A grey smear, such as a scaled picture may have, joins the 0 to the pip beside it."""
    picture = draw(draw(cloth(), PAPER, CARD), 185, (48, 40, 2, 18))
    draw(draw(picture, INK, (53, 40, 9, 18)), PAPER, (56, 43, 3, 12))
    draw(draw(picture, 185, (62, 40, 3, 25)), INK, (65, 40, 14, 25))
    assert finds(picture, (48, 40, 14, 18))


# -- Hints. --


def test_suits_are_solid_and_digits_are_not():
    picture = draw(draw(cloth(), PAPER, CARD), INK, *seven(48, 38))
    cv2.fillConvexPoly(picture, np.array([(54, 60), (60, 67), (54, 74), (48, 67)]), INK)
    symbols = symbols_on_paper(picture)
    solid = {tuple(box) for box in symbols.boxes[symbols.solid].tolist()}
    hollow = {tuple(box) for box in symbols.boxes[symbols.hollow].tolist()}
    assert solid and all(y >= 59 for _, y, _, _ in solid)
    assert hollow and all(y <= 39 for _, y, _, _ in hollow)


def test_a_number_in_the_middle_of_its_paper():
    """That is a badge. On a card the number is in a corner."""
    badge = draw(draw(cloth(), PAPER, (40, 30, 40, 30)), INK, *seven(48, 36), *seven(62, 36))
    assert symbols_on_paper(badge).centred.all()
    card = draw(draw(cloth(), PAPER, CARD), INK, *seven(48, 36), *seven(62, 36))
    assert not symbols_on_paper(card).centred.any()
