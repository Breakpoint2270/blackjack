"""Is it the same card? The suits are compared, however the table changes the look of its cards."""

from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np
import pytest

from blackjack_coach.vision.recogniser import ReadCard
from blackjack_coach.vision.suits import alike

from .felt import Felt

STYLES = [
    {},
    {"suit_place": "beside"},
    {"font": "DejaVu Serif", "court": "letter"},
    {"rank_height": 0.12},
    {"rank_height": 0.3},
]


def read(text: str, x: int = 300, y: int = 380, height: float = 120, dim: float = 0.0, **style) -> ReadCard:
    [card] = Felt(**style).card(text, x, y, height, dim=dim).seen().cards
    assert card.label == text[:-1]
    return card


def changed(card: ReadCard, change) -> ReadCard:
    """The same card with another picture of it."""
    return replace(card, whole=change(card.whole.astype(np.float32)).clip(0, 255).astype(np.uint8))


def further(picture: np.ndarray, right: float, down: float) -> np.ndarray:
    """What is in the picture, by parts of a pixel further on."""
    height, width = picture.shape[:2]
    way = np.array([[1, 0, right], [0, 1, down]], np.float32)
    return cv2.warpAffine(picture, way, (width, height), borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("rank", ["7", "10", "K"])
def test_red_and_black_are_told_apart(rank, style):
    red, black = [read(rank + s, **style) for s in "hd"], [read(rank + s, 340, **style) for s in "sc"]
    for one, other in ((a, b) for a in red for b in black):
        assert alike(one, other) is False
        assert alike(other, one) is False


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("rank", ["7", "10", "K"])
def test_the_same_card_stays_the_same(rank, style):
    for suit in "shdc":
        card = read(rank + suit, **style)
        for other in (read(rank + suit, 341, 402, **style), read(rank + suit, dim=0.45, **style)):
            assert alike(card, other) is True, suit


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("height", [60, 70, 85, 100])
def test_a_small_card_that_lies_half_a_pixel_further_is_the_same(height, style):
    """Its small suit is only a few pixels wide, and they are shared out in another way there."""
    for suit in "shdc":
        card = read("7" + suit, height=height, **style)
        for right, down in ((0.5, 0), (0, 0.5), (0.5, 0.5), (0.7, 0.3), (0.3, 0.7)):
            moved = changed(card, lambda p, x=right, y=down: further(p, x, y))
            assert alike(card, moved) is not False, (suit, right, down)
            assert alike(moved, card) is not False, (suit, right, down)


@pytest.mark.parametrize("height", [70, 120, 170, 240])
def test_the_shape_of_the_suit(height):
    """Spades and clubs look too much alike to claim anything."""
    cards = {suit: read("7" + suit, height=height) for suit in "shdc"}
    for one, other in combinations(cards, 2):
        assert alike(cards[one], cards[other]) is not True, (one, other)
    assert height < 100 or alike(cards["h"], cards["d"]) is False


GOLD, NIGHT = np.array([40, 180, 230]), np.array([60, 20, 10])  # blue, green, red
TABLE_EFFECTS = {
    "a golden glow": lambda p: 0.7 * p + 0.3 * GOLD,
    "a dark veil": lambda p: 0.4 * p + 0.6 * NIGHT,
    "brighter": lambda p: 1.2 * p,
    "yellow glass": lambda p: p * (0.75, 0.95, 1.0),
    "grey": lambda p: (p @ (0.114, 0.587, 0.299))[:, :, None].repeat(3, 2),
    "grey and dark": lambda p: 0.5 * (p @ (0.114, 0.587, 0.299))[:, :, None].repeat(3, 2),
    "blurred": lambda p: cv2.GaussianBlur(p, (0, 0), 0.6),
}


@pytest.mark.parametrize("effect", TABLE_EFFECTS)
def test_what_tables_do_to_their_cards_makes_no_other_ones(effect):
    for text in ("7h", "7d", "7s", "7c", "Kh", "Ks"):
        for height in (70, 120):
            card = read(text, height=height)
            now = changed(card, TABLE_EFFECTS[effect])
            assert alike(card, now) is not False, text
            assert alike(now, card) is not False, text


@pytest.mark.parametrize("colour", [(255, 255, 255), (30, 30, 30), (60, 160, 40)])
@pytest.mark.parametrize("text", ["7h", "7s", "7d", "7c", "Qd", "Qs"])
def test_a_suit_that_is_partly_covered(text, colour):
    card = read(text)
    (x, y), box = card.inset, card.box
    for part in np.arange(0.0, 1.6, 0.05):
        below, right = card.whole.copy(), card.whole.copy()
        below[y + box.h + round(part * box.h) :] = colour
        right[y + box.h :, x + round(part * box.h) :] = colour
        for covered in (below, right):
            assert alike(card, replace(card, whole=covered)) is not False, part


def test_a_card_whose_picture_is_not_known():
    card = read("7h")
    for other in (
        replace(card, whole=None),
        replace(card, whole=card.whole[:4, :4]),
        replace(card, inset=(-3, 2)),
    ):
        assert alike(card, other) is None
        assert alike(other, card) is None
    blank = replace(card, whole=np.full_like(card.whole, 255))
    assert alike(card, blank) is None
