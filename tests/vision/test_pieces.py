"""A half covered card is known by its picture, whatever it reads as."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import Rect
from blackjack_coach.vision.pieces import piece_of
from blackjack_coach.vision.recogniser import ReadCard

from .felt import Felt
from .test_suits import further, read
from .test_watcher import Show, told

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
STYLES = [
    {},
    {"font": "DejaVu Serif", "court": "letter"},
    {"rank_height": 0.27, "embolden": 0.02, "weight": 900, "face": "corner suit"},
    {"rank_height": 0.2, "font": "DejaVu Sans Condensed"},
]
TINY = {"rank_height": 0.1}


def shaded(picture: np.ndarray, x: int, y: int, height: int) -> np.ndarray:
    """With the soft shadow that a card at x casts to its left."""
    out = picture.astype(np.float32)
    for n in range(6):
        out[y : y + height, x - 1 - n] *= 0.7 + 0.05 * n
    return out.astype(np.uint8)


def half_covered(
    card: ReadCard, text: str, share: float, x: int, y: int, on_it: str = "4s", **style
) -> tuple[np.ndarray, Rect]:
    """The card at another place, with one on it that leaves this ``share`` of its rank to see. Also gives the place
    of the whole rank."""
    left, top = card.box.x - 300, card.box.y - 380
    there = Rect(x + left, y + top, card.box.w, card.box.h)
    edge = there.x + round(share * there.w)
    felt = Felt(**style).card(text, x, y).card(on_it, edge, y)
    return shaded(felt.picture(), edge, y, 120), there


def reading(place: Rect, label: str, like: ReadCard) -> ReadCard:
    """As the reader gives it, which finds the corner of the card."""
    return replace(like, box=place, label=label, confidence=0.9, candidates=((label, 0.9),))


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("share", [0.62, 0.8])
@pytest.mark.parametrize("rank", RANKS)
def test_it_is_found_wherever_its_hand_has_moved(rank, share, style):
    card = read(f"{rank}h", **style)
    picture, there = half_covered(card, f"{rank}h", share, 262, 384, **style)
    wide = round(share * there.w)
    for cut in (0, round(0.15 * there.w)):  # its first stroke may not be read
        place = reading(Rect(there.x + cut, there.y, wide - cut, there.h), "?", card)
        piece = piece_of(picture, card, place)
        assert piece is not None and piece.label == rank
        assert abs(piece.box.x - there.x) <= 1 and abs(piece.box.y - there.y) <= 1
        assert (piece.box.w, piece.box.h) == (there.w, there.h)
        assert piece.inset[0] - place.inset[0] == piece.box.x - place.box.x


@pytest.mark.parametrize("style", [*STYLES, TINY])
@pytest.mark.parametrize("rank", RANKS)
def test_a_card_of_another_rank_is_none_of_it(rank, style):
    card = read(f"{rank}h", **style)
    for other in RANKS:
        if other != rank:
            felt = Felt(**style).card(f"{other}h", 262, 384)
            [new] = felt.seen().cards
            assert piece_of(felt.picture(), card, new) is None, other


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("rank", RANKS)
def test_nor_is_one_that_is_half_covered_as_well(rank, style):
    card = read(f"{rank}h", **style)
    for other in RANKS:
        if other != rank:
            like = read(f"{other}h", **style)
            picture, there = half_covered(like, f"{other}h", 0.7, 262, 384, **style)
            place = reading(Rect(there.x, there.y, round(0.7 * there.w), there.h), other, like)
            assert piece_of(picture, card, place) is None, other


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("rank", RANKS)
def test_nor_is_what_lies_beside_it(rank, style):
    """The next card of its hand lies a little further right, and that one is read."""
    card = read(f"{rank}h", **style)
    other = "K" if rank != "K" else "7"
    step = card.box.x - 300 + card.box.w + 2
    felt = Felt(**style).card(f"{rank}h", 262, 380).card(f"{other}h", 262 + step, 380)
    beside = replace(read(f"{other}h", **style), box=read(f"{other}h", 262 + step, **style).box)
    assert piece_of(felt.picture(), card, beside) is None


def test_what_is_nothing_like_it_is_given_up_after_the_first_look(monkeypatch):
    """Seven more looks, between the pixels, would take much of the time while the hands of others move."""
    looks, look = [], cv2.matchTemplate
    monkeypatch.setattr(cv2, "matchTemplate", lambda *given: looks.append(given) or look(*given))
    pairs = 0
    for rank in RANKS:
        card = read(f"{rank}h")
        for other in RANKS:
            if other != rank:
                like = read(f"{other}h")
                picture, there = half_covered(like, f"{other}h", 0.7, 262, 384)
                looks.clear()
                assert piece_of(picture, card, reading(there, other, like)) is None
                assert looks
                pairs += len(looks) == 1
    assert pairs >= 0.7 * len(RANKS) * (len(RANKS) - 1)


@pytest.mark.parametrize("right", [0.25, 0.5])
@pytest.mark.parametrize("rank", RANKS)
def test_it_may_lie_by_parts_of_a_pixel_further_on(rank, right):
    card = read(f"{rank}s")
    picture, there = half_covered(card, f"{rank}s", 0.7, 262, 380)
    place = reading(Rect(there.x, there.y, round(0.7 * there.w), there.h), "?", card)
    piece = piece_of(further(picture, right, right), card, place)
    assert piece is not None and piece.label == rank


@pytest.mark.parametrize("rank", RANKS)
def test_it_may_never_have_been_seen_as_a_whole(rank):
    card = read(f"{rank}s")
    before, first = half_covered(card, f"{rank}s", 0.7, 340, 380)
    left, top = card.box.x - card.inset[0] + 40, card.box.y - card.inset[1]
    seen = replace(card, box=first, whole=before[top : top + 120, left : left + 80].copy())
    picture, there = half_covered(card, f"{rank}s", 0.7, 262, 384)
    piece = piece_of(picture, seen, reading(Rect(there.x, there.y, round(0.7 * there.w), there.h), "?", card))
    assert piece is not None and piece.box.x == there.x


def test_a_table_that_gets_darker_changes_nothing():
    card = read("10d")
    picture, there = half_covered(card, "10d", 0.7, 262, 380)
    place = reading(Rect(there.x, there.y, round(0.7 * there.w), there.h), "K", card)
    assert piece_of((0.5 * picture).astype(np.uint8), card, place).label == "10"


def test_a_card_at_the_edge_of_the_picture():
    card = read("10d")
    picture, there = half_covered(card, "10d", 0.7, 262, 380)
    for x, y in ((there.x, 0), (there.x, there.y + 4), (0, there.y)):
        cut = picture[y:, x:]
        place = reading(Rect(there.x - x, there.y - y, round(0.7 * there.w), there.h), "K", card)
        piece = piece_of(cut, card, place)
        assert piece is None or piece.label == "10"
    low = picture[: there.y + there.h // 2]
    assert piece_of(low, card, reading(Rect(there.x, there.y, 20, there.h // 2), "K", card)) is None


def test_a_card_that_can_be_seen_as_a_whole_is_what_it_reads_as():
    card = read("8h")
    felt = Felt().card("8h", 262, 380)
    there = replace(card.box, x=card.box.x - 38)
    assert piece_of(felt.picture(), card, reading(there, "6", card)) is None


@pytest.mark.parametrize("rank", ["3", "6", "8"])
def test_tiny_print_is_left_alone(rank):
    """Half of it could be any of them."""
    card = read(f"{rank}h", **TINY)
    picture, there = half_covered(card, f"{rank}h", 0.7, 262, 380, **TINY)
    assert piece_of(picture, card, reading(Rect(there.x, there.y, 6, there.h), "?", card)) is None


def test_a_card_on_its_side_is_left_alone():
    card = read("10d")
    picture, there = half_covered(card, "10d", 0.7, 262, 380)
    place = reading(Rect(there.x, there.y, round(0.7 * there.w), there.h), "K", card)
    assert piece_of(picture, card, place) is not None
    assert piece_of(picture, replace(card, turned=True), place) is None
    assert piece_of(picture, card, replace(place, turned=True)) is None


@pytest.mark.parametrize("rank", ["8", "10", "J"])
def test_one_that_is_misread_while_its_hand_moves_is_not_counted_again(rank):
    """From the pictures to the count. The reader takes what is left to see of the card for a queen."""
    card = read(f"{rank}h")
    picture, there = half_covered(card, f"{rank}h", 0.7, 262, 384)
    queen = reading(Rect(there.x, there.y, round(0.7 * there.w), there.h), "Q", card)
    show = Show()
    look = show.watcher._reader.observe

    def observe(frame, t):
        seen = look(frame, t)
        cards = [c for c in seen.cards if c.label == "4"]
        return replace(seen, cards=(*cards, queen)) if cards else seen

    show.watcher._reader.observe = observe
    before = show.show(Felt().card(f"{rank}h", 300, 380), 1)
    after = show.show(picture, 2)
    assert told(before) == [f"{rank} player"]
    assert told(after) == ["4 player"]
