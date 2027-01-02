"""One hand-laid table for each trap: things that look like cards and are none, and cards that hardly look it."""

from dataclasses import fields

import numpy as np
import pytest
from PySide6.QtCore import Qt

from blackjack_coach.interfaces import FACE_LABELS, Zone
from blackjack_coach.vision.mock.game import Card
from blackjack_coach.vision.mock.looks import CardStyle, themed_look

from .felt import WHITE, Felt

RANKS = list(FACE_LABELS)
#: How the trainer prints the cards of the other players. The 1 and the 0 of its 10 touch.
TRAINERS = {
    f.name: getattr(themed_look("trainer").others_card, f.name)
    for f in fields(CardStyle)
    if f.name != "height"
}


@pytest.fixture(autouse=True, params=[False, True], ids=["at first sight", "print known"])
def known(request, monkeypatch):
    """When it is known how the cards of a table are printed, the recogniser takes a second look at each picture."""
    monkeypatch.setattr(Felt, "known", request.param)


# -- Every card, in many shapes. --


@pytest.mark.parametrize(
    "style",
    [
        {},
        {"rank_height": 0.11, "weight": 400},
        {"rank_height": 0.32, "face": "jumbo", "lower_index": "none"},
        {"suit_place": "beside"},
        {"suit_place": "none"},
        {"four_corners": True},
        {"border": 0.0, "corner": 0.12, "paper": (250, 246, 232)},
        {"ten": "T"},
        {"font": "DejaVu Sans Mono"},
    ],
    ids=str,
)
def test_all_52_cards(style):
    table = Felt(1100, 520, **style)
    for row, suit in enumerate("shdc"):
        for column, rank in enumerate(RANKS):
            table.card(rank + suit, 10 + 83 * column, 8 + 128 * row, 112)
    cards = sorted(table.seen().cards, key=lambda c: (c.box.y // 64, c.box.x))
    assert [c.label for c in cards] == RANKS * 4
    assert min(c.confidence for c in cards) > 0.9


@pytest.mark.parametrize("height", [72, 90, 140, 200])
def test_cards_of_any_size(height):
    table = Felt(1100, 300)
    for n, rank in enumerate(("10h", "6s", "9d", "Qc")):
        table.card(rank, 20 + 200 * n, 40, height)
    assert table.labels() == ["10", "6", "9", "Q"]


@pytest.mark.parametrize("height", [48, 49, 51])
def test_tiny_cards_whose_suit_almost_fills_the_line(height):
    """Beside a broad rank such as K it ends near the right edge. So does half a digit at the edge of a chip."""
    table = Felt(1000, 160, suit_place="beside", rank_height=0.25)
    for n, rank in enumerate(RANKS):
        table.card(rank + "shdc"[n % 4], 10 + 74 * n, 40, height)
    assert table.labels() == RANKS


def test_a_six_is_not_read_again_as_a_nine_at_its_lower_right_corner():
    cards = Felt().card("6h", 300, 200, 160).seen().cards
    assert [c.label for c in cards] == ["6"]
    assert cards[0].box.x < 330 and cards[0].box.y < 230


@pytest.mark.parametrize("height", [74, 78, 100, 130])
def test_an_upside_down_eight_in_the_lower_left_corner(height):
    """It is an 8 as well. The suit and the pips above it hide nearly everywhere that the card goes on there."""
    style = {"aspect": 0.72, "margin": (0.06, 0.085), "rank_height": 0.11, "suit_size": 1.0, "weight": 400}
    table = Felt(700, 200, (196, 202, 214), four_corners=True, **style)
    for n, suit in enumerate("shdc"):
        table.card("8" + suit, 10 + 130 * n, 30, height)
    assert table.labels() == ["8"] * 4


#: As in several free decks: a narrow index in the very corner, and pips and pictures that begin right behind it.
CROWDED = {
    "crowded": True, "margin": (0.01, 0.012), "rank_height": 0.13, "suit_size": 0.5, "corner": 0.04,
    "border": 1.0, "face": "pips", "court": "picture", "lower_index": "rotated", "centred_index": True,
}  # fmt: skip


@pytest.mark.parametrize("framed", [True, False], ids=["framed", "open"])
@pytest.mark.parametrize("height", [110, 150, 200])
@pytest.mark.parametrize(
    "letters",
    [
        {"font": "Liberation Serif", "weight": 700, "squeeze": 0.75},
        {"font": "Liberation Sans", "weight": 400, "squeeze": 0.7},
        {"font": "DejaVu Sans", "weight": 700, "squeeze": 0.6},
    ],
    ids=lambda style: style["font"],
)
def test_crowded_print(letters, height, framed):
    wide = round(0.75 * height) + 12
    table = Felt(13 * wide + 20, 2 * height + 40, framed=framed, **CROWDED, **letters)
    for row, suit in enumerate("sh"):
        for column, rank in enumerate(RANKS):
            table.card(rank + suit, 10 + wide * column, 10 + (height + 12) * row, height)
    cards = sorted(table.seen().cards, key=lambda c: (c.box.y // (height + 12), c.box.x))
    assert [c.label for c in cards] == RANKS * 2


@pytest.mark.parametrize("ranks", ["A 10 4 K", "9 Q 7 2", "J 3 10 6", "5 K 8 Q"])
def test_a_fan_with_crowded_print(ranks):
    table = Felt(font="Liberation Serif", weight=700, squeeze=0.75, **CROWDED)
    for n, rank in enumerate(ranks.split()):
        table.card(rank + "hs"[n % 2], 200 + 36 * n, 200, 150)
    assert table.labels() == ranks.split()


# -- Cards that cover each other. --


def test_of_a_fan_only_the_left_strips_can_be_seen():
    table = Felt()
    for n, rank in enumerate(("7h", "10s", "3d", "Kc", "10h")):
        table.card(rank, 200 + 30 * n, 300)
    assert table.labels() == ["7", "10", "3", "K", "10"]


def test_of_a_cascade_only_the_upper_strips_can_be_seen():
    table = Felt()
    for n, rank in enumerate(("8h", "8s", "A d".replace(" ", ""), "Jc")):
        table.card(rank, 300, 150 + 42 * n)
    cards = sorted(table.seen().cards, key=lambda c: c.box.y)
    assert [c.label for c in cards] == ["8", "8", "A", "J"]


def test_a_diagonal_fan_over_pips():
    table = Felt()
    for n, rank in enumerate(("10h", "9s", "5h")):
        table.card(rank, 300 + 34 * n, 200 + 14 * n)
    assert table.labels() == ["10", "9", "5"]


def test_ranks_as_broad_as_the_strip_in_a_fan_that_rises():
    """The next card begins right behind the rank, and its upper edge is higher up."""
    table = Felt(face="jumbo", rank_height=0.33, suit_size=1.05, font="DejaVu Sans", weight=700)
    for n, rank in enumerate(("9h", "5c", "Ah", "7d", "Qh")):
        table.card(rank, 200 + 31 * n, 300 - 7 * n, 84)
    assert table.labels() == ["9", "5", "A", "7", "Q"]


def partly_under_the_next(rank: str, share: float, style: dict, height: int, second: str = "4") -> list[str]:
    """What is seen of two cards, if the second one leaves this share of the first one's rank free."""
    table = Felt(**style)
    print_ = table.art(height).face(Card(rank, "s")).rank
    table.card(rank + "s", 200, 400, height, shadow=0.4)
    beside = 200 + round(print_.x() + share * print_.width())
    return table.card(second + "c", beside, 400, height, shadow=0.4).labels()


@pytest.mark.parametrize("share", [0.75, 0.8, 0.85, 0.9])
@pytest.mark.parametrize(
    "style",
    [TRAINERS, {}, {"font": "DejaVu Serif"}, {"font": "Liberation Sans", "weight": 400}],
    ids=["trainer", "classic", "serif", "thin"],
)
def test_a_ten_whose_0_is_partly_under_the_next_card(style, share):
    """At the trainer's table, three quarters can be seen if it is the first card of another player. With less than
    that, the middle of the 0 may be hidden."""
    assert partly_under_the_next("10", share, style, 110) == ["10", "4"]


@pytest.mark.parametrize("style", [TRAINERS, {}], ids=["trainer", "classic"])
def test_no_other_rank_looks_like_a_ten_because_it_is_covered(style):
    for rank in (rank for rank in RANKS if rank != "10"):
        for share in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
            found = partly_under_the_next(rank, share, style, 110)
            assert "10" not in found and "4" in found, (rank, share, found)


@pytest.mark.parametrize("rank", RANKS)
@pytest.mark.parametrize(
    ("style", "share"),
    [(TRAINERS, 0.92), ({}, 1.2), ({"four_corners": True}, 1.2)],
    ids=["trainer", "classic", "corners"],
)
def test_two_equal_cards_in_a_tight_hand(rank, style, share):
    """The second one is not the first one's index in its other upper corner."""
    assert partly_under_the_next(rank, share, style, 110, rank) == [rank, rank]


# -- Pale, dim, face down. --


def test_white_cards_on_a_white_page():
    table = Felt(colour=(244, 245, 247)).card("4h", 200, 200).card("Js", 300, 200)
    assert table.labels() == ["4", "J"]


def test_cards_that_are_dimmed_because_another_hand_plays():
    table = Felt().card("9h", 200, 200, dim=0.35).card("2s", 300, 200, dim=0.35)
    assert table.labels() == ["9", "2"]


@pytest.mark.parametrize("back", ["lattice", "stripes", "plain", "logo"])
def test_face_down_cards_are_not_read(back):
    assert Felt(back=back).back(300, 60).back(420, 60).labels() == []


def test_the_hidden_card_partly_covers_the_open_one():
    assert Felt().card("Qh", 300, 60).back(334, 60).labels() == ["Q"]


# -- Digits and letters that are no cards. --


@pytest.mark.parametrize("text", ["2", "9", "10", "17", "5/15", "BJ", "A"])
@pytest.mark.parametrize("corner", [0, 6, 14])
def test_totals_in_badges(text, corner):
    table = Felt()
    for n, size in enumerate((13, 16, 20)):
        wide = max(28, 12 * len(text) + 14)
        table.panel(text, 100 + 150 * n, 100, wide, 28, size=size, corner=corner)
        table.panel(
            text, 100 + 150 * n, 200, wide, 28, size=size, corner=corner, fill=(20, 20, 26), ink=WHITE
        )
    assert table.labels() == []


def test_a_badge_that_lies_on_a_card():
    table = Felt().card("Kh", 200, 200, 150).panel("20", 226, 330, 40, 26, corner=13)
    assert table.labels() == ["K"]


@pytest.mark.parametrize(("x", "y", "w", "h"), [(160, 150, 44, 60), (180, 200, 44, 60), (150, 190, 60, 40)])
def test_a_sign_in_the_picture_of_a_court_card(x, y, w, h):
    """A digit in the corner of something white with a border, but much smaller than the rank of the card."""
    corner = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
    assert Felt().card("Ks", 100, 100, 200).panel("7", x, y, w, h, size=12, align=corner).labels() == ["K"]


def test_chips():
    table = Felt()
    for n, value in enumerate(("1", "5", "10", "25", "50", "100", "500")):
        table.chip(value, 60 + 60 * n, 100).chip(value, 60 + 60 * n, 200, 24, (32, 84, 180))
    assert table.labels() == []


@pytest.mark.parametrize("family", ["Liberation Sans", "DejaVu Serif"])
@pytest.mark.parametrize("bold", [False, True])
def test_chips_whose_number_fills_their_middle(family, bold):
    """It almost touches the rim. The thin place above the foot of a 2 is not where a suit begins."""
    table = Felt(1000, 720)
    for row, radius in enumerate((18, 24, 30, 40, 50, 60)):
        for n, value in enumerate(("2", "25", "20", "5", "1", "50", "100", "200")):
            table.full_chip(value, 60 + 120 * n, 50 + 116 * row, radius, family, bold=bold, rim=n % 3)
    assert table.labels() == []


@pytest.mark.parametrize("value", ["1", "5", "10", "25", "50", "100", "500"])
def test_chips_that_are_partly_covered_by_a_badge(value):
    """White follows on white there, so that the paper seems to be large enough for a card."""
    table = Felt()
    for column, radius in enumerate((14, 18, 23, 27)):
        for row, (across, down) in enumerate(((0.0, 1.1), (0.3, 1.0), (0.5, 0.9), (-0.6, 1.15), (0.4, 0.75))):
            x, y = 80 + 110 * column + 440 * (row % 2), 60 + 105 * row
            table.chip(value, x, y, radius, (20, 130, 70))
            table.panel("16", x + across * radius - 16, y + down * radius - 13, 32, 26, corner=13)
    assert table.labels() == []


@pytest.mark.parametrize("black", [False, True])
@pytest.mark.parametrize("size", [1.0, 1.3, 1.6])
def test_a_mouse_pointer_on_a_white_button(size, black):
    """Its tip lies where a card has its rank, and a black arrow looks much like a K."""
    table = Felt()
    for column, text in enumerate(("Hit", "Stand", "Double", "Split", "Deal")):
        for row, (across, down) in enumerate(((0, 0), (4, 3), (8, 6), (13, 0), (20, 3), (25, 8))):
            x, y = 30 + 170 * column, 40 + 90 * row
            table.panel(text, x, y, 120, 46, corner=5)
            table.pointer(x + across, y + down, size, black=black)
    assert table.labels() == []


def test_texts_on_the_felt_and_on_buttons():
    table = Felt().panel("BLACKJACK PAYS 3 TO 2", 200, 60, 500, 50, size=30, fill=None, ink=(240, 214, 120))
    for n, text in enumerate(("HIT", "STAND", "DOUBLE", "SPLIT", "Quit", "Ask", "Join", "10x", "Q&A", "2x")):
        table.panel(text, 20 + 86 * n, 300, 80, 34, corner=5)
        table.panel(text, 20 + 86 * n, 360, 80, 34, corner=5, align=Qt.AlignmentFlag.AlignLeft)
    table.panel("8 decks. Dealer stands on 17.\nBlackjack pays 3 to 2.", 200, 450, 300, 60)
    assert table.labels() == []


@pytest.mark.parametrize("cut", [5, 6], ids=["2 px of paper above", "1 px of paper above"])
def test_print_that_a_banner_and_taller_letters_wall_in_is_no_card(cut):
    """A banner lies on a printed line. Its edge and the letters that reach up to it frame a stretch of the table
    like the corner of a card, and the "s" of "stand" reads as a 5. But no card goes on so far with no left edge."""
    table = Felt(600, 400, (222, 233, 225))
    table.panel(
        "Dealer must stand on all 17s", 0, 200, 600, 20,
        size=13, fill=None, ink=(40, 44, 52), bold=False, family="Noto Sans Mono",
    )  # fmt: skip
    table.panel("", 204, 150, 193, 50 + cut, corner=8, fill=(44, 46, 50))
    assert table.labels() == []


def test_a_page_of_text_and_a_table_of_numbers():
    page = Felt(1100, 720, WHITE)
    lines = [
        "7 days a week we are open from 10 to 6", "9 out of 10 people like it", "Jack and Queen", "A list:",
        "2 eggs", "5 apples", "Q: how many?", "A: 4", "King of the hill", "10. Then stop.",
    ] * 2  # fmt: skip
    for n, line in enumerate(lines):
        left = Qt.AlignmentFlag.AlignLeft
        page.panel(line, 40, 20 + 34 * n, 480, 30, size=13 + n, fill=None, align=left, bold=n % 3 == 0)
    for row in range(20):
        for column in range(6):
            value = RANKS[(row * 5 + column) % 13]
            left = Qt.AlignmentFlag.AlignLeft if column % 2 else Qt.AlignmentFlag.AlignCenter
            page.panel(value, 560 + 80 * column, 20 + 24 * row, 80, 24, size=15, align=left, bold=False)
    assert page.labels() == []


def test_nothing_on_an_empty_table_or_in_noise():
    assert Felt().labels() == []
    noise = np.random.default_rng(1).integers(0, 256, (400, 600, 3), np.uint8)
    table = Felt(600, 400)
    table.picture = lambda: noise
    assert table.labels() == []


# -- What is told about a card. --


def test_zones():
    cards = Felt().card("Ah", 300, 50).card("Ks", 200, 350).card("5d", 700, 350).seen().cards
    assert {c.label: c.zone for c in cards} == {"A": Zone.DEALER, "K": Zone.PLAYER, "5": Zone.OTHER}


def test_a_mouse_pointer_beside_the_rank_does_no_harm():
    assert Felt().card("8h", 300, 200, 150).pointer(350, 260).labels() == ["8"]


def test_the_picture_for_the_question_shows_rank_and_suit():
    card = Felt().card("Jh", 300, 200, 150).seen().cards[0]
    height, width = card.picture.shape[:2]
    assert card.box.h < height < 80 and card.box.w < width < 80
    assert (card.picture.max(axis=2).astype(int) - card.picture.min(axis=2)).max() > 100  # the red suit
    assert card.candidates[0] == (card.label, card.confidence) and len(card.candidates) == 3
    assert card.patch.shape == (32, 24)
