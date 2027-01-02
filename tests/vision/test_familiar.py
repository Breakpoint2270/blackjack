"""The second look: what is learned about the print of a table's cards, and what must not go wrong with it."""

from functools import partial

import cv2
import numpy as np
import pytest

from blackjack_coach.interfaces import FACE_LABELS, Calibration, Rect
from blackjack_coach.vision.corners import Corner
from blackjack_coach.vision.familiar import Familiar, Find
from blackjack_coach.vision.mock.play import mock_scene, random_moments
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.vision.sheets import Sheets
from blackjack_coach.vision.symbols import darkness_image

from .felt import Felt

PAPER = np.full((600, 900), 250, np.uint8)


def read(label: str, x: int, y: int, high: int = 20) -> Find:
    """A card that was read beyond doubt."""
    symbol = Corner(Rect(x, y, 12, high), Rect(x - 5, y - 6, 70, 98), 250.0, True)
    return Find(
        symbol, np.zeros((24, 24), np.uint8), np.array([label == other for other in FACE_LABELS], float)
    )


def taught(*finds: Find) -> Familiar:
    familiar = Familiar()
    for find in finds:
        familiar.learn(PAPER, find)
    return familiar


class TestLearning:
    def test_a_few_cards_are_enough(self):
        cards = [read("K", 100, 100), read("5", 200, 100), read("9", 300, 100)]
        assert not taught(*cards[:2]).ready
        assert taught(*cards).ready

    def test_a_card_that_just_lies_there_counts_once(self):
        assert not taught(*[read("5", 100, 100)] * 10).ready

    def test_the_height_of_digits_must_be_known(self):
        """Some fonts have letters of another height."""
        letters = [read("K", 100, 100), read("Q", 200, 100), read("A", 300, 100), read("J", 400, 100)]
        assert not taught(*letters).ready
        assert taught(*letters, read("8", 500, 100)).ready

    def test_a_rank_at_the_edge_of_the_picture_teaches_nothing(self):
        assert not taught(read("5", 0, 100), read("6", 888, 100), read("7", 100, 580)).ready


class TestHeights:
    def test_everything_is_possible_at_first(self):
        assert taught().plausible(5) == taught(read("5", 100, 100)).plausible(5) == 1

    def test_small_print_is_doubtful(self):
        familiar = taught(read("5", 100, 100), read("9", 200, 100))
        assert familiar.plausible(20) == familiar.plausible(16) == familiar.plausible(38) == 1
        assert familiar.plausible(12) == pytest.approx(0.6)
        assert familiar.plausible(6) == pytest.approx(0.3)

    def test_what_is_twice_as_high_as_any_rank_is_doubtful(self):
        """Such as half of a round badge on a pale table, which is a little like a 6."""
        familiar = taught(read("5", 100, 100), read("6", 200, 100), read("7", 300, 100))
        assert familiar.plausible(40) == pytest.approx(0.7)
        assert familiar.plausible(80) == pytest.approx(0.35)
        for x in (400, 500):  # until there are two such cards
            assert familiar.plausible(40) < 1
            familiar.learn(PAPER, read("K", x, 100, high=40))
        assert familiar.plausible(40) == familiar.plausible(60) == familiar.plausible(20) == 1

    def test_other_players_can_have_smaller_cards(self):
        familiar = taught(read("5", 100, 100), read("9", 200, 100), read("K", 700, 100, high=11))
        assert familiar.plausible(11) < 0.6
        familiar.learn(PAPER, read("K", 700, 100, high=11))  # the same card again
        assert familiar.plausible(11) < 0.6
        familiar.learn(PAPER, read("4", 740, 100, high=11))
        assert familiar.plausible(11) == 1


@pytest.mark.parametrize("height", [60, 84, 120])
@pytest.mark.parametrize("known", [False, True], ids=["at first sight", "print known"])
@pytest.mark.parametrize("style", [{}, {"four_corners": True}, {"face": "jumbo"}], ids=str)
def test_a_pair_is_two_cards_wherever_the_second_one_lies(monkeypatch, height, known, style):
    """A rank that is printed twice on one card must not count twice, but there are pairs."""
    monkeypatch.setattr(Felt, "known", known)
    wrong = []
    for rank in ("8", "K", "10"):
        for share in (0.36, 0.5, 0.62, 0.75, 0.9):
            across = round(share * 0.7 * height)
            for down in (0, round(0.12 * height)):
                table = Felt(420, 260, **style).card(rank + "h", 40, 50, height)
                seen = table.card(rank + "s", 40 + across, 50 + down, height).labels()
                if seen != [rank, rank]:
                    wrong.append((rank, across, down, seen))
    assert wrong == []


def second_look(known: np.ndarray, picture: np.ndarray) -> list[str]:
    """What it finds without any help, on a table whose cards have been seen in the first picture."""
    recogniser = Recogniser(Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    recogniser.observe(known, 0.0)
    dark, sheets = darkness_image(picture), Sheets()
    sheets.show(picture, dark)
    read = partial(recogniser._read, dark)
    finds = recogniser._familiar.overlooked(picture, dark, sheets, [], read)
    return [find.label for find in sorted(finds, key=lambda find: find.symbol.box.x)]


def two_sizes(cards: tuple[str, ...]) -> Felt:
    """The first three cards are large ones, the others are small."""
    table = Felt()
    for n, text in enumerate(cards):
        table.card(text, 30 + 130 * n, 40, 150 if n < 3 else 80)
    return table


def test_it_finds_cards_on_its_own():
    known = two_sizes(("2h", "5s", "7d", "9c", "3h", "8s")).picture()
    ranks = ("Kh", "8s", "10d", "4c", "Ah", "Qs")
    assert second_look(known, two_sizes(ranks).picture()) == ["K", "8", "10", "4", "A", "Q"]


def test_a_card_may_be_cut_off_below():
    """The left edge of a large card ends sooner there than that of a small one would have to go on."""
    known = two_sizes(("2h", "5s", "7d", "9c", "3h", "8s")).picture()
    picture = two_sizes(("8h", "Ks", "10d")).picture()
    for bottom in range(44, 190):
        assert second_look(known, picture[:bottom].copy()) in ([], ["8", "K", "10"])


@pytest.mark.parametrize("seed", [1_903_000, 1_903_001, 1_903_002, 1_903_003])
def test_the_window_may_end_anywhere(seed):
    """Cards and what looks like them can be cut off by the border of the region that is watched."""
    scene, rng = mock_scene(seed, seats=seed % 4, animated=False), np.random.default_rng(seed)
    recogniser = Recogniser(Calibration(Rect(0, 0, 1, 1), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    for t in random_moments(scene, 6, seed, (4.0, 9.0)):
        picture = scene.frame(t)
        recogniser.observe(picture, t)
        height, width = picture.shape[:2]
        for _ in range(8):
            left, top = rng.integers(0, width - 130), rng.integers(0, height - 90)
            right, bottom = rng.integers(left + 40, width + 1), rng.integers(top + 30, height + 1)
            for card in recogniser.observe(picture[top:bottom, left:right].copy(), t).cards:
                assert card.box.x >= 0 and card.box.right <= right - left
                assert card.box.y >= 0 and card.box.bottom <= bottom - top


def finds_on(recogniser: Recogniser, picture: np.ndarray) -> list[Find]:
    """What the second look finds without any help, from left to right."""
    dark, sheets = darkness_image(picture), Sheets()
    sheets.show(picture, dark)
    read = partial(recogniser._read, dark)
    finds = recogniser._familiar.overlooked(picture, dark, sheets, [], read)
    return sorted(finds, key=lambda find: find.symbol.box.x)


@pytest.mark.parametrize("bottom", [230, 290])
def test_a_window_over_a_card_does_not_make_the_cards_larger(bottom):
    """The white paper of the card goes on into the white of the window. Once learned, such a size stayed, and
    whatever was found later was taken to cover everything around it: the other cards there counted again."""
    recogniser = Recogniser(Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    table = Felt().card("5h", 50, 50).card("9s", 200, 50).card("Kd", 350, 50)
    recogniser.observe(table.picture(), 0.0)
    covered = table.card("4d", 600, 50).picture()
    cv2.rectangle(covered, (630, 100), (700, bottom), (255, 255, 255), -1)
    assert "4" in [card.label for card in recogniser.observe(covered, 1.0).cards]

    finds = finds_on(recogniser, Felt().card("7h", 50, 300).card("Qs", 200, 300).picture())
    assert [find.label for find in finds] == ["7", "Q"]
    assert max(find.symbol.face.h for find in finds) <= 130  # the cards are 118 high


@pytest.mark.parametrize(
    "height,left,scale,step", [(90, 10, 0.5, 17), (110, 4, 0.5, 17), (110, 6, 0.55, 20), (110, 8, 0.5, 24)]
)
def test_the_first_letter_of_a_text_in_a_window_is_no_card(height, left, scale, step):
    """The window has a straight upper and left edge, and its first letter stands where a rank would."""
    recogniser = Recogniser(Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    table = Felt()
    cards = ("2h", "5s", "7d", "9c", "3h", "8s", "Kd", "10c", "6h", "4s", "Ah", "Qd", "Jc")
    for n, card in enumerate(cards):
        table.card(card, 20 + 68 * n, 40, height)
    recogniser.observe(table.picture(), 0.0)
    window = np.full((300, 500, 3), 255, np.uint8)
    for line in range(16, 300, step):
        text = "Dear all, please find the minutes of the last meeting"
        cv2.putText(window, text, (left, line), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 1)
    picture = Felt().picture()
    picture[150:450, 210:710] = window
    assert [find.label for find in finds_on(recogniser, picture)] == []


#: Court cards with nothing but a large letter in the middle, and the suit beside the rank in the corner.
LETTERS = dict(face="blank", court="letter", suit_place="beside", margin=(0.085, 0.064), corner=0.02)


@pytest.mark.parametrize("rank_height,height,blur", [(0.155, 83, 0), (0.155, 78, 0.62), (0.16, 80, 0.62)])
def test_the_large_letter_of_a_court_card_is_no_second_card(rank_height, height, blur):
    """Below the rank in the corner the paper begins again, as if another card lay there, and the left part of
    the large letter stands where its rank would be. It was counted as a 10."""
    style = dict(LETTERS, rank_height=rank_height, font="C059", weight=500)
    recogniser = Recogniser(Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    known = Felt(**style)
    for n, card in enumerate(("2h", "5s", "7d", "9c", "3h", "8s")):
        known.card(card, 30 + 110 * n, 40, 106 if n < 3 else 77)
    recogniser.observe(known.picture(), 0.0)
    table = Felt(**style)
    for n, card in enumerate(("Kd", "Jc", "Qh", "Ks")):
        table.card(card, 30 + 110 * n, 300, height)
    picture = table.picture()
    if blur:
        picture = cv2.GaussianBlur(picture, (0, 0), blur)
    seen = sorted(recogniser.observe(picture, 1.0).cards, key=lambda card: (card.box.x, card.box.y))
    assert [card.label for card in seen] == ["K", "J", "Q", "K"]


@pytest.mark.parametrize(
    "style",
    [dict(), dict(corner=0.12, border_colour=(215, 215, 215))],
    ids=["classic", "round corners and a faint line"],
)
def test_a_card_lying_on_the_lower_half_of_another_is_found(style):
    """Their left edges are one line, and the upper card begins in the white margin of the lower one."""
    recogniser = Recogniser(Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    known = Felt(**style)
    for n, card in enumerate(("2h", "5s", "7d", "9c", "3h", "8s")):
        known.card(card, 30 + 110 * n, 40, 110)
    recogniser.observe(known.picture(), 0.0)
    for down in (40, 55, 70):
        picture = Felt(**style).card("6h", 100, 250, 110).card("4s", 100, 250 + down, 110).picture()
        finds = sorted(finds_on(recogniser, picture), key=lambda find: find.symbol.box.y)
        assert [find.label for find in finds] == ["6", "4"], down


def test_another_table_can_have_other_cards():
    """What was learned is forgotten with ``forget``, and with another model, which may read them differently."""
    recogniser = Recogniser(Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    table = Felt().card("5h", 50, 50).card("9s", 200, 50).card("Kd", 350, 50).picture()
    for forget in (recogniser.forget, lambda: setattr(recogniser, "model", built_in())):
        recogniser.observe(table, 0.0)
        assert recogniser._familiar.ready
        forget()
        assert not recogniser._familiar.ready
