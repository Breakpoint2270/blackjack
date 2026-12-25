"""The second look: what is learned about the print of a table's cards, and what must not go wrong with it."""

import numpy as np
import pytest

from blackjack_coach.interfaces import FACE_LABELS, Calibration, Rect
from blackjack_coach.vision.corners import Corner
from blackjack_coach.vision.familiar import Familiar, Find
from blackjack_coach.vision.mock.play import mock_scene, random_moments
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser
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
    dark = darkness_image(picture)
    finds = recogniser._familiar.overlooked(picture, dark, [], lambda shapes: recogniser._read(dark, shapes))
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


def test_another_table_can_have_other_cards():
    """What was learned is forgotten with ``forget``, and with another model, which may read them differently."""
    recogniser = Recogniser(Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 1, 1)), built_in())
    table = Felt().card("5h", 50, 50).card("9s", 200, 50).card("Kd", 350, 50).picture()
    for forget in (recogniser.forget, lambda: setattr(recogniser, "model", built_in())):
        recogniser.observe(table, 0.0)
        assert recogniser._familiar.ready
        forget()
        assert not recogniser._familiar.ready
