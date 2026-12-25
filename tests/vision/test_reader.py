"""Pictures of any size: large windows on high-resolution screens, with large cards and with small ones."""

import numpy as np
import pytest

from blackjack_coach.interfaces import Calibration, Rect, Zone
from blackjack_coach.vision.evaluate import calibration_of, compare
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.reader import CardReader
from blackjack_coach.vision.recogniser import Recogniser

from .felt import Felt

TABLE = Calibration(Rect(0, 0, 900, 600), (0, 0, 1, 0.5), (0, 0.5, 0.6, 1))
#: The upper left corners of some cards on a table of 900 x 600.
CARDS = {"Ks": (400, 60), "10h": (300, 380), "7c": (420, 380), "As": (620, 400), "Qd": (740, 400)}


@pytest.fixture
def looks(monkeypatch) -> list[tuple[int, int]]:
    """The height of every picture that is searched for cards, and how many are found."""
    seen, search = [], Recogniser.observe

    def observe(self, frame, t):
        found = search(self, frame, t)
        seen.append((frame.shape[0], len(found.cards)))
        return found

    monkeypatch.setattr(Recogniser, "observe", observe)
    return seen


def table(times: int, card: float, *, cards=CARDS) -> Felt:
    """A table that is so many times larger than usual, with cards of this height."""
    felt = Felt(900 * times, 600 * times)
    for text, (x, y) in cards.items():
        felt.card(text, times * x, times * y, card)
    return felt


def reader() -> CardReader:
    return CardReader(TABLE, built_in())


def sides(place: Rect) -> np.ndarray:
    return np.array([place.x, place.y, place.right, place.bottom])


@pytest.mark.parametrize("times", [2, 3, 5, 6])
def test_large_cards_are_read(times):
    """From 5 times the usual size on the ranks are higher than anything that is looked for in the picture itself."""
    picture = table(times, 150 * times).picture()
    seen = reader().observe(picture, 1.0).cards
    usual = {c.label: c for c in reader().observe(table(1, 150).picture(), 1.0).cards}
    assert sorted(c.label for c in seen) == sorted(usual) == ["10", "7", "A", "K", "Q"]
    for card in seen:
        same = usual[card.label]
        assert card.zone is same.zone
        assert card.confidence >= 0.97
        for large, small in ((card.box, same.box), (card.face, same.face)):
            assert np.abs(sides(large) - times * sides(small)).max() <= 2 * times


def test_what_comes_with_a_large_card_is_cut_out_of_the_picture_itself():
    """The tracker compares it with later pictures, and the user is shown a part of it."""
    cards = {"Ks": (400, 60), "7c": (300, 380), "9h": (340, 380)}
    picture = table(4, 480, cards=cards).picture()
    seen = {c.label: c for c in reader().observe(picture, 1.0).cards}
    assert sorted(seen) == ["7", "9", "K"]
    for card in seen.values():
        left, top = card.box.x - card.inset[0], card.box.y - card.inset[1]
        for part in (card.whole, card.picture):
            high, wide = part.shape[:2]
            assert np.array_equal(part, picture[top : top + high, left : left + wide])
            assert not np.shares_memory(part, picture)
        assert card.picture.shape[0] >= 2 * card.box.h
        assert (left + card.whole.shape[1], top + card.whole.shape[0]) == (card.face.right, card.face.bottom)
    (x, y), nine = seen["7"].laid_on[0], seen["9"]
    assert abs(seen["7"].box.x - seen["7"].inset[0] + x - nine.face.x) <= 4
    assert abs(seen["7"].box.y - seen["7"].inset[1] + y - nine.face.y) <= 4


@pytest.mark.parametrize("height", [70, 90, 120])
def test_small_cards_in_a_large_window_are_read(height):
    """Not everything grows with the window. In a smaller copy these ranks would be 7 to 12 pixels high."""
    eyes = reader()
    for t in range(3):
        seen = eyes.observe(table(3, height).picture(), t).cards
        assert sorted(c.label for c in seen) == ["10", "7", "A", "K", "Q"]
        assert {c.label for c in seen if c.zone is Zone.DEALER} == {"K"}


def test_a_picture_of_the_usual_size_is_read_as_it_is(looks):
    picture = table(1, 120).picture()
    seen = reader().observe(picture, 1.0)
    assert looks == [(600, 5)]
    assert seen == Recogniser(TABLE, built_in()).observe(picture, 1.0)


def test_one_look_is_enough_once_the_size_of_the_cards_is_known(looks):
    large, small = reader(), reader()
    for eyes, card, first, later in ((large, 360, [900], [900]), (small, 80, [900, 1800], [1800])):
        for cards, heights in (({"Ks": (400, 60)}, [900, 1800]), (CARDS, first), (CARDS, later)):
            seen = eyes.observe(table(3, card, cards=cards).picture(), 1.0).cards
            assert len(seen) == len(cards)
            assert [height for height, _ in looks] == heights
            looks.clear()
        eyes.forget()
        eyes.observe(table(3, card, cards={"Ks": (400, 60)}).picture(), 4.0)
        assert [height for height, _ in looks] == [900, 1800]
        looks.clear()


@pytest.mark.parametrize(
    ("seed", "seats", "moment"), [(1_940_122, 2, 6.9), (1_943_008, 0, 3.96), (1_943_078, 2, 4.33)]
)
def test_the_numbers_on_large_chips_are_no_cards(seed, seats, moment):
    """In the picture itself they are as large as ranks. Next to the foot of a 2 there is hardly any white left."""
    scene = mock_scene(seed, seats=seats, animated=False, times=3)
    scene.timeline.advance(moment)
    picture, cards = scene.frame(moment), scene.cards_at(moment)
    for kind in (CardReader, Recogniser):
        assert compare(kind(calibration_of(scene), built_in()).observe(picture, moment), cards, 0.9).perfect


def test_the_copy_is_offered_to_others_who_look_at_the_table():
    """Words are as large as the cards. Until it is known how large those are, the copy is what is looked at."""
    eyes, empty, small = reader(), Felt(2700, 1800).picture(), table(3, 80).picture()
    eyes.observe(empty, 1.0)
    assert eyes.times == 2 and eyes.copy.shape == (900, 1350, 3)
    for t in (2.0, 3.0):
        eyes.observe(small, t)
    assert eyes.times == 1 and eyes.copy is small
    eyes.observe(empty, 4.0)
    assert eyes.times == 1, "the cards are small, even when there are none on the table"
    eyes.observe(Felt(900, 600).picture(), 5.0)
    assert eyes.times == 1 and eyes.copy.shape == (600, 900, 3)


@pytest.mark.parametrize(("card", "times"), [(130, 1), (170, 2), (240, 3), (330, 4), (600, 4)])
def test_the_copy_is_as_small_as_the_cards_allow(card, times):
    """At four times the usual size: ranks of 20, 26, 36, 50 and 90 pixels, in the copy never of fewer than 11."""
    eyes, picture = reader(), Felt(4320, 2880).picture()
    eyes.observe(picture, 1.0)
    assert eyes.times == 4
    felt = Felt(4320, 2880)
    for text, (x, y) in CARDS.items():
        felt.card(text, 4 * x, 4 * y, card)
    for t in range(2, 5):
        seen = eyes.observe(felt.picture(), t).cards
        assert sorted(c.label for c in seen) == ["10", "7", "A", "K", "Q"]
        assert all(
            abs(c.box.x - 4 * CARDS[text][0]) < 0.2 * card
            for c, text in zip(seen, ("10h", "Ks", "7c", "As", "Qd"), strict=True)
        )
    assert eyes.times == times and eyes.copy.shape[0] == 2880 // times


def test_another_model_is_used_for_both_looks():
    class Blind:
        labels = built_in().labels

        def predict_proba(self, patches):
            return np.full((len(patches), len(self.labels)), 1 / len(self.labels))

    eyes, large, small = reader(), table(3, 360).picture(), table(3, 80).picture()
    assert len(eyes.observe(large, 1.0).cards) == 5
    eyes.model = blind = Blind()
    assert eyes.model is blind
    assert not eyes.observe(large, 2.0).cards and not eyes.observe(small, 3.0).cards


def test_odd_sizes_are_no_problem():
    picture = table(3, 360).picture()[:1799, :2695]
    seen = reader().observe(picture, 1.0).cards
    assert sorted(c.label for c in seen) == ["10", "7", "A", "K", "Q"]
