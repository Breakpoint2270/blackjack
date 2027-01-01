"""Single pictures of mock tables that nobody has looked at: ``vision.evaluate`` in small, and its bookkeeping."""

import random
from dataclasses import replace

import pytest

from blackjack_coach.interfaces import FrameObservation, Rect, Rules, Zone
from blackjack_coach.vision import evaluate
from blackjack_coach.vision.evaluate import Tally, calibration_of, compare, examine
from blackjack_coach.vision.mock.play import mock_scene, random_moments
from blackjack_coach.vision.mock.scene import VisibleCard
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser

from .eyes import read_card


def test_cards_on_tables_never_seen_before():
    total = sum((examine(seed, moments=5) for seed in range(2_900_000, 2_900_060)), Tally())
    assert total.pictures == 300 and total.visible > 1200
    assert total.accuracy >= 0.99, "\n".join(total.notes)
    assert total.wrong_zone == 0


def test_cards_in_large_windows():
    total = sum((examine(seed, moments=2, large=True) for seed in range(2_900_200, 2_900_208)), Tally())
    assert total.pictures == 16 and total.visible > 60
    assert total.accuracy == 1 and total.wrong_zone == 0, "\n".join(total.notes)


@pytest.mark.parametrize(
    ("seed", "moment"),
    [
        (1000487, 3.76),  # strips under cards whose ranks are of another height: K under 10,
        (1000546, 50.33),  # A under Q,
        (1002373, 44.63),  # 7 under J
        (1000915, 20.32),  # a badge across the edges of two cards
        (1001633, 78.88),  # the black border around a card resembled a rank
        (1001913, 7.94),  # ranks in both upper corners
        (1001913, 15.37),
        (1001913, 44.82),
        (1000487, 16.78),  # narrow strips with a big suit beside the rank,
        (1000343, 20.32),
        (1000380, 33.73),
        (1000524, 11.10),
        (1000404, 51.60),  # and with a badge right below it
        (1001775, 8.92),  # cards partly under badges
        (1001875, 45.97),
        (1001154, 33.47),  # hardly any paper above the ranks
        (1001154, 47.76),
        (1001041, 6.44),  # a suit beside the rank that touches a large letter
        (1001842, 39.95),  # cloth and the shadow of the next card made a 7
        (1001726, 7.66),  # gaps in white letters
    ],
)
def test_moments_that_once_went_wrong(seed, moment):
    """From the seeds that are for tuning."""
    assert mistakes_at(seed, moment, crowded=False, among=12) == []


@pytest.mark.parametrize(
    ("seed", "moment"),
    [
        (1007002, 13.43),  # ranks that touch the upper edge of the card
        (1007058, 5.21),  # a rank that interrupts the left edge,
        (1007033, 34.19),  # and one where the next card is in the way
        (1007070, 17.39),  # a strip hardly wider than the rank
        (1007077, 29.94),  # a 10 that touches a pip
        (1007062, 8.24),  # Q and suit in one piece, with another suit below
        (1007027, 8.38),  # a low strip whose suit has only a few pixels
        (1007032, 9.76),  # the upper half of a 9 alone would be a Q
    ],
)
def test_crowded_print_that_once_went_wrong(seed, moment):
    assert mistakes_at(seed, moment, crowded=True, among=6) == []


#: Tables where no card is on its way, from the seeds that are for tuning.
AT_REST = {"crowded": None, "among": 8, "spacing": (3.0, 9.0), "animated": False}


@pytest.mark.parametrize(
    ("seed", "moment"),
    [
        (1900028, 5.13),  # a scrap of the card's own border looked like a 7
        (1900137, 26.30),  # a curve of the 5 looked like a J, and the 5 was taken for the border around it
    ],
)
def test_scraps_that_once_looked_like_ranks(seed, moment):
    assert mistakes_at(seed, moment, **AT_REST) == []


@pytest.mark.parametrize(
    ("seed", "moment"),
    [
        (1900015, 13.81),  # small ranks in narrow strips
        (1900027, 26.78),
        (1900034, 24.41),
        (1900027, 19.09),  # ranks that touch a suit, a pip, a picture or the next card
        (1900027, 35.30),
        (1900060, 28.10),
        (1900120, 19.69),
        (1900219, 16.62),
        (1900234, 11.70),
        (1900088, 23.06),  # a large spade right beside the rank
        (1900175, 42.19),  # an edge that is not quite straight
        (1900201, 3.86),
        (1900201, 17.29),
        (1900003, 5.14),  # a small 5 that is a little like a 6
        (1901132, 20.83),  # ranks that reach up to the card's left edge
        (1901132, 40.70),
        (1902079, 7.82),  # and a suit that does
        (1901169, 26.73),  # the next card hides most of the left edge
        (1901062, 7.86),  # the 0 of a narrow 10 alone looked like a Q
        (1902049, 52.12),  # the mouse pointer touches the rank and hides a part of the upper edge
    ],
)
def test_what_only_the_second_look_finds(seed, moment):
    """It has to know how the cards of this table are printed, and that takes some pictures."""
    assert mistakes_at(seed, moment, seen_before=True, **AT_REST) == []


@pytest.mark.parametrize(
    ("seed", "moment"),
    [
        (1901067, 5.30),  # digits on chips
        (1901258, 35.81),
        (1901025, 3.82),  # an 8 upside down, with a pip above it
        (1901130, 6.28),
        (1901213, 35.09),  # a 9 upside down
        (1901173, 13.08),  # white letters
        (1901287, 17.40),  # golden letters
        (1901115, 32.45),  # words that are much smaller than the ranks
        (1901360, 27.36),
        (1902127, 49.06),  # a badge, and the end of a shadow on a pale table beside it
        (1902218, 33.59),  # the rank in the other upper corner, right behind a line of the picture
        (1902076, 45.37),  # and once more in the middle of the card
    ],
)
def test_what_is_no_card_either_when_the_print_is_known(seed, moment):
    assert mistakes_at(seed, moment, seen_before=True, **AT_REST) == []


@pytest.mark.parametrize(
    ("seed", "moment"),
    [
        (6000321, 8.97),  # the upper edge of a card that lies on another one
        (6000491, 10.13),  # the foot of a club
    ],
)
def test_a_line_above_white_paper_is_no_seven(seed, moment):
    """From an official check that is long over, see DECISIONS.md."""
    assert mistakes_at(seed, moment, crowded=None, among=4, seen_before=True) == []


@pytest.mark.parametrize(("seed", "moment"), [(1950329, 5.39), (6000485, 4.30)])
def test_stripes_on_the_back_of_a_card_are_no_eight(seed, moment):
    assert mistakes_at(seed, moment, crowded=None, among=4, seen_before=True) == []


@pytest.mark.parametrize("moment", [6.94, 22.76])
def test_the_ranks_in_the_lower_corners_are_no_cards(moment):
    """They are upside down. An 8 is still an 8 then, and a 6 is a 9."""
    assert mistakes_at(1950759, moment, crowded=None, among=4) == []


def test_a_rank_that_is_not_clear_stays_so():
    """This 3 is much like a J. Without its right side it would be a J beyond doubt."""
    (mistake,) = mistakes_at(6000582, 10.47, crowded=None, among=4, seen_before=True)
    assert "read as J" in mistake and float(mistake.split("(")[1].split(")")[0]) < 0.7


def test_a_mouse_pointer_on_a_chip():
    """It covers half of the 0 of a "10". What is left of the number has more paper on its right than on its left."""
    scene = mock_scene(1_947_103, seats=3, held_out=("font",), shoes=1)
    scene.timeline.advance(144.3)
    seen = Recogniser(calibration_of(scene), built_in()).observe(scene.frame(144.3), 144.3)
    assert len(seen.cards) > 10
    assert compare(seen, scene.cards_at(144.3), 0.9).notes == []


def test_a_small_total_right_beside_the_rank_of_a_card():
    """The badge says "24". The top of so small a 4 is as solid as a suit, and then the 2 would be a rank."""
    scene = mock_scene(1_972_002, seats=2, rules=replace(Rules(), penetration=0.75), shoes=1)
    scene.timeline.advance(89.33)
    seen = Recogniser(calibration_of(scene), built_in()).observe(scene.frame(89.33), 89.33)
    assert len(seen.cards) == 12
    assert compare(seen, scene.cards_at(89.33), 0.9).notes == []


def test_a_covered_card_in_a_column_is_not_read_as_one_on_its_side():
    """A two that the next card half covers leaves a strip as wide as a card that lies down, and turned it reads
    as a ten. The two itself is read clearly."""
    seats = random.Random("moving cards 4900004").randrange(3)
    scene = mock_scene(4_900_004, seats=seats, size=(1100, 720), rounds=4, animated=True, decision_delay=1.0)
    scene.timeline.advance(24.66)
    seen = Recogniser(calibration_of(scene), built_in()).observe(scene.frame(24.66), 24.66)
    mine = [(card.label, card.turned) for card in seen.cards if card.zone is Zone.PLAYER]
    assert mine == [("2", False), ("9", False)]


def test_a_badge_on_a_table_as_pale_as_paper_is_no_card():
    """It is a black disc with the total "20", which is much like a Q. But the paper around it has no end."""
    scene = mock_scene(4_900_032, seats=2, size=(1100, 720), rounds=4, animated=True, decision_delay=1.0)
    scene.timeline.advance(42.0)
    seen = Recogniser(calibration_of(scene), built_in()).observe(scene.frame(42.0), 42.0)
    assert len(seen.cards) == 7
    assert compare(seen, scene.cards_at(42.0), 0.9).notes == []


def mistakes_at(
    seed: int,
    moment: float,
    *,
    crowded: bool | None,
    among: int,
    spacing=(2.0, 9.0),
    animated=True,
    seen_before=False,
) -> list[str]:
    """What is read wrongly in the picture of that moment, either as the first one or after those before it."""
    scene = mock_scene(seed, seats=seed % 4, crowded=crowded, animated=animated)
    recogniser = Recogniser(calibration_of(scene), built_in())
    for t in random_moments(scene, among, seed, spacing):
        now = abs(t - moment) < 0.006
        if now or seen_before:
            seen = recogniser.observe(scene.frame(t), t)
        if now:
            return compare(seen, scene.cards_at(t), 0.9).notes
    raise AssertionError(f"there is no such moment: {moment}")


# -- The bookkeeping. --


def lying(label: str, x: float, **changes) -> VisibleCard:
    card = VisibleCard(
        number=1, label=label, suit="h", zone=Zone.PLAYER, hand=0, round=1, rank=(x, 400, 14, 20),
        face=(x - 5, 395, 80, 112), clear=1.0, flat=True, resting=True,
    )  # fmt: skip
    return replace(card, **changes)


def counts(seen, cards) -> dict:
    tally = compare(FrameObservation(0.0, tuple(seen)), cards, 0.9)
    names = (
        "visible",
        "right",
        "missed",
        "misread",
        "phantoms",
        "wrong_zone",
        "asked_wrong",
        "covered_right",
    )
    return {name: getattr(tally, name) for name in names if getattr(tally, name)} | {"perfect": tally.perfect}


def test_what_counts_as_a_mistake():
    king, ten = lying("K", 100), lying("10", 300)
    assert counts([read_card(king), read_card(ten)], [king, ten]) == {
        "visible": 2,
        "right": 2,
        "perfect": True,
    }
    assert counts([read_card(king)], [king, ten]) == {"visible": 2, "right": 1, "missed": 1, "perfect": False}
    wrong = read_card(ten, "Q", 0.6)
    assert counts([read_card(king), wrong], [king, ten]) == {
        "visible": 2, "right": 1, "misread": 1, "asked_wrong": 1, "perfect": False,
    }  # fmt: skip
    ghost = replace(read_card(ten), box=Rect(500, 100, 14, 20))
    assert counts([read_card(king), ghost], [king]) == {
        "visible": 1, "right": 1, "phantoms": 1, "perfect": False,
    }  # fmt: skip
    elsewhere = replace(read_card(king), zone=Zone.DEALER)
    assert counts([elsewhere], [king])["wrong_zone"] == 1


def test_a_covered_card_need_not_be_read_but_must_not_be_misread():
    hidden = lying("8", 100, clear=0.6)
    assert counts([], [hidden]) == {"perfect": True}
    assert counts([read_card(hidden)], [hidden]) == {"covered_right": 1, "perfect": True}
    assert counts([read_card(hidden, "3")], [hidden]) == {"phantoms": 1, "perfect": False}


def test_accuracy_counts_phantoms_against_it():
    assert Tally(visible=99, right=99, phantoms=1).accuracy == pytest.approx(0.99)
    assert Tally().accuracy == 0


# -- The command. --


def test_the_command_says_pass_or_fail(monkeypatch, capsys):
    options = ["--pictures", "8", "--per-look", "4", "--processes", "1", "--seed", "2900100"]
    assert evaluate.main(options) == 0
    text = capsys.readouterr().out
    for name in ("known fonts and layouts", "fonts never seen", "layouts never seen", "large windows"):
        assert name in text
    assert text.rstrip().splitlines()[-1].startswith("PASS")
    monkeypatch.setattr(evaluate, "REQUIRED", 1.01)
    assert evaluate.main(options) == 1
    assert "FAIL" in capsys.readouterr().out
