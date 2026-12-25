"""Single pictures of mock tables that nobody has looked at: ``vision.evaluate`` in small, and its bookkeeping."""

from dataclasses import replace

import pytest

from blackjack_coach.interfaces import FrameObservation, Rect, Zone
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


def mistakes_at(seed: int, moment: float, *, crowded: bool, among: int) -> list[str]:
    scene = mock_scene(seed, seats=seed % 4, crowded=crowded)
    t = next(t for t in random_moments(scene, among, seed) if abs(t - moment) < 0.006)
    seen = Recogniser(calibration_of(scene), built_in()).observe(scene.frame(t), t)
    return compare(seen, scene.cards_at(t), 0.9).notes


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
    assert "known fonts and layouts" in text and "fonts never seen" in text and "layouts never seen" in text
    assert text.rstrip().splitlines()[-1].startswith("PASS")
    monkeypatch.setattr(evaluate, "REQUIRED", 1.01)
    assert evaluate.main(options) == 1
    assert "FAIL" in capsys.readouterr().out
