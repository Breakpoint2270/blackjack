"""Single pictures of mock tables that nobody has looked at: ``vision.evaluate`` in small, and its bookkeeping."""

from dataclasses import replace

import pytest

from blackjack_coach.interfaces import FrameObservation, Rect, Zone
from blackjack_coach.vision import evaluate
from blackjack_coach.vision.evaluate import Tally, compare, examine
from blackjack_coach.vision.mock.scene import VisibleCard

from .eyes import read_card


def test_cards_on_tables_never_seen_before():
    total = sum((examine(seed, moments=5) for seed in range(2_900_000, 2_900_060)), Tally())
    assert total.pictures == 300 and total.visible > 1200
    assert total.accuracy >= 0.99, "\n".join(total.notes)
    assert total.wrong_zone == 0


# -- The bookkeeping. --


def lying(label: str, x: float, **changes) -> VisibleCard:
    card = VisibleCard(
        number=1, label=label, suit="h", zone=Zone.PLAYER, hand=0, rank=(x, 400, 14, 20), face=(x - 5, 395, 80, 112),
        clear=1.0, flat=True, resting=True,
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
