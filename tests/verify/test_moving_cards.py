"""The check with cards that stop on their way or move in jumps, on a few short games."""

from dataclasses import replace

import pytest

from blackjack_coach.interfaces import CardSeen, Zone
from blackjack_coach.verify import moving_cards
from blackjack_coach.verify.moving_cards import KINDS, Result, Table, play, report

SEED = 2_900_650


@pytest.mark.parametrize("number, kind", list(enumerate(KINDS)), ids=lambda value: getattr(value, "name", ""))
def test_nothing_is_counted_twice(number, kind):
    """And everybody has the cards that lie there. Every second of these tables looks like the trainer's."""
    result = play(Table(SEED + number, kind, rounds=2, trainers=number % 2 == 1))
    assert result.dealt >= 8
    assert result.too_many == 0 and result.missed <= 1
    assert result.compared >= 2 and result.wrong == ()


def test_a_card_counted_twice_is_noticed(monkeypatch, capsys):
    handle = moving_cards.GameSession.handle

    def twice(self, event):
        handle(self, event)
        if type(event).__name__ == "CardSeen":
            handle(self, replace(event, card_id=1000 + event.card_id))

    monkeypatch.setattr(moving_cards.GameSession, "handle", twice)
    result = play(Table(SEED, KINDS[0], rounds=1))
    assert not result.right and result.too_many > 0
    assert report([result]) is False
    assert "count right at 0 of 1 tables" in capsys.readouterr().out


def test_a_card_that_is_given_to_somebody_else_is_noticed(monkeypatch, capsys):
    """The count stays right."""
    handle = moving_cards.GameSession.handle

    def not_the_dealers(self, event):
        if isinstance(event, CardSeen) and event.zone is Zone.DEALER:
            event = replace(event, zone=Zone.OTHER)
        handle(self, event)

    monkeypatch.setattr(moving_cards.GameSession, "handle", not_the_dealers)
    result = play(Table(SEED, KINDS[0], rounds=1))
    assert result.missed == result.too_many == 0
    assert len(result.wrong) == result.compared > 0
    assert not result.right and report([result]) is False
    of = f"{result.compared} of {result.compared}"
    assert f"somebody had the wrong cards {of} times" in capsys.readouterr().out


def test_one_wrong_hand_in_a_hundred_looks_is_let_pass():
    """As is one card in a hundred that is missed."""
    table = Table(SEED, KINDS[0])
    assert report([Result(table, 100, 1, 0, 0, compared=100, wrong=("my hands",))])
    assert not report([Result(table, 100, 2, 0, 0, compared=100)])
    assert not report([Result(table, 100, 0, 0, 0, compared=99, wrong=("my hands",))])
    assert not report([Result(table, 100, 0, 1, 0, compared=100)])
    assert not report([Result(table, 100, 0, 0, 0, compared=0)]), "nothing has been compared"


def test_the_seeds_are_used_for_nothing_else(monkeypatch):
    tables = []

    class Pool:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def imap(self, _, given):
            tables.extend(given)
            return []

    monkeypatch.setattr(moving_cards, "workers", lambda count: Pool())
    moving_cards.main(["--tables", "3", "--seed", "100"])
    assert [t.seed for t in tables] == list(range(100, 100 + 3 * len(KINDS)))
    assert {(t.kind, t.trainers) for t in tables} == {
        (kind, trainers) for kind in KINDS for trainers in (False, True)
    }
