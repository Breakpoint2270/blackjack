"""The check with cards that stop on their way or move in jumps, on a few short games."""

from dataclasses import replace

import pytest

from blackjack_coach.verify import moving_cards
from blackjack_coach.verify.moving_cards import KINDS, Table, play, report

SEED = 2_900_650


@pytest.mark.parametrize("number, kind", list(enumerate(KINDS)), ids=lambda value: getattr(value, "name", ""))
def test_nothing_is_counted_twice(number, kind):
    result = play(Table(SEED + number, kind, rounds=2))
    assert result.dealt >= 8
    assert result.too_many == 0 and result.missed <= 1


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
    assert {t.kind for t in tables} == set(KINDS)
