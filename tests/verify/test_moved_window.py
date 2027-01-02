"""The check with moved, minimised and covered windows, on a few short games."""

import random
from dataclasses import replace

import numpy as np
import pytest

from blackjack_coach.app import eyes
from blackjack_coach.interfaces import CardSeen, Rect, Zone
from blackjack_coach.verify import moved_window
from blackjack_coach.verify.moved_window import (
    MISHAPS,
    SCREEN,
    TABLE,
    TRAINERS_TABLE,
    Desktop,
    Table,
    play,
    report,
    steps,
)

SEED = 2_900_610


@pytest.mark.parametrize("number, mishap", list(enumerate(MISHAPS)))
def test_the_count_stays_right(number, mishap):
    """Every third of these tables looks like the trainer's."""
    trainers = number % 3 == 1
    result = play(Table(SEED + number, mishap, rounds=2 - trainers, animated=trainers, trainers=trainers))
    assert result.happened >= 1 and result.dealt >= 4
    assert result.right and result.counted == result.dealt
    assert result.compared >= 2 and result.wrong == 0, "also in between"


def test_a_wrong_count_is_noticed(monkeypatch, capsys):
    """The eyes report a card twice."""
    look = eyes._Looker.look

    def twice(self, *of):
        sighting = look(self, *of)
        if sighting is None or not sighting.cards:
            return sighting
        again = replace(sighting.cards[0], card_id=1000 + sighting.cards[0].card_id)
        return replace(sighting, events=(*sighting.events, again))

    monkeypatch.setattr(eyes._Looker, "look", twice)
    result = play(Table(SEED, "moved", rounds=1, animated=False))
    assert not result.right and result.counted > result.dealt
    assert report([result]) is False
    assert "count right at the end of 0 of 1 tables" in capsys.readouterr().out


def test_a_card_that_is_given_to_somebody_else_is_noticed(monkeypatch, capsys):
    """The count and the place stay right."""

    def not_the_dealers(event):
        given = isinstance(event, CardSeen) and event.zone is Zone.DEALER
        return replace(event, zone=Zone.OTHER) if given else event

    handle, first_look = moved_window.GameSession.handle, moved_window.GameSession.first_look
    monkeypatch.setattr(
        moved_window.GameSession, "handle", lambda self, event: handle(self, not_the_dealers(event))
    )
    monkeypatch.setattr(
        moved_window.GameSession,
        "first_look",
        lambda self, events: first_look(self, [not_the_dealers(event) for event in events]),
    )
    result = play(Table(SEED, "moved", rounds=2, animated=False))
    assert result.right and result.wrong > 0
    assert report([result]) is False
    of = f"{result.wrong} of {result.compared}"
    assert f"count, cards or place wrong {of} times in between" in capsys.readouterr().out


def test_the_user_names_the_card_that_is_asked_about():
    """In the hands of the other players, the ranks lie closer together than they are wide."""
    game = moved_window._Game(Table(4_810_022, "zoomed", 3, animated=True, trainers=True), calm=True)
    close = 0
    while not game._is_finished():
        game._played += 0.5
        lying = {card.rank: card for card in game._scene.cards_at(game._played)}
        for x, y, w, h in lying:
            close += any(0 < abs(x - other[0]) < w and abs(y - other[1]) < h for other in lying)
            assert game._card_at(Rect(round(x), round(y), round(w), round(h))) == lying[x, y, w, h].label
    assert close > 50


@pytest.mark.parametrize("size", [TABLE, TRAINERS_TABLE])
def test_all_of_the_table_is_on_the_screen(size):
    def is_on_the_screen(table: Rect) -> bool:
        return table.x >= 0 and table.y >= 0 and table.right <= SCREEN[0] and table.bottom <= SCREEN[1]

    for seed in range(50):
        rng = random.Random(seed)
        desktop = Desktop(rng, size)
        assert desktop.table.w == size[0] and desktop.table.h == size[1]
        for zoom in rng.sample(steps(size), 3):
            assert is_on_the_screen(desktop.table)
            desktop.zoom_to(zoom)
            assert is_on_the_screen(desktop.table)
            desktop.at = desktop.somewhere()


def test_a_picture_shows_what_is_there():
    desktop = Desktop(random.Random(1))
    table = np.full((TABLE[1], TABLE[0], 3), (1, 2, 3), np.uint8)
    here = Rect(*desktop.at, *TABLE)
    assert (desktop.picture(table, here) == table).all()
    desktop.at = SCREEN[0] - 100, SCREEN[1] - 50
    corner = desktop.picture(table, Rect(*desktop.at, *TABLE))
    assert (corner[:50, :100] == (1, 2, 3)).all()
    assert not corner[50:].any() and not corner[:, 100:].any(), "there is no screen any more"
    desktop.note = np.full((20, 20, 3), 200, np.uint8), desktop.at[0] + 10, desktop.at[1] + 10
    assert (desktop.picture(table, Rect(*desktop.at, *TABLE))[10:30, 10:30] == 200).all()
    desktop.shown, desktop.note = False, None
    assert not (desktop.picture(table, Rect(*desktop.at, *TABLE))[:50, :100] == (1, 2, 3)).all()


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

    monkeypatch.setattr(moved_window, "workers", lambda count: Pool())
    moved_window.main(["--tables", "3", "--seed", "100"])
    assert [t.seed for t in tables] == list(range(100, 100 + 3 * len(MISHAPS)))
    assert {t.mishap for t in tables} == set(MISHAPS)
    assert {(t.animated, t.trainers) for t in tables} == {(True, False), (True, True), (False, False)}
