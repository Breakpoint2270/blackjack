"""Everything that was put into a game, so that it can be played again when something went wrong."""

import json
import time
from dataclasses import replace

import numpy as np

from blackjack_coach.app import story as story_module
from blackjack_coach.app.session import AnswerIsDone, GameSession
from blackjack_coach.app.story import Told, as_line, plain
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    CardSeen,
    CorrectCard,
    HandsLayout,
    NewRound,
    Rect,
    Rules,
    Undo,
    Zone,
)

FIVE = CardSeen(
    1,
    "5",
    Zone.PLAYER,
    1.0,
    confidence=0.6,
    candidates=(("5", 0.6), ("3", 0.4)),
    place=Rect(667, 507, 30, 47),
)


def told(session: GameSession) -> list[tuple[str, object]]:
    return [(entry.how, entry.what) for entry in session.story.told]


def test_it_begins_with_what_the_game_began_with():
    session = GameSession(Rules(decks=6), manual=False, auto_target=False, right_first=True)
    began = {"rules": Rules(decks=6), "manual": False, "auto_target": False, "right_first": True}
    assert told(session) == [("begins", began)]


def test_it_tells_everything_in_the_order_in_which_it_came_even_what_was_taken_back():
    session = GameSession(Rules(), manual=False)
    given = (
        ("first_look", (FIVE, HandsLayout(((1,),)))),
        ("handle", CorrectCard(1, "3")),
        ("handle", AnswerIsDone(Action.HIT)),
        ("handle", NewRound(5.0)),
        ("set_manual", True),
        ("handle", AddCard(7)),
        ("handle", Undo()),
        ("set_rules", Rules(decks=2)),
    )
    for how, what in given:
        getattr(session, how)(what)
    session.auto_target = False
    assert told(session)[1:] == [*given, ("auto_target", False)]
    assert session.cards_seen == 1 and not session.auto_target and session.rules.decks == 2


def test_it_tells_when_something_came():
    before = time.monotonic()
    session = GameSession(Rules(), manual=True)
    session.handle(AddCard(7))
    times = [entry.t for entry in session.story.told]
    assert before <= times[0] <= times[1] <= time.monotonic()


def test_the_pictures_of_the_cards_are_left_out():
    """There are thousands of cards in an evening."""
    pictures = {"patch": np.ones((32, 24)), "picture": np.ones((90, 60, 3), np.uint8)}
    session = GameSession(Rules(), manual=False)
    session.first_look([replace(FIVE, **pictures)])
    session.handle(replace(FIVE, card_id=2, **pictures))
    (_, (first,)), (_, second) = told(session)[1:]
    assert first.patch is None and first.picture is None and second.patch is None and second.picture is None
    assert session.card_image(1)[0] is not None and session.card_image(2)[0] is not None


def test_only_the_last_of_very_much_is_kept(monkeypatch):
    monkeypatch.setattr(story_module, "_LENGTH", 10)
    session = GameSession(Rules(), manual=True)
    for value in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3:
        session.handle(AddCard(value))
    assert told(session) == [("handle", AddCard(value)) for value in range(1, 11)]


def test_a_line_of_it_names_what_came_and_everything_about_it():
    line = json.loads(as_line(Told(12.3456, "handle", FIVE)))
    assert line == {
        "t": 12.346,
        "how": "handle",
        "what": {
            "is": "CardSeen",
            "card_id": 1,
            "label": "5",
            "zone": "player",
            "t": 1.0,
            "source": "screen",
            "confidence": 0.6,
            "joins": None,
            "needs_confirmation": False,
            "candidates": [["5", 0.6], ["3", 0.4]],
            "turned": False,
            "place": {"is": "Rect", "x": 667, "y": 507, "w": 30, "h": 47},
        },
    }


def test_a_line_about_several_things_names_each_of_them():
    line = json.loads(as_line(Told(1.0, "first_look", (FIVE, NewRound(2.0)))))
    assert [thing["is"] for thing in line["what"]] == ["CardSeen", "NewRound"]
    line = json.loads(as_line(Told(1.0, "begins", {"rules": Rules(), "manual": True})))
    assert line["what"]["rules"]["is"] == "Rules" and line["what"]["manual"] is True
    assert json.loads(as_line(Told(1.0, "set_manual", True)))["what"] is True


def test_what_json_does_not_know_is_written_all_the_same():
    strange = {"a": np.float32(1.5), "b": (np.int64(2), {3}), Zone.DEALER: float("nan"), "d": Undo()}
    text = json.dumps(plain(strange))
    assert json.loads(text) == {"a": 1.5, "b": [2, "{3}"], "dealer": "nan", "d": {"is": "Undo"}}


def test_the_journal_says_what_the_game_has_made_of_it():
    session = GameSession(Rules(), manual=False)
    for event in (FIVE, NewRound(5.0), replace(FIVE, card_id=2, label="K")):
        session.handle(event)
    first, over, second = session.journal
    assert first.startswith("CardSeen(card_id=1, label='5'") and "NewRound" in over and "label='K'" in second
    session.handle(Undo())
    assert session.journal == (first, over)


def test_no_line_of_the_journal_is_endless():
    """An entry may hold all that was known before it."""
    session = GameSession(Rules(), manual=True)
    for value in [2, 3, 4, 5] * 30:
        session.handle(AddCard(value))
    session.set_manual(False)
    session.first_look([FIVE])
    session.handle(NewRound(9.0))
    assert max(map(len, session.journal)) <= 1000
