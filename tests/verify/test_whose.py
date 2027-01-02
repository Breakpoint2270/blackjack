"""Are the cards that the app shows compared rightly with those that lie on the table?"""

import pytest

from blackjack_coach.app.session import GameSession
from blackjack_coach.interfaces import CardSeen, HandsLayout, Rules, Zone
from blackjack_coach.verify.whose import wrongly_shown
from blackjack_coach.vision.mock.scene import VisibleCard

ZONES = {"dealer": Zone.DEALER, "me": Zone.PLAYER, "me2": Zone.PLAYER, "others": Zone.OTHER}


def cards(text: str) -> list[tuple[int, str, str]]:
    """From such as "dealer:K me:8 me2:8 others:5"; me2 is my second hand."""
    return [(n, *card.split(":")) for n, card in enumerate(text.split())]


def lie(text: str) -> list[VisibleCard]:
    """These lie on the table."""
    return [
        VisibleCard(n, label, "s", ZONES[whose], int(whose == "me2"), 0, (0,) * 4, (0,) * 4, 1, True, True)
        for n, whose, label in cards(text)
    ]


def shown(text: str) -> GameSession:
    """The app shows these."""
    session = GameSession(Rules(), manual=False)
    for n, whose, label in cards(text):
        session.handle(CardSeen(n, label, ZONES[whose], t=n))
    hands = [tuple(n for n, whose, _ in cards(text) if whose == mine) for mine in ("me", "me2")]
    session.handle(HandsLayout(tuple(filter(None, hands))))
    return session


TABLE = "dealer:K me:8 others:5 me:9 others:A"
SPLIT = "dealer:6 me:8 me2:8 me:3 me2:10 me:J"


@pytest.mark.parametrize("table", [TABLE, SPLIT, "dealer:6 me:8", "others:5"])
def test_nothing_is_wrong(table):
    assert wrongly_shown(shown(table), lie(table)) == []


@pytest.mark.parametrize(
    "app, table, wrong",
    [
        ("others:K me:8 others:5 me:9 others:A", TABLE, ["others [1, 5, 10] instead of [1, 5]"]),
        ("dealer:K me:8 dealer:5 me:9 others:A", TABLE, ["dealer [5, 10] instead of [10]"]),
        ("dealer:K me:8 me:5 me:9 others:A", TABLE, ["my hands [[5, 8, 9]] instead of [[8, 9]]"]),
        # the split was not noticed
        (
            "dealer:6 me:8 me:8 me:3",
            "dealer:6 me:8 me2:8 me:3",
            ["my hands [[3, 8, 8]] instead of [[3, 8], [8]]"],
        ),
        # or there was none
        ("dealer:6 me:8 me2:8", "dealer:6 me:8 me:8", ["my hands [[8], [8]] instead of [[8, 8]]"]),
        # the last card lies in the other hand
        (
            "dealer:6 me:8 me2:8 me:3 me2:10 me2:J",
            SPLIT,
            ["my hands [[3, 8], [8, 10, 10]] instead of [[3, 8, 10], [8, 10]]"],
        ),
        # it is another one
        ("dealer:K me:3 others:5 me:9 others:A", TABLE, ["my hands [[3, 9]] instead of [[8, 9]]"]),
    ],
)
def test_it_is_told_what_is_wrong(app, table, wrong):
    assert wrongly_shown(shown(app), lie(table)) == wrong


def test_nobody_expects_to_see_a_card_that_was_not_counted():
    app = shown("dealer:K me:8 others:5 me:9")
    assert wrongly_shown(app, lie(TABLE), missing=1) == []
    assert wrongly_shown(app, lie(TABLE)) == ["counted, but not shown: 1 card"]
