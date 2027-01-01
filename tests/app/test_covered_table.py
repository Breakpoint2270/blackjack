"""A window lies over the table for a while. When it has gone, everything is as if it had never been there.

After a time without a card the screen reports the round as over, for it cannot know better. When the cards turn up
again it says that the round goes on, and takes back what it has counted twice by then. Here the real tracker does
that, with the hand-written tables of its own tests, and a real session listens to it. Each game is played twice, with
the window and without.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

from blackjack_coach.app.session import GameSession
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    CorrectCard,
    NewRound,
    ReportAction,
    Rules,
    SayMove,
    Zone,
)

from ..vision.test_tracker import Table

LATE = Rules(surrender="late", double_after_split=True)


class Watched:
    """A table, the tracker that watches it, and the session that is told what it sees."""

    def __init__(self) -> None:
        self.table = Table()
        self.session = GameSession(LATE, manual=False)
        self.log = {}
        self.events = []

    def show(self, cards: str, pictures: int = 8) -> None:
        for event in self.table.show(cards, pictures=pictures):
            self.events.append(event)
            self.session.handle(event)
        self.look_at_the_panel()

    def do(self, *commands) -> None:
        for command in commands:
            self.session.handle(command(self.session) if callable(command) else command)
        self.look_at_the_panel()

    def look_at_the_panel(self) -> None:
        """What the app does after every picture."""
        for shoe, draft in self.session.collect_decisions():
            self.log.setdefault((shoe, draft.round), []).append(draft)
        for shoe, number, drafts in self.session.take_rewrites():
            self.log[shoe, number] = list(drafts)

    def known(self) -> dict:
        """All that the panel, the log and the money can learn from the session, except for the numbers of cards."""
        s = self.session
        labels = lambda cards: [c.label for c in cards]  # noqa: E731
        return {
            "my hands": [(labels(h.cards), h.status, h.from_split) for h in s.hand_views(lambda q: None)],
            "active hand": s.active_hand,
            "dealer": labels(s.dealer_cards),
            "others": labels(s.other_cards),
            "to decide": s.queries(),
            "cards seen": s.cards_seen,
            "money": [(r.hands, r.dealer, r.insured, r.open, r.assumed) for r in s.my_rounds()],
            "past": [
                (r.number, labels(r.dealer), [labels(h) for h in r.hands], labels(r.others), r.moves)
                for r in s.past_rounds()
            ],
            "questions": sorted(type(q).__name__ for q in s.questions()),
            "typed": labels(s.typed_cards),
        }


def card(label: str, zone: Zone = Zone.PLAYER, nth: int = 0) -> Callable[[GameSession], int]:
    """The number of a card on the table, or in the last round if the table is empty."""

    def find(session: GameSession) -> int:
        hands = [c for h in session.hand_views(lambda q: None) for c in h.cards]
        piles = {Zone.PLAYER: hands, Zone.DEALER: session.dealer_cards, Zone.OTHER: session.other_cards}
        found = piles[zone]
        if not any(piles.values()):
            last = session.past_rounds()[0]
            found = {
                Zone.PLAYER: [c for h in last.hands for c in h],
                Zone.DEALER: last.dealer,
                Zone.OTHER: last.others,
            }[zone]
        return [c.card_id for c in found if c.label == label][nth]

    return find


def put_right(label: str, to: str | None, zone: Zone = Zone.PLAYER, nth: int = 0) -> Callable:
    return lambda session: CorrectCard(card(label, zone, nth)(session), to)


def say(action: Action) -> Callable:
    """In "Last round"."""
    return lambda session: SayMove(session.past_rounds()[0].number, 0, action)


@dataclass(frozen=True)
class Game:
    """What happens until the window comes, and what I do about the round when it is over."""

    steps: tuple = ()  # tables, and what I do
    table: str = ""  # what lies there at the end
    afterwards: tuple = ()  # what I do in "Last round", once the table is clear
    later: tuple = field(default=())  # and after that


MINE, UP = "10p@460,400", "9d@500,100"
SIX, HOLE = "6p@500,400", "7d@545,100"
DEAL = (MINE, f"{MINE} {UP}", f"{MINE} {UP} {SIX}")
SPLIT = (
    "8p@460,400",
    "8p@415,400 9d@500,100",
    "8p@415,400 8p@505,400 9d@500,100",
    "8p@300,400 8p@620,400 9d@500,100",
    "8p@300,400 3p@390,400 8p@620,400 9d@500,100",
    "8p@300,400 3p@390,400 9p@480,400 8p@620,400 9d@500,100",
    "8p@300,400 3p@390,400 9p@480,400 8p@620,400 10p@710,400 9d@500,100",
)

GAMES = {
    "nothing special": Game(DEAL, f"{MINE} {UP} {SIX}"),
    "it is over": Game((*DEAL, f"{MINE} {UP} {SIX} {HOLE}"), f"{MINE} {UP} {SIX} {HOLE}"),
    "a card was put right": Game((*DEAL, put_right("6", "5")), f"{MINE} {UP} {SIX}"),
    "beside another of its kind": Game(
        ("9p@460,400", "9p@460,400 7d@500,100", "9p@460,400 7d@500,100 9p@500,400", put_right("9", "6")),
        "9p@460,400 7d@500,100 9p@500,400",
    ),
    "the other one of the two": Game(
        (
            "9p@460,400",
            "9p@460,400 7d@500,100",
            "9p@460,400 7d@500,100 9p@500,400",
            put_right("9", "6", nth=1),
        ),
        "9p@460,400 7d@500,100 9p@500,400",
    ),
    "something that is no card": Game(
        (*DEAL, f"{MINE} {UP} {SIX} 4p@640,400", put_right("4", None)), f"{MINE} {UP} {SIX} 4p@640,400"
    ),
    "split hands": Game(SPLIT, SPLIT[-1]),
    "split hands, and it is over": Game((*SPLIT, f"{SPLIT[-1]} 8d@590,100"), f"{SPLIT[-1]} 8d@590,100"),
    "insured, and then a hit": Game(
        (
            MINE,
            f"{MINE} Ad@500,100",
            f"{MINE} Ad@500,100 2p@500,400",
            ReportAction(Action.INSURANCE),
            f"{MINE} Ad@500,100 2p@500,400 5p@540,400",
            f"{MINE} Ad@500,100 2p@500,400 5p@540,400 8d@545,100",
        ),
        f"{MINE} Ad@500,100 2p@500,400 5p@540,400 8d@545,100",
    ),
    "a surrender that I reported": Game((*DEAL, ReportAction(Action.SURRENDER)), f"{MINE} {UP} {SIX}"),
    "a double that I reported": Game(
        (
            "5p@460,400",
            f"5p@460,400 {UP}",
            f"5p@460,400 {UP} {SIX}",
            ReportAction(Action.DOUBLE),
            f"5p@460,400 {UP} {SIX} 8p@540,400",
        ),
        f"5p@460,400 {UP} {SIX} 8p@540,400",
    ),
    "others at the table": Game(
        (
            "4o@800,380",
            f"4o@800,380 {MINE}",
            f"4o@800,380 {MINE} {UP}",
            f"4o@800,380 {MINE} {UP} 5o@820,380 {SIX}",
            f"4o@800,380 {MINE} {UP} 5o@820,380 {SIX} {HOLE}",
        ),
        f"4o@800,380 {MINE} {UP} 5o@820,380 {SIX} {HOLE}",
    ),
    "a card that I typed": Game((*DEAL, AddCard(2, Zone.PLAYER)), f"{MINE} {UP} {SIX}"),
    "a hole card that I typed": Game((*DEAL, AddCard(8, Zone.DEALER)), f"{MINE} {UP} {SIX}"),
    "a card that I typed for another player": Game((*DEAL, AddCard(6, Zone.OTHER)), f"{MINE} {UP} {SIX}"),
    "a typed card that showed after all": Game(
        (*DEAL, AddCard(4, Zone.PLAYER), f"{MINE} {UP} {SIX} 4p@540,400"), f"{MINE} {UP} {SIX} 4p@540,400"
    ),
    "a surrender that I say afterwards": Game(
        (*DEAL, f"{MINE} {UP} {SIX} {HOLE}"),
        f"{MINE} {UP} {SIX} {HOLE}",
        afterwards=(say(Action.SURRENDER),),
    ),
    "and then I put his card right": Game(
        (*DEAL, f"{MINE} {UP} {SIX} {HOLE}"),
        f"{MINE} {UP} {SIX} {HOLE}",
        afterwards=(say(Action.SURRENDER),),
        later=(put_right("7", "8", Zone.DEALER),),
    ),
    "a card that I add afterwards": Game(
        (*DEAL, f"{MINE} {UP} {SIX} {HOLE}"),
        f"{MINE} {UP} {SIX} {HOLE}",
        afterwards=(AddCard(3, Zone.PLAYER, round=1),),
    ),
    "a card that I put right afterwards": Game(
        (*DEAL, f"{MINE} {UP} {SIX} {HOLE}"),
        f"{MINE} {UP} {SIX} {HOLE}",
        afterwards=(put_right("10", "K"), put_right("7", "10", Zone.DEALER)),
    ),
}


def place(text: str) -> tuple[int, int]:
    x, y = text.split("@")[1].rstrip("~?").split(",")
    return int(x), int(y)


#: How the window goes away: in which order it lets the cards be seen.
WAYS = {
    "at once": None,
    "to the right": lambda c: place(c)[0],
    "to the left": lambda c: -place(c)[0],
    "downwards": lambda c: place(c)[1],
    "upwards": lambda c: -place(c)[1],
}


def play(game: Game) -> Watched:
    watched = Watched()
    for step in game.steps:
        if isinstance(step, str):
            watched.show(step)
        else:
            watched.do(step)
    return watched


def uncover(watched: Watched, table: str, way: Callable[[str], int] | None, pictures: int) -> None:
    cards = table.split()
    if way is not None:
        for edge in sorted({way(c) for c in cards})[:-1]:
            watched.show(" ".join(c for c in cards if way(c) <= edge), pictures)
    watched.show(table, 20)


@pytest.mark.parametrize(
    ("way", "pictures"), [("at once", 0), *((way, n) for way in WAYS if way != "at once" for n in (5, 15))]
)
@pytest.mark.parametrize("name", GAMES)
def test_a_window_changes_nothing(name, way, pictures):
    """A step of the way takes so many pictures."""
    game = GAMES[name]
    covered, free = play(game), play(game)
    free.show(game.table, 20)
    before = free.known()

    covered.show("", 60)
    assert isinstance(covered.events[-1], NewRound), "the table was covered for long enough to seem cleared"
    covered.do(*game.afterwards)
    uncover(covered, game.table, WAYS[way], pictures)
    if not game.afterwards:
        assert covered.known() == before

    for watched in (covered, free):
        watched.show("", 60)
    free.do(*game.afterwards)
    for watched in (covered, free):
        watched.do(*game.later)
    assert covered.known() == free.known()
    assert covered.log == free.log

    for watched in (covered, free):  # and so it goes on
        for cards in ("5p@460,400", "5p@460,400 10d@500,100", "5p@460,400 10d@500,100 5p@500,400"):
            watched.show(cards)
    assert covered.known() == free.known()
