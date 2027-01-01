"""Random games over which windows pass, and the same games without a window.

Whatever a window hides, for however long, and whatever I click, bet and undo in between, and also if I choose the
table again: once everything is in sight, the panel, the log and the balance show what they would have shown without it.
"""

import random
from collections.abc import Iterator
from dataclasses import replace

import pytest

from blackjack_coach.app.eyes import _MORE_PICTURES, _Looker
from blackjack_coach.app.money import Bankroll
from blackjack_coach.app.session import GameSession
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import (
    LABEL_TO_VALUE,
    Action,
    AddCard,
    AnswerRound,
    AnswerSameCard,
    AnswerShuffle,
    CardQuestion,
    CorrectCard,
    ReportAction,
    RoundQuestion,
    Rules,
    SameCardQuestion,
    SayMove,
    ShuffleQuestion,
    Undo,
    Zone,
)

from ..vision.test_tracker import Rect, Table, under
from .test_covered_table import LATE, Watched

RANKS = tuple(LABEL_TO_VALUE)
EVERYTHING = Rect(-100, -100, 3000, 3000)


class Watcher:
    """Hands the hand-written pictures to the tracker, in place of the recognition."""

    def __init__(self, table: Table) -> None:
        self.table = table
        self.last_observation = self

    def process(self, cards: str, t: float, covered: object) -> list:
        self.cards = cards.split()
        return self.table.show(cards)

    @property
    def known_cards(self) -> object:
        return self.table.tracker.known


class Player(Watched):
    """Somebody with a purse, who bets what the app suggests, and more when the count is high."""

    def __init__(self, rules: Rules = LATE) -> None:
        super().__init__()
        self.session = GameSession(rules, manual=False)
        self.purse = Bankroll(1000, min_bet=10)
        self.choose_the_table()

    def choose_the_table(self) -> None:
        """The watching begins, perhaps anew."""
        now, self.table = self.table.t, Table()
        self.table.t = now
        self.looker = _Looker(Watcher(self.table), VisionConfig().confirm_frames + _MORE_PICTURES)

    def show(self, cards: str, pictures: int = 8) -> None:
        for _ in range(pictures):
            sighting = self.looker.look(cards, self.table.t + self.table.every, ())
            if sighting is None:
                continue
            self.events += sighting.events
            if sighting.first_look:
                if not sighting.cards:
                    self.purse.table_was_empty()
                self.session.first_look(sighting.events)
            else:
                for event in sighting.events:
                    self.session.handle(event)
            self.look_at_the_panel()

    def look_at_the_panel(self) -> None:
        super().look_at_the_panel()
        s = self.session
        self.purse.round_is(s.numbers_on_table)
        self.purse.follow(s.my_rounds(), s.rules, forgotten=s.take_forgotten())
        if not s.cards_on_table:
            self.purse.offer(10 + 5 * max(0, s.running_count))

    def bet(self, amount: float) -> None:
        self.purse.say(amount)
        self.look_at_the_panel()

    def known(self) -> dict:
        purse = self.purse
        numbers = [i for played in self.session.my_rounds() for i in played.ids]
        assert len(numbers) == len(set(numbers)), "two rounds share a card"
        return {**super().known(), "money in hand": (round(purse.balance, 6), purse.stake, purse.last)}

    def written(self) -> dict:
        """The log. A round without a decision may be in it or not."""
        return {number: drafts for number, drafts in self.log.items() if drafts}


def deal(dice: random.Random, seats: list[int]) -> Iterator[str]:
    """The table after each card of a round. I may split a pair. Other players sit at the seats."""
    step = dice.choice((40, 90))  # the next card lies half over the one before, or beside it
    mine, dealer, others = [[]], [], {seat: [] for seat in seats}

    def draw(pile: list[str], rank: str = "") -> str:
        pile.append((rank or dice.choice(RANKS)) + dice.choice("shdc"))
        return table()

    def table() -> str:
        # Even a hand of six cards must not reach the other one.
        places = [460] if len(mine) == 1 else [20, 560]
        cards = [
            f"{c}p@{x + step * n},400"
            for x, hand in zip(places, mine, strict=True)
            for n, c in enumerate(hand)
        ]
        cards += [f"{c}d@{500 + step * n},100" for n, c in enumerate(dealer)]
        cards += [f"{c}o@{seat + 20 * n},300" for seat, hand in others.items() for n, c in enumerate(hand)]
        return " ".join(cards)

    for hand in others.values():
        yield draw(hand)
    yield draw(mine[0])
    yield draw(dealer)
    for hand in others.values():
        yield draw(hand)
    pair = dice.random() < 0.35
    yield draw(mine[0], mine[0][0][:-1] if pair else "")
    if pair and dice.random() < 0.8:
        mine = [mine[0][:1], mine[0][1:]]
        yield table()
        for hand in mine:
            yield draw(hand)
    for hand in mine:
        while total(hand) < 16 and dice.random() < 0.8:
            yield draw(hand)
    while total(dealer) < 17:
        yield draw(dealer)
    yield ""


def total(hand: list[str]) -> int:
    values = [LABEL_TO_VALUE[card[:-1]] for card in hand]
    return sum(values) + (10 if 1 in values and sum(values) <= 11 else 0)


def click(dice: random.Random, s: GameSession):
    """Something that I do. Two sessions that show the same cards get the same from the same dice."""
    past = [
        played for played in s.past_rounds()[:2] if played.hands
    ]  # else a card gives it the bet of the moment
    cards = [c for h in s.hand_views(lambda query: None) for c in h.cards] + [*s.dealer_cards, *s.other_cards]
    cards += [c for played in past for pile in (*played.hands, played.dealer) for c in pile]
    moves = [
        SayMove(played.number, m.hand, to)
        for played in past
        for m in played.moves
        for to in (m.counted, m.other)
    ]
    zone, value = dice.choice((Zone.PLAYER, Zone.DEALER)), dice.randint(1, 10)
    what = dice.choices(
        ("put right", "add", "add to an old one", "I did", "I had done", "undo"), (30, 15, 10, 15, 10, 20)
    )
    match what[0]:
        case "put right" if cards:
            return CorrectCard(dice.choice(cards).card_id, dice.choice((None, *RANKS, *RANKS)))
        case "add":
            return AddCard(value, dice.choice((zone, Zone.OTHER)))
        case "add to an old one" if past:
            return AddCard(value, zone, round=dice.choice(past).number)
        case "I did":
            return ReportAction(dice.choice([a for a in Action if a is not Action.SPLIT]))
        case "I had done" if moves:
            return dice.choice(moves)
    return Undo()


def answer(dice: random.Random, s: GameSession):
    match s.questions()[0]:
        case SameCardQuestion(card_id=card):
            return AnswerSameCard(card, dice.random() < 0.5)
        case CardQuestion(card_id=card, guess=guess):
            return CorrectCard(card, guess)
        case RoundQuestion():
            return AnswerRound(dice.random() < 0.5)
    return AnswerShuffle(dice.random() < 0.5)


class Evening:
    """The same cards and the same clicks twice, with windows over the table and without."""

    def __init__(self, seed: int) -> None:
        self.dice = random.Random(seed)
        # Every third game is for one deck, which soon shows more cards than the app expects.
        decks, self.rounds = (1, 6) if seed % 3 == 0 else (8, 3)
        rules = replace(LATE, decks=decks)
        self.free, self.covered = Player(rules), Player(rules)
        self.both = self.free, self.covered
        self.seats = [seat for seat in (60, 900) if self.dice.random() < 0.4]
        self.story = [f"seed {seed}"]

    def play(self) -> None:
        for _ in range(self.rounds):
            for table in deal(self.dice, self.seats):
                self._both(
                    lambda who, table=table: who.show(table, 20 if table else 45),
                    table or "the table is cleared",
                )
                if not table:
                    self._answer_all()
                self._compare(log=not table)
                while self.dice.random() < 0.25:
                    self._do_something()
                if self.dice.random() < 0.05:
                    self._both(Player.choose_the_table, "I choose the table again")
                    self._both(lambda who, table=table: who.show(table, 20), "and there it is")
                if "d@" in table and table.count("p@") > 1 and self.dice.random() < 0.35:
                    self._windows(table)  # before that the deal goes on by itself
        for _ in range(40):
            self._both(lambda who: who.do(Undo()), "undo")

    def _both(self, do, what: str) -> None:
        self.story.append(what)
        do(self.free)
        do(self.covered)
        self._compare()

    def _do_something(self) -> None:
        seed = self.dice.random()
        if self.dice.random() < 0.15:
            stake = self.dice.choice((5, 25, 75))
            self._both(lambda who: who.bet(stake), f"I bet {stake}")
        else:
            does = click(random.Random(seed), self.free.session)
            self._both(lambda who: who.do(click(random.Random(seed), who.session)), str(does))

    def _answer_all(self) -> None:
        """The log of a round waits for the answers, and so do I. Only what is known then can be compared."""
        seed = self.dice.random()
        for who in self.both:
            dice = random.Random(seed)
            while who.session.questions():
                who.do(answer(dice, who.session))

    def _windows(self, table: str) -> None:
        """One after the other, for some pictures each. Afterwards everything is there again, at once or bit by bit."""
        cards, watched = table.split(), self.covered.table
        for _ in range(self.dice.choice((1, 1, 2, 3))):
            window, pictures = self._window(), self.dice.choice((5, 10, 30, 60, 90))
            seen = " ".join(c for c in cards if not hides(window, c))
            watched.covered = (
                under(window) if self.dice.random() < 0.3 else None
            )  # the system may know about it
            self.story.append(f"   {pictures} pictures of: {seen or 'nothing'}")
            self.covered.show(seen, pictures)
            asked = [
                any(isinstance(q, ShuffleQuestion) for q in who.session.questions()) for who in self.both
            ]
            if all(asked) and self.dice.random() < 0.5:
                # After a no it is silent for some cards, which are more if some are counted twice at the moment.
                more = self.covered.session.cards_seen > self.free.session.cards_seen
                yes = self.dice.random() < 0.5 or more
                self.story.append(f"   shuffled? {yes}")
                for who in self.both:
                    who.do(AnswerShuffle(yes))
        watched.covered = None
        if self.dice.random() < 0.5:
            way = self.dice.choice((lambda p: p[0], lambda p: -p[0], lambda p: p[1], lambda p: -p[1]))
            for edge in sorted({way(place(c)) for c in cards}):
                self.covered.show(
                    " ".join(c for c in cards if way(place(c)) <= edge), self.dice.choice((5, 15))
                )
            self.story.append("   it goes away bit by bit")
        self._both(lambda who: who.show(table, 45), "everything is in sight")

    def _window(self) -> Rect:
        x, y = self.dice.randrange(40, 1000), self.dice.randrange(50, 450)
        sides = Rect(-100, -100, 100 + x, 3000), Rect(x, -100, 3000, 3000)
        ends = Rect(-100, -100, 3000, 100 + y), Rect(-100, y, 3000, 3000)
        return self.dice.choice((EVERYTHING, EVERYTHING, *sides, *ends))

    def _compare(self, log: bool = False) -> None:
        covered, free = self.covered.known(), self.free.known()
        if log:
            covered["log"], free["log"] = self.covered.written(), self.free.written()
        assert covered == free, "\n".join(self.story)


def place(card: str) -> tuple[int, int]:
    x, y = card.split("@")[1].split(",")
    return int(x), int(y)


def hides(window: Rect, card: str) -> bool:
    x, y = place(card)
    return x - 4 < window.right and window.x < x + 76 and y - 4 < window.bottom and window.y < y + 108


@pytest.mark.parametrize("seed", range(40))
def test_a_game_with_windows_over_the_table_ends_like_the_same_game_without(seed):
    Evening(seed).play()
