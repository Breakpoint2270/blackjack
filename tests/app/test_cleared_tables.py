"""Random games at tables that are cleared in all kinds of ways. Nothing lies over the cards, and nobody helps the app.

At once, hand by hand or card by card, slowly or fast, long before the next deal or only as it begins. At the end every
card has been counted once, in its own round and hand.
"""

import random
from dataclasses import dataclass, field

import pytest

from .test_covered_games import RANKS, Player, total

WAYS = (
    "at once",
    "as the next cards come",
    "hand by hand",
    "mine first",
    "card by card",
    "the last card first",
)


@dataclass
class Cards:
    """What lies on the table."""

    step: int  # from one card of a hand to the next
    centred: bool  # a hand moves to the left as it grows, or else its first card stays where it is
    mine: list[list[str]] = field(default_factory=lambda: [[]])
    dealer: list[str] = field(default_factory=list)
    others: dict[int, list[str]] = field(default_factory=dict)

    def __str__(self) -> str:
        places = [500] if len(self.mine) == 1 else [300, 720]
        rows = [(hand, "p", x, 400, self.step) for hand, x in zip(self.mine, places, strict=True)]
        rows += [(self.dealer, "d", 500, 80, self.step)]
        rows += [(hand, "o", seat, 250, 20) for seat, hand in self.others.items()]
        text = []
        for hand, zone, x, y, step in rows:
            left = x - step * (len(hand) - 1) // 2 if self.centred else x - 40
            text += [f"{card}{zone}@{left + step * n},{y}" for n, card in enumerate(hand)]
        return " ".join(text)

    @property
    def piles(self) -> list[list[str]]:
        return [*self.mine, self.dealer, *self.others.values()]


class Game:
    """Some rounds at a table with habits of its own."""

    def __init__(self, seed: int) -> None:
        dice = self.dice = random.Random(seed)
        self.seats = [seat for seat in (100, 900) if dice.random() < 0.4]
        self.step, self.centred = dice.choice((20, 40, 90)), dice.random() < 0.5
        self.pace = dice.choice((4, 8, 14))  # pictures from one card to the next
        self.way, self.haste = dice.choice(WAYS), dice.choice((1, 3, 6, 15))
        self.linger, self.pause = dice.choice((3, 10, 45)), dice.choice((0, 1, 4, 20, 60))
        self.bust_goes = dice.random() < 0.3  # at once, before the dealer plays
        self.app, self.dealt = Player(), []

    def play(self, rounds: int = 4) -> None:
        for _ in range(rounds):
            self._deal()
            self.app.show(str(self.cards), self.linger)
            self._clear()
        self.app.show("", 70)

    def _draw(self, hand: list[str], rank: str = "") -> None:
        hand.append((rank or self.dice.choice(RANKS)) + self.dice.choice("shdc"))
        self.app.show(str(self.cards), self.pace + self.dice.randint(-1, 3))

    def _deal(self) -> None:
        dice = self.dice
        cards = self.cards = Cards(self.step, self.centred, others={seat: [] for seat in self.seats})
        mine, pair = cards.mine[0], dice.random() < 0.3
        for hand in (*cards.others.values(), mine, cards.dealer, *cards.others.values()):
            self._draw(hand)
        self._draw(mine, mine[0][:-1] if pair else "")
        for hand in cards.others.values():
            while total(hand) < 15 and dice.random() < 0.8:
                self._draw(hand)
        if pair:
            cards.mine = [mine[:1], mine[1:]]
            self.app.show(str(cards), self.pace)
            for hand in cards.mine:
                self._draw(hand)
        played = []
        for hand in cards.mine:
            while total(hand) < 16 and dice.random() < 0.85:
                self._draw(hand)
            played.append(ranks(hand))
            if self.bust_goes and total(hand) > 21:
                hand.clear()
                self.app.show(str(cards), self.pace)
        while total(cards.dealer) < 17:
            self._draw(cards.dealer)
        others = ranks(card for hand in cards.others.values() for card in hand)
        self.dealt.append((ranks(cards.dealer), played, others))

    def _clear(self) -> None:
        piles = self.cards.piles
        if self.way == "hand by hand":
            self.dice.shuffle(piles)
        if self.way in ("hand by hand", "mine first"):
            for pile in piles:
                pile.clear()
                self.app.show(str(self.cards), self.haste)
        elif self.way in ("card by card", "the last card first"):
            for pile in piles:
                while pile:
                    pile.pop(0 if self.way == "card by card" else -1)
                    self.app.show(str(self.cards), self.haste)
        if self.way != "as the next cards come":
            self.app.show("", self.pause)


def ranks(cards) -> list[str]:
    return sorted(card[:-1] for card in cards)


@pytest.mark.parametrize("seed", range(80))
def test_every_card_counts_once_and_in_its_own_hand_however_the_table_is_cleared(seed):
    game = Game(seed)
    game.play()
    counted = [
        ([c.label for c in r.dealer], [[c.label for c in h] for h in r.hands], [c.label for c in r.others])
        for r in reversed(game.app.session.past_rounds())
    ]
    assert [(sorted(d), [sorted(h) for h in mine], sorted(o)) for d, mine, o in counted] == game.dealt, (
        game.way
    )
    assert game.app.session.cards_seen == sum(
        len(d) + len(o) + sum(map(len, mine)) for d, mine, o in game.dealt
    )
