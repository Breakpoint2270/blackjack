"""Finding out where a table prints the totals of its hands, and reading them there."""

from __future__ import annotations

import itertools

import pytest

from blackjack_coach.interfaces import HandTotal, Rect, Zone
from blackjack_coach.totals import numbers_in
from blackjack_coach.vision.printed import Totals
from blackjack_coach.vision.tracker import HandThere

from .felt import BLACK, WHITE, Felt

#: My hands of some rounds, and what they make.
ROUNDS = (
    (("10h", "5s"), "15"),
    (("9d", "9c"), "18"),
    (("As", "6h"), "7/17"),
    (("Kc", "3d"), "13"),
    (("7h", "4h"), "11"),
    (("8s", "Jd"), "18"),
    (("2c", "10d"), "12"),
    (("5d", "4s"), "9"),
)
VALUES = {"A": 1, "J": 10, "Q": 10, "K": 10}
LEFT, TOP, HIGH = 300, 400, 120


class Game:
    """Rounds at a table that prints totals, one after the other."""

    def __init__(self, place: str = "above", *, extra=(), **style) -> None:
        self.place, self.extra, self.style = place, extra, {"fill": BLACK, "ink": WHITE, **style}
        self.totals = Totals()
        self.t = 0.0
        self.ids = itertools.count(1)
        self.cards: tuple[int, ...] = ()

    def show(
        self,
        cards,
        text: str,
        *,
        then: str | None = None,
        zone=Zone.PLAYER,
        seconds=2.0,
        known=None,
        covered=(),
    ) -> list:
        """A new hand with this print beside it, and perhaps another one ``then``. Returns what is said about it."""
        self.cards = tuple(next(self.ids) for _ in cards)
        begun = self.t
        said = self._lay(cards, text, begun, zone, seconds, known, covered)
        if then is not None:
            said += self._lay(cards, then, begun, zone, seconds, known, covered)
        return said

    def _lay(self, cards, text, begun, zone, seconds, known, covered) -> list:
        table = Felt(900, 600)
        step = 30
        for n, card in enumerate(cards):
            table.card(card, LEFT + n * step, TOP, HIGH)
        wide = table.art(HIGH).width + (len(cards) - 1) * step
        x, y = {
            "above": (LEFT + wide / 2 - 30, TOP - 34),
            "below": (LEFT + wide / 2 - 30, TOP + HIGH + 8),
            "right": (LEFT + wide + 8, TOP + HIGH / 2 - 13),
            "overlap": (LEFT + wide / 2 - 30, TOP + HIGH - 13),
        }[self.place]
        if text:
            table.panel(text, x, y, 60, 26, corner=13, **self.style)
        for words, dx, dy in self.extra:
            table.panel(words, LEFT + wide / 2 + dx, TOP + dy, 50, 24, fill=None, ink=WHITE)
        picture, start = table.picture(), self.t
        values = tuple(VALUES.get(c[:-1]) or int(c[:-1]) for c in (known or cards))
        place = Rect(LEFT, TOP, round(wide), HIGH)
        hand = HandThere(zone, self.cards, values, place, HIGH, begun)
        said = []
        while self.t < start + seconds:
            self.t += 0.1
            said += self.totals.look(picture, self.t, [hand], covered)
        return said

    def learn(self, rounds: int = 5) -> None:
        for cards, text in ROUNDS[:rounds]:
            self.show(cards, text)


@pytest.mark.parametrize("place", ["above", "below", "right", "overlap"])
def test_a_number_that_has_been_right_for_different_hands_is_the_total(place):
    game = Game(place)
    assert game.show(*ROUNDS[0]) == []  # it may be anything
    game.learn(5)
    for cards, text in ROUNDS[5:]:
        assert game.show(cards, text) == [HandTotal(game.cards, text)]


def test_what_does_not_fit_is_said_too_once_the_place_is_known():
    game = Game()
    game.learn()
    assert game.show(("10h", "3s"), "15") == [HandTotal(game.cards, "15")]


def test_a_total_that_is_right_now_and_then_by_accident_is_none():
    game = Game()
    bets = ("15", "25", "18", "50", "75", "18", "15", "100", "15", "25", "75", "18")
    for (cards, _), bet in zip(itertools.cycle(ROUNDS), bets, strict=False):
        assert game.show(cards, bet) == []


def test_the_same_total_again_and_again_proves_nothing():
    game = Game()
    for _ in range(8):
        assert game.show(("10h", "5s"), "15") == []


def test_another_number_beside_the_hand_is_not_mistaken_for_the_total():
    game = Game(extra=[("25", 40, -60), ("17", -90, 130)])
    game.learn()
    for cards, text in ROUNDS[5:]:
        assert game.show(cards, text) == [HandTotal(game.cards, text)]


def test_the_dealers_total_has_a_place_of_its_own():
    game = Game()
    game.learn()
    assert game.show(("10h", "7s"), "17", zone=Zone.DEALER) == []
    for cards, text in ROUNDS[:5]:
        game.show(cards, text, zone=Zone.DEALER)
    assert game.show(("10h", "7s"), "17", zone=Zone.DEALER) == [HandTotal(game.cards, "17")]


def test_a_card_that_was_misread_while_the_place_is_learned_does_no_harm():
    game = Game()
    game.learn(3)
    game.show(("9d", "3c"), "12", known=("9d", "5c"))
    game.learn(3)
    assert game.show(("10h", "7s"), "17") == [HandTotal(game.cards, "17")]


def test_a_hand_is_only_looked_at_when_it_has_come_to_rest():
    game = Game()
    game.learn()
    assert game.show(("10h", "7s"), "17", seconds=0.3) == []


def test_a_number_that_does_not_fit_gets_time_to_change():
    """Some tables count up a moment after the card has landed."""
    game = Game()
    game.learn()
    assert game.show(("10h", "7s"), "17", seconds=1.0) == [HandTotal(game.cards, "17")]
    assert game.show(("10h", "7s"), "10", seconds=1.0) == []
    assert game.show(("10h", "7s"), "10", then="17", seconds=1.0) == [HandTotal(game.cards, "17")]
    assert game.show(("10h", "7s"), "10", seconds=2.0) == [HandTotal(game.cards, "10")]


def test_what_comes_after_the_right_total_is_something_else():
    """Such as what the hand has won, at the same place."""
    game = Game()
    game.learn()
    assert game.show(("10h", "7s"), "17", then="15") == [HandTotal(game.cards, "17")]


def test_numbers_that_come_and_go_everywhere_do_not_pile_up():
    game = Game()
    game.learn()
    for n in range(60):  # somebody writes numbers all over the table
        game.extra = [("15", -90 + 3 * n, -60 + 4 * n)]
        game.show(*ROUNDS[n % 8], seconds=1.0)
    assert all(len(spots) <= 40 for spots in game.totals._spots.values())
    game.extra = []
    assert game.show(("10h", "7s"), "17") == [HandTotal(game.cards, "17")]


def test_a_table_that_prints_no_totals_is_looked_at_less_and_less():
    game = Game()
    reads = []
    read = game.totals._read
    game.totals._read = lambda picture: reads.append(game.cards) or read(picture)

    def looked_at(hands, text=""):
        reads.clear()
        for cards, _ in itertools.islice(itertools.cycle(ROUNDS), hands):
            game.show(cards, text, seconds=3.0)
        return len(reads)

    assert looked_at(4) >= 12  # several times each, because a total may come late
    looked_at(12)
    assert looked_at(20) <= 6
    # It can have been the words "no totals" in some settings. If they come, they are found again.
    game.learn(8)
    game.learn(8)
    game.learn(8)
    assert game.show(("10h", "7s"), "17") == [HandTotal(game.cards, "17")]


def test_one_picture_gives_time_for_one_hand():
    """Reading takes time, and the next card must not have to wait for it."""
    reads = []
    totals = Totals(lambda picture: reads.append(picture.shape) or [])
    picture = Felt(900, 600).picture()
    hands = [
        HandThere(zone, (n,), (10,), Rect(100 + 200 * n, 200, 80, 120), 120, 0.0)
        for n, zone in enumerate((Zone.OTHER, Zone.OTHER, Zone.DEALER, Zone.PLAYER))
    ]
    for n in range(4):
        totals.look(picture, 1.0 + n / 15, hands)
        assert len(reads) == n + 1


def test_a_total_that_comes_late_or_changes_is_said_again():
    game = Game()
    game.learn()
    # A table that counts up after the card has landed
    assert game.show(("10h", "7s"), "7", then="17") == [HandTotal(game.cards, t) for t in ("7", "17")]
    assert game.show(("10h", "9s"), "", then="19") == [HandTotal(game.cards, "19")]


def test_a_table_whose_totals_always_come_late():
    game = Game()
    for (cards, text), before in zip(ROUNDS[:5], ("10", "9", "1/11", "10", "7"), strict=True):
        game.show(cards, before, then=text)
    assert game.show(("8s", "Jd"), "18") == [HandTotal(game.cards, "18")]


def test_what_lies_under_a_window_of_ours_is_not_read():
    game = Game()
    game.learn()
    assert game.show(("10h", "7s"), "17", covered=[Rect(200, 300, 400, 90)]) == []


def test_a_table_without_totals():
    game = Game()
    for cards, _ in ROUNDS:
        assert game.show(cards, "") == []


def test_another_table_has_to_prove_itself_again():
    game = Game()
    game.learn()
    game.totals.forget()
    assert game.show(("10h", "7s"), "17") == []


def test_every_text_of_these_tests_is_a_total():
    assert all(numbers_in(text) for _, text in ROUNDS)
