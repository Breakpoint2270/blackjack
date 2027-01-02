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
        self.every = 0.1  # seconds between two pictures
        self.ids = itertools.count(1)
        self.cards: tuple[int, ...] = ()
        #: Where the tip of the mouse pointer is, from the middle of the number, if it is there, and whether it is black.
        self.pointer: tuple[float, float, bool] | None = None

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
        playing=True,
    ) -> list:
        """A new hand with this print beside it, and perhaps another one ``then``. Returns what is said about it."""
        self.cards = tuple(next(self.ids) for _ in cards)
        begun = self.t
        said = self._lay(cards, text, begun, zone, seconds, known, covered, playing)
        if then is not None:
            said += self._lay(cards, then, begun, zone, seconds, known, covered, playing)
        return said

    def go_on(
        self, cards, text: str, seconds=2.0, *, zone=Zone.PLAYER, known=None, playing=True, moved=False
    ) -> list:
        """The same hand for a while longer, perhaps with one more card, or after the table has ``moved`` it a little."""
        begun = self.t if moved else 0.0
        if len(cards) > len(self.cards):
            self.cards += (next(self.ids),)
            begun = self.t
        return self._lay(cards, text, begun, zone, seconds, known, (), playing)

    def _lay(self, cards, text, begun, zone, seconds, known, covered, playing) -> list:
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
        if self.pointer is not None:
            dx, dy, black = self.pointer
            table.pointer(x + 30 + dx, y + 13 + dy, black=black)
        picture, start = table.picture(), self.t
        values = tuple(VALUES.get(c[:-1]) or int(c[:-1]) for c in (known or cards))
        place = Rect(LEFT, TOP, round(wide), HIGH)
        hand = HandThere(zone, self.cards, values, place, HIGH, begun)
        said = []
        while self.t < start + seconds - 1e-9:
            self.t += self.every
            said += self.totals.look(picture, self.t, [hand], covered, playing=playing)
        return said

    def learn(self, rounds: int = 5) -> None:
        for cards, text in ROUNDS[:rounds]:
            self.show(cards, text)

    def count_reads(self) -> list:
        """A list that gets the cards of the hand each time something beside it is read from now on."""
        reads: list = []
        read = self.totals._read
        self.totals._read = lambda picture: reads.append(self.cards) or read(picture)
        return reads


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
    assert game.show(("10h", "7s"), "15", seconds=2.0) == [HandTotal(game.cards, "15")]


@pytest.mark.parametrize(
    "cards, before, total",
    [
        (("Qh", "3s"), "10", "13"),  # the first card alone
        (("As", "6h"), "11", "17"),
        (("10h", "3s", "5d"), "13", "18"),
        (("4s", "9h"), "4", "13"),
    ],
)
def test_a_table_that_is_slow_from_the_first_card_on_is_not_contradicted(cards, before, total):
    """It said "The table says 10. Was the 3 counted twice?" of a right hand, and the first key took the card out."""
    game = Game()
    game.learn()
    assert game.show(cards, before, then=total, seconds=2.2) == [HandTotal(game.cards, total)]
    assert game.show(cards, before, seconds=3.5) == [HandTotal(game.cards, before)]


@pytest.mark.parametrize(
    "pair, before, cards, total",
    [
        (("8h", "8d"), "16", ("8h",), "8"),
        (("8h", "8d"), "16", ("8h", "3s"), "11"),
        (("As", "Ad"), "12", ("As", "9h"), "20"),
    ],
)
def test_a_table_that_is_slow_after_a_split_is_not_contradicted(pair, before, cards, total):
    """It still prints what the pair made."""
    game = Game()
    game.learn()
    assert game.show(pair, before) == [HandTotal(game.cards, before)]
    game.cards = game.cards[:1]
    assert game.go_on(cards, before, 2.2, moved=True) == []
    assert game.go_on(cards, total, 1.0) == [HandTotal(game.cards, total)]


@pytest.mark.parametrize(
    "cards, total", [(("Kh",), "20"), (("8h",), "16"), (("As",), "12"), (("Kh", "5s"), "20"), (("Kh",), "15")]
)
def test_a_missed_card_that_would_make_a_pair_is_told_as_soon_as_any_other(cards, total):
    """Of all first two cards one in seven is a pair, most of them two tens. It took twice as long for these."""
    game = Game()
    game.learn()
    assert game.show(cards, total, seconds=1.5) == [HandTotal(game.cards, total)]


def test_the_place_is_still_known_when_every_third_hand_misses_a_card():
    """It was no longer trusted after some of them, just when it was needed most."""
    game = Game()
    game.learn()
    for n, (cards, text) in zip(range(24), itertools.cycle(ROUNDS), strict=False):
        seen = cards[:1] if n % 3 == 2 else cards
        assert game.show(seen, text, seconds=3.0) == [HandTotal(game.cards, text)], n


@pytest.mark.parametrize("won", ["15", "20", "18"])
def test_what_comes_after_the_dealer_has_drawn_is_something_else(won):
    """Such as what the hand has won, at the same place."""
    game = Game()
    game.learn()
    assert game.show(("10h", "7s"), "17", then=won, playing=False) == [HandTotal(game.cards, "17")]


def test_another_total_after_the_right_one_tells_of_a_card_that_was_missed():
    game = Game()
    game.learn()
    assert game.show(("10h", "2s"), "12", then="17") == [HandTotal(game.cards, t) for t in ("12", "17")]
    assert game.show(("As", "4s"), "5/15", then="8/18") == [
        HandTotal(game.cards, t) for t in ("5/15", "8/18")
    ]
    assert game.show(("As", "4s"), "5/15", then="14") == [HandTotal(game.cards, t) for t in ("5/15", "14")]


@pytest.mark.parametrize("later", ["10", "2", "24", "12", ""])
def test_a_number_that_no_card_explains_is_no_total_of_this_hand(later):
    game = Game()
    game.learn()
    assert game.show(("10h", "3s"), "13", then=later) == [HandTotal(game.cards, "13")]


def test_a_hand_that_gets_no_more_cards_is_not_looked_at_any_more():
    game = Game()
    game.learn()
    assert game.show(("10h", "As"), "11/21") == [HandTotal(game.cards, "11/21")]
    reads = game.count_reads()
    assert game.go_on(("10h", "As"), "20") == [] == reads
    assert game.show(("10h", "4s", "9c"), "23", then="25") == [HandTotal(game.cards, "23")]


def test_the_table_may_be_a_little_ahead_of_the_cards():
    """Many tables count up when the next card flies in, before it can be read."""
    game = Game()
    game.learn()
    game.show(("10h", "2s"), "12")
    assert game.go_on(("10h", "2s"), "17", 1.3) == []
    assert game.go_on(("10h", "2s"), "17", 1.2) == [HandTotal(game.cards, "17")]


def test_a_number_that_has_changed_since_the_last_picture_has_only_been_there_until_then():
    """A slow computer looks twice a second."""
    game = Game()
    game.learn()
    game.every = 0.5
    assert game.show(("10h", "7s"), "15", then="17", seconds=1.0) == [HandTotal(game.cards, "17")]
    assert game.show(("10h", "7s"), "15", seconds=1.5) == [HandTotal(game.cards, "15")]


@pytest.mark.parametrize("before", [0.0, 0.3, 1.0])
def test_a_card_that_was_missed_just_before_the_dealer_draws(before):
    """With 17 or more many tables go on at once."""
    game = Game()
    game.learn()
    game.show(("10h", "2s"), "12")
    assert game.go_on(("10h", "2s"), "17", before) == []
    assert game.go_on(("10h", "2s"), "17", 2.6, playing=False) == [HandTotal(game.cards, "17")]
    assert game.go_on(("10h", "2s"), "20", 3.0, playing=False) == []  # what it has won


def test_a_card_that_was_missed_just_before_the_dealer_draws_and_has_moved_the_hand():
    """Tables that keep a hand in the middle move its cards with each new one."""
    game = Game()
    game.learn()
    game.show(("10h", "2s"), "12")
    assert game.go_on(("10h", "2s"), "17", 0.2, moved=True) == []
    assert game.go_on(("10h", "2s"), "17", 2.8, playing=False) == [HandTotal(game.cards, "17")]


@pytest.mark.parametrize("playing", [True, False])
def test_a_card_that_was_missed_and_whose_total_is_soon_gone(playing):
    """After 26 a table shows what has been lost, or nothing, but the cards still lie there."""
    game = Game()
    game.learn()
    game.show(("10h", "6s"), "16")
    assert game.go_on(("10h", "6s"), "26", 1.0) == []
    assert game.go_on(("10h", "6s"), "", 1.5, playing=playing) == [HandTotal(game.cards, "26")]
    assert game.go_on(("10h", "6s"), "", 2.0, playing=playing) == []


def test_a_number_that_was_there_for_a_moment_is_no_total():
    game = Game()
    game.learn()
    game.show(("10h", "6s"), "16")
    assert game.go_on(("10h", "6s"), "26", 0.3) == []
    assert game.go_on(("10h", "6s"), "", 3.0) == []


@pytest.mark.parametrize("card", [None, "Kd"])
def test_a_total_that_is_gone_does_not_count_once_the_hand_has_another_one_or_the_card(card):
    game = Game()
    game.learn()
    game.show(("10h", "6s"), "16")
    assert game.go_on(("10h", "6s"), "26", 1.0) == []
    assert game.go_on(("10h", "6s"), "", 0.2) == []
    cards, text = (("10h", "6s"), "16") if card is None else (("10h", "6s", card), "")
    assert game.go_on(cards, text, 3.0) == []


def test_a_total_is_not_carried_on_once_its_place_is_no_longer_known():
    """Two hands at once whose numbers do not fit. Then these may as well be something else."""
    game = Game()
    game.learn(4)
    for _ in range(4):
        game.show(("9d", "3c"), "12", known=("9d", "5c"))

    def go_on(first, second, seconds):
        table, hands = Felt(900, 600), []
        for n, text in enumerate((first, second)):
            x = 100 + 500 * n
            table.card("10h", x, TOP, HIGH)
            table.card("2s", x + 30, TOP, HIGH)
            table.panel(text, x + 20, TOP - 34, 60, 26, corner=13, fill=BLACK, ink=WHITE)
            place = Rect(x, TOP, round(table.art(HIGH).width) + 30, HIGH)
            hands.append(HandThere(Zone.PLAYER, (901 + 2 * n, 902 + 2 * n), (10, 2), place, HIGH, 0.0))
        picture, said = table.picture(), []
        for _ in range(round(seconds / 0.1)):
            game.t += 0.1
            said += game.totals.look(picture, game.t, hands)
        return said

    assert go_on("15", "16", 0.7) == []
    assert go_on("12", "16", 2.0) == []


def test_what_comes_a_moment_after_the_dealer_has_drawn_is_no_total():
    game = Game()
    game.learn()
    game.show(("10h", "2s"), "12")
    assert game.go_on(("10h", "2s"), "12", 0.7, playing=False) == []
    assert game.go_on(("10h", "2s"), "17", 3.0, playing=False) == []
    # In the next round everything is as before.
    assert game.show(("10h", "2s"), "12", then="17") == [HandTotal(game.cards, t) for t in ("12", "17")]


def test_the_table_may_be_behind_the_cards():
    """If it still prints what was right before the latest card came, it gets more time than usual."""
    game = Game()
    game.learn()
    game.show(("10h", "2s"), "12")
    assert game.go_on(("10h", "2s", "5c"), "12", 2.3) == []
    assert game.go_on(("10h", "2s", "5c"), "17", 1.0) == [HandTotal(game.cards, "17")]
    game.show(("10h", "2s"), "12")
    assert game.go_on(("10h", "2s", "2c"), "12", 3.5) == [HandTotal(game.cards, "12")]  # counted twice


def test_what_the_hand_has_won_does_not_replace_a_total_that_did_not_fit():
    game = Game()
    game.learn()
    assert game.show(("10h", "3s"), "15") == [HandTotal(game.cards, "15")]
    assert game.go_on(("10h", "3s"), "15", 0.6, playing=False) == []
    assert game.go_on(("10h", "3s"), "20", playing=False) == []
    assert game.go_on(("10h", "3s"), "13", playing=False) == [HandTotal(game.cards, "13")]  # a slow table


def test_once_a_card_has_been_corrected_its_hand_has_had_the_right_total():
    game = Game()
    game.learn()
    assert game.show(("10h", "3s"), "13", known=("10h", "5s")) == [HandTotal(game.cards, "13")]
    assert game.go_on(("10h", "3s"), "13") == []
    assert game.go_on(("10h", "3s"), "10") == []  # no total of this hand, whatever it is
    assert game.go_on(("10h", "3s"), "19") == [HandTotal(game.cards, "19")]


def test_a_place_that_is_hardly_known_is_still_one_when_the_next_card_is_wrong():
    """The number on a badge that changes its colour is read several times."""
    game = Game()
    game.learn(3)
    game.show(("9d", "3c"), "12", known=("9d", "5c"))
    game.show(*ROUNDS[4])
    game.cards, said = (901, 902), []
    for n in range(8):
        game.style["fill"] = BLACK if n % 4 < 2 else (60, 90, 150)
        said += game.go_on(("10h", "3s"), "13", 0.3, known=("10h", "5s"))
    assert said == [HandTotal(game.cards, "13")]


def test_the_dealer_draws_when_nobody_else_does():
    game = Game()
    for cards, text in ROUNDS[:5]:
        game.show(cards, text, zone=Zone.DEALER)
    dealer = {"zone": Zone.DEALER, "playing": False}
    assert game.show(("9h",), "9", then="17", **dealer) == [HandTotal(game.cards, t) for t in ("9", "17")]
    assert game.show(("9h", "5d"), "14", then="18", **dealer) == [
        HandTotal(game.cards, t) for t in ("14", "18")
    ]
    assert game.show(("As", "6d"), "7/17", then="10/20", **dealer) == [
        HandTotal(game.cards, t) for t in ("7/17", "10/20")
    ]
    assert game.show(("9h", "8d"), "17", then="20", **dealer) == [HandTotal(game.cards, "17")]


@pytest.mark.parametrize("every", [0.1, 0.5])
def test_a_total_on_something_that_glows_is_read_as_well(every):
    """The badge of the hand that has to decide may blink as long as it waits."""
    game = Game()
    game.learn()
    game.cards, game.every = (901, 902), every
    said = []
    for n in range(24):  # twelve seconds
        game.style["fill"] = BLACK if n % 2 else (60, 90, 150)
        said += game.go_on(("10h", "2s"), "12" if n < 12 else "17", 0.5)
    assert said == [HandTotal(game.cards, t) for t in ("12", "17")]


#: Hands with what they make, and where a pointer hides one of the digits.
UNDER_THE_POINTER = [
    (("2h", "Qc", "10s"), "22", (4, -6, False)),
    (("2h", "Qc", "10s"), "22", (10, -4, True)),  # as much space on both sides, but hardly any
    (("10h", "5s"), "15", (4, -6, False)),
    (("10h", "5s"), "15", (-18, -10, False)),  # some space on both sides, but less where the 1 was
    (("10h", "9s"), "19", (-18, -10, True)),
    (("8d", "4s", "9c"), "21", (4, -6, False)),
    (("10h", "3c", "7s"), "20", (-12, -4, False)),
    (("As", "6h"), "17", (4, -6, False)),
]


@pytest.mark.parametrize(("cards", "text", "tip"), UNDER_THE_POINTER)
def test_a_number_that_was_half_covered_is_read_again_once_it_can_be_seen(cards, text, tip):
    """What could be read before looks the same then. The mouse pointer crosses the table again and again."""
    game = Game()
    game.learn()
    game.pointer = tip
    said = game.show(cards, text, seconds=0.5)
    game.pointer = None
    assert said + game.go_on(cards, text) == [HandTotal(game.cards, text)]


@pytest.mark.parametrize(("cards", "text", "tip"), UNDER_THE_POINTER)
def test_half_a_number_is_not_the_total(cards, text, tip):
    """The mouse pointer can stay on it for as long as it likes."""
    game = Game()
    game.learn()
    game.pointer = tip
    for _ in range(4):
        assert game.show(cards, text, seconds=4.0) in ([], [HandTotal(game.cards, text)])
    game.pointer = None  # and that says nothing against the place
    assert game.show(("9h", "Jc"), "19") == [HandTotal(game.cards, "19")]


@pytest.mark.parametrize("text", ["15", "17"])
def test_a_whole_number_counts_with_the_mouse_pointer_right_beside_it(text):
    game = Game()
    game.learn()
    game.pointer = (11, -6, False)
    assert game.show(("10h", "5s"), text) == [HandTotal(game.cards, text)]


def test_a_ten_that_is_not_there_is_told_from_half_a_number():
    """Then the whole number is 5, and nothing lies on it."""
    game = Game()
    game.learn()
    assert game.show(("10h", "5s"), "5") == [HandTotal(game.cards, "5")]


def test_a_total_that_is_gone_for_a_while_is_waited_for():
    game = Game()
    game.learn()
    game.show(("10h", "2s"), "12")
    assert game.go_on(("10h", "2s"), "", 10) == []
    assert game.go_on(("10h", "2s"), "17", 3) == [HandTotal(game.cards, "17")]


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
    reads = game.count_reads()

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
