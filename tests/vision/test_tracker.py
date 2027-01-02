"""The tracker alone: hand-written tables for each rule, and random games with tired eyes.

A card is written as rank, zone and place: ``"10p@500,400"`` is a ten in my zone. ``p`` is the player's zone,
``d`` the dealer's, ``o`` that of the others. A question mark behind it means that the reading is doubtful, a tilde
that the card is small, as other players' cards are at some tables. The suit may stand behind the rank:
``"10sp@500,400"`` is the ten of spades. Without it, nobody can tell the suit.
"""

import itertools
import pickle
import random
import re
from collections.abc import Sequence
from dataclasses import replace

import pytest

from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import (
    FACE_LABELS,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    FrameObservation,
    HandsCleared,
    HandsLayout,
    HandTotal,
    NewRound,
    Rect,
    RoundGoesOn,
    Rules,
    Source,
    Zone,
)
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.referee import Referee, Score
from blackjack_coach.vision.recogniser import ReadCard
from blackjack_coach.vision.tracker import Tracker

from .eyes import Eyes, SeenCard, TiredEyes

ZONES = {"p": Zone.PLAYER, "d": Zone.DEALER, "o": Zone.OTHER}
WIDTH, HEIGHT = 80, 112  # of a card; its rank is 14 x 20


def card(text: str) -> SeenCard:
    """Such as "10hp@400,500" for a ten of hearts of mine. "K=10" is a half covered ten that reads as a king. What is left
    of it is narrower than a ten, but an 8 that reads as a queen takes up as much room as before."""
    pattern = r"(\w+?)(?:=(\w+?))?([shdc]?)([pdo])@(\d+),(\d+)(\?)?(~)?"
    label, truly, suit, zone, x, y, doubt, small = re.fullmatch(pattern, text).groups()
    x, y, confidence = int(x), int(y), 0.6 if doubt else 0.98
    scale = 0.7 if small else 1.0
    face = Rect(x - 4, y - 4, round(scale * WIDTH), round(scale * HEIGHT))
    chances = ((label, confidence), ("Q" if label != "Q" else "K", 1 - confidence))
    rank = Rect(x, y, round(scale * (11 if truly == "10" else 14)), round(scale * 20))
    return SeenCard(rank, label, confidence, ZONES[zone], chances, face=face, suit=suit, truly=truly or "")


def piece_of(known: SeenCard, place: SeenCard) -> SeenCard | None:
    """Stands for the watcher, which compares the pictures."""
    if place.truly != known.label:
        return None
    return replace(place, label=known.label, candidates=((known.label, place.confidence),), truly="")


class Table:
    """Shows pictures to a tracker, 15 per second, and keeps what it reports."""

    def __init__(self, still_there=None, every=1 / 15, **config) -> None:
        self.tracker = Tracker(VisionConfig(**config))
        self.still_there = still_there
        self.unchanged = None
        self.covered = None
        self.piece_of = None
        self.every = every
        self.t = 100.0
        self.events = []

    def show(self, cards: str = "", *, pictures: int = 1) -> list:
        """The same cards for some pictures. Returns the events of these pictures."""
        return self.look([card(c) for c in cards.split()], pictures)

    def look(self, cards: list[ReadCard], pictures: int = 1) -> list:
        new = []
        for _ in range(pictures):
            self.t += self.every
            picture = FrameObservation(self.t, tuple(cards))
            new += self.tracker.update(
                picture, self.still_there, self.unchanged, Eyes().alike, self.covered, self.piece_of
            )
        self.events += new
        return new

    def seconds(self, seconds: float, cards: str = "") -> list:
        return self.show(cards, pictures=round(seconds * 15))


def counts(events, zone: Zone) -> list[str]:
    """What is counted there in the end, sorted."""
    there = {}
    for event in events:
        if isinstance(event, CardSeen):
            there[event.card_id] = (event.label, event.zone)
        elif isinstance(event, CardRetracted):
            del there[event.card_id]
    return sorted(label for label, its in there.values() if its is zone)


def labels(events) -> list[str]:
    return [e.label for e in events if isinstance(e, CardSeen)]


def numbers(events) -> dict[str, int]:
    """The number of each card that was reported, by its rank."""
    return {e.label: e.card_id for e in events if isinstance(e, CardSeen)}


def rounds(events) -> int:
    return sum(isinstance(e, NewRound) for e in events)


ROUND = "10p@500,400 6p@520,400 9d@500,100"


# --------------------------------------------------------------------------------------------------
# Single cards
# --------------------------------------------------------------------------------------------------


def test_a_card_is_reported_once_after_three_equal_pictures():
    table = Table()
    assert table.show("7p@500,400", pictures=2) == []
    first_seen = 100 + 1 / 15
    [seen] = table.show("7p@500,400")
    assert (seen.label, seen.zone, seen.source) == ("7", Zone.PLAYER, Source.SCREEN)
    assert seen.t == pytest.approx(first_seen)
    assert seen.card_id > 0
    assert seen.confidence == pytest.approx(0.98)
    assert not seen.needs_confirmation
    assert seen.joins is None
    assert table.seconds(5, "7p@500,400") == []


def test_a_card_says_where_it_lies():
    seen = Table().show("7p@500,400 9d@500,100", pictures=4)
    assert {e.label: e.place for e in seen if isinstance(e, CardSeen)} == {
        "7": Rect(500, 400, 14, 20),
        "9": Rect(500, 100, 14, 20),
    }


def test_the_number_of_pictures_is_a_setting():
    table = Table(confirm_frames=5)
    assert table.show("7p@500,400", pictures=4) == []
    assert labels(table.show("7p@500,400")) == ["7"]


def test_a_card_that_slides_in_is_reported_when_it_has_come_to_rest():
    table = Table()
    for x in (900, 800, 700, 620, 560, 520, 504):
        assert table.show(f"7p@{x},{x // 2}") == []
    at_rest = table.t + 1 / 15
    [seen] = table.show("7p@500,250", pictures=3)
    assert seen.t == pytest.approx(at_rest)


# At a quick table the last card is taken away soon after it lands. What was read while it slid to its place counts.
SLIDE = ((760, 300), (660, 340), (590, 380))


def test_a_card_that_was_clear_while_it_slid_in_needs_less_time_at_rest():
    table = Table(every=0.2)  # a slow computer
    table.show(ROUND, pictures=10)
    for x, y in SLIDE:
        assert table.show(f"{ROUND} 5p@{x},{y}") == []
    assert labels(table.show(f"{ROUND} 5p@540,400", pictures=2)) == ["5"]
    events = table.seconds(2)
    assert labels(events) == []
    assert rounds(events) == 1


@pytest.mark.parametrize(
    "way",
    [
        ("5p@760,300?", "5p@660,340?", "5p@590,380?"),  # it was not clear
        ("Kp@760,300", "Kp@660,340", "Kp@590,380"),  # it read as something else
        ("5p@590,380?",),
    ],
)
def test_only_clear_pictures_of_the_same_card_shorten_the_wait(way):
    table = Table(every=0.2)
    table.show(ROUND, pictures=10)
    for place in way:
        table.show(f"{ROUND} {place}")
    assert table.show(f"{ROUND} 5p@540,400", pictures=2) == []
    assert labels(table.show(f"{ROUND} 5p@540,400")) == ["5"]


def test_two_pictures_at_rest_are_not_enough_when_pictures_come_quickly():
    """Fifteen a second are so close together that a card that only hitches looks the same in two of them."""
    table = Table()
    table.show(ROUND, pictures=10)
    for x, y in SLIDE:
        assert table.show(f"{ROUND} 5p@{x},{y}") == []
    assert table.show(f"{ROUND} 5p@540,400", pictures=2) == []
    assert labels(table.show(f"{ROUND} 5p@540,400")) == ["5"]


@pytest.mark.parametrize("on_the_way", ["", "5p@760,300", "5p@590,380?"])
def test_two_pictures_at_rest_are_enough_when_they_are_far_apart(on_the_way):
    """What looks the same after more than a quarter of a second has come to rest, wherever it was before."""
    table = Table(every=0.27)
    table.show(ROUND, pictures=10)
    assert table.show(f"{ROUND} {on_the_way}") == []
    assert table.show(f"{ROUND} 5p@540,400") == []
    assert labels(table.show(f"{ROUND} 5p@540,400")) == ["5"]


def test_so_they_are_when_its_hand_has_made_room_for_the_next_card_in_between():
    """Another player gets one card after the other. Each can be seen for less than half a second."""
    table = Table(every=0.27)
    table.show(f"{ROUND} 5o@300,300 Ao@321,300", pictures=10)
    table.show(f"{ROUND} 5o@300,300 Ao@321,300 6o@560,180")
    table.show(f"{ROUND} 5o@300,300 Ao@321,300 6o@342,300")
    assert labels(table.show(f"{ROUND} 5o@279,300 Ao@300,300 6o@321,300 4o@370,285")) == ["6"]


@pytest.mark.parametrize("fourth", [431, 424])
@pytest.mark.parametrize("lands", [414, 418])
@pytest.mark.parametrize("covered", [True, False])
@pytest.mark.parametrize("pair", ["J 8", "2 Q", "10 10"])
def test_the_second_card_of_a_pair_that_is_pushed_together_is_not_counted_again(pair, covered, lands, fourth):
    """At my trainer's table another player's first two cards lie side by side, and the second one of the player beside
    me in my box. With the third card they are pushed together, and it lands where the second one lay. On a slow computer
    all of that happens from one picture to the next. Here the third one is equal to the second."""
    table = Table(every=0.27)
    one, two = (f"{label}h" for label in pair.split())
    three = f"{two[:-1]}s"

    def show(*cards: tuple[str, int, int], pictures: int = 1) -> None:
        theirs = (f"{label}{'p' if x >= 393 and y > 290 else 'o'}@{x},{y}~" for label, x, y in cards)
        table.show(f"{ROUND} 7o@100,300~ 9o@130,300~ 3o@660,300~ {' '.join(theirs)}", pictures=pictures)

    show((one, 300, 300), (two, 418, 300), pictures=10)
    if covered:  # by the new one, while that flies over it
        show((one, 285, 300), (three, 376, 271))
    else:
        show((one, 285, 300), (two, 418, 300), (three, 470, 231))
    show((one, 285, 300), (two, 310, 300), (three, lands, 300))
    show((one, 281, 300), (two, 305, 300), (three, 403, 300), ("5", 459, 286))
    show((one, 281, 300), (two, 305, 300), (three, 403, 300), ("5", fourth, 300), pictures=4)
    assert counts(table.events, Zone.OTHER) == sorted(["7", "9", "3", *pair.split(), two[:-1], "5"])


def test_the_second_card_of_a_pair_is_found_beside_the_first_even_after_the_third_was_counted():
    """Something lay over it at first, so that the third one could be read earlier."""
    table = Table(every=0.27)
    theirs = lambda text: table.show(f"{ROUND} {text}")  # noqa: E731
    table.show(f"{ROUND} 2o@300,300~ Qo@418,300~", pictures=10)
    theirs("2o@285,300~ Qo@376,271~")
    theirs("2o@281,300~ Qo@414,300~")
    table.show(f"{ROUND} 2o@281,300~ Qo@403,300~", pictures=3)
    table.show(f"{ROUND} 2o@281,300~ Qo@305,300~ Qo@403,300~", pictures=5)
    assert counts(table.events, Zone.OTHER) == ["2", "Q", "Q"]


@pytest.mark.parametrize(
    ("before", "new"),
    [
        ("7o@270,300~ 2o@300,300~", "Qo@330,300~"),  # the next card of a hand that lies close together
        ("2o@300,300~", "Qo@352,300~"),  # the second card of a table that leaves more room between two
        ("2o@300,300~", "Qo@328,330~"),  # a step to the right and down
        ("2o@300,270~", "Qo@328,270~"),  # in another row
        ("2o@300,300~", "Qo@300,328~"),  # one below the other
        ("2o@300,300~", "Qo@200,300~"),  # the player farther to the left
    ],
)
def test_another_players_new_card_is_not_taken_for_his_neighbours(before, new):
    """An equal card of the player to the right is covered at this moment, and stays so until the end of the round."""
    table = Table()
    table.show(f"{ROUND} {before} Qo@480,300~", pictures=10)
    table.show(f"{ROUND} {before}", pictures=3)
    table.show(f"{ROUND} {before} {new}", pictures=60)
    assert counts(table.events, Zone.OTHER).count("Q") == 2


@pytest.mark.parametrize("x", [300, 303, 312, 328])
def test_an_equal_card_of_the_next_round_is_not_taken_for_one_that_was_pushed_over(x):
    """The second card of a pair was a queen, and the first card of the next round is one again."""
    table = Table()
    table.show(f"{ROUND} 2o@300,300~ Qo@418,300~", pictures=10)
    table.show("", pictures=10)
    table.show(f"Qo@{x},300~", pictures=10)
    table.show(f"Qo@{x},300~ 4p@500,400 5d@500,100", pictures=10)
    assert sorted(e.label for e in table.events if isinstance(e, CardSeen) and e.zone is Zone.OTHER) == [
        "2",
        "Q",
        "Q",
    ]


def test_a_card_that_never_rests_is_not_judged_while_it_moves():
    table = Table()
    table.show(ROUND, pictures=10)
    for x, y in ((900, 200), (820, 260), (760, 300), (660, 340), (590, 380), (540, 400)):
        assert table.show(f"{ROUND} 5p@{x},{y}") == []


class Felt(Table):
    """A table that can also be asked whether a card is still to be seen at its place."""

    def __init__(self, **how) -> None:
        super().__init__(still_there=self._is_there, **how)
        self._now: list[ReadCard] = []

    def look(self, cards: list[ReadCard], pictures: int = 1) -> list:
        self._now = cards
        return super().look(cards, pictures)

    def _is_there(self, card) -> bool:
        return any(abs(c.box.x - card.box.x) <= 2 and abs(c.box.y - card.box.y) <= 2 for c in self._now)


class Partly(Felt):
    """Of some cards only a part can be seen. That is too little to read them, but it shows that they lie there."""

    def __init__(self, **how) -> None:
        super().__init__(**how)
        self._in_part: list[ReadCard] = []

    def show(self, cards: str = "", *, under: str = "", pictures: int = 1) -> list:
        self._in_part = [card(c) for c in under.split()]
        return super().show(cards, pictures=pictures)

    def _is_there(self, card) -> bool:
        alike = [c for c in [*self._now, *self._in_part] if c.label == card.label]
        return any(abs(c.box.x - card.box.x) <= 2 and abs(c.box.y - card.box.y) <= 2 for c in alike)


def across(cards: str, by: int) -> str:
    """The same cards, this much farther to the right."""
    places = [(c.split("@")[0], *map(int, c.split("@")[1].split(","))) for c in cards.split()]
    return " ".join(f"{what}@{x + by},{y}" for what, x, y in places)


def on_the_table(events) -> list[tuple[str, Zone]]:
    """The cards that have been counted and not taken back."""
    cards = {}
    for event in events:
        if isinstance(event, CardSeen):
            cards[event.card_id] = (event.label, event.zone)
        elif isinstance(event, CardRetracted):
            del cards[event.card_id]
    return list(cards.values())


def hitch(table: Table, others: str, on_the_way: str, pictures: int) -> None:
    """A five flies in, stands still for some pictures, and flies on to my hand."""
    for x, y in ((760, 150), (700, 200)):
        table.show(f"{others} 5{on_the_way}@{x},{y}")
    table.show(f"{others} 5{on_the_way}@640,250", pictures=pictures)
    for x, y in ((600, 320), (570, 360)):
        table.show(f"{others} 5p@{x},{y}")
    table.show(f"{others} 5p@540,400", pictures=10)


@pytest.mark.parametrize("pictures", [3, 8])
@pytest.mark.parametrize("on_the_way", ["p", "d"])
@pytest.mark.parametrize("others", [ROUND, ""])
def test_a_card_that_stands_still_on_its_way_is_counted_once(others, on_the_way, pictures):
    table = Felt()
    table.show(others, pictures=10)
    hitch(table, others, on_the_way, pictures)
    cards = on_the_table(table.events)
    assert [zone for label, zone in cards if label == "5"] == [Zone.PLAYER]
    assert len(cards) == len(others.split()) + 1
    assert rounds(table.events) == 0


def test_a_card_that_stands_still_twice_on_its_way_is_counted_once():
    table = Felt()
    table.show(ROUND, pictures=10)
    for x, y, pictures in ((760, 150, 1), (700, 200, 3), (650, 260, 1), (610, 320, 3), (540, 400, 10)):
        table.show(f"{ROUND} 5p@{x},{y}", pictures=pictures)
    assert sorted(label for label, _ in on_the_table(table.events)) == ["10", "5", "6", "9"]


def test_an_equal_card_dealt_beside_one_that_stays_is_a_second_card():
    table = Felt()
    table.show(ROUND, pictures=10)
    table.show(f"{ROUND} 5p@540,400", pictures=4)
    table.show(f"{ROUND} 5p@540,400 5d@520,100", pictures=6)
    assert sorted(label for label, _ in on_the_table(table.events)) == ["10", "5", "5", "6", "9"]


def test_an_equal_card_dealt_while_something_covers_the_one_just_counted_is_a_second_card():
    table = Felt()
    table.show(ROUND, pictures=10)
    table.show(f"{ROUND} 5p@540,400", pictures=4)
    table.covered = lambda card: card.box.x == 540
    table.show(f"{ROUND} 5d@520,100", pictures=10)
    assert sorted(label for label, _ in on_the_table(table.events)) == ["10", "5", "5", "6", "9"]


def test_an_equal_card_after_one_that_lay_for_a_while_and_was_taken_away_is_a_second_card():
    table = Felt()
    table.show(ROUND, pictures=10)
    table.show(f"{ROUND} 5p@540,400", pictures=30)
    table.show(f"{ROUND} 5d@520,100", pictures=10)
    assert sorted(label for label, _ in on_the_table(table.events)) == ["10", "5", "5", "6", "9"]


@pytest.mark.parametrize("seen", [1, 5])
def test_an_equal_card_dealt_after_a_covered_one_was_read_for_a_moment_is_a_second_card(seen):
    """In a long hand of another player the covered cards can be read only now and then. They have long arrived."""
    table = Felt()
    hand = ["4o@800,400", "2o@820,400", "Ao@840,400", "5o@860,400", "Qo@880,400"]
    for n in range(6):
        table.show(" ".join([ROUND, *hand[:n]]), pictures=10)
    covered = " ".join([ROUND, hand[0], *hand[3:]])
    table.show(covered, pictures=20)
    table.show(" ".join([ROUND, *hand[:2], *hand[3:]]), pictures=seen)
    table.show(covered, pictures=8)
    table.show(f"{covered} 2d@520,100", pictures=10)
    counted = sorted(label for label, _ in on_the_table(table.events))
    assert counted == sorted(["10", "6", "9", "4", "2", "A", "5", "Q", "2"])


def test_an_equal_card_of_another_colour_is_a_second_card():
    table = Felt()
    table.show(ROUND, pictures=10)
    table.show(f"{ROUND} 5sp@540,400", pictures=4)
    table.show(f"{ROUND} 5hd@520,100", pictures=10)
    assert sorted(label for label, _ in on_the_table(table.events)) == ["10", "5", "5", "6", "9"]


def test_an_equal_card_of_the_next_deal_is_a_second_card_although_the_old_one_had_just_come():
    table = Felt()
    table.show(ROUND, pictures=10)
    table.show(f"{ROUND} 5p@540,400", pictures=4)
    table.show("5d@520,100", pictures=40)
    assert sorted(label for label, _ in on_the_table(table.events)) == ["10", "5", "5", "6", "9"]
    assert rounds(table.events) == 1


# Every card of the round slides to the corner of the table when it is over, and lies all the closer to the others.
OLD_ROUND = ("10p@500,400", "6p@520,400", "9d@500,100", "Kd@520,100")
NEXT_ROUND = "4p@500,400 7d@500,100 2p@520,400"


def on_the_way_off(cards: Sequence[str], part: float) -> str:
    """Where they are after a part of the way. Only what lies in my box or the dealer's is taken for ours."""
    places = []
    for text in cards:
        rank, x, y = re.fullmatch(r"(\w+)[pdo]@(\d+),(\d+)", text).groups()
        x, y = (round(int(side) * (1 - part) + 10 * part) for side in (x, y))
        zone = "o" if x < 400 else "d" if y < 250 else "p"
        places.append(f"{rank}{zone}@{x},{y}")
    return " ".join(places)


@pytest.mark.parametrize("every", [1 / 15, 0.1])
@pytest.mark.parametrize("seconds", [0.3, 0.6, 0.9])
@pytest.mark.parametrize("stops_after", [0.3, 0.6, 0.85])
@pytest.mark.parametrize("first", ["everybody", "dealer", "me"])
def test_cards_that_stop_on_their_way_off_the_table_are_no_new_ones(first, stops_after, seconds, every):
    """The simulator stutters while it clears the table."""
    table = Felt(every=every)
    table.covered = lambda place: False
    table.show(" ".join(OLD_ROUND), pictures=15)
    mine, dealers = OLD_ROUND[:2], OLD_ROUND[2:]
    turns = {"everybody": [OLD_ROUND], "dealer": [dealers, mine], "me": [mine, dealers]}[first]
    for n, going in enumerate(turns):
        waiting = " ".join(card for cards in turns[n + 1 :] for card in cards)
        for part in (0.3, 0.6, 0.85):
            pictures = round(seconds / every) if part == stops_after else 1
            table.show(f"{on_the_way_off(going, part)} {waiting}", pictures=pictures)
    table.show("", pictures=round(1 / every))
    assert sorted(labels(table.events)) == ["10", "6", "9", "K"]
    assert rounds(table.events) == 1
    assert sorted(labels(table.show(NEXT_ROUND, pictures=4))) == ["2", "4", "7"]


@pytest.mark.parametrize("hides", ["all of it", "a part of it"])
def test_a_card_that_stopped_on_its_way_and_then_hides_another_one_is_counted_once(hides):
    """That one is lost from sight almost at the moment when the card has left the place where it stopped."""
    table = Partly()
    table.show(f"{ROUND} 10o@300,400", pictures=15)
    table.show(f"{ROUND} 10o@300,400 Jo@700,200", pictures=6)
    table.show(f"{ROUND} 10o@300,400 Jo@500,300")
    table.covered = lambda place: hides == "all of it" and place.box.x == 300
    table.show(f"{ROUND} Jo@340,400", under="10o@300,400" if hides == "a part of it" else "", pictures=30)
    jacks = {e.card_id for e in table.events if isinstance(e, CardSeen) and e.label == "J"}
    assert len(jacks - {e.card_id for e in table.events if isinstance(e, CardRetracted)}) == 1


@pytest.mark.parametrize("stops_after", [0.3, 0.6])
@pytest.mark.parametrize("under", ["dealer", "player", "both"])
def test_cards_that_a_message_covered_until_they_left_are_no_new_ones_when_they_stop_on_their_way(
    under, stops_after
):
    """ "You win!" lies across some of them, and is gone as soon as the table is cleared."""
    table = Felt()
    mine, dealers = ("Ap@500,400", "9p@520,400"), ("9d@500,100", "5d@540,100", "3d@580,100")
    everything = " ".join((*mine, *dealers))
    table.show(everything, pictures=15)
    covered = [
        card(c)
        for c in (mine if under == "player" else dealers[:2] if under == "dealer" else (*mine, *dealers))
    ]
    table.covered = lambda place: any(c.box == place.box for c in covered)
    table.show(
        " ".join(c for c in everything.split() if card(c).box not in [d.box for d in covered]), pictures=15
    )
    table.covered = lambda place: False
    table.show(on_the_way_off((*mine, *dealers), stops_after), pictures=6)
    table.show(on_the_way_off((*mine, *dealers), 0.95))
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["3", "5", "9", "9", "A"]
    assert rounds(table.events) == 1


@pytest.mark.parametrize("stops_after", [0.3, 0.6])
@pytest.mark.parametrize("unread", ["one", "mine", "all"])
def test_cards_that_could_not_be_read_until_they_left_are_no_new_ones_when_they_stop_on_their_way(
    unread, stops_after
):
    """ "Dealer wins" lay right below their ranks. That covered nothing of them, but they could not be read."""
    table = Partly()
    table.covered = lambda place: False
    mine, dealers = ("Ap@500,400", "9p@520,400"), ("9d@500,100", "5d@540,100", "3d@580,100")
    everything = (*mine, *dealers)
    table.show(" ".join(everything), pictures=15)
    hidden = {"one": dealers[1:2], "mine": mine, "all": everything}[unread]
    table.show(" ".join(c for c in everything if c not in hidden), under=" ".join(hidden), pictures=15)
    table.show(on_the_way_off(everything, stops_after), pictures=6)
    table.show(on_the_way_off(everything, 0.95))
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["3", "5", "9", "9", "A"]
    assert rounds(table.events) == 1


def test_cards_on_their_way_off_the_table_are_told_apart_again_once_their_suits_can_be_seen():
    """At first only one of the dealer's two kings can be read, and not which one it is."""
    table = Felt()
    table.covered = lambda place: False
    cards = ("6hp@500,400", "9sp@520,400", "Ksd@500,100", "Khd@520,100")
    table.show(" ".join(cards), pictures=15)
    table.show(on_the_way_off((*cards[:2], "Kd@520,100"), 0.3))
    table.show(on_the_way_off(cards, 0.45), pictures=8)
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["6", "9", "K", "K"]
    assert rounds(table.events) == 1


@pytest.mark.parametrize("part", [0.4, 0.5, 0.6, 0.7])
def test_equal_cards_on_their_way_off_the_table_are_told_apart_by_their_suits(part):
    """My king comes by where another player's lay, who has one of another suit."""
    table = Felt()
    table.covered = lambda place: False
    kings = ("Khp@500,400", "6hp@520,400", "Khd@500,100", "9sd@520,100", "Kco@200,300", "5co@220,300")
    table.show(" ".join(kings), pictures=15)
    table.show(on_the_way_off(kings, part), pictures=8)
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["5", "6", "9", "K", "K", "K"]
    assert rounds(table.events) == 1


@pytest.mark.parametrize("part", [0.3, 0.5, 0.7, 0.77])  # in the end, mine are as high as the dealer's were
@pytest.mark.parametrize("zone", ["o", "p", "d"])
@pytest.mark.parametrize(
    "more, ten",
    [
        (
            ("6o@700,400", "Qo@720,400", "8o@740,400"),
            "10o@711,400",
        ),  # what shows of a 6 and of a queen under an 8
        (("5p@560,420",), "10o@550,440"),  # a 5 on its side
    ],
)
def test_what_reads_as_a_ten_on_its_way_off_the_table_is_no_new_card(more, ten, zone, part):
    """Even if it lies in the dealer's box for a moment: all the others leave, too, and no hand lay there."""
    table = Felt()
    table.covered = lambda place: False
    table.show(" ".join((*OLD_ROUND, *more)), pictures=15)
    going = on_the_way_off((*OLD_ROUND, *more[2:]), part)
    reads_as = re.sub("^10.", f"10{zone}", on_the_way_off([ten], part))
    table.show(f"{going} {reads_as}", pictures=6)
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == sorted(["10", "6", "9", "K", *(c[0] for c in more)])
    assert rounds(table.events) == 1


@pytest.mark.parametrize("part", [0.3, 0.4, 0.5])
def test_cards_that_leave_upwards_are_no_new_ones_when_one_of_them_reads_as_another(part):
    """They go to the tray above their own places, so each of them still has a hand below it."""
    table, cards = Felt(), ("10p@60,400", "6p@80,400", "9d@60,100", "Kd@80,100", "5p@120,420")
    table.covered = lambda place: False
    table.show(" ".join(cards), pictures=15)
    five = on_the_way_off(cards[4:], part)
    table.show(f"{on_the_way_off(cards[:4], part)} 10{five[1:]}", pictures=6)
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["10", "5", "6", "9", "K"]
    assert rounds(table.events) == 1


@pytest.mark.parametrize(
    "dealt", ["6p@900,400 4p@920,400 Kd@900,100 7d@920,100", "4p@900,400 6p@920,400 Kd@900,100"]
)
def test_a_deal_in_which_each_hand_has_a_card_of_the_old_round_is_counted_after_a_moment(dealt):
    """It might be the old round on its way off the table, with a card that reads as another one."""
    table = Felt()
    table.covered = lambda place: False
    table.show(" ".join(OLD_ROUND), pictures=15)
    table.show(dealt, pictures=18)
    assert rounds(table.events) == 1
    assert sorted(labels(table.events)[len(OLD_ROUND) :]) == sorted(
        c.split("@")[0][:-1] for c in dealt.split()
    )


def test_cards_that_stop_more_than_once_on_their_way_off_the_table_are_no_new_ones():
    table = Felt()
    table.covered = lambda place: False
    table.show(" ".join(OLD_ROUND), pictures=15)
    for part in (0.3, 0.45, 0.6, 0.75, 0.9):
        table.show(on_the_way_off(OLD_ROUND, part), pictures=6)
        table.show("")  # now and then nothing can be read
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["10", "6", "9", "K"]
    assert rounds(table.events) == 1


def test_the_last_card_on_its_way_off_the_table_is_no_new_one_if_it_flies_over_where_another_one_was_seen_last():
    """That one is not under it: it had gone before."""
    table = Felt()
    table.covered = lambda place: False
    table.show(" ".join(OLD_ROUND), pictures=15)
    table.show(on_the_way_off(OLD_ROUND, 0.3), pictures=6)
    table.show(on_the_way_off(OLD_ROUND[3:], 0.6), pictures=6)
    table.covered = lambda place: place.label == "9"
    table.show(on_the_way_off(OLD_ROUND[3:], 0.75), pictures=6)
    table.covered = lambda place: False
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["10", "6", "9", "K"]
    assert rounds(table.events) == 1


def test_a_card_that_reads_otherwise_at_the_edge_of_the_table_is_no_new_one():
    """It was seen on its way there."""
    table = Felt()
    table.covered = lambda place: False
    table.show(" ".join(OLD_ROUND), pictures=15)
    for place in ("Ko@300,60", "Ko@120,30"):
        table.show(f"{' '.join(OLD_ROUND[:2])} {place}")
    table.show(f"{' '.join(OLD_ROUND[:2])} 5o@80,8", pictures=8)
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["10", "6", "9", "K"]
    assert rounds(table.events) == 1


def test_a_bust_hand_that_stops_on_its_way_off_the_table_is_not_counted_again():
    """Another player's, while the round goes on."""
    table = Felt()
    table.covered = lambda place: False
    theirs = ("8o@350,300", "5o@370,300", "Ko@390,300")
    table.show(f"{ROUND} {' '.join(theirs)}", pictures=15)
    for part, pictures in ((0.3, 1), (0.6, 8), (0.9, 1)):
        table.show(f"{ROUND} {on_the_way_off(theirs, part)}", pictures=pictures)
    table.show(ROUND, pictures=15)
    assert sorted(labels(table.events)) == ["10", "5", "6", "8", "9", "K"]
    assert rounds(table.events) == 0


@pytest.mark.parametrize("stops_after", [0.2, 0.3, 0.4])
def test_a_hand_that_stops_half_outside_the_dealers_place_is_not_counted_again(stops_after):
    """What is still inside is known to have moved, and what is outside has turned up where the other players sit."""
    table = Felt()
    table.covered = lambda place: False
    mine, dealers = "10p@500,400 9p@520,400", ("6d@460,100", "7d@540,100", "Ad@620,100", "Qd@700,100")
    table.show(f"{mine} {' '.join(dealers)}", pictures=15)
    halfway = on_the_way_off(dealers, stops_after)
    assert {"o", "d"} == {place.split("@")[0][-1] for place in halfway.split()}
    table.show(f"{mine} {halfway}", pictures=5)
    table.show(f"{mine} {on_the_way_off(dealers, 0.9)}")
    table.show(mine, pictures=3)
    table.show("", pictures=15)
    assert sorted(labels(table.events)) == ["10", "6", "7", "9", "A", "Q"]
    assert rounds(table.events) == 1


def test_a_card_that_lands_on_an_equal_one_is_counted_at_once():
    """It hides the rank of that one, but a part of it still shows, so that one is not on its way off the table."""
    table = Table(still_there=lambda place: True)
    table.covered = lambda place: False
    table.show("Kp@500,400 9d@500,100", pictures=10)
    assert labels(table.show("Kp@515,430 9d@500,100", pictures=4)) == ["K"]


@pytest.mark.parametrize("more", ["", " 7d@500,100"])
def test_a_new_deal_does_not_wait_long_for_cards_that_lay_there_before(more):
    """My first card has the rank of one that was taken away just then. That it may be on its way off the table is
    only thought until another one comes, or for a second."""
    table = Felt()
    table.covered = lambda place: False
    table.show(" ".join(OLD_ROUND), pictures=15)
    new = table.show(f"Kp@500,400{more}", pictures=4 if more else 20)
    assert sorted(labels(new)) == (["7", "K"] if more else ["K"])
    assert rounds(new) == 1


def test_cards_dealt_together_are_all_reported_in_their_zones():
    seen = Table().show("8o@100,300 10p@500,400 6p@520,400 9d@500,100", pictures=3)
    assert {(e.label, e.zone) for e in seen} == {
        ("8", Zone.OTHER),
        ("10", Zone.PLAYER),
        ("6", Zone.PLAYER),
        ("9", Zone.DEALER),
    }
    assert len({e.card_id for e in seen}) == 4


def test_two_cards_of_the_same_rank_side_by_side_are_two_cards():
    assert labels(Table().show("8p@500,400 8p@518,400", pictures=5)) == ["8", "8"]


def test_the_picture_of_a_card_is_passed_on():
    table = Table()
    patches = [object(), object(), object()]
    for patch, confidence in zip(patches, (0.93, 0.99, 0.95), strict=True):
        table.t += 1 / 15
        plain = card("7p@500,400")
        shown = ReadCard(plain.box, "7", confidence, plain.zone, patch=patch, picture=patch, face=plain.face)
        events = table.tracker.update(FrameObservation(table.t, (shown,)))
    assert events[0].patch is patches[1]  # the clearest one
    assert events[0].picture is patches[1]


# --------------------------------------------------------------------------------------------------
# Doubts
# --------------------------------------------------------------------------------------------------


def test_a_doubtful_card_gets_more_time_and_is_then_asked_about():
    table = Table()
    assert table.show("7p@500,400?", pictures=8) == []
    [seen] = table.show("7p@500,400?")
    assert seen.needs_confirmation
    assert seen.label == "7"
    assert [label for label, _ in seen.candidates] == ["7", "Q"]
    assert seen.confidence == pytest.approx(0.6)


def with_rank(text: str, height: int) -> SeenCard:
    """A card whose rank is not as large as the others."""
    seen = card(text)
    return replace(seen, box=Rect(seen.box.x, seen.box.y, 2 * height // 3, height))


@pytest.mark.parametrize("height, asked", [(12, True), (15, False), (20, False), (28, False), (32, True)])
def test_a_card_with_a_rank_of_another_size_is_asked_about(height, asked):
    """It may be a number on a badge, half under another window, or a letter."""
    known = ("10p@500,400", "9d@500,100", "6p@520,400", "5p@540,400")
    table = Table()
    table.show(" ".join(known), pictures=5)
    new = table.look([*map(card, known), with_rank("7p@700,480", height)], pictures=60)
    assert [(e.label, e.needs_confirmation) for e in new] == [("7", asked)], (
        "and the question is not withdrawn"
    )


def test_a_table_that_is_made_larger_asks_for_a_short_time_only():
    table, asked = Table(), []
    for n in range(12):
        lying = [with_rank(f"{m % 7 + 2}p@{100 + 60 * m},400", 20 if m < 4 else 32) for m in range(n + 1)]
        asked += [e.needs_confirmation for e in table.look(lying, 4) if isinstance(e, CardSeen)]
    assert asked[:4] == [False] * 4 and asked[-3:] == [False] * 3


def test_the_question_is_withdrawn_when_the_card_becomes_clear():
    table = Table()
    [seen] = table.show("7p@500,400?", pictures=9)
    assert table.show("7p@500,400", pictures=3) == [CardRelabelled(seen.card_id, "7", pytest.approx(0.98))]
    assert table.show("7p@500,400", pictures=30) == []


def test_a_short_misreading_changes_nothing():
    table = Table()
    table.show(ROUND, pictures=3)
    assert table.show("10p@500,400 8p@520,400 9d@500,100", pictures=6) == []
    assert table.seconds(2, ROUND) == []


def test_a_card_that_is_read_as_something_else_for_long_is_corrected():
    table = Table()
    [seen] = table.show("6p@500,400?", pictures=9)
    events = table.seconds(2, "8p@500,400")
    assert events == [CardRelabelled(seen.card_id, "8", pytest.approx(0.98))]


def test_a_table_that_stands_still_needs_no_more_memory_after_a_while():
    """A covered ten reads as a king from now on, and the round is left standing."""
    table = Table()
    table.show("10p@500,400 6p@520,400 9d@500,100", pictures=20)
    sizes = []
    for _ in range(2):
        table.show("Kp@500,400 6p@520,400 9d@500,100", pictures=300)
        sizes.append(len(pickle.dumps(table.tracker)))
    assert sizes[1] == pytest.approx(sizes[0], rel=0.05)


@pytest.mark.parametrize("sure", ["", "?"])
@pytest.mark.parametrize("longer", [0, 3])
def test_a_new_hand_beside_a_window_does_not_rename_the_old_one(sure, longer):
    """A window comes over the table just as the next round is dealt, or ``longer`` before that. Only the hand of
    another player can be seen beside it."""
    table = Table()
    first, second = "10p@500,400 6p@520,400 9d@500,100", "Ap@500,400 4p@520,400 Kd@500,100"
    theirs, new = f"8o@900,400{sure} 5o@920,400{sure}", "3o@900,400 9o@920,400"
    table.seconds(2, f"{first} {theirs}")
    if not longer:
        table.show(f"{second} {new}", pictures=2)
    table.still_there = table.covered = lambda found: found.box.x < 800
    table.seconds(longer, theirs)
    table.seconds(4, new)
    table.still_there = table.covered = lambda found: False
    table.seconds(2, f"{second} {new}")
    assert not [e for e in table.events if isinstance(e, CardRelabelled)]
    assert sorted(labels(table.events)) == sorted(["10", "6", "9", "8", "5", "A", "4", "K", "3", "9"])
    assert rounds(table.events) == 1


def test_a_doubtful_second_opinion_is_not_believed():
    table = Table()
    table.show("6p@500,400", pictures=3)
    assert table.seconds(3, "8p@500,400?") == []


@pytest.mark.parametrize("sliding", [1, 2, 3])
def test_a_card_that_is_misread_while_the_one_left_of_it_is_counted_is_the_same(sliding):
    """The left one was dealt first, but it was still sliding to make room. Then the mouse pointer came to the right one,
    beside its rank. "Each card lies right of those before it" says nothing about these two."""
    table = Table()
    for n in range(3):
        table.show(f"6p@{428 + 8 * max(0, sliding - n)},371 Qp@512,371")
    table.show("6p@428,371 10p@508,371", pictures=9)
    table.show("6p@428,371 Qp@512,371", pictures=30)
    assert sorted(labels(table.events)) == ["6", "Q"]


def test_a_misreading_before_a_card_is_reported_is_forgotten():
    table = Table()
    table.show("6p@500,400")
    [seen] = table.show("8p@500,400", pictures=3)
    assert seen.label == "8"
    assert not seen.needs_confirmation


# --------------------------------------------------------------------------------------------------
# What the table says itself
# --------------------------------------------------------------------------------------------------


def says(table: Table, total: str, *ranks: str) -> list:
    """The table prints this total beside the hand with these cards."""
    ids = numbers(table.events)
    return table.tracker.compare(HandTotal(tuple(ids[rank] for rank in ranks), total))


def test_a_total_that_fits_settles_a_doubtful_card():
    table = Table()
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    six = numbers(table.events)["6"]
    [settled] = says(table, "16", "10", "6")
    assert (settled.card_id, settled.label, settled.total) == (six, "6", "16")
    assert says(table, "16", "10", "6") == []
    assert table.show("10p@500,400 6p@520,400 9d@500,100", pictures=30) == []  # not once more


def test_a_total_finds_the_card_that_was_misread():
    table = Table()
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)  # it may also be a queen
    [other] = says(table, "20", "10", "6")
    assert (other.card_id, other.label) == (numbers(table.events)["6"], "Q")


@pytest.mark.parametrize("read", ["6p@520,400?", "6p@520,400", "Qp@520,400", "Kp@520,400"])
def test_what_a_total_has_settled_is_not_doubted_any_more_however_the_card_reads(read):
    table = Table()
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    says(table, "20", "10", "6")
    assert table.show(f"10p@500,400 {read} 9d@500,100", pictures=60) == []


def test_a_card_that_was_clear_is_not_doubted_either_when_the_total_has_agreed():
    table = Table()
    table.show("10p@500,400 6p@520,400 9d@500,100", pictures=6)
    assert says(table, "16", "10", "6") == []
    assert table.show("10p@500,400 Qp@520,400 9d@500,100", pictures=60) == []


def test_a_total_that_nothing_explains_changes_no_card():
    table = Table()
    table.show("10p@500,400 6p@520,400 9d@500,100", pictures=6)
    assert says(table, "18", "10", "6") == []
    assert says(table, "300", "10", "6") == []  # no total at all


def test_what_a_total_says_about_a_hand_that_has_another_card_by_now():
    table = Table()
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    table.show("10p@500,400 6p@520,400? 2p@540,400 9d@500,100", pictures=6)
    assert says(table, "16", "10", "6") == []
    assert [e.label for e in says(table, "18", "10", "6", "2")] == ["6"]


def test_a_later_total_knows_better_than_the_one_before():
    table = Table()
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    assert [e.label for e in says(table, "20", "10", "6")] == ["Q"]  # the number was misread itself
    assert [e.label for e in says(table, "16", "10", "6")] == ["6"]


def test_a_card_that_has_made_a_total_is_not_changed_by_the_next_one():
    """10 and 6 made 16. Then a 4 was missed and a 2 came, so the table says 22. That makes no queen of the 6."""
    table = Table()
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    assert [e.label for e in says(table, "16", "10", "6")] == ["6"]
    assert says(table, "20", "10", "6") == []
    table.show("10p@500,400 6p@520,400? 2p@560,400 9d@500,100", pictures=6)
    assert says(table, "22", "10", "6", "2") == []


def test_no_card_is_changed_while_nobody_knows_why_the_total_before_did_not_fit():
    """The table said 14 beside the 10, so a 4 had been missed. Then a 6 comes, and with the 4 it makes 20."""
    table = Table()
    table.show("10p@500,400 9d@500,100", pictures=12)
    assert says(table, "14", "10") == []
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    assert says(table, "20", "10", "6") == []  # although the 6 may be a queen
    table.tracker.settle(numbers(table.events)["6"], "6")  # until the user has looked at the cards
    table.show("10p@500,400 6p@520,400? 2p@540,400? 9d@500,100", pictures=12)
    [other] = says(table, "26", "10", "6", "2")
    assert other.label == "Q"


def test_a_total_that_fits_counts_whatever_the_one_before_was():
    table = Table()
    table.show("10p@500,400 9d@500,100", pictures=12)
    assert says(table, "14", "10") == []
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    assert [e.label for e in says(table, "16", "10", "6")] == ["6"]  # no longer in doubt


def test_a_pair_is_a_pair_whatever_one_of_its_cards_reads_as():
    table = Table()
    table.show("6p@500,400? Qp@520,400 9d@500,100", pictures=12)
    first, second = numbers(table.events)["6"], numbers(table.events)["Q"]
    says(table, "20", "6", "Q")
    events = table.show("6p@300,400? Qp@620,400 9d@500,100", pictures=12)
    assert [type(e) for e in events] == [HandsLayout]
    assert set(events[0].hands) == {(first,), (second,)}


def test_what_the_user_says_about_a_card_counts_like_a_total():
    table = Table()
    table.show("10p@500,400 6p@520,400 9d@500,100", pictures=6)
    table.tracker.settle(numbers(table.events)["6"], "8")
    assert table.show("10p@500,400 6p@520,400 9d@500,100", pictures=30) == []
    assert table.show("10p@500,400 8p@520,400 9d@500,100", pictures=30) == []
    assert says(table, "18", "10", "6") == []
    table.tracker.settle(12345, "8")  # a card that has left the table


def test_what_the_user_says_is_no_card_does_not_belong_to_the_hand():
    table = Table()
    table.show("10p@500,400 6p@520,400? 9d@500,100", pictures=12)
    ids = numbers(table.events)
    table.tracker.settle(ids["6"], None)
    assert {hand.cards for hand in table.tracker.hands} == {(ids["10"],), (ids["9"],)}
    assert says(table, "10", "10") == []
    table.tracker.settle(ids["10"], None)
    assert {hand.cards for hand in table.tracker.hands} == {(ids["9"],)}


def test_where_a_hand_has_its_ranks_and_where_they_are_upside_down():
    """A card is 80 by 112, and its rank 4 inside. The 10 is covered by the 6, but it goes on below it."""
    table = Table()
    table.seconds(1, "10p@500,400 6p@520,400")
    [hand] = table.tracker.hands
    assert set(hand.ranks) == {
        Rect(500, 400, 14, 20), Rect(558, 484, 14, 20), Rect(520, 400, 14, 20), Rect(578, 484, 14, 20)
    }  # fmt: skip


def test_hands_that_lie_still_and_since_when():
    table = Table()
    table.show(ROUND, pictures=6)
    ids = numbers(table.events)
    begun = 100 + 1 / 15
    mine, dealers = sorted(table.tracker.hands, key=lambda h: h.zone is Zone.DEALER)
    assert (mine.cards, dealers.cards) == ((ids["10"], ids["6"]), (ids["9"],))
    assert mine.since == dealers.since == pytest.approx(begun)
    assert mine.place == Rect(496, 396, 100, 112)
    table.show("10p@470,400 6p@490,400 9d@500,100")  # it makes room
    moved = table.t
    mine, dealers = sorted(table.tracker.hands, key=lambda h: h.zone is Zone.DEALER)
    assert mine.since == moved and dealers.since == pytest.approx(begun)
    table.show("10p@470,400 9d@500,100")
    assert [hand.cards for hand in table.tracker.hands] == [(ids["9"],)]  # a card is covered


def closed_up() -> Table:
    """Another player has taken a fifth card. To make room, the others were pushed under it, so that the ranks of three
    of them can no longer be read."""
    table = Table()
    four = "4o@200,300 3o@233,300 10o@266,300 2o@299,300"
    table.show(f"{ROUND} {four}", pictures=10)
    for place in ("700,100", "500,200", "330,285"):
        table.show(f"{ROUND} {four} 9o@{place}")
    table.show(f"{ROUND} 4o@200,300 9o@299,300", pictures=10)
    return table


def test_a_hand_whose_cards_were_pushed_under_the_newest_one_lies_there_as_a_whole():
    table = closed_up()
    ids = numbers(table.events)
    [hand] = [h for h in table.tracker.hands if h.zone is Zone.OTHER]
    assert hand.cards == tuple(ids[rank] for rank in ("4", "3", "10", "2", "9"))
    assert hand.values == (4, 3, 10, 2, 9)
    assert hand.place.x <= 200 and hand.place.right >= 299 + 70


@pytest.mark.parametrize(
    "stays", ["4o@200,300 3o@233,300 9o@299,300", "4o@200,300 9o@299,300", "9o@299,300", "4o@200,300"]
)
def test_but_not_one_that_is_being_taken_away(stays):
    table = Table()
    table.show(f"{ROUND} 4o@200,300 3o@233,300 10o@266,300 9o@299,300", pictures=30)
    assert {h.zone for h in table.tracker.hands} == set(Zone)
    table.show(f"{ROUND} {stays}", pictures=5)
    assert {h.zone for h in table.tracker.hands} == {Zone.PLAYER, Zone.DEALER}


def test_nor_one_whose_newest_card_has_gone():
    table = closed_up()
    table.show(f"{ROUND} 4o@200,300", pictures=5)
    assert {h.zone for h in table.tracker.hands} == {Zone.PLAYER, Zone.DEALER}


def test_what_lies_under_a_window_is_no_whole_hand():
    table = closed_up()
    table.covered = lambda card: card.label == "3"
    table.show(f"{ROUND} 4o@200,300 9o@299,300", pictures=3)
    assert {h.zone for h in table.tracker.hands} == {Zone.PLAYER, Zone.DEALER}


THREE = "4o@200,300 3o@233,300 5o@266,300"


def glimpse(*seen: str) -> Table:
    """A slow computer sees a card of another player only once, before the next one lies on it, which is a 6. By then
    nothing but the first and the last card of that hand can be read."""
    table = Table()
    table.show(f"{ROUND} {THREE}", pictures=10)
    for card in seen:
        table.show(f"{ROUND} {THREE} {card}")
    table.show(f"{ROUND} 4o@200,300 6o@299,300", pictures=10)
    return table


def others(table: Table) -> list[tuple[int, ...]]:
    return [hand.values for hand in table.tracker.hands if hand.zone is Zone.OTHER]


def others_hand(table: Table):
    [hand] = [hand for hand in table.tracker.hands if hand.zone is Zone.OTHER]
    return hand


@pytest.mark.parametrize(
    "seen, total, more",
    [
        (("2o@299,300",), "20", "2"),
        (("8o@299,300", "Ko@299,300"), "28", "K"),  # not both of them
        (("8o@299,300", "2o@299,300"), "28", "82"),
        (("Ao@299,300",), "19", "A"),
        ((), "20", ""),
        (("2o@299,300",), "18", ""),  # the table has not seen it
        (("2o@299,300",), "21", ""),  # there must have been another one
        (("2o@299,300?",), "20", ""),  # it was not clear
        (("2o@900,300",), "20", ""),  # that is the hand of somebody else
        (("2o@299,100",), "20", ""),
    ],
)
def test_a_card_that_was_seen_for_a_moment_counts_if_the_total_says_so(seen, total, more):
    table = glimpse(*seen)
    assert others(table) == [(4, 3, 5, 6)]
    events = table.tracker.compare(HandTotal(others_hand(table).cards, total))
    assert labels(events) == list(more)
    assert all(e.zone is Zone.OTHER and not e.needs_confirmation for e in events if isinstance(e, CardSeen))
    worth = [10 if label == "K" else 1 if label == "A" else int(label) for label in more]
    assert others(table) == [(4, 3, 5, *worth, 6)]
    # From now on it is a card like any other.
    assert labels(table.show(f"{ROUND} 4o@200,300 6o@299,300", pictures=30)) == []
    assert table.tracker.compare(HandTotal(others_hand(table).cards, total)) == []
    assert rounds(table.seconds(3)) == 1


def test_such_a_card_of_the_last_round_is_forgotten():
    table = glimpse("2o@299,300")
    table.seconds(3)
    dealt = "9p@500,400 7p@520,400 8d@500,100 7o@200,300"
    table.show(f"{dealt} 3o@233,300 4o@266,300", pictures=10)
    table.show(f"{dealt} 5o@299,300", pictures=10)
    assert others(table) == [(7, 3, 4, 5)] and rounds(table.events) == 1
    assert table.tracker.compare(HandTotal(others_hand(table).cards, "21")) == []


@pytest.mark.parametrize("seen, hands", [("2o@299,300", [(4, 3, 5, 6)]), ("", []), ("2o@900,300", [])])
def test_a_hand_is_whole_if_its_cards_went_under_one_that_was_seen_for_a_moment(seen, hands):
    table = Table()
    table.show(f"{ROUND} {THREE}", pictures=10)
    table.show(f"{ROUND} 4o@200,300 {seen}")
    table.show(f"{ROUND} 4o@200,300", pictures=25)
    table.show(f"{ROUND} 4o@200,300 6o@299,300", pictures=10)
    assert others(table) == hands


@pytest.mark.parametrize("pictures", [1, 2, 4, 10])
def test_what_was_counted_a_moment_later_is_not_missing(pictures):
    table = Table()
    table.show(f"{ROUND} {THREE}", pictures=10)
    table.show(f"{ROUND} {THREE} 2o@360,290")  # on its way
    table.show(f"{ROUND} {THREE}", pictures=pictures)
    table.show(f"{ROUND} {THREE} 2o@299,300", pictures=10)
    assert others(table) == [(4, 3, 5, 2)]
    assert table.tracker.compare(HandTotal(others_hand(table).cards, "16")) == []


@pytest.mark.parametrize("seen", ["2o@360,290", "2o@299,300", "2o@310,296"])
def test_a_card_that_was_counted_because_of_the_total_is_not_counted_again(seen):
    """It landed under a window of somebody else, which goes away later."""
    table = Table()
    table.show(f"{ROUND} {THREE}", pictures=10)
    table.show(f"{ROUND} {THREE} {seen}")
    table.show(f"{ROUND} {THREE}", pictures=20)
    assert labels(table.tracker.compare(HandTotal(others_hand(table).cards, "14"))) == ["2"]
    table.show(f"{ROUND} {THREE} 2o@299,300", pictures=30)
    assert len(table.events) == 6  # the cards that were there from the beginning


# --------------------------------------------------------------------------------------------------
# Things in the way
# --------------------------------------------------------------------------------------------------


def test_a_covered_card_is_not_counted_again():
    table = Table()
    table.show(ROUND, pictures=3)
    for pictures in (1, 2, 5, 30, 150):
        table.show("10p@500,400 9d@500,100", pictures=pictures)
        table.show(ROUND, pictures=5)
    assert len(table.events) == 3


def test_a_covered_hand_is_not_counted_again():
    table = Table()
    table.show(ROUND, pictures=3)
    table.seconds(3, "9d@500,100")
    table.show("10p@500,400 9d@500,100")  # it is uncovered bit by bit
    table.seconds(1, ROUND)
    assert len(table.events) == 3


def test_a_table_that_was_covered_for_long_keeps_the_count_right():
    table = Table()
    table.show(ROUND, pictures=3)
    table.seconds(3)
    table.seconds(1, ROUND)
    counted = {e.card_id: e.label for e in table.events if isinstance(e, CardSeen)}
    for event in table.events:
        if isinstance(event, CardRetracted):
            del counted[event.card_id]
    assert sorted(counted.values()) == ["10", "6", "9"]
    latest = max(counted)
    mine = next(
        e for e in table.events if isinstance(e, CardSeen) and e.card_id in counted and e.label == "6"
    )
    assert mine.joins in counted
    assert latest == max(e.card_id for e in table.events if isinstance(e, CardSeen))


def test_cards_keep_their_numbers_when_a_table_was_covered_for_long():
    table = Table()
    card = numbers(table.show(ROUND, pictures=5))
    assert [type(e) for e in table.seconds(3)] == [NewRound]
    assert table.seconds(1, ROUND) == [RoundGoesOn(tuple(sorted(card.values())))]
    assert table.tracker.places.keys() == set(card.values())
    [hit] = table.show(f"{ROUND} 5p@540,400", pictures=5)
    assert hit.joins == card["6"]


CARDS = ("10hp@500,400", "6sp@520,400", "9cd@500,100")


def one_by_one(table: Table, cards: Sequence[str], pictures: int = 6) -> list:
    """What covered the table for long goes away bit by bit. So the first cards look like those of a new round."""
    assert [type(e) for e in table.seconds(3)] == [NewRound]
    events = []
    for n in range(1, len(cards) + 1):
        events += table.show(" ".join(cards[:n]), pictures=pictures)
    return events


def test_cards_that_were_counted_twice_keep_their_first_numbers():
    table = Table()
    first = numbers(table.show(" ".join(CARDS), pictures=5))
    events = one_by_one(table, CARDS)
    second = numbers(events)
    [back] = [e for e in events if isinstance(e, RoundGoesOn)]
    assert back.cards == tuple(sorted(first.values()))
    assert dict(back.twice) == {second[label]: first[label] for label in first}
    assert events[events.index(back) + 1 :] == [CardRetracted(again) for again, _ in back.twice]
    assert table.tracker.places.keys() == set(first.values())
    [hit] = table.show(f"{' '.join(CARDS)} 5hp@540,400", pictures=5)
    assert hit.joins == first["6"]


def test_a_card_that_was_dealt_behind_the_cover_joins_the_others():
    table = Table()
    first = numbers(table.show(" ".join(CARDS), pictures=5))
    events = one_by_one(table, (*CARDS[:2], "4cp@540,400", CARDS[2]))
    assert count(table.events) == ["10", "4", "6", "9"]
    assert table.tracker.places.keys() == {*first.values(), numbers(events)["4"]}
    [hit] = table.show(f"{' '.join(CARDS)} 4cp@540,400 2hp@560,400", pictures=6)
    assert hit.joins == numbers(events)["4"]


def test_split_hands_are_still_two_when_their_cards_come_to_light_one_after_the_other():
    table = Table()
    table.show("8sp@460,400 8hp@505,400 9cd@500,100", pictures=6)
    table.show("8sp@300,400 8hp@620,400 9cd@500,100", pictures=6)
    hands = ("8sp@300,400", "3cp@345,400", "8hp@620,400", "10dp@665,400", "9cd@500,100")
    dealt = numbers(table.show(" ".join(hands), pictures=6))
    one_by_one(table, hands)
    assert count(table.events) == ["10", "3", "8", "8", "9"]
    events = table.show(" ".join((*hands, "2hp@390,400")), pictures=8)
    assert [(e.label, e.joins) for e in events] == [("2", dealt["3"])]


@pytest.mark.parametrize("seen_between", [1, 2])
def test_a_window_that_comes_back_before_it_has_gone_altogether(seen_between):
    """The cards that came to light in between seemed to be a round of their own."""
    table = Table()
    first = numbers(table.show(" ".join(CARDS), pictures=5))
    table.seconds(3)
    table.show(" ".join(CARDS[:seen_between]), pictures=8)
    table.seconds(3)
    assert count(table.events) == ["10", "6", "9"]
    table.seconds(1, " ".join(CARDS))
    assert count(table.events) == ["10", "6", "9"]
    assert table.tracker.places.keys() == set(first.values())


def test_a_window_that_covers_first_one_half_of_the_table_and_then_the_other():
    """The other player's cards were counted a second time, too, but they are covered when the rest is there again."""
    table = Table()
    mine, others = " ".join(CARDS), "7so@60,300 8so@80,300"
    first = numbers(table.show(f"{mine} {others}", pictures=5))
    table.show(mine, pictures=10)
    table.seconds(3, others)
    table.seconds(2, mine)
    table.seconds(1, f"{mine} {others}")
    assert count(table.events) == ["10", "6", "7", "8", "9"]
    assert table.tracker.places.keys() == set(first.values())


def test_a_round_that_was_covered_while_it_was_dealt_is_not_the_last_one():
    """Its first card looks like one of the last round, but the second one does not."""
    table = Table()
    table.show(" ".join(CARDS), pictures=5)
    table.seconds(3)
    table.show("10hp@500,400 Kcd@500,100", pictures=8)
    table.seconds(3)
    assert count(table.events) == ["10", "10", "6", "9", "K"]
    assert rounds(table.events) == 2


def test_the_cards_of_another_player_may_come_to_light_last():
    table = Table()
    others = "8ho@100,300 4so@120,300"
    dealt = numbers(table.show(f"{others} {' '.join(CARDS)}", pictures=5))
    one_by_one(table, CARDS)
    assert table.seconds(2, f"{others} {' '.join(CARDS)}") == []
    assert count(table.events) == ["10", "4", "6", "8", "9"]
    assert table.tracker.places.keys() == set(dealt.values())


@pytest.mark.parametrize("seconds", [1, 5, 60])
def test_a_table_under_another_window_is_not_a_cleared_one(seconds):
    """Something else lies where the cards were, so they may still be there. They come to light one by one."""
    table = Table()
    table.show(ROUND, pictures=3)
    table.covered = lambda card: True
    table.seconds(seconds)
    table.show("9d@500,100", pictures=5)
    table.show("9d@500,100 6p@520,400", pictures=5)
    table.covered = lambda card: False
    table.seconds(1, ROUND)
    assert sorted(labels(table.events)) == ["10", "6", "9"]
    assert rounds(table.events) == 0


def under(place: Rect):
    """Another window lies there."""
    return lambda c: (
        c.face.x < place.right
        and place.x < c.face.right
        and c.face.y < place.bottom
        and place.y < c.face.bottom
    )


def test_others_get_cards_while_mine_are_under_a_window():
    """Such as our own settings. The new cards seemed to be a new deal, and then mine came to light once more."""
    table = Table()
    table.show(ROUND, pictures=5)
    table.covered = under(Rect(450, 50, 200, 500))
    table.seconds(1)
    others = "8o@100,300 4o@120,300"
    assert labels(table.seconds(2, others)) == ["8", "4"]
    assert table.seconds(2, f"{others} Ko@140,300 3o@900,300") != []
    table.covered = under(Rect(0, 0, 0, 0))
    assert table.seconds(2, f"{ROUND} {others} Ko@140,300 3o@900,300") == []
    assert rounds(table.events) == 0


def test_a_window_is_dragged_off_the_table():
    """The cards come to light one after the other, from the end of my hand on."""
    table = Table()
    hand = [f"{label}p@{500 + 90 * n},400" for n, label in enumerate(("2", "6", "3", "K"))]
    whole = " ".join(["8d@500,100", *hand])
    for n in range(2, 5):
        table.show(" ".join(["8d@500,100", *hand[:n]]), pictures=5)
    table.covered = under(Rect(300, 0, 900, 700))
    table.seconds(3)
    for n in range(3, 0, -1):
        table.covered = under(Rect(300, 0, 200 + 90 * n - 10, 700))
        assert table.show(" ".join(hand[n:]), pictures=6) == []
    table.covered = under(Rect(0, 0, 0, 0))
    assert table.seconds(2, whole) == []


def test_my_hand_makes_room_for_a_card_while_all_but_its_end_is_under_a_window():
    table = Table()
    table.show("2p@400,400 6p@510,400 8d@450,100", pictures=5)
    table.show("2p@345,400 6p@455,400 3p@565,400 8d@450,100", pictures=5)
    table.covered = under(Rect(200, 0, 330, 700))
    table.seconds(1, "3p@565,400")
    assert labels(table.seconds(1, "3p@510,400 9p@620,400")) == ["9"]
    table.covered = under(Rect(0, 0, 0, 0))
    assert table.seconds(2, "2p@290,400 6p@400,400 3p@510,400 9p@620,400 8d@450,100") == []
    assert rounds(table.events) == 0


def count(events) -> list[str]:
    """What is counted in the end."""
    cards = {}
    for event in events:
        if isinstance(event, CardSeen):
            cards[event.card_id] = event.label
        elif isinstance(event, CardRetracted):
            del cards[event.card_id]
    return sorted(cards.values())


@pytest.mark.parametrize("since", [0, 1])
def test_a_whole_round_that_turns_up_once_more_is_the_same_one(since):
    """Nobody noticed that something lay on my hand and the dealer's, so others seemed to get the first cards of a new
    round. The cards of mine and the dealer's come to light at once or one after the other."""
    table = Table()
    mine = "10hp@500,400 6sp@520,400 9cd@500,100"
    others = "8ho@100,300 4so@120,300"
    table.show(mine, pictures=5)
    table.seconds(4, others)
    for n in range(1, 4) if since else ():
        table.show(f"{others} {' '.join(mine.split()[:n])}", pictures=5)
    table.seconds(2, f"{others} {mine}")
    assert count(table.events) == sorted(["10", "6", "9", "8", "4"])
    assert table.seconds(2, f"{others} {mine} 5hp@540,400")[0].label == "5"


def test_two_cards_seen_at_the_same_time_are_not_one_that_has_moved():
    """The mouse pointer on my king makes it read as a ten. Then our own window covers the ten beside it, which did not
    move to the king's place."""
    table = Table()
    table.show("Kp@400,400 10p@430,412 9d@500,100", pictures=5)
    table.seconds(0.5, "10p@400,400 10p@430,412 9d@500,100")
    table.covered = under(Rect(428, 380, 100, 80))
    table.seconds(2, "10p@400,400 9d@500,100")
    table.covered = under(Rect(0, 0, 0, 0))
    table.seconds(2, "10p@400,400 10p@430,412 9d@500,100")
    assert len(count(table.events)) == 3


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("10hp@500,400 6sp@520,400", "10hp@500,400 6hp@520,400"),
        ("6hp@500,400 6sp@520,400", "6cp@500,400 6sp@520,400"),
    ],
)
def test_the_next_deal_with_the_same_ranks_is_another_round(before, after):
    """All of them at the same places. But one has another suit, so these are not the same cards."""
    table = Table()
    table.show(f"{before} 9cd@500,100", pictures=5)
    table.seconds(2)
    table.seconds(1, after.split()[0])
    table.seconds(2, f"{after} 9cd@500,100")
    assert count(table.events) == sorted([*"6699", *(["10", "10"] if "10" in before else "66")])


def test_the_next_deal_brings_all_ranks_of_the_last_one_and_another():
    """An 8 lies where one lay. It is a red one, and that the black one lies there, too, does not make it the old one."""
    table = Table()
    table.show("8cp@500,400 6sp@520,400 9cd@500,100 7sd@520,100", pictures=5)
    table.seconds(2)
    deal = ["8dp@500,400", "9cd@500,100", "6sp@520,400", "8cp@540,400", "7sd@520,100"]
    for n in range(1, len(deal) + 1):
        table.show(" ".join(deal[:n]), pictures=8)
    assert count(table.events) == sorted("8697" + "89687")


@pytest.mark.parametrize("upcard", ["10h", "10s", "4s"])
def test_old_cards_that_come_to_light_once_more_before_the_next_deal(upcard):
    """A banner covered the table until one of my two had been taken away. The next deal begins with cards of the same
    ranks at their places, but those are not the cards that came to light."""
    table = Table()
    table.show("8dp@490,400 10hp@510,400 10cd@490,80 8hd@510,80", pictures=20)
    table.show(pictures=15)
    table.show("8dp@500,400 10cd@490,80 8hd@510,80", pictures=6)
    table.show("10cd@490,80 8hd@510,80", pictures=6)
    table.show("10cd@500,80", pictures=6)
    table.show(pictures=8)
    table.show("8dp@500,400", pictures=12)
    table.show(f"8dp@500,400 {upcard}d@500,80", pictures=16)
    table.show(f"8dp@490,400 8cp@510,400 {upcard}d@500,80", pictures=20)
    assert count(table.events) == sorted(["8", "10", "10", "8", "8", upcard[:-1], "8"])


def test_the_round_is_over_when_nothing_lies_there_any_more():
    table = Table()
    table.show(ROUND, pictures=3)
    table.covered = lambda card: True
    table.seconds(5)
    assert rounds(table.events) == 0
    table.covered = lambda card: False
    table.seconds(2)
    assert rounds(table.events) == 1


def test_a_card_dealt_while_an_equal_one_is_covered_is_new():
    table = Table()
    table.show("8p@500,400 5p@520,400 9d@500,100", pictures=3)
    table.show("5p@520,400 9d@500,100", pictures=5)
    assert labels(table.show("5p@520,400 8p@540,400 9d@500,100", pictures=5)) == ["8"]
    assert table.seconds(1, "8p@500,400 5p@520,400 8p@540,400 9d@500,100") == []


def test_what_can_still_be_seen_of_a_hidden_card_decides():
    """The first 8 is half covered: it cannot be read, but it is still there."""
    table = Table(still_there=lambda c: c.box.x == 500)
    table.show("8p@500,400 9d@500,100", pictures=3)
    table.show("9d@500,100", pictures=5)
    assert labels(table.show("8p@516,400 9d@500,100", pictures=5)) == ["8"]


def test_the_last_card_of_a_covered_hand_comes_back_first():
    """A message covers my hand after the dealer has drawn, then a shorter one, beside which one card can be seen.
    Until the next deal I get no card, so it is none of a new round."""
    table = Table(still_there=lambda card: card.label not in ("Q", "2"))
    dealers = "9d@52,184 7d@136,184 4d@220,184"
    table.show(f"Qp@566,294 2p@646,294 5p@724,294 {dealers}", pictures=8)
    table.show(dealers, pictures=13)
    assert table.show(f"5p@724,294 {dealers}", pictures=20) == []
    assert table.show(f"Qp@566,294 2p@646,294 5p@724,294 {dealers}", pictures=20) == []


def test_something_that_was_no_card_is_taken_back():
    table = Table(still_there=lambda c: False)
    table.show(ROUND, pictures=3)
    [ghost] = table.show(ROUND + " Ao@900,300", pictures=4)
    assert table.seconds(4, ROUND) == [CardRetracted(ghost.card_id)]


def test_a_lone_card_that_is_taken_away_with_others_was_a_card():
    """Another player draws an 8, which is laid far below the others, and the hand is over and cleared at once."""
    table = Table(still_there=lambda c: False)
    hand = "Qo@719,57 2o@785,57 4o@846,57"
    table.show(f"{ROUND} {hand}", pictures=8)
    assert labels(table.show(f"{ROUND} {hand} 8o@722,190", pictures=8)) == ["8"]
    assert table.seconds(4, ROUND) == []


# --------------------------------------------------------------------------------------------------
# Hands that move
# --------------------------------------------------------------------------------------------------


def test_only_the_new_card_counts_when_the_hand_is_centred_again():
    table = Table()
    table.show(ROUND, pictures=3)
    for x in (498, 494, 490):
        assert table.show(f"10p@{x},400 6p@{x + 20},400 9d@500,100 5p@{2 * x - 200},300") == []
    six = next(e for e in table.events if e.label == "6")
    [seen] = table.show("10p@490,400 6p@510,400 5p@530,400 9d@500,100", pictures=5)
    assert (seen.label, seen.joins) == ("5", six.card_id)


def test_a_hand_that_jumps_aside_is_the_same_hand():
    table = Table()
    table.show(ROUND, pictures=3)
    [seen] = table.show("10p@460,400 6p@480,400 5p@500,400 9d@500,100", pictures=5)
    assert seen.label == "5"


def test_a_lone_card_that_makes_room_is_the_same_card():
    table = Table()
    table.show("8p@500,400", pictures=3)
    assert labels(table.show("8p@450,400 3p@540,400", pictures=6)) == ["3"]


def test_equal_cards_in_a_narrow_hand_that_moves_by_half_a_card():
    """The second jack comes to lie where the first one was."""
    table = Table()
    table.show("10p@500,400 Jd@500,100 Jd@518,100 3d@536,100", pictures=4)
    assert labels(table.show("10p@500,400 Jd@491,100 Jd@509,100 3d@527,100 8d@545,100", pictures=5)) == ["8"]


def test_equal_cards_with_large_ranks_that_move_by_half_a_step():
    """The third 2 comes to lie as far to the right of the second one's place as the first one moves to the left. The
    pair was not split for that."""
    table = Table()

    def hand(*places: int) -> list[SeenCard]:
        return [
            SeenCard(
                Rect(x, 410, 27, 49), "2", 0.99, Zone.PLAYER, (("2", 0.99),), face=Rect(x - 6, 400, 93, 133)
            )
            for x in places
        ]

    assert labels(table.look(hand(487, 536), 14)) == ["2", "2"]
    [event] = table.look(hand(463, 511, 560), 6)
    assert event.label == "2"


@pytest.mark.parametrize("pictures", range(3, 16))
def test_a_card_that_made_room_is_misread_in_a_single_picture(pictures):
    """It takes a while until it is clear that my king has moved and is not a third card. Whenever the slip comes,
    there is only one king."""
    table = Table()
    table.show("Kp@825,447 9d@500,100", pictures=8)
    table.show("Kp@808,444 Qp@840,452 9d@500,100")
    table.show("Kp@800,440 Qp@840,452 9d@500,100", pictures=pictures)
    table.show("6p@800,440 Qp@840,452 9d@500,100")
    table.show("Kp@800,440 Qp@840,452 9d@500,100", pictures=30)
    assert labels(table.events) == ["K", "9", "Q"]


@pytest.mark.parametrize("pictures", [1, 2, 3, 5])
def test_a_lone_card_that_makes_room_when_the_new_one_already_lies_there(pictures):
    table = Table()
    table.show("8p@500,400", pictures=3)
    table.show("8p@498,400 3p@540,400", pictures=pictures)
    table.show("8p@465,400 3p@540,400", pictures=30)
    assert labels(table.events) == ["8", "3"]


def test_the_upcard_makes_room_for_the_hole_card():
    table = Table()
    table.show("10p@500,400 9d@500,100 6p@520,400", pictures=3)
    assert table.show("10p@500,400 9d@545,100 6p@520,400", pictures=30) == []
    assert labels(table.show("10p@500,400 Kd@455,100 9d@545,100 6p@520,400", pictures=3)) == ["K"]


def test_a_hand_that_moves_while_one_of_its_cards_is_covered():
    table = Table()
    table.show("10p@500,400 6p@520,400 2p@540,400 9d@500,100", pictures=3)
    table.show("10p@500,400 2p@540,400 9d@500,100", pictures=3)
    table.show("10p@490,400 2p@530,400 3p@550,400 9d@500,100", pictures=4)
    assert table.show("10p@490,400 6p@510,400 2p@530,400 3p@550,400 9d@500,100", pictures=20) == []


def test_an_equal_card_flies_past_while_the_hand_is_laid_out_anew():
    """My three cards move up, to make room for a second row. The 7 that begins it covers the 7 of the first row
    for one picture, and is taken for it."""
    table = Table()
    hand = "5p@725,385 4p@793,385 7p@862,385"
    assert labels(table.show(f"{hand} 7d@222,183", pictures=5)) == ["5", "7", "4", "7"]
    table.show("5p@725,362 4p@793,361 7p@863,362 7d@222,183")
    table.show("5p@725,347 4p@793,347 7p@823,315 7d@222,183")
    table.show("5p@725,343 4p@794,343 7p@862,342 7p@767,380 7d@222,183")
    table.show("5p@725,342 4p@793,342 7p@862,342 7p@737,413 7d@222,183")
    table.show("5p@725,342 4p@793,342 7p@862,342 7p@726,426 7d@222,183")
    table.show("5p@725,342 4p@793,342 7p@862,342 7p@725,428 7d@222,183", pictures=60)
    assert labels(table.events[4:]) == ["7"]
    assert rounds(table.events) == 0


def test_a_card_moves_to_the_other_row_of_another_players_hand():
    """With a seventh card, two rows of three become one of four and one of three. So the first card of the second
    row goes to the end of the first one, and it is no new card."""
    table = Table()
    table.show("Ao@72,456 Ao@132,456 4o@192,456 Ao@72,511 6o@133,511 3o@193,511 9d@500,100", pictures=5)
    table.show("Ao@61,456 Ao@121,456 4o@182,456 Ao@124,492 6o@101,511 3o@161,511 9d@500,100")
    table.show("Ao@43,456 Ao@103,456 4o@164,456 Ao@213,459 6o@48,511 3o@108,511 9d@500,100")
    after = "Ao@42,456 Ao@102,456 4o@162,456 Ao@222,456 6o@43,511 3o@103,511 9d@500,100"
    assert labels(table.show(after, pictures=5)) == []
    assert labels(table.show(f"{after} 9o@163,511", pictures=5)) == ["9"]


def test_another_player_gets_five_cards_at_once():
    """The first one moves farther than to the next seat then. But the row reaches from there to where it was."""
    table = Table()
    table.look(hand_of(["4", "3"], 300, WIDTH, 0.5 * WIDTH, Zone.OTHER), 5)
    events = table.look(hand_of(["4", "3", "3", "2", "2", "2", "4"], 300, WIDTH, 0.5 * WIDTH, Zone.OTHER), 5)
    assert sorted(labels(events)) == ["2", "2", "2", "3", "4"]


def test_the_ranks_of_that_row_are_not_equally_wide():
    """So their middles are not equally far apart."""
    table = Table()
    wide = {"A": 15, "3": 10, "5": 9}

    def row(ranks: str, left: float) -> list[SeenCard]:
        cards = []
        for n, label in enumerate(ranks):
            x = round(left + 24.5 * n)
            rank, face = Rect(x, 356, wide[label], 12), Rect(x - 4, 352, 49, 68)
            cards.append(SeenCard(rank, label, 0.99, Zone.OTHER, ((label, 0.99),), face=face))
        return cards

    table.look(row("A3", 940), 5)
    assert sorted(labels(table.look(row("A3AAA55", 879), 5))) == ["5", "5", "A", "A", "A"]


def test_the_next_player_gets_the_same_ranks_as_the_one_who_is_gone():
    """There is a wider space between two seats, so the first hand has not moved over there."""
    table = Table()
    table.show("7o@100,300 8o@128,300 5o@300,300 6o@328,300", pictures=5)
    events = table.show("5o@300,300 6o@328,300 7o@356,300 8o@384,300", pictures=5)
    assert sorted(labels(events)) == ["7", "8"]


def test_an_equal_card_moves_past_while_another_players_hand_is_laid_out_anew():
    """The first ace of the second row goes to the first row. On its way it covers the other one."""
    table = Table()
    hand = ["9d@500,100", "3o@70,447", "Ao@133,447", "3o@199,447", "Ao@69,518", "4o@134,518", "Ao@198,518"]
    for dealt in range(1, 8):
        table.show(" ".join(hand[:dealt]), pictures=5)
    table.show("3o@55,447 Ao@116,447 3o@180,447 Ao@157,477 4o@82,518 9o@165,518 9d@500,100")
    table.show("3o@44,447 Ao@104,447 3o@166,447 Ao@218,449 4o@46,518 Ao@106,518 9o@165,518 9d@500,100")
    after = "3o@43,447 Ao@103,447 3o@165,447 Ao@224,447 4o@43,518 Ao@103,518 9o@165,518 9d@500,100"
    table.show(after, pictures=8)
    assert labels(table.events[7:]) == ["9"]


def test_whole_cards_that_look_low_show_how_wide_a_card_is():
    """Each has a large mark in the middle, so its face seems to end there. Seen as a card of normal height is only the
    strip that is left of a covered card."""

    def lay(x: int, y: int, *labels: str) -> list[ReadCard]:
        cards = []
        for n, label in enumerate(labels):
            strip = n < len(labels) - 1
            box = Rect(x + 18 * n, y - 8 * n, 6, 11)
            face = Rect(box.x - 3, box.y - 2, 13 if strip else 43, 62 if strip else 38)
            laid_on = ((13, 0),) if strip else ()
            cards.append(
                SeenCard(box, label, 1.0, Zone.OTHER, ((label, 1.0),), face=face, laid_on=laid_on, suit="h")
            )
        return cards

    table = Table()
    table.look(lay(825, 106, "8", "5") + lay(825, 282, "5", "2"), pictures=5)
    new = table.look(lay(825, 106, "8", "5") + lay(799, 295, "5", "2", "2", "2", "4"), pictures=10)
    assert sorted(labels(new)) == ["2", "2", "4"]


def test_two_rows_of_three_become_rows_of_four_from_one_picture_to_the_next():
    """My 3 goes to the end of the first row, three cards farther. The aces move up by one, so that one of them
    seems to have stayed."""
    table = Table()
    row = "9d@500,100 6p@574,297 2p@651,297 3p@728,297"
    table.show(row, pictures=5)
    table.show(f"{row} 3p@574,396 Ap@649,396 Ap@726,396", pictures=5)
    events = table.show(f"{row} 3p@806,297 Ap@572,396 Ap@649,396 2p@728,396", pictures=20)
    assert labels(events) == ["2"]
    assert rounds(table.events) == 0


def test_two_narrow_rows_of_another_player_become_rows_of_four():
    """The rows are closer together than the cards of a row. The 2 that goes to the first row covers the 6 there for
    a moment, and the ace below that one moves another way."""
    table = Table()
    hand = ["9d@500,100", "2o@700,85", "2o@782,85", "6o@864,85", "2o@700,142", "3o@782,142", "Ao@863,142"]
    for dealt in range(1, 8):
        table.show(" ".join(hand[:dealt]), pictures=5)
    table.show("2o@676,85 2o@758,85 2o@825,108 3o@709,142 Ao@787,142 9d@500,100")
    table.show("2o@663,85 2o@744,85 6o@826,85 2o@891,89 3o@669,142 Ao@749,142 9d@500,100")
    after = "2o@660,85 2o@742,85 6o@824,85 2o@906,85 3o@660,142 Ao@741,142 Qo@824,142 9d@500,100"
    table.show(after, pictures=20)
    assert labels(table.events[7:]) == ["Q"]


def test_three_aces_of_the_second_row_move_up_by_one():
    """The first of them goes to the first row. The other two come to lie just where the first two would have been if
    the hand had only been centred again. Only the 10 at the third place shows that the hand was laid out anew."""
    table = Table()
    hand = ["9d@500,100", "7p@680,369", "Ap@760,369", "5p@840,369", "Ap@680,456", "Ap@760,456", "Ap@840,456"]
    for dealt in range(1, 8):
        table.show(" ".join(hand[:dealt]), pictures=5)
    table.show("7p@659,369 Ap@739,369 5p@819,369 Ap@787,409 Ap@697,456 Ap@777,456 10p@800,456 9d@500,100")
    table.show("7p@648,369 Ap@728,369 5p@808,369 Ap@849,382 Ap@660,456 Ap@740,456 10p@800,456 9d@500,100")
    table.show("7p@642,369 Ap@722,369 5p@802,369 Ap@874,371 Ap@645,456 Ap@725,456 10p@800,456 9d@500,100")
    after = "7p@640,369 Ap@720,369 5p@800,369 Ap@880,369 Ap@640,456 Ap@720,456 10p@800,456 9d@500,100"
    table.show(after, pictures=20)
    assert labels(table.events[7:]) == ["10"]


def test_the_nearer_of_two_equal_cards_is_the_old_one_although_it_came_to_rest_later():
    """Another player's queen makes room for a second one, which was seen first."""
    table = Table()
    table.show("9d@500,100 Qo@546,441 3o@586,441", pictures=8)
    table.show("9d@500,100 Qo@546,441 3o@586,441 Qo@626,441")
    table.show("9d@500,100 3o@574,441 Qo@626,441")
    table.show("9d@500,100 Qo@530,441 Qo@626,441")
    table.show("9d@500,100 Qo@526,441 3o@566,441 Qo@626,441", pictures=20)
    assert labels(table.events[3:]) == ["Q"]


def test_a_long_hand_that_moved_while_it_was_covered():
    """The 4 seems to lie where a 4 lay before, but it is another one."""
    table = Table()
    table.show("10p@500,400 7p@520,400 3d@410,100 4d@500,100", pictures=5)
    table.show("10p@500,400 7p@520,400", pictures=8)
    events = table.show("10p@500,400 7p@520,400 3d@320,100 4d@410,100 4d@500,100 5d@590,100", pictures=5)
    assert sorted(labels(events)) == ["4", "5"]


def hand_of(labels: list[str], y: float, width: float, step: float, zone: Zone) -> list[ReadCard]:
    """A hand in the middle of the table, each card ``step`` to the right of the one before."""
    left, cards = 400 - (width + step * (len(labels) - 1)) / 2, []
    for n, label in enumerate(labels):
        x, high = left + n * step, 0.23 * width
        rank = Rect(round(x + 0.06 * width), round(y + 0.07 * width), round(0.6 * high), round(high))
        face = Rect(round(x), round(y), round(width), round(1.43 * width))
        cards.append(SeenCard(rank, label, 0.99, zone, ((label, 0.99),), face=face))
    return cards


@pytest.mark.parametrize("seed", range(40))
def test_hands_of_any_width_that_are_centred_again_and_shrink_when_they_are_long(seed):
    rng = random.Random(seed)
    width, step = rng.choice([63, 84, 112]), rng.choice([0.25, 0.4, 1.1])
    smaller, moves = rng.choice([1.0, 1.0, 0.9, 0.8]), rng.choice([1, 3, 5])
    tracker, t, dealt, seen = Tracker(VisionConfig()), 0.0, 0, []

    def show(mine: list[str], dealers: list[str], size: float = 1.0, pictures: int = 1) -> None:
        nonlocal t
        for _ in range(pictures):
            t += 1 / 15
            cards = hand_of(mine, 400, size * width, size * width * step, Zone.PLAYER)
            cards += hand_of(dealers, 60, width, width * step, Zone.DEALER)
            seen.extend(tracker.update(FrameObservation(t, tuple(cards))))

    for _ in range(4):
        cards = [rng.choice(FACE_LABELS) for _ in range(rng.randrange(4, 12))]
        mine, dealers, size = cards[:1], [], 1.0
        show(mine, dealers, pictures=6)
        dealers = cards[1:2]
        show(mine, dealers, pictures=6)
        enough = rng.randrange(3, len(cards) + 1)
        for label in cards[2:enough]:
            before, size = size, size * (smaller if len(mine) >= 3 else 1.0)
            for n in range(1, moves):
                show(mine, dealers, before + (size - before) * n / moves)
            mine = [*mine, label]
            show(mine, dealers, size, pictures=8)
        for label in cards[enough:]:
            dealers = [*dealers, label]
            show(mine, dealers, size, pictures=8)
        dealt += len(cards)
        show([], [], pictures=12)
    assert len(labels(seen)) == dealt and rounds(seen) == 4
    assert not [e for e in seen if isinstance(e, CardRetracted | CardRelabelled)]


# --------------------------------------------------------------------------------------------------
# Tables without animation, and eyes that look too rarely to notice one
# --------------------------------------------------------------------------------------------------


def lay(table: Table, mine: str, dealers: str, step: float = 1.1, pictures: int = 5) -> list:
    """Both hands, each centred, ``step`` card widths from card to card. Returns the new events."""
    cards = hand_of(mine.split(), 400, WIDTH, step * WIDTH, Zone.PLAYER)
    cards += hand_of(dealers.split(), 60, WIDTH, step * WIDTH, Zone.DEALER)
    # Any card at the place of another one looks as if something of that one was still there.
    table.still_there = lambda old: any((c.box.x, c.box.y) == (old.box.x, old.box.y) for c in cards)
    return table.look(cards, pictures)


@pytest.mark.parametrize("step", [0.25, 0.5, 1.1])
@pytest.mark.parametrize(
    "drawn", ["6", "3", "6 2", "3 6", "6 3", "3 3", "6 2 7", "6 2 7 A", "2 2 3 6", "3 3 3 3 3 3"]
)
def test_the_dealer_has_drawn_all_his_cards_from_one_picture_to_the_next(drawn, step):
    """With an even number of new ones, the middle card lies where his first one was."""
    table = Table()
    lay(table, "10 8", "3", step)
    events = lay(table, "10 8", "3 " + drawn, step)
    assert sorted(labels(events)) == sorted(drawn.split())
    assert not [e for e in events if not isinstance(e, CardSeen)]


@pytest.mark.parametrize("step", [0.25, 0.5, 1.1])
@pytest.mark.parametrize("known", ["6 6", "6 2", "2 6 6", "6 6 6"])
def test_a_hand_that_moves_by_a_whole_card(known, step):
    """Some of its cards come to lie where equal ones of the same hand were."""
    table = Table()
    lay(table, "10 8", known, step)
    assert labels(lay(table, "10 8", known + " 2 7", step)) == ["2", "7"]


def test_my_last_card_and_all_the_dealers_come_at_once():
    """I doubled. The dealer may only draw after me, so my card comes first."""
    table = Table()
    lay(table, "5 6", "9")
    assert labels(lay(table, "5 6 K", "9 7 A")) == ["K", "7", "A"]


def test_the_first_cards_come_at_once():
    assert labels(lay(Table(), "5 6", "9")) == ["5", "9", "6"]


def test_a_card_that_makes_room_before_it_was_counted_is_still_reported_first():
    table = Table()
    lay(table, "K", "", pictures=1)
    lay(table, "K", "J", pictures=1)
    assert labels(lay(table, "K 3", "J")) == ["K", "J", "3"]


def test_an_unclear_card_is_still_reported_before_those_that_came_later():
    mine = "5p@500,400 6p@520,400 Kp@540,400? 9d@500,100"
    table = Table()
    table.show("5p@500,400 6p@520,400 9d@500,100", pictures=5)
    table.show(mine, pictures=3)
    assert labels(table.show(mine + " 7d@520,100", pictures=6)) == ["K", "7"]


def test_the_dealer_draws_faster_than_his_cards_come_to_rest():
    table = Table()
    lay(table, "10 8", "3")
    drawn = ["6", "2", "A", "4", "3"]
    for n in range(1, len(drawn)):
        assert lay(table, "10 8", " ".join(["3", *drawn[:n]]), pictures=2) == []
    assert labels(lay(table, "10 8", "3 " + " ".join(drawn))) == drawn


# --------------------------------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------------------------------


BUST = "8o@100,300 5o@120,300 Ko@140,300"


def bust_neighbour() -> tuple[Table, HandsCleared]:
    """Another player has gone bust, and then that hand is taken off the table."""
    table = Table()
    table.covered = lambda place: False
    number = numbers(table.show(f"{ROUND} {BUST}", pictures=10))
    return table, HandsCleared((tuple(number[label] for label in ("8", "5", "K")),))


def test_a_hand_that_is_taken_off_the_table_while_the_round_goes_on_is_told():
    """Whoever looks at the table afresh later should not look for these cards."""
    table, gone = bust_neighbour()
    assert table.seconds(3, ROUND) == [gone]
    bare = table.t + 1 / 15
    assert table.seconds(1) == [NewRound(pytest.approx(bare))]
    assert labels(new := table.show("2p@500,400", pictures=3)) == ["2"] and len(new) == 1


def test_a_hand_that_lies_there_again_was_not_taken_off_the_table():
    table, gone = bust_neighbour()
    assert table.seconds(2, ROUND) == [gone]
    assert table.seconds(1, f"{ROUND} {BUST}") == [HandsCleared(())]


def test_a_hand_that_was_taken_off_the_table_is_not_back_when_something_else_lies_there():
    table, gone = bust_neighbour()
    assert table.seconds(2, ROUND) == [gone]
    table.covered = lambda place: True
    assert table.seconds(2, ROUND) == []


@pytest.mark.parametrize("why", ["something lies over it", "only for a moment", "nobody can tell"])
def test_a_hand_that_cannot_be_seen_is_not_always_taken_off_the_table(why):
    table, _ = bust_neighbour()
    if why == "something lies over it":
        table.covered = lambda place: True
    elif why == "nobody can tell":
        table.covered = None
    assert table.seconds(0.3 if why == "only for a moment" else 3, ROUND) == []


def test_a_single_card_that_cannot_be_seen_was_not_taken_off_the_table():
    """The mouse pointer may lie on it."""
    table = Table()
    table.covered = lambda place: False
    table.show(f"{ROUND} 8o@100,300", pictures=10)
    assert table.seconds(3, ROUND) == []


def test_a_cleared_table_is_a_new_round():
    table = Table()
    table.show(ROUND, pictures=3)
    cleared = table.t + 1 / 15
    [event] = table.seconds(1.0)
    assert event == NewRound(pytest.approx(cleared))
    assert table.seconds(10) == []
    assert labels(table.show("10p@500,400", pictures=3)) == ["10"]  # the same rank at the same place


def test_the_next_deal_repeats_three_ranks_of_the_last_one():
    """All cards are dealt at once, and three of them lie where equal ones lay. But the others are strange, and what
    else lay there is not back. So the table was not just covered."""
    table = Table()
    mine_and_his = "4p@826,398 8p@775,397 9p@881,397 7d@291,197 Kd@233,196"
    table.show(f"{mine_and_his} Qo@100,400 2o@150,400", pictures=20)
    table.show(mine_and_his, pictures=6)
    table.show(pictures=22)
    events = table.show("4p@826,398 8p@775,397 7d@291,197 3o@100,400 6o@150,400", pictures=20)
    assert sorted(labels(events)) == ["3", "4", "6", "7", "8"]
    assert not [e for e in events if isinstance(e, CardRetracted)]
    assert rounds(table.events) == 1


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # A blackjack, and I get the same two ranks again, but the dealer another one.
        ("Jp@308,373 Ap@365,373 4d@405,80", "Jp@308,373 Ap@365,373 8d@405,80"),
        ("Jp@308,373 Ap@365,373 4d@405,80", "Jp@308,373 Ap@365,373 8d@460,80"),
        ("8p@308,373 5p@365,373 Qd@405,80", "9p@308,373 5p@365,373 Qd@405,80"),
        ("8p@308,373 5p@365,373 Qd@405,80", "5p@308,373 9p@365,373 Qd@405,80"),
        # All three ranks once more, but not the suits.
        ("Jsp@308,373 Ahp@365,373 4cd@405,80", "Jhp@308,373 Ahp@365,373 4cd@405,80"),
        ("8sp@308,373 8hp@365,373 4cd@405,80", "8sp@308,373 8hp@365,373 4dd@405,80"),
        ("8sp@308,373 8hp@365,373 4cd@405,80", "8sp@308,373 8cp@365,373 4cd@405,80"),  # two black ones
    ],
)
def test_the_same_ranks_after_the_table_was_empty(before, after):
    """My cards and the dealer's appear at once, some time after the last ones were taken away."""
    table = Table()
    table.show(before, pictures=20)
    assert rounds(table.show(pictures=20)) == 1
    events = table.show(after, pictures=6)
    assert sorted(labels(events)) == sorted(card(c).label for c in after.split())
    assert not [e for e in events if not isinstance(e, CardSeen)]


def test_the_next_deal_fades_in_where_equal_cards_faded_out():
    """My 3 and J and the dealer's A were followed by the same three ranks. The table was empty in between, only not
    for long: it could be seen that nothing was left of the old cards before the new ones appeared."""
    left = {"3", "J", "A", "K"}  # of which cards something can be seen
    table = Table(still_there=lambda card: card.label in left)
    table.show("3p@122,408 Jp@220,408 Ad@405,90 Kd@298,91", pictures=20)
    table.show("3p@122,408 Jp@220,408", pictures=3)
    table.show(pictures=4)
    left.clear()
    table.show(pictures=4)
    left.add("3")
    table.show(pictures=3)
    table.show("3p@122,408", pictures=18)
    left.add("J")
    table.show("3p@122,408 Jp@220,408", pictures=10)
    left.add("A")
    table.show("3p@122,408 Jp@220,408 Ad@405,90", pictures=10)
    assert labels(table.events[-3:]) == ["3", "J", "A"]
    assert len(labels(table.events)) == 7
    assert rounds(table.events) == 1


@pytest.mark.parametrize("empty", [0, 1, 2, 4, 8])
def test_a_new_deal_after_a_short_pause_or_none(empty):
    table = Table()
    table.show(ROUND, pictures=3)
    table.show("", pictures=empty)
    table.show("10p@500,400", pictures=8)
    table.show("10p@500,400 4d@500,100", pictures=8)
    events = table.show("10p@500,400 4d@500,100 2p@520,400", pictures=8)
    assert rounds(table.events) == 1
    after = table.events[table.events.index(next(e for e in table.events if isinstance(e, NewRound))) :]
    assert labels(after) == ["10", "4", "2"]
    assert events[-1].joins == after[1].card_id


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("10p@500,400 6p@520,400 9d@500,100", "4p@500,400 Kp@520,400 9d@500,100"),  # the same upcard
        ("10p@490,400 6p@510,400 2p@530,400 9d@500,100", "4p@500,400 Kp@520,400 9d@500,100"),
        (
            "10p@500,400 6p@520,400 9d@455,100 8d@545,100",
            "10p@500,400 6p@520,400 5d@500,100",
        ),  # my same cards
        ("10p@500,400 6p@520,400 9d@455,100 8d@545,100", "4p@500,400 6p@520,400 8d@500,100"),
        ("10p@490,400 6p@510,400 2p@530,400 9d@455,100 8d@545,100", "Kp@500,400 3p@520,400 9d@455,100"),
        # An equal ace in another zone says nothing about the dealer's.
        (
            "Ap@490,400 3p@510,400 6p@530,400 Ad@455,100 8d@545,100",
            "Qp@500,400 Ap@520,400 Kd@455,100 8d@545,100",
        ),
        # Another player gets the same two cards again.
        (
            "4p@500,400 Qp@520,400 6d@455,100 7d@545,100 Jo@900,100 Qo@920,100 10o@900,300 9o@920,300",
            "Ap@500,400 Qp@520,400 9d@500,100 Jo@900,100 Qo@920,100 6o@900,300 4o@920,300",
        ),
    ],
)
def test_a_new_deal_takes_the_place_of_the_old_one_from_one_picture_to_the_next(before, after):
    """Some of the new cards look just like those that lay there before. All of them are new."""
    table = Table()
    here = lambda old: any(re.search(f"@{old.box.x},{old.box.y}\\b", c) for c in lying.split())  # noqa: E731
    table.still_there = here
    lying = before
    table.show(before, pictures=10)
    lying = after
    events = table.show(after, pictures=10)
    assert rounds(events) == 1
    assert sorted(labels(events)) == sorted(card(c).label for c in after.split())


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("10hp@500,400 6sp@520,400 9hd@455,100 8sd@545,100", "10sp@500,400 6hp@520,400 9cd@500,100"),
        ("10hp@500,400 6sp@520,400 9hd@455,100 8sd@545,100", "10sp@500,400 6hp@520,400 9cd@455,100"),
        # Two of my three, and the last one of the dealer's.
        (
            "10hp@490,400 6sp@510,400 2cp@530,400 9hd@455,100 8sd@545,100",
            "6hp@500,400 2hp@520,400 8dd@500,100",
        ),
        # Only one of them has another suit.
        ("10hp@500,400 6sp@520,400 9hd@455,100 8sd@545,100", "10hp@500,400 6sp@520,400 9cd@500,100"),
        ("10hp@500,400 6sp@520,400 9hd@455,100 8sd@545,100", "10hp@500,400 6hp@520,400 9hd@500,100"),
        # I had too many. The dealer did not draw any more.
        ("10hp@490,400 6sp@510,400 9cp@530,400 5hd@500,100", "10sp@500,400 6hp@520,400 5cd@500,100"),
        # Of a pair one card looks as before. There was no black king, or only one.
        ("Khp@500,400 Kdp@520,400 9hd@455,100 8sd@545,100", "Khp@500,400 Kcp@520,400 9hd@500,100"),
        ("Khp@500,400 Ksp@520,400 9hd@455,100 8sd@545,100", "Ksp@500,400 Kcp@520,400 9hd@500,100"),
        (
            "10sp@500,400 10hp@520,400 8cd@410,100 8sd@500,100 8sd@590,100",
            "10cp@500,400 10hp@520,400 8cd@455,100 8dd@545,100",
        ),
    ],
)
def test_a_new_deal_with_nothing_but_ranks_that_lay_there_before(before, after):
    """It is noticed because a card has another suit, soon enough for the first decision."""
    table = Table()
    table.show(before, pictures=20)
    events = table.show(after, pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == sorted(card(c).label for c in after.split())
    assert table.seconds(3, after) == []


@pytest.mark.parametrize(
    "seen",
    [
        "10hp@500,400 6sp@520,400 9hd@455,100",
        "10hp@500,400 6sp@520,400",
        "6sp@520,400 9hd@455,100",
        "10hp@500,400 6sp@520,400 9d@455,100",  # its suit is covered as well
    ],
)
def test_something_in_front_of_the_dealers_cards_is_no_new_deal(seen):
    """Banners often lie there when the round is over. What can be seen has the suits that it always had."""
    table = Table()
    everything = "10hp@500,400 6sp@520,400 9hd@455,100 8sd@545,100"
    table.show(everything, pictures=20)
    assert table.seconds(3, seen) == []
    assert table.show(everything, pictures=5) == []


def test_two_equal_ranks_of_mine_may_be_mistaken_for_one_another():
    """After the hand has moved, one 8 lies where the other was. Neither of them is another card."""
    table = Table()
    table.show("8hp@500,400 8sp@520,400 9hd@455,100 7sd@545,100", pictures=20)
    assert table.seconds(2, "8hp@480,400 8sp@500,400 9hd@455,100") == []


def test_an_ace_that_was_taken_for_the_one_before_it_is_no_new_deal():
    """My second ace has landed while the first one could not be read for a moment. So it was taken for that one, and
    the first one for the new card. Later my next card comes just as the dealer's cannot be read."""
    table, dealer = Table(), "8dd@537,88"
    table.show(f"2cp@465,412 Jhp@514,412 Ahp@561,412 {dealer}", pictures=20)
    table.show(f"2cp@464,412 Jhp@513,412 Acp@584,412 {dealer}")
    for x in (452, 445, 442):
        table.show(f"2cp@{x},412 Jhp@{x + 49},412 Ahp@{x + 97},412 Acp@585,412 {dealer}")
    table.show(f"2cp@441,412 Jhp@490,412 Ahp@537,412 Acp@585,412 {dealer}", pictures=10)
    assert sorted(labels(table.events)) == ["2", "8", "A", "A", "J"]
    mine = "2cp@417,412 Jhp@466,412 Ahp@513,412 Acp@561,412 Jcp@609,412"
    events = table.show(f"{mine} {dealer}")
    events += table.show(mine, pictures=3)
    events += table.show(f"{mine} {dealer}", pictures=10)
    assert labels(events) == ["J"]
    assert rounds(events) == 0


@pytest.mark.parametrize("every", [1 / 15, 1 / 7])
@pytest.mark.parametrize("wait", [3, 6, 12, 30])
@pytest.mark.parametrize("suits", ["dc", "cd", "dh", "ss"])
def test_a_pair_that_makes_room_for_a_third_card(suits, wait, every):
    """Each time the hand moves by half a step. So the second card comes to lie where the first one was at first."""
    table, one, other = Table(every=every), f"4{suits[0]}p", f"4{suits[1]}p"
    table.show(f"{one}@508,400 8hd@508,88", pictures=10)
    table.show(f"{one}@496,400 {other}@531,400 8hd@508,88")
    table.show(f"{one}@485,400 {other}@531,400 8hd@508,88", pictures=wait)
    table.show(f"{one}@474,400 {other}@520,400 3hp@554,400 8hd@508,88")
    table.show(f"{one}@462,400 {other}@508,400 3hp@554,400 8hd@508,88", pictures=30)
    assert sorted(labels(table.events)) == ["3", "4", "4", "8"]
    assert not [e for e in table.events if isinstance(e, CardRetracted)]


@pytest.mark.parametrize("seen", [1, 2, 3])
@pytest.mark.parametrize("first", ["8hp@220,400 Ksp@260,400 6dp@300,400", "8hp@220,400 9sp@260,400"])
def test_a_split_hand_whose_eight_was_mixed_up_with_the_other_one_takes_the_middle(first, seen):
    """The second 8 was taken for the first one when it landed. So its hand seems to have got another suit."""
    table, dealer = Table(), "5dd@500,100"
    table.show(f"8hp@500,400 {dealer}", pictures=10)
    table.show(f"8hp@486,400 8cp@520,400 {dealer}")
    table.show(f"8hp@480,400 8cp@520,400 {dealer}", pictures=10)
    table.show(f"8hp@260,400 8cp@720,400 {dealer}", pictures=10)
    for cards in (first, f"{first} 8cp@700,400 4dp@740,400"):
        other = "" if "8cp" in cards else " 8cp@720,400"
        table.show(f"{cards}{other} {dealer}", pictures=10)
    table.show(f"8cp@700,400 4dp@740,400 {dealer}", pictures=10)
    table.show(f"8cp@480,400 {dealer}", pictures=seen)
    table.show(f"8cp@480,400 4dp@520,400 {dealer}", pictures=30)
    table.show(f"8cp@460,400 4dp@500,400 9dp@540,400 {dealer}", pictures=30)
    dealt = [*(c.split("@")[0][:-2] for c in first.split()), "8", "4", "5", "9"]
    assert sorted(labels(table.events)) == sorted(dealt)
    assert rounds(table.events) == 0


def three_tens(table: Table) -> str:
    """I split 10s of two colours, and the third one goes to the red one. What lies there then."""
    table.show("10dp@460,400 Kcd@500,100", pictures=20)
    table.show("10dp@460,400 10cp@500,400 Kcd@500,100", pictures=20)
    cards = ["10dp@20,400", "10cp@560,400", "Kcd@500,100", "4hp@60,400", "8hp@600,400", "10dp@100,400"]
    for n in range(3, len(cards) + 1):
        table.show(" ".join(cards[:n]), pictures=20)
    assert sorted(labels(table.events)) == ["10", "10", "10", "4", "8", "K"]
    return " ".join(cards)


@pytest.mark.parametrize("side", [1, -1], ids=["from the left", "from the right"])
def test_a_third_card_of_the_rank_of_my_split_pair_comes_to_light_again(side):
    """Nobody knows which of the two went to which side. Nevertheless all three are known."""
    table = Table()
    cards = sorted(three_tens(table).split(), key=lambda c: side * card(c).box.x)
    numbers = [e.card_id for e in table.events if isinstance(e, CardSeen)]
    table.show(pictures=90)
    for n in range(1, len(cards) + 1):
        table.show(" ".join(cards[:n]), pictures=15)
    assert sorted(count(table.events)) == ["10", "10", "10", "4", "8", "K"]
    assert sorted(table.tracker.places) == numbers


def test_a_word_in_front_of_the_dealers_cards_when_i_have_split():
    """A letter of it is taken for a card that I seem to get after the dealer has drawn. But mine look as ever, even if
    nobody knows which of my split pair went to which side."""
    table = Table()
    everything = f"{three_tens(table)} 7sd@590,100"
    table.show(everything, pictures=20)
    mine = " ".join(c for c in everything.split() if "p@" in c)
    events = table.show(f"{mine} Jsp@330,402", pictures=20)
    events += table.show(everything, pictures=20)
    assert rounds(events) == 0
    assert labels(events) == ["J"]


@pytest.mark.parametrize("more", ["4cd@359,100", ""])
def test_the_dealers_old_card_is_not_the_nearest_of_its_rank(more):
    """A table without animation shows all that he has drawn in one picture, and lays out his hand anew for it."""
    table = Table()
    table.show("10hp@460,400 6sp@500,400 9dp@540,400 3sd@569,100 7so@843,300", pictures=10)
    table.show("3sd@569,100 7so@843,300", pictures=8)  # I had too many
    dealers = f"{more} 3sd@443,100 3hd@527,100 6hd@612,100 3cd@695,100"
    events = table.show(f"{dealers} 7so@843,300", pictures=20)
    assert sorted(labels(events)) == sorted(["3", "3", "6", *(["4"] if more else [])])
    assert rounds(events) == 0


def test_the_dealer_draws_a_card_of_the_same_rank_while_something_covers_his_others():
    table = Table()
    mine = "3sp@445,400 Ahp@495,400 Jhp@545,400"
    table.show(f"{mine} 2sd@478,100", pictures=10)
    table.show(f"{mine} 2sd@478,100 9sd@523,100", pictures=10)
    table.show(f"{mine} 9sd@523,100", pictures=5)
    events = table.show(f"{mine} 2hd@545,100", pictures=10)
    events += table.show(f"{mine} 2sd@455,100 9sd@500,100 2hd@545,100", pictures=10)
    assert labels(events) == ["2"]
    assert rounds(events) == 0


def test_nobody_gets_a_card_after_the_dealer_has_drawn():
    """Same ranks, and nobody can tell the suits: that is no reason to believe in a new deal yet. But my next card is
    one."""
    table = Table()
    table.show("10p@500,400 6p@520,400 9d@455,100 8d@545,100", pictures=20)
    assert table.seconds(2, "10p@500,400 6p@520,400 9d@455,100") == []
    events = table.show("10p@490,400 6p@510,400 4p@530,400 9d@455,100", pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == ["10", "4", "6", "9"]


def test_the_dealer_draws_again_in_the_midst_of_his_old_row():
    """My cards and his upcard have the ranks and suits of the last round, so only what he draws gives it away."""
    table = Table()
    dealers = "3s@331,79 4s@404,79 2s@478,79 3h@552,79 4h@625,79 2h@700,79".replace("@", "d@")
    table.show(f"10sp@462,396 3sp@552,396 {dealers}", pictures=20)
    assert table.show("10sp@462,396 3sp@552,396 2sd@478,79", pictures=14) == []
    events = table.show("10sp@462,396 3sp@552,396 2sd@442,79 6sd@515,79 Ahd@586,79", pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == ["10", "2", "3", "6", "A"]


def test_my_next_hand_lies_in_the_midst_of_a_long_one():
    """I had too many, so the dealer has the same card alone again. One of my new ranks was there before, too."""
    table = Table()
    mine = "4hp@388,412 2sp@430,412 3dp@473,412 2hp@515,412 2sp@558,412 2dp@600,412 10cp@640,412"
    table.show(f"{mine} Asd@496,96", pictures=20)
    events = table.show("2dp@494,412 3sp@536,412 Ahd@496,96", pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == ["2", "3", "A"]


@pytest.mark.parametrize(
    "beside", ["", "Jho@900,300~ Ko@930,300~", "Jo@900,300~ Kso@930,300~ 4ho@100,300~ 8co@130,300~"]
)
@pytest.mark.parametrize("dealers", ["8hd@400,100", "8d@400,100"])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("lands", [550, 547, 553])
@pytest.mark.parametrize("slides", [True, False])
def test_my_long_hand_of_which_only_the_new_card_can_be_read_is_no_new_deal(
    beside, dealers, first, lands, slides
):
    """At my trainer's table seven cards lie so close together that only the last one can be read. Without animation all
    of them move from one picture to the next. Not all suits can be seen, as where a card lies on another one."""
    table = Table()
    table.still_there = lambda old: old.zone is not Zone.PLAYER or (old.box.x == 400 and first)
    mine = ("2h", "2s", "2c", "5h", "2d", "3d")
    for count in range(2, 7):
        step = 88 if count == 2 else 150 / (count - 1)
        places = [f"{label}p@{400 + round(n * step)},400" for n, label in enumerate(mine[:count])]
        hand = " ".join(places if count < 6 else [places[0], places[-1]])
        table.show(f"{hand} {dealers} {beside}", pictures=15)
    assert counts(table.events, Zone.PLAYER) == ["2", "2", "2", "2", "3", "5"]
    for label in ("A", "4"):  # and then there is an eighth one
        assert labels(table.show(f"{label}sp@{lands},400 {dealers} {beside}", pictures=20)) == [label]
    if slides:  # before the next one covers it
        table.show(f"4sp@{lands - 22},400 Ksp@{lands + 12},370 {dealers} {beside}")
    assert labels(table.show(f"Ksp@{lands - 8},400 {dealers} {beside}", pictures=20)) == ["K"]
    assert rounds(table.events) == 0


@pytest.mark.parametrize("left", ["10hp@460,400", "6sp@500,400", "Kdp@540,400"])
def test_a_word_in_front_of_my_long_hand_is_no_new_deal(left):
    """Only one of my cards can still be seen, and a letter is taken for another. But that one looks as ever."""
    table = Table()
    table.show("10hp@460,400 2sp@480,400 6sp@500,400 3cp@520,400 Kdp@540,400 9hd@500,100", pictures=20)
    events = table.show(f"{left} Jsp@490,402 9hd@500,100", pictures=20)
    events += table.show(
        "10hp@460,400 2sp@480,400 6sp@500,400 3cp@520,400 Kdp@540,400 9hd@500,100", pictures=60
    )
    assert rounds(events) == 0


def test_other_players_get_new_cards_while_mine_have_the_same_ranks_again():
    table = Table()
    table.show(
        "9p@486,418 2p@520,418 6p@555,418 5d@448,101 6d@520,101 Jd@592,101 3o@97,345 Jo@123,345", pictures=20
    )
    events = table.show("2p@503,418 6p@537,418 6d@556,101 5o@84,345 2o@110,345 Jo@136,345", pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == ["2", "2", "5", "6", "6", "J"]


def test_the_next_deal_gives_another_player_two_ranks_of_the_last_one():
    """They lie as if his old hand had moved to the right. But there are other new cards, and the dealer has only one."""
    table = Table()
    dealers = "2d@300,102 2d@386,102 3d@473,102 6d@559,102"
    table.show(f"4p@278,419 3p@362,419 {dealers} 2o@30,332 Ao@59,332 10o@89,332", pictures=20)
    others = "5o@30,332 3o@62,332 2o@94,332 Ao@123,332"
    events = table.show(f"4p@278,419 3p@362,419 2d@300,102 {others}", pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == ["2", "2", "3", "3", "4", "5", "A"]


def test_the_new_upcard_can_only_be_one_of_the_dealers_two_equal_cards():
    table = Table()
    table.show(
        "Ap@473,424 4p@518,417 10p@563,410 5d@431,100 Ad@518,99 5d@606,100 5o@47,348 3o@86,342 3o@125,335",
        pictures=20,
    )
    events = table.show("Ap@496,420 4p@541,413 5d@475,100 2o@66,345 Ao@105,338 3o@144,332", pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == ["2", "3", "4", "5", "A", "A"]


def test_the_dealers_last_card_was_counted_although_the_next_upcard_looks_like_the_first():
    """My hand was cleared long before. Then his second card is replaced by the next deal."""
    table = Table()
    table.show("6p@387,402 7p@504,402 Kp@621,402 Jhd@456,92", pictures=8)
    table.show("Jhd@456,92", pictures=8)
    assert labels(table.show("Jhd@456,92 9d@561,92", pictures=20)) == ["9"]
    events = table.show("Jsd@456,92 5o@50,332 3o@82,332 Ap@445,402 2p@562,402", pictures=6)
    assert rounds(events) == 1
    assert sorted(labels(events)) == ["2", "3", "5", "A", "J"]
    assert not [e for e in events if isinstance(e, CardRetracted)]


def test_a_card_that_was_first_taken_for_one_of_the_last_round_is_counted_once():
    """The new deal is only recognised when its second card comes. The first one is taken back then."""
    table = Table()
    table.show("Kp@490,400 2p@510,400 Kp@530,400 3d@455,100 8d@545,100", pictures=10)
    table.still_there = lambda old: old.label == "3"
    table.show("Ap@560,400 8d@545,100", pictures=4)
    table.still_there = None
    table.show("Ap@500,400 Qp@520,400 8d@545,100 7d@455,100", pictures=10)
    aces = [e.card_id for e in table.events if isinstance(e, CardSeen) and e.label == "A"]
    assert len(aces) == 2 and len(set(aces)) == 1  # the same card, reported twice
    counted = {}
    for event in table.events:
        if isinstance(event, CardSeen):
            counted[event.card_id] = event.label
        elif isinstance(event, CardRetracted):
            del counted[event.card_id]
    assert sorted(counted.values()) == sorted(["K", "2", "K", "3", "8", "A", "Q", "8", "7"])
    assert rounds(table.events) == 1


@pytest.mark.parametrize("nothing", [3, 6, 8])
def test_another_player_gets_the_first_card_before_the_table_seemed_to_be_cleared(nothing):
    table = Table()
    table.show(ROUND, pictures=8)
    table.show("", pictures=nothing)
    table.show("4o@100,300", pictures=30)
    table.show("4o@100,300 2p@500,400", pictures=8)
    table.show("4o@100,300 2p@500,400 7d@500,100", pictures=8)
    assert count(table.events) == ["10", "2", "4", "6", "7", "9"]
    assert rounds(table.events) == 1


@pytest.mark.parametrize("before_they_go", [5, 30])
@pytest.mark.parametrize("after_mine", [4, 8, 20, 30])
@pytest.mark.parametrize("first", ["4o@300,300", "4o@140,300"])
def test_the_next_deal_begins_while_other_players_still_have_their_last_cards(
    first, after_mine, before_they_go
):
    """My cards and the dealer's are cleared first. The others' stay on the table for some time."""
    table = Table()
    others = "7o@100,300 8o@120,300"
    table.show(f"{ROUND} {others}", pictures=8)
    table.show(others, pictures=after_mine)
    table.show(f"{others} {first}", pictures=before_they_go)
    table.show(first, pictures=8)
    table.show(f"{first} 2p@500,400", pictures=8)
    table.show(f"{first} 2p@500,400 5d@500,100", pictures=8)
    assert count(table.events) == ["10", "2", "4", "5", "6", "7", "8", "9"]
    assert rounds(table.events) == 1
    assert not [e for e in table.events if isinstance(e, RoundGoesOn)]
    new = table.events[next(n for n, e in enumerate(table.events) if isinstance(e, NewRound)) :]
    assert sorted(labels(new)) == ["2", "4", "5"]  # the four belongs to the new round


def test_the_dealers_last_card_stays_counted_when_all_others_were_gone_before_it_came():
    """My hand and the other player's are over and cleared, then the dealer turns over his second card. The next
    deal has an 8 where the dealer's other card was, so that one seems to have stayed."""
    table = Table()
    table.show("8d@295,190 4p@783,354 3p@715,354 Jp@853,354 3o@139,466 Qo@85,466 Ko@192,466", pictures=8)
    table.show("8d@295,190", pictures=30)
    assert labels(table.show("8d@295,190 2d@225,190", pictures=20)) == ["2"]
    table.show(pictures=5)
    events = table.show("8d@295,190 4p@761,391 3p@832,391 3o@112,488 7o@165,488", pictures=20)
    assert not [e for e in table.events if isinstance(e, CardRetracted)]
    assert sorted(labels(events)) == ["3", "3", "4", "7", "8"]
    assert rounds(events) == 1


def test_a_new_deal_with_everybodys_cards_at_once():
    table = Table()
    table.show(ROUND + " 7o@100,300 8o@120,300", pictures=5)
    table.show("10p@500,400 4p@520,400 Kd@500,100 7o@100,300 2o@120,300", pictures=5)
    assert rounds(table.events) == 1
    assert sorted(labels(table.events[6:])) == ["10", "2", "4", "7", "K"]


def gone_one_by_one(still_there=None) -> Table:
    """My cards go first, then the dealer's, and for a moment there is none."""
    table = Table(still_there=still_there)
    table.show(ROUND + " 8d@520,100", pictures=8)
    table.show("9d@500,100 8d@520,100", pictures=6)
    table.show("", pictures=2)
    return table


@pytest.mark.parametrize("first", ["10p@530,400", "Kp@512,400"])
def test_a_new_deal_that_looks_as_if_the_old_cards_were_still_there(first):
    """An equal card that could have moved, and one whose border is just where the old one had it."""
    table = gone_one_by_one(still_there=lambda c: first.startswith("K"))
    events = table.show(first, pictures=3)
    assert [type(e) for e in events] == [NewRound, CardSeen]
    assert labels(table.show(first + " 9d@530,100", pictures=3)) == ["9"]
    assert labels(table.show(first + " 2p@550,400 9d@530,100", pictures=5)) == ["2"]
    assert rounds(table.events) == 1


def test_a_new_deal_with_one_card_just_where_an_equal_one_lay():
    """All hands are dealt at once and are still being centred, but for the 6 and the queen."""
    table = Table()
    table.show("Jp@510,428 6p@558,428 4d@426,111 7d@640,111 Ao@159,347 9o@118,347", pictures=8)
    table.show("", pictures=2)
    for shift in (18, 8, 0, 0, 0, 0):
        table.show(f"2p@{509 + shift},428 6p@558,428 Kd@{496 + shift},111 Qo@138,347 2o@{97 + shift},347")
    assert rounds(table.events) == 1
    after = table.events[table.events.index(next(e for e in table.events if isinstance(e, NewRound))) :]
    assert sorted(labels(after)) == ["2", "2", "6", "K", "Q"]
    assert len(labels(table.events)) == 6 + 5


def test_the_dealers_card_is_lost_for_a_picture_just_before_he_turns_over_the_other():
    """My hand went bust and has been cleared. That picture without a single card is no new deal."""
    table = Table()
    table.show("3p@116,419 Kp@139,430 9p@162,436 Kd@292,121", pictures=8)
    table.show("Kd@292,121", pictures=10)
    table.show("")
    table.show("Kd@292,121 6d@344,120", pictures=6)
    assert rounds(table.events) == 0
    assert sorted(labels(table.events)) == ["3", "6", "9", "K", "K"]


def test_the_dealers_card_is_lost_for_a_picture_while_it_makes_room():
    """Something covers my hand just then. That picture without a single card is no cleared table."""
    table = Table()
    table.show("Kp@745,384 Kp@823,384 Kd@248,182", pictures=8)
    for x in (233, 219):
        table.show(f"Kd@{x},182")
    table.show("")
    table.show("Kd@211,182")
    table.show("Kd@209,182", pictures=15)
    table.show("Kp@745,384 Kp@823,384 Kd@209,182", pictures=5)
    assert rounds(table.events) == 0
    assert labels(table.events) == ["K", "K", "K"]


def test_hands_that_were_covered_one_after_the_other():
    """As by a banner that passes over the table."""
    table = gone_one_by_one()
    assert table.show("10p@500,400 6p@520,400", pictures=5) == []
    assert table.seconds(1, ROUND + " 8d@520,100") == []


def test_other_cards_at_the_places_of_the_old_ones_are_new():
    """Something looks the same there, a border and perhaps a suit, but the rank is another one."""
    table = Table(still_there=lambda c: True)
    table.show("10p@500,400 6p@520,400 9d@500,100 8d@520,100", pictures=8)
    events = table.show("Ap@500,400 5p@520,400 Kd@500,100", pictures=8)
    assert rounds(table.events) == 1
    assert sorted(labels(events)) == ["5", "A", "K"]


def test_a_split_hand_that_takes_the_place_of_the_one_cleared_beside_it():
    """The first hand was 7, 8, 9 and is over. The second one, 7 and 8, moves over and gets a 4."""
    table = Table()
    table.show("7p@500,400 7p@520,400 9d@500,100", pictures=8)
    table.show("7p@300,400 7p@620,400 9d@500,100", pictures=8)
    table.show("7p@300,400 8p@320,400 7p@620,400 9d@500,100", pictures=8)
    table.show("7p@300,400 8p@320,400 9p@340,400 7p@620,400 8p@640,400 9d@500,100", pictures=8)
    table.show("7p@620,400 8p@640,400 9d@500,100", pictures=12)
    first, second, third = [e.card_id for e in table.events if isinstance(e, CardSeen)][-3:]
    events = table.show("7p@460,400 8p@480,400 4p@500,400 9d@500,100", pictures=8)
    assert labels(events) == ["4"]
    assert events[-1].joins == max(first, second, third)


def test_a_hand_that_is_split_again_where_the_bust_one_lay_gets_the_next_card():
    """The cards lie side by side, so the next card comes to lie exactly where one of the bust hand was."""
    table, dealer = Table(), "7d@500,100"
    table.covered = lambda place: False
    table.show(f"10p@355,400 10p@445,400 {dealer}", pictures=8)
    table.show(f"10p@255,400 10p@645,400 {dealer}", pictures=8)
    table.show(f"10p@210,400 6p@300,400 10p@645,400 {dealer}", pictures=8)
    table.show(f"10p@165,400 6p@255,400 Jp@345,400 10p@645,400 {dealer}", pictures=8)
    table.show(f"10p@645,400 {dealer}", pictures=20)
    table.show(f"10p@555,400 10p@645,400 {dealer}", pictures=8)
    table.show(f"10p@255,400 10p@645,400 {dealer}", pictures=8)
    table.show(f"10p@210,400 8p@300,400 10p@645,400 {dealer}", pictures=8)
    table.show(f"10p@165,400 8p@255,400 2p@345,400 10p@645,400 {dealer}", pictures=20)
    assert sorted(labels(table.events)) == sorted(["10", "10", "7", "6", "J", "10", "8", "2"])
    hands = [[c.label for c in h.cards] for h in table.tracker._my_hands()]
    assert sorted(hands) == [["10"], ["10", "6", "J"], ["10", "8", "2"]]


@pytest.mark.parametrize(
    ("bust", "other", "then"),
    [
        (["8c", "4d", "10h"], ["8s", "4s"], "8d"),
        (["5d", "8s", "Qc"], ["5d", "8h"], "4h"),
        (["10d", "3c", "Jh"], ["10s", "3h"], "9c"),
    ],
)
@pytest.mark.parametrize("step", [20, 40, 90])
@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("first", [True, False])
def test_the_other_hand_of_a_split_takes_the_middle_when_one_with_the_same_ranks_is_bust(
    first, centred, step, bust, other, then
):
    """What lies there is the hand that is complete, and not what is left of the bust one. So its next card is new."""

    def row(hand: Sequence[str], middle: int) -> str:
        start = middle - (len(hand) - 1) * step // 2 if centred else middle - 40
        return " ".join(f"{c}p@{start + step * n},400" for n, c in enumerate(hand))

    table, dealer = Felt(), "6d@500,100"
    left, right = (300, 700) if first else (700, 300)
    pair = [bust[0], other[0]] if first else [other[0], bust[0]]
    table.show(f"{row(pair, 500)} {dealer}", pictures=10)
    table.show(f"{row(bust[:1], left)} {row(other[:1], right)} {dealer}", pictures=10)
    table.show(f"{row(bust[:2], left)} {row(other[:1], right)} {dealer}", pictures=10)
    table.show(f"{row(bust[:2], left)} {row(other, right)} {dealer}", pictures=10)
    table.show(f"{row(bust, left)} {row(other, right)} {dealer}", pictures=10)
    table.show(f"{row(other, 500)} {dealer}", pictures=10)
    assert labels(table.show(f"{row([*other, then], 500)} {dealer}", pictures=10)) == [then[:-1]]
    assert len(on_the_table(table.events)) == 7


@pytest.mark.parametrize("gone", [5, 10, 40])
@pytest.mark.parametrize("backwards", [True, False])
@pytest.mark.parametrize("bust", [["4d", "8c", "Kh"], ["Qd", "3h", "Kd"]])
def test_a_bust_split_hand_that_was_covered_comes_to_light_card_by_card(bust, backwards, gone):
    """Something lay over my hands and the dealer's card. Nothing has moved, so what lies there is what lay there."""
    table, others = Table(), "Aco@60,300 9so@80,300"
    first = [f"{c}p@{200 + 40 * n},400" for n, c in enumerate(bust)]
    second, dealer = f"{bust[0][:-1]}sp@560,400", "6hd@500,100"
    table.show(f"{bust[0]}p@460,400", pictures=8)
    table.show(f"{bust[0]}p@460,400 {dealer} {others}", pictures=8)
    table.show(f"{bust[0]}p@460,400 {second.split('@')[0]}@500,400 {dealer} {others}", pictures=8)
    for n in (1, 2, 3):
        table.show(" ".join([*first[:n], second, dealer, others]), pictures=8)
    before = len(table.events)
    table.show(others, pictures=gone)
    covered = [*first, second]
    covered = covered[::-1] if backwards else covered
    for n in range(1, 5):
        table.show(" ".join([*covered[:n], others]), pictures=15)
    table.show(" ".join([*covered, dealer, others]), pictures=45)
    assert len(on_the_table(table.events)) == 7
    assert gone == 40 or table.events[before:] == []


@pytest.mark.parametrize("between", [0, 5, 30])
@pytest.mark.parametrize("pictures", [5, 30])
@pytest.mark.parametrize(
    "first", [["9c", "Jc"], ["9d", "Js"], ["9c", "8d", "5h"], ["Ac", "8d", "9h"], ["9s", "8d", "9d"]]
)
def test_a_window_passes_from_one_split_hand_to_the_other(first, pictures, between):
    """Both begin with the same rank. Their suits tell that what lies there is the one that was covered first."""
    table, dealer = Table(), "8dd@500,100"
    one = " ".join(f"{c}p@{200 + 40 * n},400" for n, c in enumerate(first))
    other = f"{first[0][:-1]}hp@560,400"
    table.show(f"{first[0]}p@460,400 {other.split('@')[0]}@500,400 {dealer}", pictures=8)
    for n in range(1, len(first) + 1):
        table.show(" ".join([*one.split()[:n], other, dealer]), pictures=8)
    before = len(table.events)
    for _ in range(2):
        table.show(f"{other} {dealer}", pictures=pictures)
        table.show(dealer, pictures=between)
        table.show(f"{one} {dealer}", pictures=pictures)
        table.show(dealer, pictures=between)
    table.show(f"{one} {other} {dealer}", pictures=45)
    assert table.events[before:] == []


def test_a_split_hand_moves_over_and_gets_a_card_where_an_equal_one_lay():
    """The first hand was 2, A, J, K and is over. The second one, 2 and 8, moves over and gets a jack, which lands
    where the other jack was."""
    table = Table()
    table.show("2p@570,294 2p@650,294 9d@500,100", pictures=8)
    table.show("2p@570,294 2p@833,294 9d@500,100", pictures=8)
    second = "2p@833,294 8p@912,294 9d@500,100"
    table.show(f"2p@570,294 Ap@648,294 Jp@728,294 {second}", pictures=8)
    table.show(f"2p@570,294 Ap@648,294 Jp@728,294 Kp@570,402 {second}", pictures=8)
    table.show(second, pictures=18)
    before = [e.card_id for e in table.events if isinstance(e, CardSeen) and e.label in "28"]
    events = table.show("2p@694,294 Jp@728,294 9d@500,100")
    events += table.show("2p@611,294 8p@689,294 Jp@728,294 9d@500,100")
    events += table.show("2p@577,294 8p@655,294 Jp@728,294 9d@500,100")
    events += table.show("2p@570,294 8p@648,294 Jp@728,294 9d@500,100", pictures=8)
    assert labels(events) == ["J"]
    assert events[-1].joins in before
    assert rounds(table.events) == 0


@pytest.mark.parametrize("over", ["7p@566,293 2p@639,293 6p@712,293 Jp@566,359", "7p@566,293 2p@639,293"])
def test_the_second_split_hand_moves_over_and_gets_the_same_card_as_the_first(over):
    """The first hand began with 7 and 2 and is over. The other 7 takes its place and gets a 2 on the way, which looks
    as if the first hand were back."""
    table = Table()
    table.show("7p@566,293 7p@639,293 9d@500,100", pictures=8)
    table.show("7p@566,293 7p@829,293 9d@500,100", pictures=8)
    dealt = over.split()
    for n in range(2, len(dealt) + 1):
        table.show(" ".join(dealt[:n]) + " 7p@829,293 9d@500,100", pictures=8)
    _, second = (e.card_id for e in table.events if isinstance(e, CardSeen) and e.label == "7")
    table.show("7p@829,293 9d@500,100", pictures=6)
    table.show("7p@707,293 2p@882,198 9d@500,100")
    table.show("7p@603,293 2p@678,278 9d@500,100")
    table.show("7p@569,293 2p@639,293 9d@500,100")
    events = table.show("7p@566,293 2p@639,293 9d@500,100", pictures=20)
    assert labels(events) == ["2"]
    assert events[-1].joins == second
    assert labels(table.show("7p@566,293 2p@639,293 3p@712,293 9d@500,100", pictures=5)) == ["3"]
    assert rounds(table.events) == 0


def test_the_next_card_appears_at_once_where_the_second_ace_lay_before_the_split():
    """So something can be seen there, while the ace has already come to rest at its new place."""
    table = Table()
    table.show("Ap@266,433 Ap@346,433 9d@500,100", pictures=8)
    table.still_there = lambda card: card.label == "A"
    events = table.show("Ap@266,433 Ap@561,433 9d@500,100", pictures=3)
    assert [type(e) for e in events] == [HandsLayout]
    assert labels(table.show("Ap@266,433 Ap@561,433 9p@346,433 9d@500,100", pictures=5)) == ["9"]


def test_a_third_ace_beside_a_covered_one_is_new():
    table = Table()
    table.show("Ap@266,433 Ap@346,433 9d@500,100", pictures=8)
    table.still_there = lambda card: card.label == "A"
    assert labels(table.show("Ap@266,433 Ap@426,433 9d@500,100", pictures=20)) == ["A"]


def test_a_split_hand_that_was_covered_is_back_before_the_other_one():
    """Nothing has moved. Something had covered both of my hands, and it goes away from left to right."""
    table = Table()
    table.show("7p@566,293 7p@639,293 9d@500,100", pictures=8)
    table.show("7p@566,293 7p@829,293 9d@500,100", pictures=8)
    table.show("7p@566,293 2p@639,293 6p@712,293 7p@829,293 9d@500,100", pictures=8)
    table.show("9d@500,100", pictures=6)
    table.show("7p@566,293 2p@639,293 9d@500,100", pictures=6)
    assert table.show("7p@566,293 2p@639,293 6p@712,293 7p@829,293 9d@500,100", pictures=20) == []


def test_my_hand_is_cleared_while_the_round_goes_on():
    table = Table()
    table.show(ROUND + " 7o@100,300 8o@120,300", pictures=3)
    table.show("9d@500,100 7o@100,300 8o@120,300", pictures=15)
    events = table.show("9d@500,100 5d@520,100 7o@100,300 8o@120,300", pictures=15)
    assert labels(events) == ["5"]
    assert rounds(table.events) == 0
    table.seconds(1.0)
    assert rounds(table.events) == 1
    assert labels(table.show("10p@500,400", pictures=3)) == ["10"]


def test_a_lone_upcard_that_is_covered_for_a_moment_does_not_end_the_round():
    table = Table()
    table.show(ROUND, pictures=3)
    table.seconds(1.0, "9d@500,100")
    assert table.seconds(1.0) == []
    assert table.seconds(1.0, "9d@500,100") == []


@pytest.mark.parametrize("others", ["", "9o@900,300 9o@920,300", "9o@900,300 9o@920,300 4o@100,300"])
def test_the_dealers_only_card_comes_to_light_again_after_my_hand_was_cleared(others):
    """It is still the last round, whatever other players have on the table. So it is not the next upcard."""
    table = Table()
    table.show(f"{others} 10p@480,400 6p@520,400 8p@560,400 Kd@500,80", pictures=10)
    table.show(f"{others} Kd@500,80", pictures=12)
    assert rounds(table.seconds(2, others)) == 1
    [back] = table.show(f"{others} Kd@500,80", pictures=20)
    assert isinstance(back, RoundGoesOn) and back.twice == ()
    table.show("", pictures=20)
    table.show("7o@900,300", pictures=10)
    table.show("7o@900,300 10p@480,400", pictures=10)
    table.show("7o@900,300 10p@480,400 4d@500,80", pictures=10)
    after = table.events[table.events.index(back) :]
    assert labels(after) == ["7", "10", "4"]
    assert rounds(after) == 1
    assert not [e for e in after if isinstance(e, CardRetracted)]


def test_my_cards_that_are_covered_at_the_top_stay_mine():
    """A badge or a chip over the upper part of some of my cards cuts their ranks short, as short as the ranks of
    other players' small cards. It is still my cards that lie there, and they are counted once.
    """
    table = Table()
    mine = [card("6p@420,400"), card("10p@500,400"), card("Ap@580,400")]
    dealer = card("9d@500,100")
    table.look([*mine, dealer], 5)
    low = [replace(c, box=Rect(c.box.x, c.box.y + 4, c.box.w, c.box.h - 4)) for c in mine[1:]]
    table.look([mine[0], *low, dealer], 10)
    table.look([*mine, dealer], 10)
    assert not [e for e in table.events if isinstance(e, CardRetracted)]
    assert sorted(labels(table.events)) == ["10", "6", "9", "A"]


def test_my_covered_cards_stay_mine_where_other_players_have_small_ones():
    table = Table()
    mine = [card("6p@420,400"), card("10p@500,400"), card("Ap@580,400")]
    rest = [card("9d@500,100"), card("5p@100,400~"), card("8p@120,400~")]  # theirs, in my box by place
    table.look([*mine, *rest], 5)  # at first their cards are taken for mine, until the two sizes show
    assert sorted(labels(table.events)) == ["10", "5", "5", "6", "8", "8", "9", "A"]
    low = [replace(c, box=Rect(c.box.x, c.box.y + 4, c.box.w, c.box.h - 4)) for c in mine[1:]]
    assert table.look([mine[0], *low, *rest], 10) == []
    assert table.look([*mine, *rest], 10) == []


@pytest.mark.parametrize("which", range(5))
@pytest.mark.parametrize("gone", [0, 3], ids=["", "after a gap"])
@pytest.mark.parametrize("misread", [False, True], ids=["", "misread"])
@pytest.mark.parametrize(
    "grown",
    [
        (0, 0, 0, 0.65),
        (-0.1, -0.1, -0.1, 0.65),
        (0, 0, 0.2, 0.4),
        (0.1, 0.25, 0.1, 0),
        (0, 0.4, 0, 0),
        (0.2, 0, -0.3, 0.3),
    ],
    ids=[
        "its suit",
        "its suit, blurred",
        "the pointer below it",
        "the pointer above it",
        "the pointer on top",
        "the pointer beside it",
    ],
)
def test_a_rank_that_is_joined_with_something_is_still_the_same_card(grown, misread, gone, which):
    """The next card's shadow can join a rank with its suit, and so can the mouse pointer. A small card of another player
    then looked as high as mine. So it was counted once more, or as the other rank that it looked like."""
    table = Table()
    cards = [
        card("6p@420,400"),
        card("10p@500,400"),
        card("9d@500,100"),
        card("5p@100,400~"),
        card("8p@120,400~"),
    ]
    table.look(cards, 15)
    box = cards[which].box
    left, up, right, down = (share * box.h for share in grown)
    larger = Rect(
        round(box.x - left), round(box.y - up), round(box.w + left + right), round(box.h + up + down)
    )
    label = "4" if misread else cards[which].label
    joined = replace(cards[which], box=larger, label=label, candidates=((label, 0.98), ("Q", 0.02)))
    for _ in range(2):
        assert table.look([c for c in cards if c is not cards[which]], gone) == []
        assert table.look([joined if c is cards[which] else c for c in cards], 15) == []
        assert table.look(cards, 15) == []


# The first card of another player lies beside mine, and no other small one is near.
BESIDE_MINE = ("6p@420,400", "10p@500,400", "9d@500,100", "5p@100,400~", "8p@120,400~")


@pytest.mark.parametrize("height", [18, 19, 20, 21, 23, 26])
def test_another_players_rank_that_is_joined_with_its_suit_beside_my_cards_stays_his(height):
    """The shadow of the next card joins them. Together they can look just as high as one of mine, but what the rank
    seems to have grown by has been there before."""
    table = Table()
    rest = [card(c) for c in BESIDE_MINE]
    his = card("Kp@620,400~")
    table.look(rest, 15)
    assert [(e.label, e.zone) for e in table.look([*rest, his], 15)] == [("K", Zone.OTHER)]
    table.unchanged = lambda known, place: known.label == "K" and place.y >= 414
    joined = replace(his, box=Rect(620, 400, 9, height))
    for _ in range(2):
        assert table.look([*rest, joined], 15) == []
        assert table.look([*rest, his], 3) == []


@pytest.mark.parametrize("height", [16, 17, 23, 26])
def test_another_players_rank_that_the_pointer_touches_beside_my_cards_stays_his(height):
    """Mine is as high as the others of my hand when all of it shows, and not any higher or lower."""
    table = Table()
    rest = [card(c) for c in BESIDE_MINE]
    his = card("Kp@620,400~")
    table.look(rest, 15)
    table.look([*rest, his], 15)
    table.unchanged = lambda known, place: False
    joined = replace(his, box=Rect(620, 400, 9, height))
    for _ in range(2):
        assert table.look([*rest, joined], 15) == []
        assert table.look([*rest, his], 3) == []


@pytest.mark.parametrize("label", ["Q", "J"])
@pytest.mark.parametrize("left", ["5o@80,400~ 8o@100,400~", "Jo@100,400~"])
def test_a_rank_with_a_tail_belongs_to_the_cards_that_it_lies_with_even_beside_my_box(left, label):
    """The hand of one player has moved to the left, and only its last card lies in my box still."""
    table = Table()
    mine, on_the_right = ("6p@420,400", "10p@500,400"), ("3p@700,400~",)
    rest = [card(c) for c in (*mine, "9d@500,100", *left.split(), *on_the_right)]
    last = card(f"{label}p@120,400~")
    table.look(rest, 15)
    seen = table.look([*rest, replace(last, box=Rect(120, 400, 10, 18))], 15)
    assert [(e.label, e.zone) for e in seen] == [(label, Zone.OTHER)]


def test_another_players_card_that_first_looked_like_one_of_mine_is_still_his():
    """It had landed under the mouse pointer. The two together looked like another rank, and as large as mine."""
    table = Table()
    rest = [card(c) for c in ("6p@420,400", "10p@500,400", "9d@500,100", "5p@100,400~", "8p@120,400~")]
    table.look(rest, 15)
    his = card("Kp@140,400~")
    joined = replace(his, box=Rect(143, 400, 12, 20), label="9", candidates=(("9", 0.955), ("Q", 0.045)))
    table.look([*rest, replace(joined, confidence=0.955)], 4)
    table.look([*rest, his], 30)
    assert ("K", Zone.OTHER) in on_the_table(table.events)
    assert len(on_the_table(table.events)) == 6


@pytest.mark.parametrize("higher", [0, 5])
@pytest.mark.parametrize("was, now", [("J", "J"), ("4", "4"), ("4", "K")])
def test_another_players_card_is_his_where_one_of_mine_lay_in_the_last_round(was, now, higher):
    """The table shows the next round at once, without an animation. The dealer's card happens to have the same rank."""
    table = Felt()
    table.show(f"8d@296,109 7d@345,109 6p@141,225 Qp@168,225 {was}p@195,225", pictures=15)
    his = [card(f"{rank}o@{x},{225 - higher}~") for rank, x in (("2", 184), (now, 198), ("3", 212))]
    his = [replace(c, box=replace(c.box, h=13)) for c in his]
    table.look([*his, card("8d@296,109"), card("9p@296,225"), card("Kp@346,225")], 15)
    assert rounds(table.events) == 1
    last = on_the_table(table.events)[5:]
    assert sorted(label for label, zone in last if zone is Zone.PLAYER) == ["9", "K"]
    assert sorted(label for label, zone in last if zone is Zone.OTHER) == sorted(["2", "3", now])


def test_a_rank_that_is_joined_with_its_suit_as_the_table_turns_dark_is_still_the_same_card():
    """Behind a dialog, no card looks as it did. But this one was there in the last picture."""
    table = Table(still_there=lambda place: False)
    rest = [card("6p@420,400"), card("9d@500,100"), card("8p@120,400~")]
    table.look([*rest, card("5p@100,400~")], 15)
    assert table.look([*rest, replace(card("5p@100,400~"), box=Rect(100, 400, 10, 23))], 15) == []


@pytest.mark.parametrize("reads", ["7", "3"])
@pytest.mark.parametrize("wide", [80, 45], ids=["as wide as before", "narrower"])
@pytest.mark.parametrize("cut", [0, 7], ids=["the lower part", "the upper part"])
def test_my_card_of_which_something_covers_a_part_is_not_another_players(cut, wide, reads):
    """What is left of its rank is as high as the ranks of his small cards, and may look like another one."""
    table = Table()
    cards = [
        card("6p@420,400"),
        card("7p@500,400"),
        card("9d@500,100"),
        card("5p@100,400~"),
        card("8p@120,400~"),
    ]
    table.look(cards, 15)
    left = replace(
        card(f"{reads}p@500,400"), box=Rect(500, 400 + cut, 14, 13), face=Rect(496, 396 + cut, wide, 105)
    )
    for _ in range(2):
        assert table.look([cards[0], left, *cards[2:]], 15) == []
        assert table.look(cards, 15) == []


@pytest.mark.parametrize("steps", [[], [0.3, 0.6, 0.85]], ids=["at once", "step by step"])
@pytest.mark.parametrize(
    "theirs", ["5p@300,400~ 2p@320,400~", "5o@900,400 2o@920,400"], ids=["small", "beside my box"]
)
def test_my_split_hand_may_come_to_lie_where_another_players_cards_were_taken_away(theirs, steps):
    table = Partly()
    rest = "9d@500,100 4p@200,300~ 6p@220,300~"
    table.show(f"8p@500,400 8p@520,400 {rest} {theirs}", pictures=15)
    table.show(f"8p@500,400 8p@520,400 {rest}", pictures=10)
    there, zone = (300, "p") if "~" in theirs else (900, "o")
    for way in steps:
        x = round(500 + way * (there - 500))
        table.show(f"8{'p' if x < 800 else 'o'}@{x},400 8p@520,400 {rest}")
    table.show(f"8{zone}@{there},400 8p@520,400 {rest}", pictures=15)
    table.show(f"8{zone}@{there},400 Jp@540,400 8p@520,400 {rest}", pictures=15)
    table.show(f"8{zone}@{there},400 K{zone}@{there + 20},400 Jp@540,400 8p@520,400 {rest}", pictures=15)
    mine = sorted(label for label, zone in on_the_table(table.events) if zone is Zone.PLAYER)
    others = sorted(label for label, zone in on_the_table(table.events) if zone is Zone.OTHER)
    assert (mine, others) == (["8", "8", "J", "K"], ["2", "4", "5", "6"])


def test_a_rank_that_was_misread_while_its_tail_was_covered_is_corrected():
    table = Table()
    rest = [card("6p@420,400"), card("9d@500,100")]
    misread = replace(card("10p@500,400"), confidence=0.9, candidates=(("10", 0.9), ("Q", 0.1)))
    table.look([*rest, misread], 15)
    seen = table.look([*rest, replace(card("Qp@500,400"), box=Rect(500, 400, 14, 25))], 30)
    assert [e.label for e in seen if isinstance(e, CardRelabelled)] == ["Q"]


def test_cards_that_grow_step_by_step_are_measured_again():
    """Another player's next card is as large as mine were at first. It is still not mine."""
    table = Table()
    places = {"6p": (420, 20), "10p": (500, 20), "9d": (500, 20), "5p": (100, 14), "8p": (120, 14)}

    def drawn(share: float) -> list[SeenCard]:
        cards = []
        for text, (x, high) in places.items():
            one = card(f"{text}@{x},{100 if text == '9d' else 400}{'~' if high == 14 else ''}")
            cards.append(replace(one, box=Rect(one.box.x, one.box.y, one.box.w, round(share * high))))
        return cards

    table.look(drawn(1), 15)
    for n in range(16):
        table.look(drawn(1 + 0.03 * n), 5)
    places["3p"] = (140, 14)
    table.look(drawn(1.45), 15)
    assert on_the_table(table.events)[-1] == ("3", Zone.OTHER)


def test_the_upper_one_of_two_cards_at_one_place_is_known_by_its_rank():
    """The next small card has come to lie on the last one. Then the mouse pointer joins its rank with its suit."""
    table = Partly()
    rest, under = "6p@420,400 9d@500,100 ", "5p@100,400~ 8p@118,400~ 3p@136,400~"
    table.show(rest + under, pictures=15)
    table.show(rest + "7p@137,400~", under=under, pictures=15)
    assert labels(table.events)[-1] == "7"
    joined = replace(card("7p@137,400~"), box=Rect(137, 400, 10, 23))
    assert table.look([card("6p@420,400"), card("9d@500,100"), joined], 15) == []


def test_a_card_of_the_last_round_stays_what_it_was_when_something_joins_its_rank():
    """I have my next cards, and another player's old ones still lie there."""
    table = Table()
    old = [card("5p@100,400~"), card("8p@120,400~")]
    table.look([card("6p@420,400"), card("10p@500,400"), card("9d@500,100"), *old], 15)
    table.look(old, 45)
    new = [card("3p@420,400"), card("Kd@500,100"), card("2p@500,400")]
    for n in range(3):
        table.look([*new[: n + 1], *old], 10)
    assert table.tracker._leftovers
    joined = replace(old[1], box=Rect(120, 400, 10, 23))
    assert table.look([*new, old[0], joined], 15) == []


@pytest.mark.parametrize("theirs", ["", "5p@100,400~ 8p@120,400~"], ids=["alone", "others have small cards"])
@pytest.mark.parametrize("covered", ["the upper part", "the lower part"])
def test_my_card_whose_rank_is_cut_short_at_first_is_counted_once(theirs, covered):
    """Cut short, it looks like a small card of another player. When all of it shows, it is mine, and not another one."""
    table = Table()
    rest = [card("6p@420,400"), card("9d@500,100"), *(card(c) for c in theirs.split())]
    table.look(rest, 15)
    mine = card("7p@500,400")
    x, y, w, h = mine.box.x, mine.box.y, mine.box.w, mine.box.h
    cut = Rect(x, y + (6 if covered == "the upper part" else 0), w, h - 6)
    table.look([*rest, replace(mine, box=cut)], 15)
    table.look([*rest, mine], 15)
    assert sorted(label for label, _ in on_the_table(table.events)) == sorted(c.label for c in [*rest, mine])
    assert my_hands(table) == [["6", "7"]]


def test_split_hands_that_are_drawn_smaller_stay_mine():
    """A table may draw the hands of a split smaller. A card that was half covered until then, and so seemed
    narrow, must not keep the height that its rank had before: beside it, the others would look like the small cards
    of other players.
    """

    def drawn(label: str, x: float, size: float = 1.0, *, visible: float = 1.0) -> SeenCard:
        rank = Rect(round(x), 400, round(size * 14), round(size * 20))
        face = Rect(round(x) - 4, 396, round(size * visible * WIDTH), round(size * HEIGHT))
        return SeenCard(rank, label, 0.98, Zone.PLAYER, ((label, 0.98),), face=face)

    table, dealer = Table(), card("9d@400,100")
    table.look([drawn("10", 360, visible=0.4), drawn("6", 392), dealer], 8)
    table.look([], 20)
    events = table.look([drawn("8", 360, visible=0.4), drawn("8", 392), dealer], 8)
    events += table.look([drawn("8", 220, 0.75), drawn("8", 520, 0.75), dealer], 15)
    first = [drawn("8", 220, 0.75, visible=0.4), drawn("3", 244, 0.75)]
    events += table.look([*first, drawn("8", 520, 0.75), dealer], 15)
    second = [drawn("8", 520, 0.75, visible=0.4), drawn("10", 544, 0.75)]
    events += table.look([*first, *second, dealer], 20)
    assert not [e for e in events if isinstance(e, CardRetracted)]
    counted = [(e.label, e.zone) for e in events if isinstance(e, CardSeen)]
    mine = [(label, Zone.PLAYER) for label in ("10", "3", "8", "8")]
    assert sorted(counted, key=str) == sorted([*mine, ("9", Zone.DEALER)], key=str)


def drawn(label: str, x: float, size: float = 1.0, *, visible: float = 1.0, tail: float = 1.0) -> SeenCard:
    """A card in my row at a table that draws its cards at several sizes. A J or a Q reads ``tail`` times as high."""
    high = size * 20 * (tail if label in ("J", "Q") else 1)
    face = Rect(round(x) - 4, 396, round(size * visible * WIDTH), round(size * HEIGHT))
    rank = Rect(round(x), 400, round(size * 14), round(high))
    return SeenCard(rank, label, 0.98, Zone.PLAYER, ((label, 0.98),), face=face)


@pytest.mark.parametrize("theirs", ["", "2p@100,400~ Ap@114,400~"], ids=["alone", "others have small cards"])
@pytest.mark.parametrize("size", [0.8, 0.75, 0.7])
@pytest.mark.parametrize("dealt", ["3 10", "J 4", "5 Q", "J Q"])
@pytest.mark.parametrize("pair", ["8", "J", "Q"])
@pytest.mark.parametrize("tail", [1.1, 1.3])
def test_split_hands_that_are_drawn_smaller_stay_mine_with_a_j_or_a_q_in_them(
    tail, pair, dealt, size, theirs
):
    """Its tail makes such a J look as high as the dealer's cards. So what lay beside it looked like the small cards of
    another player. And where others do have small cards, all my split hands looked like theirs.
    """

    def mine(label: str, x: float, size: float = 1.0, visible: float = 1.0) -> SeenCard:
        return drawn(label, x, size, visible=visible, tail=tail)

    table, rest = Table(), [card("9d@400,100"), *map(card, theirs.split())]
    table.look([mine(pair, 360, 1, 0.4), mine(pair, 392), *rest], 10)
    assert counted(table.events) == {pair: "player", "9": "dealer"} | dict.fromkeys(
        "2A" if theirs else "", "other"
    )
    table.events.clear()
    table.look([mine(pair, 220, size), mine(pair, 520, size), *rest], 15)
    left, right = dealt.split()
    first = [mine(pair, 220, size, 0.4), mine(left, 220 + 32 * size, size)]
    table.look([*first, mine(pair, 520, size), *rest], 15)
    second = [mine(pair, 520, size, 0.4), mine(right, 520 + 32 * size, size)]
    table.look([*first, *second, *rest], 20)
    assert not [e for e in table.events if isinstance(e, CardRetracted)]
    assert [(e.label, str(e.zone)) for e in table.events if isinstance(e, CardSeen)] == [
        (left, "player"),
        (right, "player"),
    ]


@pytest.mark.parametrize("pair", ["8", "Q"])
@pytest.mark.parametrize("theirs", ["", "2p@100,400~ Ap@114,400~"], ids=["alone", "others have small cards"])
def test_a_pair_that_becomes_smaller_while_it_slides_apart_stays_mine(theirs, pair):
    table, rest = Table(), [card("9d@400,100"), *map(card, theirs.split())]
    table.look([drawn(pair, 360, visible=0.4), drawn(pair, 392), *rest], 10)
    table.events.clear()
    for n in range(1, 7):
        size = 1 - 0.3 * n / 7
        table.look([drawn(pair, 360 - 20 * n, size), drawn(pair, 392 + 20 * n, size), *rest])
    table.look([drawn(pair, 220, 0.7), drawn(pair, 532, 0.7), *rest], 15)
    assert [type(e) for e in table.events] == [HandsLayout]


def test_a_pair_that_is_drawn_smaller_further_over_stays_mine():
    """Both cards come from places that are closer to the left one of the two hands."""
    table, rest = Table(), [card("9d@400,100"), card("2p@100,400~"), card("Ap@114,400~")]
    table.look([drawn("8", 360, visible=0.4), drawn("8", 392), *rest], 10)
    table.events.clear()
    table.look([drawn("8", 420, 0.75), drawn("8", 620, 0.75), *rest], 15)
    assert [type(e) for e in table.events] == [HandsLayout]


def test_split_hands_that_are_drawn_smaller_do_not_make_the_large_cards_of_others_mine():
    """Nobody has small cards at this table, so one of that size in my row says nothing."""
    table, rest = Table(), [card("9d@400,100"), card("5o@800,400"), card("Ko@820,400")]
    table.look([drawn("8", 360, visible=0.4), drawn("8", 392), *rest], 10)
    table.look([drawn("8", 220, 0.7), drawn("8", 520, 0.7), *rest], 10)
    split = [drawn("8", 220, 0.7, visible=0.4), drawn("J", 242, 0.7, tail=1.3), drawn("8", 520, 0.7)]
    table.look([*split, *rest], 10)
    table.events.clear()
    table.look([*split, *rest, card("3o@840,400")], 10)
    table.seconds(2)
    table.look([card("6p@400,400"), card("Ao@800,400")], 10)
    assert [(e.label, str(e.zone)) for e in table.events if isinstance(e, CardSeen)] == [
        ("3", "other"),
        ("6", "player"),
        ("A", "other"),
    ]


@pytest.mark.parametrize("label", ["J", "Q"])
def test_a_card_of_the_dealers_with_a_tail_changes_nothing_while_my_split_hands_are_drawn_smaller(label):
    """The whole table seemed to be drawn larger, so which cards were small was forgotten, and all of those were counted
    once more as mine."""
    table = Table()
    table.seconds(1, "10p@360,400 6p@392,400 9d@400,100 5p@100,400~ Kp@114,400~")
    table.seconds(2)
    rest = [card("4d@400,100"), card("2p@100,400~"), card("Ap@114,400~")]
    table.look([drawn("7", 360, visible=0.4), drawn("7", 392), *rest], 10)
    split = [drawn("7", 220, 0.75), drawn("7", 520, 0.75)]
    table.look([*split, *rest], 15)
    table.events.clear()
    table.look([*split, *rest, with_rank(f"{label}d@420,100", 26)], 40)
    assert [(type(e), e.label, e.zone) for e in table.events] == [(CardSeen, label, Zone.DEALER)]


def test_a_small_card_of_another_player_is_not_mine_because_one_of_mine_is_out_of_sight():
    """Something lies over my 8, and then somebody else gets one. Or has had one all the time."""
    table = Table()
    there = "9d@500,100 4p@300,400~"
    table.seconds(1, f"8p@440,400 {there}")
    table.seconds(2, there)
    eight = table.seconds(1, f"{there} 8p@314,400~")
    assert [(e.label, e.zone) for e in eight] == [("8", Zone.OTHER)]
    there += " 8p@314,400~ 5p@460,400"
    assert labels(table.seconds(1, f"8p@440,400 {there}")) == ["5"]
    assert table.seconds(0.9, there) == []


def test_another_players_card_says_in_which_hand_it_lies():
    """Then the app can tell whether that player acts before me or after me."""
    table = Table()
    table.show("7o@100,300 9o@700,300 9d@500,100", pictures=3)
    [ten, six] = table.show("7o@100,300 10o@120,300 9o@700,300 6o@720,300 9d@500,100", pictures=3)
    seven, nine = (e for e in table.events[:3] if e.zone is Zone.OTHER)
    assert (seven.joins, nine.joins) == (None, None)
    assert (ten.joins, six.joins) == (seven.card_id, nine.card_id)


def laid_out(hands: dict[str, Sequence[str]], step: int, centred: bool) -> str:
    """The hands as a table lays them out that centres each of them, or begins each at the same place. ``o`` and
    ``o2`` are two other players."""
    places = {"p": (500, 400), "d": (500, 100), "o": (150, 300), "o2": (150, 180)}
    cards = []
    for seat, hand in hands.items():
        x, y = places[seat]
        x -= (len(hand) - 1) * step // 2 if centred else 40
        cards += [f"{c}{seat[0]}@{x + step * n},{y}" for n, c in enumerate(hand)]
    return " ".join(cards)


def cleared_card_by_card(
    hands: dict[str, list[str]], step: int, centred: bool, taken: Sequence[int], pictures: int
) -> Table:
    """One hand after the other is taken off the table card by card, the first card or the last one: ``taken`` says it
    for each card in turn, again and again. Each time what is left of the hand is laid out anew."""
    table, turns = Felt(), itertools.cycle(taken)
    hands = {zone: list(cards) for zone, cards in hands.items()}
    table.show(laid_out(hands, step, centred), pictures=15)
    for cards in hands.values():
        while cards:
            cards.pop(next(turns))
            table.show(laid_out(hands, step, centred), pictures=pictures)
    table.seconds(3)
    return table


@pytest.mark.parametrize("pictures", [1, 3, 6, 15, 25])
@pytest.mark.parametrize("step", [20, 40, 90])
@pytest.mark.parametrize(("centred", "taken"), [(True, -1), (True, 0), (False, 0)])
@pytest.mark.parametrize(
    "hands",
    [
        {"p": ["10s", "6h", "3c"], "d": ["9d", "Qc"]},
        {"d": ["9d", "Qc"], "p": ["10s", "6h", "3c"]},
        {"p": ["Kd", "Jc"], "d": ["Jc", "6s", "2d"]},
        {"p": ["2h", "4c", "7s", "5d"], "d": ["4s", "2h", "7d", "Ah", "3s"]},
        {"p": ["9h", "Jc"], "d": ["5s", "10d"], "o": ["7d", "4h", "Qc"]},
        {"o": ["Js", "9h"], "p": ["9h", "Jc"], "d": ["5s", "10d"]},
        {"p": ["9h", "Jc"], "d": ["5s", "10d"], "o": ["3d", "3c"]},
        {"p": ["9h", "Jc"], "d": ["5s", "10d"], "o": ["3d", "3c", "3h"]},
    ],
    ids=lambda hands: " ".join(f"{zone}{'.'.join(cards)}" for zone, cards in hands.items()),
)
def test_cards_that_move_over_while_others_are_taken_away_are_no_new_ones(
    hands, centred, taken, step, pictures
):
    table = cleared_card_by_card(hands, step, centred, [taken], pictures)
    assert sorted(labels(table.events)) == sorted(c[:-1] for cards in hands.values() for c in cards)
    assert not [e for e in table.events if isinstance(e, CardRetracted)]
    assert rounds(table.events) == 1


@pytest.mark.parametrize("pictures", [3, 6])
@pytest.mark.parametrize("step", [20, 90])
@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("taken", list(itertools.product([0, -1], repeat=4)))
@pytest.mark.parametrize(
    "hands",
    [
        {"p": ["As", "As", "Jh", "As", "4d"], "d": ["8h", "6d", "Qs"]},
        {"p": ["10c", "4d", "7c"], "d": ["6s", "3c", "3d", "6c"]},
        {"p": ["Ac", "4s", "3h"], "d": ["6c", "8d", "As", "Ah", "Kh"]},
    ],
    ids=lambda hands: "".join(c[:-1] for cards in hands.values() for c in cards),
)
def test_equal_cards_in_a_hand_that_is_taken_away_card_by_card(hands, taken, centred, step, pictures):
    table = cleared_card_by_card(hands, step, centred, taken, pictures)
    assert sorted(labels(table.events)) == sorted(c[:-1] for cards in hands.values() for c in cards)
    assert not [e for e in table.events if isinstance(e, CardRetracted)]
    assert rounds(table.events) == 1


@pytest.mark.parametrize("pictures", [3, 6])
@pytest.mark.parametrize("step", [20, 40, 90])
@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("taken", list(itertools.product([0, -1], repeat=3)))
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (["6d", "2c"], ["6s", "2c", "9c"]),
        (["7h", "4d"], ["7c", "4s", "Kd"]),
        (["8h", "9d", "3s"], ["8d", "9c"]),
        (["8h", "8d"], ["8d", "Kc"]),
    ],
)
def test_split_hands_that_are_taken_away_card_by_card(first, second, taken, centred, step, pictures):
    """When nothing is left of the first one, the second one takes the middle."""

    def row(hand: Sequence[str], middle: int) -> str:
        start = middle - (len(hand) - 1) * step // 2 if centred else middle - 40
        return " ".join(f"{c}p@{start + step * n},400" for n, c in enumerate(hand))

    table, dealer, turns = Felt(), "5d@500,100 Kd@520,100", itertools.cycle(taken)
    table.show(f"{row([first[0], second[0]], 500)} {dealer}", pictures=10)
    hands = [first[:1], second[:1]]
    table.show(f"{row(hands[0], 300)} {row(hands[1], 700)} {dealer}", pictures=10)
    for hand, cards in zip(hands, (first, second), strict=True):
        for c in cards[1:]:
            hand.append(c)
            table.show(f"{row(hands[0], 300)} {row(hands[1], 700)} {dealer}", pictures=10)
    for hand in hands:
        while hand:
            hand.pop(next(turns))
            left = [h for h in hands if h]
            middles = (300, 700) if len(left) == 2 else (500,)
            table.show(" ".join([*map(row, left, middles), dealer]), pictures=pictures)
    table.seconds(3)
    assert sorted(labels(table.events)) == sorted(["5", "K", *(c[:-1] for c in first + second)])
    assert not [e for e in table.events if isinstance(e, CardRetracted)]
    assert rounds(table.events) == 1


@pytest.mark.parametrize("pictures", [3, 6, 9, 20])
@pytest.mark.parametrize("bare", [0, 3, 20])
def test_a_card_of_another_suit_is_not_one_of_the_split_hand_that_was_taken_away_last(pictures, bare):
    """It would have moved to the middle, where there is only one hand. All the ranks that are dealt first lay there
    in the last round, too."""
    table, dealer = Table(), "7hd@460,80 6hd@480,80 10cd@500,80"
    one, other = "Kdp@260,400 Jcp@280,400", "Kcp@680,400 Qsp@700,400"
    table.show("Kdp@460,400 Kcp@480,400 7hd@460,80", pictures=10)
    table.show("Kdp@260,400 Kcp@680,400 7hd@460,80", pictures=10)
    table.show(f"{one} {other} 7hd@460,80", pictures=10)
    table.show(f"{one} {other} {dealer}", pictures=10)
    for left in (f"{one} {other}", one, ""):
        table.show(left, pictures=pictures)
    table.show("", pictures=bare)
    dealt = ""
    for c in ("Ksp@460,400", "6hd@460,80", "Khp@480,400", "10cd@480,80", "8dd@500,80"):
        dealt += f" {c}"
        table.show(dealt, pictures=10)
    seen = labels(table.events)
    assert sorted(seen[:7]) == ["10", "6", "7", "J", "K", "K", "Q"]
    assert seen[7:] == ["K", "6", "K", "10", "8"]
    assert rounds(table.events) == 1


def test_a_card_of_another_suit_is_not_one_whose_hand_has_closed_up():
    """The hand is laid closer together, until only its first and its last card can be read. Both threes are that once,
    one after the other. So it looks as if two cards had been taken away, and the 3 had moved."""
    table, others = Table(), "2cp@500,400 10cp@520,400 8cd@500,100 3co@700,300 7ho@730,300"
    table.show(f"2do@100,300 3ho@130,300 Aso@160,300 10ho@190,300 {others}", pictures=8)
    table.show(f"2do@100,300 10ho@170,300 {others}")
    events = table.show(f"2do@100,300 3so@200,300 {others}", pictures=10)
    assert labels(events) == ["3"]


def test_the_next_card_of_a_closed_up_hand_comes_to_lie_where_the_last_but_one_was():
    """A slow computer takes only five pictures a second. The hand is laid closer together, until only its last card can
    be read, and moves over for each new one."""
    table, others = Table(every=0.2), "7cp@660,400 10cp@760,400 Kcd@660,100 9ho@480,300 7do@514,300"
    table.show(f"3co@260,300 5do@293,300 3so@326,300 {others}", pictures=4)
    table.show(f"3co@260,300 5do@293,300 3so@326,300 5do@418,274 {others}")
    table.show(f"3co@260,300 5do@293,300 3so@326,300 5do@359,300 {others}")
    assert labels(table.show(f"5do@334,300 {others}")) == ["5"]
    table.show(f"7do@360,300 {others}")
    table.show(f"7do@329,300 {others}")
    table.show(f"7do@327,300 {others}", pictures=10)
    assert counts(table.events, Zone.OTHER) == ["3", "3", "5", "5", "7", "7", "9"]


@pytest.mark.parametrize("pictures", range(3, 24, 2))
@pytest.mark.parametrize("step", [20, 90])
@pytest.mark.parametrize(("centred", "taken"), [(True, -1), (True, 0), (False, 0), (False, -1)])
@pytest.mark.parametrize("longest", ["o", "o2"])
def test_old_cards_of_other_players_are_taken_away_one_by_one_after_the_round(
    longest, centred, taken, step, pictures
):
    """The round is over as soon as my cards and the dealer's have been gone for a while. What still lies there then
    is old, wherever it moves."""
    others = [["Jd", "4h", "3c"], ["3s", "9h"]]
    hands = {"p": ["9h", "Jc"], "d": ["5s", "10d"]}
    hands |= dict(zip(["o", "o2"], others if longest == "o" else others[::-1], strict=True))
    table = cleared_card_by_card(hands, step, centred, [taken], pictures)
    assert sorted(labels(table.events)) == ["10", "3", "3", "4", "5", "9", "9", "J", "J"]
    assert rounds(table.events) == 1


def test_another_players_hand_that_stays_longer_is_not_counted_again():
    table = Table()
    table.show(ROUND + " 7o@100,300 8o@120,300", pictures=3)
    table.seconds(3.0, "7o@100,300 8o@120,300")
    assert rounds(table.events) == 1
    table.seconds(1.0)
    table.show("3o@100,300", pictures=3)
    assert sorted(labels(table.events)) == ["10", "3", "6", "7", "8", "9"]


def test_a_card_dealt_where_an_old_one_of_another_player_still_lay_a_moment_ago():
    table = Table()
    table.show(ROUND + " 7o@100,300 8o@120,300", pictures=3)
    table.seconds(3.0, "7o@100,300 8o@120,300")
    assert labels(table.show("Ko@100,300", pictures=5)) == ["K"]
    assert labels(table.show("Ko@100,300 10p@500,400", pictures=5)) == ["10"]


def test_a_card_that_seemed_to_be_an_old_one_of_another_player_gets_company():
    """The first card of a new hand can have the same rank as the old one that lay there. An old hand gets no more
    cards, so the next one tells."""
    table = Table()
    table.show(ROUND + " 7o@100,300 8o@120,300", pictures=5)
    table.seconds(3.0, "7o@100,300 8o@120,300")
    assert rounds(table.events) == 1
    assert labels(table.show("7o@100,300", pictures=10)) == []
    assert labels(table.show("7o@100,300 10p@500,400", pictures=10)) == ["10"]
    events = table.show("7o@100,300 Ko@120,300 10p@500,400", pictures=10)
    assert labels(events) == ["7", "K"]
    assert events[1].joins == events[0].card_id


def test_an_old_card_of_another_player_that_stays_while_others_get_new_ones():
    table = Table()
    table.show(ROUND + " 7o@100,300 8o@120,300 4o@250,300", pictures=5)
    table.seconds(3.0, "7o@100,300 8o@120,300 4o@250,300")
    dealt = table.show("7o@100,300 8o@120,300 4o@250,300 2o@400,300", pictures=10)
    dealt += table.show("7o@100,300 8o@120,300 4o@250,300 2o@400,300 10p@500,400", pictures=10)
    assert labels(dealt) == ["2", "10"]


@pytest.mark.parametrize(("old", "new", "counted"), [("7s", "7h", ["7"]), ("7s", "7s", []), ("7", "7", [])])
def test_another_suit_shows_that_it_is_not_the_old_card_of_another_player(old, new, counted):
    """Mine and the dealer's have been gone for a moment when the next deal takes the place of the last old cards."""
    table = Table()
    others = f"{old}o@100,300 8co@120,300"
    table.show(f"{ROUND} {others}", pictures=8)
    table.show(others, pictures=10)
    events = table.seconds(3, f"{new}o@100,300")
    assert labels(events) == counted
    assert rounds(events) == 1


# --------------------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------------------


def split_table() -> Table:
    table = Table()
    table.show("8p@460,400", pictures=5)
    table.show("8p@415,400 9d@500,100", pictures=5)
    table.show("8p@415,400 8p@505,400 9d@500,100", pictures=20)  # far apart, but one hand
    return table


def test_a_pair_is_one_hand_however_far_apart_its_cards_lie():
    table = split_table()
    assert not any(isinstance(e, HandsLayout) for e in table.events)
    first, second = [e for e in table.events if isinstance(e, CardSeen) and e.zone is Zone.PLAYER]
    assert second.joins == first.card_id


def test_a_split_is_reported_before_the_cards_dealt_to_the_new_hands():
    table = split_table()
    first, second = [e.card_id for e in table.events if isinstance(e, CardSeen) and e.zone is Zone.PLAYER]
    events = table.show("8p@300,400 8p@620,400 9d@500,100", pictures=6)
    assert events == [HandsLayout(((first,), (second,)))]
    [three] = table.show("8p@300,400 3p@390,400 8p@620,400 9d@500,100", pictures=6)
    [ten] = table.show("8p@300,400 3p@390,400 8p@620,400 10p@710,400 9d@500,100", pictures=6)
    [two] = table.show("8p@300,400 3p@390,400 2p@480,400 8p@620,400 10p@710,400 9d@500,100", pictures=6)
    assert (three.joins, ten.joins, two.joins) == (first, second, three.card_id)


@pytest.mark.parametrize(
    ("left", "right", "covered"),
    [
        ("2hp@200,400 7hp@290,400 2dp@380,400 10hp@470,400", "2sp@560,400 Qcp@650,400 10hp@740,400", 2),
        ("Kcp@150,400 Kcp@240,400", "Kcp@350,400 5hp@440,400", 1),
        ("7hp@150,400 6dp@240,400 7hp@330,400", "7sp@420,400 7dp@530,400 6cp@620,400", 2),
    ],
)
@pytest.mark.parametrize("known", [True, False])
def test_split_hands_that_look_like_one_that_has_moved_are_still_where_they_were(left, right, covered, known):
    """What can be seen of both of them would fit one that lies further right. But all of it lies where it lay."""
    table = Table()
    first, second = left.split()[0], right.split()[0]
    table.show(f"{first.split('@')[0]}@460,400 9d@500,100", pictures=8)
    table.show(f"{first.split('@')[0]}@460,400 {second.split('@')[0]}@500,400 9d@500,100", pictures=8)
    table.show(f"{first} {second} 9d@500,100", pictures=8)
    for n in range(2, 5):
        table.show(" ".join([*left.split()[:n], second, "9d@500,100"]), pictures=8)
    for n in range(2, 5):
        table.show(" ".join([left, *right.split()[:n], "9d@500,100"]), pictures=8)
    cards = count(table.events)
    table.covered = under(Rect(0, 0, 2000, 1000)) if known else None
    table.show("", pictures=10)
    edge = int(left.split()[covered].split("@")[1].split(",")[0]) if covered < len(left.split()) else 0
    table.covered = under(Rect(0, 0, edge - 10, 1000)) if known else None
    for pictures in (10, 30):
        table.show(" ".join([*left.split()[covered:], right, "9d@500,100"]), pictures=pictures)
        assert count(table.events) == cards
    table.covered = None
    table.show(f"{left} {right} 9d@500,100", pictures=30)
    assert count(table.events) == cards


@pytest.mark.parametrize(
    ("left", "right", "known"),
    [
        ("5p@150,400 Kp@240,400", "5p@380,400 Kp@470,400 Kp@560,400", True),
        ("5p@150,400 Kp@240,400", "5p@380,400 Kp@470,400 Kp@560,400", False),
        ("5p@150,400 Kp@240,400", "5p@380,400 Kp@470,400", True),
        ("5p@150,400 Kp@240,400", "5p@380,400 Kp@470,400", False),
        (
            "5p@150,400",
            "5p@380,400 Kp@470,400",
            True,
        ),  # this looks as if the left one had moved and got a king
    ],
)
@pytest.mark.parametrize("pictures", [3, 5, 12])
def test_a_window_that_goes_from_one_split_hand_to_the_other_moves_none_of_them(left, right, known, pictures):
    """The left one begins like the right one. So it seemed to lie where the right one was, which was over."""
    table = Table()
    table.show("5p@460,400", pictures=8)
    table.show("5p@460,400 9d@500,100", pictures=8)
    table.show("5p@460,400 5p@500,400 9d@500,100", pictures=8)
    for n in range(1, 3):
        table.show(" ".join([*left.split()[:n], "5p@380,400 9d@500,100"]), pictures=8)
    for n in range(2, 4):
        table.show(" ".join([left, *right.split()[:n], "9d@500,100"]), pictures=8)
    cards = count(table.events)
    for left_out, window in ((left, Rect(300, 0, 2000, 1000)), (right, Rect(0, 0, 340, 1000))):
        table.covered = under(window) if known else None
        table.show(f"{left_out} 9d@500,100", pictures=pictures)
    table.covered = None
    table.show(f"{left} {right} 9d@500,100", pictures=30)
    assert count(table.events) == cards


@pytest.mark.parametrize("bit_by_bit", [False, True])
@pytest.mark.parametrize(
    "others", ["9d@500,100", "7o@900,300 8o@920,300", "9d@500,100 7o@900,300 8o@920,300"]
)
def test_a_split_hand_that_goes_together_with_cards_of_others_has_not_moved(others, bit_by_bit):
    """It has one card, which could have moved to the place of the other hand and got a second one there. But a card of
    somebody else has gone at the same time. So a window covers them."""
    around = "9d@500,100 7o@900,300 8o@920,300"
    table = Table()
    for cards in (
        "3p@460,400",
        "3p@460,400 3p@500,400",
        "3p@200,400 3p@560,400",
        "3p@200,400 Kp@240,400 3p@560,400",
    ):
        table.show(f"{cards} {around}", pictures=8)
    table.show(f"3p@560,400 {others}", pictures=30)
    if bit_by_bit:
        table.show("3p@200,400", pictures=5)
    table.show("3p@200,400 Kp@240,400", pictures=10)
    table.show(f"3p@200,400 Kp@240,400 3p@560,400 {around}", pictures=30)
    assert count(table.events) == ["3", "3", "7", "8", "9", "K"]
    assert rounds(table.events) == 0


@pytest.mark.parametrize("between", ["", "7o@900,300 8o@920,300"])
@pytest.mark.parametrize("left", ["3p@560,400", "3p@560,400 9d@500,100 7o@900,300 8o@920,300"])
@pytest.mark.parametrize(
    "hand",
    [
        "3p@200,400 Kp@240,400",
        "3p@200,400 6p@240,400 4p@280,400",
        "3p@200,400 6p@240,400 4p@280,400 Kp@320,400",
    ],
)
def test_a_split_hand_that_comes_to_light_card_by_card_is_not_the_other_one(hand, left, between):
    """A window lay over it, and then over the other one. What turns up first is an equal card."""
    around = "9d@500,100 7o@900,300 8o@920,300"
    table, cards = Table(), hand.split()
    for mine in ("3p@460,400", "3p@460,400 3p@500,400", "3p@200,400 3p@560,400"):
        table.show(f"{mine} {around}", pictures=8)
    for n in range(2, len(cards) + 1):
        table.show(f"{' '.join(cards[:n])} 3p@560,400 {around}", pictures=8)
    dealt = [*count(table.events)]
    table.show(left, pictures=60)
    table.show(between, pictures=5)
    for n in range(1, len(cards) + 1):
        table.show(f"{' '.join(cards[:n])} {between}", pictures=10)
    table.show(f"{hand} 3p@560,400 {around}", pictures=30)
    assert count(table.events) == dealt
    assert rounds(table.events) == 0


@pytest.mark.parametrize("pictures", [5, 15])
@pytest.mark.parametrize("others", ["", "7o@60,300 8o@80,300 "])
def test_cards_that_were_seen_before_the_others_came_to_light_are_not_left_over(others, pictures):
    """The end of my second hand could be seen for a moment. Then the 2 at its beginning was taken for that at its end,
    and so its 9 for another one. When the whole table is there again, every card of it is known, and there is no
    place for one more."""
    mine = ["2p@200,400", "2p@560,400", "9p@650,400", "2p@740,400"]
    table = Table()
    for cards in ("2p@460,400", "2p@460,400 2p@550,400", *(" ".join(mine[:n]) for n in (2, 3, 4))):
        table.show(f"{others}{cards} Qd@500,100", pictures=8)
    dealt = [*count(table.events)]
    table.show("", pictures=90)
    table.show("9p@650,400 2p@740,400", pictures=5)
    for n in range(5):
        table.show(others + " ".join(mine[:n]) + (" Qd@500,100" if n > 1 else ""), pictures=pictures)
    table.show(f"{others}{' '.join(mine)} Qd@500,100", pictures=45)
    assert count(table.events) == dealt
    assert rounds(table.events) == sum(isinstance(e, RoundGoesOn) for e in table.events) == 1


@pytest.mark.parametrize("others", ["", " 7o@900,300 8o@920,300"])
def test_a_window_that_comes_from_one_split_hand_to_the_other_over_all_of_the_table_moves_none(others):
    """Where the first one lay there are two cards, like those of the other one after it has moved there and got its
    second card. But in between the dealer's card was out of sight together with it."""
    around = f"9d@500,100{others}"
    table = Table()
    for cards in (
        "3p@460,400",
        "3p@460,400 3p@500,400",
        "3p@200,400 3p@560,400",
        "3p@200,400 Kp@240,400 3p@560,400",
    ):
        table.show(f"{cards} {around}", pictures=8)
    dealt = [*count(table.events)]
    table.show(f"3p@560,400 {around}", pictures=60)
    table.show("", pictures=5)
    table.show(f"3p@200,400 Kp@240,400 {around}", pictures=60)
    table.show(f"3p@200,400 Kp@240,400 3p@560,400 {around}", pictures=30)
    assert count(table.events) == dealt
    assert rounds(table.events) == 0


def test_a_card_that_covers_all_of_one_split_hand_belongs_to_that_hand():
    """Three and four hands stand so close that a new card can hide every other rank of its hand."""
    table = split_table()
    table.show("8p@300,400 8p@620,400 9d@500,100", pictures=6)
    table.show("8p@300,400 3p@340,400 8p@620,400 9d@500,100", pictures=6)
    [two] = table.show("8p@300,400 3p@340,400 8p@620,400 2p@660,400 9d@500,100", pictures=6)
    events = table.show("8p@300,400 3p@340,400 10p@690,400 9d@500,100", pictures=8)  # over the 8 and the 2
    [ten] = [e for e in events if isinstance(e, CardSeen)]
    assert ten.joins == two.card_id


def test_a_card_that_covers_all_of_a_split_hand_joins_it_although_the_next_hand_is_near():
    """A long hand is fanned so tightly that the newest card leaves nothing of the others to be read."""
    table = split_table()
    table.show("8p@300,400 8p@500,400 9d@500,100", pictures=6)
    table.show("8p@300,400 3p@335,400 8p@500,400 9d@500,100", pictures=6)
    [two] = table.show("8p@300,400 3p@335,400 2p@370,400 8p@500,400 9d@500,100", pictures=6)
    [five] = table.show("5p@398,400 8p@500,400 9d@500,100", pictures=8)
    assert five.joins == two.card_id


def test_a_split_hand_that_stays_is_not_given_a_card_of_a_hand_that_is_split_again():
    """While my second hand is split again, neither of its cards can be read for a moment. The first card of my
    first hand is covered by then. What comes to rest between the two hands is not that card."""
    table = split_table()
    table.show("8p@300,400 8p@460,400 9d@500,100", pictures=8)
    table.show("8p@300,400 5p@340,400 8p@460,400 9d@500,100", pictures=6)
    table.show("5p@340,400 6p@380,400 8p@460,400 9d@500,100", pictures=6)  # covers the 8 of the first hand
    table.show("5p@340,400 6p@380,400 8p@460,400 8p@500,400 9d@500,100", pictures=6)
    table.show("5p@340,400 6p@380,400 9d@500,100", pictures=3)  # the two fly apart
    events = table.show("5p@340,400 6p@380,400 8p@420,400 8p@560,400 9d@500,100", pictures=14)
    assert labels(events) == []
    [layout] = [e for e in events if isinstance(e, HandsLayout)]
    assert [len(hand) for hand in layout.hands] == [3, 1, 1]


def test_the_one_readable_card_of_a_tight_fan_is_followed_when_a_hand_moves_into_its_place():
    """Of a hand only the last card can be read. Then the hands shift, and the one on the left comes to lie where
    the others were."""
    table = Table()
    table.show("8p@300,507 8p@388,507 9d@500,100", pictures=8)
    table.show("8p@300,507 8p@500,507 9d@500,100", pictures=8)
    table.show("8p@300,507 8p@500,507 3p@540,507 9d@500,100", pictures=8)
    table.show("8p@300,507 8p@500,507 3p@540,507 2p@580,507 9d@500,100", pictures=8)
    table.show("8p@300,507 8p@500,507 3p@540,507 2p@580,507 9p@620,507 9d@500,100", pictures=8)
    table.show("8p@300,507 6p@340,507 8p@500,507 3p@540,507 2p@580,507 9p@620,507 9d@500,100", pictures=8)
    table.show(
        "8p@300,507 6p@340,507 5p@380,507 8p@500,507 3p@540,507 2p@580,507 9p@620,507 9d@500,100", pictures=8
    )
    assert [[c.label for c in h.cards] for h in table.tracker._my_hands()] == [
        ["8", "6", "5"],
        ["8", "3", "2", "9"],
    ]
    table.show("8p@300,507 6p@340,507 5p@380,507 9p@620,507 9d@500,100", pictures=20)
    before = len(labels(table.events))
    table.show("8p@420,507 6p@460,507 5p@500,507 9p@700,507 9d@500,100", pictures=10)
    assert labels(table.events)[before:] == []


def test_a_pair_split_as_soon_as_it_was_counted_is_two_hands():
    """Their distance side by side was never measured, but no hand is spread this far."""
    table = Table()
    table.show("8p@400,507 8p@488,507 9d@500,100", pictures=3)
    table.show("8p@290,507 8p@600,507 9d@500,100", pictures=10)
    assert [len(h.cards) for h in table.tracker._my_hands()] == [1, 1]
    table.show("8p@290,507 3p@340,507 8p@600,507 9d@500,100", pictures=8)
    assert [[c.label for c in h.cards] for h in table.tracker._my_hands()] == [["8", "3"], ["8"]]


def test_a_card_where_a_moved_and_covered_one_was_last_seen_is_a_new_card():
    """The next card of its hand has landed left of that place, so it does not lie there any more."""
    table = Table()
    table.show("10p@500,507 9d@500,100", pictures=8)
    table.show("9d@500,100", pictures=20)
    table.show("3p@460,507 9d@500,100", pictures=8)
    table.show("3p@460,507 4p@504,507 9d@500,100", pictures=30)
    assert labels(table.events) == ["10", "9", "3", "4"]
    assert not any(isinstance(e, CardRelabelled) for e in table.events)


# Two cards of another player, and a banner that covers their ranks. What it leaves of the picture of the king looks like
# a seven.
WITH_KING, LEFT_OF_KING = f"{ROUND} Ko@100,300 Jo@124,300", f"{ROUND} 7o@108,340"


def test_what_looks_like_a_rank_on_the_face_of_a_covered_card_is_no_card():
    table = Table()
    table.show(WITH_KING, pictures=10)
    table.covered = lambda place: place.box.y == 300
    table.unchanged = lambda card, place: place.y == 340
    assert table.show(LEFT_OF_KING, pictures=15) == []
    assert table.show(WITH_KING, pictures=15) == []


def test_a_card_dealt_onto_a_covered_one_is_counted():
    """The place on which it lies has changed since."""
    table = Table()
    table.show(WITH_KING, pictures=10)
    table.covered = lambda place: place.box.y == 300
    table.unchanged = lambda card, place: False
    assert labels(table.show(LEFT_OF_KING, pictures=5)) == ["7"]


def test_a_card_that_lay_on_another_when_that_was_covered_is_counted():
    """It had just landed, so the picture of the card below shows it."""
    table = Table()
    table.show(WITH_KING, pictures=10)
    table.show(f"{WITH_KING} 7o@108,340")
    table.covered = lambda place: place.box.y == 300
    table.unchanged = lambda card, place: True
    assert labels(table.show(LEFT_OF_KING, pictures=5)) == ["7"]


def test_what_is_left_to_see_of_a_covered_last_card_is_not_another_card():
    """It reads as another rank, and its corner seems to lie a little further right. Nothing has flown in."""
    table = Table()
    table.show("8p@400,507 10p@430,507 9d@500,100", pictures=30)
    table.show("8p@400,507 Kp@434,507 9d@500,100", pictures=30)
    assert labels(table.events) == ["8", "9", "10"]


def test_what_is_left_to_see_of_a_card_under_another_is_not_another_card():
    table = Table()
    table.show("8p@400,507 10p@430,507 9d@500,100", pictures=30)
    table.show("8p@400,507 Kp@434,507 Ap@460,507 9d@500,100", pictures=30)  # an ace lies over the ten now
    assert labels(table.events) == ["8", "9", "10", "A"]


def test_what_is_left_to_see_of_a_covered_last_card_is_not_another_card_in_a_longer_hand():
    """The other cards have not stirred, so the hand has not made room for a new one."""
    table = Table()
    table.show("8p@370,507 2p@400,507 10p@430,507 9d@500,100", pictures=30)
    table.show("8p@370,507 2p@400,507 Kp@434,507 9d@500,100", pictures=30)
    assert labels(table.events) == ["8", "9", "2", "10"]


@pytest.mark.parametrize("missed", [1, 2, 3])
def test_the_card_that_covers_a_remnant_may_be_missed_for_a_picture(missed):
    table = Table()
    table.show("8p@340,507 2p@370,507 10p@430,507 9d@500,100", pictures=30)
    table.show("8p@340,507 2p@370,507 Kp@434,507 Ap@460,507 9d@500,100", pictures=2)
    table.show("8p@340,507 2p@370,507 Kp@434,507 9d@500,100", pictures=missed)  # the ace is not found
    table.show("8p@340,507 2p@370,507 Kp@434,507 Ap@460,507 9d@500,100", pictures=30)
    assert labels(table.events) == ["8", "9", "2", "10", "A"]


def test_a_card_that_flies_in_is_counted_even_with_a_card_lying_to_its_right():
    """It lands where a covered card lay. What lies to its right does not make it a remnant of that one."""
    table = Table()
    table.show("10o@400,400 9d@500,100", pictures=14)
    table.show("5o@430,400 9d@500,100", pictures=14)  # the ten is out of sight under the five
    for place in ("520,330", "460,370"):
        table.show(f"5o@430,400 Ao@{place} 9d@500,100")
    table.show("Ao@403,400 5o@430,400 9d@500,100", pictures=30)
    assert sorted(labels(table.events)) == ["10", "5", "9", "A"]


def test_a_card_laid_on_the_last_one_of_a_closed_up_hand_is_a_new_card():
    """Its flight was not seen. The rest of the hand is out of sight, so the hand has closed up, and the card lies
    a little further right than the one it covers."""
    table = Table()
    table.show("8p@400,507 8p@424,507 9d@500,100", pictures=8)
    table.show("8p@300,507 8p@500,507 9d@500,100", pictures=10)
    table.show("8p@300,507 8p@500,507 6p@530,507 5p@560,507 9d@500,100", pictures=30)
    table.show("8p@300,507 2p@564,507 9d@500,100", pictures=30)
    assert labels(table.events)[-1] == "2"
    assert not any(isinstance(e, CardRelabelled) for e in table.events)


@pytest.mark.parametrize("other_hand", ["", "10p@200,507 "])
@pytest.mark.parametrize("before", ["8p@300,507 2p@340,507", "8p@300,507 2p@330,507 4p@355,507"])
def test_a_card_laid_exactly_on_the_last_one_of_a_closed_up_hand_is_a_new_card(before, other_hand):
    """Its flight was not seen, and it is the only card of the hand that can still be read. But the card that was read
    there for certain has not turned into another one."""
    table = Partly()
    table.show(f"{other_hand}{before} 3p@380,507 9d@500,100", pictures=10)
    table.show(f"{other_hand}7p@381,507 9d@500,100", under="8p@300,507 2p@320,507 3p@360,507", pictures=10)
    assert labels(table.events)[-1] == "7"
    assert rounds(table.events) == 0


def test_an_equal_card_right_of_the_last_one_is_not_the_one_that_is_covered_by_it():
    """Without animation my ten moved to the left and went under the five. Since then nobody knows where exactly it lies,
    but it is not to the right of the five."""
    table = Partly()
    table.show("10p@477,400 9d@500,100", pictures=10)
    table.show("5p@437,400 9d@500,100", under="10p@397,400", pictures=10)
    table.show("5p@430,400 10p@469,400 9d@500,100", under="10p@391,400", pictures=10)
    assert labels(table.events) == ["10", "9", "5", "10"]
    assert rounds(table.events) == 0


@pytest.mark.parametrize("rank", ["Q", "5"])
def test_a_covered_card_that_can_be_seen_in_part_lies_still_although_the_next_one_moves(rank):
    """Another player's cards lie on the first of my split hands. In the second a queen lies on a queen, or a five on a
    five, and a four on that one. When the three comes, the four moves a little to the left and covers a bit more.
    Then my first hand gets such a card, too."""
    table = Partly()
    first, second = f"{rank}p@300,400", f"{rank}p@742,400"
    table.show(f"{rank}p@400,400 9d@500,100", pictures=5)
    table.show(f"{rank}p@400,400 {rank}p@420,400 9d@500,100", pictures=5)
    table.show(f"{first} {rank}p@700,400 9d@500,100", pictures=10)
    table.show(f"{rank}p@700,400 {second} 9d@500,100", under=first, pictures=10)
    table.show(f"{rank}p@700,400 {second} 4p@780,400 9d@500,100", under=first, pictures=10)
    there = f"{rank}p@700,400 4p@774,400 3p@814,400 9d@500,100"
    table.show(there, under=f"{first} {second}", pictures=20)
    table.show(f"{rank}p@340,400 {there}", under=f"{first} {second}", pictures=10)
    assert labels(table.events) == [rank, "9", rank, rank, "4", "3", rank]
    assert my_hands(table) == [[rank, rank], [rank, rank, "4", "3"]]


def test_a_covered_card_has_not_gone_to_another_hand_while_the_cards_on_it_lie_still():
    """Another player's cards lie on the ten of my first hand, and a four and a three on the queen of the second one.
    Nothing can be seen of either. Then the first hand gets a queen, too."""
    table = Partly()
    table.show("10p@400,400 9d@500,100", pictures=5)
    table.show("10p@400,400 Qp@420,400 9d@500,100", pictures=5)
    table.show("10p@300,400 Qp@700,400 9d@500,100", pictures=10)
    table.show("Qp@700,400 4p@740,400 9d@500,100", pictures=10)
    table.show("4p@740,400 3p@780,400 9d@500,100", pictures=20)
    table.show("Qp@340,400 4p@740,400 3p@780,400 9d@500,100", pictures=15)
    assert labels(table.events) == ["10", "9", "Q", "4", "3", "Q"]
    assert my_hands(table) == [["10", "Q"], ["Q", "4", "3"]]


def test_a_card_that_stops_on_its_way_to_my_hand_does_not_show_where_that_lies():
    """My ten has just moved over to make room, which could still be another ten. Then the eight that comes stops for
    a while, far above it."""
    table = Partly()
    table.show("10p@400,400 9d@500,100", pictures=30)
    table.show("10p@455,400 9d@500,100", pictures=5)
    table.show("10p@455,400 8p@540,150 9d@500,100", pictures=12)
    table.show("10p@455,400 8p@490,400 9d@500,100", pictures=10)
    assert on_the_table(table.events) == [("10", Zone.PLAYER), ("9", Zone.DEALER), ("8", Zone.PLAYER)]


def cards(text: str) -> list[SeenCard]:
    """A card with a "!" is read almost surely, but not as surely as one that is read right."""
    chances = {"!": 0.955, "": 0.98}
    read = []
    for c in text.split():
        plain = card(c.removesuffix("!"))
        sure = chances["!" if c.endswith("!") else ""]
        read.append(replace(plain, confidence=sure, candidates=((plain.label, sure), ("Q", 1 - sure))))
    return read


def test_a_card_that_landed_under_the_pointer_is_corrected_once_it_can_be_read():
    """As long as the pointer is near it, the right rank is read, too, but without being sure of it."""
    table = Table()
    rest = [card("9d@500,100"), card("7p@300,400"), card("6p@320,400")]
    table.look(rest, 10)
    table.look([*rest, card("3p@340,400")], 4)
    hit = card("8p@340,400")
    assert table.look([*rest, replace(hit, confidence=0.87, candidates=(("8", 0.87), ("3", 0.13)))], 20) == []
    now = table.look([*rest, replace(hit, confidence=0.999, candidates=(("8", 0.999), ("3", 0.001)))], 5)
    assert [(type(e), e.label) for e in now] == [(CardRelabelled, "8")]


def test_two_sure_pictures_of_another_rank_do_not_change_a_card():
    table = Table()
    rest = [card("9d@500,100"), card("7p@300,400"), card("8p@320,400")]
    table.look(rest, 10)
    doubtful = replace(rest[2], label="3", confidence=0.87, candidates=(("3", 0.87), ("8", 0.13)))
    table.look([*rest[:2], doubtful], 20)
    sure = replace(doubtful, confidence=0.999, candidates=(("3", 0.999), ("8", 0.001)))
    assert table.look([*rest[:2], sure], 2) == []
    assert table.look([*rest[:2], doubtful], 1) == []
    assert table.look(rest, 10) == []


@pytest.mark.parametrize("gives", [0, 10], ids=["stays", "moves over"])
@pytest.mark.parametrize("covered", ["7", "6", "nothing"])
def test_a_misread_card_is_no_new_one_when_its_hand_makes_room_later(covered, gives):
    """What is read at its place had been there long before the hand moved for the next card, and covered others."""
    table = Table()
    dealer, hand = "9d@500,100", [card("7p@300,400"), card("6p@320,400")]
    table.look([card(dealer), *hand], 10)
    table.look([card(dealer), *hand, card("3p@340,400")], 4)
    table.look([card(dealer), *hand, card("8p@340,400")], 30)
    left = [c for c in [*hand, card("8p@340,400")] if c.label != covered]
    for share, place in ((0.5, "640,300"), (1, "480,350"), *[(1, f"{360 - gives},400")] * 20):
        moved = [replace(c, box=Rect(round(c.box.x - share * gives), 400, 14, 20)) for c in left]
        table.look([card(dealer), *moved, card(f"Kp@{place}")])
    assert rounds(table.events) == 0
    mine = sorted(label for label, zone in on_the_table(table.events) if zone is Zone.PLAYER)
    assert mine == ["3", "6", "7", "K"]


@pytest.mark.parametrize("zone", ["d", "p"])
@pytest.mark.parametrize("wrongly", [4, 6, 10, 15])
def test_a_hit_card_that_is_misread_at_first_is_one_card(zone, wrongly):
    """The hand has made room for this very card, so that is no sign of another one on it."""
    table = Table()
    others = {"d": "10p@500,400 6p@520,400", "p": "9d@500,100"}[zone]
    table.show(f"{others} 8{zone}@300,507 2{zone}@321,507", pictures=10)
    for x, place in ((295, "700,300"), (290, "520,400"), (288, "330,507")):
        table.look(cards(f"{others} 8{zone}@{x},507 2{zone}@{x + 21},507 A{zone}@{place}!"))
    table.look(cards(f"{others} 8{zone}@288,507 2{zone}@309,507 A{zone}@330,507!"), pictures=wrongly)
    table.show(f"{others} 8{zone}@288,507 2{zone}@309,507 4{zone}@330,507", pictures=30)
    assert sorted(label for label, where in on_the_table(table.events) if where is ZONES[zone]) == [
        "2",
        "8",
        "A",
    ]
    assert [e.label for e in table.events if isinstance(e, CardRelabelled)] == ["4"]


@pytest.mark.parametrize("rightly", [0, 1, 2, 5, 9])
def test_a_hit_card_that_is_misread_until_the_next_one_comes_is_one_card(rightly):
    """The dealer draws two cards. The first one is read right just before the hand makes room for the second one, or as
    it does."""
    table = Table()
    mine = "10p@500,400 6p@520,400"
    table.show(f"{mine} 9d@300,100 2d@321,100", pictures=10)
    table.look(cards(f"{mine} 9d@288,100 2d@309,100 Ad@330,100!"), pictures=8)
    table.show(f"{mine} 9d@288,100 2d@309,100 4d@330,100", pictures=rightly)
    for x, place in ((283, "700,40"), (279, "520,70"), (277, "350,97")):
        table.show(f"{mine} 9d@{x},100 2d@{x + 21},100 4d@{x + 42},100 Jd@{place}")
    table.show(f"{mine} 9d@277,100 2d@298,100 4d@319,100 Jd@340,100", pictures=30)
    assert len(on_the_table(table.events)) == 6
    assert [e.label for e in table.events if isinstance(e, CardRelabelled)] == ["4"]
    assert rounds(table.events) == 0


def test_a_last_card_that_reads_as_another_one_when_something_covers_the_others_is_the_same():
    """A banner lies over my hand, and leaves a piece of its last card."""
    table = Partly()
    table.show("8p@300,507 2p@340,507 3p@380,507 9d@500,100", pictures=10)
    table.covered = lambda place: place.box.y == 507 and place.box.x < 380
    table.show("7p@381,507 9d@500,100", pictures=40)
    assert labels(table.events) == ["8", "9", "2", "3"]
    assert rounds(table.events) == 0


@pytest.mark.parametrize("zone", ["p", "o"])
def test_what_is_left_to_see_of_a_covered_card_does_not_take_over_the_flight_of_the_card_on_it(zone):
    """A king lands on a ten, and what can still be seen of the ten reads as a king too."""
    table = Table()
    table.show(f"10{zone}@400,507 9d@500,100", pictures=14)
    for place in ("480,440", "450,480"):
        table.show(f"10{zone}@400,507 K{zone}@{place} 9d@500,100")
    table.show(f"10{zone}@400,507 K{zone}@432,507 9d@500,100")
    table.show(f"K{zone}@400,507 K{zone}@430,507 9d@500,100", pictures=30)
    assert sorted(labels(table.events)) == ["10", "9", "K"]


def test_a_covered_card_is_not_counted_again_when_its_hand_slides_as_an_equal_card_is_dealt_elsewhere():
    """Another player's ten is under an ace and reads as a king. The hand moves over, and another player gets an ace at
    the same time. The ace that was moved is no newcomer, so what is left to see of the ten stays the ten."""
    table = Table(still_there=lambda c: False)
    table.show(f"{ROUND} 10o@200,400", pictures=10)
    for place in ("280,350", "240,380"):
        table.show(f"{ROUND} 10o@200,400 Ao@{place}")
    table.show(f"{ROUND} Ko@204,400 Ao@236,400", pictures=6)
    assert count(table.events) == sorted(["10", "6", "9", "10", "A"])
    table.show(f"{ROUND} Ko@178,400 Ao@210,400 Ao@400,400", pictures=10)
    assert count(table.events) == sorted(["10", "6", "9", "10", "A", "A"])


def test_nor_when_the_card_on_it_moves_to_where_it_was_read():
    """The hand moves by about one card, so the ace comes to where the remnant was. It takes a moment until that
    place reads as an ace."""
    table = Table(still_there=lambda c: False)
    table.show(f"{ROUND} 10o@200,400", pictures=10)
    table.show(f"{ROUND} 10o@200,400 Ao@260,400")
    table.show(f"{ROUND} 10o@200,400 Ao@245,400")
    table.show(f"{ROUND} Ko@204,400 Ao@233,400", pictures=6)
    table.show(f"{ROUND} Ko@204,400 Ao@233,400 Ao@520,400")
    table.show(f"{ROUND} Ko@176,400 Ao@205,400 Ao@520,400", pictures=30)
    assert count(table.events) == sorted(["10", "6", "9", "10", "A", "A"])


@pytest.mark.parametrize("ahead, pictures_on_the_way", [(2, 0), (1, 1), (0, 2), (-2, 5)])
def test_nor_is_it_however_the_equal_card_is_timed(ahead, pictures_on_the_way):
    """The other ace turns up some pictures before the hand starts to move, or after, and the move takes a while."""
    table = Table(still_there=lambda c: False)
    table.show(f"{ROUND} 10o@200,400", pictures=10)
    table.show(f"{ROUND} 10o@200,400 Ao@260,400")
    table.show(f"{ROUND} 10o@200,400 Ao@245,400")
    table.show(f"{ROUND} Ko@204,400 Ao@233,400", pictures=4)
    start = max(ahead, 0)
    for picture in range(start + 40):
        since = picture - start
        steps = pictures_on_the_way + 1
        way = 0 if since < 0 else round(50 * min(since + 1, steps) / steps)
        other = " Ao@520,400" if since >= -ahead else ""
        table.show(f"{ROUND} Ko@{204 - way},400 Ao@{233 - way},400{other}")
    assert count(table.events) == sorted(["10", "6", "9", "10", "A", "A"])


def test_a_remnant_counted_while_its_cover_was_not_found_is_taken_back():
    """The hand moved over while the card on another player's ten was not found, so what was left to see of the ten
    was taken for a new card. When the cover is found again, it shows where the ten went."""
    table = Table()
    table.show(f"{ROUND} 10o@774,400", pictures=10)
    table.show(f"{ROUND} 6o@813,400", pictures=30)
    table.show(f"{ROUND} Ko@745,400", pictures=6)  # the six is not found, and the hand has moved
    table.show(f"{ROUND} Ko@745,400 6o@780,400 3o@813,400", pictures=20)
    assert count(table.events) == sorted(["10", "6", "9", "10", "6", "3"])


MISREAD = [("10", "K"), ("10", "Q"), ("10", "9"), ("8", "Q"), ("4", "A")]


def looking() -> Table:
    """It can compare the pictures of two cards."""
    table = Table()
    table.piece_of = piece_of
    return table


@pytest.mark.parametrize(("true", "reads"), MISREAD)
@pytest.mark.parametrize("zone", ["p", "o"])
@pytest.mark.parametrize("unread", [3, 6, 20])
def test_a_covered_card_is_the_same_whatever_it_reads_as_when_its_hand_moves(true, reads, zone, unread):
    """The card on top of it is not read for a while, so only the picture tells."""
    table, left = looking(), f"{reads}={true}{zone}"
    table.show(f"{true}{zone}@474,400 9d@500,100", pictures=10)
    table.show(f"6{zone}@507,400 9d@500,100", pictures=30)
    table.show(f"{left}@445,400 9d@500,100", pictures=unread)
    table.show(f"{left}@445,400 6{zone}@478,400 3{zone}@511,400 9d@500,100", pictures=30)
    assert count(table.events) == sorted([true, "9", "6", "3"])


@pytest.mark.parametrize(("true", "reads"), [("10", "K"), ("8", "Q")])
@pytest.mark.parametrize("zone", ["p", "o"])
@pytest.mark.parametrize("unread", [1, 2, 4, 8])
def test_a_card_that_lands_on_another_may_be_read_late(true, reads, zone, unread):
    """All that is read for a while is what it leaves of the ten, and that reads as what it is itself."""
    table, left = looking(), f"{reads}={true}{zone}"
    table.show(f"{true}{zone}@400,507 9d@500,100", pictures=14)
    for place in ("600,387", "490,452"):
        table.show(f"{true}{zone}@400,507 {reads}{zone}@{place} 9d@500,100")
    table.show(f"{left}@400,507 9d@500,100", pictures=unread)
    table.show(f"{left}@400,507 {reads}{zone}@433,507 9d@500,100", pictures=30)
    assert count(table.events) == sorted([true, "9", reads])


@pytest.mark.parametrize("zone", ["p", "o"])
@pytest.mark.parametrize("unread", [3, 4, 8])
@pytest.mark.parametrize("reads", ["K", "Q", "10"])
def test_nor_is_one_counted_again_in_a_longer_hand_that_moves(zone, unread, reads):
    table, left = looking(), f"{reads}=10{zone}" if reads != "10" else f"10{zone}"
    first = f"8{zone}@370,400 2{zone}@400,400"
    table.show(f"{first} 10{zone}@430,400 9d@500,100", pictures=20)
    moved = f"8{zone}@350,400 2{zone}@380,400 {left}@414,400"
    table.show(f"{moved} 9d@500,100", pictures=unread)  # the ace on top is not read yet
    table.show(f"{moved} A{zone}@440,400 9d@500,100", pictures=30)
    assert count(table.events) == sorted(["8", "2", "10", "A", "9"])


@pytest.mark.parametrize("left", ["K=10", "Q=8"])
@pytest.mark.parametrize("slide", [26, 50])
@pytest.mark.parametrize("unread", [1, 2, 3, 4])
@pytest.mark.parametrize("ahead", [-4, -1, 0, 1, 2, 4])
def test_nor_when_the_card_on_it_blurs_as_an_equal_one_is_dealt(left, slide, unread, ahead):
    """Another player gets an ace some pictures before the hand with the other ace starts to move, or after that."""
    table, true = looking(), left.split("=")[1]
    table.show(f"{ROUND} {true}o@200,400", pictures=10)
    for place in (260, 245):
        table.show(f"{ROUND} {true}o@200,400 Ao@{place},400")
    table.show(f"{ROUND} {left}o@204,400 Ao@233,400", pictures=6)
    start = max(ahead, 0)
    for picture in range(start + 40):
        since = picture - start
        way = 0 if since < 0 else round(slide * min(since + 1, unread + 1) / (unread + 1))
        ace = "" if 0 <= since < unread else f" Ao@{233 - way},400"
        other = " Ao@820,400" if since >= -ahead else ""
        table.show(f"{ROUND} {left}o@{204 - way},400{ace}{other}")
    assert count(table.events) == sorted(["10", "6", "9", true, "A", "A"])


def test_a_new_card_that_looks_otherwise_is_counted():
    """Only what shows a part of a known card is that one."""
    table = looking()
    table.show(f"{ROUND} 10o@774,400", pictures=10)
    table.show(f"{ROUND} 6o@807,400", pictures=30)
    table.show(f"{ROUND} 6o@807,400 Ko@860,400", pictures=10)
    assert count(table.events) == sorted(["10", "6", "9", "10", "6", "K"])


def test_a_card_dealt_onto_the_place_of_a_covered_one_is_not_taken_for_its_remnant():
    """It lies on top of the hand, not under the card that covered the other one."""
    table = Table()
    table.show(f"{ROUND} 10o@774,400", pictures=10)
    table.show(f"{ROUND} 6o@813,400", pictures=30)
    table.show(f"{ROUND} 6o@741,400", pictures=30)  # the hand moves over, and the ten goes along
    table.show(f"{ROUND} 6o@741,400 Ko@774,400", pictures=30)
    assert count(table.events) == sorted(["10", "6", "9", "10", "6", "K"])


@pytest.mark.parametrize(
    "flight, unread",
    [
        (("480,440", "450,480"), 1),  # not read as it touches down
        (("480,440", "450,480"), 2),
        (
            ("320,570", "360,540"),
            0,
        ),  # it comes from the lower left, and the remnant is nearer to where it was
    ],
)
@pytest.mark.parametrize("zone", ["p", "o"])
def test_a_remnant_does_not_keep_the_flight_of_the_card_that_landed_on_it(zone, flight, unread):
    """A king lands on a ten, and what can still be seen of the ten reads as a king too. The flight is followed to
    the remnant first. When the king turns up on top of it, it is the king that flew in."""
    table = Table()
    table.show(f"10{zone}@400,507 9d@500,100", pictures=14)
    for place in flight:
        table.show(f"10{zone}@400,507 K{zone}@{place} 9d@500,100")
    if unread:
        table.show(f"K{zone}@400,507 9d@500,100", pictures=unread)
    table.show(f"K{zone}@400,507 K{zone}@432,507 9d@500,100", pictures=30)
    assert sorted(labels(table.events)) == ["10", "9", "K"]


def test_another_players_card_is_followed_when_it_is_seen_sliding_a_long_step_over():
    """When I split, the seats beside me are moved along. Their covered cards say nothing about where to."""
    table = Table()
    table.seconds(1, "10o@300,400")
    table.seconds(1, "10o@300,400 9o@322,400")
    table.seconds(1, "10o@300,400 9o@322,400 5o@329,400")
    table.seconds(1, "5o@329,400")
    for x in (310, 290, 270):
        table.show(f"5o@{x},400")
    table.seconds(1, "5o@265,400")
    assert sorted(labels(table.events)) == ["10", "5", "9"]


def test_the_top_card_of_a_tight_fan_is_followed_when_the_fan_is_moved_over_at_once():
    """It landed on the others a moment before, so it was never seen to leave the table with them."""
    table = Table()
    table.show("8p@400,507 8p@424,507 9d@500,100", pictures=8)
    table.show("8p@360,507 8p@520,507 9d@500,100", pictures=10)
    table.show("8p@360,507 2p@384,507 8p@520,507 6p@544,507 9d@500,100", pictures=30)
    table.show("8p@360,507 2p@384,507 3p@568,507 9d@500,100", pictures=8)  # the 3 covers its hand
    table.show("8p@500,507 2p@524,507 3p@644,507 9d@500,100", pictures=30)  # the first hand takes its place
    assert labels(table.events) == ["8", "9", "8", "2", "6", "3"]


def test_a_card_where_a_hand_has_moved_on_from_is_a_new_card():
    """The hand was pushed along. What lies where its covered card was is not that card."""
    table = Table()
    table.show("8p@400,507 8p@424,507 9d@500,100", pictures=8)
    table.show("8p@360,507 8p@520,507 9d@500,100", pictures=10)
    first = "8p@360,507 2p@400,507 4p@440,507"
    table.show(f"{first} 8p@520,507 6p@544,507 3p@568,507 9d@500,100", pictures=30)
    table.show(f"{first} 3p@568,507 9d@500,100", pictures=20)  # it closes up: only its last card can be read
    table.show(f"{first} 3p@650,507 9d@500,100", pictures=12)
    table.show(f"{first} Jp@520,507 3p@650,507 9d@500,100", pictures=30)
    assert labels(table.events)[-1] == "J"
    assert not any(isinstance(e, CardRelabelled) for e in table.events)
    hands = [[c.label for c in h.cards] for h in table.tracker._my_hands()]
    assert hands == [["8", "2", "4", "J"], ["8", "6", "3"]]


def test_a_hand_has_moved_on_even_if_only_a_card_dealt_since_shows_it():
    """The card that moved was dealt when the others of its hand could no longer be read."""
    table = Table()
    table.show("8p@400,507 8p@424,507 9d@500,100", pictures=8)
    table.show("8p@360,507 8p@520,507 9d@500,100", pictures=10)
    first = "8p@360,507 2p@400,507 4p@440,507"
    table.show(f"{first} 8p@520,507 6p@544,507 9d@500,100", pictures=30)
    table.show(f"{first} 3p@550,507 9d@500,100", pictures=20)  # it closes up as the 3 is dealt
    table.show(f"{first} 3p@640,507 9d@500,100", pictures=12)
    table.show(f"{first} Jp@520,507 3p@640,507 9d@500,100", pictures=30)
    assert labels(table.events) == ["8", "9", "8", "2", "4", "6", "3", "J"]
    hands = [[c.label for c in h.cards] for h in table.tracker._my_hands()]
    assert hands == [["8", "2", "4", "J"], ["8", "6", "3"]]


def test_a_card_that_flies_in_is_a_new_one_even_where_a_covered_card_lay():
    table = Table()
    table.show("8p@400,507 6p@430,507 9d@500,100", pictures=30)
    table.show("8p@400,507 9d@500,100", pictures=10)
    for place in ("452,470", "440,490"):
        table.show(f"8p@400,507 2p@{place} 9d@500,100")
    table.show("8p@400,507 2p@430,507 9d@500,100", pictures=30)
    assert labels(table.events)[-1] == "2"
    assert not any(isinstance(e, CardRelabelled) for e in table.events)


def test_a_card_that_flies_in_beside_a_covered_one_of_its_rank_is_a_new_one():
    """The hand closes up for it, and that covers all but the last card. The new one lands a step to the right of where
    the other two was seen last. That one would not have left its row to get there."""
    table = Table(still_there=lambda place: place.label == "8")  # half of it can still be seen
    table.show(f"{ROUND} Ao@279,300 4o@300,300 2so@321,300 8o@342,300", pictures=10)
    for eight, two in ((332, "694,100"), (326, "505,218"), (326, "399,284"), (326, "353,310")):
        table.show(f"{ROUND} 8o@{eight},300 2co@{two}")
    events = table.show(f"{ROUND} 2co@342,300", pictures=10)
    assert labels(events) == ["2"]


def test_the_last_card_of_a_hand_is_followed_while_it_slides_closer_to_the_others():
    """It is the only one of five that can still be read, and it has hardly come to rest when the next card covers it.
    That one lands about where the last card lay before it slid: beside the hand, and not in the midst of it."""
    table = Table(still_there=lambda place: False)
    others = "5o@200,300 Qo@220,300 Jd@500,100"
    table.show(f"{others} Ap@400,400 2p@426,400 2p@447,400 2p@468,400 Ap@489,400", pictures=10)
    for ace, jack in ((487, "740,200"), (476, "630,290"), (472, "555,350"), (472, "510,385")):
        table.show(f"{others} Ap@{ace},400 Jp@{jack}")
    events = table.show(f"{others} Jp@496,398") + table.show(f"{others} Jp@492,400", pictures=10)
    assert labels(events) == ["J"]
    assert rounds(events) == 0


@pytest.mark.parametrize("new", ["Q", "3"])
def test_a_card_that_is_pushed_aside_right_after_it_landed_does_not_start_over(new):
    """It lay still for two pictures, then its hand made room for the next card, which covers it soon after. So it never
    lies at one place for three pictures. The one that covered it was the same rank, or was not."""
    table = Table()
    table.show(f"{ROUND} 6o@300,300 3o@321,300", pictures=10)
    for place in ("700,100", "520,210", "400,270"):
        table.show(f"{ROUND} 6o@300,300 3o@321,300 {new}o@{place}")
    table.show(f"{ROUND} 6o@300,300 3o@321,300 {new}o@342,300", pictures=2)
    for x, five in ((336, "700,120"), (330, "500,220"), (326, "390,275"), (326, "350,296")):
        table.show(f"{ROUND} {new}o@{x},300 5o@{five}")
    table.show(f"{ROUND} 5o@343,300", pictures=10)
    assert labels(table.events)[-2:] == [new, "5"]
    assert len(labels(table.events)) == 7


def test_what_was_read_where_a_card_lands_says_nothing_about_it_if_that_card_has_gone_on():
    """The pictures come slowly. The third ace was seen only once where it landed. In the next picture the three had
    made room for the 5, which came to lie at that place. The card after that covers the 5 half a second later."""
    table = Table(every=0.134)
    table.show(f"{ROUND} Ao@300,300 Ao@321,300", pictures=10)
    for ace in ("406,265", "342,300"):
        table.show(f"{ROUND} Ao@300,300 Ao@321,300 Ao@{ace}")
    for five in ("353,295", "343,300", "343,300"):
        table.show(f"{ROUND} Ao@279,300 Ao@300,300 Ao@321,300 5o@{five}")
    table.show(f"{ROUND} 5o@327,300 2o@448,240")
    table.show(f"{ROUND} 2o@343,300", pictures=10)
    assert labels(table.events)[-3:] == ["A", "5", "2"]


def test_a_card_that_flies_in_does_not_make_a_hand_seem_to_have_moved():
    """Only the last card of my three, nine and three can still be read when another nine is about to land beside it. For
    one picture the two lie as far apart as the first three and the nine did."""
    table = Table(still_there=lambda place: place.label == "3")  # half of the last one can still be seen
    table.show("3p@400,400 9p@421,400 3p@443,400 8d@500,100", pictures=10)
    for three, nine in ((436, "720,240"), (430, "575,330"), (429, "490,365"), (429, "452,389")):
        table.show(f"3p@{three},400 9p@{nine} 8d@500,100")
    events = table.show("9p@444,399 8d@500,100") + table.show("9p@443,400 8d@500,100", pictures=10)
    assert labels(events) == ["9"]


def test_one_ace_after_the_other_in_a_hand_that_closes_up():
    """For each new one the last one slides to about where the one before it lay, and covers that. Then the new one lands
    just where the last one had been."""
    table = Table(still_there=lambda place: True)
    table.show(f"{ROUND} Ao@300,300 Ao@321,300", pictures=10)
    for _ in range(2):
        for last, new in ((307, "770,121"), (301, "526,219"), (300, "392,272"), (300, "334,295")):
            table.show(f"{ROUND} Ao@{last},300 Ao@{new}")
        table.show(f"{ROUND} Ao@321,300", pictures=2)
    table.show(f"{ROUND} Ao@321,300", pictures=10)
    assert count(table.events) == sorted(["10", "6", "9", "A", "A", "A", "A"])


@pytest.mark.parametrize("seen", [True, False])
def test_an_ace_that_lands_beside_others_has_not_moved_over_with_them(seen):
    """The first two of three aces are covered. The last one and the one that is about to land lie nearly as far apart as
    the last two did, but the last one still lies where it was. Whether what is left of them can be told or not, no card
    of theirs leaves the table that way: it would not come back to their row."""
    table = Table(still_there=lambda place: seen)
    table.show(f"{ROUND} Ao@279,300 Ao@300,300 Ao@321,300", pictures=10)
    table.show(f"{ROUND} Ao@321,300", pictures=2)
    for place in ("770,100", "500,210", "395,277", "349,295"):
        table.show(f"{ROUND} Ao@321,300 Ao@{place}")
    table.show(f"{ROUND} Ao@342,300", pictures=10)
    assert count(table.events) == sorted(["10", "6", "9", "A", "A", "A", "A"])


def test_an_ace_that_is_pushed_aside_is_not_the_one_before_it_that_has_moved_over():
    """It lay still for two pictures only. When its hand closes up, one of three others can still be read at the left end,
    and together with that one it looks like a hand that has moved over a little."""
    table = Table(still_there=lambda place: True)
    aces = "Ao@258,300 Ao@279,300 Ao@300,300"
    table.show(f"{ROUND} {aces}", pictures=10)
    for place in ("770,100", "500,210", "374,275", "328,296"):
        table.show(f"{ROUND} {aces} Ao@{place}")
    table.show(f"{ROUND} {aces} Ao@321,300", pictures=2)
    for x in (315, 307, 305, 305):
        table.show(f"{ROUND} Ao@257,300 Ao@{x},300")
    table.show(f"{ROUND} Ao@257,300 Jo@324,300", pictures=10)
    assert count(table.events) == sorted(["10", "6", "9", "A", "A", "A", "A", "J"])


@pytest.mark.parametrize("before", [("7o@700,150", "7o@540,202"), ("7o@540,202",), ()])
def test_a_card_that_flies_over_one_of_its_rank_has_not_landed_there(before):
    """In one picture it covers the seven that lies there. In the next one both can be read again."""
    table = Table(still_there=lambda place: True)
    known = f"{ROUND} 6o@200,300 2o@221,300 5o@360,300"
    table.show(f"{known} 7o@381,300", pictures=10)
    for place in before:
        table.show(f"{known} 7o@381,300 {place}")
    table.show(f"{known} 7o@370,258")
    for place in ("310,278", "275,289", "255,296", "245,299"):
        table.show(f"{known} 7o@381,300 7o@{place}")
    table.show(f"{known} 7o@381,300 7o@242,300", pictures=15)
    assert count(table.events) == sorted(["10", "6", "9", "6", "2", "5", "7", "7"])


def test_a_card_that_flies_past_above_a_covered_one_does_not_show_that_its_hand_has_moved():
    """Only the last card of that hand can be read. A hand may close up, but its cards stay in one row."""
    table = Table(still_there=lambda place: True)
    table.show(f"{ROUND} Ko@200,300 5o@300,300 Ao@330,300 6o@360,300 8o@390,300", pictures=5)
    table.show(f"{ROUND} Ko@200,300 8o@390,300", pictures=10)
    for place in ("700,100", "480,192", "285,273", "262,283", "243,291", "232,295", "224,299"):
        table.show(f"{ROUND} Ko@200,300 8o@390,300 5o@{place}")
    table.show(f"{ROUND} Ko@200,300 8o@390,300 5o@221,300", pictures=15)
    assert count(table.events) == sorted(["10", "6", "9", "K", "5", "A", "6", "8", "5"])


def test_a_card_that_lands_beside_a_covered_one_does_not_show_that_its_hand_has_spread_out():
    """Only the last card of that hand can be read, and it lies still. Cards come closer together, not farther apart."""
    table = Partly()
    covered = "Ao@300,300 2o@330,300 6o@360,300"
    table.show(f"{ROUND} Ko@246,300 {covered} 8o@390,300", pictures=5)
    table.show(f"{ROUND} Ko@246,300 8o@390,300", under=covered, pictures=10)
    for place in ("700,100", "400,238", "290,289", "270,299"):
        table.show(f"{ROUND} Ko@246,300 8o@390,300 Ao@{place}", under=covered)
    table.show(f"{ROUND} Ko@246,300 8o@390,300 Ao@267,300", under=covered, pictures=15)
    assert count(table.events) == sorted(["10", "6", "9", "K", "A", "2", "6", "8", "A"])


@pytest.mark.parametrize("one_by_one", [False, True])
def test_covered_cards_go_with_the_last_one_of_their_hand(one_by_one):
    """They were covered before I split the other hand again. The new hand takes the place where they lay, and gets an ace
    there, too."""
    table = Partly()
    table.show("5p@300,400 9d@500,100", pictures=5)
    table.show("5p@300,400 5p@320,400 9d@500,100", pictures=5)
    hand = "5p@400,400"
    table.show(f"5p@200,400 {hand} 9d@500,100", pictures=5)
    for new in ("Ap@420,400", "6p@440,400", "3p@460,400", "2p@480,400"):
        hand += f" {new}"
        table.show(f"5p@200,400 {hand} 9d@500,100", pictures=5)
    five, ace, *others, last = hand.split()
    if one_by_one:
        table.show(f"5p@200,400 {five} {' '.join(others)} {last} 9d@500,100", under=ace, pictures=5)
        table.show(f"5p@200,400 {' '.join(others)} {last} 9d@500,100", under=f"{five} {ace}", pictures=5)
    covered = " ".join([five, ace, *others])
    table.show(f"5p@200,400 {last} 9d@500,100", under=covered, pictures=5)
    table.show(f"5p@200,400 5p@220,400 {last} 9d@500,100", under=covered, pictures=5)
    for one, two, by in ((190, 238, 11), (136, 335, 68), (110, 382, 95), (100, 400, 105)):
        table.show(f"5p@{one},400 5p@{two},400 {across(last, by)} 9d@500,100", under=across(covered, by))
    last, covered = across(last, 105), across(covered, 105)
    table.show(f"5p@100,400 5p@400,400 {last} 9d@500,100", under=covered, pictures=10)
    for place in ("600,207", "480,336", "430,389", "421,399"):
        table.show(f"5p@100,400 5p@400,400 {last} 9d@500,100 Ap@{place}", under=covered)
    ace = table.show(f"5p@100,400 5p@400,400 Ap@420,400 {last} 9d@500,100", under=covered, pictures=5)
    assert labels(ace) == ["A"]
    table.show(f"5p@100,400 5p@400,400 Ap@420,400 {last} 9d@500,100", under=covered, pictures=15)
    assert count(table.events) == sorted(["5", "5", "9", "A", "6", "3", "2", "5", "A"])


def my_hands(table) -> list[list[str]]:
    labelled = {e.card_id: e.label for e in table.events if isinstance(e, CardSeen)}
    return [[labelled[c.id] for c in h.cards] for h in table.tracker._my_hands()]


def split_twice(table) -> tuple[str, str]:
    """I have split my fives. The right hand got three more cards, and all but the last of them are covered. Then the
    left one got a five, too. Returns the last card of the right hand, and the covered ones."""
    table.show("5p@300,400 9d@500,100", pictures=5)
    table.show("5p@300,400 5p@320,400 9d@500,100", pictures=5)
    hand = "5p@400,400"
    table.show(f"5p@200,400 {hand} 9d@500,100", pictures=5)
    for new in ("Ap@435,400", "3p@470,400", "2p@505,400"):
        hand += f" {new}"
        table.show(f"5p@200,400 {hand} 9d@500,100", pictures=5)
    covered, last = hand.rsplit(" ", 1)
    table.show(f"5p@200,400 {last} 9d@500,100", under=covered, pictures=5)
    for left, by in ((230, 5), (260, 10), (290, 15), (320, 20), (330, 20)):
        table.show(f"5p@{left},400 {across(last, by)} 9d@500,100", under=across(covered, by))
    last, covered = across(last, 20), across(covered, 20)
    table.show(f"5p@330,400 {last} 9d@500,100", under=covered, pictures=5)
    table.show(f"5p@330,400 5p@350,400 {last} 9d@500,100", under=covered, pictures=8)
    return last, covered


def test_a_card_that_is_followed_from_its_place_is_not_a_covered_one_of_another_hand():
    """The pair is split, and one of its fives comes to lie near the covered five of the other hand, which has to move
    over for that."""
    table = Partly()
    last, covered = split_twice(table)
    for one, two, by in ((325, 356, 8), (292, 404, 55), (286, 421, 72), (285, 424, 75)):
        table.show(f"5p@{one},400 5p@{two},400 {across(last, by)} 9d@500,100", under=across(covered, by))
    last, covered = across(last, 75), across(covered, 75)
    table.show(f"5p@285,400 5p@424,400 {last} 9d@500,100", under=covered, pictures=20)
    assert count(table.events) == sorted(["5", "5", "9", "A", "3", "2", "5"])
    assert sorted(my_hands(table)) == [["5"], ["5"], ["5", "A", "3", "2"]]


def test_a_covered_card_of_another_player_that_my_hands_push_aside_is_no_new_one():
    """Both cards of the next player lie under my bust hand, and nothing of them can be seen. I split my other hand
    again, and all of them move over. Mine closes up, so that its king is covered, and just then his king comes to
    light, farther to the right."""
    table, hand, theirs = Felt(), "2p@680,400", "Kdo@812,389~ Kco@840,389~"
    table.show(f"9d@500,100 2p@440,400 {hand} {theirs}", pictures=5)
    for new, his in (("Kcp@724,400", theirs), ("3p@768,400", "Kco@840,389~"), ("Jp@812,400", "")):
        hand += f" {new}"
        table.show(f"9d@500,100 2p@440,400 {hand} {his}", pictures=5)
    table.show(f"9d@500,100 2p@440,400 2p@484,400 {hand}", pictures=5)
    before = count(table.events)
    table.show("9d@500,100 2p@430,400 2p@495,400 2p@690,400 3p@769,400 Jp@809,400")
    for left, right, x, his in ((400, 540, 802, 883), (390, 555, 800, 892)):
        table.show(f"9d@500,100 2p@{left},400 2p@{right},400 Jp@{x},400 Kco@{his},389~")
    table.show("9d@500,100 2p@390,400 2p@555,400 Jp@800,400 Kco@893,389~", pictures=10)
    table.show("9d@500,100 2p@390,400 2p@555,400 5p@599,400 Jp@800,400 Kco@893,389~", pictures=15)
    assert (
        count(table.events)
        == sorted([*before, "5"])
        == sorted(["9", "2", "2", "2", "K", "3", "J", "K", "K", "5"])
    )


def test_a_card_joins_the_hand_that_it_covers_and_not_one_whose_covered_cards_may_lie_there():
    """Of my last hand only the deuce can be seen. Where its other cards lie is a guess, and that reaches as far as the
    hand before it. That one closes up under its new ace, so that nothing else of it can be read."""
    table = Partly()
    last, covered = split_twice(table)
    for one, two, by in ((320, 360, 10), (250, 380, 60), (210, 395, 95), (200, 400, 100)):
        table.show(f"5p@{one},400 5p@{two},400 {across(last, by)} 9d@500,100", under=across(covered, by))
    last, covered, hand = across(last, 100), across(covered, 100), "5p@400,400"
    table.show(f"5p@200,400 {hand} {last} 9d@500,100", under=covered, pictures=5)
    for new in ("4p@420,400", "3p@440,400"):
        hand += f" {new}"
        table.show(f"5p@200,400 {hand} {last} 9d@500,100", under=covered, pictures=5)
    for by in (20, 40, 55, 60):  # the last hand comes closer
        table.show(f"5p@200,400 {hand} {across(last, -by)} 9d@500,100", under=across(covered, -by))
    last, covered = across(last, -60), across(covered, -60)
    table.show(f"5p@200,400 {hand} {last} 9d@500,100", under=covered, pictures=5)
    for place in ("650,270", "530,340", "470,380"):
        table.show(f"5p@200,400 3p@438,400 {last} 9d@500,100 Ap@{place}", under=covered)
    table.show(f"5p@200,400 {last} 9d@500,100 Ap@452,400", under=covered, pictures=15)
    assert sorted(my_hands(table)) == [["5"], ["5", "4", "3", "A"], ["5", "A", "3", "2"]]


def test_the_last_card_of_a_covered_hand_is_followed_when_all_hands_are_laid_out_anew():
    """Only the last card of my second hand can be read. Then I split the other one again, and all of them move over.
    Where the eight lay, another card of its hand lies now."""
    table = Table(still_there=lambda place: True)
    table.show("10p@300,400 9d@500,100", pictures=5)
    table.show("10p@300,400 Jp@320,400 9d@500,100", pictures=5)
    table.show("10p@200,400 Jp@400,400 9d@500,100", pictures=5)
    table.show("10p@200,400 Jp@400,400 3p@420,400 9d@500,100", pictures=5)
    table.show("10p@200,400 Jp@400,400 3p@420,400 2p@440,400 9d@500,100", pictures=5)
    table.show("10p@200,400 Jp@400,400 3p@420,400 2p@440,400 8p@460,400 9d@500,100", pictures=5)
    table.show("10p@200,400 8p@460,400 9d@500,100", pictures=5)
    table.show("10p@200,400 Kp@220,400 8p@460,400 9d@500,100", pictures=10)
    table.show("10p@195,400 Kp@225,400 8p@466,400 9d@500,100")
    table.show("10p@165,400 Kp@250,400 8p@495,400 9d@500,100")
    table.show("10p@150,400 Kp@262,400 8p@508,400 9d@500,100")
    table.show("10p@149,400 Kp@263,400 8p@509,400 9d@500,100", pictures=15)
    assert count(table.events) == sorted(["10", "J", "9", "3", "2", "8", "K"])


def test_a_card_that_lands_while_the_last_one_is_covered_is_not_an_old_one_that_closed_up():
    """Of my five, two, four and ace, only the two and the ace can still be read. The next four lands on the ace, so that it
    looks as if the ace had been taken away and the old four had moved over."""
    table = Table(still_there=lambda place: True)
    table.show("5p@400,400 2p@421,400 4p@441,400 Ap@460,400 3d@400,100", pictures=10)
    table.show("2p@421,400 Ap@460,400 4p@493,392 3d@400,100")
    events = table.show("2p@421,400 4p@482,400 3d@400,100", pictures=10)
    assert labels(events) == ["4"]


@pytest.mark.parametrize("new", ["A", "3"])
def test_a_card_that_can_be_seen_only_once_before_it_is_pushed_aside_counts(new):
    """At 7 pictures a second it is the rule: the card lands, is pushed aside, and lies under the next one. In a quick
    game it happens at 15, too. One that is still on its way goes on further than that, and not along its hand."""
    table = Table(every=1 / 7)
    table.show(f"{ROUND} 4o@300,300 2o@321,300", pictures=10)
    for place in ("520,180", "348,296"):
        table.show(f"{ROUND} 4o@300,300 2o@321,300 {new}o@{place}")
    table.show(f"{ROUND} 4o@300,300 2o@321,300 {new}o@342,300")
    table.show(f"{ROUND} 4o@284,300 2o@305,300 {new}o@326,300 Jo@560,190")
    table.show(f"{ROUND} 4o@282,300 2o@303,300 {new}o@324,300 Jo@372,292")
    table.show(f"{ROUND} 4o@282,300 2o@303,300 Jo@345,300", pictures=10)
    assert labels(table.events)[-2:] == [new, "J"]
    assert len(labels(table.events)) == 7


def test_a_split_is_seen_when_the_card_that_moved_is_covered_while_its_next_card_is_counted():
    """The second card of the other hand flies over it. So the move is not sure before both next cards lie there."""
    table = Table()
    table.show("Qp@400,507 9d@500,100", pictures=6)
    table.show("Qp@400,507 10p@440,507 9d@500,100", pictures=8)
    table.show("10p@480,507 9d@500,100", pictures=3)
    table.show("Ap@530,507 9d@500,100", pictures=3)
    table.show("10p@480,507 Ap@530,507 9d@500,100", pictures=1)
    table.show("Ap@326,507 10p@480,507 Ap@530,507 9d@500,100", pictures=12)
    labelled = {e.card_id: e.label for e in table.events if isinstance(e, CardSeen)}
    mine = [[labelled[c.id] for c in h.cards] for h in table.tracker._my_hands()]
    assert mine == [["Q", "A"], ["10", "A"]]


def test_a_split_is_seen_when_the_next_card_comes_before_the_small_move_is_sure():
    """The first card of the pair goes under another player's card. The other one moves only a little, and gets its
    next card before it is sure that it has moved."""
    table = Table()
    table.show("Qp@400,507 9d@500,100", pictures=6)
    table.show("Qp@400,507 10p@440,507 9d@500,100", pictures=8)
    table.show("10p@480,507 9d@500,100", pictures=3)
    table.show("10p@480,507 Ap@530,507 9d@500,100", pictures=8)
    table.show("Ap@326,507 10p@480,507 Ap@530,507 9d@500,100", pictures=8)
    labelled = {e.card_id: e.label for e in table.events if isinstance(e, CardSeen)}
    mine = [[labelled[c.id] for c in h.cards] for h in table.tracker._my_hands()]
    assert mine == [["Q", "A"], ["10", "A"]]


def test_a_split_pair_whose_first_card_goes_under_another_players_card():
    """After a third split the hands of the made-up simulator reach the other seats, whose cards cover mine."""
    table = split_table()
    first, second = [e.card_id for e in table.events if isinstance(e, CardSeen) and e.zone is Zone.PLAYER]
    assert table.show("8p@620,400 9d@500,100", pictures=12) == []  # the hand may just have moved
    events = table.show("8p@620,400 3p@660,400 9d@500,100", pictures=6)
    assert [type(e) for e in events] == [HandsLayout, CardSeen]
    assert events[0].hands == ((first,), (second,))
    assert events[1].joins == second
    [two] = table.show("8p@620,400 3p@660,400 2p@390,400 9d@500,100", pictures=6)  # beside the hidden one
    assert two.joins == first


def test_a_card_where_one_of_a_parted_pair_was_last_seen_is_another_card():
    """Nobody saw where the first card went, so what comes to lie where it was last seen is not it."""
    table = split_table()
    table.show("8p@620,400 9d@500,100", pictures=12)
    table.show("8p@620,400 3p@660,400 9d@500,100", pictures=6)
    events = table.seconds(2.0, "Kp@420,400 8p@620,400 3p@660,400 9d@500,100")
    assert [(type(e), e.label) for e in events] == [(CardSeen, "K")]


def test_a_card_that_goes_under_another_one_while_it_slides_parted_from_where_it_lay():
    """It was last seen on its way, well away from where it had lain beside the other card of the pair."""
    table = split_table()
    first, second = [e.card_id for e in table.events if isinstance(e, CardSeen) and e.zone is Zone.PLAYER]
    table.show("8p@495,400 8p@585,400 9d@500,100")  # the whole hand begins to move
    events = table.show("8p@620,400 9d@500,100", pictures=12)
    events += table.show("8p@620,400 3p@660,400 9d@500,100", pictures=6)
    assert [type(e) for e in events] == [HandsLayout, CardSeen]
    assert sorted(events[0].hands) == [(first,), (second,)]  # two eights: either may be the one that is left
    assert events[1].joins in (first, second)


@pytest.mark.parametrize("window", [False, True])
def test_a_covered_card_of_a_pair_is_no_split_without_a_card_for_the_other(window):
    """Under one of our own windows the card may still be where it was. And the other one may have been moved."""
    table = split_table()
    if window:
        table.covered = lambda card: card.box.x == 415
    events = table.show("8p@620,400 9d@500,100", pictures=12)
    events += table.show("8p@620,400 9d@500,100 3p@900,400", pictures=6)  # not beside it
    if window:
        events += table.show("8p@620,400 9d@500,100 3p@900,400 4p@660,400", pictures=6)
    assert not any(isinstance(e, HandsLayout) for e in events)


def test_a_card_that_lay_beside_it_all_along_is_not_the_card_that_is_missed():
    """Two queens in one hand. The other split hand is all covered, as happens to cards that lie very close, so this
    one could be moving into its place. And for one picture something hides the first queen."""
    table = split_table()
    table.show("8p@300,400 8p@620,400 9d@500,100", pictures=6)
    table.show("8p@300,400 3p@340,400 8p@620,400 9d@500,100", pictures=6)
    table.show("8p@300,400 3p@340,400 8p@620,400 Qp@660,400 9d@500,100", pictures=6)
    table.show("8p@620,400 Qp@660,400 9d@500,100", pictures=12)
    events = table.show("8p@620,400 Qp@660,400 Qp@700,400? 9d@500,100", pictures=4)  # not clear yet
    events += table.show("8p@620,400 Qp@700,400 9d@500,100")
    events += table.show("8p@620,400 Qp@660,400 Qp@700,400 9d@500,100", pictures=8)
    assert labels(events) == ["Q"]
    assert not any(isinstance(e, CardRetracted) for e in events)
    [second] = [e for e in events if isinstance(e, CardSeen)]
    assert second.joins == next(e.card_id for e in table.events if isinstance(e, CardSeen) and e.label == "Q")


def test_a_split_where_the_first_card_stays():
    table = split_table()
    events = table.show("8p@415,400 8p@700,400 9d@500,100", pictures=6)
    assert len(events) == 1
    assert isinstance(events[0], HandsLayout)


def test_a_split_that_is_followed_by_a_card_of_the_same_rank():
    table = split_table()
    first = next(e.card_id for e in table.events if isinstance(e, CardSeen))
    table.show("8p@300,400 8p@620,400 9d@500,100", pictures=6)
    [third] = table.show("8p@255,400 8p@345,400 8p@620,400 9d@500,100", pictures=6)
    assert third.joins == first
    assert labels(table.show("8p@255,400 8p@345,400 8p@575,400 8p@665,400 9d@500,100", pictures=6)) == ["8"]
    assert rounds(table.events) == 0


@pytest.mark.parametrize("apart_for", [1, 2])
def test_a_split_is_seen_though_a_card_of_that_rank_lands_beside_one_of_the_two_at_once(apart_for):
    """A slow computer sees the pair apart only once or twice. Then both seem to have moved the same way."""
    table = Table()
    table.show("7p@500,400 7p@545,400 9d@500,100", pictures=8)
    first, second = [e.card_id for e in table.events if isinstance(e, CardSeen) and e.zone is Zone.PLAYER]
    events = table.show("7p@380,400 7p@665,400 9d@500,100", pictures=apart_for)
    events += table.show("7p@355,400 7p@400,400 7p@665,400 9d@500,100", pictures=8)
    assert [e for e in events if isinstance(e, HandsLayout)] == [HandsLayout(((first,), (second,)))]
    [third] = [e for e in events if isinstance(e, CardSeen)]
    assert third.joins == first
    assert rounds(table.events) == 0


@pytest.mark.parametrize("still_covered", [2, 4, 9])
def test_a_split_while_the_dealers_card_is_covered_keeps_the_pair(still_covered):
    """Something lies over the dealer's card for a moment, just as the two cards of the pair move apart. That is
    not a table that is being cleared."""
    table = split_table()
    table.show("8p@415,400 8p@505,400", pictures=2)
    events = []
    for left, right in ((390, 530), (360, 560), (330, 590)):
        events += table.show(f"8p@{left},400 8p@{right},400")
    events += table.show("8p@300,400 8p@620,400", pictures=still_covered)
    events += table.show("8p@300,400 8p@620,400 9d@500,100", pictures=12)
    assert labels(events) == []
    assert [type(e) for e in events] == [HandsLayout]
    assert rounds(table.events) == 0


@pytest.mark.parametrize("covered", [3, 30])
def test_a_split_under_a_covered_dealer_is_seen_when_one_card_settles_after_the_other(covered):
    """The one that is there first looks like a card that was dealt after the table was cleared. But its twin is on
    the way."""
    table = split_table()
    table.show("8p@415,400 8p@505,400", pictures=2)
    events = table.show("8p@340,400 8p@600,400")
    events += table.show("8p@300,400 8p@600,400", pictures=covered)
    events += table.show("8p@300,400 8p@600,400 9d@500,100", pictures=12)
    assert labels(events) == []
    assert [type(e) for e in events] == [HandsLayout]
    assert rounds(table.events) == 0


def test_a_third_card_beside_a_pair_is_no_split():
    table = Table()
    table.show("2p@500,400 2p@520,400 9d@500,100", pictures=20)
    [third] = table.show("2p@490,400 2p@510,400 2p@530,400 9d@500,100", pictures=20)
    assert third.label == "2"


# --------------------------------------------------------------------------------------------------
# Shuffles and restarts
# --------------------------------------------------------------------------------------------------


def test_cards_that_still_lie_there_after_a_shuffle_are_not_counted_again():
    table = Table()
    table.show(ROUND, pictures=3)
    table.tracker.shuffled()
    assert table.seconds(2, ROUND) == []
    table.seconds(1)
    assert sorted(labels(table.show("10p@500,400 2p@520,400 5d@500,100", pictures=3))) == ["10", "2", "5"]


def test_ids_are_never_used_twice():
    table = Table()
    before = {e.card_id for e in table.show(ROUND, pictures=3)}
    table.tracker.reset()
    after = {e.card_id for e in table.show(ROUND, pictures=3)}
    assert len(after) == 3
    assert min(after) > max(before)


def test_places_tell_where_the_counted_cards_are():
    table = Table()
    table.show(ROUND, pictures=3)
    ids = {e.label: e.card_id for e in table.events}
    assert table.tracker.places[ids["9"]] == Rect(500, 100, 14, 20)
    table.show("10p@500,400 6p@520,400")
    assert set(table.tracker.places) == {ids["10"], ids["6"]}


# --------------------------------------------------------------------------------------------------
# Random games
# --------------------------------------------------------------------------------------------------


def play(
    seed: int, eyes: Eyes, *, suits: bool, held_out=(), penetration=0.1, fps=15.0, animated=True
) -> tuple[Score, Referee]:
    """One shoe with a random look, watched by the given eyes. ``suits``: can they tell red from black?"""
    rules = Rules(penetration=penetration)
    scene = mock_scene(seed, seats=seed % 4, rules=rules, shoes=1, held_out=held_out, animated=animated)
    tracker, referee, t = Tracker(VisionConfig()), Referee(), 0.0
    while scene.timeline.finished_at is None or t < scene.timeline.finished_at + 1.0:
        t += 1 / fps
        scene.timeline.advance(t)
        truth, cards = scene.timeline.truth(t), scene.cards_at(t)
        seen = eyes.look(t, cards)
        events = tracker.update(seen, eyes.still_there, None, eyes.alike if suits else None) if seen else []
        referee.watch(t, truth, cards, events, tracker.places)
    return referee.score(), referee


def mistakes(score: Score) -> dict[str, int]:
    kinds = (
        "missed",
        "doubled",
        "phantoms",
        "misread",
        "wrong_zone",
        "wrong_hand",
        "rounds_joined",
        "rounds_torn",
    )
    return {kind: getattr(score, kind) for kind in kinds if getattr(score, kind)}


@pytest.mark.parametrize("suits", [True, False], ids=["suits", "no_suits"])
@pytest.mark.parametrize("seed", range(3100, 3108))
def test_whole_shoes_with_good_eyes(seed, suits):
    score, _ = play(seed, Eyes(), suits=suits)
    assert mistakes(score) == {}, score.notes
    assert score.rounds_found == score.rounds > 0
    assert max(score.delays) <= 0.4


@pytest.mark.parametrize("suits", [True, False], ids=["suits", "no_suits"])
@pytest.mark.parametrize("seed", [*range(41000, 41018), 64044])
def test_whole_shoes_with_tired_eyes(seed, suits):
    """Dropped pictures, missed and misread cards, things that pass in front of the table."""
    eyes = TiredEyes(seed, (1100, 720), trouble=1.5)
    score, referee = play(seed, eyes, suits=suits, held_out=("layout",) if seed % 6 == 0 else ())
    hopeless = [n for n in referee.unreported() if eyes.best_view[n] < 3]
    score.missed -= len(hopeless)
    assert mistakes(score) == {}, score.notes


@pytest.mark.parametrize("suits", [True, False], ids=["suits", "no_suits"])
@pytest.mark.parametrize("seed", [*range(3200, 3216), 67993])
def test_whole_shoes_at_tables_without_animation(seed, suits):
    score, _ = play(seed, Eyes(), suits=suits, animated=False)
    assert mistakes(score) == {}, score.notes
    assert score.rounds_found == score.rounds > 0


@pytest.mark.parametrize("suits", [True, False], ids=["suits", "no_suits"])
@pytest.mark.parametrize(("seed", "fps"), [*itertools.product(range(3300, 3316), (7.0, 4.0)), (67497, 7.0)])
def test_whole_shoes_on_a_slow_computer(seed, fps, suits):
    score, _ = play(seed, Eyes(), suits=suits, fps=fps)
    assert mistakes(score) == {}, score.notes
    assert score.rounds_found == score.rounds > 0


# --------------------------------------------------------------------------------------------------
# Other players whose cards are smaller than mine, and lie where mine could be
# --------------------------------------------------------------------------------------------------


def counted(events) -> dict[str, str]:
    """What is counted in the end: label -> zone, after everything that was taken back."""
    cards = {}
    for event in events:
        if isinstance(event, CardSeen):
            cards[event.card_id] = (event.label, event.zone)
        elif isinstance(event, CardRetracted):
            del cards[event.card_id]
    return {label: str(zone) for label, zone in cards.values()}


def test_a_small_card_beside_my_own_is_another_players():
    table = Table()
    table.seconds(1, "5p@300,400~ 10p@500,400 9d@500,100")
    assert counted(table.events) == {"5": "other", "10": "player", "9": "dealer"}


def test_a_small_card_that_came_first_is_moved_out_of_my_hand_when_mine_appears():
    table = Table()
    [five] = table.seconds(1, "5p@300,400~")
    assert counted(table.events) == {"5": "player"}  # nothing to compare it with yet
    events = table.seconds(1, "5p@300,400~ 10p@500,400")
    assert counted(table.events) == {"5": "other", "10": "player"}
    assert len(labels(table.events)) == 3  # the five was taken back and given to the others
    again = next(e for e in events if isinstance(e, CardSeen) and e.label == "5")
    assert (again.card_id, again.t) == (five.card_id, five.t)  # it is the same card


def test_in_later_rounds_a_small_card_that_comes_first_is_another_players_at_once():
    table = Table()
    table.seconds(1, "5p@300,400~ 10p@500,400 6p@520,400 9d@500,100")
    table.seconds(2)  # the round is over
    later = table.seconds(1, "4p@300,400~")
    assert counted(later) == {"4": "other"}
    assert not [e for e in later if isinstance(e, CardRetracted)]


def test_rounds_in_which_everything_may_have_a_tail_do_not_change_how_large_my_cards_are():
    table = Table()
    table.seconds(1, "5p@300,400~ 10p@500,400 6p@520,400 Jd@500,100")
    for x in (500, 540):
        table.seconds(2)
        table.seconds(1, f"Jp@{x},400 Qp@{x + 20},400 Jd@500,100")
    table.seconds(2)
    assert counted(table.seconds(1, "4p@300,400~")) == {"4": "other"}


def test_a_table_that_was_made_smaller_keeps_my_cards_mine():
    table = Table()
    table.seconds(1, "5p@300,400~ 10p@500,400 6p@520,400 9d@500,100")
    table.seconds(2)
    table.seconds(1, "8p@400,300~")  # without the dealer's card, nobody can tell that the table has shrunk
    table.seconds(1, "8p@400,300~ 7p@414,300~ 3d@400,80~")
    assert counted(table.events)["8"] == "player"
    assert counted(table.events)["7"] == "player"


@pytest.mark.parametrize("label", ["J", "Q"])
def test_a_card_of_the_dealers_with_a_tail_does_not_make_the_table_look_larger(label):
    """Then the small cards of others would be taken for mine, and counted once more."""
    table = Table()
    table.seconds(1, "5p@300,400~ 10p@500,400 6p@520,400 9d@500,100")
    table.seconds(2)
    seen = [card("4p@300,400~"), with_rank(f"{label}p@500,400", 26)]
    table.look(seen, pictures=15)
    new = table.look([*seen, with_rank(f"{label}d@500,100", 26)], pictures=15)
    assert [(type(e), e.label, e.zone) for e in new] == [(CardSeen, label, Zone.DEALER)]


def test_small_cards_are_not_others_at_a_table_where_every_card_is_as_small_as_the_others():
    table = Table()
    table.seconds(1, "10p@500,400~ 6p@514,400~ 9d@500,100~")
    table.seconds(2)
    table.seconds(1, "8p@500,400~ 3d@500,100~")
    assert [str(e.zone) for e in table.events if isinstance(e, CardSeen)][-2:] == ["player", "dealer"]


def test_my_card_outside_my_box_is_mine_at_a_table_where_others_have_smaller_ones():
    """Split into three or four, my hands reach beyond the box that was drawn for them."""
    table = Table()
    table.seconds(1, "8p@500,400 8p@520,400 9d@500,100 5p@300,400~")
    table.seconds(1, "8p@500,400 8p@520,400 9d@500,100 5p@300,400~ 3o@900,400")
    assert counted(table.events)["3"] == "player"


@pytest.mark.parametrize("reads", ["4", "3"])
@pytest.mark.parametrize(
    "top, high", [(0, 0.65), (0.35, 0.65), (0, 1.7)], ids=["upper part", "lower part", "joined"]
)
@pytest.mark.parametrize(
    "place", ["4o@900,400", "4o@690,100", "4o@900,400~"], ids=["mine", "dealers", "others"]
)
def test_a_card_beside_a_box_is_counted_once_however_high_its_rank_looks(place, top, high, reads):
    """Something covers a part of its rank for a moment, or the mouse pointer joins it with the suit."""
    table = Table()
    rest = "6p@420,400 7p@440,400 9d@500,100 10d@600,100 5p@100,400~ 8p@120,400~"
    table.show(rest, pictures=15)
    table.show(f"{rest} {place}", pictures=15)
    there = [card(c) for c in rest.split()]
    now = card(place.replace("4", reads, 1))
    looks = replace(
        now, box=Rect(now.box.x, now.box.y + round(top * now.box.h), now.box.w, round(high * now.box.h))
    )
    assert table.look([*there, looks], 15) == []
    assert table.look([*there, card(place)], 15) == []


def test_a_card_beside_my_box_is_not_counted_again_when_it_turns_out_to_be_mine():
    """Only now has another player shown how small his cards are. So no card as large as mine can be one of his."""
    table = Table()
    mine = "8p@500,400 8p@520,400 9d@500,100 3o@900,400"
    table.show(mine, pictures=15)
    table.show(f"{mine} 5p@300,400~ 6p@320,400~", pictures=15)
    table.show(f"{mine} 5p@300,400~ 6p@320,400~ 7o@920,400", pictures=15)
    assert sorted(labels(table.events)) == ["3", "5", "6", "7", "8", "8", "9"]


def test_my_hands_moving_out_of_my_box_are_the_same_cards():
    table = Table()
    table.seconds(1, "8p@500,400 6p@520,400 9d@500,100 5p@300,400~")
    later = table.seconds(1, "8o@640,400 6o@660,400 9d@500,100 5p@300,400~")
    assert not labels(later) and not rounds(later)


def test_a_full_sized_card_of_another_row_stays_another_players():
    table = Table()
    table.seconds(1, "8p@500,400 8p@520,400 9d@500,100 5p@300,400~")
    table.seconds(1, "8p@500,400 8p@520,400 9d@500,100 5p@300,400~ 3o@900,250")
    assert counted(table.events)["3"] == "other"


def test_a_card_beside_the_dealers_box_in_one_row_with_his_hand_is_his():
    """His hand has grown out of a box that was drawn too narrow. It closes up for the next card, and is inside again."""
    table = Table()
    table.show("10p@500,400 6p@520,400 4d@460,100 3d@530,100", pictures=5)
    table.show("10p@500,400 6p@520,400 4d@460,100 3d@530,100 5o@600,100", pictures=5)
    table.show("10p@500,400 6p@520,400 4d@440,100 3d@495,100 5d@550,100 9o@605,100", pictures=5)
    table.show("10p@500,400 6p@520,400 4o@400,100 3d@455,100 5d@510,100 9d@565,100 7o@620,100", pictures=5)
    assert sorted(labels(table.events)) == ["10", "3", "4", "5", "6", "7", "9"]
    assert {counted(table.events)[label] for label in "43597"} == {"dealer"}


@pytest.mark.parametrize("theirs", ["5o@600,140", "5o@730,100", "5o@600,100~"])
def test_a_card_near_the_dealers_hand_may_be_another_players(theirs):
    """It lies lower, farther off or is as small as his others."""
    table = Table()
    table.show(f"{ROUND} 2o@200,300~", pictures=5)
    table.show(f"{ROUND} 2o@200,300~ 3d@530,100 {theirs}", pictures=5)
    assert counted(table.events)["5"] == "other"


def test_the_dealers_hand_does_not_take_over_another_players_when_it_grows_up_to_it():
    table = Table()
    table.show("10p@500,400 6p@520,400 4d@460,100 5o@700,100 8o@720,100", pictures=5)
    for dealers in ("3d@530,100", "3d@530,100 2d@600,100", "3d@530,100 2d@600,100"):
        table.show(f"10p@500,400 6p@520,400 4d@460,100 5o@700,100 8o@720,100 {dealers}", pictures=5)
    table.show(
        "10p@500,400 6p@520,400 4d@460,100 5o@700,100 8o@720,100 9o@740,100 3d@530,100 2d@600,100", pictures=5
    )
    assert sorted(labels(table.events)) == ["10", "2", "3", "4", "5", "6", "8", "9"]
    assert {counted(table.events)[label] for label in "589"} == {"other"}


@pytest.mark.parametrize("label", ["J", "Q"])
def test_the_tail_of_my_own_card_does_not_make_my_others_look_small(label):
    table = Table()
    tall = with_rank(f"{label}p@500,400", 26)
    table.look([tall, card("5p@520,400")], pictures=15)  # the dealer's card is not there yet
    assert {e.zone for e in table.events if isinstance(e, CardSeen) and e.label == "5"} == {Zone.PLAYER}


@pytest.mark.parametrize("label", ["J", "Q"])
def test_a_small_card_that_could_have_a_tail_is_still_seen_to_be_small(label):
    """A tail can make a card look taller, never lower. The other player's cards may be nothing but these."""
    table = Table()
    table.seconds(1, f"{label}p@300,400~")
    table.seconds(1, f"{label}p@300,400~ 10p@500,400 9d@500,100")
    assert counted(table.events) == {label: "other", "10": "player", "9": "dealer"}


@pytest.mark.parametrize("label", ["J", "Q"])
def test_small_cards_are_not_mine_when_all_i_hold_have_tails(label):
    """My own cards can then be compared with the dealer's, which are as large as they are."""
    table = Table()
    mine = [with_rank(f"{label}p@500,400", 22), with_rank(f"{label}p@520,400", 22)]
    table.look([*mine, card("9d@500,100"), card("5p@300,400~"), card("Kp@700,400~")], pictures=15)
    assert {e.label: str(e.zone) for e in table.events if isinstance(e, CardSeen)}["5"] == "other"
    assert counted(table.events) == {label: "player", "9": "dealer", "5": "other", "K": "other"}


@pytest.mark.parametrize("label", ["J", "Q"])
@pytest.mark.parametrize("height", [18, 20, 24, 27])
def test_the_small_cards_of_others_show_however_long_the_tail_of_my_first_card_is(height, label):
    """None of theirs would look that high, tail or not."""
    table = Table()
    theirs = [with_rank("5p@300,400", 12), with_rank("Kp@320,400", 12)]
    first = [*theirs, with_rank(f"{label}p@500,400", height), card("9d@500,100")]
    table.look(first, pictures=10)
    assert counted(table.events) == {"5": "other", "K": "other", label: "player", "9": "dealer"}
    [six] = table.look([*first, card("6p@520,400")], pictures=10)
    assert (six.zone, six.needs_confirmation) == (Zone.PLAYER, False)


@pytest.mark.parametrize("label", ["J", "Q"])
def test_the_small_cards_of_others_show_when_the_dealers_first_card_has_a_tail_as_well(label):
    table = Table()
    theirs = [with_rank("5p@300,400", 12), with_rank("Kp@320,400", 12)]
    first = [*theirs, with_rank(f"{label}p@500,400", 24), with_rank("Jd@500,100", 24)]
    table.look(first, pictures=10)
    zones = {e.card_id: (e.label, str(e.zone)) for e in table.events if isinstance(e, CardSeen)}
    assert sorted(zones.values()) == sorted(
        [("5", "other"), ("K", "other"), (label, "player"), ("J", "dealer")]
    )


def test_my_cards_are_not_the_odd_ones_where_most_cards_in_my_box_are_small_ones_of_others():
    """Nothing told whose they were: my first card and the dealer's had tails. So the small ones set the measure."""
    table = Table()
    theirs = [with_rank(f"{c}p@{300 + 20 * n},400", 12) for n, c in enumerate(("5", "K", "3", "A"))]
    first = [*theirs, with_rank("Jp@500,400", 26), with_rank("Qd@500,100", 26)]
    table.look(first, pictures=10)
    table.look([*first, card("6p@520,400")], pictures=10)
    table.look([*first, card("6p@520,400"), card("9d@520,100")], pictures=10)
    assert counted(table.events) == dict.fromkeys("5K3A", "other") | {
        "J": "player",
        "6": "player",
        "Q": "dealer",
        "9": "dealer",
    }


@pytest.mark.parametrize("label", ["J", "Q"])
def test_another_players_card_with_a_tail_goes_with_the_card_beside_it(label):
    table = Table()
    table.seconds(1, "10p@500,400 9d@500,100")
    tall = with_rank(f"{label}p@314,400", 18)  # as high as mine nearly, for its tail
    table.look([card("10p@500,400"), card("9d@500,100"), tall], pictures=15)  # the first of another player
    table.look([card("10p@500,400"), card("9d@500,100"), tall, card("4p@300,400~")], pictures=15)
    assert counted(table.events)[label] == "other"


@pytest.mark.parametrize("label", ["J", "Q"])
def test_another_players_card_with_a_tail_stays_theirs_when_it_leaves_my_box(label):
    """Their hand grew and was centred again. Beside my box, it looked like one of my split hands."""
    table = Table()
    mine = [card("Ap@389,400"), card("9p@421,400"), card("9d@500,100")]
    table.look([with_rank(f"{label}p@154,400", 17), card("6p@177,400~"), *mine], pictures=15)
    assert counted(table.events)[label] == "other"
    grown = [with_rank(f"{label}o@143,400", 17), card("6p@165,400~"), card("3p@188,400~")]
    new = table.look([*grown, *mine], pictures=30)
    assert [(type(e), e.label, e.zone) for e in new] == [(CardSeen, "3", Zone.OTHER)]


@pytest.mark.parametrize("label", ["J", "Q"])
def test_my_own_card_with_a_tail_stays_mine_beside_another_players_small_one(label):
    """It is far larger than anything of theirs could look, tail or not, whatever lies closest to it."""
    table = Table()
    seen = "5p@720,395~ 4p@500,400 9d@500,100"
    table.seconds(1, seen)
    table.seconds(1, f"{seen} {label}p@540,400")
    table.seconds(1, f"{seen} {label}p@540,400 {label}p@660,400")
    assert [str(e.zone) for e in table.events if isinstance(e, CardSeen) and e.label == label] == [
        "player"
    ] * 2
    assert not [e for e in table.events if isinstance(e, CardRetracted)]


@pytest.mark.parametrize("pictures", [1, 2])
def test_a_card_that_reads_too_large_as_the_table_fades_out_changes_no_seats(pictures):
    """It was the dealer's 9. My J has a tail and is as high, so both of them together made the 6 and the ace beside it
    look small: they went to the other players, and so did my first card of the next round."""
    table = Table()
    mine = [card("6p@500,400"), card("Ap@520,400"), with_rank("Jp@540,400", 25)]
    table.look([*mine, card("9d@500,100"), card("5d@520,100")], pictures=15)
    table.look([*mine, with_rank("9d@500,100", 25), card("5d@520,100")], pictures)
    table.seconds(1)
    table.seconds(1, "4p@500,400")
    assert not [e for e in table.events if isinstance(e, CardRetracted)]
    assert [str(e.zone) for e in table.events if isinstance(e, CardSeen) and e.label in "6AJ4"] == [
        "player"
    ] * 4


def test_a_card_with_a_tail_follows_the_nearest_card_even_if_that_has_a_tail_too():
    """Their cards are only a little smaller than mine here, so the height cannot tell. My other J can."""
    table = Table()
    theirs, mine = with_rank("8p@680,400", 16), card("4p@500,400")
    dealer = card("9d@500,100")
    table.look([theirs, mine, dealer], pictures=15)
    table.look([theirs, mine, dealer, card("Jp@540,400")], pictures=15)
    table.look([theirs, mine, dealer, card("Jp@540,400"), card("Jp@600,400")], pictures=15)
    assert [str(e.zone) for e in table.events if isinstance(e, CardSeen) and e.label == "J"] == ["player"] * 2


def test_two_cards_with_tails_of_another_player_go_together():
    """Only one of them lies beside the small card, the other beside that one. Neither was known to be small before."""
    table = Table()
    mine, dealer = card("10p@500,400"), card("9d@500,100")
    theirs = [with_rank("Jp@300,400", 18), with_rank("Qp@270,400", 18)]
    table.look([*theirs, mine, dealer], pictures=15)
    table.look([*theirs, mine, dealer, card("4p@400,400~")], pictures=15)
    assert counted(table.events) == {"J": "other", "Q": "other", "4": "other", "10": "player", "9": "dealer"}


@pytest.mark.parametrize("tall, low", ["JQ", "QJ"])
@pytest.mark.parametrize("mine", [420, 500])
def test_a_card_with_a_tail_goes_with_one_that_is_surely_small_although_that_could_have_a_tail_too(
    mine, tall, low
):
    """Only the Q has one in many fonts. The one that looks as high as mine lies closer to mine than the other."""
    table = Table()
    theirs = [with_rank(f"{low}p@300,400", 14), with_rank(f"{tall}p@320,400", 18)]
    table.look([*theirs, card(f"10p@{mine},400"), card("9d@500,100")], pictures=15)
    assert counted(table.events) == {"J": "other", "Q": "other", "10": "player", "9": "dealer"}


# Some fonts print a 2 and a 10 lower than the other ranks, for example Georgia, which many web pages use. Then a card of
# mine looks as if it was a small one of another player.


def printed_low(text: str, width: float | None = None) -> SeenCard:
    """With a rank that is only about four fifths as high as the others of its card. ``width`` is that of the rank, as a
    multiple of its height."""
    place = card(text)
    high = round(0.78 * place.box.h)
    wide = round(high * (width or {"2": 0.89, "10": 1.79}[place.label]))
    return replace(place, box=Rect(place.box.x, place.box.y, wide, high))


SIZES_KNOWN = "5p@300,400~ 8p@500,400 6p@520,400 9d@500,100"
#: In thinner print they are no wider than in other fonts.
THIN = {"2": 0.72, "10": 1.5}


@pytest.mark.parametrize("label", ["2", "10"])
@pytest.mark.parametrize(
    "before, after, thin",
    [
        ("", "7p@520,400", False),
        ("7p@480,400", "", False),
        ("", "", False),
        ("", "7p@520,400", True),
        ("7p@480,400", "", True),
    ],
)
def test_my_card_that_is_printed_low_is_mine_where_others_have_small_ones(label, before, after, thin):
    table = Table()
    table.seconds(1, SIZES_KNOWN)
    table.seconds(2)
    first = [card("4p@300,400~"), card("9d@500,100"), *map(card, before.split())]
    later = table.look(first, pictures=15)
    low = printed_low(f"{label}p@500,400", THIN[label] if thin else None)
    later += table.look([*first, low], pictures=15)
    later += table.look([*first, low, *map(card, after.split())], pictures=15)
    mine = dict.fromkeys(["7"] * bool(before or after), "player")
    assert counted(later) == {"4": "other", "9": "dealer", label: "player"} | mine


@pytest.mark.parametrize("thin", [False, True])
@pytest.mark.parametrize("label", ["2", "10"])
@pytest.mark.parametrize("beside", ["", "4p@320,400~"])
def test_such_a_card_of_another_player_is_still_small(label, beside, thin):
    table = Table()
    table.seconds(1, SIZES_KNOWN)
    table.seconds(2)
    there = [card("7p@500,400"), card("9d@500,100"), *map(card, beside.split())]
    theirs = printed_low(f"{label}p@300,400~", THIN[label] if thin else None)
    assert counted(table.look([*there, theirs], pictures=15))[label] == "other"


@pytest.mark.parametrize("thin", [False, True])
@pytest.mark.parametrize("label", ["2", "10"])
def test_a_card_that_is_printed_low_does_not_mean_that_others_have_small_ones(label, thin):
    """Nobody else sits there."""
    table, width = Table(), THIN[label] if thin else None
    table.look([printed_low(f"{label}p@500,400", width), card("8p@520,400"), card("9d@500,100")], pictures=15)
    table.seconds(2)
    table.look([card("8p@500,400"), printed_low(f"{label}p@520,400", width), card("9d@500,100")], pictures=15)
    zones = [(e.label, str(e.zone)) for e in table.events if isinstance(e, CardSeen)]
    assert sorted(zones) == sorted(2 * [(label, "player"), ("8", "player"), ("9", "dealer")])
    assert not [e for e in table.events if isinstance(e, CardRetracted)]


@pytest.mark.parametrize("label", ["2", "10"])
def test_the_dealers_card_that_is_printed_low_does_not_make_the_table_look_smaller(label):
    """Then the small cards of others would be taken for mine."""
    table = Table()
    table.seconds(1, SIZES_KNOWN)
    for _ in range(3):
        table.seconds(2)
        theirs, dealers = card("4p@300,400~"), printed_low(f"{label}d@500,100")
        later = table.look([theirs, dealers], pictures=15)
        later += table.look([theirs, card("3p@320,400~"), card("7p@500,400"), dealers], pictures=15)
        assert counted(later) == {"4": "other", "3": "other", "7": "player", label: "dealer"}
        assert not [e for e in later if isinstance(e, CardRetracted)]


@pytest.mark.parametrize("first, then", [("2", "10"), ("10", "2"), ("2", "2")])
def test_that_these_ranks_are_printed_low_is_learned_from_the_dealers_hand(first, then):
    """Then it does not matter what lies beside one of mine."""
    table = Table()
    for _ in range(2):
        seen = [*map(card, SIZES_KNOWN.split()), printed_low(f"{first}d@520,100", THIN[first])]
        table.look(seen, pictures=15)
        table.seconds(2)
    low = printed_low(f"{then}p@500,400", THIN[then])
    later = table.look([card("4p@300,400~"), card("9d@500,100"), low], pictures=15)
    assert counted(later) == {"4": "other", "9": "dealer", then: "player"}
    table.seconds(2)
    theirs = printed_low(f"{then}p@300,400~", THIN[then])
    assert counted(table.look([theirs], pictures=15)) == {then: "other"}


@pytest.mark.parametrize("label, wide, high", [("2", 25, 31), ("2", 18, 22), ("2", 9, 11), ("10", 38, 32)])
def test_a_small_card_beside_mine_does_not_look_as_if_it_was_printed_low(label, wide, high):
    """As the trainer prints it, a small 2 is 24 pixels wide and 31 high, and that is as wide as a 2 gets where it is as
    high as the other ranks. Mine are 45 pixels high there."""

    def sized(text: str, times: float) -> SeenCard:
        place = card(text)
        box = Rect(place.box.x, place.box.y, round(times * wide), round(times * high))
        return replace(place, box=box)

    table = Table()
    seen = [sized("5p@300,400", 1), sized("8p@500,400", 1.45), sized("9d@500,100", 1.45)]
    table.look(seen, pictures=15)
    table.look([*seen, sized(f"{label}p@460,400", 1)], pictures=15)
    assert counted(table.events) == {"5": "other", "8": "player", "9": "dealer", label: "other"}


# --------------------------------------------------------------------------------------------------
# Hands that reach beyond my box where nobody else sits
# --------------------------------------------------------------------------------------------------

PAIR = "8p@500,400 8p@520,400 9d@500,100"
SPLIT = "8o@300,400 8p@700,400 9d@500,100"  # one of the two hands has left the box


def test_my_split_hands_may_leave_my_box_when_nobody_else_sits_at_the_table():
    table = Table()
    table.seconds(1, PAIR)
    later = table.seconds(2, SPLIT)
    assert not labels(later) and not rounds(later)  # the same two cards, not a third one
    drawn = table.seconds(2, "8o@300,400 3o@320,400 8p@700,400 10p@720,400 9d@500,100")
    assert [(e.label, str(e.zone)) for e in drawn if isinstance(e, CardSeen)] == [
        ("3", "player"),
        ("10", "player"),
    ]


def test_a_card_beside_my_box_is_another_players_while_others_sit_at_the_table():
    table = Table()
    table.seconds(1, f"5o@900,400 {PAIR}")
    later = table.seconds(1, f"5o@900,400 {PAIR} 3o@640,400")
    assert [str(e.zone) for e in later if isinstance(e, CardSeen)] == ["other"]
    table.seconds(2)  # cleared; they have no cards yet in the next round
    mine = "6p@500,400 2p@520,400 Kd@500,100"
    table.seconds(1, mine)
    later = table.seconds(1, f"{mine} 4o@640,400")
    assert [str(e.zone) for e in later if isinstance(e, CardSeen)] == ["other"]


def test_a_card_beside_my_box_is_another_players_before_i_hold_two():
    """Those dealt after me get their first card before I get my second."""
    table = Table()
    table.seconds(1, "8p@500,400")
    later = table.seconds(1, "8p@500,400 3o@580,400")
    assert [str(e.zone) for e in later if isinstance(e, CardSeen)] == ["other"]


@pytest.mark.parametrize("place", ["3o@640,250", "3o@1100,400"])
def test_a_card_of_another_row_or_far_off_is_not_mine_although_i_sit_alone(place):
    table = Table()
    table.seconds(1, PAIR)
    later = table.seconds(1, f"{PAIR} {place}")
    assert [str(e.zone) for e in later if isinstance(e, CardSeen)] == ["other"]


@pytest.mark.parametrize("sure", ["", "?"])
def test_a_card_laid_on_a_squeezed_hand_counts_although_it_lands_where_the_last_one_lay(sure):
    """A long hand moves closer together for the next card, which then lies almost where the last one was."""
    table = Table(still_there=lambda found: found.box.x < 828)  # the covered cards are not gone
    stay = "9d@500,100 10o@1100,400 4o@1120,400 8o@1300,400 Ko@1320,400"
    table.seconds(1, f"2p@660,400 6p@700,400 3p@740,400 2p@780,400 {stay}")
    table.seconds(1, f"2p@660,400 6p@700,400 3p@740,400 2p@780,400 5p@820,400 {stay}")
    events = table.seconds(2, f"Jp@828,400{sure} {stay}")  # all other ranks are covered now
    assert labels(events) == ["J"]
    assert not [e for e in events if isinstance(e, CardRelabelled)]


def on_its_side(text: str) -> SeenCard:
    """The card of a double, as some tables lay it."""
    seen = card(text)
    return replace(seen, box=Rect(seen.box.x, seen.box.y, seen.box.h, seen.box.w), turned=True)


def test_a_double_of_the_same_rank_is_a_third_card_and_not_the_second_one_moved():
    """The hand moves aside as the sideways card arrives, which lands nearer to where the last card lay than that
    one has gone."""
    table = Table()
    table.seconds(1, "8p@500,400 4p@600,400 9d@500,100")
    moved = [card("8p@500,400"), card("4p@580,400"), on_its_side("4p@604,416"), card("9d@500,100")]
    events = table.look(moved, pictures=15)
    seen = [e for e in events if isinstance(e, CardSeen)]
    assert [(e.label, e.turned) for e in seen] == [("4", True)]


def test_a_covered_card_that_reads_vaguely_is_not_renamed_by_the_one_that_slides_onto_it():
    """What is left of a covered ten reads like a king, not clearly. Then the hand moves up by one card, and the two
    comes to lie there. It has not been read there long enough to say that the ten was never a ten."""
    table = Table()
    table.seconds(1, "10o@300,400")
    table.seconds(1.5, "Ko@303,400? 2o@333,400")
    table.seconds(3, "2o@303,400 9o@333,400")
    assert not [e for e in table.events if isinstance(e, CardRelabelled)]
    assert sorted(labels(table.events)) == ["10", "2", "9"]


@pytest.mark.parametrize("step", [33, 22])
def test_a_card_that_slides_onto_a_covered_one_does_not_rename_it(step):
    """Another player's cards move up by one card as his hand grows, so that the second comes to lie where the first
    was read. That one is out of sight under it, and has not turned into it."""
    table = Table()
    table.seconds(1, "10o@300,400")
    table.seconds(1, f"2o@{300 + step},400")
    table.seconds(3, f"2o@300,400 9o@{300 + step},400")
    assert not [e for e in table.events if isinstance(e, CardRelabelled)]
    assert sorted(labels(table.events)) == ["10", "2", "9"]


@pytest.mark.parametrize("sure", ["", "?"])
@pytest.mark.parametrize("meanwhile", ["10o@300,400 9o@322,400", "9o@322,400"])
def test_a_covered_card_that_reads_otherwise_after_its_hand_moved_is_not_counted_again(meanwhile, sure):
    """Another player's seat moves to make room. His ten is half under his nine by now, and reads like a king. It may
    have been out of sight ever since the nine came."""
    table = Table()
    table.seconds(1, "10o@300,400")
    table.seconds(1, meanwhile)
    table.seconds(0.4)  # both are on their way
    table.seconds(3, f"Ko@265,400{sure} 9o@287,400")
    assert sorted(count(table.events)) == ["10", "9"] or sorted(count(table.events)) == ["9", "K"]


def test_a_double_that_is_stood_up_when_the_hand_is_split_again_is_counted_once():
    """A table with no room left for a card on its side turns it upright."""

    def up(label: str, x: int, y: int = 507, zone: Zone = Zone.PLAYER) -> SeenCard:
        return SeenCard(Rect(x, y, 31, 45), label, 0.99, zone, ((label, 0.99),))

    def side(label: str, x: int) -> SeenCard:
        return SeenCard(Rect(x, 549, 45, 31), label, 0.99, Zone.PLAYER, ((label, 0.99),), turned=True)

    table = Table()
    dealer = up("10", 700, 240, Zone.DEALER)
    for picture in (
        [up("8", 652), dealer, up("8", 707)],
        [up("8", 538), dealer, up("8", 849)],
        [up("8", 538), dealer, up("8", 849), up("3", 903)],
        [up("8", 538), dealer, up("8", 849), up("3", 903), side("6", 950)],
        [up("8", 538), dealer, up("8", 849), up("3", 903), side("6", 950), up("8", 593)],
        [up("8", 485), dealer, up("8", 693), up("8", 903), up("3", 950), up("6", 997)],
    ):
        table.look(picture, pictures=12)
    assert labels(table.events).count("6") == 1
    assert labels(table.events).count("8") == 3
