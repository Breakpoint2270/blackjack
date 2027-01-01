"""A whole shoe from the first picture to the shuffle, and the referee who says whether every card was counted."""

import pytest

from blackjack_coach.interfaces import (
    CardRelabelled,
    CardRetracted,
    CardSeen,
    HandsLayout,
    NewRound,
    Rect,
    RoundGoesOn,
    ShuffleSeen,
    Source,
    Zone,
)
from blackjack_coach.vision import replay
from blackjack_coach.vision.mock.referee import Referee, Score
from blackjack_coach.vision.mock.scene import VisibleCard
from blackjack_coach.vision.mock.timeline import Truth
from blackjack_coach.vision.replay import Shoe, play, report


def test_a_whole_shoe_is_counted_without_a_mistake():
    """Drawn, recognised and tracked picture by picture, with two other players and everything that moves."""
    result = play(Shoe(2_900_500, 2, 0.2), speed=2.0)
    score, text = result.score, report(result)
    assert score.dealt > 70 and score.rounds >= 5, text
    assert (score.missed, score.doubled, score.phantoms, score.misread) == (0, 0, 0, 0), text
    assert (score.wrong_zone, score.wrong_hand, score.rounds_joined, score.rounds_torn) == (0, 0, 0, 0), text
    assert score.rounds_found == score.rounds, text
    assert (score.shuffles, score.shuffles_found, score.false_shuffles) == (1, 1, 0), text


@pytest.mark.parametrize(("times", "animated"), [(3, False), (2, True)])
def test_a_large_window_is_followed_just_as_well(times, animated):
    result = play(Shoe(2_900_502, 1, 0.5, rounds=3, times=times, animated=animated), speed=2.0)
    score, text = result.score, report(result)
    assert score.dealt >= 15 and score.rounds == 3, text
    assert (score.missed, score.doubled, score.phantoms, score.misread, score.asked) == (0, 0, 0, 0, 0), text
    assert f"{times} times the usual size" in text


def test_the_command_says_pass_or_fail(monkeypatch, capsys):
    monkeypatch.setattr(replay, "shoes_to_play", lambda count, first, large: [Shoe(first, 1, 0.5, rounds=1)])
    options = ["--shoes", "1", "--large", "0", "--seed", "2900501", "--processes", "1"]
    assert replay.main(options) == 0
    text = capsys.readouterr().out
    assert "missed 0, counted twice 0" in text
    assert text.rstrip().endswith("PASS")
    monkeypatch.setattr(replay, "is_clean", lambda score: False)
    assert replay.main(options) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_card_that_counted_twice_for_a_moment_is_a_mistake_too():
    """Nothing covers the table here. So no round may seem to be over before it is."""
    assert replay.is_clean(Score(dealt=70, reported=70, rounds=5, rounds_found=5))
    assert not replay.is_clean(Score(missed=1))
    assert not replay.is_clean(Score(doubled=1))
    assert not replay.is_clean(Score(rounds_torn=1))


def test_the_shoes_differ_in_seats_depth_and_look():
    shoes = replay.shoes_to_play(12, 2_500_000)
    assert len({s.seed for s in shoes}) == 12
    assert {s.seats for s in shoes} == {0, 1, 2, 3}
    assert {s.penetration for s in shoes} >= {0.5, 0.75}
    assert {s.held_out for s in shoes} == {(), ("font",), ("layout",)}
    assert {s.times for s in shoes} == {1.0}
    more = replay.shoes_to_play(12, 2_500_000, large=2)
    assert more[:12] == shoes and {s.times for s in more[12:]} == {2.0, 4.0}
    assert len({s.seed for s in more}) == 14 and {s.animated for s in more[12:]} == {True, False}


# -- The referee. --


class Match:
    """A round with a queen and a five of mine and the dealer's nine, all of them face up at 1.0 s."""

    def __init__(self) -> None:
        self.referee = Referee()
        self.queen, self.five = self.lying(1, "Q", 500), self.lying(2, "5", 520)
        self.nine = self.lying(3, "9", 500, Zone.DEALER)
        self.cards = [self.queen, self.five, self.nine]
        self.places: dict[int, Rect] = {}
        dealt = [Truth(1.0, {"type": "card", "seq": c.number, "round": 1}) for c in self.cards]
        self.watch(1.0, truth=dealt)

    @staticmethod
    def lying(
        number: int, label: str, x: float, zone: Zone = Zone.PLAYER, hand: int = 0, round: int = 1
    ) -> VisibleCard:
        y = 400 if zone is Zone.PLAYER else 100
        return VisibleCard(
            number=number, label=label, suit="h", zone=zone, hand=hand, round=round, rank=(x, y, 14, 20),
            face=(x - 5, y - 5, 80, 112), clear=1.0, flat=True, resting=True,
        )  # fmt: skip

    def watch(self, t: float, *events, truth=()) -> None:
        self.referee.watch(t, truth, self.cards, events, self.places)

    def report(self, card_id: int, card: VisibleCard, t: float = 1.2, **changes) -> None:
        """The vision reports this card, or something else at its place."""
        x, y, w, h = card.rank
        self.places[card_id] = Rect(int(x), int(y), int(w), int(h))
        what = {"label": card.label, "zone": card.zone} | changes
        self.watch(t, CardSeen(card_id, what.pop("label"), what.pop("zone"), t, **what))

    def report_all(self) -> None:
        self.report(1, self.queen)
        self.report(2, self.five, joins=1)
        self.report(3, self.nine)

    def score(self, *names: str) -> tuple[int, ...]:
        score = self.referee.score()
        return tuple(getattr(score, name) for name in names)


def test_a_perfect_report():
    match = Match()
    match.report_all()
    match.watch(9.0, NewRound(9.0), truth=[Truth(9.0, {"type": "round_end"})])
    names = ("missed", "doubled", "phantoms", "misread", "wrong_zone", "wrong_hand", "rounds_torn")
    assert match.score(*names) == (0,) * 7
    assert match.score("dealt", "reported", "rounds", "rounds_found") == (3, 3, 1, 1)
    assert match.referee.score().delays == pytest.approx([0.2] * 3)


def test_a_missed_and_a_doubled_card_do_not_cancel_each_other_out():
    match = Match()
    match.report(1, match.queen)
    match.report(2, match.queen, joins=1)
    match.report(3, match.nine)
    assert match.score("dealt", "reported", "missed", "doubled") == (3, 3, 1, 1)


def test_a_card_that_was_taken_back_and_reported_again_counts_once():
    match = Match()
    match.report_all()
    match.watch(2.0, CardRetracted(1))
    match.report(1, match.queen, joins=2)
    assert match.score("missed", "doubled") == (0, 0)
    match.watch(3.0, CardRetracted(1))
    assert match.score("missed") == (1,)


@pytest.mark.parametrize("bit_by_bit", [False, True])
def test_a_round_that_was_only_covered_is_torn_but_its_cards_count_once(bit_by_bit):
    match = Match()
    match.report_all()
    match.watch(4.0, NewRound(4.0))
    twice = ()
    if bit_by_bit:
        match.report(11, match.queen, t=5.0)
        match.report(13, match.nine, t=5.1)
        twice = ((11, 1), (13, 3))
    match.watch(5.2, RoundGoesOn((1, 2, 3), twice), *(CardRetracted(i) for i, _ in twice))
    ten = match.lying(4, "10", 540)
    match.cards.append(ten)
    match.watch(6.0, truth=[Truth(6.0, {"type": "card", "seq": 4, "round": 1})])
    match.report(4, ten, t=6.1, joins=2)
    match.watch(9.0, NewRound(9.0), truth=[Truth(9.0, {"type": "round_end"})])
    names = ("missed", "doubled", "misread", "wrong_hand", "rounds_joined", "rounds_torn")
    assert match.score(*names) == (0, 0, 0, 0, 0, 1)
    assert match.score("rounds", "rounds_found", "reported") == (1, 1, 4)


def test_a_round_that_is_said_to_go_on_although_it_does_not_is_noticed():
    match = Match()
    match.report_all()
    match.watch(4.5, NewRound(4.5))
    ace = match.lying(4, "A", 500, round=2)
    match.cards = [ace]
    match.watch(5.0, RoundGoesOn((1, 2, 3)))
    match.report(4, ace, t=5.2)
    assert match.score("rounds_joined") == (1,)


def test_a_card_counted_twice_that_is_never_taken_back_is_noticed():
    match = Match()
    match.report_all()
    match.watch(4.0, NewRound(4.0))
    match.report(11, match.queen, t=5.0)
    match.watch(5.2, RoundGoesOn((1, 2, 3)))
    assert match.score("doubled") == (1,)


def test_a_report_where_no_card_lies_is_a_phantom():
    match = Match()
    match.report_all()
    match.places[4] = Rect(900, 400, 14, 20)
    match.watch(2.0, CardSeen(4, "7", Zone.PLAYER, 2.0, joins=1))
    assert match.score("phantoms", "doubled", "missed") == (1, 0, 0)


def test_a_misread_card_that_is_corrected_in_time_is_right():
    match = Match()
    match.report(1, match.queen, label="K", needs_confirmation=True)
    match.report(2, match.five, joins=1)
    match.report(3, match.nine, zone=Zone.OTHER)
    assert match.score("misread", "misread_and_asked", "asked", "wrong_zone") == (1, 1, 1, 1)
    match = Match()
    match.report(1, match.queen, label="K")
    match.watch(2.0, CardRelabelled(1, "Q"))
    assert match.score("misread") == (0,)


def test_hands_after_a_split_are_compared_with_the_real_ones():
    def played(ten_joins: int) -> tuple[int, ...]:
        """8 and 8 are split, the left one gets a 3, the right one a 10."""
        match = Match()
        left, right = match.lying(1, "8", 400, hand=0), match.lying(2, "8", 600, hand=1)
        three, ten = match.lying(4, "3", 420, hand=0), match.lying(5, "10", 620, hand=1)
        match.cards = [left, right, match.nine, three, ten]
        match.watch(1.5, truth=[Truth(1.5, {"type": "card", "seq": n, "round": 1}) for n in (4, 5)])
        match.report(1, left)
        match.report(2, right, joins=1)
        match.watch(2.0, HandsLayout(((1,), (2,))))
        match.report(4, three, joins=1)
        match.report(5, ten, joins=ten_joins)
        match.watch(9.0, NewRound(9.0))
        return match.score("wrong_hand")

    assert played(ten_joins=2) == (0,)
    assert played(ten_joins=4) == (1,)


def test_rounds_that_are_torn_or_joined_are_noticed():
    match = Match()
    match.report(1, match.queen)
    match.watch(1.5, NewRound(1.5))
    match.report(2, match.five)
    assert match.score("rounds_torn", "rounds_joined") == (1, 0)

    match = Match()
    match.report_all()
    ace = match.lying(4, "A", 500, round=2)
    match.cards = [ace]
    match.report(4, ace, t=5.2)
    assert match.score("rounds_torn", "rounds_joined") == (0, 1)

    match = Match()
    match.report_all()
    match.watch(4.5, NewRound(4.5))
    match.cards = [ace]
    match.report(4, ace, t=5.2)  # before the truth says that it has come to rest
    match.watch(5.3, truth=[Truth(5.3, {"type": "card", "seq": 4, "round": 2})])
    assert match.score("rounds_torn", "rounds_joined", "missed") == (0, 0, 0)


def test_shuffles_found_asked_about_missed_and_invented():
    def heard(*events: ShuffleSeen) -> tuple[int, ...]:
        match = Match()
        match.watch(20.0, truth=[Truth(20.0, {"type": "shuffle"})])
        for event in events:
            match.watch(event.t, event)
        names = ("shuffles", "shuffles_found", "shuffles_asked", "false_shuffles", "needless_questions")
        return match.score(*names)

    def shuffle(t: float, doubted: bool = False) -> ShuffleSeen:
        return ShuffleSeen(t, Source.SCREEN, needs_confirmation=doubted)

    assert heard() == (1, 0, 0, 0, 0)
    assert heard(shuffle(20.5)) == (1, 1, 0, 0, 0)
    assert heard(shuffle(20.5, doubted=True)) == (1, 0, 1, 0, 0)
    assert heard(shuffle(10.0), shuffle(20.5), shuffle(60.0, doubted=True)) == (1, 1, 0, 1, 1)
