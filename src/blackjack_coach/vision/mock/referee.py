"""Compares what the vision reported with what really happened on the mock table, card by card.

Every reported card is matched with the physical card that lay at that place at that moment. So a missed and
a doubled card cannot cancel each other out, and a right total by accident does not count. The one exception:
two cards of the same rank in the same hand may be mistaken for each other, because nobody could tell.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from itertools import permutations

from ...interfaces import (
    CardRelabelled,
    CardRetracted,
    CardSeen,
    HandsLayout,
    NewRound,
    Rect,
    RoundGoesOn,
    ShuffleSeen,
    TableEvent,
    Zone,
)
from .play import READABLE
from .scene import VisibleCard
from .timeline import Truth

#: A shuffle may be reported this long after its banner came up.
_SHUFFLE_PATIENCE = 6.0


@dataclass
class Score:
    """Counts for one or more shoes. Everything from ``missed`` on should be zero."""

    dealt: int = 0
    reported: int = 0
    rounds: int = 0
    rounds_found: int = 0
    shuffles: int = 0
    shuffles_found: int = 0
    shuffles_asked: int = 0  # the user was asked whether there was one, and there was
    splits: int = 0
    asked: int = 0
    missed: int = 0
    doubled: int = 0
    phantoms: int = 0  # reported where no card was
    misread: int = 0
    misread_and_asked: int = 0
    wrong_zone: int = 0
    wrong_hand: int = 0
    rounds_joined: int = 0  # the next round began without a word
    rounds_torn: int = 0  # a new round was reported in the middle of one
    false_shuffles: int = 0
    needless_questions: int = 0  # whether the shoe was shuffled, when it was not
    #: Seconds from coming to rest to being reported, for each card that could be read at once.
    delays: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __add__(self, other: Score) -> Score:
        return Score(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(Score)})


class Referee:
    """Watches one table: ``watch`` for every picture, ``score`` at the end."""

    def __init__(self) -> None:
        self._score = Score()
        self._truth: dict[int, VisibleCard] = {}  # each physical card as last seen
        self._dealt: dict[int, float] = {}  # physical card -> when it lay open
        self._readable_since: dict[int, float] = {}
        self._reports: defaultdict[int, list[int]] = defaultdict(list)  # physical card -> event ids
        self._card_of: dict[int, int] = {}  # event id -> physical card, 0 for none
        self._labels: dict[int, str] = {}  # event id -> label as it stands
        self._groups: list[list[int]] = []  # my hands of the current round, as event ids
        #: Those of the last round, and how many cards were in a wrong one.
        self._last_groups: tuple[list[list[int]], int] = [], 0
        self._twice: set[int] = set()  # event ids of cards that had been reported before
        self._asked: set[int] = set()
        self._shuffles: list[float] = []
        self._shuffles_heard: list[float] = []
        self._shuffles_doubted: list[float] = []
        self._latest_round = 0
        self._fresh = True  # a new round was announced and no card has come since
        self._split_rounds: set[tuple[int, int]] = set()

    def watch(
        self,
        t: float,
        truth: Iterable[Truth],
        cards: Sequence[VisibleCard],
        events: Iterable[TableEvent],
        places: Mapping[int, Rect],
    ) -> None:
        """One picture: what became true, what lies there, what was reported, where the reported cards are."""
        for line in truth:
            self._note_truth(line)
        for card in cards:
            self._truth[card.number] = card
            if card.flat and card.resting and card.clear >= READABLE:
                self._readable_since.setdefault(card.number, t)
        #: Cards taken back just now. If one is reported anew while it is covered, this tells which one it is.
        taken_back: list[VisibleCard] = []
        for event in events:
            match event:
                case CardSeen():
                    self._card(event, t, cards, places, taken_back)
                case CardRelabelled(card_id=i, label=label):
                    self._labels[i] = label
                case CardRetracted(card_id=i):
                    if number := self._card_of.get(i, 0):
                        taken_back.append(self._truth[number])
                    self._retract(i)
                case HandsLayout(hands=hands):
                    self._groups = [list(h) for h in hands]
                case NewRound():
                    self._close_hands()
                    self._score.rounds_found += 1
                    self._fresh = True
                case RoundGoesOn(twice=twice):
                    self._go_on(t, dict(twice))
                case ShuffleSeen(needs_confirmation=doubted):
                    (self._shuffles_doubted if doubted else self._shuffles_heard).append(t)

    def _note_truth(self, line: Truth) -> None:
        data = line.data
        match data["type"]:
            case "card":
                self._dealt[data["seq"]] = line.t
            case "split":
                self._split_rounds.add((data["shoe"], data["round"]))
            case "round_end":
                self._score.rounds += 1
            case "shuffle":
                self._shuffles.append(line.t)

    def _card(
        self,
        event: CardSeen,
        t: float,
        cards: Sequence[VisibleCard],
        places: Mapping[int, Rect],
        taken_back: list[VisibleCard],
    ) -> None:
        score = self._score
        box = places.get(event.card_id)
        if box is None:
            again = [c for c in taken_back if (c.label, c.zone) == (event.label, event.zone)]
            truth = next((c for c in again if not self._reports[c.number]), None)
        else:
            truth = min(cards, key=lambda c: _apart(box, c), default=None)
            if truth is not None and _apart(box, truth) > 0.6 * max(truth.rank[2], truth.rank[3]):
                truth = None
        if truth is None:
            self._card_of[event.card_id] = 0
            score.phantoms += 1
            score.notes.append(f"{t:.1f} s: {event.label} reported at {box}, where no card is")
            return
        if self._reports[truth.number]:
            twins = (c for c in cards if (c.label, c.zone, c.hand) == (truth.label, truth.zone, truth.hand))
            truth = next((c for c in twins if not self._reports[c.number]), truth)
        number = truth.number
        self._card_of[event.card_id] = number
        self._labels[event.card_id] = event.label
        if event.needs_confirmation:
            self._asked.add(event.card_id)
        if self._reports[number]:
            self._twice.add(event.card_id)
            score.doubled += 1
            score.notes.append(f"{t:.1f} s: {truth.label}{truth.suit} (card {number}) reported again")
        elif number in self._dealt:
            since = max(self._dealt[number], self._readable_since.get(number, t))
            score.delays.append(t - since)
        self._reports[number].append(event.card_id)
        if event.zone is not truth.zone:
            score.wrong_zone += 1
            score.notes.append(f"{t:.1f} s: card {number} in zone {event.zone}, not {truth.zone}")
        if truth.round != self._latest_round and not self._fresh and self._latest_round:
            score.rounds_joined += 1
            score.notes.append(f"{t:.1f} s: round {truth.round} began without notice")
        if truth.round == self._latest_round and self._fresh:
            score.rounds_torn += 1
            score.notes.append(f"{t:.1f} s: new round reported in the middle of round {truth.round}")
        self._latest_round, self._fresh = truth.round, False
        if event.zone is Zone.PLAYER:
            group = next((g for g in self._groups if event.joins in g), None)
            if group is None:
                self._groups.append([event.card_id])
            else:
                group.append(event.card_id)

    def _retract(self, card_id: int) -> None:
        number = self._card_of.get(card_id, 0)
        if card_id in self._reports[number]:
            self._reports[number].remove(card_id)
        self._groups = [g for g in ([i for i in g if i != card_id] for g in self._groups) if g]

    def _go_on(self, t: float, first: Mapping[int, int]) -> None:
        """The new round reported last was none. ``first``: the first number of each card that was counted twice."""
        score = self._score
        score.rounds_found -= 1
        if self._fresh:  # otherwise the cards that were reported since have told it
            score.rounds_torn += 1
            score.notes.append(f"{t:.1f} s: new round reported in the middle of round {self._latest_round}")
        score.doubled -= len(self._twice & first.keys())
        groups, strays = self._last_groups
        score.wrong_hand -= strays
        for since in self._groups:
            ids = [first.get(i, i) for i in since]
            group = next((g for g in groups if not set(ids).isdisjoint(g)), None)
            if group is None:
                groups.append(ids)
            else:
                group += [i for i in ids if i not in group]
        self._groups, self._last_groups, self._fresh = groups, ([], 0), False

    def _close_hands(self) -> None:
        """At the end of a round: were the cards of my hands kept apart rightly? Judged by rank."""
        reported = [Counter(self._labels[i] for i in group if self._card_of[i]) for group in self._groups]
        cards = [self._truth[n] for group in self._groups for i in group if (n := self._card_of[i])]
        real = [Counter(c.label for c in cards if c.hand == hand) for hand in sorted({c.hand for c in cards})]
        real += [Counter()] * (len(reported) - len(real))
        together = max(
            (
                sum((a & b).total() for a, b in zip(reported, order, strict=False))
                for order in permutations(real, len(reported))
            ),
            default=0,
        )
        strays = sum(r.total() for r in reported) - together
        if strays:
            self._score.wrong_hand += strays
            shown = " / ".join(" ".join(sorted(r.elements())) for r in reported)
            truth = " / ".join(" ".join(sorted(r.elements())) for r in real)
            self._score.notes.append(f"round {self._latest_round}: hands {shown} instead of {truth}")
        self._last_groups, self._groups = (self._groups, strays), []

    def unreported(self) -> list[int]:
        """Numbers of the cards that were dealt and never reported."""
        return [number for number in self._dealt if not self._reports[number]]

    def score(self) -> Score:
        """The result, after the last picture."""
        self._close_hands()
        score = self._score
        score.dealt = len(self._dealt)
        score.reported = sum(len(ids) for n, ids in self._reports.items() if n)
        score.splits = len(self._split_rounds)
        for number in self._dealt:
            truth = self._truth[number]
            ids = self._reports[number]
            if not ids:
                score.missed += 1
                seen = "readable" if number in self._readable_since else "never readable"
                score.notes.append(f"{truth.label}{truth.suit} (card {number}, {truth.zone}, {seen}) missed")
                continue
            last = ids[-1]
            asked = last in self._asked
            score.asked += asked
            if self._labels[last] != truth.label:
                score.misread += 1
                score.misread_and_asked += asked
                score.notes.append(f"{truth.label}{truth.suit} (card {number}) read as {self._labels[last]}")
        score.shuffles = len(self._shuffles)
        heard, doubted = list(self._shuffles_heard), list(self._shuffles_doubted)
        for start in self._shuffles:
            for times in (heard, doubted):
                match = next((t for t in times if 0 <= t - start <= _SHUFFLE_PATIENCE), None)
                if match is not None:
                    times.remove(match)
                    score.shuffles_found += times is heard
                    score.shuffles_asked += times is doubted
                    break
        score.false_shuffles, score.needless_questions = len(heard), len(doubted)
        score.notes += [f"{t:.1f} s: a shuffle reported that was none" for t in heard]
        score.notes += [f"{t:.1f} s: needless question about a shuffle" for t in doubted]
        return score


def _apart(box: Rect, card: VisibleCard) -> float:
    x, y, w, h = card.rank
    cx, cy = box.center
    return max(abs(cx - x - w / 2), abs(cy - y - h / 2))
