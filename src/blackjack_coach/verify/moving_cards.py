"""Are cards counted exactly once when they move in other ways than on the practice table?

``python -m blackjack_coach.verify.moving_cards`` plays mock tables whose simulator stops for a moment while a card is
on its way, draws its animation only some times a second, or is watched by a slow computer. The app's own watcher reads
the pictures and its own session counts them. At the end the count is compared with the cards that were shown, and
each time that the table has been at rest for a moment, so are the cards that everybody has. Half of the tables look and
play like that of blackjacktrainer.fyi, the others are made up.

Ends with exit code 1 if a card was counted twice or made up, if more than one card in a hundred was missed, or if
somebody had the wrong cards more than once in a hundred comparisons.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import cv2

from ..app.session import GameSession
from ..config import AppConfig, VisionConfig, for_blackjacktrainer
from ..interfaces import LABEL_TO_VALUE, Calibration, Rect, Rules, full_shoe
from ..vision import TableWatcher
from ..vision.mock.looks import themed_look
from ..vision.mock.play import Scene, mock_scene, workers
from ..vision.mock.scene import VisibleCard
from .whose import wrongly_shown

TABLE, TRAINERS_TABLE = (1100, 720), (1512, 806)
#: After so many seconds without any change, what the app shows is compared with what lies there.
AT_REST = 0.8
#: How often a second the mock game moves on.
TICKS = 30
#: The chance, in each of them, that the simulator stops now while a card is on its way. It stops once for a card.
STOPS_NOW = 0.25


@dataclass(frozen=True, slots=True)
class Kind:
    name: str
    #: Seconds for which the simulator stands still once while a card is on its way.
    stops: float = 0.0
    #: How often a second the simulator draws its animation; 0: each time that it is looked at.
    drawn: float = 0.0
    #: Pictures a second that the app takes.
    taken: float = 15.0


KINDS = (
    Kind("as at the practice table"),
    Kind("stops for 0.15 s on the way", stops=0.15),
    Kind("stops for 0.4 s on the way", stops=0.4),
    Kind("drawn 10 times a second", drawn=10),
    Kind("drawn 12 times a second", drawn=12),
    Kind("watched 5 times a second", taken=5),
)


@dataclass(frozen=True, slots=True)
class Table:
    seed: int
    kind: Kind
    rounds: int = 4
    #: One that looks and plays like blackjacktrainer.fyi.
    trainers: bool = False

    @property
    def rules(self) -> Rules:
        return for_blackjacktrainer(AppConfig()).rules if self.trainers else Rules()

    def scene(self, seats: int) -> Scene:
        return mock_scene(
            self.seed,
            seats=seats,
            size=TRAINERS_TABLE if self.trainers else TABLE,
            rules=self.rules,
            look=themed_look("trainer", seed=self.seed, seats=seats) if self.trainers else None,
            rounds=self.rounds,
            animated=True,
            decision_delay=1.0,
        )


@dataclass(frozen=True, slots=True)
class Result:
    table: Table
    dealt: int
    missed: int
    #: Cards counted twice, or that were never there.
    too_many: int
    questions: int
    #: How often the cards that are shown were compared with those that lay there, and what was wrong, each time that
    #: anything was.
    compared: int = 0
    wrong: tuple[str, ...] = ()

    @property
    def right(self) -> bool:
        return not (self.missed or self.too_many or self.wrong)


def play(table: Table) -> Result:
    cv2.setNumThreads(1)
    kind, rng = table.kind, random.Random(f"moving cards {table.seed}")
    scene = table.scene(rng.randrange(3))
    line = scene.timeline
    calibration = Calibration(Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone)
    watcher = TableWatcher(calibration, VisionConfig(fps=kind.taken))
    session = GameSession(table.rules, manual=False)
    dealt: dict[int, int] = {}  # the value of each card that was shown face up, by its number
    stopped: set[int] = set()
    last_seen: dict[int, VisibleCard] = {}  # some tables take a lost hand away before the round is over
    compared, wrong, at_rest, places = 0, [], 0.0, None
    # ``t`` is the time that passes, ``shown`` how far the simulator has got.
    t = shown = stands_until = picture_due = 0.0
    while line.finished_at is None or shown < line.finished_at + 2.0:
        t += 1 / TICKS
        if t >= stands_until:
            shown += 1 / TICKS
            line.advance(shown)
            if kind.stops:
                for card in scene.cards_at(shown):
                    if not card.resting and card.number not in stopped and rng.random() < STOPS_NOW:
                        stopped.add(card.number)
                        stands_until = t + kind.stops
                        break
        if t >= picture_due:
            picture_due += 1 / kind.taken
            moment = math.floor(shown * kind.drawn) / kind.drawn if kind.drawn else shown
            frame = scene.frame(moment)
            for card in scene.cards_at(moment):
                if card.flat and card.resting and card.clear >= 0.85:
                    dealt[card.number] = LABEL_TO_VALUE[card.label]
            for event in watcher.process(frame, t):
                session.handle(event)
            cards = scene.cards_at(moment)
            last_seen |= {card.number: card for card in cards if card.flat}
            now = [(card.number, card.rank) for card in cards]
            if now != places or not all(card.resting for card in cards):
                at_rest, places = t, now
            elif cards and t - at_rest >= AT_REST:
                at_rest = math.inf
                compared += 1
                this_round = [c for c in last_seen.values() if c.round == max(c.round for c in cards)]
                missing = (Counter(dealt.values()) - _counted(session, table.rules)).total()
                if faults := wrongly_shown(session, this_round, missing):
                    wrong.append(f"{t:.1f} s: {', '.join(faults)}")
    want, got = Counter(dealt.values()), _counted(session, table.rules)
    missed, too_many = (want - got).total(), (got - want).total()
    return Result(table, len(dealt), missed, too_many, len(session.questions()), compared, tuple(wrong))


def _counted(session: GameSession, rules: Rules) -> Counter[int]:
    """So many cards of each value have been counted."""
    full = full_shoe(rules.decks)
    return +Counter({value: full[value - 1] - left for value, left in enumerate(session.unseen, 1)})


def report(results: Sequence[Result]) -> bool:
    """Prints a line for each kind. True if nothing was counted twice, and hardly anything missed or shown with the
    wrong person."""

    def line(name: str, some: Sequence[Result]) -> str:
        return (
            f"{name}: count right at {sum(r.right for r in some)} of {len(some)} tables; "
            f"{sum(r.dealt for r in some)} cards, {sum(r.missed for r in some)} missed, "
            f"{sum(r.too_many for r in some)} counted twice or made up; "
            f"somebody had the wrong cards {sum(len(r.wrong) for r in some)} of "
            f"{sum(r.compared for r in some)} times; {sum(r.questions for r in some)} questions"
        )

    for kind in dict.fromkeys(r.table.kind for r in results):
        print(line(kind.name, [r for r in results if r.table.kind == kind]))
    for trainers, name in ((True, "tables like the trainer's"), (False, "other tables")):
        if some := [r for r in results if r.table.trainers is trainers]:
            print(line(name, some))
    print(line("all together", results))
    cards, compared = sum(r.dealt for r in results), sum(r.compared for r in results)
    return (
        not any(r.too_many for r in results)
        and sum(r.missed for r in results) <= cards / 100
        and sum(len(r.wrong) for r in results) <= compared / 100
        and compared > 0
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.verify.moving_cards", description=__doc__
    )
    parser.add_argument("--tables", type=int, default=10, help="for each kind of movement")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4_900_000, help="seed of the first table")
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args(argv)
    numbered = ((kind, n) for n in range(options.tables) for kind in KINDS)
    tables = [
        Table(options.seed + number, kind, options.rounds, trainers=n % 2 == 1)
        for number, (kind, n) in enumerate(numbered)
    ]
    results = []
    with workers(options.processes) as pool:
        for result in pool.imap(play, tables):
            results.append(result)
            if not result.right:
                print(f"  not right: {result}", flush=True)
    right = report(results)
    print(
        "PASS"
        if right
        else "FAIL: a card was counted twice or made up, or more than 1 in 100 was missed or shown with the wrong person"
    )
    return 0 if right else 1


if __name__ == "__main__":
    raise SystemExit(main())
