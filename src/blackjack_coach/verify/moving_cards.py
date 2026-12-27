"""Are cards counted exactly once when they move in other ways than on the practice table?

``python -m blackjack_coach.verify.moving_cards`` plays mock tables whose simulator stops for a moment while a card is
on its way, draws its animation only some times a second, or is watched by a slow computer. The app's own watcher reads
the pictures and its own session counts them. At the end the count is compared with the cards that were shown.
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
from ..config import VisionConfig
from ..interfaces import LABEL_TO_VALUE, Calibration, Rect, Rules, full_shoe
from ..vision import TableWatcher
from ..vision.mock.play import mock_scene, workers

TABLE = (1100, 720)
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


@dataclass(frozen=True, slots=True)
class Result:
    table: Table
    dealt: int
    missed: int
    #: Cards counted twice, or that were never there.
    too_many: int
    questions: int

    @property
    def right(self) -> bool:
        return not (self.missed or self.too_many)


def play(table: Table) -> Result:
    cv2.setNumThreads(1)
    kind, rng = table.kind, random.Random(f"moving cards {table.seed}")
    scene = mock_scene(
        table.seed, seats=rng.randrange(3), size=TABLE, rounds=table.rounds, animated=True, decision_delay=1.0
    )
    line = scene.timeline
    calibration = Calibration(Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone)
    watcher = TableWatcher(calibration, VisionConfig(fps=kind.taken))
    session = GameSession(Rules(), manual=False)
    dealt: dict[int, int] = {}  # the value of each card that was shown face up, by its number
    stopped: set[int] = set()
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
    want = Counter(dealt.values())
    full = full_shoe(Rules().decks)
    got = +Counter({value: full[value - 1] - left for value, left in enumerate(session.unseen, 1)})
    return Result(table, len(dealt), (want - got).total(), (got - want).total(), len(session.questions()))


def report(results: Sequence[Result]) -> bool:
    """Prints a line for each kind. True if nothing was counted twice and hardly anything was missed."""

    def line(name: str, some: Sequence[Result]) -> str:
        return (
            f"{name}: count right at {sum(r.right for r in some)} of {len(some)} tables; "
            f"{sum(r.dealt for r in some)} cards, {sum(r.missed for r in some)} missed, "
            f"{sum(r.too_many for r in some)} counted twice or made up; "
            f"{sum(r.questions for r in some)} questions"
        )

    for kind in dict.fromkeys(r.table.kind for r in results):
        print(line(kind.name, [r for r in results if r.table.kind == kind]))
    print(line("all together", results))
    cards = sum(r.dealt for r in results)
    return not any(r.too_many for r in results) and sum(r.missed for r in results) <= cards / 100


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
    tables = [Table(options.seed + number, kind, options.rounds) for number, (kind, _) in enumerate(numbered)]
    results = []
    with workers(options.processes) as pool:
        for result in pool.imap(play, tables):
            results.append(result)
            if not result.right:
                print(f"  not right: {result}", flush=True)
    right = report(results)
    print("PASS" if right else "FAIL: a card was counted twice or made up, or more than 1 in 100 was missed")
    return 0 if right else 1


if __name__ == "__main__":
    raise SystemExit(main())
