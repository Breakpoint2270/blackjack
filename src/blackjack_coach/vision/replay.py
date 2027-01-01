"""Plays whole shoes in front of the eyes of the app and checks that every card is counted exactly once.

``python -m blackjack_coach.vision.replay`` draws the mock table picture by picture, 15 per second of play,
with every animation, badge, banner and mouse pointer, and gives the pictures to the same ``TableWatcher`` that
the app uses. The mock table knows what it dealt; the referee compares. The shoes have looks, seats, layouts
and depths of their own, and their seeds, from 2,000,000 on, are used for nothing else.

Ends with exit code 1 if a single card was missed or counted twice.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2

from ..config import VisionConfig
from ..interfaces import Rules
from .evaluate import calibration_of
from .mock.play import mock_scene, workers
from .mock.referee import Referee, Score
from .ranks import load_rank_model
from .watcher import TableWatcher

FIRST_SEED = 2_500_000


@dataclass(frozen=True, slots=True)
class Shoe:
    """What is played."""

    seed: int
    seats: int
    penetration: float
    held_out: tuple[str, ...] = ()
    #: Stop after so many rounds. 0: play the whole shoe.
    rounds: int = 0
    #: Cards slide and turn over, or are simply there from one moment to the next.
    animated: bool = True
    #: The window and all that is in it are so many times larger than usual, as on a high-resolution screen.
    times: float = 1.0

    def __str__(self) -> str:
        known = f", new {' and '.join(self.held_out)}" if self.held_out else ""
        moves = "" if self.animated else ", no animation"
        size = "" if self.times == 1 else f", {self.times:g} times the usual size"
        return (
            f"seed {self.seed}, {self.seats} other players, {self.penetration:.0%} dealt{known}{moves}{size}"
        )


@dataclass(frozen=True, slots=True)
class Result:
    shoe: Shoe
    score: Score
    #: Pictures given to the watcher, how many of them had changed, and the seconds it needed for each.
    pictures: int
    changed: int
    seconds: list[float]
    took: float


def play(shoe: Shoe, *, fps: float = 15.0, speed: float = 1.0) -> Result:
    """Plays until the shoe is shuffled, and a little further, to see that the next one starts afresh."""
    cv2.setNumThreads(1)
    begin = time.perf_counter()
    rules = replace(Rules(), penetration=shoe.penetration)
    scene = mock_scene(
        shoe.seed,
        seats=shoe.seats,
        rules=rules,
        held_out=shoe.held_out,
        shoes=1,
        rounds=shoe.rounds,
        speed=speed,
        animated=shoe.animated,
        times=shoe.times,
    )
    line = scene.timeline
    watcher = TableWatcher(calibration_of(scene), VisionConfig(fps=fps), load_rank_model())
    referee = Referee()
    number, changed, seconds = 0, 0, []
    frame, last = None, 0.0
    while line.finished_at is None or last <= line.finished_at + 2:
        t = number / fps
        line.advance(t)
        if frame is None or line.moved(last, t):
            frame = scene.frame(t)
            changed += 1
        start = time.perf_counter()
        events = watcher.process(frame, t)
        seconds.append(time.perf_counter() - start)
        referee.watch(t, line.truth(t), scene.cards_at(t), events, watcher.places)
        number, last = number + 1, t
    return Result(shoe, referee.score(), number, changed, seconds, time.perf_counter() - begin)


def report(result: Result) -> str:
    s = result.score
    delays = sorted(s.delays) or [0.0]
    busy = sorted(result.seconds)
    lines = [
        str(result.shoe),
        f"  cards dealt {s.dealt}, reported {s.reported}: missed {s.missed}, counted twice {s.doubled}, "
        f"phantoms {s.phantoms}, misread {s.misread} (asked about {s.misread_and_asked}), "
        f"wrong zone {s.wrong_zone}, wrong hand {s.wrong_hand}; asked {s.asked} times in all",
        f"  rounds {s.rounds}, found {s.rounds_found}, joined {s.rounds_joined}, torn {s.rounds_torn}; "
        f"splits {s.splits}; {_shuffles(s)}",
        f"  reported after coming to rest: median {delays[len(delays) // 2]:.2f} s, "
        f"95% within {delays[int(0.95 * len(delays))]:.2f} s; pictures {result.pictures:,}, "
        f"changed {result.changed:,}, {1000 * sum(busy) / len(busy):.1f} ms each on average, "
        f"99% within {1000 * busy[int(0.99 * len(busy))]:.0f} ms",
    ]
    return "\n".join(lines + ["    " + note for note in s.notes[:20]])


def _shuffles(score: Score) -> str:
    return (
        f"shuffles {score.shuffles}, found {score.shuffles_found}, asked about {score.shuffles_asked}, "
        f"false {score.false_shuffles}, needless questions {score.needless_questions}"
    )


def is_clean(score: Score) -> bool:
    """In a round that is torn and goes on, cards count twice for a moment. The score of doubled ones no longer tells."""
    return score.missed == score.doubled == score.rounds_torn == 0


def shoes_to_play(count: int, first: int, large: int = 0) -> list[Shoe]:
    """Different looks and tables: every number of seats, normal and deep shoes, now and then an unknown look, and
    every third one without animation. Some more are played in large windows."""
    depths = (0.5, 0.5, 0.75, 0.5, 0.85, 0.5)
    unknown: tuple[tuple[str, ...], ...] = ((), (), (), ("font",), (), ("layout",))
    shoes = [Shoe(first + n, n % 4, depths[n % 6], unknown[n % 6], animated=n % 3 != 1) for n in range(count)]
    return shoes + [
        Shoe(first + count + n, 1 + n % 3, 0.5, animated=n % 2 == 0, times=(2.0, 4.0, 3.0)[n % 3])
        for n in range(large)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.vision.replay", description=__doc__)
    parser.add_argument("--shoes", type=int, default=12)
    parser.add_argument(
        "--large", type=int, default=2, help="more shoes, in windows of 2 to 4 times the size"
    )
    parser.add_argument("--seed", type=int, default=FIRST_SEED, help="seed of the first shoe")
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args(argv)
    total, clean = Score(), True
    with workers(options.processes) as pool:
        for result in pool.imap(play, shoes_to_play(options.shoes, options.seed, options.large)):
            print(report(result), flush=True)
            total += result.score
            clean &= is_clean(result.score)
    print(
        f"\n{options.shoes + options.large} shoes, {total.dealt:,} cards: missed {total.missed}, counted twice {total.doubled}, "
        f"phantoms {total.phantoms}, misread {total.misread}, wrong zone {total.wrong_zone}, "
        f"wrong hand {total.wrong_hand}; rounds {total.rounds_found} of {total.rounds}; {_shuffles(total)}"
    )
    print("PASS" if clean else "FAIL: cards were missed or counted twice")
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
