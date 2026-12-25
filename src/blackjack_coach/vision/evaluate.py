"""How well are cards read in single pictures? Measured on mock tables that nobody has looked at before.

``python -m blackjack_coach.vision.evaluate`` draws random moments of games with random looks, with animations,
chips, banners and a mouse pointer, and compares what the recogniser says with what lies there. The seeds
from 2,000,000 on are used for nothing else.

* A card counts as *visible* if it lies face up and at least 90% of its rank is uncovered.
* Accuracy = visible cards read rightly / (visible cards + phantoms). A phantom is a card reported where none
  is, or a wrong reading of a card that is too much covered to count as visible.
* The main number is for the fonts and layouts that also occur in training. Some others were kept out of it
  altogether, and get numbers of their own. So do windows that are larger, as on high-resolution screens.

Ends with exit code 1 if any of these numbers is below 99%.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from functools import partial

import cv2

from ..config import VisionConfig
from ..interfaces import Calibration, FrameObservation, Rect
from .mock.play import READABLE, mock_scene, random_moments, workers
from .mock.scene import Scene, VisibleCard
from .ranks import load_rank_model
from .reader import CardReader

FIRST_SEED = 2_000_000
REQUIRED = 0.99

#: The sets that are measured: name, share of the pictures, and what is special about them.
_SETS = (
    ("known fonts and layouts", 1.0, {}),
    ("fonts never seen in training", 0.25, {"held_out": ("font",)}),
    ("layouts never seen in training", 0.25, {"held_out": ("layout",)}),
    ("large windows", 0.1, {"large": True}),
)
#: So many times larger than usual are large windows.
_SIZES = (1.5, 2.0, 3.0, 4.0)


@dataclass
class Tally:
    """Sums over pictures. Can be added."""

    pictures: int = 0
    perfect: int = 0
    visible: int = 0
    right: int = 0
    missed: int = 0
    misread: int = 0
    phantoms: int = 0
    wrong_zone: int = 0
    #: Right readings and mistakes (misreadings, phantoms) of which the app would ask the user.
    asked_right: int = 0
    asked_wrong: int = 0
    #: Cards that are partly covered: how many there are, and how many were read rightly all the same.
    covered: int = 0
    covered_right: int = 0
    seconds: list[float] = field(default_factory=list)
    mix_ups: Counter[str] = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)

    def __add__(self, other: Tally) -> Tally:
        return Tally(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(Tally)})

    @property
    def accuracy(self) -> float:
        return self.right / max(1, self.visible + self.phantoms)


def calibration_of(scene: Scene) -> Calibration:
    """What the user would have marked on this table."""
    return Calibration(Rect(0, 0, *scene.pixels), scene.timeline.dealer_zone, scene.timeline.player_zone)


def compare(seen: FrameObservation, cards: Sequence[VisibleCard], ask_below: float, where: str = "") -> Tally:
    """What was seen in one picture against what lies there."""
    tally = Tally(pictures=1)
    readings = list(seen.cards)
    for card in sorted(cards, key=lambda c: -c.clear):
        x, y, w, h = card.rank
        visible = card.flat and card.clear >= READABLE
        tally.visible += visible
        tally.covered += not visible
        near = [
            r
            for r in readings
            if abs(r.box.center[0] - x - w / 2) <= 0.6 * max(w, h)
            and abs(r.box.center[1] - y - h / 2) <= 0.6 * h
        ]
        if not near:
            if visible:
                tally.missed += 1
                tally.notes.append(f"{where}: {card.label} at {x:.0f},{y:.0f} missed")
            continue
        reading = min(near, key=lambda r: abs(r.box.center[0] - x - w / 2))
        readings.remove(reading)
        asked = reading.confidence < ask_below
        right = reading.label == card.label
        if right and visible:
            tally.right += 1
            tally.asked_right += asked
            # A card on its way crosses other zones.
            tally.wrong_zone += card.resting and reading.zone is not card.zone
        elif right:
            tally.covered_right += 1
        else:
            tally.misread += visible
            tally.phantoms += not visible
            tally.asked_wrong += asked
            tally.mix_ups[f"{card.label} as {reading.label}"] += 1
            state = f"{card.clear:.0%} visible" + ("" if card.flat else ", turning")
            tally.notes.append(
                f"{where}: {card.label} at {x:.0f},{y:.0f} read as {reading.label} "
                f"({reading.confidence:.2f}), {state}"
            )
    for reading in readings:
        tally.phantoms += 1
        tally.asked_wrong += reading.confidence < ask_below
        tally.notes.append(f"{where}: {reading.label} ({reading.confidence:.2f}) seen at {reading.box}")
    tally.perfect = tally.right == tally.visible and not tally.phantoms and not tally.wrong_zone
    return tally


def examine(seed: int, *, moments: int, held_out: Sequence[str] = (), large: bool = False) -> Tally:
    """Random moments of the game that belongs to one seed."""
    cv2.setNumThreads(1)
    times = _SIZES[seed // 4 % len(_SIZES)] if large else 1.0
    scene = mock_scene(seed, seats=seed % 4, held_out=held_out, times=times)
    reader = CardReader(calibration_of(scene), load_rank_model())
    total = Tally()
    for t in random_moments(scene, moments, seed):
        frame = scene.frame(t)
        start = time.perf_counter()
        seen = reader.observe(frame, t)
        seconds = time.perf_counter() - start
        tally = compare(seen, scene.cards_at(t), VisionConfig().ask_below, f"seed {seed}, {t:.2f} s")
        tally.seconds.append(seconds)
        total += tally
    return total


def _report(name: str, tally: Tally) -> str:
    wrong = tally.misread + tally.phantoms
    speed = sorted(tally.seconds)
    lines = [
        f"{name}: {tally.accuracy:.3%} of {tally.visible + tally.phantoms:,} cards",
        f"  pictures {tally.pictures:,}, all cards right in {tally.perfect / max(1, tally.pictures):.2%}",
        f"  visible cards {tally.visible:,}: right {tally.right:,}, missed {tally.missed}, "
        f"misread {tally.misread}; phantoms {tally.phantoms}; right but in the wrong zone {tally.wrong_zone}",
        f"  would ask about {tally.asked_right / max(1, tally.right):.3%} of the right readings "
        f"and about {tally.asked_wrong} of {wrong} mistakes",
        f"  partly covered cards {tally.covered:,}, of which {tally.covered_right:,} were read rightly",
        f"  time per picture: median {1000 * speed[len(speed) // 2]:.0f} ms, "
        f"99% within {1000 * speed[int(0.99 * len(speed))]:.0f} ms",
    ]
    if tally.mix_ups:
        lines.append("  mix-ups: " + ", ".join(f"{k} ({n})" for k, n in tally.mix_ups.most_common(8)))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.vision.evaluate", description=__doc__)
    parser.add_argument("--pictures", type=int, default=2400, help="pictures with known fonts and layouts")
    parser.add_argument("--per-look", type=int, default=4, help="pictures from each game")
    parser.add_argument("--seed", type=int, default=FIRST_SEED, help="first seed")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--notes", type=int, default=0, metavar="N", help="list the first N mistakes")
    options = parser.parse_args(argv)
    results = []
    with workers(options.processes) as pool:
        seed = options.seed
        for name, share, special in _SETS:
            looks = max(1, round(share * options.pictures / options.per_look))
            work = partial(examine, moments=options.per_look, **special)
            tally = sum(pool.imap(work, range(seed, seed + looks), chunksize=4), Tally())
            seed += looks
            results.append(tally)
            print(_report(name, tally), flush=True)
            for note in tally.notes[: options.notes]:
                print("    " + note)
            print()
    lowest = min(tally.accuracy for tally in results)
    passed = lowest >= REQUIRED
    print(f"{'PASS' if passed else 'FAIL'}: {lowest:.3%} or more in every set, required are {REQUIRED:.0%}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
