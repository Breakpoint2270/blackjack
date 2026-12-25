"""Convenience: a whole mock table from one seed, and labelled examples cut out of its pictures."""

from __future__ import annotations

import multiprocessing
import os
import random
import sys
from collections.abc import Iterator, Sequence
from multiprocessing.pool import Pool

import numpy as np
from PySide6.QtGui import QGuiApplication

from ...interfaces import Rules
from ..corners import find_corners
from ..patches import cut_patch
from ..symbols import darkness_image
from .game import Game, HouseStyle, Policy, basic_strategy
from .looks import Look, random_look, without_animation
from .scene import Scene, VisibleCard
from .timeline import Timeline

#: x, y, width, height in pixels.
Box = tuple[float, float, float, float]

#: A rank counts as readable when at least this share of it is uncovered.
READABLE = 0.9
#: With less than this share uncovered not even a guess is worth learning.
_LEAST_CLEAR = 0.5


def ensure_qt() -> QGuiApplication:
    """Fonts and painting need a running Qt, but no window and, on Linux, no screen."""
    running = QGuiApplication.instance()
    if running is not None:
        return running  # type: ignore[return-value]
    if sys.platform.startswith("linux"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QGuiApplication([sys.argv[0]])


def workers(count: int) -> Pool:
    """Processes for long jobs. Each keeps to one processor core, or else they get in each other's way."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy reads this when it is loaded there
    return multiprocessing.get_context("spawn").Pool(count)


def house_style(seed: int) -> HouseStyle:
    """Habits of the table that belong to a seed."""
    rng = random.Random(f"mock house {seed}")
    return HouseStyle(
        hole_card_first=rng.random() < 0.2,
        show_hole_when_all_bust=rng.random() < 0.8,
        clear_busted_hands=rng.random() < 0.25,
        split_hands_filled_together=rng.random() < 0.6,
    )


def mock_scene(
    seed: int,
    *,
    seats: int = 0,
    size: tuple[int, int] = (1100, 720),
    rules: Rules | None = None,
    look: Look | None = None,
    held_out: Sequence[str] = (),
    crowded: bool | None = None,
    speed: float = 1.0,
    shoes: int = 0,
    rounds: int = 0,
    penetration_jitter: float = 0.05,
    decision_delay: float = 0.6,
    policy: Policy = basic_strategy,
    interactive: bool = False,
    animated: bool = True,
) -> Scene:
    """The table that belongs to a seed: its look, its habits and its cards. If it is ``interactive``, it waits
    for somebody to press its buttons. If it is not ``animated``, cards are there from one moment to the next."""
    ensure_qt()
    rules = rules or Rules()
    look = look or random_look(
        seed, seats=seats, max_hands=rules.max_split_hands, held_out=held_out, crowded=crowded
    )
    if not animated:
        look = without_animation(look)
    game = Game(
        rules,
        house_style(seed),
        seats=seats,
        my_place=look.board.my_place,
        seed=seed,
        penetration_jitter=penetration_jitter,
        shoes=shoes,
        rounds=rounds,
        policy=policy,
    )
    line = Timeline(look, game, size, speed=speed, decision_delay=decision_delay, interactive=interactive)
    return Scene(line)


def random_moments(
    scene: Scene, count: int, seed: int, spacing: tuple[float, float] = (2.0, 9.0)
) -> Iterator[float]:
    """Moves the scene on to ``count`` random moments, at least a few cards apart, and yields each time."""
    rng = random.Random(f"mock moments {seed}")
    t = 0.0
    for _ in range(count):
        goal = t + rng.uniform(*spacing)
        while t < goal:
            t = min(goal, t + 0.25)
            scene.timeline.advance(t)
        yield t


def same_symbol(box: Box, rank: Box) -> bool:
    """Does the box frame exactly this rank? Blur may make it a little larger, but hardly any ink may be cut off."""
    larger, smaller = 1.3 + 0.05 * rank[3], 0.8 + 0.05 * rank[3]
    return all(-smaller <= extra <= larger for extra in _overhang(box, rank))


def _visible_part(box: Box, card: VisibleCard) -> bool:
    """Is this what the next card has left of the rank?"""
    inside = all(extra <= 1.3 + 0.05 * card.rank[3] for extra in _overhang(box, card.rank))
    return inside and box[2] * box[3] >= 0.75 * card.clear * card.rank[2] * card.rank[3]


def _hard_to_say(box: Box, card: VisibleCard) -> bool:
    """Almost the rank, or a piece that may well look like all of it, such as the upper half of a 7."""
    extra = _overhang(box, card.rank)
    if all(abs(e) <= 2 * (1.7 + 0.08 * card.rank[3]) for e in extra):
        return True
    piece = all(e <= 1 for e in extra) and box[2] * box[3] >= 0.4 * card.rank[2] * card.rank[3]
    return piece and card.label != "10"


def _overhang(box: Box, rank: Box) -> tuple[float, float, float, float]:
    """How far the box reaches beyond the rank on each side."""
    return (
        rank[0] - box[0],
        rank[1] - box[1],
        box[0] + box[2] - rank[0] - rank[2],
        box[1] + box[3] - rank[1] - rank[3],
    )


def _touches(a: Box, b: Box) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def labelled_patches(frame: np.ndarray, cards: Sequence[VisibleCard]) -> list[tuple[np.ndarray, str]]:
    """What the detector cuts out of a picture, labelled with the truth.

    A rank that is partly covered by the next card has its true label, too. An 8 without its lower part looks
    like other ranks, and from such examples the network learns not to be sure. Everything that is no rank, or
    not exactly one, is "junk": pips, half a "10", a rank together with its suit. Left out are doubtful pieces
    and digits that are printed on something else than a card. Those look like ranks, and it is the detector's
    job to see that they are not on a card.
    """
    dark = darkness_image(frame)
    examples = []
    for symbol in find_corners(frame, dark):
        box = (symbol.box.x, symbol.box.y, symbol.box.w, symbol.box.h)
        near = [c for c in cards if _touches(box, c.rank)]
        whole = next((c for c in near if c.clear >= READABLE and same_symbol(box, c.rank)), None)
        part = next((c for c in near if _LEAST_CLEAR <= c.clear < READABLE and _visible_part(box, c)), None)
        if whole is not None or part is not None:
            label = (whole or part).label
        elif near:
            if any(_hard_to_say(box, c) or c.clear < READABLE or not c.flat for c in near):
                continue
            label = "junk"
        elif symbol.sure:
            label = "junk"
        else:
            continue
        examples.append((cut_patch(dark, symbol.box, symbol.paper), label))
    return examples
