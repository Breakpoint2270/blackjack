"""Trains the recogniser for the ranks.

On the user's computer ``train_rank_model`` goes on from the recogniser that comes with the app. So a few
corrections are enough to teach it another font, and what it knows already is not lost.

``python -m blackjack_coach.vision.train`` made the recogniser that comes with the app. It plays on mock
tables with many looks, takes everything that the symbol finder finds there, labels it with what really lies
there, and trains a network with it. So training and use see the same things, including all that is no rank.
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from ..interfaces import Rect
from .corners import find_corners, paper_around
from .network import Network, fit, untrained, with_best_temperature
from .patches import cut_patch
from .ranks import BUILT_IN, JUNK, LABELS, SIZE, built_in
from .ranks import save as save_rank_model
from .symbols import darkness_image, symbols_on_paper

__all__ = ["load_base_patches", "save_rank_model", "train_rank_model"]

BASE_PATCHES = BUILT_IN.with_name("base_patches.npz")

_HIDDEN = 96


def load_base_patches() -> tuple[np.ndarray, np.ndarray]:
    """Patches and labels that stand for all that the recogniser was trained with."""
    with np.load(BASE_PATCHES, allow_pickle=False) as saved:
        return saved["patches"], saved["labels"]


def train_rank_model(
    patches: np.ndarray, labels: np.ndarray, *, sample_weight: np.ndarray | None = None, seed: int = 0
) -> Network:
    """Go on training the built-in recogniser with these labelled patches. The same input gives the same result."""
    return fit(built_in(), patches, labels, sample_weight, epochs=6, rate=7e-4, keep=True, seed=seed)


def _from_nothing(patches: np.ndarray, labels: np.ndarray) -> Network:
    return fit(untrained(LABELS, SIZE, _HIDDEN), patches, labels, epochs=14, rate=2e-3)


# --------------------------------------------------------------------------------------------------
# Making the recogniser that comes with the app
# --------------------------------------------------------------------------------------------------

#: Seeds of the looks for tuning start here, those for reported results at 2,000,000.
_TUNING = 1_000_000
#: Pictures of each look, and how many seconds of play lie between them.
_MOMENTS, _SPACING = 7, (2.0, 14.0)
#: Font families that are left out of the trial. How sure the network may be is measured on them.
_TRIAL_FONTS = (
    "DejaVu Serif",
    "Nimbus Sans Narrow",
    "P052",
    "Liberation Mono",
    "IPAGothic",
    "FreeSerif",
    "Inter",
)
#: Pictures with numbers, with mouse pointers, and with covered suits, per look. They have seeds of their own:
#: those of the looks, turned negative.
_NUMBERS_PER_LOOK, _POINTERS_PER_LOOK, _SUITS_PER_LOOK = 12, 4, 1
#: Patches of each rank, and of junk, that come with the app.
_BASE_OF_RANK, _BASE_OF_JUNK = 700, 2900


def _look(seed: int) -> tuple[list[np.ndarray], list[str], list[int], bool]:
    """Everything the symbol finder finds in some pictures of one look, and whether it has a trial font."""
    from .mock.play import labelled_patches, mock_scene, random_moments

    cv2.setNumThreads(1)
    scene = mock_scene(seed, seats=seed % 4)
    found = [
        pair
        for t in random_moments(scene, _MOMENTS, seed, _SPACING)
        for pair in labelled_patches(scene.frame(t), scene.cards_at(t))
    ]
    for work, count in (
        (_numbers, _NUMBERS_PER_LOOK),
        (_pointers, _POINTERS_PER_LOOK),
        (_covered_suits, _SUITS_PER_LOOK),
    ):
        found += [(patch, JUNK) for k in range(count) for patch in work(-count * seed - k)]
    font = scene.look.card.drawn is None and scene.look.card.font in _TRIAL_FONTS
    return [p for p, _ in found], [label for _, label in found], [seed] * len(found), font


def _number(rng: random.Random) -> str:
    """What stands on badges, chips and signs and could be taken for a "10" or a single digit."""
    total = rng.randint(11, 31)
    value = rng.choice([15, 20, 25, 50, 75, 100, 200, 250, 500, 1000])
    return str(rng.choice([total, total, total, value, value, f"{total - 10}/{total}", 0, 1, "11", "/"]))


def _numbers(seed: int) -> list[np.ndarray]:
    """Numbers on paper, in the fonts of the cards. The detector has to see that they are not on a card, but if it
    does not, a 15 should not be taken for a 10."""
    from .mock.looks import families
    from .mock.play import same_symbol
    from .mock.qt import ensure_qt
    from .mock.samples import written

    ensure_qt()
    picture, places = written(seed, families(), _number)
    dark = darkness_image(picture)
    symbols = symbols_on_paper(dark)
    papers = paper_around(dark, symbols.boxes)
    return [
        cut_patch(dark, Rect(*box), paper)
        for box, paper in zip(symbols.boxes.tolist(), papers.tolist(), strict=True)
        if any(same_symbol(box, place.getRect()) for _, place in places)
    ]


def _pointers(seed: int) -> list[np.ndarray]:
    """What is found where a mouse pointer lies on a white button. A black arrow looks much like a K."""
    from .mock.samples import pointed

    return _all_corners(pointed, seed)


def _covered_suits(seed: int) -> list[np.ndarray]:
    """What is found where a card hides a part of a suit. Half a diamond looks much like an A."""
    from .mock.samples import covered

    return _all_corners(covered, seed)


def _all_corners(draw: Callable[[int], np.ndarray], seed: int) -> list[np.ndarray]:
    from .mock.qt import ensure_qt

    ensure_qt()
    picture = draw(seed)
    dark = darkness_image(picture)
    return [cut_patch(dark, found.box, found.paper) for found in find_corners(picture, dark)]


def _collect(seeds: Sequence[int], processes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Patches, labels, the look each comes from, and whether that has a trial font."""
    from .mock.play import workers

    with workers(processes) as pool:
        looks = pool.map(_look, seeds, chunksize=10)
    return (
        np.array([p for patches, *_ in looks for p in patches]),
        np.array([label for _, labels, *_ in looks for label in labels]),
        np.array([seed for _, _, numbers, _ in looks for seed in numbers]),
        np.array([font for *_, numbers, font in looks for _ in numbers]),
    )


def _shares(model: Network, patches: np.ndarray, labels: np.ndarray) -> str:
    """How many patches are read rightly, in words."""
    chances = model.predict_proba(patches)
    right = np.array(LABELS)[chances.argmax(axis=1)] == labels
    junk = labels == JUNK
    unsure = chances.max(axis=1) < 0.9
    return (
        f"ranks {right[~junk].mean():.3%} of {np.count_nonzero(~junk):,}, junk {right[junk].mean():.2%} of "
        f"{np.count_nonzero(junk):,}, less than 90% sure {unsure[~junk].mean():.2%} of the ranks "
        f"and {unsure[~junk & ~right].sum()} of its {np.count_nonzero(~junk & ~right)} mistakes"
    )


def _representative(labels: np.ndarray, looks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Picks patches of every label, from as many looks as possible."""
    picked = []
    for label in LABELS:
        those = rng.permutation(np.flatnonzero(labels == label))
        # The first patch of every look comes first, then the second of every look, and so on.
        turn = np.empty(len(those), int)
        for look in np.unique(looks[those]):
            same = np.flatnonzero(looks[those] == look)
            turn[same] = np.arange(len(same))
        order = those[np.argsort(turn, kind="stable")]
        picked.append(order[: _BASE_OF_JUNK if label == JUNK else _BASE_OF_RANK])
    return np.sort(np.concatenate(picked))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.vision.train", description=__doc__)
    parser.add_argument("--looks", type=int, default=1800, help="how many looks to train with")
    parser.add_argument("--tuning-looks", type=int, default=300, help="how many looks to tune with")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--out", type=Path, default=BUILT_IN.parent, help="folder for the two files")
    options = parser.parse_args(argv)
    start = time.monotonic()
    say = partial(_say, start)

    patches, labels, looks, trial = _collect(range(options.looks), options.processes)
    say(f"{len(labels):,} patches from {options.looks:,} looks, {np.count_nonzero(labels == JUNK):,} of junk")
    tuning, tuning_labels, _, unseen = _collect(
        range(_TUNING, _TUNING + options.tuning_looks), options.processes
    )
    say(f"{len(tuning_labels):,} patches for tuning, {np.count_nonzero(unseen):,} of them in trial fonts")

    model = _from_nothing(patches[~trial], labels[~trial])
    model = with_best_temperature(model, tuning[unseen], tuning_labels[unseen])
    say(f"trial without some fonts, temperature {model.temperature:.2f}")
    say(f"  known fonts:   {_shares(model, tuning[~unseen], tuning_labels[~unseen])}")
    say(f"  unknown fonts: {_shares(model, tuning[unseen], tuning_labels[unseen])}")

    model = replace(_from_nothing(patches, labels), temperature=model.temperature)
    say(f"final model: {_shares(model, tuning, tuning_labels)}")
    options.out.mkdir(parents=True, exist_ok=True)
    save_rank_model(model, options.out / BUILT_IN.name)
    base = _representative(labels, looks, np.random.default_rng(0))
    np.savez_compressed(options.out / BASE_PATCHES.name, patches=patches[base], labels=labels[base])
    size = sum((options.out / name).stat().st_size for name in (BUILT_IN.name, BASE_PATCHES.name))
    say(f"saved, with {len(base):,} base patches, {size / 1e6:.1f} MB in all")
    return 0


def _say(start: float, text: str) -> None:
    print(f"{time.monotonic() - start:6.0f} s  {text}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
