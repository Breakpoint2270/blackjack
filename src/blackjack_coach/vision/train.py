"""Trains the recogniser for the ranks.

On the user's computer ``train_rank_model`` goes on from the recogniser that comes with the app. So a few
corrections are enough to teach it another font, and what it knows already is not lost.

``python -m blackjack_coach.vision.train`` made the recogniser that comes with the app. It plays on mock
tables with many looks, takes everything that the symbol finder finds there, labels it with what really lies
there, and trains a network with it. So training and use see the same things, including all that is no rank.

The user's simulator has a font of its own. Therefore the network never sees a picture twice in the same form:
each time it is stretched, slanted, turned a little, and made bolder or thinner. In trials that cut the
mistakes on fonts which the network had not seen from 3 in 1000 to less than 1 in 1000.
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from .patches import PATCH_HEIGHT, PATCH_WIDTH
from .ranks import BUILT_IN, FEATURES, JUNK, LABELS, RankNet, built_in, softmax, strokes
from .ranks import save as save_rank_model

__all__ = ["load_base_patches", "save_rank_model", "train_rank_model"]

BASE_PATCHES = BUILT_IN.with_name("base_patches.npz")

_HIDDEN = 96
_BATCH = 256
#: Pictures are prepared in portions of this size, so that a large training set does not fill the memory.
_PORTION = 32 * _BATCH
_DECAY = 1e-4


def load_base_patches() -> tuple[np.ndarray, np.ndarray]:
    """Patches and labels that stand for all that the recogniser was trained with."""
    with np.load(BASE_PATCHES, allow_pickle=False) as saved:
        return saved["patches"], saved["labels"]


def train_rank_model(
    patches: np.ndarray, labels: np.ndarray, *, sample_weight: np.ndarray | None = None, seed: int = 0
) -> RankNet:
    """Go on training the built-in recogniser with these labelled patches. The same input gives the same result."""
    return fit(patches, labels, sample_weight, seed=seed, start=built_in(), epochs=6, rate=7e-4)


def fit(
    patches: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    seed: int = 0,
    start: RankNet | None = None,
    epochs: int = 14,
    rate: float = 2e-3,
) -> RankNet:
    """Trains a network with the Adam method, from random numbers or from ``start``."""
    patches, labels = np.asarray(patches), np.asarray(labels)
    unknown = set(labels.tolist()) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown labels: {', '.join(sorted(map(str, unknown)))}")
    if len(patches) != len(labels) or patches.shape[1:] != (PATCH_HEIGHT, PATCH_WIDTH):
        raise ValueError(f"{len(labels)} labels do not fit patches of the form {patches.shape}")
    rng = np.random.default_rng(seed)
    if start is None:
        first = RankNet(
            rng.normal(0, np.sqrt(2 / FEATURES), (FEATURES, _HIDDEN)).astype(np.float32),
            np.zeros(_HIDDEN, np.float32),
            rng.normal(0, np.sqrt(1 / _HIDDEN), (_HIDDEN, len(LABELS))).astype(np.float32),
            np.zeros(len(LABELS), np.float32),
        )
    else:
        first = start
    if len(patches) == 0:
        return first
    weight = np.ones(len(patches), np.float32) if weights is None else np.asarray(weights, np.float32)
    weight = weight / weight.mean()
    wanted = np.eye(len(LABELS), dtype=np.float32)[[LABELS.index(label) for label in labels.tolist()]]

    now = [first.into.copy(), first.into_offset.copy(), first.out.copy(), first.out_offset.copy()]
    # Large numbers are held back. When an existing network goes on learning, it is held where it was.
    home = [v if start is not None else np.zeros_like(v) for v in (first.into, first.out)]
    mean, spread = [np.zeros_like(v) for v in now], [np.zeros_like(v) for v in now]
    steps = epochs * _steps(len(patches))
    step = 0
    for _ in range(epochs):
        for picked, x in _portions(patches, rng):
            for i in range(0, len(picked), _BATCH):
                batch, some = x[i : i + _BATCH], picked[i : i + _BATCH]
                into, into_offset, out, out_offset = now
                hidden = np.maximum(batch @ into + into_offset, 0)
                scores = hidden @ out + out_offset
                odds = np.exp(scores - scores.max(axis=1, keepdims=True))
                error = odds / odds.sum(axis=1, keepdims=True) - wanted[some]
                error *= weight[some, None] / len(some)
                back = (error @ out.T) * (hidden > 0)
                slopes = (
                    batch.T @ back + _DECAY * (into - home[0]),
                    back.sum(axis=0),
                    hidden.T @ error + _DECAY * (out - home[1]),
                    error.sum(axis=0),
                )
                step += 1
                size = rate * 0.5 * (1 + np.cos(np.pi * step / steps))
                size *= np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
                for value, m, s, slope in zip(now, mean, spread, slopes, strict=True):
                    m += 0.1 * (slope - m)
                    s += 0.001 * (slope * slope - s)
                    value -= np.float32(size) * m / (np.sqrt(s) + np.float32(1e-8))
    return RankNet(*now, temperature=first.temperature)


def _steps(n: int) -> int:
    """Batches per epoch."""
    return sum(-(-min(_PORTION, n - i) // _BATCH) for i in range(0, n, _PORTION))


def _portions(patches: np.ndarray, rng: np.random.Generator) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """All patches in random order and slightly deformed: which ones, and what the network is given."""
    order = rng.permutation(len(patches))
    for i in range(0, len(order), _PORTION):
        picked = order[i : i + _PORTION]
        yield picked, strokes(_deformed(patches[picked], rng))


def _deformed(patches: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each symbol as another font might draw it, or another browser scale it."""
    n = len(patches)
    turn = np.deg2rad(rng.uniform(-4, 4, n))
    wider, higher, slant = rng.uniform(0.88, 1.12, n), rng.uniform(0.94, 1.06, n), rng.uniform(-0.12, 0.12, n)
    aside = rng.uniform(-1, 1, (n, 2))
    # The inner part of the matrix turns and stretches, the last column keeps the middle in the middle.
    change = np.empty((n, 2, 3))
    change[:, 0, 0], change[:, 0, 1] = np.cos(turn) * wider, -np.sin(turn) * higher + slant
    change[:, 1, 0], change[:, 1, 1] = np.sin(turn) * wider, np.cos(turn) * higher
    middle = np.array([(PATCH_WIDTH - 1) / 2, (PATCH_HEIGHT - 1) / 2])
    change[:, :, 2] = middle + aside - change[:, :, :2] @ middle
    blur = np.where(rng.random(n) < 0.5, rng.uniform(0, 0.8, n), 0)
    # Raising the grey values to a power makes the strokes bolder or thinner.
    power = np.exp(rng.uniform(-0.5, 0.5, n))
    ramp = np.linspace(0, 1, 256)
    out = np.empty_like(patches)
    for k in range(n):
        one = cv2.warpAffine(patches[k], change[k], (PATCH_WIDTH, PATCH_HEIGHT), flags=cv2.INTER_LINEAR)
        if blur[k] > 0.2:
            one = cv2.GaussianBlur(one, (3, 3), blur[k])
        out[k] = cv2.LUT(one, (255 * ramp ** power[k]).astype(np.uint8))
    return out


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
    font = scene.look.card.font in _TRIAL_FONTS
    return [p for p, _ in found], [label for _, label in found], [seed] * len(found), font


def _collect(seeds: Sequence[int], processes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Patches, labels, the look each comes from, and whether that has a trial font."""
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        looks = pool.map(_look, seeds, chunksize=10)
    return (
        np.array([p for patches, *_ in looks for p in patches]),
        np.array([label for _, labels, *_ in looks for label in labels]),
        np.array([seed for _, _, numbers, _ in looks for seed in numbers]),
        np.array([font for *_, numbers, font in looks for _ in numbers]),
    )


def _best_temperature(model: RankNet, patches: np.ndarray, labels: np.ndarray) -> float:
    """The one with which the network is as often right as it claims."""
    scores = model.scores(strokes(patches))
    right = [LABELS.index(label) for label in labels.tolist()]

    def surprise(temperature: float) -> float:
        return -float(np.log(softmax(scores / temperature)[np.arange(len(right)), right] + 1e-12).mean())

    return float(min(np.geomspace(0.4, 4, 60), key=surprise))


def _shares(model: RankNet, patches: np.ndarray, labels: np.ndarray) -> str:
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

    model = fit(patches[~trial], labels[~trial])
    temperature = _best_temperature(model, tuning[unseen], tuning_labels[unseen])
    model = model.with_temperature(temperature)
    say(f"trial without some fonts, temperature {temperature:.2f}")
    say(f"  known fonts:   {_shares(model, tuning[~unseen], tuning_labels[~unseen])}")
    say(f"  unknown fonts: {_shares(model, tuning[unseen], tuning_labels[unseen])}")

    model = fit(patches, labels).with_temperature(temperature)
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
