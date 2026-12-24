"""Retrain the card recogniser with the pictures the user has labelled.

The recogniser that comes with the app knows many fonts, but perhaps not the one in the user's simulator.
Retraining adds the user's answers to the shipped training pictures, with extra weight and in slightly
different copies, and trains a new recogniser.

The new one has to pass an exam on pictures kept aside: it must read the user's cards better than the
recogniser in use, and ordinary cards no worse. Otherwise nothing changes. Older versions are kept, and
``use_built_in_model`` goes back to the recogniser that came with the app.

**What is kept aside.** One shipped picture in ten and every third answer to the same card. Answers are
counted, not pictures: a simulator that draws a card the same way each time will show the same picture again,
and then it is right to ask how the new recogniser reads it.

**What "no worse" means.** The built-in recogniser has seen all shipped pictures in its own training, those
kept aside included. Nothing trained without them can keep up with that. So the same training is done a second
time without the user's answers, and the new recogniser may be no worse than either that one or the one in
use, whichever reads less. What it then lacks is what the answers have spoiled.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from ..config import VisionConfig
from ..interfaces import RankModel
from .corrections import CorrectionStore

log = logging.getLogger(__name__)

_ANSWERS_PER_ONE_ASIDE = 3
_SHIPPED_PER_ONE_ASIDE = 10
#: An exam on fewer answers would say nothing. This takes at least three times as many answers in all.
MIN_KEPT_ASIDE = 4

#: Two trainings never end alike. On ordinary cards this much is put down to luck: one more mistake in 100
#: pictures, one more in 20 pictures of the same card, one more question in 10.
_PICTURES_PER_MISTAKE = 100
_PICTURES_PER_MISTAKE_ON_ONE_CARD = 20
_PICTURES_PER_QUESTION = 10
#: Surer than this, and the app counts a card without asking.
_SURE = VisionConfig().ask_below

#: One answer weighs as much as this share of all shipped pictures of the same card, and all answers to a card
#: together at most a quarter. So few answers are enough, and one slip cannot do much harm.
_WEIGHT_OF_ONE = 1 / 40
_WEIGHT_OF_ALL = 1 / 4
#: Slightly different copies made of each answer, but not more than this many pictures in all.
_COPIES = 16
_MOST_COPIES = 10_000

_FILE = "ranks-{:04d}.npz"
_FILES = re.compile(r"ranks-(\d+)\.npz")
#: Versions the user has turned away.
_RETIRED = "retired"


class Reader(Protocol):
    """What is needed of the recogniser: the training functions of ``blackjack_coach.vision``."""

    def load_base_patches(self) -> tuple[np.ndarray, np.ndarray]: ...
    def train_rank_model(
        self, patches: np.ndarray, labels: np.ndarray, *, sample_weight: np.ndarray | None = None, seed: int
    ) -> RankModel: ...
    def save_rank_model(self, model: RankModel, path: Path) -> None: ...
    def load_rank_model(self, path: Path | None = None) -> RankModel: ...


@dataclass(frozen=True, slots=True)
class Score:
    """How a recogniser reads some labelled pictures."""

    pictures: int
    right: int
    #: Right, and sure enough to count the card without asking.
    sure: int
    #: (card, pictures of it, read right), in the order of the labels.
    by_card: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Exam:
    """A recogniser's scores on the pictures kept aside: the user's own and shipped ones."""

    own: Score
    shipped: Score


@dataclass(frozen=True, slots=True)
class RetrainReport:
    installed: bool
    #: The verdict and why, for the user.
    reason: str
    #: How many answers of the user there were.
    corrections: int
    #: Number of the new recogniser, if it was installed.
    version: int | None = None
    #: Exams of the recogniser that was in use and of the new one. None if there were too few corrections.
    before: Exam | None = None
    after: Exam | None = None
    #: How the same training without the user's answers reads the shipped pictures.
    without: Score | None = None
    seconds: float = 0.0


def retrain(corrections: Path, models: Path, *, seed: int = 0, reader: Reader | None = None) -> RetrainReport:
    """Train a recogniser with the corrections in the first folder; install it in the second if it is better.

    ``models`` has to be ``paths.models_dir()``, where the app looks for the recogniser to use. Training takes
    a while, so call this in a worker process. It keeps to one core, because a game may be going on.
    """
    start = time.monotonic()
    own, own_labels = CorrectionStore(corrections).load_answers()
    aside = _answers_kept_aside(own_labels)
    if aside.sum() < MIN_KEPT_ASIDE:
        return RetrainReport(False, _too_few(len(own)), len(own))

    reader = reader or _app_reader()
    with threadpool_limits(1):
        shipped, shipped_labels = reader.load_base_patches()
        spare = np.array([zlib.crc32(p.tobytes()) % _SHIPPED_PER_ONE_ASIDE == 0 for p in shipped])
        ordinary, ordinary_labels = shipped[~spare], shipped_labels[~spare]
        pictures, labels, weights = _add_answers(
            ordinary, ordinary_labels, own[~aside], own_labels[~aside], seed
        )
        new = reader.train_rank_model(pictures, labels, sample_weight=weights, seed=seed)
        twin = reader.train_rank_model(ordinary, ordinary_labels, seed=seed)
        before, after, plain = (
            Exam(
                own=_score(model, own[aside], own_labels[aside]),
                shipped=_score(model, shipped[spare], shipped_labels[spare]),
            )
            for model in (reader.load_rank_model(), new, twin)
        )
        good, reason = judge(before, after, without=plain.shipped)
        version = _install(new, Path(models), reader, sample=shipped[spare]) if good else None
    log.info("Retraining: %s Before: %s. After: %s. Without the answers: %s.", reason, before, after, plain)
    return RetrainReport(
        good, reason, len(own), version, before, after, plain.shipped, time.monotonic() - start
    )


def use_built_in_model(models: Path) -> None:
    """Go back to the recogniser that came with the app. Retrained ones are moved aside, not deleted."""
    models = Path(models)
    # Oldest first: if this is interrupted, the newest is still in use, as before.
    for path in sorted(p for p in models.glob("*.npz") if _FILES.fullmatch(p.name)):
        (models / _RETIRED).mkdir(exist_ok=True)
        os.replace(path, models / _RETIRED / path.name)


def judge(before: Exam, after: Exam, *, without: Score) -> tuple[bool, str]:
    """Whether the new recogniser may replace the one in use, and why.

    ``without`` is how the same training without the user's answers reads the shipped pictures.
    """
    old, new = before.own, after.own
    on_mine = (
        f"Of {new.pictures} answers kept aside as a check it reads {new.right} right, {new.sure} of them "
        f"without asking. The one in use: {old.right} and {old.sure}."
    )
    slips = "Perhaps some of your answers were slips."
    if (new.right, new.sure) <= (old.right, old.sure):
        return False, f"Nothing changed. The new recogniser is not better at your cards. {on_mine}"
    if 2 * new.right < new.pictures:
        return False, f"Nothing changed. The new recogniser has not learnt your cards. {on_mine} {slips}"

    old, new = before.shipped, after.shipped
    but = "Nothing changed. The new recogniser is better at your cards, but"
    for (card, n, right), (_, _, now), (_, _, plain) in zip(
        new.by_card, old.by_card, without.by_card, strict=True
    ):
        if right + max(1, n // _PICTURES_PER_MISTAKE_ON_ONE_CARD) < min(now, plain):
            lost = f"{right:,} of {n:,} right, where {min(now, plain):,} are possible"
            return False, f"{but} worse at ordinary cards of one kind, {card}: {lost}. {slips}"
    enough = min(old.right, without.right)
    if new.right + new.pictures // _PICTURES_PER_MISTAKE < enough:
        lost = f"{new.right:,} of {new.pictures:,} right, where {enough:,} are possible"
        return False, f"{but} worse at ordinary cards: {lost}. {slips}"
    enough = min(old.sure, without.sure)
    if new.sure + new.pictures // _PICTURES_PER_QUESTION < enough:
        lost = f"it is sure of {new.sure:,} of {new.pictures:,}, where {enough:,} are possible"
        return False, f"{but} would ask too often about ordinary cards: {lost}."
    return True, f"The new recogniser is in use. {on_mine}"


def variations(picture: np.ndarray, copies: int, rng: np.random.Generator) -> np.ndarray:
    """The same card as it might look another time: a little moved, larger, softer or paler.

    Never mirrored or turned, because a 6 upside down is a 9.
    """
    height, width = picture.shape
    made = np.empty((copies, height, width), np.float32)
    for n in range(copies):
        zoom = rng.uniform(0.93, 1.07)
        right, down = (1 - zoom) * (np.array([width, height]) - 1) / 2 + rng.uniform(-1, 1, 2)
        moved = cv2.warpAffine(
            picture,
            np.array([[zoom, 0, right], [0, zoom, down]]),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        soft = cv2.GaussianBlur(moved.astype(np.float32), (3, 3), rng.uniform(0.1, 0.7))
        made[n] = soft * rng.uniform(0.85, 1.1)
    return np.round(np.clip(made, 0, 255)).astype(np.uint8)


def _answers_kept_aside(labels: np.ndarray) -> np.ndarray:
    """True for every third answer to the same card. More answers later do not change that for older ones."""
    count: Counter[str] = Counter()
    aside = np.zeros(len(labels), bool)
    for n, label in enumerate(labels.tolist()):
        count[label] += 1
        aside[n] = count[label] % _ANSWERS_PER_ONE_ASIDE == 0
    return aside


def _add_answers(
    shipped: np.ndarray, shipped_labels: np.ndarray, own: np.ndarray, own_labels: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pictures, labels and weights to train with."""
    rng = np.random.default_rng(seed)
    copies = max(1, min(_COPIES, _MOST_COPIES // len(own)))
    pictures, labels, weights = [shipped], [shipped_labels.astype("<U4")], [np.ones(len(shipped))]
    for label in np.unique(own_labels):
        answers = own[own_labels == label]
        made = np.concatenate([variations(picture, copies, rng) for picture in answers])
        share = min(_WEIGHT_OF_ALL, _WEIGHT_OF_ONE * len(answers))
        weight = share * np.count_nonzero(shipped_labels == label)
        pictures.append(made)
        labels.append(np.full(len(made), label))
        weights.append(np.full(len(made), weight / len(made)))
    return np.concatenate(pictures), np.concatenate(labels), np.concatenate(weights)


def _score(model: RankModel, pictures: np.ndarray, labels: np.ndarray) -> Score:
    chances = model.predict_proba(pictures)
    right = np.array(model.labels)[chances.argmax(axis=1)] == labels
    sure = right & (chances.max(axis=1) >= _SURE)
    cards = [(str(card), labels == card) for card in np.unique(labels)]
    return Score(
        pictures=len(labels),
        right=int(right.sum()),
        sure=int(sure.sum()),
        by_card=tuple((card, int(its.sum()), int(right[its].sum())) for card, its in cards),
    )


def _install(model: RankModel, models: Path, reader: Reader, sample: np.ndarray) -> int:
    """Save the model under the next free number. It appears there complete and checked, or not at all."""
    models.mkdir(parents=True, exist_ok=True)
    taken = [_FILES.fullmatch(p.name) for f in (models, models / _RETIRED) if f.is_dir() for p in f.iterdir()]
    version = 1 + max((int(name[1]) for name in taken if name), default=0)
    with tempfile.TemporaryDirectory(dir=models, prefix="unfinished-") as folder:
        path = Path(folder) / _FILE.format(version)
        reader.save_rank_model(model, path)
        saved = reader.load_rank_model(path)
        if not np.allclose(saved.predict_proba(sample), model.predict_proba(sample), atol=1e-4):
            raise RuntimeError("the saved recogniser reads differently, so it is not installed")
        with open(path, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(path, models / path.name)
    return version


def _too_few(corrections: int) -> str:
    return (
        f"Nothing changed. There are {corrections or 'no'} corrections so far, too few to learn from. It takes "
        f"{MIN_KEPT_ASIDE * _ANSWERS_PER_ONE_ASIDE} or more, several of them for the same card, because every "
        "third one is kept aside as a check."
    )


def _app_reader() -> Reader:
    from ..vision import load_rank_model
    from ..vision.train import load_base_patches, save_rank_model, train_rank_model

    return SimpleNamespace(
        load_base_patches=load_base_patches,
        train_rank_model=train_rank_model,
        save_rank_model=save_rank_model,
        load_rank_model=load_rank_model,
    )
