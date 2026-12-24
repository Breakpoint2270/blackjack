"""Reads the rank in a standard patch: a small neural network in plain numpy.

The network is not given the bare picture but the strokes in it. For eight directions it gets how strong the
edges of that direction are in each part of the patch, plus the picture itself at half size. A 7 then looks
much the same whether the font is thin or bold, with or without serifs, which matters because the font of the
user's simulator is probably none of those the network was trained on.

Next to the 13 ranks there is the class "junk" for everything else that lies in the corner of a card or looks
as if it did. Models are stored as plain numbers in an ``.npz`` file, never as pickled code.
"""

from __future__ import annotations

import logging
import re
import zipfile
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .. import paths
from ..interfaces import FACE_LABELS
from .patches import PATCH_HEIGHT, PATCH_WIDTH

log = logging.getLogger(__name__)

JUNK = "junk"
LABELS: tuple[str, ...] = (*FACE_LABELS, JUNK)

BUILT_IN = Path(__file__).with_name("data") / "rank_model.npz"
#: Models retrained with the user's corrections, in ``paths.models_dir()``. The highest number is the newest.
_RETRAINED = re.compile(r"ranks-(\d+)\.npz")
_FORMAT = "blackjack-coach ranks 1"

#: Edge directions, and the size in pixels of the fields in which their strength is averaged.
_DIRECTIONS = 8
_FIELD = 4
FEATURES = _DIRECTIONS * (PATCH_HEIGHT // _FIELD) * (PATCH_WIDTH // _FIELD) + PATCH_HEIGHT * PATCH_WIDTH // 4

#: A little blur and a slope (a Sobel filter), for one axis and for the other. They reach two pixels far.
_ACROSS = np.convolve([0.2, 0.6, 0.2], [-1, 0, 1])
_ALONG = np.convolve([0.2, 0.6, 0.2], [1, 2, 1])
_RIM = 2


def strokes(patches: np.ndarray) -> np.ndarray:
    """What the network is given: ``FEATURES`` numbers per patch."""
    n, high, wide = len(patches), PATCH_HEIGHT, PATCH_WIDTH
    # All patches in one tall picture with a rim around each, so that they need only one call.
    tall = np.zeros((n, high + 2 * _RIM, wide + 2 * _RIM), np.float32)
    tall[:, _RIM:-_RIM, _RIM:-_RIM] = patches
    tall /= 255

    def filtered(kernel_x: np.ndarray, kernel_y: np.ndarray) -> np.ndarray:
        out = cv2.sepFilter2D(tall.reshape(-1, wide + 2 * _RIM), cv2.CV_32F, kernel_x, kernel_y)
        return out.reshape(tall.shape)[:, _RIM:-_RIM, _RIM:-_RIM].reshape(n * high, wide)

    right, down = filtered(_ACROSS, _ALONG), filtered(_ALONG, _ACROSS)
    steep = np.float32(np.cos(np.pi / 4)) * cv2.magnitude(right, down)
    fields = (wide // _FIELD, n * high // _FIELD)
    parts = []
    for k in range(_DIRECTIONS):
        angle = 2 * np.pi * k / _DIRECTIONS
        # 1 for an edge in exactly this direction, falling to 0 at the neighbouring directions.
        along = np.float32(np.cos(angle)) * right + np.float32(np.sin(angle)) * down
        share = np.maximum(along - steep, 0)
        parts.append(3.4 * cv2.resize(share, fields, interpolation=cv2.INTER_AREA).reshape(n, -1))
    plain = tall[:, _RIM:-_RIM, _RIM:-_RIM].reshape(n * high, wide)
    parts.append(cv2.resize(plain, (wide // 2, n * high // 2), interpolation=cv2.INTER_AREA).reshape(n, -1))
    return np.concatenate(parts, axis=1, dtype=np.float32)


@dataclass(frozen=True, eq=False)
class RankNet:
    """A network with one hidden layer. Implements ``interfaces.RankModel``."""

    into: np.ndarray  # FEATURES x hidden
    into_offset: np.ndarray
    out: np.ndarray  # hidden x labels
    out_offset: np.ndarray
    #: Scores are divided by this, so that "90% sure" is right nine times out of ten.
    temperature: float = 1.0
    labels: tuple[str, ...] = LABELS

    def scores(self, features: np.ndarray) -> np.ndarray:
        hidden = np.maximum(features @ self.into + self.into_offset, 0)
        return hidden @ self.out + self.out_offset

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        """Chance of each label for each patch (uint8, n x height x width)."""
        patches = np.asarray(patches)
        if patches.shape[1:] != (PATCH_HEIGHT, PATCH_WIDTH):
            raise ValueError(f"patches must be n x {PATCH_HEIGHT} x {PATCH_WIDTH}, not {patches.shape}")
        if len(patches) == 0:
            return np.empty((0, len(self.labels)))
        return softmax(self.scores(strokes(patches)) / self.temperature)

    def with_temperature(self, temperature: float) -> RankNet:
        return replace(self, temperature=float(temperature))


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(float)
    odds = np.exp(scores - scores.max(axis=1, keepdims=True))
    return odds / odds.sum(axis=1, keepdims=True)


def save(model: RankNet, path: Path) -> None:
    """Write a model as plain numbers."""
    with open(path, "wb") as f:  # given a name instead of a file, numpy may append ".npz" to it
        np.savez_compressed(
            f,
            format=np.array(_FORMAT),
            labels=np.array(model.labels),
            into=model.into.astype(np.float32),
            into_offset=model.into_offset.astype(np.float32),
            out=model.out.astype(np.float32),
            out_offset=model.out_offset.astype(np.float32),
            temperature=np.array(model.temperature, float),
        )


def load(path: Path) -> RankNet:
    """Read a model. Raises ValueError if the file holds something else."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            if "format" not in saved or str(saved["format"]) != _FORMAT:
                raise ValueError("it was not written by this version of Blackjack Coach")
            model = RankNet(
                into=saved["into"],
                into_offset=saved["into_offset"],
                out=saved["out"],
                out_offset=saved["out_offset"],
                temperature=float(saved["temperature"]),
                labels=tuple(str(label) for label in saved["labels"]),
            )
    except (OSError, KeyError, EOFError, zipfile.BadZipFile, ValueError) as error:
        raise ValueError(f"{path} is not a card recogniser: {error}") from error
    hidden = len(model.into_offset)
    fits = (
        model.labels == LABELS
        and model.into.shape == (FEATURES, hidden)
        and model.out.shape == (hidden, len(LABELS))
        and model.out_offset.shape == (len(LABELS),)
        and all(np.isfinite(v).all() for v in (model.into, model.into_offset, model.out, model.out_offset))
        and model.temperature > 0
    )
    if not fits:
        raise ValueError(f"{path} is not a card recogniser: its numbers do not fit together")
    return model


def load_rank_model(path: Path | None = None) -> RankNet:
    """The model in ``path``, or else the newest one retrained on this computer, or else the built-in one."""
    if path is not None:
        return load(Path(path))
    found = [
        (int(name[1]), p) for p in paths.models_dir().iterdir() if (name := _RETRAINED.fullmatch(p.name))
    ]
    for _, retrained in sorted(found, reverse=True):
        try:
            return load(retrained)
        except ValueError as error:  # a damaged file must not stop the app
            log.warning("Ignoring a retrained recogniser: %s", error)
    return built_in()


@cache
def built_in() -> RankNet:
    """The model that comes with the app."""
    return load(BUILT_IN)
