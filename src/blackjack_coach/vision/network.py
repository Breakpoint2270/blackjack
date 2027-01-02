"""A small neural network that reads one symbol or word in a grey picture, in plain numpy.

The network is not given the bare picture but the strokes in it. For eight directions it gets how strong the
edges of that direction are in each part of the picture, plus the picture itself at half size. A 7 then looks
much the same whether the font is thin or bold, with or without serifs, which matters because the font of the
user's simulator is probably none of those the network was trained with.

For the same reason it never sees a picture twice in the same form while it learns: each time the picture is
stretched, slanted, turned a little, and made bolder or thinner. In trials that cut the mistakes with fonts
that the network had not seen from 3 in 1000 to less than 1 in 1000.

Networks are stored as plain numbers in an ``.npz`` file, never as pickled code.
"""

from __future__ import annotations

import io
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .. import paths

#: Edge directions, and the size in pixels of the fields in which their strength is averaged.
_DIRECTIONS = 8
_FIELD = 4

#: A little blur and a slope (a Sobel filter), for one axis and for the other. They reach two pixels far.
_ACROSS = np.convolve([0.2, 0.6, 0.2], [-1, 0, 1])
_ALONG = np.convolve([0.2, 0.6, 0.2], [1, 2, 1])
_RIM = 2
#: So many pictures at a time fit into the processor's cache.
_FEW = 64

_BATCH = 256
#: Pictures are prepared in portions of this size, so that a large training set does not fill the memory.
_PORTION = 32 * _BATCH
_DECAY = 1e-4
#: Numbers that are smaller become zero, because tiny ones make a processor ten times slower.
_DUST = 1e-20


def strokes(pictures: np.ndarray) -> np.ndarray:
    """What a network is given: a row of numbers for each picture (uint8, sides are multiples of four)."""
    return np.concatenate([_strokes(pictures[i : i + _FEW]) for i in range(0, len(pictures), _FEW)])


def _strokes(pictures: np.ndarray) -> np.ndarray:
    n, high, wide = pictures.shape
    # All pictures in one tall one with a rim around each, so that they need only one call.
    tall = np.zeros((n, high + 2 * _RIM, wide + 2 * _RIM), np.float32)
    tall[:, _RIM:-_RIM, _RIM:-_RIM] = pictures
    tall /= 255

    def filtered(kernel_x: np.ndarray, kernel_y: np.ndarray) -> np.ndarray:
        out = cv2.sepFilter2D(tall.reshape(-1, wide + 2 * _RIM), cv2.CV_32F, kernel_x, kernel_y)
        return out.reshape(tall.shape)[:, _RIM:-_RIM, _RIM:-_RIM].reshape(n * high, wide)

    def in_fields(share: np.ndarray) -> np.ndarray:
        _, share = cv2.threshold(share, 0, 0, cv2.THRESH_TOZERO)
        size = (wide // _FIELD, n * high // _FIELD)
        return 3.4 * cv2.resize(share, size, interpolation=cv2.INTER_AREA).reshape(n, -1)

    right, down = filtered(_ACROSS, _ALONG), filtered(_ALONG, _ACROSS)
    diagonal = np.float32(np.cos(np.pi / 4))
    # (cv2.magnitude would give slightly different numbers each time.)
    steep = diagonal * np.sqrt(right * right + down * down)
    ways = right, diagonal * (right + down), down, diagonal * (down - right)
    # For an edge in exactly one of the directions its share is 1, falling to 0 at the neighbouring directions.
    # The other four directions are the opposites of these.
    parts = [in_fields(way - steep) for way in ways] + [in_fields(-way - steep) for way in ways]
    plain = tall[:, _RIM:-_RIM, _RIM:-_RIM].reshape(n * high, wide)
    parts.append(cv2.resize(plain, (wide // 2, n * high // 2), interpolation=cv2.INTER_AREA).reshape(n, -1))
    return np.concatenate(parts, axis=1, dtype=np.float32)


def _features(size: tuple[int, int]) -> int:
    """How many numbers ``strokes`` gives for a picture of this height and width."""
    return _DIRECTIONS * (size[0] // _FIELD) * (size[1] // _FIELD) + size[0] * size[1] // 4


@dataclass(frozen=True, eq=False)
class Network:
    """A network with one hidden layer."""

    labels: tuple[str, ...]
    size: tuple[int, int]  # height and width of the pictures
    into: np.ndarray  # features x hidden
    into_offset: np.ndarray
    out: np.ndarray  # hidden x labels
    out_offset: np.ndarray
    #: Scores are divided by this, so that "90% sure" is right nine times out of ten.
    temperature: float = 1.0

    def predict_proba(self, pictures: np.ndarray) -> np.ndarray:
        """Chance of each label for each picture (uint8, n x height x width)."""
        pictures = np.asarray(pictures)
        if pictures.shape[1:] != self.size:
            raise ValueError(f"pictures must be n x {self.size[0]} x {self.size[1]}, not {pictures.shape}")
        if len(pictures) == 0:
            return np.empty((0, len(self.labels)))
        return softmax(self.scores(pictures) / self.temperature)

    def scores(self, pictures: np.ndarray) -> np.ndarray:
        hidden = np.maximum(strokes(pictures) @ self.into + self.into_offset, 0)
        return hidden @ self.out + self.out_offset


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(float)
    odds = np.exp(scores - scores.max(axis=1, keepdims=True))
    return odds / odds.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------


def save(network: Network, path: Path, kind: str) -> None:
    """Write a network as plain numbers. ``kind`` says what it is for."""
    with open(path, "wb") as f:  # given a name instead of a file, numpy may append ".npz" to it
        np.savez_compressed(
            f,
            format=np.array(kind),
            labels=np.array(network.labels),
            into=network.into.astype(np.float32),
            into_offset=network.into_offset.astype(np.float32),
            out=network.out.astype(np.float32),
            out_offset=network.out_offset.astype(np.float32),
            temperature=np.array(network.temperature, float),
        )


def load(path: Path, kind: str, labels: tuple[str, ...], size: tuple[int, int]) -> Network:
    """Read a network of this kind. Raises ValueError if the file holds something else, and PermissionError if another
    program holds it.
    """
    try:
        # Read as a whole first: numpy leaves a damaged file open, and then Windows would not let anybody move it.
        with np.load(io.BytesIO(paths.read_file(Path(path))), allow_pickle=False) as saved:
            if "format" not in saved or str(saved["format"]) != kind:
                raise ValueError("it was not written by this version of Blackjack Coach")
            network = Network(
                labels=tuple(str(label) for label in saved["labels"]),
                size=size,
                into=_without_dust(saved["into"]),
                into_offset=saved["into_offset"],
                out=saved["out"],
                out_offset=saved["out_offset"],
                temperature=float(saved["temperature"]),
            )
    except PermissionError:
        raise
    except Exception as error:  # what numpy raises depends on which byte is damaged
        raise ValueError(f"{path} cannot be used: {error}") from error
    numbers = (network.into, network.into_offset, network.out, network.out_offset)
    hidden = len(network.into_offset)
    fits = (
        network.labels == labels
        and network.into.shape == (_features(size), hidden)
        and network.out.shape == (hidden, len(labels))
        and network.out_offset.shape == (len(labels),)
        and all(np.isfinite(v).all() for v in numbers)
        and network.temperature > 0
    )
    if not fits:
        raise ValueError(f"{path} cannot be used: its numbers do not fit together")
    return network


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------


def untrained(labels: tuple[str, ...], size: tuple[int, int], hidden: int, seed: int = 0) -> Network:
    """A network that knows nothing yet."""
    rng = np.random.default_rng(seed)
    features = _features(size)
    return Network(
        labels,
        size,
        rng.normal(0, np.sqrt(2 / features), (features, hidden)).astype(np.float32),
        np.zeros(hidden, np.float32),
        rng.normal(0, np.sqrt(1 / hidden), (hidden, len(labels))).astype(np.float32),
        np.zeros(len(labels), np.float32),
    )


def fit(
    start: Network,
    pictures: np.ndarray,
    labels: Sequence[str] | np.ndarray,
    weights: np.ndarray | None = None,
    *,
    epochs: int,
    rate: float,
    keep: bool = False,
    seed: int = 0,
) -> Network:
    """Goes on training ``start`` with the Adam method. The same input gives the same result.

    With ``keep`` the network is held near what it was, so that it does not lose what it knows.
    """
    pictures, labels = np.asarray(pictures), np.asarray(labels)
    unknown = set(labels.tolist()) - set(start.labels)
    if unknown:
        raise ValueError(f"unknown labels: {', '.join(sorted(map(str, unknown)))}")
    if len(pictures) != len(labels) or pictures.shape[1:] != start.size:
        raise ValueError(f"{len(labels)} labels do not fit pictures of the form {pictures.shape}")
    if len(pictures) == 0:
        return start
    rng = np.random.default_rng(seed)
    weight = np.ones(len(pictures), np.float32) if weights is None else np.asarray(weights, np.float32)
    weight = weight / weight.mean()
    wanted = np.eye(len(start.labels), dtype=np.float32)[[start.labels.index(x) for x in labels.tolist()]]

    now = [start.into.copy(), start.into_offset.copy(), start.out.copy(), start.out_offset.copy()]
    # Large numbers are held back, or else changes.
    home = [v if keep else np.zeros_like(v) for v in (start.into, start.out)]
    mean, spread = [np.zeros_like(v) for v in now], [np.zeros_like(v) for v in now]
    steps = epochs * _steps(len(pictures))
    step = 0
    for _ in range(epochs):
        for picked, x in _portions(pictures, rng):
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
            for value in (*now, *mean, *spread):
                value[np.abs(value) < _DUST] = 0
    # The temperature stays the same.
    return replace(start, into=_without_dust(now[0]), into_offset=now[1], out=now[2], out_offset=now[3])


def _without_dust(weights: np.ndarray) -> np.ndarray:
    """Weights that shrank to almost nothing become zero."""
    return np.where(np.abs(weights) < 1e-9, 0, weights).astype(np.float32)


def with_best_temperature(network: Network, pictures: np.ndarray, labels: np.ndarray) -> Network:
    """The same network, as often right with these pictures as it claims."""
    scores = network.scores(pictures)
    right = [network.labels.index(label) for label in labels.tolist()]

    def surprise(temperature: float) -> float:
        return -float(np.log(softmax(scores / temperature)[np.arange(len(right)), right] + 1e-12).mean())

    return replace(network, temperature=float(min(np.geomspace(0.4, 4, 60), key=surprise)))


def _steps(n: int) -> int:
    """Batches per epoch."""
    return sum(-(-min(_PORTION, n - i) // _BATCH) for i in range(0, n, _PORTION))


def _portions(pictures: np.ndarray, rng: np.random.Generator) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """All pictures in random order and slightly deformed: which ones, and what the network is given."""
    order = rng.permutation(len(pictures))
    for i in range(0, len(order), _PORTION):
        picked = order[i : i + _PORTION]
        yield picked, strokes(_deformed(pictures[picked], rng))


def _deformed(pictures: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each symbol as another font might draw it, or another browser scale it."""
    n, high, wide = pictures.shape
    turn = np.deg2rad(rng.uniform(-4, 4, n)) * min(1, high / wide)  # the ends of a long word must stay inside
    wider, higher, slant = rng.uniform(0.88, 1.12, n), rng.uniform(0.94, 1.06, n), rng.uniform(-0.12, 0.12, n)
    aside = rng.uniform(-1, 1, (n, 2))
    # The inner part of the matrix turns and stretches, the last column keeps the middle in the middle.
    change = np.empty((n, 2, 3))
    change[:, 0, 0], change[:, 0, 1] = np.cos(turn) * wider, -np.sin(turn) * higher + slant
    change[:, 1, 0], change[:, 1, 1] = np.sin(turn) * wider, np.cos(turn) * higher
    middle = np.array([(wide - 1) / 2, (high - 1) / 2])
    change[:, :, 2] = middle + aside - change[:, :, :2] @ middle
    blur = np.where(rng.random(n) < 0.5, rng.uniform(0, 0.8, n), 0)
    # Raising the grey values to a power makes the strokes bolder or thinner.
    power = np.exp(rng.uniform(-0.5, 0.5, n))
    ramp = np.linspace(0, 1, 256)
    out = np.empty_like(pictures)
    for k in range(n):
        one = cv2.warpAffine(pictures[k], change[k], (wide, high), flags=cv2.INTER_LINEAR)
        if blur[k] > 0.2:
            one = cv2.GaussianBlur(one, (3, 3), blur[k])
        out[k] = cv2.LUT(one, (255 * ramp ** power[k]).astype(np.uint8))
    return out
