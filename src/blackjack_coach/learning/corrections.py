"""Card pictures the user has labelled, kept for retraining the recogniser.

Every correction is one small PNG, named after its pixels, plus one line in ``index.jsonl`` that says what
the user called it. The picture is written first and its line last, and lines are only ever appended. A crash
can therefore cost the correction being saved at that moment, but never an older one.

Naming files after their content does two more jobs: the same picture is stored once however often it is
corrected, and a damaged file gives itself away because its pixels no longer match its name.

Many simulators draw a card the same way every time, so ten answers may be about two pictures. The store
therefore remembers every answer, not only every picture: that one picture came back eight times says a lot
about what the recogniser will be shown next.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..interfaces import FACE_LABELS

log = logging.getLogger(__name__)

#: What the user can call a picture. "junk" means "that is not a card".
LABELS: tuple[str, ...] = (*FACE_LABELS, "junk")
#: "asked": the app was unsure and asked. "fixed": it was sure, and wrong.
KINDS: tuple[str, ...] = ("asked", "fixed")

_INDEX = "index.jsonl"
_NAME = re.compile(r"[0-9a-f]{32}")


class CorrectionStore:
    """A folder of labelled pictures. Safe to use from several threads."""

    def __init__(self, folder: Path, *, shape: tuple[int, int] | None = None) -> None:
        """``shape`` is the picture size the recogniser works with; by default the current one's."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._shape = shape or _recogniser_shape()
        self._lock = threading.Lock()
        self._labels: dict[str, str] = {}  # picture name -> label, oldest first
        self._answers: list[str] = []  # picture names, one for each time the user named one
        self._read_index()

    def __len__(self) -> int:
        """The number of different pictures."""
        return len(self._labels)

    def add(self, patch: np.ndarray, label: str, predicted: str, confidence: float, kind: str) -> None:
        """Save one correction: ``patch`` shows ``label``, although the recogniser said ``predicted``.

        Raises TypeError or ValueError, and stores nothing, if any of it makes no sense.
        """
        patch = self._checked(patch)
        _check_member("label", label, LABELS)
        _check_member("prediction", predicted, LABELS)
        _check_member("kind", kind, KINDS)
        if isinstance(confidence, bool) or not isinstance(confidence, int | float | np.floating):
            raise TypeError(f"the confidence must be a number, got {confidence!r}")
        if not 0.0 <= confidence <= 1.0:  # also refuses NaN
            raise ValueError(f"the confidence must be between 0 and 1, got {confidence!r}")

        name = _name_of(patch)
        entry = {
            "patch": name,
            "label": label,
            "predicted": predicted,
            "confidence": float(confidence),
            "kind": kind,
            "t": time.time(),
        }
        with self._lock:
            if self._read_picture(name) is None:
                self._write_picture(name, patch)
            self._append(json.dumps(entry))
            self._note(name, label)

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        """Every usable picture once, oldest first: (n, height, width) uint8 pictures and n label strings."""
        with self._lock:
            pictures = self._usable_pictures()
            return self._arrays(list(pictures), pictures)

    def load_answers(self) -> tuple[np.ndarray, np.ndarray]:
        """Like ``load``, but every answer in the order it was given: a picture named twice is there twice."""
        with self._lock:
            pictures = self._usable_pictures()
            return self._arrays(self._answers, pictures)

    def _arrays(self, names: list[str], pictures: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not names:
            return np.empty((0, *self._shape), np.uint8), np.empty(0, "<U4")
        return np.stack([pictures[n] for n in names]), np.array([self._labels[n] for n in names], "<U4")

    def _usable_pictures(self) -> dict[str, np.ndarray]:
        """The pictures by name. Those that cannot be used are dropped, with a warning."""
        pictures = {}
        for name in list(self._labels):
            patch = self._read_picture(name)
            if patch is None:
                log.warning("Correction %s.png is missing or damaged; ignoring it", name)
            elif patch.shape != self._shape:
                log.warning(
                    "Correction %s.png is %s pixels, but the recogniser now uses %s; ignoring it",
                    name, patch.shape, self._shape,
                )  # fmt: skip
            else:
                pictures[name] = patch
                continue
            del self._labels[name]
            self._withdraw(name)
        return pictures

    def _note(self, name: str, label: str) -> None:
        if self._labels.get(name, label) != label:
            self._withdraw(name)  # the user has thought again
        self._labels[name] = label
        self._answers.append(name)

    def _withdraw(self, name: str) -> None:
        self._answers = [n for n in self._answers if n != name]

    # .. checks ..

    def _checked(self, patch: np.ndarray) -> np.ndarray:
        if not isinstance(patch, np.ndarray) or patch.dtype != np.uint8:
            raise TypeError(f"the picture must be a uint8 array, got {_describe(patch)}")
        if patch.shape != self._shape:
            raise ValueError(f"the picture must have shape {self._shape}, got {patch.shape}")
        return np.ascontiguousarray(patch)

    # .. files ..

    def _read_index(self) -> None:
        try:
            lines = (self.folder / _INDEX).read_bytes().splitlines()
        except FileNotFoundError:
            return
        for number, line in enumerate(lines, start=1):
            try:
                entry = json.loads(line)
                name, label = entry["patch"], entry["label"]
                if not _NAME.fullmatch(name):
                    raise ValueError(f"{name!r} is not a picture name")
                _check_member("label", label, LABELS)
            except (ValueError, TypeError, KeyError) as problem:
                log.warning("Ignoring line %d of %s: %r", number, self.folder / _INDEX, problem)
                continue
            self._note(name, label)

    def _append(self, line: str) -> None:
        with open(self.folder / _INDEX, "a+b") as index:
            # A crash may have left a line without its end. Do not glue the new one to it.
            if index.tell() > 0:
                index.seek(-1, os.SEEK_END)
                if index.read(1) != b"\n":
                    line = "\n" + line
            index.write(line.encode() + b"\n")
            index.flush()
            os.fsync(index.fileno())

    def _write_picture(self, name: str, patch: np.ndarray) -> None:
        ok, png = cv2.imencode(".png", patch)
        if not ok:
            raise RuntimeError("could not encode the picture as PNG")
        # No need for a temporary file: half a picture does not match its name and will be ignored.
        with open(self.folder / f"{name}.png", "wb") as f:
            f.write(png.tobytes())
            f.flush()
            os.fsync(f.fileno())

    def _read_picture(self, name: str) -> np.ndarray | None:
        """The picture, or None if the file is missing or does not hold what its name says."""
        try:
            data = np.frombuffer((self.folder / f"{name}.png").read_bytes(), np.uint8)
        except OSError:
            return None
        patch = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
        return patch if patch is not None and _name_of(patch) == name else None


def _name_of(patch: np.ndarray) -> str:
    return hashlib.sha256(repr(patch.shape).encode() + patch.tobytes()).hexdigest()[:32]


def _check_member(what: str, value: object, allowed: tuple[str, ...]) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"unknown {what} {value!r}; expected one of {', '.join(allowed)}")


def _describe(patch: object) -> str:
    return f"an array of {patch.dtype}" if isinstance(patch, np.ndarray) else type(patch).__name__


def _recogniser_shape() -> tuple[int, int]:
    from ..vision.patches import PATCH_HEIGHT, PATCH_WIDTH

    return PATCH_HEIGHT, PATCH_WIDTH
