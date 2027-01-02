"""Remembers what a shuffle looks like on the user's own table, after being told once.

Some tables announce a shuffle with a picture, or in a language the word reader does not know. When the user
says that the shoe is being shuffled, the last seconds are compared with how the table looked at all other
times. What was there only now is cut out and saved. From then on a shuffle is known by this cutting.

It could be the wrong thing, for example a rare message that came just before. So a cutting is not trusted
until the user has said a second time, when it was there again, that this is a shuffle.

Everything is compared in small grey pictures, a quarter as wide and high as the table.
"""

from __future__ import annotations

import io
import logging
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .. import paths
from ..interfaces import Rect

log = logging.getLogger(__name__)

#: The table is compared at a quarter of its size, in squares of two by two small pixels.
SCALE = 4
_SQUARE = 2
#: How long before the user's word the shuffle may have been seen, in seconds.
_LATELY = 12.0
#: While something moves, a picture is kept this often.
_EVERY = 0.3
#: Usual looks: how many are kept, and how many are needed to know what is unusual.
_MOST_USUAL, _LEAST_USUAL = 200, 25
#: Unusual is what differs by so many grey levels from every usual look, in at least so many squares.
_DIFFERENT, _LEAST_AREA = 18, 8
#: So much alike must a cutting and the table be, and so little it and the usual looks, on a scale up to 1.
_ALIKE, _UNLIKE = 0.9, 0.75
#: A cutting may have moved by this many small pixels.
_SHIFT = 2
_MOST_CUTTINGS = 12

_FORMAT = "blackjack-coach shuffle 1"
_NAME = re.compile(r"shuffle-(\d+)\.npz")


@dataclass(slots=True, eq=False)
class Cutting:
    """A part of the table that looked like this while the shoe was shuffled."""

    picture: np.ndarray  # small and grey
    x: int  # its place in the small picture
    y: int
    table: tuple[int, int]  # width and height of the whole small picture
    #: The user has confirmed it.
    proven: bool = False
    path: Path | None = None
    #: How often the user was asked about it without confirming it, since the start of the app.
    asked: int = 0
    #: The cutting as it is compared with a table of another size.
    fitted: tuple[tuple[int, int], np.ndarray, int, int] | None = None

    def likeness(self, table: np.ndarray) -> float:
        """How much the table looks like this now: 1 is the same, 0 has nothing to do with it."""
        high, wide = table.shape
        if self.fitted is None or self.fitted[0] != (wide, high):
            self.fitted = ((wide, high), *self._fit(wide, high))
        _, picture, x, y = self.fitted
        h, w = picture.shape
        top, left = max(0, y - _SHIFT), max(0, x - _SHIFT)
        there = table[top : y + h + _SHIFT, left : x + w + _SHIFT]
        if there.shape[0] < h or there.shape[1] < w or there.std() < 1:
            return 0.0
        return float(cv2.matchTemplate(there, picture, cv2.TM_CCOEFF_NORMED).max())

    def _fit(self, wide: int, high: int) -> tuple[np.ndarray, int, int]:
        across, down = wide / self.table[0], high / self.table[1]
        h, w = self.picture.shape
        size = (max(2, round(w * across)), max(2, round(h * down)))
        picture = self.picture if size == (w, h) else cv2.resize(self.picture, size)
        return picture, round(self.x * across), round(self.y * down)


@dataclass(frozen=True, slots=True)
class _Look:
    """The table at one moment."""

    t: float
    picture: np.ndarray
    still: bool
    cards: tuple[Rect, ...]  # where cards lay, in small pixels


@dataclass(slots=True)
class TaughtShuffles:
    """All cuttings, and the memory of how the table looked lately and usually."""

    folder: Path = field(default_factory=paths.shuffle_cues_dir)
    cuttings: list[Cutting] = field(default_factory=list)
    damaged: list[Path] = field(default_factory=list)
    #: Files that another program holds.
    held: list[Path] = field(default_factory=list)
    _lately: deque[_Look] = field(default_factory=deque)
    _usually: deque[_Look] = field(default_factory=lambda: deque(maxlen=_MOST_USUAL))
    #: What was seen when the user spoke, if it was too early to say what is usual.
    _lesson: list[_Look] = field(default_factory=list)

    def __post_init__(self) -> None:
        for path in sorted(self.folder.glob("shuffle-*.npz")):
            try:
                self.cuttings.append(_load(path))
            except (ValueError, PermissionError) as error:  # such a file must not stop the app
                log.warning("Ignoring a saved look of a shuffle: %s", error)
                (self.held if isinstance(error, PermissionError) else self.damaged).append(path)

    def forget_table(self) -> None:
        """Another region is watched now, or time has passed. The cuttings are kept."""
        self._lately.clear()
        self._usually.clear()
        self._lesson.clear()

    def see(self, table: np.ndarray, t: float, *, still: bool, cards: Sequence[Rect]) -> None:
        """Remember the small grey picture of the table."""
        if self._lately and self._lately[-1].picture.shape != table.shape:
            self.forget_table()
        newest = self._lately[-1] if self._lately else None
        if newest is not None and not still and t - newest.t < _EVERY:
            return
        small = tuple(Rect(r.x // SCALE, r.y // SCALE, r.w // SCALE + 1, r.h // SCALE + 1) for r in cards)
        self._lately.append(_Look(t, table, still, small))
        while self._lately and self._lately[0].t < t - _LATELY:
            old = self._lately.popleft()
            if old.still:
                self._usually.append(old)
        if self._lesson and len(self._usually) >= _LEAST_USUAL:
            self._learn(self._lesson)
            self._lesson = []

    def learn(self) -> None:
        """The user says that the shoe is being shuffled or was just now."""
        lesson = list(self._lately)
        self._lately.clear()  # these looks are not usual
        shown = [c for c in self.cuttings if any(c.likeness(look.picture) >= _ALIKE for look in lesson)]
        for cutting in shown:
            self.trust(cutting)
        if shown:
            return
        if len(self._usually) >= _LEAST_USUAL:
            self._learn(lesson)
        else:
            self._lesson = lesson

    def recognise(self, table: np.ndarray) -> Cutting | None:
        """The cutting that the table looks like now, if any."""
        found = [(c.likeness(table), n) for n, c in enumerate(self.cuttings)]
        likeness, n = max(found, default=(0.0, -1))
        return self.cuttings[n] if likeness >= _ALIKE else None

    def trust(self, cutting: Cutting) -> None:
        """The user has confirmed this cutting."""
        if not cutting.proven:
            cutting.proven = True
            self._save(cutting)

    def drop(self, cutting: Cutting) -> None:
        """This cutting has proved wrong."""
        self.cuttings.remove(cutting)
        if cutting.path is not None:
            cutting.path.unlink(missing_ok=True)

    # .. learning ..

    def _learn(self, lesson: list[_Look]) -> None:
        usual = np.stack([look.picture for look in self._usually])
        chosen: list[Cutting] = []
        # What lies still is a better sign than a moment of something that moves, and what came last is
        # nearer to the user's word.
        for look in sorted(lesson, key=lambda look: (look.still, look.t), reverse=True):
            box = _unusual(look, usual)
            if box is None:
                continue
            high, wide = look.picture.shape
            part = look.picture[box.y : box.bottom, box.x : box.right].copy()
            cutting = Cutting(part, box.x, box.y, (wide, high))
            known = any(c.likeness(look.picture) >= _ALIKE for c in chosen)
            if known or part.std() < 6 or any(cutting.likeness(u) >= _UNLIKE for u in usual):
                continue
            chosen.append(cutting)
            if look.still or len(chosen) == 3:  # of something that moves, a few moments are kept
                break
        for cutting in chosen:
            while len(self.cuttings) >= _MOST_CUTTINGS:
                self.drop(self.cuttings[0])
            self.cuttings.append(cutting)
            self._save(cutting)
        if not chosen:
            log.info("Nothing on the table looked unusual when the shoe was shuffled.")

    def _save(self, cutting: Cutting) -> None:
        if cutting.path is None:
            numbers = [int(name[1]) for p in self.folder.iterdir() if (name := _NAME.fullmatch(p.name))]
            cutting.path = self.folder / f"shuffle-{max(numbers, default=0) + 1:04d}.npz"
        try:
            with open(cutting.path, "wb") as f:
                np.savez_compressed(
                    f,
                    format=np.array(_FORMAT),
                    picture=cutting.picture,
                    place=np.array([cutting.x, cutting.y]),
                    table=np.array(cutting.table),
                    proven=np.array(cutting.proven),
                )
        except OSError as error:
            log.warning("The look of a shuffle could not be saved: %s", error)


def _unusual(look: _Look, usual: np.ndarray) -> Rect | None:
    """The largest part of a picture that differs from every usual one, apart from the cards."""
    high, wide = look.picture.shape
    rows, columns = high // _SQUARE, wide // _SQUARE
    least = np.full((rows, columns), 255.0, np.float32)
    for other in usual:
        apart = cv2.absdiff(look.picture, other)[: rows * _SQUARE, : columns * _SQUARE]
        least = np.minimum(
            least, cv2.resize(apart.astype(np.float32), (columns, rows), None, 0, 0, cv2.INTER_AREA)
        )
    odd = (least > _DIFFERENT).astype(np.uint8)
    for card in look.cards:
        x, y = card.x // _SQUARE, card.y // _SQUARE
        odd[max(0, y - 1) : card.bottom // _SQUARE + 2, max(0, x - 1) : card.right // _SQUARE + 2] = 0
    joined = cv2.dilate(odd, np.ones((3, 7), np.uint8))  # letters and words become one spot
    _, spots = cv2.connectedComponents(joined, connectivity=8)
    sizes = np.bincount(spots[odd > 0].ravel(), minlength=1)
    if len(sizes) < 2 or sizes[1:].max() < _LEAST_AREA:
        return None
    y, x = np.nonzero((spots == 1 + int(sizes[1:].argmax())) & (odd > 0))
    left, top = max(0, int(x.min()) - 1) * _SQUARE, max(0, int(y.min()) - 1) * _SQUARE
    right, bottom = min(wide, (int(x.max()) + 2) * _SQUARE), min(high, (int(y.max()) + 2) * _SQUARE)
    return Rect(left, top, right - left, bottom - top)


def _load(path: Path) -> Cutting:
    try:
        # Read as a whole first: numpy leaves a damaged file open, and then Windows would not let anybody move it.
        with np.load(io.BytesIO(paths.read_file(path)), allow_pickle=False) as saved:
            if "format" not in saved or str(saved["format"]) != _FORMAT:
                raise ValueError("it was not written by this version of Blackjack Coach")
            picture, proven = saved["picture"], bool(saved["proven"])
            (x, y), (wide, high) = saved["place"].tolist(), saved["table"].tolist()
    except PermissionError:
        raise
    except Exception as error:  # what numpy raises depends on which byte is damaged
        raise ValueError(f"{path} cannot be used: {error}") from error
    fits = (
        picture.dtype == np.uint8
        and picture.ndim == 2
        and min(picture.shape) >= 2
        and 0 <= x <= wide - picture.shape[1]
        and 0 <= y <= high - picture.shape[0]
    )
    if not fits:
        raise ValueError(f"{path} cannot be used: its numbers do not fit together")
    return Cutting(picture, x, y, (wide, high), proven, path)
