"""Makes the reader for printed numbers: ``python -m blackjack_coach.vision.train_numbers``.

It writes many short texts in many fonts, sizes, colours and styles, lets the finder look for lettering in them, and
cuts that up as it is done in real use. So the network learns what is a character from the same pieces that it will be
asked about, also from halves of characters and from two that stick together.
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF

from .lettering import find_lettering
from .mock.looks import families
from .mock.play import workers
from .mock.qt import ensure_qt
from .mock.samples import written
from .network import Network, fit, untrained, with_best_temperature
from .numbers import LABELS, LONGEST, MODEL, OTHER, SHORTEST, SIZE, Line, cut_up, save
from .train_words import FANCY, ORDINARY, TABLE_TEXTS

_HIDDEN = 128
#: Most pieces are no characters. So many of them are taken from each text.
_OTHERS = 16
#: A piece is a character if both its sides are so near to those of the character, in heights, and if that is at least
#: so high. It is none if one side is farther away than that.
_NEAR, _FAR, _LEAST_HIGH = 0.1, 0.2, 0.55
#: Seeds of the texts for tuning start here.
_TUNING = 1_000_000


def _phrase(rng: random.Random) -> str:
    """What a table could say: mostly totals, but also counts, money and words."""
    kind = rng.random()
    if kind < 0.45:
        text = rng.choice(["{}", "{}", "{}", "{}", "{}+", "Total {}", "{}!", "({})"]).format(_total(rng))
    elif kind < 0.6:
        text = rng.choice(["{}", "+{}", "-{}", "\u2212{}", "RC: {}", "RC: -{}", "TC: +{}", "TC -{}"]).format(
            rng.choice([str(rng.randrange(24)), f"{rng.randrange(8)}.{rng.randrange(10)}"])
        )
    elif kind < 0.75:
        text = rng.choice(
            ["{}", "${}", "x{}", "{}%", "Bet {}", "{}/312", "{}:15", "{},000", "{}.50", "{} decks left"]
        )
        text = text.format(rng.choice([rng.randrange(10), rng.randrange(100), rng.randrange(10000)]))
    elif kind < 0.9:
        text = rng.choice(TABLE_TEXTS)
    else:
        text = " ".join(rng.choices(ORDINARY.split(), k=rng.randint(1, 3)))
    text = rng.choice([str, str, str.upper, str.title])(text)
    if rng.random() < 0.3:
        text = text.replace("3", _FLAT_3)
    if rng.random() < 0.2 and "11" not in text:  # some fonts make one sign of two
        text = text.replace("1", _FLAG_1)
    return text


def _total(rng: random.Random) -> str:
    low = rng.randint(1, 11)
    if rng.random() < 0.3:
        return rng.choice(["{}/{}", "{}/{}", "{} / {}"]).format(low, low + 10)
    return str(rng.choice([rng.randint(2, 31), rng.randint(12, 21)]))


def labelled_pieces(picture: np.ndarray, places: list[tuple[str, QRectF]]) -> list[tuple[np.ndarray, str]]:
    """Everything in a picture that could be a character, and what it really is. Pieces that are neither quite one nor
    surely none are left out."""
    return [
        pair
        for found in find_lettering(picture, SHORTEST, LONGEST)
        for view in found.views
        for pair in _labelled(cut_up(view), places)
    ]


def _labelled(line: Line, places: list[tuple[str, QRectF]]) -> list[tuple[np.ndarray, str]]:
    top, high = line.box.y, line.box.h
    there = [
        (text, box.left(), box.right(), box.height())
        for text, box in places
        if min(box.bottom(), line.box.bottom) - max(box.top(), top) >= 0.75 * box.height()
    ]
    out = []
    for piece in line.pieces:
        label = OTHER
        for text, left, right, tall in there:
            aside = max(abs(piece.left - left), abs(piece.right - right)) / high
            if aside <= _FAR:
                known = _CHARACTERS.get(text, OTHER)
                small = known in "-." or known == OTHER
                clear = aside <= _NEAR and (small or tall >= _LEAST_HIGH * high) and text not in _LIKE_DIGITS
                clear = clear and (text != _FLAG_1 or _is_a_1(piece.look, (right - left) / tall))
                label = known if clear else ""
                break
        if label:
            out.append((piece.look, label))
    return out


#: This letter looks like a 3 with a flat top, which few of the fonts have.
_FLAT_3 = "\u01b7"
#: This one looks like a 1 that is only a stroke with a short flag, if it is not wider than this share of its height.
_FLAG_1, _SHORT_FLAG = "\u02e5", 0.41
_CHARACTERS = {label: label for label in LABELS if label != OTHER} | {
    "\u2212": "-",
    "\u2013": "-",
    _FLAT_3: "3",
    _FLAG_1: "1",
}
#: By themselves these look like digits in many fonts. What stands beside them tells that they are none.
_LIKE_DIGITS = "OoIl|"


def _is_a_1(look: np.ndarray, width: float) -> bool:
    """Not if the flag is long or the stroke leans: then it looks like a 7. Some fonts only have it in italics."""
    ends = []
    for rows in (look[3:8], look[-8:-3]):
        ink = np.flatnonzero(rows.max(axis=0) > 128)
        ends.append(ink[-1] if len(ink) else -1)
    return width <= _SHORT_FLAG and min(ends) >= 0 and abs(ends[0] - ends[1]) <= 2


def _texts(seeds: Sequence[int], held_out: bool = False) -> list[tuple[np.ndarray, str]]:
    ensure_qt()
    cv2.setNumThreads(1)
    fonts = families(held_out=held_out) if held_out else (*families(), *FANCY)
    out = []
    for seed in seeds:
        found = labelled_pieces(*written(seed, fonts, _phrase, letters=True))
        others = [pair for pair in found if pair[1] == OTHER]
        rng = random.Random(seed)
        out += [pair for pair in found if pair[1] != OTHER]
        out += rng.sample(others, min(_OTHERS, len(others)))
    return out


def _collect(work, seeds: range, processes: int) -> tuple[np.ndarray, np.ndarray]:
    parts = [seeds[i : i + 50] for i in range(0, len(seeds), 50)]
    with workers(processes) as pool:
        pairs = [pair for part in pool.imap(work, parts) for pair in part]
    return np.array([p for p, _ in pairs]), np.array([label for _, label in pairs])


def _shares(model: Network, pictures: np.ndarray, labels: np.ndarray) -> str:
    """How many characters are read right, and how many of the other pieces are taken for one, in words."""
    chances = model.predict_proba(pictures)
    read = np.array(model.labels)[chances.argmax(axis=1)]
    real = labels != OTHER
    taken = (read != OTHER) & (chances.max(axis=1) >= 0.5)
    pairs = [f"{a}>{b}" for a, b in zip(labels[real], read[real], strict=True) if a != b]
    often = sorted(set(pairs), key=pairs.count, reverse=True)[:12]
    return (
        f"{np.mean(read[real] == labels[real]):.2%} of {real.sum():,} characters right; "
        f"{np.mean(taken[~real]):.2%} of {np.sum(~real):,} other pieces taken for one; "
        + " ".join(f"{pair} {pairs.count(pair)}" for pair in often)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m blackjack_coach.vision.train_numbers", description=__doc__
    )
    parser.add_argument("--texts", type=int, default=24_000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--out", type=Path, default=MODEL)
    options = parser.parse_args(argv)
    start = time.monotonic()

    def say(text: str) -> None:
        print(f"{time.monotonic() - start:6.0f} s  {text}", flush=True)

    pictures, labels = _collect(_texts, range(options.texts), options.processes)
    say(f"{len(labels):,} pieces, {np.sum(labels != OTHER):,} of them characters")
    some = range(_TUNING, _TUNING + options.texts // 10)
    tuning = _collect(_texts, some, options.processes)
    unseen = _collect(partial(_texts, held_out=True), some, options.processes)
    model = fit(untrained(LABELS, SIZE, _HIDDEN), pictures, labels, epochs=options.epochs, rate=2e-3)
    model = with_best_temperature(model, *tuning)
    say(f"trained, temperature {model.temperature:.2f}")
    for name, pieces in (("known fonts", tuning), ("unknown fonts", unseen)):
        say(f"  {name}: {_shares(model, *pieces)}")
    save(model, options.out)
    say(f"saved, {options.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
