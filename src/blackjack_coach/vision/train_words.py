"""Makes the reader for shuffle announcements: ``python -m blackjack_coach.vision.train_words``.

It writes many short texts in many fonts, sizes, colours and styles, lets the word finder look for words in
them, and trains a network with what was found. So the network meets words as they are found in real use, also
broken and merged ones. Mock tables show it banners that lie over the print on the cloth, and everything else
that changes on a table and could be mistaken for words.
"""

from __future__ import annotations

import argparse
import multiprocessing
import random
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QTransform

from .mock.looks import families
from .mock.play import ensure_qt, mock_scene, random_moments
from .mock.timeline import BET_TEXTS, RESULT_TEXTS, SHUFFLE_TEXTS, Note
from .network import Network, fit, untrained, with_best_temperature
from .shuffles import Areas
from .words import FRESH, LABELS, MODEL, NEW, OTHER, SHUFFLE_WORDS, SIZE, find_words, save

_HIDDEN = 96
#: Most finds are parts of words. So many of them are taken from each text.
_OTHERS = 6
#: Moments on each mock table, and banners shown at each of them.
_MOMENTS, _BANNERS = 4, 2
#: Seeds of the texts for tuning start here, those for reported results at 2,000,000.
_TUNING = 1_000_000
#: Lettering that banners like, but that is too odd for cards.
_FANCY = ("Z003", "URW Bookman", "Inter Black", "Inter Thin", "Unifont", "Courier 10 Pitch")

_ANNOUNCEMENTS = (
    *SHUFFLE_TEXTS,
    "Shuffled", "Deck shuffled", "Cards shuffled", "The shoe has been shuffled", "Reshuffled", "Shuffling deck",
    "The dealer shuffles", "Shuffle time", "Time to shuffle", "Please wait, shuffling", "Shuffling cards...",
    "Shuffling, please wait", "New deck", "NEW DECK", "Starting a new shoe", "New shoe!", "A new deck is used",
    "Reshuffling cards", "Reshuffle!", "Shoe reshuffled", "Deck reshuffled", "Shuffle complete", "New shoe:",
)  # fmt: skip
_TABLE_TEXTS = (
    *BET_TEXTS, *(text for texts in RESULT_TEXTS.values() for text in texts),
    "Hit", "Stand", "Double", "Split", "Surrender", "Insurance?", "Even money?", "Deal", "Rebet", "Clear bets",
    "Your turn", "Dealer's turn", "Balance 1,250", "Bet 25", "Total 17", "Blackjack pays 3 to 2", "Soft 18",
    "Dealer must stand on all 17s", "Insurance pays 2 to 1", "Shoe 3", "Cards left 212", "Decks 8", "Settings",
    "Statistics", "New player", "New bet", "New table", "Last hand", "Cut card", "Cards dealt", "Shoe penetration",
    "Show count", "Show hints", "Menu", "Sound on", "Rules", "Exit", "Chips", "Min 5 Max 500", "You have 16",
    "Waiting for players", "Round 12", "Game over", "Next round", "Hand 2", "Deck penetration 50%", "Speed",
)  # fmt: skip
#: Words that resemble those that matter, and a mixture of ordinary ones. "Scuffle" and "ruffle" are left out:
#: they are as good as the same, and nobody writes them on a card table.
_LOOKALIKES = (
    "stifling shifting sniffing shilling shelling reshaping refueling resettling shutting shutter shouting restful "
    "reshaped rebuffed showing sharing shining shipping shopping hustle hustling skill "
    "now how mew net view few news dew sew hew no next need nice nova wow raw row men hen when "
    "show shot shoes shore shop shone phone hoe toe those house whose shame shape share shake store stone "
    "desk dock duck neck peck check decks clock block dark tuck deal dealt deep"
)
_ORDINARY = (
    "about after again all also always amount and another any ask away back balance bank best better between big "
    "black blue board both bonus button buy call cancel card cards cash change chat chip choose click close coin "
    "collect color come confirm continue count credit current customer daily day dealer default demo detail done "
    "down draw each easy edit empty end enter error even every expert extra face fast file final find finish first "
    "five fold font four free friend from full fun game get gift give go gold good great green hand hard have help "
    "here hide high history home hour house info insurance into join jackpot just keep key king last late leave left "
    "less level light limit line list live load lobby logout long loss lost low lucky main make many maximum may "
    "maybe member message minimum minute money month more most mouse move much music must name night note number off "
    "offer old one only open option order other our out over own page paid panel pause pay percent perfect person "
    "place play player please point pot press price prize profile progress queen question quick quit random rank "
    "ready real record red refresh register remove repeat reset result resume return reward right round run safe "
    "same save score screen seat second select sell send session set seven share short side sign simple single sit "
    "six size skip slot small social some sound special spin start status stay step stop strategy stream street "
    "style submit success suit support sure system table take tell ten term test than that the then there this "
    "three time tip title today together too top total touch tour trainer training true try turn two type under "
    "unlock until update upgrade use user value version very video volume vote wait wallet want warning watch week "
    "welcome what while white will win window winner with word work world write wrong year yes yesterday you young"
)


def _phrase(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.6:
        text = rng.choice(_ANNOUNCEMENTS)
    elif kind < 0.75:
        text = rng.choice(_TABLE_TEXTS)
    elif kind < 0.82:
        text = " ".join(rng.choices(_LOOKALIKES.split(), k=rng.randint(1, 3)))
    elif kind < 0.95:
        text = " ".join(rng.choices(_ORDINARY.split(), k=rng.randint(1, 4)))
    else:
        text = rng.choice(["{}", "+{}", "${}", "{}%", "x{}", "Bet {}", "{}/312", "{}:15", "{},000", "#{}"])
        text = text.format(rng.choice([rng.randrange(10), rng.randrange(100), rng.randrange(10000)]))
    text += rng.choice(["", "", "", "", "!", "...", ".", ":", " ...", "…"])
    return rng.choice([str, str, str.upper, str.upper, str.lower, str.title, str.capitalize])(text)


def label_of(word: str) -> str:
    """The class of a written word."""
    bare = "".join(c for c in word.lower() if c.isalpha())
    return bare if bare in LABELS and bare != OTHER else OTHER


def written(
    seed: int, fonts: Sequence[str], phrase: Callable[[random.Random], str] = _phrase
) -> tuple[np.ndarray, list[tuple[str, QRectF]]]:
    """A picture with some lines of text, and what is written where."""
    rng = random.Random(f"words {seed}")
    size = rng.choice([rng.uniform(9, 20), rng.uniform(16, 40), rng.uniform(30, 72)])
    font = QFont(rng.choice(fonts))
    font.setPixelSize(round(size))
    font.setWeight(
        rng.choice([QFont.Weight.Normal, QFont.Weight.Bold, QFont.Weight.Bold, QFont.Weight.Black])
    )
    font.setItalic(rng.random() < 0.15)
    if rng.random() < 0.3:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, size * rng.uniform(-0.02, 0.35))
    if rng.random() < 0.2:
        font.setStretch(rng.randint(75, 130))
    if rng.random() < 0.5:
        font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    metrics = QFontMetricsF(font)
    lines = [phrase(rng) for _ in range(rng.choice([1, 1, 1, 2, 3]))]
    pad = rng.uniform(0.5, 1.5) * size + 8
    wide = max(metrics.horizontalAdvance(line) for line in lines) + 2 * pad
    step = metrics.height() * rng.uniform(1.0, 1.3)
    high = step * len(lines) + 2 * pad

    image = QImage(max(16, int(wide)), max(16, int(high)), QImage.Format.Format_RGB32)
    p = QPainter(image)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    ground = _paint_ground(p, QRectF(0, 0, image.width(), image.height()), pad, rng)
    ink = _contrasting(ground, rng)
    style = rng.choice(["plain", "plain", "plain", "outline", "shadow", "soft shadow"])
    places: list[tuple[str, QRectF]] = []
    y = pad + metrics.ascent()
    centred = rng.random() < 0.7
    for line in lines:
        x = (wide - metrics.horizontalAdvance(line)) / 2 if centred else pad
        path = QPainterPath()
        path.addText(QPointF(x, y), font, line)
        edge = QColor(0, 0, 0) if ink.lightness() > 110 else QColor(255, 255, 255)
        if style == "outline":
            p.strokePath(path, QPen(edge, size * rng.uniform(0.05, 0.14)))
        elif style == "shadow":
            p.fillPath(QTransform.fromTranslate(0.05 * size, 0.06 * size).map(path), edge)
        elif style == "soft shadow":
            for k in range(1, 5):
                edge.setAlpha(45)
                p.strokePath(path, QPen(edge, size * 0.05 * k))
        if style == "outline" or rng.random() < 0.3:
            p.fillPath(path, ink)
        else:
            p.setPen(ink)
            p.setFont(font)
            p.drawText(QPointF(x, y), line)
        start = 0
        for word in line.split(" "):
            letters = word.rstrip(".…:!")
            shape = QPainterPath()
            shape.addText(QPointF(x + metrics.horizontalAdvance(line[:start]), y), font, letters)
            if letters:
                places.append((letters, shape.boundingRect()))
            start += len(word) + 1
        y += step
    p.end()
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1, 4)
    pixels = pixels[:, : image.width(), :3].copy()
    return _worn(pixels, places, rng)


def _paint_ground(p: QPainter, box: QRectF, pad: float, rng: random.Random) -> QColor:
    """Cloth, or a panel on it. Returns the colour behind the text."""
    cloth = QColor.fromHsv(rng.randrange(360), rng.randint(0, 220), rng.randint(20, 200))
    p.fillRect(box, cloth)
    for _ in range(rng.choice([0, 0, 40, 200])):  # a pattern in the cloth
        p.setPen(QColor(0, 0, 0, 25) if rng.random() < 0.5 else QColor(255, 255, 255, 20))
        x, y = rng.uniform(0, box.width()), rng.uniform(0, box.height())
        p.drawLine(QPointF(x, y), QPointF(x + rng.uniform(-6, 6), y + rng.uniform(-6, 6)))
    if rng.random() < 0.5:
        return cloth
    panel = rng.choice([QColor(12, 12, 18), QColor(250, 250, 248), QColor(140, 20, 30), QColor(30, 60, 120)])
    margin = pad * rng.uniform(0.0, 0.7)
    corner = rng.choice([0, 6, 12])
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(panel)
    p.drawRoundedRect(box.adjusted(margin, margin, -margin, -margin), corner, corner)
    return panel


def _contrasting(ground: QColor, rng: random.Random) -> QColor:
    """An ink that can be read on this ground."""
    while True:
        ink = QColor.fromHsv(rng.randrange(360), rng.choice([0, 0, 60, 200]), rng.randint(0, 255))
        apart = [
            abs(ink.red() - ground.red()),
            abs(ink.green() - ground.green()),
            abs(ink.blue() - ground.blue()),
        ]
        if max(apart) >= 90:
            return ink


def _worn(
    pixels: np.ndarray, places: list[tuple[str, QRectF]], rng: random.Random
) -> tuple[np.ndarray, list[tuple[str, QRectF]]]:
    """Slightly blurred, compressed or rescaled, like a browser at an odd zoom."""
    if rng.random() < 0.3:
        zoom = rng.uniform(0.75, 1.4)
        way = rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC])
        pixels = cv2.resize(pixels, None, fx=zoom, fy=zoom, interpolation=way)
        turn = QTransform.fromScale(zoom, zoom)
        places = [(word, turn.mapRect(box)) for word, box in places]
    if rng.random() < 0.2:
        pixels = cv2.GaussianBlur(pixels, (3, 3), rng.uniform(0.3, 0.9))
    if rng.random() < 0.2:
        _, packed = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(50, 95)])
        pixels = cv2.imdecode(packed, cv2.IMREAD_COLOR)
    return pixels, places


def labelled_words(picture: np.ndarray, places: list[tuple[str, QRectF]]) -> list[tuple[np.ndarray, str]]:
    """What the word finder finds, and what it really is. Finds that are neither one nor the other are left out."""
    out = []
    for word in find_words(picture):
        a = word.box
        label = OTHER
        for text, b in places:
            wide = min(a.right, b.right()) - max(a.x, b.x())
            high = min(a.bottom, b.bottom()) - max(a.y, b.y())
            if wide <= 0 or high <= 0 or label_of(text) == OTHER:
                continue
            whole = wide >= 0.85 * b.width() and high >= 0.8 * b.height()
            alone = wide >= 0.8 * a.w and high >= 0.7 * a.h
            if whole and alone:
                label = label_of(text)
                break
            if wide > 0.25 * b.width():
                label = ""  # a part of the word, or the word together with its neighbour
        if label:
            out += [(look, label) for look in word.pictures]
    return out


def _texts(seeds: Sequence[int], held_out: bool = False) -> list[tuple[np.ndarray, str]]:
    ensure_qt()
    cv2.setNumThreads(1)
    fonts = families(held_out=held_out) if held_out else (*families(), *_FANCY)
    out = []
    for seed in seeds:
        found = labelled_words(*written(seed, fonts))
        out += [pair for pair in found if pair[1] != OTHER]
        others = [pair for pair in found if pair[1] == OTHER]
        out += random.Random(seed).sample(others, min(_OTHERS, len(others)))
    return out


def _tables(seeds: Sequence[int], held_out: bool = False) -> list[tuple[np.ndarray, str]]:
    """What the shuffle spotter reads on mock tables: whatever has changed there, and banners of all kinds."""
    ensure_qt()
    cv2.setNumThreads(1)
    out = []
    for seed in seeds:
        scene = mock_scene(seed, seats=seed % 4, held_out=("font",) if held_out else ())
        line, rng, before = scene.timeline, random.Random(f"banners {seed}"), None
        for t in random_moments(scene, _MOMENTS, seed, (2.0, 14.0)):
            line.notes = [n for n in line.notes if n.kind != "shuffle"]
            notes, plain = line.notes, scene.frame(t)
            if before is not None:
                out += _news(before, plain, [])
            for _ in range(_BANNERS):
                note = Note(_phrase(rng), rng.choice(("bets", "result", "shuffle")), t - 1, t + 1)
                line.notes = [*notes, note]
                out += _news(plain, scene.frame(t), scene.words_of(note))
            before, line.notes = plain, notes
    return out


def _news(
    before: np.ndarray, after: np.ndarray, places: list[tuple[str, QRectF]]
) -> list[tuple[np.ndarray, str]]:
    """The words in all the parts of a picture that have changed."""
    areas = Areas(before)
    areas.see(after, 0.0)
    out = []
    for part, _ in areas.ready(1.0):
        there = [(word, box.translated(-part.x, -part.y)) for word, box in places]
        out += labelled_words(after[part.y : part.bottom, part.x : part.right], there)
    return out


def _collect(work, seeds: range, processes: int) -> tuple[np.ndarray, np.ndarray]:
    parts = [seeds[i : i + 100] for i in range(0, len(seeds), 100)]
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        pairs = [pair for part in pool.imap(work, parts) for pair in part]
    return np.array([p for p, _ in pairs]), np.array([label for _, label in pairs])


def _shares(model: Network, pictures: np.ndarray, labels: np.ndarray) -> str:
    """How well the network answers the only question that counts, in words."""
    chances = model.predict_proba(pictures)
    names = list(model.labels)
    shuffle = chances[:, [names.index(w) for w in SHUFFLE_WORDS]].sum(axis=1)
    parts = []
    for name, chance, right in (
        ("shuffle words", shuffle, np.isin(labels, SHUFFLE_WORDS)),
        *((name, chances[:, names.index(name)], labels == name) for name in (NEW, *FRESH)),
    ):
        for text, some in ((f"{name} found", right), ("others taken for it", ~right)):
            if some.any():
                sure, doubtful = (
                    np.mean(chance[some] >= 0.9),
                    np.mean((chance[some] >= 0.5) & (chance[some] < 0.9)),
                )
                parts.append(f"{text} {sure:.2%} + {doubtful:.2%} doubtful of {some.sum():,}")
    return "; ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.vision.train_words", description=__doc__)
    parser.add_argument("--texts", type=int, default=18_000)
    parser.add_argument("--tables", type=int, default=700, help="how many mock tables to look at")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--out", type=Path, default=MODEL)
    options = parser.parse_args(argv)
    start = time.monotonic()

    def say(text: str) -> None:
        print(f"{time.monotonic() - start:6.0f} s  {text}", flush=True)

    texts = _collect(_texts, range(options.texts), options.processes)
    tables = _collect(_tables, range(options.tables), options.processes)
    pictures, labels = (np.concatenate(pair) for pair in zip(texts, tables, strict=True))
    say(f"{len(texts[1]):,} words from texts, {len(tables[1]):,} pieces of tables")
    tuning = _collect(_texts, range(_TUNING, _TUNING + options.texts // 10), options.processes)
    unseen = _collect(
        partial(_texts, held_out=True), range(_TUNING, _TUNING + options.texts // 10), options.processes
    )
    seeds = range(_TUNING, _TUNING + options.tables // 5)
    played = _collect(_tables, seeds, options.processes)
    strange = _collect(partial(_tables, held_out=True), seeds, options.processes)
    model = fit(untrained(LABELS, SIZE, _HIDDEN), pictures, labels, epochs=12, rate=2e-3)
    # Tables are where it counts how sure the network is.
    model = with_best_temperature(model, *played)
    say(f"trained, temperature {model.temperature:.2f}")
    for name, some in (
        ("known fonts", tuning),
        ("unknown fonts", unseen),
        ("tables", played),
        ("tables with unknown fonts", strange),
    ):
        say(f"  {name}: {_shares(model, *some)}")
    save(model, options.out)
    say(f"saved, {options.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
