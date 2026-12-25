"""Makes the reader for shuffle announcements: ``python -m blackjack_coach.vision.train_words``.

It writes many short texts in many fonts, sizes, colours and styles, lets the word finder look for words in
them, and trains a network with what was found. So the network meets words as they are found in real use, also
broken and merged ones. Mock tables show it banners that lie over cards and over the print on the cloth, and
everything else that changes on a table and could be mistaken for words.

A false alarm would reset the count in the middle of a shoe. So once the network can read, it is shown as many
tables again, and what it gets wrong there, or nearly so, is trained once more together with everything else.
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF

from .mock.looks import families
from .mock.play import mock_scene, random_moments, workers
from .mock.qt import ensure_qt
from .mock.samples import written
from .mock.timeline import BET_TEXTS, RESULT_TEXTS, SHUFFLE_TEXTS, Note
from .network import Network, fit, untrained, with_best_temperature
from .shuffles import Areas
from .words import FRESH, LABELS, MODEL, NEW, OTHER, SHUFFLE_WORDS, SIZE, find_words, save

_HIDDEN = 160
#: Most finds are parts of words. So many of them are taken from each text and each banner.
_OTHERS = 6
#: Moments on each mock table, and banners shown at each of them.
_MOMENTS, _BANNERS = 4, 6
#: Window sizes of the mock tables: the smaller, the more often a banner lies over something.
_SIZES = ((1100, 720), (960, 620), (1100, 720), (1360, 860))
#: What the network is less sure of than this is trained again.
_SURE = 0.98
#: Seeds of the tables on which its mistakes are looked for start here.
_SECOND = 500_000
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
    if kind < 0.45:
        text = rng.choice(_ANNOUNCEMENTS)
    elif kind < 0.75:
        text = rng.choice(_TABLE_TEXTS)
        if rng.random() < 0.3:
            text += rng.choice([" {}", " +{}", " ${}", " {}.50"]).format(
                rng.choice([5, 10, 25, 50, 75, 100, 250])
            )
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
        out += _some(labelled_words(*written(seed, fonts, _phrase)), random.Random(seed))
    return out


def _some(found: list[tuple[np.ndarray, str]], rng: random.Random) -> list[tuple[np.ndarray, str]]:
    """All the words that matter, and a few of the others."""
    others = [pair for pair in found if pair[1] == OTHER]
    return [pair for pair in found if pair[1] != OTHER] + rng.sample(others, min(_OTHERS, len(others)))


def _tables(seeds: Sequence[int], held_out: bool = False) -> list[tuple[np.ndarray, str]]:
    """What the shuffle spotter reads on mock tables: whatever has changed there, and banners of all kinds."""
    return [
        pair
        for seed in seeds
        for found in _banners(seed, held_out)
        for pair in _some(found, random.Random(seed))
    ]


def _mistakes(seeds: Sequence[int], model: Network) -> list[tuple[np.ndarray, str]]:
    """Everything on mock tables that the network takes for something else, or nearly so."""
    out = []
    for seed in seeds:
        pairs = [pair for found in _banners(seed) for pair in found]
        if pairs:
            sure = _chance_of_the_right_kind(model, *map(np.array, zip(*pairs, strict=True)))
            out += [pair for pair, chance in zip(pairs, sure, strict=True) if chance < _SURE]
    return out


def _chance_of_the_right_kind(model: Network, pictures: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """How likely each find is what it is. The words for shuffling all say the same."""
    names = list(model.labels)
    kinds = {
        label: [names.index(w) for w in (SHUFFLE_WORDS if label in SHUFFLE_WORDS else (label,))]
        for label in set(labels.tolist())
    }
    chances = model.predict_proba(pictures)
    return np.array([row[kinds[label]].sum() for row, label in zip(chances, labels.tolist(), strict=True)])


def _banners(seed: int, held_out: bool = False) -> Iterator[list[tuple[np.ndarray, str]]]:
    """The finds on one mock table: for each moment what is new since the last one, and for each of its banners."""
    ensure_qt()
    cv2.setNumThreads(1)
    size = _SIZES[seed // 4 % len(_SIZES)]
    scene = mock_scene(seed, seats=seed % 4, size=size, held_out=("font",) if held_out else ())
    line, rng, before = scene.timeline, random.Random(f"banners {seed}"), None
    for t in random_moments(scene, _MOMENTS, seed, (2.0, 14.0)):
        line.notes = [n for n in line.notes if n.kind != "shuffle"]
        notes, plain = line.notes, scene.frame(t)
        if before is not None:
            yield _news(before, plain, [])
        for _ in range(_BANNERS):
            note = Note(_phrase(rng), rng.choice(("bets", "result", "shuffle")), t - 1, t + 1)
            line.notes = [*notes, note]
            yield _news(plain, scene.frame(t), scene.words_of(note))
        before, line.notes = plain, notes


def _news(
    before: np.ndarray, after: np.ndarray, places: list[tuple[str, QRectF]]
) -> list[tuple[np.ndarray, str]]:
    """The words in all the parts of a picture that have changed."""
    areas = Areas(before)
    areas.see(after, 0.0)
    out = []
    for part in (new.place for new in areas.ready(1.0)):
        there = [(word, box.translated(-part.x, -part.y)) for word, box in places]
        out += labelled_words(after[part.y : part.bottom, part.x : part.right], there)
    return out


def _collect(work, seeds: range, processes: int) -> tuple[np.ndarray, np.ndarray]:
    parts = [seeds[i : i + 20] for i in range(0, len(seeds), 20)]
    with workers(processes) as pool:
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
    parser.add_argument("--tables", type=int, default=1000, help="how many mock tables to look at, twice")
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
    seeds = range(_TUNING, _TUNING + options.tables // 10)
    played = _collect(_tables, seeds, options.processes)
    strange = _collect(partial(_tables, held_out=True), seeds, options.processes)
    model = fit(untrained(LABELS, SIZE, _HIDDEN), pictures, labels, epochs=6, rate=2e-3)
    say(f"trained once; tables: {_shares(model, *played)}")
    others = range(_SECOND, _SECOND + options.tables)
    mistakes = _collect(partial(_mistakes, model=model), others, options.processes)
    say(f"{len(mistakes[1]):,} finds on other tables that it gets wrong, or nearly so")
    pictures, labels = np.concatenate([pictures, mistakes[0]]), np.concatenate([labels, mistakes[1]])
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
