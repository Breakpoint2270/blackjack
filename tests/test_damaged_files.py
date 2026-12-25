"""Files get damaged: a full disk, a computer switched off too early. The app says so and goes on without them.

What numpy raises depends on the byte that is wrong, so here many are tried.
"""

import random
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from blackjack_coach import paths
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, Rect
from blackjack_coach.learning.strategy_model import StrategyModel
from blackjack_coach.vision import TableWatcher, load_rank_model
from blackjack_coach.vision.network import untrained
from blackjack_coach.vision.ranks import LABELS, SIZE
from blackjack_coach.vision.taught import Cutting, TaughtShuffles
from blackjack_coach.vision.train import save_rank_model

TABLE = Calibration(Rect(0, 0, 400, 300), (0.0, 0.0, 1.0, 0.4), (0.0, 0.5, 1.0, 1.0))


@pytest.fixture(autouse=True)
def tidy() -> Iterator[None]:
    yield
    for folder in (paths.models_dir(), paths.shuffle_cues_dir()):
        for file in folder.glob("*.npz"):
            file.unlink()


def recogniser() -> Path:
    path = paths.models_dir() / "ranks-0003.npz"
    save_rank_model(untrained(LABELS, SIZE, 8), path)
    return path


def shuffle() -> Path:
    picture = np.random.default_rng(1).integers(0, 256, (30, 60), dtype=np.uint8)
    TaughtShuffles()._save(Cutting(picture, 10, 10, (100, 75)))
    (path,) = paths.shuffle_cues_dir().iterdir()
    return path


def spoilt(whole: bytes, chance: random.Random) -> bytes:
    """Some bytes are wrong, or missing at the end, or the middle was never written."""
    part = bytearray(whole)
    match chance.randrange(4):
        case 0:
            return bytes(part[: chance.randrange(len(part))])
        case 1:
            start = chance.randrange(len(part))
            part[start : start + 512] = bytes(len(part[start : start + 512]))
        case _:
            for _ in range(chance.choice((1, 3, 30))):
                # Most of the file are numbers. What describes them is at both ends of each part.
                near = chance.randrange(len(part)) if chance.random() < 0.5 else chance.randrange(300)
                part[chance.choice((near, -near - 1))] = chance.randrange(256)
    return bytes(part)


def refused(path: Path, load: Callable[[], object], seed: int, times: int) -> int:
    """How often damage was noticed. Whatever ``load`` raises beyond that fails the test."""
    whole, chance = path.read_bytes(), random.Random(seed)
    count = 0
    for _ in range(times):
        path.write_bytes(spoilt(whole, chance))
        count += not load()
    path.write_bytes(whole)
    assert load(), "the whole file is fine"
    return count


@pytest.mark.parametrize("seed", range(4))
def test_a_damaged_recogniser_is_never_used_and_never_stops_the_app(seed):
    path = recogniser()

    def load() -> bool:
        damaged: list[Path] = []
        model = load_rank_model(damaged=damaged)
        assert damaged in ([], [path])
        assert len(model.into_offset) == (96 if damaged else 8), "the built-in one takes its place"
        return not damaged

    assert refused(path, load, seed, 150) > 100


@pytest.mark.parametrize("seed", range(4))
def test_a_damaged_look_of_a_shuffle_never_stops_the_app(seed):
    path = shuffle()

    def load() -> bool:
        taught = TaughtShuffles()
        assert len(taught.cuttings) + len(taught.damaged) == 1
        return not taught.damaged

    assert refused(path, load, seed, 150) > 100


@pytest.mark.parametrize("seed", range(4))
def test_a_damaged_challenger_is_refused_in_words(seed, tmp_path):
    from tests.learning.test_strategy_model import untrained as untrained_strategy

    path = tmp_path / "challenger.npz"
    untrained_strategy().save(path)

    def load() -> bool:
        try:
            StrategyModel.load(path)
        except ValueError as why:
            assert "challenger.npz" in str(why)
            return False
        return True

    assert refused(path, load, seed, 100) > 60


def test_the_watcher_names_the_damaged_files():
    assert TableWatcher(TABLE, VisionConfig()).complaints == ()
    for path in (recogniser(), shuffle()):
        path.write_bytes(path.read_bytes()[:200])
    watcher = TableWatcher(TABLE, VisionConfig())
    assert watcher.complaints == (
        "ranks-0003.npz is damaged. Please retrain the card recognition again.",
        "shuffle-0001.npz, the look of a shuffle, is damaged.",
    )
    assert watcher.process(np.full((300, 400, 3), 60, np.uint8), 0.0) == []
