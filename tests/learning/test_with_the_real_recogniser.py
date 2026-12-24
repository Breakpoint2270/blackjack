"""Retraining together with the app's own recogniser, on a simulator with a card font it has never seen."""

from itertools import islice

import numpy as np
import pytest

from blackjack_coach import paths, vision
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import FACE_LABELS, Calibration, Rect
from blackjack_coach.learning import CorrectionStore, retrain, use_built_in_model

from . import odd_simulator

WINDOW = Rect(0, 0, odd_simulator.WIDTH, odd_simulator.HEIGHT)
SETTINGS = VisionConfig(Calibration(WINDOW, (0.0, 0.0, 1.0, 0.4), (0.0, 0.4, 1.0, 1.0)))


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))


@pytest.fixture(autouse=True)
def fewer_shipped_pictures(monkeypatch):
    """Training with all of them takes too long for a test."""
    from blackjack_coach.vision import train

    pictures, labels = train.load_base_patches()
    some = np.random.default_rng(0).permutation(len(labels))[:6_000]
    monkeypatch.setattr(train, "load_base_patches", lambda: (pictures[some], labels[some]))


def cards_seen(model, tables, seed):
    """21 cards on each table: what it is, and what the app sees there, if anything."""
    rng = np.random.default_rng(seed)
    for _ in range(tables):
        labels = rng.permutation(np.resize(FACE_LABELS, 21)).tolist()
        frame, middles = odd_simulator.table(labels, rng)
        watcher = vision.TableWatcher(SETTINGS.calibration, SETTINGS, model)
        watcher.process(frame, 0.0)
        for label, middle in zip(labels, middles, strict=True):
            here = [
                card
                for card in watcher.last_observation.cards
                if np.abs(np.subtract(card.box.center, middle)).max() < 10
            ]
            yield label, max(here, key=lambda card: card.confidence, default=None)


def counted_without_help(label, card):
    return card is not None and card.label == label and card.confidence >= SETTINGS.ask_below


def test_it_learns_the_font_and_asks_less():
    built_in = vision.load_rank_model()
    store = CorrectionStore(paths.corrections_dir())
    helped = (
        (label, card)
        for label, card in cards_seen(built_in, tables=60, seed=1)
        if card is not None and not counted_without_help(label, card)
    )
    for label, card in islice(helped, 60):
        kind = "asked" if card.confidence < SETTINGS.ask_below else "fixed"
        store.add(card.patch, label, card.label, card.confidence, kind)

    report = retrain(paths.corrections_dir(), paths.models_dir())
    assert report.installed, report.reason
    retrained = vision.load_rank_model()
    before, now = (
        np.mean([not counted_without_help(*one) for one in cards_seen(model, tables=12, seed=2)])
        for model in (built_in, retrained)
    )
    assert now < 0.75 * before

    pictures, _ = store.load()
    use_built_in_model(paths.models_dir())
    assert np.array_equal(vision.load_rank_model().predict_proba(pictures), built_in.predict_proba(pictures))
    assert not np.array_equal(retrained.predict_proba(pictures), built_in.predict_proba(pictures))
