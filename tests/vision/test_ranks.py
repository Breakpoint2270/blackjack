"""The classifier for the ranks: what comes with the app, files, and training with corrections."""

import numpy as np
import pytest

from blackjack_coach import paths
from blackjack_coach.interfaces import FACE_LABELS, Rect
from blackjack_coach.vision import load_rank_model, network
from blackjack_coach.vision.corners import find_corners
from blackjack_coach.vision.mock.qt import ensure_qt
from blackjack_coach.vision.mock.samples import pointed
from blackjack_coach.vision.network import softmax, strokes, untrained, with_best_temperature
from blackjack_coach.vision.patches import PATCH_HEIGHT, PATCH_WIDTH, cut_patch, cut_patches
from blackjack_coach.vision.ranks import BUILT_IN, JUNK, LABELS, SIZE
from blackjack_coach.vision.recogniser import LEAST_CHANCE
from blackjack_coach.vision.symbols import darkness_image
from blackjack_coach.vision.train import (
    BASE_PATCHES,
    load_base_patches,
    save_rank_model,
    train_rank_model,
)

from ..left_open import left_open


@pytest.fixture(scope="module")
def base():
    return load_base_patches()


@pytest.fixture(scope="module")
def some(base):
    """A small part of the base patches, with every label in it."""
    patches, labels = base
    chosen = np.concatenate([np.flatnonzero(labels == label)[:40] for label in LABELS])
    return patches[chosen], labels[chosen]


def share_right(model, patches, labels):
    return (np.array(model.labels)[model.predict_proba(patches).argmax(axis=1)] == labels).mean()


# -- What comes with the app. --


def test_the_built_in_recogniser(base):
    model = load_rank_model()
    assert model.labels == (*FACE_LABELS, "junk")
    patches, labels = base
    chances = model.predict_proba(patches)
    assert chances.shape == (len(patches), 14)
    assert chances.min() >= 0 and np.allclose(chances.sum(axis=1), 1)
    assert share_right(model, patches, labels) > 0.995


def test_the_base_patches_stand_for_every_label(base):
    patches, labels = base
    assert patches.dtype == np.uint8 and patches.shape[1:] == (PATCH_HEIGHT, PATCH_WIDTH) == (32, 24)
    names, counts = np.unique(labels, return_counts=True)
    assert set(names.tolist()) == set(LABELS)
    assert counts.min() >= 500


def test_it_stays_a_small_download():
    assert sum(p.stat().st_size for p in BUILT_IN.parent.iterdir()) < 8_000_000
    assert BASE_PATCHES.parent == BUILT_IN.parent


def test_a_mouse_pointer_is_no_rank():
    """It may well point at a white button just where a card has its rank. A black arrow resembles a K."""
    ensure_qt()
    found = []
    for seed in range(1, 201):  # it was trained with other pictures of this kind: with those from 0 downwards
        picture = pointed(seed)
        dark = darkness_image(picture)
        found += [cut_patch(dark, place.box, place.paper) for place in find_corners(picture, dark)]
    ranks = 1 - load_rank_model().predict_proba(np.stack(found))[:, LABELS.index(JUNK)]
    assert len(found) > 300 and np.mean(ranks > LEAST_CHANCE) < 0.01


def test_many_patches_are_cut_at_once():
    picture = np.random.default_rng(3).integers(100, 200, (90, 120), np.uint8)
    picture[30:50, 20:34] = 40
    symbols = [(Rect(20, 30, 14, 20), 250.0), (Rect(0, 0, 40, 25), 180.0), (Rect(95, 60, 25, 30), 220.0)]
    together = cut_patches(picture, symbols)
    assert together.dtype == np.uint8 and together.shape == (3, *SIZE)
    assert (together[0, 6:26, 6:18] == 255).all()  # a black block, each patch has its own scale
    assert all(np.array_equal(together[n], cut_patch(picture, *symbol)) for n, symbol in enumerate(symbols))
    assert cut_patches(picture, []).shape == (0, *SIZE)


def test_no_patches_give_no_chances():
    assert load_rank_model().predict_proba(np.empty((0, *SIZE), np.uint8)).shape == (0, 14)


def test_patches_of_another_size_are_refused():
    with pytest.raises(ValueError, match="32 x 24"):
        load_rank_model().predict_proba(np.zeros((1, 24, 32), np.uint8))


# -- Files. --


def test_saved_and_loaded_it_says_the_same(some, tmp_path):
    model = untrained(LABELS, SIZE, 8)
    path = tmp_path / "ranks"  # no ending is added
    save_rank_model(model, path)
    assert np.allclose(load_rank_model(path).predict_proba(some[0]), model.predict_proba(some[0]))


def test_the_newest_retrained_model_is_used(tmp_path):
    for number in (2, 10, 9):
        save_rank_model(untrained(LABELS, SIZE, number), paths.models_dir() / f"ranks-{number:04d}.npz")
    try:
        assert len(load_rank_model().into_offset) == 10
        (paths.models_dir() / "ranks-0011.npz").write_bytes(b"PK\x03\x04 cut off")
        assert len(load_rank_model().into_offset) == 10  # a damaged file does not stop the app
    finally:
        for path in paths.models_dir().glob("ranks-*.npz"):
            path.unlink()
    assert len(load_rank_model().into_offset) == 96


def test_a_damaged_file_does_not_stay_open(tmp_path):
    """On Windows nobody could move it aside then."""
    path = tmp_path / "ranks-0001.npz"
    path.write_bytes(b"PK\x03\x04 cut off")
    with pytest.raises(ValueError) as problem:
        load_rank_model(path)
    assert problem.value and left_open(path) == []


def _file(path, **changes):
    model = untrained(LABELS, SIZE, 4)
    parts = {
        "format": np.array("blackjack-coach ranks 1"),
        "labels": np.array(model.labels),
        "into": model.into,
        "into_offset": model.into_offset,
        "out": model.out,
        "out_offset": model.out_offset,
        "temperature": np.array(1.0),
    } | changes
    np.savez(path, **{name: value for name, value in parts.items() if value is not None})
    return path


@pytest.mark.parametrize(
    "changes",
    [
        {"format": np.array("something else")},
        {"format": None},
        {"into": None},
        {"into": np.zeros((5, 4), np.float32)},
        {"labels": np.array(LABELS[::-1])},
        {"out_offset": np.full(14, np.nan, np.float32)},
        {"temperature": np.array(0.0)},
        {"labels": np.array(LABELS, dtype=object)},  # needs pickle, which could run code
    ],
    ids=lambda changes: f"{next(iter(changes))}",
)
def test_a_file_that_does_not_fit_is_refused(tmp_path, changes):
    assert load_rank_model(_file(tmp_path / "right.npz")).labels == LABELS
    with pytest.raises(ValueError, match="cannot be used"):
        load_rank_model(_file(tmp_path / "wrong.npz", **changes))


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="cannot be used"):
        load_rank_model(tmp_path / "none.npz")


# -- Training. --


def test_training_is_repeatable(some):
    first, again, other = (train_rank_model(*some, seed=seed) for seed in (1, 1, 2))
    assert np.array_equal(first.into, again.into) and np.array_equal(first.out, again.out)
    assert not np.array_equal(first.into, other.into)


def test_a_few_corrections_teach_a_strange_letter(base):
    """A font with a mirrored 4, which the recogniser cannot know."""
    patches, labels = base
    strange = patches[labels == "4"][:60, :, ::-1]
    known, new = strange[:20], strange[20:]
    fours = np.full(40, "4")
    assert share_right(load_rank_model(), new, fours) < 0.2
    part = np.arange(0, len(patches), 4)
    model = train_rank_model(
        np.concatenate([patches[part], known]),
        np.concatenate([labels[part], fours[:20]]),
        sample_weight=np.concatenate([np.ones(len(part)), np.full(20, 20.0)]),
    )
    assert share_right(model, new, fours) > 0.9
    assert share_right(model, patches, labels) > 0.99  # and nothing is forgotten


def test_labels_that_do_not_exist_are_refused(some):
    patches, labels = some
    with pytest.raises(ValueError, match="unknown labels: joker"):
        train_rank_model(patches[:2], np.array(["A", "joker"]))
    with pytest.raises(ValueError, match="do not fit"):
        train_rank_model(patches[:3], labels[:2])


def test_without_patches_nothing_changes():
    model = train_rank_model(np.empty((0, *SIZE), np.uint8), np.empty(0, str))
    assert np.array_equal(model.into, load_rank_model().into)


def test_the_temperature_makes_the_chances_honest():
    """A network that claims to be sure but is right only three times out of four."""
    rng = np.random.default_rng(0)
    pictures = np.zeros((400, *SIZE), np.uint8)
    model = untrained(LABELS, SIZE, 4)
    scores = np.zeros((400, 14))
    guess, truth = rng.integers(0, 14, 400), rng.integers(0, 14, 400)
    truth[:300] = guess[:300]
    scores[np.arange(400), guess] = 12

    class Boaster(network.Network):
        def scores(self, _):
            return scores

    boaster = Boaster(LABELS, SIZE, model.into, model.into_offset, model.out, model.out_offset)
    fitted = with_best_temperature(boaster, pictures, np.array(LABELS)[truth])
    assert fitted.temperature > 1.5
    assert softmax(scores / fitted.temperature).max(axis=1).mean() < 0.9


# -- What the network is given. --


def test_strokes_tell_directions_apart():
    upright, flat = np.zeros((2, 32, 24), np.uint8)
    upright[4:28, 11:13] = 255
    flat[15:17, 4:20] = 255
    fields = strokes(np.stack([upright, flat]))[:, : 8 * 48].reshape(2, 8, 48).sum(axis=2)
    # Edges that look to the right or left are 0 and 4, those that look down or up 2 and 6.
    assert fields[0, [0, 4]].min() > 5 * fields[0, [2, 6]].max()
    assert fields[1, [2, 6]].min() > 5 * fields[1, [0, 4]].max()


def test_each_picture_is_judged_by_itself(some):
    model, patches = load_rank_model(), some[0][:20]
    together = model.predict_proba(patches)
    one_by_one = np.concatenate([model.predict_proba(patches[[n]]) for n in range(20)])
    assert np.allclose(together, one_by_one, atol=1e-5)


def test_junk_is_the_last_label():
    assert LABELS[-1] == JUNK
