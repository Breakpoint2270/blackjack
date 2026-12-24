"""The user's corrections are precious and few: none may get lost, and none may be wrong."""

import json
import logging
import threading
import time

import numpy as np
import pytest

from blackjack_coach.learning.corrections import CorrectionStore

SHAPE = (32, 24)


def picture(seed, shape=SHAPE):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


@pytest.fixture
def store(tmp_path):
    return CorrectionStore(tmp_path / "corrections", shape=SHAPE)


def add(store, seed, label="Q", *, predicted="9", confidence=0.97, kind="fixed"):
    store.add(picture(seed), label, predicted, confidence, kind)


def reopened(store):
    return CorrectionStore(store.folder, shape=SHAPE)


def test_what_was_saved_comes_back_pixel_for_pixel(store):
    add(store, 1, "Q")
    add(store, 2, "10", predicted="J", confidence=0.4, kind="asked")
    add(store, 3, "junk", predicted="4")
    for s in (store, reopened(store)):
        patches, labels = s.load()
        assert len(s) == 3
        assert labels.tolist() == ["Q", "10", "junk"]
        assert patches.dtype == np.uint8
        assert np.array_equal(patches, np.stack([picture(1), picture(2), picture(3)]))


def test_an_empty_store_gives_empty_arrays_of_the_right_shape(store):
    patches, labels = store.load()
    assert (len(store), patches.shape, patches.dtype, labels.shape) == (0, (0, *SHAPE), np.uint8, (0,))
    assert store.load_answers()[0].shape == (0, *SHAPE)


def test_the_pictures_are_ordinary_png_files(store):
    add(store, 1)
    files = [p for p in store.folder.iterdir() if p.suffix == ".png"]
    assert len(files) == 1
    assert files[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_the_same_correction_twice_is_stored_once(store):
    add(store, 1, "Q")
    add(store, 1, "Q")
    for s in (store, reopened(store)):
        assert len(s) == 1
        assert s.load()[1].tolist() == ["Q"]
    assert len(list(store.folder.glob("*.png"))) == 1


def test_every_answer_counts_although_the_picture_is_stored_once(store):
    """A simulator that draws every queen the same way yields one picture, but many answers."""
    for seed, label in [(1, "Q"), (1, "Q"), (2, "7"), (1, "Q")]:
        add(store, seed, label)
    for s in (store, reopened(store)):
        patches, labels = s.load_answers()
        assert labels.tolist() == ["Q", "Q", "7", "Q"]
        assert np.array_equal(patches, np.stack([picture(1), picture(1), picture(2), picture(1)]))
        assert s.load()[1].tolist() == ["Q", "7"]


def test_a_change_of_mind_withdraws_the_earlier_answers(store):
    for seed, label in [(1, "Q"), (1, "Q"), (2, "7"), (1, "K")]:
        add(store, seed, label)
    for s in (store, reopened(store)):
        assert s.load_answers()[1].tolist() == ["7", "K"]


def test_a_new_label_for_the_same_picture_replaces_the_old_one(store):
    add(store, 1, "Q")
    add(store, 2, "7")
    add(store, 1, "K")
    for s in (store, reopened(store)):
        patches, labels = s.load()
        assert labels.tolist() == ["K", "7"]
        assert np.array_equal(patches[0], picture(1))


def test_by_default_it_takes_what_the_recogniser_is_given(tmp_path):
    from blackjack_coach.interfaces import Rect
    from blackjack_coach.vision.patches import cut_patch

    patch = cut_patch(picture(1, (60, 60)), Rect(20, 20, 14, 20), paper=250.0)
    store = CorrectionStore(tmp_path)
    store.add(patch, "Q", "9", 0.5, "asked")
    assert np.array_equal(CorrectionStore(tmp_path).load()[0][0], patch)


def test_a_view_into_a_larger_image_is_stored_as_what_it_shows(store):
    """The recogniser cuts patches out of frames, so they need not be contiguous in memory."""
    big = picture(5, (64, 48))
    store.add(big[::2, ::2], "4", "A", 0.5, "asked")
    assert np.array_equal(reopened(store).load()[0][0], big[::2, ::2])


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        (None, TypeError),
        (picture(1).tolist(), TypeError),
        (picture(1).astype(np.float32), TypeError),
        (picture(1).astype(np.int16), TypeError),
        (picture(1, (24, 32)), ValueError),
        (picture(1, (32, 24, 3)), ValueError),
        (picture(1, (0, 0)), ValueError),
    ],
)
def test_pictures_the_recogniser_could_not_have_made_are_refused(store, patch, error):
    with pytest.raises(error):
        store.add(patch, "Q", "9", 0.5, "asked")
    assert len(store) == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"label": "Queen"},
        {"label": "q"},
        {"label": "1"},
        {"label": None},
        {"label": 7},
        {"predicted": "11"},
        {"predicted": None},
        {"confidence": -0.1},
        {"confidence": 1.5},
        {"confidence": float("nan")},
        {"confidence": "high"},
        {"kind": "guessed"},
        {"kind": ""},
    ],
)
def test_unknown_labels_kinds_and_confidences_are_refused(store, bad):
    good = {"label": "Q", "predicted": "9", "confidence": 0.5, "kind": "asked"}
    with pytest.raises((TypeError, ValueError)):
        store.add(picture(1), **{**good, **bad})
    assert len(store) == len(reopened(store)) == 0


def test_a_crash_at_any_byte_of_the_index_loses_at_most_the_entry_being_written(store):
    for seed in range(3):
        add(store, seed, "Q")
    index = store.folder / "index.jsonl"
    whole = index.read_bytes()
    line_ends = [i for i, byte in enumerate(whole) if byte == ord("\n")]
    for cut in range(len(whole) + 1):
        index.write_bytes(whole[:cut])
        complete = sum(end <= cut for end in line_ends)
        survivor = reopened(store)
        assert len(survivor) == complete
        # And the half-written line must not swallow the next one.
        add(survivor, 99, "2")
        patches, labels = reopened(store).load()
        assert labels.tolist() == ["Q"] * complete + ["2"]
        assert np.array_equal(patches[-1], picture(99))


def test_a_full_disk_costs_only_the_correction_being_saved(store, monkeypatch):
    add(store, 1, "Q")

    def write(name, patch):
        (store.folder / f"{name}.png").write_bytes(b"\x89PNG and no more")
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as full:
        full.setattr(store, "_write_picture", write)
        with pytest.raises(OSError, match="No space"):
            add(store, 2, "7")
    for s in (store, reopened(store)):
        assert (len(s), s.load_answers()[1].tolist()) == (1, ["Q"])
    add(store, 2, "7")  # there is room again
    assert np.array_equal(reopened(store).load()[0][1], picture(2))


def test_two_threads_cannot_leave_memory_and_file_at_odds(store, monkeypatch):
    append, first_line_is_written = store._append, threading.Event()

    def slowly(line):
        append(line)
        if '"Q"' in line:
            first_line_is_written.set()
            time.sleep(0.1)

    monkeypatch.setattr(store, "_append", slowly)
    first = threading.Thread(target=add, args=(store, 1, "Q"))
    first.start()
    assert first_line_is_written.wait(5)
    add(store, 1, "K")
    first.join()
    assert store.load()[1].tolist() == reopened(store).load()[1].tolist() == ["K"]


def test_a_picture_without_index_entry_does_no_harm(store):
    """The crash came after the picture and before its line in the index."""
    add(store, 1)
    (store.folder / "index.jsonl").write_bytes(b"")
    again = reopened(store)
    assert len(again) == 0
    add(again, 1, "K")
    assert reopened(store).load()[1].tolist() == ["K"]


def _garbage(path):
    path.write_bytes(b"not a picture")


def _half(path):
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


def _other_picture(path):
    path.write_bytes(next(p for p in path.parent.glob("*.png") if p != path).read_bytes())


@pytest.mark.parametrize("damage", [_garbage, _half, _other_picture, lambda path: path.unlink()])
def test_a_damaged_picture_is_skipped_with_a_warning(store, damage, caplog):
    add(store, 1, "Q")
    first = next(store.folder.glob("*.png"))
    add(store, 2, "7")
    damage(first)
    with caplog.at_level(logging.WARNING):
        damaged = reopened(store)
        patches, labels = damaged.load()
    assert labels.tolist() == damaged.load_answers()[1].tolist() == ["7"]
    assert np.array_equal(patches[0], picture(2))
    assert len(damaged) == 1
    assert first.name in caplog.text
    # The user can teach the same picture again.
    add(damaged, 1, "Q")
    assert sorted(reopened(store).load()[1].tolist()) == ["7", "Q"]


@pytest.mark.parametrize(
    "line",
    [
        "{broken",
        "[]",
        "{}",
        json.dumps({"patch": "../../etc/passwd", "label": "Q"}),
        json.dumps({"patch": 5, "label": "Q"}),
        json.dumps({"patch": "0" * 32}),
        "\x00\x00\x00",
        "\udcff",
    ],
)
def test_a_damaged_index_line_is_skipped_with_a_warning(store, line, caplog):
    add(store, 1, "Q")
    index = store.folder / "index.jsonl"
    index.write_bytes(line.encode("utf-8", "surrogateescape") + b"\n" + index.read_bytes())
    with caplog.at_level(logging.WARNING):
        assert reopened(store).load()[1].tolist() == ["Q"]
    assert "index.jsonl" in caplog.text


def test_an_entry_with_an_unknown_label_is_skipped(store, caplog):
    add(store, 1, "Q")
    add(store, 2, "7")
    index = store.folder / "index.jsonl"
    index.write_text(index.read_text().replace('"label": "Q"', '"label": "Z"'))
    with caplog.at_level(logging.WARNING):
        assert reopened(store).load()[1].tolist() == ["7"]
    assert "Z" in caplog.text


def test_pictures_made_for_another_recogniser_are_left_out(store, caplog):
    """After an update the recogniser may want another size. Old pictures must not stop the app."""
    add(store, 1, "Q")
    newer = CorrectionStore(store.folder, shape=(24, 32))
    with caplog.at_level(logging.WARNING):
        patches, labels = newer.load()
    assert (patches.shape, len(labels)) == ((0, 24, 32), 0)
    assert "(32, 24)" in caplog.text
    newer.add(picture(1).reshape(24, 32), "7", "9", 0.5, "asked")  # the same bytes, another picture
    assert newer.load()[1].tolist() == ["7"]
    assert reopened(store).load()[1].tolist() == ["Q"]
