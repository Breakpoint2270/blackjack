"""Retraining has to learn the user's cards, and must never leave the user with a worse recogniser."""

import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context

import cv2
import numpy as np
import pytest

from blackjack_coach.learning.corrections import CorrectionStore
from blackjack_coach.learning.retraining import (
    Exam,
    RetrainReport,
    Score,
    judge,
    retrain,
    use_built_in_model,
    variations,
)

from .tiny_reader import LABELS, MINE, SHAPE, STROKES, TinyModel, TinyReader, draw, many

#: The ranks the user's simulator draws in its own way.
ODD_ONES = ("Q", "9", "7")


@pytest.fixture
def folders(tmp_path):
    return tmp_path / "corrections", tmp_path / "models"


@pytest.fixture
def reader(folders):
    return TinyReader(folders[1])


def answer(folder, pictures, labels):
    """The app was unsure about these pictures, and the user named them."""
    store = CorrectionStore(folder)
    for picture, label in zip(pictures, labels, strict=True):
        store.add(picture, label, "8", 0.5, "asked")


def answer_my_cards(folder, copies=6, seed=1):
    answer(folder, *many(ODD_ONES, copies, seed, MINE))


def reads(model, pictures, labels):
    return float(np.mean(np.array(model.labels)[model.predict_proba(pictures).argmax(1)] == labels))


def files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_it_learns_how_my_simulator_draws_cards(folders, reader):
    answer_my_cards(folders[0])
    built_in = reader.load_rank_model()
    report = retrain(*folders, reader=reader)

    assert report.installed, report.reason
    assert (report.version, report.corrections) == (1, 18)
    assert report.after.own.sure > report.before.own.sure
    assert report.after.own.pictures == 6  # every third answer to each of the three ranks
    # The app gets the new one from now on. It reads new pictures of my cards, and all others as before.
    model = reader.load_rank_model()
    mine, ordinary = many(ODD_ONES, 60, 91, MINE), many(LABELS, 60, 92)
    assert reads(model, *mine) > 0.97 > 0.93 > reads(built_in, *mine)
    assert reads(model, *ordinary) > 0.99


def test_a_simulator_that_draws_a_card_the_same_way_every_time(folders, reader):
    """There may never be more than a handful of different pictures. The answers are what counts."""
    rng = np.random.default_rng(3)
    pictures = {label: draw(label, MINE, rng) for label in ("Q", "9")}
    for _ in range(6):
        answer(folders[0], pictures.values(), pictures.keys())
    assert len(CorrectionStore(folders[0])) == 2
    report = retrain(*folders, reader=reader)
    assert report.installed, report.reason
    assert report.after.own == Score(4, 4, 4, by_card=(("9", 2, 2), ("Q", 2, 2)))


@pytest.mark.parametrize(
    ("labels", "copies", "said"),
    [
        ((), 0, "no corrections"),
        (ODD_ONES, 3, "9 corrections"),
        (LABELS, 2, "28 corrections"),  # many, but none of them can be kept aside as a check
    ],
)
def test_too_few_corrections_change_nothing(folders, reader, labels, copies, said):
    if labels:
        answer(folders[0], *many(labels, copies, 1, MINE))
    report = retrain(*folders, reader=reader)
    assert (report.installed, report.version, report.before, report.after) == (False, None, None, None)
    assert said in report.reason
    assert reader.trained_with == []
    assert not folders[1].exists() or files(folders[1]) == {}


def test_wrong_answers_do_not_spoil_the_recogniser(folders, reader):
    """Someone called every ordinary 8 a 3."""
    eights, _ = many(["8"], 30, 1)
    answer(folders[0], eights, ["3"] * 30)
    retrain(*folders, reader=reader)
    assert reads(reader.load_rank_model(), eights, "8") == 1.0


def test_one_that_learnt_my_cards_and_forgot_the_others_is_not_installed(folders, reader, monkeypatch):
    train = reader.train_rank_model

    def forgetful(pictures, labels, *, sample_weight=None, seed):
        if sample_weight is not None:
            sample_weight = np.where(sample_weight == 1.0, 1e-4, 1.0)
        return train(pictures, labels, sample_weight=sample_weight, seed=seed)

    monkeypatch.setattr(reader, "train_rank_model", forgetful)
    answer_my_cards(folders[0])
    report = retrain(*folders, reader=reader)
    assert report.after.own.sure > report.before.own.sure
    assert report.after.shipped.right < report.before.shipped.right
    assert not report.installed
    assert "ordinary cards" in report.reason
    assert files(folders[1]) == {}


def test_nothing_gained_nothing_changed(folders, reader):
    """The current recogniser already reads these cards."""
    pictures, labels = many(["2", "4"], 9, 1)
    assert reads(reader.load_rank_model(), pictures, labels) == 1.0
    answer(folders[0], pictures, labels)
    report = retrain(*folders, reader=reader)
    assert (report.installed, report.version) == (False, None)
    assert files(folders[1]) == {}


class TestVerdict:
    """``Score(pictures, right, sure)``: read right, and of those sure enough to count without asking."""

    SAME = Score(2_000, 1_998, 1_980)
    WORSE, BETTER = Score(9, 2, 0), Score(9, 9, 9)

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            (WORSE, BETTER),
            (Score(9, 5, 0), Score(9, 6, 0)),
            (Score(9, 9, 2), Score(9, 9, 3)),  # as many right, fewer questions
            (Score(12, 0, 0), Score(12, 6, 0)),
        ],
    )
    def test_better_on_my_cards_and_no_worse_on_the_others(self, before, after):
        assert judge(Exam(before, self.SAME), Exam(after, self.SAME), without=self.SAME)[0]

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            (Score(9, 9, 9), Score(9, 9, 9)),
            (Score(9, 9, 5), Score(9, 9, 4)),
            (Score(9, 7, 0), Score(9, 6, 6)),  # fewer questions, but more mistakes
        ],
    )
    def test_no_better_on_my_cards(self, before, after):
        assert not judge(Exam(before, self.SAME), Exam(after, self.SAME), without=self.SAME)[0]

    def test_better_but_still_wrong_about_most_of_my_answers(self):
        """It has been shown the answers. If it does not believe them, something is wrong with them."""
        before, after = Score(13, 0, 0), Score(13, 6, 0)
        verdict, reason = judge(Exam(before, self.SAME), Exam(after, self.SAME), without=self.SAME)
        assert not verdict
        assert "slips" in reason

    @pytest.mark.parametrize(
        ("others", "fine"),
        [
            (Score(2_000, 1_978, 1_970), True),  # one more mistake in 100 pictures can be luck ...
            (Score(2_000, 1_977, 1_970), False),  # ... and more cannot
            (Score(2_000, 1_998, 1_780), True),  # one more question in 10 pictures is allowed ...
            (Score(2_000, 1_998, 1_779), False),  # ... and no more
        ],
    )
    def test_how_much_worse_it_may_be_on_the_others(self, others, fine):
        verdict, _ = judge(Exam(self.WORSE, self.SAME), Exam(self.BETTER, others), without=self.SAME)
        assert verdict is fine

    @pytest.mark.parametrize(
        ("eights", "right", "fine"),
        [(100, 95, True), (100, 94, False), (10, 9, True), (10, 8, False)],
    )
    def test_a_loss_on_one_card_does_not_hide_among_the_others(self, eights, right, fine):
        """Wrong answers hit one card. Among all pictures its new mistakes would hardly show."""

        def score(right):
            return Score(2_000, 1_880 + right, 1_800, by_card=(("7", 150, 149), ("8", eights, right)))

        before, after = Exam(self.WORSE, score(eights)), Exam(self.BETTER, score(right))
        verdict, reason = judge(before, after, without=score(eights))
        assert verdict is fine
        assert fine or "8" in reason

    LEARNT_BY_HEART = Score(2_000, 2_000, 2_000, by_card=(("8", 100, 100),))
    FAIRLY = Score(2_000, 1_960, 1_700, by_card=(("8", 100, 90),))

    def test_the_built_in_one_has_seen_the_ordinary_cards_before(self):
        """So it reads them better than anything trained without them. That says nothing against my answers."""
        before, after = Exam(self.WORSE, self.LEARNT_BY_HEART), Exam(self.BETTER, self.FAIRLY)
        assert judge(before, after, without=self.FAIRLY)[0]

    def test_it_only_has_to_be_as_good_as_the_one_it_replaces(self):
        before, after = Exam(self.WORSE, self.FAIRLY), Exam(self.BETTER, self.FAIRLY)
        assert judge(before, after, without=self.LEARNT_BY_HEART)[0]


class TestKeptAside:
    """What a model is judged on, it must not have been trained on. Otherwise the judgement is worthless."""

    BLOCK = np.pad(np.full((20, 16), 255, np.uint8), ((6, 6), (4, 4)))  # like no card at all

    def blocks(self, trained):
        """How many training pictures were made from the block."""
        pictures, _, _ = trained
        return int((pictures[:, 10:22, 8:16].min(axis=(1, 2)) > 200).sum())

    @pytest.mark.parametrize(("position", "trained_on"), [(0, True), (1, True), (2, False), (3, True)])
    def test_every_third_answer_to_a_card_is_kept_aside(self, folders, reader, position, trained_on):
        pictures, labels = many(["Q"] * 4 + ["9"] * 9, 1, 1, MINE)
        pictures[position] = self.BLOCK
        answer(folders[0], pictures, labels)
        retrain(*folders, reader=reader)
        assert (self.blocks(reader.trained_with[0]) > 0) is trained_on

    def test_and_stays_aside_when_there_are_more_answers(self, folders, reader):
        pictures, labels = many(["Q"] * 4 + ["9"] * 9, 1, 1, MINE)
        pictures[2] = self.BLOCK
        answer(folders[0], pictures, labels)
        retrain(*folders, reader=reader)
        answer(folders[0], *many(["9", "7", "Q"], 5, 2, MINE))
        retrain(*folders, reader=reader)
        assert [self.blocks(t) for t in reader.trained_with] == [0] * 4

    def test_a_tenth_of_the_shipped_pictures_is_kept_aside_always_the_same(self, folders, reader):
        shipped = {p.tobytes() for p in reader.load_base_patches()[0]}
        answer_my_cards(folders[0])
        reports = [retrain(*folders, seed=seed, reader=reader) for seed in (0, 1)]
        aside = [shipped - {p.tobytes() for p in pictures} for pictures, _, _ in reader.trained_with]
        assert len(aside) == 4  # each time one with my answers and one without
        assert all(a == aside[0] for a in aside)
        assert {r.after.shipped.pictures for r in reports} == {len(aside[0])}
        assert 0.07 < len(aside[0]) / len(shipped) < 0.13

    def test_the_one_to_compare_with_has_not_seen_my_answers(self, folders, reader):
        answer_my_cards(folders[0])
        retrain(*folders, reader=reader)
        with_mine, without = ({p.tobytes() for p in pictures} for pictures, _, _ in reader.trained_with)
        shipped = {p.tobytes() for p in reader.load_base_patches()[0]}
        assert without == with_mine & shipped
        assert len(with_mine - shipped) > 100


class TestExtraWeight:
    def weights(self, folders, reader, copies):
        answer(folders[0], *many(["Q"], copies, 1, MINE))
        retrain(*folders, reader=reader)
        pictures, labels, weights = reader.trained_with[0]
        shipped = {p.tobytes() for p in reader.load_base_patches()[0]}
        mine = np.array([p.tobytes() not in shipped for p in pictures])
        assert set(labels[mine]) == {"Q"}
        assert set(weights[~mine]) == {1.0}
        return weights[mine].sum(), (~mine & (labels == "Q")).sum()

    def test_an_answer_weighs_more_than_a_shipped_picture(self, folders, reader):
        mine, _ = self.weights(folders, reader, copies=12)
        assert mine > 1.5 * 8  # 8 of the 12 are trained on

    def test_but_all_of_them_never_outweigh_the_shipped_ones(self, folders, reader):
        mine, shipped = self.weights(folders, reader, copies=150)
        assert mine <= shipped / 4 + 1e-6


class TestVariations:
    """Copies have to look like the card they were made from, and like nothing else."""

    def test_they_are_mild(self):
        for label in STROKES:
            card = draw(label, STROKES, np.random.default_rng(1))
            made = variations(card, 40, np.random.default_rng(2))
            assert (made.shape, made.dtype) == ((40, *SHAPE), np.uint8)
            assert min(_likeness(card, v) for v in made) > 0.8

    def test_they_are_never_mirrored_or_turned(self):
        """A 6 upside down is a 9. (Cards that look much the same when turned, like 8, cannot tell.)"""
        for label in ("2", "4", "6", "7", "9", "J"):
            card = draw(label, STROKES, np.random.default_rng(1))
            for made in variations(card, 40, np.random.default_rng(2)):
                others = (card[:, ::-1], card[::-1], card[::-1, ::-1])
                assert _likeness(card, made) > 0.1 + max(_likeness(o, made) for o in others)

    def test_they_differ(self):
        card = draw("Q", STROKES, np.random.default_rng(1))
        made = variations(card, 40, np.random.default_rng(2))
        assert len({v.tobytes() for v in made}) == 40
        centres = [cv2.moments(v)["m10"] / cv2.moments(v)["m00"] for v in made]
        assert 0.5 < max(centres) - min(centres) <= 2.2  # moved by up to a pixel to either side

    def test_they_are_paler_and_darker(self):
        levels = variations(np.full(SHAPE, 200, np.uint8), 40, np.random.default_rng(2)).mean(axis=(1, 2))
        assert 165 < levels.min() < 180 < 210 < levels.max() < 225


def _likeness(a, b):
    """Correlation of two pictures at the best of all shifts by up to two pixels. 1.0 is the same."""
    room = np.pad(a, 2).astype(np.float32)
    return float(cv2.matchTemplate(room, b.astype(np.float32), cv2.TM_CCOEFF_NORMED).max())


class TestInstalling:
    def test_a_second_retraining_keeps_the_first_model(self, folders, reader):
        answer(folders[0], *many(["Q"], 12, 1, MINE))
        assert retrain(*folders, reader=reader).version == 1
        first = files(folders[1])
        answer(folders[0], *many(["9"], 12, 2, MINE))
        report = retrain(*folders, reader=reader)
        assert (report.installed, report.version) == (True, 2), report.reason
        assert files(folders[1]).items() > first.items()
        assert reads(reader.load_rank_model(), *many(["Q", "9"], 50, 91, MINE)) > 0.97

    def test_the_new_model_is_compared_with_the_one_in_use(self, folders, reader):
        """Not with the built-in one: doing it twice must not install the same thing again."""
        answer_my_cards(folders[0])
        assert retrain(*folders, reader=reader).installed
        again = retrain(*folders, reader=reader)
        assert (again.installed, again.version) == (False, None)
        assert again.before == again.after
        assert len(files(folders[1])) == 1

    def test_back_to_the_built_in_model(self, folders, reader):
        answer_my_cards(folders[0])
        built_in, card = reader.load_rank_model(), many(["Q"], 1, 5, MINE)[0]
        retrain(*folders, reader=reader)
        assert not np.array_equal(reader.load_rank_model().predict_proba(card), built_in.predict_proba(card))

        use_built_in_model(folders[1])
        assert np.array_equal(reader.load_rank_model().predict_proba(card), built_in.predict_proba(card))
        assert len(files(folders[1])) == 1  # moved out of the way, not deleted
        # A later version must not be mistaken for the one the user turned away.
        assert retrain(*folders, reader=reader).version == 2
        use_built_in_model(folders[1])
        assert len(files(folders[1])) == 2

    def test_back_to_the_built_in_model_when_it_is_in_use_already(self, tmp_path):
        use_built_in_model(tmp_path)
        use_built_in_model(tmp_path / "not there yet")

    def test_other_models_in_the_folder_are_left_alone(self, folders, reader):
        """The strategy challenger lives there too."""
        folders[1].mkdir()
        for name in ("challenger.npz", "challenger_verdict.json"):
            (folders[1] / name).write_bytes(b"precious")
        answer_my_cards(folders[0])
        assert retrain(*folders, reader=reader).version == 1
        use_built_in_model(folders[1])
        assert (folders[1] / "challenger.npz").read_bytes() == b"precious"
        assert (folders[1] / "challenger_verdict.json").read_bytes() == b"precious"

    def test_a_full_disk_leaves_everything_as_it_was(self, folders, reader, monkeypatch):
        answer_my_cards(folders[0])

        def save(model, path):
            path.write_bytes(b"half a mod")
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(reader, "save_rank_model", save)
        with pytest.raises(OSError, match="No space"):
            retrain(*folders, reader=reader)
        assert files(folders[1]) == {}

    def test_a_model_that_comes_back_different_from_the_disk_is_not_installed(
        self, folders, reader, monkeypatch
    ):
        answer_my_cards(folders[0])
        save = reader.save_rank_model
        monkeypatch.setattr(
            reader,
            "save_rank_model",
            lambda model, path: save(replace(model, weights=model.weights * 0), path),
        )
        with pytest.raises(RuntimeError, match="saved"):
            retrain(*folders, reader=reader)
        assert files(folders[1]) == {}


def test_the_same_seed_gives_the_same_report(folders, reader):
    answer_my_cards(folders[0])
    first = retrain(*folders, seed=4, reader=reader)
    use_built_in_model(folders[1])
    second = retrain(*folders, seed=4, reader=reader)
    assert replace(second, version=1, seconds=first.seconds) == replace(first, version=1)
    assert np.array_equal(reader.trained_with[0][0], reader.trained_with[2][0])


def test_it_leaves_the_other_cores_to_the_game(folders, reader):
    answer_my_cards(folders[0])
    retrain(*folders, reader=reader)
    assert set(reader.threads) == {1}


def test_it_runs_in_a_worker_process(folders, reader):
    """That is how the app calls it. Everything has to survive the way there and back."""
    answer_my_cards(folders[0])
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        report = pool.submit(partial(retrain, *folders, reader=reader)).result()
    assert isinstance(report, RetrainReport)
    assert report.installed
    assert pickle.loads(pickle.dumps(report)) == report
    assert isinstance(reader.load_rank_model(), TinyModel)
