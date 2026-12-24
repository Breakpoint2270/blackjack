"""Training learns expected values, from training shoes only, and never from how a hand ended."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from blackjack_coach.interfaces import Action, HandQuery, Rules, full_shoe, remove_cards
from blackjack_coach.learning import training
from blackjack_coach.learning.situations import play_shoe
from blackjack_coach.learning.strategy_model import Challenger, StrategyModel
from blackjack_coach.learning.training import fit, train_challenger

from .standins import ToyEngine

ENGINE = ToyEngine()
#: Coarse training, enough to see whether anything is learnt.
QUICK = ((3e-3, 1_000), (1e-3, 500))


@pytest.fixture(scope="module")
def lessons():
    return [a for seed in range(400) for a in play_shoe(seed, Rules(), ENGINE, 8)]


@pytest.fixture(scope="module")
def model(lessons):
    return fit(lessons, Rules(), seed=0, schedule=QUICK)


def test_it_learns_the_engines_values(model):
    """On shoes it has not seen: about the right numbers, and mostly the engine's move."""
    unseen = [a for seed in range(5_000, 5_100) for a in play_shoe(seed, Rules(), ENGINE, 8)]
    challenger = Challenger(model, ENGINE)
    same, errors, spread = 0, [], []
    for truth in unseen:
        got = challenger.advise(truth.query, Rules())
        same += got.best is truth.best
        errors += [got.evs[a] - truth.evs[a] for a in truth.evs]
        spread += list(truth.evs.values())
    assert same / len(unseen) > 0.93
    assert np.std(errors) < 0.08 * np.std(spread)


def test_the_same_seed_gives_the_same_model(lessons):
    few, short = lessons[:600], ((1e-3, 30),)
    q = lessons[0].query
    first, again, other = (fit(few, Rules(), seed=s, schedule=short).evs(q) for s in (1, 1, 2))
    assert first == again
    assert first != other


def test_it_remembers_how_deep_the_training_went(lessons, model):
    assert model.fewest_unseen == min(sum(a.query.unseen) for a in lessons)


class TestNeverFromOneResult:
    """A played hand has a result for the one move that was made. An EV exists for every legal move."""

    def test_a_result_instead_of_expected_values_is_refused(self, lessons):
        q = HandQuery((10, 6), 10, remove_cards(full_shoe(8), (10, 6, 10)))
        won = replace(ENGINE.advise(q, Rules()), evs={Action.HIT: 1.0}, best=Action.HIT)
        with pytest.raises(ValueError, match="every legal move"):
            fit([*lessons[:600], won], Rules(), seed=0, schedule=QUICK)

    @pytest.mark.parametrize("thing", [1.0, -1, "win", (HandQuery((10, 6), 10, full_shoe(8)), 1.0)])
    def test_anything_but_advice_is_refused(self, lessons, thing):
        with pytest.raises(TypeError, match="Advice"):
            fit([*lessons[:600], thing], Rules(), seed=0, schedule=QUICK)

    def test_values_that_are_not_numbers_are_refused(self, lessons):
        broken = replace(lessons[0], evs=dict.fromkeys(lessons[0].evs, float("nan")))
        with pytest.raises(ValueError, match="finite"):
            fit([*lessons[:600], broken], Rules(), seed=0, schedule=QUICK)


def test_too_little_to_learn_from_is_said_plainly(lessons):
    with pytest.raises(ValueError, match="more shoes"):
        fit(lessons[:20], Rules(), seed=0, schedule=QUICK)


def test_no_network_for_a_move_the_table_does_not_have():
    rules = Rules(max_split_hands=1)
    met = [a for seed in range(150) for a in play_shoe(seed, rules, ENGINE, 8)]
    model = fit(met, rules, seed=0, schedule=((1e-3, 30),))
    assert set(model.networks) == {Action.STAND, Action.HIT, Action.DOUBLE}


class TestTrainChallenger:
    @pytest.fixture(autouse=True)
    def quick(self, monkeypatch):
        monkeypatch.setattr(training, "SCHEDULE", ((1e-3, 60),))

    def train(self, folder, **kw):
        known = {"shoes": 160, "seed": 0, "workers": 1, "engine": ENGINE}
        return train_challenger(Rules(), folder, **{**known, **kw})

    def test_writes_a_model_that_can_be_used(self, tmp_path):
        path = self.train(tmp_path / "models")
        assert path == tmp_path / "models" / "challenger.npz"
        model = StrategyModel.load(path)
        assert model.rules == Rules()
        about = model.about
        assert (about["shoes"], about["seed"]) == (160, 0)
        assert 0 < about["same_move"] < 1
        assert about["ev_error"] > 0

    def test_the_numbers_it_reports_are_about_shoes_it_was_not_fitted_to(self, tmp_path, monkeypatch):
        given = {}
        for name in ("fit", "_compare"):
            monkeypatch.setattr(training, name, partial(self.note, given, name, getattr(training, name)))
        about = StrategyModel.load(self.train(tmp_path)).about
        fitted, tried = given["fit"], given["_compare"]
        assert (about["situations"], about["held_out_situations"]) == (len(fitted), len(tried))
        assert 50 < len(tried) < 0.25 * len(fitted)
        assert {a.query for a in fitted}.isdisjoint(a.query for a in tried)

    @staticmethod
    def note(given, name, function, *args, **kw):
        [given[name]] = [a for a in args if isinstance(a, list)]
        return function(*args, **kw)

    def test_the_number_of_workers_changes_nothing(self, tmp_path):
        one = StrategyModel.load(self.train(tmp_path / "one", workers=1))
        two = StrategyModel.load(self.train(tmp_path / "two", workers=2))
        for action, network in one.networks.items():
            for a, b in zip(network.weights, two.networks[action].weights, strict=True):
                assert np.array_equal(a, b)
        assert one.about == two.about

    @pytest.mark.parametrize(("seed", "shoes"), [(2_000_000, 160), (999_900, 160), (-1, 160)])
    def test_shoes_reserved_for_the_gate_are_never_trained_on(self, tmp_path, seed, shoes):
        with pytest.raises(ValueError, match="1,000,000"):
            self.train(tmp_path, seed=seed, shoes=shoes)
        assert not list(tmp_path.iterdir())
