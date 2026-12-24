"""The challenger as a source of advice: complete, legal, and never outside what it was trained for."""

import json
import pickle
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from sklearn.neural_network import MLPRegressor

from blackjack_coach.interfaces import (
    Action,
    HandQuery,
    Rules,
    StrategyEngine,
    SurrenderRule,
    full_shoe,
    legal_actions,
    remove_cards,
)
from blackjack_coach.learning.situations import play_shoe
from blackjack_coach.learning.strategy_model import (
    LEARNT,
    WIDTH,
    Challenger,
    Network,
    StrategyModel,
    encode,
)

from .standins import ToyEngine

S, H, D, P = Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT
ENGINE = ToyEngine()


def query(cards, up, *gone, decks=8, **kw):
    return HandQuery(tuple(cards), up, remove_cards(full_shoe(decks), (*cards, up, *gone)), **kw)


def untrained(rules=None, *, fewest_unseen=0, seed=0):
    """Random numbers for weights: advice from this has to be formally right even if it is bad."""
    rng = np.random.default_rng(seed)

    def network():
        shapes = [(WIDTH, 5), (5, 4), (4, 1)]
        return Network([rng.normal(0, 0.3, s) for s in shapes], [rng.normal(0, 0.3, s[1]) for s in shapes])

    return StrategyModel(rules or Rules(), {a: network() for a in LEARNT}, fewest_unseen, {"shoes": 5})


class TestEncoding:
    HALF = tuple(n // 2 for n in full_shoe(8))  # the same mix as a full shoe, half as many cards
    BASE = HandQuery((9, 7), 10, HALF, from_split=True, hands_in_play=2)

    def test_the_order_of_the_cards_does_not_matter(self):
        one, two = (replace(self.BASE, cards=cards) for cards in ((2, 10, 4), (10, 4, 2)))
        assert np.array_equal(encode(one, 8), encode(two, 8))

    @pytest.mark.parametrize(
        "change",
        [
            {"dealer_up": 9},
            {"cards": (9, 6)},
            {"cards": (1, 5)},  # soft 16 instead of hard 16
            {"cards": (8, 8)},  # a pair with the same total
            {"unseen": (16, 16, 16, 15, 16, 16, 16, 17, 16, 64)},  # an 8 in place of a 4
            {"unseen": full_shoe(8)},  # the same mix, earlier in the shoe
            {"from_split": False},
            {"hands_in_play": 3},
        ],
        ids=lambda change: next(iter(change)),
    )
    def test_everything_that_matters_can_be_told_apart(self, change):
        """Only one thing is different each time, so nothing else can give it away."""
        assert not np.array_equal(encode(self.BASE, 8), encode(replace(self.BASE, **change), 8))

    def test_numbers_stay_in_a_range_a_network_can_handle(self):
        for decks in (1, 2, 8):
            rules = Rules(decks=decks, penetration=0.8)
            for shoe in range(40):
                for advice in play_shoe(shoe, rules, ENGINE, 8):
                    assert np.abs(encode(advice.query, decks)).max() < 10


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_a_network_computes_what_scikit_learn_computes():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(300, 7)), rng.normal(size=300)
    fitted = MLPRegressor(hidden_layer_sizes=(6, 5), activation="tanh", solver="lbfgs", max_iter=30).fit(x, y)
    mine = Network(fitted.coefs_, fitted.intercepts_)
    assert [mine(row) for row in x] == pytest.approx(fitted.predict(x), abs=1e-6)


class TestAdvice:
    def test_it_is_a_strategy_engine(self):
        assert isinstance(Challenger(untrained(), ENGINE), StrategyEngine)

    @pytest.mark.parametrize(
        "rules",
        [
            Rules(),
            Rules(double_after_split=True, max_split_hands=4, surrender=SurrenderRule.LATE),
            Rules(decks=2, resplit_aces=True, max_split_hands=3, dealer_peeks=False, double_rule="10-11"),
        ],
    )
    def test_advice_is_complete_and_legal_whatever_the_weights(self, rules):
        for seed in range(3):
            challenger = Challenger(untrained(rules, seed=seed), ENGINE)
            for facts in (a for shoe in range(30) for a in play_shoe(shoe, rules, ENGINE, 8)):
                got = challenger.advise(facts.query, rules)
                assert set(got.evs) == set(legal_actions(facts.query, rules))
                assert got.best == max(got.evs, key=got.evs.get)
                assert all(isinstance(ev, float) for ev in got.evs.values())
                assert got.source == "challenger"
                # Odds are arithmetic, not opinion.
                same = replace(got, evs=facts.evs, best=facts.best, source=facts.source, compute_ms=0.0)
                assert same == replace(facts, compute_ms=0.0)

    def test_the_evs_are_the_models_own(self):
        q = query((8, 8), 6)
        assert Challenger(untrained(), ENGINE).advise(q, Rules()).evs != ENGINE.advise(q, Rules()).evs

    def test_never_a_double_after_a_split_where_the_table_forbids_it(self):
        model = untrained()
        eager = replace(
            model, networks={**model.networks, D: Network([np.zeros((WIDTH, 1))], [np.array([9.0])])}
        )
        q = query((6, 5), 6, from_split=True, hands_in_play=2)
        assert Challenger(eager, ENGINE).advise(query((6, 5), 6), Rules()).best is D
        got = Challenger(eager, ENGINE).advise(q, Rules())
        assert D not in got.evs
        assert got.best is not D

    def test_giving_up_costs_exactly_half_a_bet(self):
        rules = Rules(surrender=SurrenderRule.LATE)
        got = Challenger(untrained(rules), ENGINE).advise(query((10, 6), 10), rules)
        assert got.evs[Action.SURRENDER] == -0.5

    def test_without_a_choice_the_ev_is_a_fact(self):
        got = Challenger(untrained(), ENGINE).advise(query((1, 10), 6), Rules())
        assert (got.best, dict(got.evs), got.source) == (S, {S: 1.5}, "challenger")

    def test_the_maths_engine_answers_for_a_table_with_other_rules(self):
        other = Rules(hit_soft_17=True)
        q = query((10, 6), 10)
        assert Challenger(untrained(), ENGINE).advise(q, other) == ENGINE.advise(q, other)

    def test_the_maths_engine_answers_deeper_in_the_shoe_than_the_training_went(self):
        challenger = Challenger(untrained(fewest_unseen=400), ENGINE)
        assert challenger.advise(query((10, 6), 10), Rules()).source == "challenger"
        deep = query((10, 6), 10, *[9] * 14)
        assert sum(deep.unseen) == 399
        assert challenger.advise(deep, Rules()) == ENGINE.advise(deep, Rules())

    def test_the_maths_engine_answers_where_a_move_has_no_network(self):
        model = untrained()
        no_splits = replace(model, networks={a: net for a, net in model.networks.items() if a is not P})
        challenger = Challenger(no_splits, ENGINE)
        assert challenger.advise(query((10, 6), 10), Rules()).source == "challenger"
        assert challenger.advise(query((8, 8), 10), Rules()) == ENGINE.advise(query((8, 8), 10), Rules())

    def test_the_edge_on_the_next_round_comes_from_the_engine(self):
        shoe = full_shoe(8)
        edge = Challenger(untrained(), ENGINE).next_round_edge(shoe, Rules())
        assert edge == ENGINE.next_round_edge(shoe, Rules())

    def test_it_can_be_sent_to_a_worker_process(self):
        challenger = Challenger(untrained(), ENGINE)
        q = query((10, 6), 10)
        copy = pickle.loads(pickle.dumps(challenger))
        assert copy.advise(q, Rules()).evs == challenger.advise(q, Rules()).evs


class TestFile:
    def test_round_trip(self, tmp_path):
        rules = Rules(decks=6, surrender=SurrenderRule.LATE, max_split_hands=4)
        model = untrained(rules, fewest_unseen=150)
        model.save(tmp_path / "challenger.npz")
        back = StrategyModel.load(tmp_path / "challenger.npz")
        assert (back.rules, back.fewest_unseen, back.about) == (rules, 150, {"shoes": 5})
        for q in (query((8, 8), 6, decks=6), query((10, 3, 2), 9, decks=6)):
            assert back.evs(q) == model.evs(q)
        assert [p.name for p in tmp_path.iterdir()] == ["challenger.npz"]

    def test_a_full_disk_leaves_the_old_model(self, tmp_path, monkeypatch):
        path = tmp_path / "challenger.npz"
        untrained(seed=1).save(path)
        before = path.read_bytes()

        def savez(file, **arrays):
            file.write(b"the first few bytes")
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(np, "savez", savez)
        with pytest.raises(OSError, match="No space"):
            untrained(seed=2).save(path)
        assert path.read_bytes() == before

    def test_there_is_no_code_in_the_file(self, tmp_path):
        """A pickle could run anything when it is opened. Plain numbers and text cannot."""
        untrained().save(tmp_path / "challenger.npz")
        with np.load(tmp_path / "challenger.npz", allow_pickle=False) as arrays:
            assert all(arrays[name].dtype.kind in "fiU" for name in arrays.files)

    @pytest.mark.parametrize("damage", ["empty", "text", "half", "other arrays", "wrong shape", "not finite"])
    def test_a_file_that_is_no_model_is_refused(self, tmp_path, damage):
        path = tmp_path / "challenger.npz"
        untrained().save(path)
        if damage == "empty":
            path.write_bytes(b"")
        elif damage == "text":
            path.write_text("hello")
        elif damage == "half":
            path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
        elif damage == "other arrays":
            np.savez(path, x=np.zeros(3))
        else:
            with np.load(path) as arrays:
                changed = dict(arrays)
            name = "hit_weights_0"
            changed[name] = changed[name][1:] if damage == "wrong shape" else changed[name] * np.nan
            np.savez(path, **changed)
        with pytest.raises(ValueError, match=r"challenger\.npz"):
            StrategyModel.load(path)

    def test_a_missing_file_is_reported_as_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            StrategyModel.load(tmp_path / "challenger.npz")

    def test_the_file_is_self_describing(self, tmp_path):
        untrained().save(tmp_path / "challenger.npz")
        with zipfile.ZipFile(tmp_path / "challenger.npz") as z:
            assert "about.npy" in z.namelist()
        with np.load(tmp_path / "challenger.npz") as arrays:
            about = json.loads(str(arrays["about"]))
        assert about["rules"]["decks"] == 8
