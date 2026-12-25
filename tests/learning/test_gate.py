"""The gate decides whether the challenger may give advice. So the gate itself is tested hardest.

It has to say yes to a better player, no to a worse one, and no to luck.
"""

import json
import logging
import math
import random
from dataclasses import dataclass, replace

import numpy as np
import pytest

from blackjack_coach.interfaces import Action, Rules, StrategyEngine, legal_actions
from blackjack_coach.learning import gate
from blackjack_coach.learning.gate import (
    MIN_SHOES,
    GateReport,
    compare_shoe,
    decide,
    evaluate_challenger,
    interval,
    judge,
    load_advisor,
    weigh,
)
from blackjack_coach.learning.situations import GATE_SEEDS
from blackjack_coach.verify.montecarlo import McEstimate, estimate_ev

from .standins import AlwaysStands, DiffersOnNearTies, PlaysAtRandom, ToyEngine
from .test_strategy_model import query, untrained

ENGINE = ToyEngine()
RULES = Rules()
FIRST = GATE_SEEDS.start


def run_gate(challenger, engine=ENGINE, *, shoes=MIN_SHOES, **kw):
    """The real thing, only with fewer rounds per shoe and fewer hands per valuation."""
    known = {"rules": Rules(), "seed": FIRST, "rounds": 2, "samples": 2_000}
    return judge(challenger, engine, shoes=shoes, **{**known, **kw})


# -- Stand-ins for the valuation. Like the real one, they return a mean and its standard error. --


def like_the_toy_engine(q, rules, action, policy, n, seed):
    """The toy engine's EV plus the noise that ``n`` real hands would have."""
    sem = 1.0 / math.sqrt(n)
    return McEstimate(ENGINE.advise(q, rules).evs[action] + random.Random(seed).gauss(0, sem), sem, n)


@dataclass(frozen=True)
class EverythingIsWorthTheSame:
    """No move is better than any other, so whatever differs is noise. A new table for every ``luck``."""

    luck: int

    def __call__(self, q, rules, action, policy, n, seed):
        sem = 1.0 / math.sqrt(n)
        return McEstimate(random.Random(seed * 100_003 + self.luck).gauss(0, sem), sem, n)


class TestTheVerdict:
    def test_a_copy_of_the_engine_has_nothing_to_offer(self):
        got = run_gate(ToyEngine())
        assert got.decisions > 2_000
        assert (got.disagreements, got.gain, got.ci_low, got.ci_high) == (0, 0.0, 0.0, 0.0)
        assert not got.promoted
        assert "same move" in got.reason

    def test_a_better_player_gets_through(self):
        """A gate that can only say no is not a gate. The engine to beat here always stands."""
        got = run_gate(ToyEngine(), AlwaysStands())
        assert got.promoted
        assert 0 < got.ci_low < got.gain < got.ci_high
        assert got.disagreements > 1_000
        # Always standing costs about 0.15 bets per first decision, so this is no close call.
        assert got.gain > 0.05

    def test_a_player_who_guesses_does_not(self):
        got = run_gate(PlaysAtRandom(), value=like_the_toy_engine)
        assert not got.promoted
        assert got.ci_high < 0
        assert got.gain < -0.1

    def test_the_mirror_image_loses_what_the_better_player_gains(self):
        assert run_gate(AlwaysStands(), value=like_the_toy_engine).ci_high < 0

    def test_too_few_shoes_are_no_proof_however_good_it_looks(self):
        got = run_gate(ToyEngine(), AlwaysStands(), shoes=MIN_SHOES - 1)
        assert got.ci_low > 0
        assert not got.promoted
        assert f"{MIN_SHOES:,}" in got.reason

    def test_the_numbers_of_the_engine_itself_do_not_count(self):
        """An engine that praises its own bad moves must not talk the gate out of a better player."""
        got = run_gate(ToyEngine(), PraisesItself())
        assert got.promoted

    def test_near_ties_do_not_pass_with_the_real_monte_carlo(self):
        got = run_gate(DiffersOnNearTies(within=0.004), rounds=8, samples=20_000)
        assert got.disagreements > 20
        assert not got.promoted

    def test_an_illegal_move_is_not_worth_a_verdict(self):
        with pytest.raises(ValueError, match="not allowed"):
            run_gate(AlwaysSplits(), shoes=5)


@dataclass(frozen=True)
class PraisesItself(ToyEngine):
    """Always stands, and claims that this is worth a fortune."""

    def advise(self, q, rules):
        honest = super().advise(q, rules)
        return replace(honest, best=Action.STAND, evs={**honest.evs, Action.STAND: 1.0})


@dataclass(frozen=True)
class AlwaysSplits(ToyEngine):
    def advise(self, q, rules):
        return replace(super().advise(q, rules), best=Action.SPLIT)


@pytest.fixture(scope="module")
def near_ties():
    """Where a player who swaps nearly equal moves differs from the engine, in a gate of full size."""
    return [
        compare_shoe(seed, DiffersOnNearTies(within=0.004), ENGINE, Rules(), rounds=8)
        for seed in range(FIRST, FIRST + MIN_SHOES)
    ]


class TestLuck:
    def promoted(self, shoes, value):
        weighed = [weigh(shoe, ENGINE, RULES, value=value, samples=100_000) for shoe in shoes]
        return decide(weighed).promoted

    def test_noise_alone_passes_in_at_most_one_of_forty_tries(self, near_ties):
        """The worst case: the moves are worth exactly the same, so every apparent gain is luck."""
        differences = sum(len(shoe.differences) for shoe in near_ties)
        assert differences > 40
        tries = 1_000
        passed = sum(self.promoted(near_ties, EverythingIsWorthTheSame(luck)) for luck in range(tries))
        # 2.5% is what a 95% interval allows on one side; three standard errors on top for the counting.
        assert passed / tries < 0.025 + 3 * math.sqrt(0.025 * 0.975 / tries)
        assert passed > 0  # otherwise this test would not be testing the interval

    @pytest.mark.parametrize("differing", [1, 3, 6])
    def test_nor_do_a_handful_of_lucky_differences(self, near_ties, differing):
        kept, few = 0, []
        for shoe in near_ties:
            take = shoe.differences[: differing - kept]
            kept += len(take)
            few.append(replace(shoe, differences=take))
        assert kept == differing
        tries = 400
        passed = sum(self.promoted(few, EverythingIsWorthTheSame(luck)) for luck in range(tries))
        assert passed / tries < 0.025 + 3 * math.sqrt(0.025 * 0.975 / tries)


class TestInterval:
    def test_by_hand(self):
        """Two shoes of 10 decisions, gaining 1 and 3 bets: 0.2 per decision, shoes 1 bet off either way."""
        mean, low, high = interval(np.array([10, 10]), np.array([1.0, 3.0]), np.array([0.0, 0.0]))
        # Variance of the mean: 2/(2-1) · (1² + 1²) / 20² = 0.01, so the standard error is 0.1.
        assert (mean, low, high) == pytest.approx((0.2, 0.2 - 0.1959964, 0.2 + 0.1959964))

    def test_a_shoe_is_one_observation_however_many_decisions_it_has(self):
        """Ten copies of the same decision in a shoe are no more proof than one."""
        gains = np.array([0.1, -0.05, 0.2, 0.0] * 50)
        once = interval(np.full(200, 1), gains, np.zeros(200))
        tenfold = interval(np.full(200, 10), 10 * gains, np.zeros(200))
        assert tenfold == pytest.approx(once)

    def test_it_covers_the_truth_19_times_out_of_20_when_shoes_have_good_and_bad_days(self):
        rng = np.random.default_rng(5)
        truth, covered, runs, shoes = 0.02, 0, 2_000, 400
        for _ in range(runs):
            decisions = rng.integers(1, 15, shoes)
            mood = rng.normal(0, 0.1, shoes)  # shared by all decisions of a shoe
            gains = decisions * (truth + mood) + np.sqrt(decisions) * rng.normal(0, 0.1, shoes)
            _, low, high = interval(decisions, gains, np.zeros(shoes))
            covered += low <= truth <= high
        assert covered / runs == pytest.approx(0.95, abs=0.015)

    def test_it_is_never_narrower_than_the_noise_of_the_valuation(self):
        """Two differences that happen to look alike must not pass for a precise measurement."""
        decisions, gains, noise = np.full(1_000, 9), np.zeros(1_000), np.zeros(1_000)
        gains[:2], noise[:2] = 0.001, 0.01**2
        mean, low, high = interval(decisions, gains, noise)
        assert high - mean == pytest.approx(1.959964 * math.sqrt(2 * 0.01**2) / 9_000)
        assert low < 0

    def test_one_shoe_proves_nothing(self):
        _, low, high = interval(np.array([10]), np.array([5.0]), np.array([0.0]))
        assert (low, high) == (-math.inf, math.inf)


class TestValuation:
    def test_both_moves_are_played_on_the_same_way_with_seeds_of_their_own(self):
        asked = []

        def value(q, rules, action, policy, n, seed):
            follow_up = [policy(replace(q, cards=(10, x))) for x in (2, 6, 9)]
            asked.append((q, action, follow_up, n, seed))
            return McEstimate(0.0, 0.01, n)

        report = run_gate(DiffersOnNearTies(within=0.01), shoes=300, value=value, samples=1_234)
        assert len(asked) == 2 * report.disagreements > 10
        for (q, mine, plan, n, _), (p, theirs, other_plan, m, _) in zip(asked[::2], asked[1::2], strict=True):
            assert q == p
            assert mine != theirs
            assert (
                plan
                == other_plan
                == [ENGINE.advise(replace(q, cards=(10, x)), Rules()).best for x in (2, 6, 9)]
            )
            assert n == m == 1_234
        assert len({seed for *_, seed in asked}) == len(asked)

    def test_a_gain_is_the_challengers_move_minus_the_engines(self):
        shoe = next(
            s
            for s in (
                compare_shoe(n, ToyEngine(), AlwaysStands(), Rules(), rounds=8)
                for n in range(FIRST, FIRST + 50)
            )
            if s.differences
        )
        weighed = weigh(shoe, AlwaysStands(), Rules(), value=like_the_toy_engine, samples=10**8)
        for found in weighed.differences:
            evs = ENGINE.advise(found.query, Rules()).evs
            assert found.engine_move is Action.STAND
            assert found.gain == pytest.approx(evs[found.challenger_move] - evs[Action.STAND], abs=0.001)
            assert found.noise == pytest.approx(math.sqrt(2) * 1e-4)

    def test_a_few_hands_are_no_valuation(self):
        """The gate never judges by single results either."""
        with pytest.raises(ValueError, match="1,000"):
            run_gate(ToyEngine(), AlwaysStands(), samples=999)


class TestRepeatability:
    def test_same_shoes_same_verdict_whatever_the_number_of_workers(self):
        one = run_gate(DiffersOnNearTies(within=0.02), shoes=120, workers=1)
        two = run_gate(DiffersOnNearTies(within=0.02), shoes=120, workers=2)
        assert one.disagreements > 10
        assert one == two

    @pytest.mark.parametrize("seed", [0, 999_999, FIRST - 1])
    def test_training_shoes_are_refused(self, seed):
        with pytest.raises(ValueError, match="2,000,000"):
            run_gate(ToyEngine(), seed=seed)


class TestTheStoredVerdict:
    """An approval holds for one model file and one set of rules, and for nothing else."""

    @pytest.fixture
    def folder(self, tmp_path, monkeypatch):
        """An approved challenger. (The engine it has beaten always stands.)"""
        monkeypatch.setattr(gate, "ROUNDS_PER_SHOE", 1)
        monkeypatch.setattr(gate, "SAMPLES", 1_000)
        untrained().save(tmp_path / "challenger.npz")
        report = evaluate_challenger(
            tmp_path, Rules(), shoes=MIN_SHOES, engine=AlwaysStands(), value=hitting_is_good
        )
        assert report.promoted
        return tmp_path

    def test_an_approved_challenger_gives_advice(self, folder):
        advisor = load_advisor(folder, Rules(), engine=ENGINE)
        assert isinstance(advisor, StrategyEngine)
        got = advisor.advise(query((10, 6), 10), Rules())
        assert got.source == "challenger"
        assert set(got.evs) == set(legal_actions(got.query, Rules()))

    def test_a_rejected_one_does_not(self, folder):
        report = evaluate_challenger(
            folder, Rules(), shoes=MIN_SHOES, engine=AlwaysStands(), value=hitting_is_bad
        )
        assert not report.promoted
        assert load_advisor(folder, Rules()) is None

    def test_a_changed_model_has_to_prove_itself_again(self, folder):
        untrained(seed=1).save(folder / "challenger.npz")
        assert load_advisor(folder, Rules()) is None

    def test_one_changed_byte_is_a_changed_model(self, folder):
        path = folder / "challenger.npz"
        path.write_bytes(path.read_bytes() + b"\0")
        assert load_advisor(folder, Rules()) is None

    @pytest.mark.parametrize(
        "change", [{"hit_soft_17": True}, {"decks": 6}, {"penetration": 0.75}, {"blackjack_payout": 1.2}]
    )
    def test_other_rules_are_another_game(self, folder, change):
        assert load_advisor(folder, Rules(**change)) is None

    def test_no_verdict_no_challenger(self, folder):
        gate.verdict_file(folder).unlink()
        assert load_advisor(folder, Rules()) is None

    def test_nothing_there_at_all(self, tmp_path):
        assert load_advisor(tmp_path, Rules()) is None
        assert load_advisor(tmp_path / "missing", Rules()) is None

    @pytest.mark.parametrize(
        "content", ["", "{", "[]", "{}", '{"format": 1}', '{"format": 1, "report": {"promoted": true}}']
    )
    def test_a_damaged_verdict_is_no_verdict(self, folder, content, caplog):
        gate.verdict_file(folder).write_text(content)
        with caplog.at_level(logging.WARNING):
            assert load_advisor(folder, Rules()) is None
        assert "verdict" in caplog.text

    @pytest.mark.parametrize(
        "change",
        [
            {"promoted": "false"},
            {"promoted": "true"},
            {"promoted": 1},
            {"promoted": None},
            {"shoes": MIN_SHOES - 1},
            {"shoes": "many"},
            {"gain": -0.31, "ci_low": -0.33, "ci_high": -0.29},
            {"ci_low": -0.01},
            {"ci_low": 0.0},
            {"ci_low": math.nan},
            {"ci_low": None},
            {"ci_low": "0.1"},
            {"ci_high": math.inf},
            {"gain": -1.0},
            {"gain": math.nan},
        ],
    )
    def test_a_verdict_that_contradicts_itself_is_no_approval(self, folder, change, caplog):
        verdict = json.loads(gate.verdict_file(folder).read_text())
        verdict["report"].update(change)
        gate.verdict_file(folder).write_text(json.dumps(verdict))
        with caplog.at_level(logging.WARNING):
            assert load_advisor(folder, Rules(), engine=ENGINE) is None
        assert "contradicts itself" in caplog.text

    def test_a_verdict_cannot_be_moved_to_a_broken_model(self, folder, caplog):
        path = folder / "challenger.npz"
        path.write_bytes(b"rubbish")
        verdict = json.loads(gate.verdict_file(folder).read_text())
        verdict["model"] = gate.fingerprint(b"rubbish")
        gate.verdict_file(folder).write_text(json.dumps(verdict))
        assert load_advisor(folder, Rules()) is None
        assert "challenger.npz" in caplog.text

    def test_the_report_can_be_read_again(self, folder):
        report = gate.stored_report(folder, Rules())
        assert isinstance(report, GateReport)
        assert (report.promoted, report.shoes) == (True, MIN_SHOES)
        assert gate.stored_report(folder, Rules(decks=6)) is None

    def test_a_model_for_other_rules_is_not_evaluated(self, folder):
        with pytest.raises(ValueError, match="other rules"):
            evaluate_challenger(folder, Rules(decks=6))

    def test_without_a_model_there_is_nothing_to_evaluate(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            evaluate_challenger(tmp_path, Rules())


def hitting_is_good(q, rules, action, policy, n, seed):
    return McEstimate(0.0 if action is Action.STAND else 0.5, 0.01, n)


def hitting_is_bad(q, rules, action, policy, n, seed):
    return McEstimate(0.0 if action is Action.STAND else -0.5, 0.01, n)


def test_the_valuation_is_the_independent_monte_carlo():
    """Unless told otherwise, the gate must not use the engine's own numbers."""
    assert gate.judge.__kwdefaults__["value"] is estimate_ev
    assert gate.evaluate_challenger.__kwdefaults__["value"] is estimate_ev
