"""The checks have to be able to fail. Otherwise a PASS would mean nothing."""

import json

import numpy as np
import pytest

from blackjack_coach.engine.simulate import Estimate, FlatResult
from blackjack_coach.interfaces import Action, Rules
from blackjack_coach.verify import ev_check, house_edge
from blackjack_coach.verify.ev_check import CASES, Comparison, compare, judge
from blackjack_coach.verify.montecarlo import McEstimate


def results(zs, moves_per_hand=1):
    """One comparison for each wanted distance from the simulation, in standard errors."""
    return [
        Comparison(1 + n // moves_per_hand, Action.HIT, 0.001 * z, McEstimate(0.0, 0.001, 1_000_000))
        for n, z in enumerate(zs)
    ]


# -- Engine against Monte Carlo --


def test_the_hands_are_many_and_varied():
    keys = {(c.cards, c.up, c.dealt, c.out, c.rules, c.from_split) for c in CASES}
    assert len(keys) == len(CASES) >= 30
    assert len({c.cards for c in CASES if c.rules == Rules()}) >= 20
    assert len({c.up for c in CASES}) >= 9
    for number, case in enumerate(CASES, start=1):
        assert min(case.query(number).unseen) >= 0
        assert case.query(number) == case.query(number)


def test_a_right_engine_passes():
    zs = np.random.default_rng(1).normal(size=140)
    verdict = judge(results(zs, moves_per_hand=3))
    assert verdict.passed
    assert verdict.outside == int((abs(zs) > 1.959964).sum())


def test_one_clearly_wrong_value_fails():
    verdict = judge(results([0.5] * 100 + [4.5]))
    assert verdict.hands_inside == 100
    assert not verdict.passed


def test_many_slightly_wrong_values_fail():
    # Each of them could be chance, twenty of them together cannot.
    verdict = judge(results([0.5] * 80 + [2.2] * 20))
    assert verdict.largest_z < verdict.limit_z
    assert not verdict.passed


def test_fewer_than_twenty_hands_inside_fail():
    assert not judge(results([0.0] * 19)).passed
    assert judge(results([0.0] * 20)).passed
    # A hand counts only if all its moves are inside.
    assert judge(results([0.0, 0.0, 2.0] + [0.0] * 3, moves_per_hand=3)).hands_inside == 1


def test_a_sure_result_has_to_agree_exactly():
    sure = McEstimate(1.5, 0.0, 1000)
    good = [Comparison(99, Action.STAND, 1.5, sure)]
    bad = [Comparison(99, Action.STAND, 1.49, sure)]
    assert judge(results([0.0] * 20) + good).passed
    assert not judge(results([0.0] * 20) + bad).passed


def test_an_engine_that_is_off_by_a_hundredth_is_caught(monkeypatch):
    from dataclasses import replace

    real = ev_check.engine.advise

    def wrong(q, rules):
        advice = real(q, rules)
        return replace(advice, evs={move: ev + 0.01 for move, ev in advice.evs.items()})

    monkeypatch.setattr(ev_check.engine, "advise", wrong)
    found = compare(1, CASES[0], rounds=400_000, seed=3, workers=2)
    assert max(abs(c.z) for c in found) > 5


def test_the_command_reports_and_writes_the_verdict(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ev_check, "CASES", CASES[:2])
    code = ev_check.main(["--rounds", "20000", "--workers", "2", "--json", str(tmp_path / "ev.json")])
    printed = capsys.readouterr().out
    assert code == 1  # two hands are not twenty
    assert "FAIL" in printed
    assert printed.count("95% interval") >= 6
    assert json.loads((tmp_path / "ev.json").read_text())["passed"] is False


# -- House edge --


@pytest.mark.parametrize(
    ("simulated", "passed"),
    [((-0.0060, -0.0061), True), ((-0.0060, -0.0072), False), ((-0.0046, -0.006), False)],
)
def test_house_edge_within_a_tenth_of_a_point(monkeypatch, capsys, tmp_path, simulated, passed):
    values = iter(simulated)

    def simulate(rules, rounds, seed, workers):
        ev = next(values)
        return FlatResult(rules, seed, rounds, 10, Estimate(ev, ev - 1e-4, ev + 1e-4), 5e-5, 1.14, 1.0)

    monkeypatch.setattr(house_edge, "simulate_flat", simulate)
    code = house_edge.main(["--json", str(tmp_path / "edge.json")])
    printed = capsys.readouterr().out
    assert (code == 0) is passed
    assert ("PASS" if passed else "FAIL") in printed
    assert "wizardofodds.com" in printed and "lasvegasadvisor.com" in printed
    assert json.loads((tmp_path / "edge.json").read_text())["passed"] is passed


def test_the_published_rules_are_the_users_rules():
    for published in house_edge.PUBLISHED:
        rules = published.rules
        assert (rules.decks, rules.hit_soft_17, rules.blackjack_payout) == (8, False, 1.5)
        assert not rules.double_after_split
        assert rules.surrender == "none"
    assert house_edge.PUBLISHED[1].rules == Rules()
