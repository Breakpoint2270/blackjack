"""The simulator: its totals against a replay in plain Python, its statistics, and the two commands.

No test here says whether counting should win. That is what the simulation is there to find out.
"""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from blackjack_coach.engine import next_round_edge, simulate, suggest_bet
from blackjack_coach.engine.rounds import (
    cut_card,
    fresh_shoe,
    play_round,
    player_for,
    random_streams,
    shuffle,
    table_for,
    uniform,
)
from blackjack_coach.engine.simulate import (
    WAYS,
    Edges,
    Purse,
    Way,
    edge_at,
    limits_for,
    main,
    ratio,
    settle,
    share_of,
    simulate_counting,
    simulate_flat,
)
from blackjack_coach.engine.strategy import basic_strategy, count_tables
from blackjack_coach.interfaces import (
    BettingConfig,
    EdgeEstimate,
    Rules,
    SurrenderRule,
    full_shoe,
)

DEFAULT = Rules()
#: A small bankroll that is bet boldly: it doubles, it falls, and some of the time it is ruined.
BOLD = BettingConfig(
    bankroll=300, min_bet=10, max_bet=200, bet_step=5, kelly_fraction=1.0, max_bankroll_fraction=0.5
)


def without_time(result):
    return replace(result, seconds=0.0)


class Shoes:
    """Shuffled shoes in the order in which the simulator gets them."""

    def __init__(self, rules: Rules, rng: np.ndarray):
        self.rules, self.rng, self.shoe = rules, rng, fresh_shoe(rules)
        self.table, self.finals = table_for(rules), np.empty((4, 2), np.int64)
        self.at = self.cut = self.running = 0
        self.number = 0

    def next_round(self) -> bool:
        """Make sure that a round can be dealt. True if that takes a new shoe."""
        if self.at < self.cut:
            return False
        shuffle(self.shoe, 0, self.rng)
        self.cut = cut_card(len(self.shoe), self.rules.penetration, self.rng)
        self.luck = int(uniform(self.rng) * 2.0**53)
        self.at = self.running = 0
        self.number += 1
        return True

    def play(self, player, purse: float = np.inf) -> float:
        result, self.at, self.running = play_round(
            self.shoe, self.at, self.running, self.luck, self.table, player, purse, self.finals
        )
        return result


# -- Flat betting -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rules",
    [
        DEFAULT,
        Rules(max_split_hands=4),
        Rules(hit_soft_17=True, double_after_split=True, surrender=SurrenderRule.LATE),
        Rules(blackjack_payout=1.2, max_split_hands=1),
        Rules(dealer_peeks=False, double_after_split=True),
        Rules(decks=6, max_split_hands=4, resplit_aces=True, hit_split_aces=True, double_after_split=True),
    ],
    ids=["default", "four hands", "H17 DAS surrender", "6 to 5", "no peek", "six decks, liberal"],
)
def test_the_measured_edge_agrees_with_the_exact_one(rules):
    """4 million rounds leave an error of about 0.06 points, and the cut card effect is only 0.02. A correct
    simulator fails this for less than one seed in a thousand."""
    measured = simulate_flat(rules, 4_000_000, seed=12, workers=2)
    exact = next_round_edge(full_shoe(rules.decks), rules)
    assert abs(measured.ev.value - exact.edge) < 4 * measured.standard_error
    assert measured.sd == pytest.approx(exact.variance**0.5, rel=0.005)


def test_flat_totals_match_a_replay():
    rules = Rules(max_split_hands=4, double_after_split=True, penetration=0.6)
    shoes, player = Shoes(rules, random_streams(21, 1)[0]), player_for(basic_strategy(rules))
    per_shoe: list[list[float]] = []
    for _ in range(3_000):
        if shoes.next_round():
            per_shoe.append([])
        per_shoe[-1].append(shoes.play(player))
    results = np.concatenate(per_shoe)
    x, n = np.array([sum(shoe) for shoe in per_shoe]), np.array([len(shoe) for shoe in per_shoe])

    measured = simulate_flat(rules, 3_000, seed=21)
    assert (measured.rounds, measured.shoes, measured.seed) == (3_000, shoes.number, 21)
    assert measured.ev.value == pytest.approx(results.mean(), abs=1e-12)
    assert measured.sd == pytest.approx(results.std(), rel=1e-9)
    error = np.sqrt(((x - results.mean() * n) ** 2).sum()) / 3_000
    assert measured.standard_error == pytest.approx(error, rel=1e-9)
    assert measured.ev.high - measured.ev.value == pytest.approx(1.96 * error, rel=1e-4)
    assert measured.ev.value - measured.ev.low == pytest.approx(1.96 * error, rel=1e-4)


def test_flat_depends_on_the_seed_and_not_on_the_workers():
    first = without_time(simulate_flat(DEFAULT, 2_300_000, seed=5, workers=1))
    assert without_time(simulate_flat(DEFAULT, 2_300_000, seed=5, workers=2)) == first
    assert simulate_flat(DEFAULT, 2_300_000, seed=6, workers=2).ev != first.ev


def test_the_interval_covers_the_exact_edge_as_often_as_it_says():
    """On average 95% of the intervals hold the exact edge. With 200 runs the standard error of that is 1.5%."""
    exact = next_round_edge(full_shoe(8), DEFAULT).edge
    runs = [simulate_flat(DEFAULT, 20_000, seed=seed) for seed in range(200)]
    held = np.mean([run.ev.low < exact < run.ev.high for run in runs])
    assert 0.87 < held < 1.0


# -- One bankroll -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "profits", "expected"),
    [
        (100, [], Purse(100, 100, 0, 0)),
        (100, [10, 20, 30], Purse(160, 160, 0, 0)),
        (100, [-10, -20, 5], Purse(75, 100, 30, 0.3)),
        # 100, 150, 120, 80, 180, 90: down 70 from 150, then down 90 from 180.
        (100, [50, -30, -40, 100, -90], Purse(90, 180, 90, 0.5)),
        # 100, 40, 500, 400: the fall by 60 is the deepest share, the fall by 100 is the most money.
        (100, [-60, 460, -100], Purse(400, 500, 100, 0.6)),
        (100, [-50, -50], Purse(0, 100, 100, 1.0)),
    ],
)
def test_drawdown_worked_out_by_hand(start, profits, expected):
    purse = Purse(float(start), float(start), 0.0, 0.0)
    for profit in profits:
        purse = settle(purse, float(profit))
    assert purse == expected


def test_drawdown_is_the_largest_fall_from_an_earlier_to_a_later_point():
    luck = np.random.default_rng(8)
    for _ in range(50):
        path = np.concatenate([[1_000.0], 1_000 + luck.integers(-40, 41, 60).cumsum() * 5.0])
        path = path[: np.argmax(path <= 0)] if (path <= 0).any() else path
        purse = Purse(path[0], path[0], 0.0, 0.0)
        for profit in np.diff(path):
            purse = settle(purse, profit)
        falls = [(a - b, (a - b) / a) for n, a in enumerate(path) for b in path[n:]]
        assert purse.fall == max(money for money, _ in falls)
        assert purse.fall_share == pytest.approx(max(share for _, share in falls), abs=1e-12)


@pytest.fixture(scope="module")
def tables():
    return count_tables(DEFAULT)


@pytest.fixture(scope="module")
def follow(tables):
    """Follow one bankroll: ``follow(shoe, seed, way, betting, rounds)``."""
    edges = Edges(float(tables.counts[0]), tables.edge, tables.variance)
    counter, others = player_for(tables.strategy), player_for(basic_strategy(DEFAULT))

    def run(shoe: np.ndarray, seed: int, way: Way, betting: BettingConfig, rounds: int) -> tuple:
        return simulate._follow_bankroll(
            shoe, random_streams(seed, 1)[0], table_for(DEFAULT), counter, others, DEFAULT.penetration, edges,
            limits_for(betting), way, float(betting.bankroll), rounds,
        )  # fmt: skip

    return run


@pytest.mark.parametrize(
    ("bankroll", "rounds", "path"),
    [
        # A shoe of eights: the player splits, hits both sixteens and busts. Two bets of 10 lost every time.
        (100, 1_000, [100, 80, 60, 40, 20, 0]),
        # 15 does not pay for a split, so the pair is hit as sixteen. With 5 left the minimum is out of reach.
        (95, 1_000, [95, 75, 55, 35, 15, 5]),
        # Exactly the minimum is still enough for a bet.
        (30, 1_000, [30, 10, 0]),
        (100, 3, [100, 80, 60, 40]),
    ],
)
def test_ruin_worked_out_by_hand(follow, bankroll, rounds, path):
    betting = BettingConfig(bankroll=bankroll, max_bankroll_fraction=1.0)
    purse, dealt, played, staked, by_count = follow(np.full(416, 8), 1, WAYS["every round"], betting, rounds)
    assert purse == pytest.approx((path[-1], bankroll, bankroll - path[-1], 1 - path[-1] / bankroll))
    assert dealt == played == len(path) - 1
    assert staked == 10 * played
    assert by_count[:, 0].tolist() == [0] * 6 + [played] + [0] * 6
    assert by_count[6, 1] == (path[-1] - bankroll) / 10


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("betting", [BOLD, BettingConfig()], ids=["bold", "default"])
def test_a_bankroll_matches_a_replay_with_the_public_bet_advice(follow, tables, way, betting):
    """The same shoes in plain Python, with every stake from ``suggest_bet``, as the panel would show it."""
    counter, others = player_for(tables.strategy), player_for(basic_strategy(DEFAULT))
    sit_out_below, can_sit_out = WAYS[way]
    stopped_early = 0
    for seed in range(4):
        shoes = Shoes(DEFAULT, random_streams(seed, 1)[0])
        bankrolls, stakes, dealt = [float(betting.bankroll)], [], 0
        lines = np.zeros((13, 5))
        while dealt < 1_500 and bankrolls[-1] >= betting.min_bet:
            shoes.next_round()
            count = shoes.running * 52.0 / (416 - shoes.at)
            edge = EdgeEstimate(
                float(np.interp(count, tables.counts, tables.edge)),
                float(np.interp(count, tables.counts, tables.variance)),
                "hi-lo",
            )
            advice = suggest_bet(edge, replace(betting, bankroll=bankrolls[-1], can_sit_out=can_sit_out))
            dealt += 1
            if advice.sit_out or count < sit_out_below:
                shoes.play(others)
                continue
            result = shoes.play(counter, bankrolls[-1] / advice.stake)
            bankrolls.append(bankrolls[-1] + result * advice.stake)
            stakes.append(advice.stake)
            lines[int(np.clip(np.round(count), -6, 6)) + 6] += [1, result, result**2, advice.stake, edge.edge]
        stopped_early += dealt < 1_500

        purse, n_dealt, n_played, staked, by_count = follow(
            fresh_shoe(DEFAULT), seed, WAYS[way], betting, 1_500
        )
        assert (n_dealt, n_played, staked) == (dealt, len(stakes), sum(stakes))
        assert purse.bankroll == pytest.approx(bankrolls[-1], abs=1e-9)
        path = np.array(bankrolls)
        peaks = np.maximum.accumulate(path)
        assert purse.peak == pytest.approx(peaks.max(), abs=1e-9)
        assert purse.fall == pytest.approx((peaks - path).max(), abs=1e-9)
        assert purse.fall_share == pytest.approx((1 - path / peaks).max(), abs=1e-12)
        np.testing.assert_allclose(by_count, lines, atol=1e-9)
    if betting is BOLD and way != "only with an edge":
        assert stopped_early > 0, "this test should see a bankroll that is ruined"


def test_the_edge_between_two_counts_lies_on_a_straight_line(tables):
    edges = Edges(float(tables.counts[0]), tables.edge, tables.variance)
    for count in [-30.0, -12.0, -11.99, -0.5, 0.0, 0.3, 4.0, 11.5, 12.0, 99.0]:
        expected = [np.interp(count, tables.counts, values) for values in (tables.edge, tables.variance)]
        assert edge_at(edges, count) == pytest.approx(expected, abs=1e-15)


# -- Many bankrolls -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("betting", [BOLD, BettingConfig()], ids=["bold", "default"])
def test_a_summary_adds_up_its_bankrolls(tables, betting):
    paths, rounds = 40, 700
    fixed = (
        table_for(DEFAULT), player_for(tables.strategy), player_for(basic_strategy(DEFAULT)), 0.5,
        Edges(-12.0, tables.edge, tables.variance), limits_for(betting),
    )  # fmt: skip
    result = simulate_counting(DEFAULT, betting, paths, rounds, seed=31)
    assert [way.way for way in result.ways] == list(WAYS)
    for way in result.ways:
        runs = [
            simulate._follow_bankroll(
                fresh_shoe(DEFAULT), stream, *fixed, WAYS[way.way], float(betting.bankroll), rounds
            )
            for stream in random_streams(31, paths)
        ]
        final = np.array([run[0].bankroll for run in runs])
        dealt, played, staked = (np.array([run[k] for run in runs]) for k in (1, 2, 3))
        profit = final - betting.bankroll
        assert way.rounds == dealt.sum()
        assert way.played_share == played.sum() / dealt.sum()
        assert way.per_round.value == pytest.approx(profit.sum() / dealt.sum())
        if betting is BOLD and way.way == "only with an edge":
            assert played.sum() == 0, "300 is too little to bet 10 on any edge that comes up here"
        else:
            average_bet = staked.sum() / played.sum()
            assert way.average_bet == pytest.approx(average_bet)
            assert way.per_round_in_bets.value == pytest.approx(profit.sum() / dealt.sum() / average_bet)
            assert way.per_played_round.value == pytest.approx(profit.sum() / played.sum())
            assert way.per_played_round_in_bets.value == pytest.approx(profit.sum() / staked.sum())
        for field, of_purse in (("drawdown", "fall"), ("drawdown_share", "fall_share")):
            falls = sorted(getattr(run[0], of_purse) for run in runs)
            assert getattr(way, field) == pytest.approx(
                (np.median(falls), np.percentile(falls, 95), falls[-1])
            )
        assert way.final_bankroll == pytest.approx(np.percentile(final, [5, 50, 95]))
        assert way.ended_lower == np.mean(final < betting.bankroll)
        assert way.ruined == np.sum(final < betting.min_bet)
        assert way.risk_of_ruin == share_of(way.ruined, paths)
    assert (result.ways[0].ruined > 0) == (betting is BOLD)
    assert result.ways[0].played_share == 1
    assert sum(line.share for line in result.by_count) == pytest.approx(1)


def test_counting_depends_on_the_seed_and_not_on_the_workers():
    first = without_time(simulate_counting(DEFAULT, BOLD, 30, 500, seed=5, workers=1))
    assert without_time(simulate_counting(DEFAULT, BOLD, 30, 500, seed=5, workers=2)) == first
    assert simulate_counting(DEFAULT, BOLD, 30, 500, seed=6).ways != first.ways


def test_the_measured_result_at_each_count_agrees_with_the_edge_the_bets_are_based_on():
    """13 comparisons at 4.5 standard errors: a correct simulator fails this once in 11,000 seeds."""
    result = simulate_counting(DEFAULT, BettingConfig(), 300, 10_000, seed=14, workers=2)
    assert len(result.by_count) == 13
    for line in result.by_count:
        error = (line.result.high - line.result.low) / (2 * 1.96)
        assert abs(line.result.value - line.engine_edge) < 4.5 * error, line


def test_somebody_who_cannot_afford_any_edge_never_plays():
    """With 50 in hand and a minimum of 10, no edge is large enough. That must not divide by zero."""
    result = simulate_counting(DEFAULT, BettingConfig(bankroll=50), 5, 200, seed=1)
    way = result.ways[-1]
    assert (way.rounds, way.played_share, way.average_bet, way.ruined) == (1_000, 0, 0, 0)
    assert way.per_round.value == 0
    assert np.isnan(way.per_played_round.value)
    assert "never played" in simulate.counting_report(result)
    assert json.loads(simulate.as_json(result))["ways"][-1]["per_played_round"]["value"] is None


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"paths": 1}, "at least 2 bankrolls"),
        ({"rounds_per_path": 0}, "at least 2 bankrolls, 1 round"),
        ({"workers": 0}, "1 worker"),
        ({"betting": BettingConfig(bankroll=5)}, "does not cover the table minimum"),
    ],
)
def test_a_run_that_makes_no_sense_is_refused(change, says):
    settings = {"betting": BettingConfig(), "paths": 2, "rounds_per_path": 1, "seed": 1, "workers": 1}
    with pytest.raises(ValueError, match=says):
        simulate_counting(DEFAULT, **(settings | change))


# -- Statistics ---------------------------------------------------------------------------------------------


def test_a_simple_average_has_the_usual_interval():
    x = np.random.default_rng(1).normal(3, 2, 500)
    estimate = ratio([x], [np.ones(500)])
    error = stats.sem(x)
    assert estimate == pytest.approx((x.mean(), x.mean() - 1.96 * error, x.mean() + 1.96 * error), rel=1e-5)


def test_the_error_of_a_ratio_agrees_with_leaving_out_one_bankroll_at_a_time():
    luck = np.random.default_rng(2)
    dealt = luck.integers(500, 1_000, 400).astype(float)
    played = dealt * luck.uniform(0.1, 0.3, 400)
    staked = played * luck.gamma(4, 5, 400)
    profit = staked * 0.01 + luck.normal(0, 30, 400) * np.sqrt(played)
    estimate = ratio([profit, played], [dealt, staked])

    def value(keep: np.ndarray) -> float:
        return profit[keep].sum() * played[keep].sum() / (dealt[keep].sum() * staked[keep].sum())

    left_out = np.array([value(np.arange(400) != k) for k in range(400)])
    jackknife = np.sqrt(399 / 400 * ((left_out - left_out.mean()) ** 2).sum())
    assert estimate.value == pytest.approx(value(np.arange(400) >= 0))
    assert (estimate.high - estimate.low) / (2 * 1.96) == pytest.approx(jackknife, rel=0.02)


@pytest.mark.parametrize(("hits", "n"), [(0, 2_000), (1, 50), (10, 100), (100, 100)])
def test_the_interval_of_a_share_is_wilsons(hits, n):
    expected = stats.binomtest(hits, n).proportion_ci(method="wilson")
    assert share_of(hits, n) == pytest.approx((hits / n, expected.low, expected.high), abs=1e-6)


# -- The commands -------------------------------------------------------------------------------------------


def test_the_flat_command(capsys, tmp_path):
    main(
        [
            "flat",
            "--rounds",
            "50000",
            "--seed",
            "4",
            "--workers",
            "1",
            "--resplit",
            "4",
            "--json",
            str(tmp_path / "f"),
        ]
    )
    text = capsys.readouterr().out
    result = simulate_flat(Rules(max_split_hands=4), 50_000, seed=4)
    for part in (
        "50,000 rounds",
        "seed 4",
        "up to 4 hands",
        "95% confidence interval",
        f"{result.ev.value:+.4%}",
    ):
        assert part in text
    numbers = json.loads((tmp_path / "f").read_text())
    assert numbers["ev"] == result.ev._asdict()
    assert (numbers["rounds"], numbers["seed"], numbers["rules"]["max_split_hands"]) == (50_000, 4, 4)


def test_the_counting_command(capsys, tmp_path):
    main(["counting", "--paths", "20", "--rounds-per-path", "300", "--seed", "4", "--workers", "1", "--json", str(tmp_path / "c")])  # fmt: skip
    text = capsys.readouterr().out
    result = simulate_counting(DEFAULT, BettingConfig(), 20, 300, seed=4)
    for part in (
        "20 bankrolls x 300 rounds = 6,000 rounds", "seed 4", "Max drawdown", "worst", "Risk of ruin within 300 rounds",
        "Average bet", "Share of rounds played", *WAYS, *(f"{way.per_round.value:+.4f}" for way in result.ways),
    ):  # fmt: skip
        assert part in text
    numbers = json.loads((tmp_path / "c").read_text())
    assert [way["per_round"] for way in numbers["ways"]] == [way.per_round._asdict() for way in result.ways]
    assert numbers["betting"]["bankroll"] == 10_000
    assert len(numbers["by_count"]) == len(result.by_count)


def test_wrong_rules_are_explained(capsys):
    with pytest.raises(SystemExit):
        main(["flat", "--decks", "9"])
    assert "decks must be 1 to 8" in capsys.readouterr().err
