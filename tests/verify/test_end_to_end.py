"""The end-to-end check: that it passes with the app as it is, and that it would notice if anything were wrong."""

import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace

import pytest

from blackjack_coach.interfaces import Action, HandQuery, Rules, full_shoe
from blackjack_coach.verify import end_to_end
from blackjack_coach.verify.judge import Files, Painted, in_any_order, judge, moments, read_files
from blackjack_coach.vision.mock import game as g


@pytest.fixture(scope="module")
def session(qapp_cls, tmp_path_factory):
    """Two short shoes typed into the real app: what happened, what was painted and what is on file."""
    app = qapp_cls.instance() or qapp_cls([])
    app.setQuitOnLastWindowClosed(False)
    rules = Rules(decks=2)
    with end_to_end.running_app(rules) as (coach, witness, home):
        end_to_end.wait_until(lambda: witness.painted, "the panel")
        typist = end_to_end.Typist(coach, witness, 4, pause=0.0)
        typist.play(g.Game(rules, g.HouseStyle(), seats=1, seed=4, shoes=2, penetration_jitter=0.0))
        end_to_end.rest(0.3)
        witness.stop()
        coach.close()
        files = read_files(home)
    assert typist.slips > 0
    return typist.facts, witness.painted, files, coach.config


def failed(facts: Sequence[dict], painted: Sequence[Painted], files: Files, config) -> set[str]:
    checks = judge(moments(facts, config.rules.decks), painted, files, config, typed=True)
    for check in checks:
        print(check)
    return {c.name for c in checks if not c.passed}


def test_a_real_session_passes(session):
    facts, *_ = session
    assert (
        sum(f["type"] == "decision" for f in facts) >= 15 and sum(f["type"] == "shuffle" for f in facts) == 2
    )
    assert failed(*session) == set()


def nth(facts, kind: str, n: int) -> int:
    return [i for i, f in enumerate(facts) if f["type"] == kind][n]


class TestItWouldNotice:
    def test_a_balance_that_did_not_follow_what_the_table_paid(self, session):
        facts, painted, *rest = session
        richer = [replace(p, state=replace(p.state, balance=p.state.balance + 1000)) for p in painted]
        assert "balance" in failed(facts, richer, *rest)

    def test_a_bet_that_was_not_the_one_on_the_panel(self, session):
        facts, painted, *rest = session
        other = [replace(p, state=replace(p.state, stake=p.state.stake + 5)) for p in painted]
        assert failed(facts, other, *rest) == {"balance"}

    def test_a_round_for_which_no_bet_was_shown(self, session):
        facts, painted, files, config = session
        full = full_shoe(config.rules.decks)
        hasty = [p for p in painted if p.state.bet is None or p.unseen != full]
        assert "balance" in failed(facts, hasty, files, config)

    def test_a_balance_that_changed_after_the_last_round(self, session):
        facts, painted, *rest = session
        last = painted[-1]
        later = replace(last, mono=last.mono + 0.1, state=replace(last.state, balance=last.state.balance + 5))
        assert failed(facts, [*painted, later], *rest) == {"balance"}

    def test_a_double_that_lay_on_its_side_and_was_counted_once(self, session):
        """On the screen a double that stands like any card may be taken for a hit, one on its side may not."""
        facts, painted, files, config = session
        won = [f["units"] for f in facts if f["type"] == "round_end"]
        n = nth(facts, "round_end", next(n for n, units in enumerate(won) if abs(units[0]) == 1))
        units, doubled = facts[n]["units"], facts[n]["doubled"]
        twice = facts[n] | {"units": [2 * units[0], *units[1:]], "doubled": [True, *doubled[1:]]}
        for sideways in (False, True):
            told = twice | {"turned": [sideways, *[False] * len(units[1:])]}
            happened = moments([*facts[:n], told, *facts[n + 1 :]], config.rules.decks)
            (balance,) = (
                c for c in judge(happened, painted, files, config, typed=False) if c.name == "balance"
            )
            assert balance.passed is not sideways, balance

    def test_a_card_that_was_counted_twice_or_never_dealt(self, session):
        facts, *rest = session
        fewer = facts.copy()
        del fewer[nth(facts, "card", 3)]
        assert {"cards", "advice"} <= failed(fewer, *rest)

    def test_a_card_that_was_missed(self, session):
        facts, *rest = session
        last = nth(facts, "round_end", -1)  # after the last decision, so only the last picture can tell
        more = [*facts[:last], facts[nth(facts, "card", 0)] | {"mono": facts[last]["mono"]}, *facts[last:]]
        assert "cards" in failed(more, *rest)

    def test_a_card_of_another_rank(self, session):
        facts, *rest = session
        n = nth(facts, "card", 5)
        label = "2" if facts[n]["label"] != "2" else "3"
        assert {"cards", "advice"} <= failed(
            [*facts[:n], facts[n] | {"label": label}, *facts[n + 1 :]], *rest
        )

    def test_a_round_that_was_torn_in_two(self, session):
        facts, *rest = session
        fewer = facts.copy()
        del fewer[nth(facts, "round_end", 1)]
        assert "cards" in failed(fewer, *rest)

    def test_a_shuffle_that_was_missed(self, session):
        facts, painted, *rest = session
        shoes = [replace(p, shoe=1) for p in painted]
        assert {"shuffles", "cards"} <= failed(facts, shoes, *rest)

    def test_numbers_that_are_not_the_engines(self, session):
        facts, painted, *rest = session

        def a_little_better(p: Painted) -> Painted:
            hands = tuple(
                replace(h, advice=replace(h.advice, evs={a: ev + 1e-6 for a, ev in h.advice.evs.items()}))
                if h.advice is not None
                else h
                for h in p.state.hands
            )
            return replace(p, state=replace(p.state, hands=hands))

        assert failed(facts, [a_little_better(p) for p in painted], *rest) == {"advice"}

    def test_advice_that_comes_too_late(self, session):
        facts, painted, *rest = session
        late = [replace(p, mono=p.mono + 1.0) for p in painted]
        assert failed(facts, late, *rest) == {"time to advice", "next bet"}

    def test_an_edge_that_is_out_of_date(self, session):
        facts, painted, *rest = session
        for change in ({"edge_pending": True}, {"edge": replace(painted[-1].state.edge, edge=0.01)}):
            assert failed(facts, [replace(p, state=replace(p.state, **change)) for p in painted], *rest) == {
                "next bet"
            }

    @pytest.mark.parametrize("wrong", ["missing", "another move", "another price"])
    def test_a_decision_log_with_mistakes(self, session, wrong):
        facts, painted, files, config = session
        log = files.decisions
        n = next(n for n, row in enumerate(log) if row["situation"] != "insurance")
        row = log[n]
        other = "stand" if row["chosen"] != "stand" else "hit"
        instead = {
            "missing": [],
            "another move": [row | {"chosen": other}],
            "another price": [row | {"ev_loss": row["ev_loss"] + 0.001}],
        }[wrong]
        changed = replace(files, decisions=[*log[:n], *instead, *log[n + 1 :]])
        assert "decision log" in failed(facts, painted, changed, config)

    @pytest.mark.parametrize(
        "wrong",
        [
            lambda r: [],
            lambda r: [r, replace(r, number=99)],
            lambda r: [replace(r, net=r.net + 5.0)],
            lambda r: [replace(r, net=None)],
            lambda r: [replace(r, stake=r.stake + 5.0, net=r.net * (1 + 5.0 / r.stake))],
            lambda r: [replace(r, edge=r.edge + 0.0001)],
            lambda r: [replace(r, edge=None, variance=None)],
            lambda r: [replace(r, moves=r.moves + 1)],
            lambda r: [replace(r, mistakes=r.mistakes + 1)],
            lambda r: [replace(r, ev_lost=r.ev_lost + 0.001)],
        ],
        ids=[
            "missing",
            "one too many",
            "net",
            "no net",
            "bet",
            "odds",
            "no odds",
            "moves",
            "mistakes",
            "cost",
        ],
    )
    def test_a_session_report_with_mistakes(self, session, wrong):
        facts, painted, files, config = session
        first, *others = files.rounds
        assert failed(facts, painted, replace(files, rounds=[*wrong(first), *others]), config) == {"report"}


def test_moves_that_look_the_same_on_the_screen_are_told_apart_only_there(session):
    """A double and a hit look alike on the screen, but not on the pad."""
    facts, painted, files, config = session
    n = nth(facts, "decision", 0)
    hit = next(i for i, f in enumerate(facts) if f["type"] == "decision" and f["action"] is Action.HIT)
    changed = [*facts[:hit], facts[hit] | {"action": Action.DOUBLE}, *facts[hit + 1 :]]
    assert n <= hit
    happened = moments(changed, config.rules.decks)
    typed, seen = (
        next(c for c in judge(happened, painted, files, config, typed=typed) if c.name == "decision log")
        for typed in (True, False)
    )
    assert not typed.passed and seen.passed and "1 could be a hit or a double" in seen.says


def test_the_cards_of_a_hand_may_be_seen_in_another_order(session):
    """A card that makes room for the next one comes to rest after it. Only the card that was split must be first."""
    facts, *rest = session
    turned, split, changed = [], False, 0
    for fact in facts:
        split = fact["type"] == "split" or (split and fact["type"] not in ("round_end", "shuffle"))
        if fact["type"] == "decision" and not split:
            changed += len(set(fact["cards"])) > 1
            fact = fact | {"cards": fact["cards"][::-1]}
        turned.append(fact)
    assert changed >= 10 and not failed(turned, *rest)
    one, other = (
        HandQuery(cards, 6, full_shoe(8), from_split=True, hands_in_play=2) for cards in ((8, 1), (1, 8))
    )
    assert in_any_order(one) != in_any_order(other) and in_any_order(
        replace(one, from_split=False)
    ) == in_any_order(replace(other, from_split=False))


@pytest.mark.parametrize("end", [b"\n", b"\r\n"], ids=["as on Linux", "as on Windows"])
def test_what_the_table_writes_is_read_while_it_writes(tmp_path, end):
    path = tmp_path / "truth.jsonl"
    facts = end_to_end.Facts(path)
    assert facts.look() == []
    lines = [
        b'{"type": "card", "label": "10"}',
        '{"type": "sign", "says": "\u2666"}'.encode(),
        b'{"type": "exit"}',
    ]
    written = b"".join(line + end for line in lines)
    with path.open("wb", buffering=0) as file:
        for n in range(len(written)):
            file.write(written[n : n + 1])
            assert len(facts.look()) == written[: n + 1].count(b"\n")
    assert [f["type"] for f in facts.look()] == ["card", "sign", "exit"]
    assert facts.look()[1]["says"] == "\u2666"


def test_a_table_that_deals_nothing_fails_the_check(session):
    _, _, files, config = session
    exit_only = [{"type": "window", "x": 0, "y": 0, "mono": 1.0}, {"type": "exit", "mono": 9.0}]
    assert {"cards", "advice", "next bet"} <= failed(exit_only, [], files, config)
    assert {"cards", "advice", "next bet"} <= failed([], [], files, config)


@pytest.mark.display
def test_a_short_session_on_the_screen():
    command = ("--mode", "screen", "--own-screen", "--rounds", "3", "--speed", "2", "--decision-delay", "0.8")
    done = subprocess.run(
        [sys.executable, "-m", "blackjack_coach.verify.end_to_end", *command, "--seed", "1890010"],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert "3 rounds" in done.stdout and done.stdout.rstrip().endswith("PASS")
