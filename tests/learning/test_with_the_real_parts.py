"""The learning package together with the real maths engine, the real valuation and the real game session."""

import pytest

from blackjack_coach import engine
from blackjack_coach.app.session import GameSession, price_decisions
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    HandQuery,
    NextHand,
    ReportAction,
    Rules,
    SetTarget,
    StartNewRound,
    Zone,
    full_shoe,
    remove_cards,
)
from blackjack_coach.learning import DecisionLog, parallel
from blackjack_coach.learning.gate import MIN_SHOES, judge
from blackjack_coach.learning.maths_engine import MathsEngine
from blackjack_coach.learning.situations import GATE_SEEDS

from .standins import AlwaysStands

RULES = Rules()


def gate(challenger, in_use):
    """The real gate, only with fewer rounds per shoe and fewer hands per valuation."""
    return judge(challenger, in_use, RULES, shoes=MIN_SHOES, seed=GATE_SEEDS.start, rounds=1, samples=2_000)


def test_the_maths_engine_cannot_replace_itself():
    got = gate(MathsEngine(), MathsEngine())
    assert got.decisions > 1_000
    assert (got.disagreements, got.gain, got.promoted) == (0, 0.0, False)


def test_the_maths_engine_would_replace_a_bad_one():
    got = gate(MathsEngine(), AlwaysStands())
    assert got.disagreements > 300
    assert got.promoted, got.reason
    assert got.ci_low > 0.03


def test_the_maths_engine_gives_the_same_answers_in_worker_processes():
    q = HandQuery((10, 6), 10, remove_cards(full_shoe(8), (10, 6, 10)))
    assert parallel.run(_ask, [(MathsEngine(), q)] * 2, workers=2) == [engine.advise(q, RULES).evs] * 2


def _ask(task):
    maths, q = task
    return maths.advise(q, RULES).evs


def test_a_game_ends_up_in_the_log(tmp_path):
    """From the pad to the summary: two rounds, an insurance bet, a split and one expensive mistake."""
    session = GameSession(RULES, manual=True, auto_target=False)
    dealer, player = SetTarget(Zone.DEALER), SetTarget(Zone.PLAYER)
    for step in [
        dealer, AddCard(10), player, AddCard(10), AddCard(10),
        ReportAction(Action.HIT), AddCard(5),  # hitting 20
        StartNewRound(),
        dealer, AddCard(1), player, AddCard(8), AddCard(8),
        ReportAction(Action.INSURANCE), ReportAction(Action.SPLIT), AddCard(10), ReportAction(Action.STAND),
        NextHand(), AddCard(10), ReportAction(Action.STAND),
        StartNewRound(),
    ]:  # fmt: skip
        session.handle(step)

    log = DecisionLog(tmp_path / "decisions.sqlite")
    for shoe, draft in session.collect_decisions():
        for record in price_decisions(
            [draft], lambda q: engine.advise(q, RULES), RULES, shoe=shoe, now=1_800_000_000.0
        ):
            log.record(record)
    summary, worst = log.summary(), log.worst(1)[0]
    leaks = log.leaks(1)
    log.close()

    moves = {Action.HIT, Action.INSURANCE, Action.SPLIT, Action.STAND}
    assert summary.decisions >= len(moves)
    assert summary.reported.decisions == summary.decisions
    assert (worst.cards, worst.chosen, worst.best) == ((10, 10), Action.HIT, Action.STAND)
    assert worst.ev_loss == pytest.approx(1.4, abs=0.1)  # about 0.55 for standing, about -0.85 for hitting
    assert (leaks[0].hand, leaks[0].chosen, leaks[0].times) == ("pair of tens", Action.HIT, 1)
    assert 1.4 < summary.ev_lost < 1.7
