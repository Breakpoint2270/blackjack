"""How the app runs the engine: in worker processes, and fast enough for live advice."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest

from blackjack_coach.engine import advise, next_round_edge, warm_up
from blackjack_coach.interfaces import HandQuery, Rules, full_shoe, remove_cards

from .published import first_two

RESPLIT = Rules(max_split_hands=4, double_after_split=True, resplit_aces=True, hit_split_aces=True)


@pytest.mark.parametrize("rules", [Rules(), RESPLIT], ids=["default", "every split allowed"])
def test_answers_arrive_in_time(rules):
    """SPEC section 4 allows 150 ms for the slowest hand and 1 s for the edge. The best of three counts,
    because other programs on the machine are not the engine's fault."""
    warm_up(rules)
    for cards, up in (((1, 1), 2), ((2, 2), 2), ((1, 2), 1), ((2, 3), 2)):
        q = first_two(cards, up)
        assert min(advise(q, rules).compute_ms for _ in range(3)) < 150
    assert min(next_round_edge(full_shoe(8), rules).compute_ms for _ in range(3)) < 1000


def test_a_worker_process_gives_the_same_answers():
    q = HandQuery((8, 8), 10, remove_cards(full_shoe(8), (8, 8, 10)))
    here = advise(q, Rules())
    edge_here = next_round_edge(full_shoe(8), Rules())
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        pool.submit(warm_up, Rules()).result()
        there = pool.submit(advise, q, Rules()).result()
        edge_there = pool.submit(next_round_edge, full_shoe(8), Rules()).result()
    assert (there.query, there.best, there.evs) == (here.query, here.best, here.evs)
    assert (there.next_card, there.dealer) == (here.next_card, here.dealer)
    assert (edge_there.edge, edge_there.variance) == (edge_here.edge, edge_here.variance)
