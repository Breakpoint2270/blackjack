"""The derived charts against published ones."""

from collections.abc import Iterable

import numpy as np
import pytest

from blackjack_coach.engine import advise, next_round_edge
from blackjack_coach.engine.strategy import (
    average_shoe,
    basic_strategy,
    count_tables,
    format_chart,
    index_plays,
    main,
)
from blackjack_coach.interfaces import (
    Action,
    HandQuery,
    Rules,
    SurrenderRule,
    full_shoe,
    hand_total,
    remove_cards,
    true_count,
)

S, H, D, P, R = Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT, Action.SURRENDER
ACE = 1


def ups(first: int, last: int) -> range:
    return range(first, last + 1)


def published(q: HandQuery, *, das: bool, h17: bool, surrender: bool) -> Action:
    """The chart for 4 to 8 decks, https://wizardofodds.com/games/blackjack/strategy/4-decks/, in words."""
    up, two = q.dealer_up, len(q.cards) == 2
    total, soft = hand_total(q.cards)
    pair = q.cards[0] if two and q.cards[0] == q.cards[1] else None
    if surrender and two and not soft and up in (9, 10, ACE):
        if (total == 16 and pair is None) or (total == 15 and up == 10):
            return R
        if h17 and up == ACE and total in (15, 16, 17):
            return R
    if pair in (ACE, 8):
        return P
    if pair in (2, 3) and up in ups(2 if das else 4, 7):
        return P
    if pair == 4 and das and up in (5, 6):
        return P
    if pair == 6 and up in ups(2 if das else 3, 6):
        return P
    if pair == 7 and up in ups(2, 7):
        return P
    if pair == 9 and up in (2, 3, 4, 5, 6, 8, 9):
        return P
    if two and not soft:
        eleven = ups(2, 10) if not h17 else ups(1, 10)
        if up in {9: ups(3, 6), 10: ups(2, 9), 11: eleven}.get(total, ()):
            return D
    if two and soft:
        eighteen = ups(2 if h17 else 3, 6)
        weak = {13: ups(5, 6), 14: ups(5, 6), 15: ups(4, 6), 16: ups(4, 6), 17: ups(3, 6), 18: eighteen}
        if up in weak.get(total, ()) or (h17 and total == 19 and up == 6):
            return D
    if soft:
        return S if total >= 19 or (total == 18 and up not in (9, 10, ACE)) else H
    if total >= 17 or (total >= 13 and up in ups(2, 6)) or (total == 12 and up in ups(4, 6)):
        return S
    return H


def hands() -> Iterable[tuple[int, ...]]:
    """Every two-card hand, and a three-card hand for every total that has one."""
    for a in range(1, 11):
        for b in range(1, a + 1):
            yield a, b
            if a + b < 20:
                yield a, b, 1 if a + b < 11 else 2


@pytest.mark.parametrize("decks", [4, 6, 8])
def test_the_default_chart_is_the_published_one(decks):
    rules = Rules(decks=decks)
    chart = basic_strategy(rules)
    for cards in hands():
        for up in range(1, 11):
            q = HandQuery(cards, up, full_shoe(decks))
            assert chart.choose(q) is published(q, das=False, h17=False, surrender=False), (cards, up)


@pytest.mark.parametrize("h17", [False, True])
@pytest.mark.parametrize("surrender", [False, True])
def test_the_published_changes_for_other_rules(h17, surrender):
    rules = Rules(
        double_after_split=True,
        hit_soft_17=h17,
        surrender=SurrenderRule.LATE if surrender else SurrenderRule.NONE,
        max_split_hands=4,
    )
    chart = basic_strategy(rules)
    for cards in hands():
        for up in range(1, 11):
            q = HandQuery(cards, up, full_shoe(8))
            assert chart.choose(q) is published(q, das=True, h17=h17, surrender=surrender), (cards, up)


class TestChoosing:
    """What the chart says where the first choice is not allowed."""

    def choose(self, cards, up, rules=None, **where):
        return basic_strategy(rules or Rules()).choose(HandQuery(cards, up, full_shoe(8), **where))

    def test_never_double_after_a_split_without_das(self):
        split = {"from_split": True, "hands_in_play": 2}
        assert self.choose((6, 5), 6) is D
        assert self.choose((6, 5), 6, **split) is H
        assert self.choose((8, 1), 4, **split) is S
        assert self.choose((6, 5), 6, Rules(double_after_split=True), **split) is D

    def test_a_pair_at_the_split_limit_is_played_as_its_total(self):
        split = {"from_split": True, "hands_in_play": 2}
        assert self.choose((8, 8), 10, **split) is H
        assert self.choose((8, 8), 6, **split) is S
        assert self.choose((8, 8), 6, Rules(max_split_hands=4), **split) is P
        assert self.choose((2, 2), 6, **split) is H
        assert self.choose((1, 1), 6, Rules(hit_split_aces=True), **split) is H

    def test_split_aces_stand_on_their_one_card(self):
        assert self.choose((1, 4), 10, from_split=True, hands_in_play=2) is S

    def test_no_surrender_after_a_hit(self):
        rules = Rules(surrender=SurrenderRule.LATE)
        assert self.choose((10, 6), 10, rules) is R
        assert self.choose((10, 4, 2), 10, rules) is H


def test_the_chart_is_nearly_as_good_as_perfect_play():
    """How much EV the chart gives up against the engine, over all first decisions from a full shoe."""
    rules, shoe, cost = Rules(), full_shoe(8), 0.0
    chart = basic_strategy(rules)
    for up in range(1, 11):
        for a in range(1, 11):
            for b in range(a, 11):
                q = HandQuery((a, b), up, remove_cards(shoe, (a, b, up)))
                evs = advise(q, rules).evs
                chance = shoe[up - 1] / 416 * shoe[a - 1] / 416 * shoe[b - 1] / 416 * (1 if a == b else 2)
                cost += chance * (max(evs.values()) - evs[chart.choose(q)])
    assert 0 <= cost < 1e-5


#: "Illustrious 18", https://wizardofodds.com/games/blackjack/card-counting/high-low/
ILLUSTRIOUS_18 = [
    ("insurance", 1, 3, "take it"),
    ("hard 16", 10, 0, "stand"),
    ("hard 15", 10, 4, "stand"),
    ("10,10", 5, 5, "split"),
    ("10,10", 6, 4, "split"),
    ("hard 10", 10, 4, "double"),
    ("hard 12", 3, 2, "stand"),
    ("hard 12", 2, 3, "stand"),
    ("hard 11", 1, 1, "double"),
    ("hard 9", 2, 1, "double"),
    ("hard 10", 1, 4, "double"),
    ("hard 9", 7, 3, "double"),
    ("hard 16", 9, 5, "stand"),
    ("hard 13", 2, -1, "stand"),
    ("hard 12", 4, 0, "stand"),
    ("hard 12", 5, -2, "stand"),
    ("hard 12", 6, -1, "stand"),
    ("hard 13", 3, -2, "stand"),
]


def test_index_plays_match_the_published_ones():
    """Published for six decks with double after split and rounded to whole counts, so allow 0.6."""
    rules = Rules(decks=6, double_after_split=True, max_split_hands=4)
    ours = {(p.hand, p.dealer_up, p.from_there): p.index for p in index_plays(rules)}
    for hand, up, index, move in ILLUSTRIOUS_18:
        assert ours[hand, up, move] == pytest.approx(index, abs=0.6), (hand, up)


def test_the_count_changes_the_chart():
    tables = count_tables(Rules())
    sixteen = HandQuery((10, 6), 10, full_shoe(8))
    assert tables.strategy.choose(sixteen, true_count=-3) is H
    assert tables.strategy.choose(sixteen, true_count=3) is S
    tens = HandQuery((10, 10), 6, full_shoe(8))
    assert tables.strategy.choose(tens, true_count=0) is S
    assert tables.strategy.choose(tens, true_count=30) is P  # beyond the last row


def test_the_average_shoe_has_the_count_it_was_made_for():
    assert average_shoe(8, 0.0) == pytest.approx(full_shoe(8))
    for decks, count in ((8, -4.0), (2, 2.5)):
        shoe = average_shoe(decks, count)
        assert shoe.sum() == pytest.approx(52 * decks)
        assert true_count(tuple(shoe), decks) == pytest.approx(count)


def test_the_edge_rises_by_about_half_a_percent_per_count():
    """The usual rule of thumb. It is about usual counts: far below zero the player adapts, so the edge
    falls more slowly there."""
    tables = count_tables(Rules())
    at = dict(zip(tables.counts, tables.edge, strict=True))
    assert at[0.0] == pytest.approx(next_round_edge(full_shoe(8), Rules()).edge, abs=1e-12)
    assert (np.diff(tables.edge) > 0).all()
    for count in range(-3, 6):
        assert 0.004 < at[count + 1.0] - at[count] < 0.007, count
    assert ((tables.variance > 1) & (tables.variance < 1.5)).all()


def test_early_surrender_gives_up_the_published_hands():
    """What to give up before the dealer looks, at a table without a hole card:
    https://wizardofodds.com/games/blackjack/strategy/european/
    """
    rules = Rules(decks=6, surrender=SurrenderRule.EARLY, dealer_peeks=False)
    chart = basic_strategy(rules)

    def gives_up(cards, up):
        q = HandQuery(cards, up, remove_cards(full_shoe(6), (*cards, up)))
        return chart.choose(q) is Action.SURRENDER

    against_an_ace = [(2, 3), (2, 4), (3, 4), (3, 3), (10, 2), (10, 3), (10, 4), (10, 5), (10, 6), (10, 7)]
    against_an_ace += [(6, 6), (7, 7), (8, 8)]
    against_a_ten = [(10, 4), (10, 5), (10, 6), (7, 7), (8, 8)]
    assert [cards for cards in against_an_ace if not gives_up(cards, 1)] == []
    assert [cards for cards in against_a_ten if not gives_up(cards, 10)] == []
    for cards, up in (((2, 6), 1), ((6, 5), 1), ((10, 8), 1), ((1, 6), 1), ((10, 3), 10), ((10, 7), 10)):
        assert not gives_up(cards, up), (cards, up)
    assert not gives_up((6, 6), 10)


def test_the_printed_chart():
    text = format_chart(basic_strategy(Rules(surrender=SurrenderRule.LATE, hit_soft_17=True)))
    rows = {line[:12].strip(): line[12:].split() for line in text.splitlines()[:-1]}
    assert rows["dealer shows"] == ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
    assert rows["hard 16"] == [*"SSSSSHH", "Rh", "Rh", "Rh"]
    assert rows["soft 18"] == ["Ds"] * 5 + [*"SSHHH"]
    assert rows["8,8"] == ["P"] * 9 + ["Rp"]


def test_the_command_prints_chart_and_indexes(capsys):
    main([])
    out = capsys.readouterr().out
    assert "8 decks, dealer stands on soft 17" in out
    assert "hard 16    10       +0.2  stand         hit" in out
