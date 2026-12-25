"""What must hold for every hand, shoe and rule set, however odd."""

import math
import pickle

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from blackjack_coach.engine import advise, next_card_odds, next_round_edge
from blackjack_coach.interfaces import (
    Action,
    DoubleRule,
    HandQuery,
    Rules,
    SurrenderRule,
    full_shoe,
    hand_total,
    legal_actions,
    remove_cards,
)

rule_sets = st.builds(
    Rules,
    decks=st.sampled_from([1, 2, 6, 8]),
    hit_soft_17=st.booleans(),
    blackjack_payout=st.sampled_from([1.0, 1.2, 1.5]),
    double_after_split=st.booleans(),
    surrender=st.sampled_from(SurrenderRule),
    max_split_hands=st.integers(1, 4),
    resplit_aces=st.booleans(),
    hit_split_aces=st.booleans(),
    dealer_peeks=st.booleans(),
    double_rule=st.sampled_from(DoubleRule),
)
#: Anything from an empty shoe to a full one, usually very lopsided.
shoes = st.tuples(*[st.integers(0, 32) | st.integers(0, 3)] * 9, st.integers(0, 128) | st.integers(0, 6))


@st.composite
def queries(draw, rules: Rules) -> HandQuery:
    """A hand that can come up under these rules, with any unseen cards."""
    two = draw(st.tuples(st.integers(1, 10), st.integers(1, 10)))
    more = draw(st.lists(st.integers(1, 10), max_size=4))
    cards = two
    for card in more:
        if sum(cards) < 21:
            cards = (*cards, card)
    from_split = rules.max_split_hands > 1 and draw(st.booleans())
    hands = draw(st.integers(2, rules.max_split_hands)) if from_split else 1
    return HandQuery(cards, draw(st.integers(1, 10)), draw(shoes), from_split, hands)


@st.composite
def answered(draw):
    """(query, rules, advice), or an error that is a sentence for the panel."""
    rules = draw(rule_sets)
    q = draw(queries(rules))
    try:
        return q, rules, advise(q, rules)
    except ValueError as problem:
        assert str(problem).endswith(".")
        assert str(problem)[0].isupper()
        assume(False)


@settings(max_examples=300, deadline=None)
@given(answered())
def test_every_answer_is_complete_and_consistent(case):
    q, rules, advice = case
    assert tuple(advice.evs) == legal_actions(q, rules)
    assert all(math.isfinite(ev) for ev in advice.evs.values())
    assert advice.evs[advice.best] == max(advice.evs.values())
    if q.from_split and not rules.double_after_split:
        assert Action.DOUBLE not in advice.evs

    assert sum(advice.next_card) == pytest.approx(1)
    assert min(advice.next_card) >= 0
    hard = sum(q.cards)
    busting = [p for v, p in enumerate(advice.next_card, start=1) if hard + v > 21]
    assert advice.bust_if_hit == pytest.approx(sum(busting))
    assert advice.next_card == next_card_odds(q.unseen, q.dealer_up, rules)

    d = advice.dealer
    dealer = (d.p17, d.p18, d.p19, d.p20, d.p21, d.bust, d.blackjack)
    assert sum(dealer) == pytest.approx(1)
    assert min(dealer) >= 0

    total, _ = hand_total(q.cards)
    if total > 21:
        assert advice.evs == {Action.STAND: -1.0}
    first = len(q.cards) == 2 and not q.from_split
    assert (advice.insurance_ev is not None) == (q.dealer_up == 1 and first)
    assert pickle.loads(pickle.dumps(advice)) == advice


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_the_order_of_the_cards_does_not_matter(data):
    q, rules, advice = data.draw(answered())
    # After a split the first card is the one that was split, and split aces have their own rules.
    fixed = 1 if q.from_split else 0
    shuffled = (*q.cards[:fixed], *data.draw(st.permutations(q.cards[fixed:])))
    again = advise(HandQuery(shuffled, q.dealer_up, q.unseen, q.from_split, q.hands_in_play), rules)
    assert again.evs == pytest.approx(advice.evs, abs=1e-12)
    assert again.next_card == advice.next_card


@settings(max_examples=60, deadline=None)
@given(shoes, rule_sets)
def test_the_edge_is_a_sensible_number_or_a_plain_refusal(unseen, rules):
    try:
        got = next_round_edge(unseen, rules)
    except ValueError as problem:
        assert "not enough" in str(problem)
        return
    # Nobody can win or lose more than four doubled hands and the insurance.
    assert -8.5 <= got.edge <= 8.5
    assert 0 <= got.variance <= 8.5**2
    assert got.method == "exact"


@settings(max_examples=100, deadline=None)
@given(shoes, st.none() | st.integers(1, 10), rule_sets)
def test_next_card_odds_are_odds(unseen, up, rules):
    try:
        odds = next_card_odds(unseen, up, rules)
    except ValueError as problem:
        assert str(problem).endswith(".")
        return
    assert sum(odds) == pytest.approx(1)
    assert all((p > 0) == (n > 0) or (p == 0 and n) for p, n in zip(odds, unseen, strict=True))


class TestRefusals:
    """Impossible or unfinishable situations get a sentence, never a crash or a NaN."""

    Q = HandQuery((10, 6), 10, remove_cards(full_shoe(8), (10, 6, 10)))

    @pytest.mark.parametrize(
        ("query", "message"),
        [
            (HandQuery((10, 6), 10, (0,) * 10), "Only 0 unseen cards left"),
            (HandQuery((10, 6), 10, (0,) * 9 + (1,)), "Only 1 unseen card left"),
            (HandQuery((10, 6), 1, (0,) * 9 + (20,)), "must have blackjack"),
            (HandQuery((9, 7), 10, (40,) + (0,) * 9), "must have blackjack"),
            (HandQuery((10,), 10, Q.unseen), "before the hand has two cards"),
            (HandQuery((10, 11), 10, Q.unseen), "11 is not a card value"),
            (HandQuery((10, 6), 0, Q.unseen), "0 is not a card value"),
            (HandQuery((10, 6), 10, (1, 2, 3)), "ten whole numbers"),
            (HandQuery((10, 6), 10, (-1, *Q.unseen[1:])), "none of them negative"),
        ],
    )
    def test_advise(self, query, message):
        with pytest.raises(ValueError, match=message):
            advise(query, Rules())

    def test_next_card_odds(self):
        with pytest.raises(ValueError, match="no unseen card left"):
            next_card_odds((0,) * 10, None, Rules())
        with pytest.raises(ValueError, match="no unseen card left"):
            next_card_odds((0,) * 9 + (1,), 10, Rules())  # that one card is the dealer's hole card

    def test_the_limit_for_a_hand_is_exactly_16_pips_more_than_it_can_take(self):
        enough = HandQuery((10, 6), 10, (1, 0, 0, 0, 0, 0, 0, 0, 0, 2))  # 21 = 16 + (21 - 16)
        assert set(advise(enough, Rules()).evs) == {Action.STAND, Action.HIT, Action.DOUBLE}
        with pytest.raises(ValueError, match="not enough"):
            advise(HandQuery((10, 6), 10, (0, 0, 0, 0, 0, 0, 0, 0, 0, 2)), Rules())

    def test_the_limit_for_a_round_is_77_pips_with_one_split(self):
        """10 for the upcard, one hand gone over with 30, one with 21, and 16 for the dealer."""
        assert next_round_edge((0, 0, 0, 0, 0, 0, 1, 0, 0, 7), Rules()).edge < 1
        with pytest.raises(ValueError, match="not enough"):
            next_round_edge((0, 0, 0, 0, 0, 1, 0, 0, 0, 7), Rules())

    def test_a_split_hand_that_goes_over_uses_more_than_21_pips(self):
        """The reviewer's example: four 4s, three 2s and a 9 are 31 pips, and two hands of threes can use them up."""
        threes = HandQuery((3, 3), 2, (0, 3, 0, 4, 0, 0, 0, 0, 1, 0))
        with pytest.raises(ValueError, match="not enough"):
            advise(threes, Rules())
        aces = HandQuery((1, 1), 2, (0, 3, 0, 4, 0, 0, 0, 0, 1, 1))  # one card each, so these are enough
        assert Action.SPLIT in advise(aces, Rules()).evs
