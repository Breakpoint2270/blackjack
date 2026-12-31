"""The engine against brute force on tiny shoes. Both are exact, so they must agree to rounding error."""

from fractions import Fraction

import pytest

from blackjack_coach.engine import advise, next_card_odds, next_round_edge
from blackjack_coach.interfaces import Action, HandQuery, Rules, SurrenderRule

from . import brute

EXACT = 1e-12
LATE = SurrenderRule.LATE
#                 A  2  3  4  5  6  7  8  9  10
MIXED = (2, 0, 1, 0, 1, 2, 0, 2, 0, 5)
LOW = (2, 1, 1, 2, 1, 1, 0, 1, 0, 4)
RICH = (1, 0, 1, 0, 0, 1, 0, 0, 1, 9)

HANDS = [
    ((6, 5), 10, MIXED, Rules()),
    ((6, 5), 10, MIXED, Rules(dealer_peeks=False)),
    ((10, 6), 1, MIXED, Rules()),
    ((10, 6), 1, MIXED, Rules(dealer_peeks=False, hit_soft_17=True)),
    ((1, 6), 1, LOW, Rules(hit_soft_17=True)),
    ((1, 6), 6, LOW, Rules()),
    ((1, 2, 3), 9, MIXED, Rules()),
    ((3, 2), 2, LOW, Rules()),
    ((10, 2), 4, RICH, Rules()),
    ((10, 10), 7, RICH, Rules(max_split_hands=1)),
    ((9, 7, 5), 10, MIXED, Rules()),
    ((10, 6, 5), 10, MIXED, Rules(dealer_peeks=False)),
]


@pytest.mark.parametrize(("cards", "up", "unseen", "rules"), HANDS)
def test_stand_hit_and_double(cards, up, unseen, rules):
    evs = advise(HandQuery(cards, up, unseen), rules).evs
    for action in evs.keys() - {Action.SPLIT}:
        exact = brute.mean(brute.one_hand(cards, action, up, unseen, rules))
        assert evs[action] == pytest.approx(float(exact), abs=EXACT), action


@pytest.mark.parametrize(
    ("pair", "up", "unseen", "rules"),
    [
        (8, 10, MIXED, Rules()),
        (8, 1, MIXED, Rules(hit_soft_17=True, double_after_split=True)),
        (8, 1, MIXED, Rules(dealer_peeks=False, double_after_split=True)),
        (6, 5, MIXED, Rules(double_after_split=True)),
        (4, 6, (1, 0, 1, 2, 1, 2, 0, 1, 0, 6), Rules()),
        (1, 10, MIXED, Rules()),
        (1, 10, MIXED, Rules(hit_split_aces=True)),
        (1, 6, MIXED, Rules(hit_split_aces=True, double_after_split=True)),
    ],
)
def test_one_split_is_twice_one_hand(pair, up, unseen, rules):
    ev = advise(HandQuery((pair, pair), up, unseen), rules).evs[Action.SPLIT]
    exact = brute.mean(brute.split(pair, up, unseen, rules, lambda count: False))
    assert ev == pytest.approx(float(exact), abs=EXACT)


@pytest.mark.parametrize(
    ("pair", "up", "unseen", "rules"),
    [
        (8, 6, (1, 0, 2, 0, 0, 0, 0, 4, 0, 9), Rules(max_split_hands=4)),
        (8, 6, (1, 0, 2, 0, 0, 0, 0, 4, 0, 9), Rules(max_split_hands=3, double_after_split=True)),
        (8, 6, (1, 0, 2, 0, 0, 0, 0, 2, 0, 11), Rules(max_split_hands=4, hit_soft_17=True)),
        (8, 6, (1, 0, 2, 0, 0, 0, 0, 1, 0, 11), Rules(max_split_hands=4)),  # one more 8 is all there is
        (8, 10, (1, 0, 2, 0, 1, 0, 0, 3, 0, 9), Rules(max_split_hands=4, dealer_peeks=False)),
        (9, 7, (1, 0, 2, 0, 0, 0, 0, 0, 4, 9), Rules(max_split_hands=4, double_after_split=True)),
        (1, 6, (4, 0, 2, 0, 0, 2, 0, 0, 0, 9), Rules(max_split_hands=4, resplit_aces=True)),
        (1, 10, (4, 0, 2, 0, 0, 2, 0, 0, 0, 9),
         Rules(max_split_hands=3, resplit_aces=True, hit_split_aces=True)),
        (10, 10, (1, 0, 0, 1, 0, 1, 0, 0, 0, 11), Rules(max_split_hands=4)),  # never split again
    ],
)  # fmt: skip
def test_splitting_again_is_exact(pair, up, unseen, rules):
    """The brute force asks ``advise`` whether to split again, just as a player at the table would."""
    after_third = brute.without(unseen, pair)
    asked = {}

    def again(count):
        q = HandQuery((pair, pair), up, after_third, from_split=True, hands_in_play=count)
        asked[count] = advise(q, rules).best is Action.SPLIT
        return asked[count]

    ev = advise(HandQuery((pair, pair), up, unseen), rules).evs[Action.SPLIT]
    exact = brute.mean(brute.split(pair, up, unseen, rules, again))
    assert ev == pytest.approx(float(exact), abs=EXACT)
    # And the choice is right: always and never splitting again are no better.
    for always in (True, False):
        other = brute.mean(brute.split(pair, up, unseen, rules, lambda count, always=always: always))
        assert ev >= float(other) - EXACT, asked


EARLY = SurrenderRule.EARLY

SURRENDER_HANDS = [
    ((10, 6), 10, MIXED, Rules(surrender=EARLY)),
    ((10, 6), 1, MIXED, Rules(surrender=EARLY, hit_soft_17=True)),
    ((10, 2), 4, RICH, Rules(surrender=EARLY)),
    ((6, 5), 10, MIXED, Rules(surrender=EARLY)),
    ((10, 6), 1, MIXED, Rules(surrender=EARLY, dealer_peeks=False)),
    ((10, 6), 10, MIXED, Rules(surrender=LATE, dealer_peeks=False)),
    ((10, 6), 1, MIXED, Rules(surrender=LATE, dealer_peeks=False)),
    ((8, 8), 10, MIXED, Rules(surrender=EARLY)),
    ((8, 8), 1, MIXED, Rules(surrender=EARLY, dealer_peeks=False, double_after_split=True)),
]


def exact_ev(cards, action, up, unseen, rules):
    """The brute force's figure for one move of the first decision, on the same terms as ``Advice.evs``.

    Where the player may give up before the dealer looks, every move has to carry the risk of the blackjack.
    """
    theirs = brute.blackjack_chance(up, unseen)
    if action is Action.SURRENDER:
        if rules.surrender is EARLY or rules.dealer_peeks:
            return Fraction(-1, 2)
        return Fraction(-1, 2) * (1 - theirs) - theirs
    if action is Action.SPLIT:
        ev = brute.mean(brute.split(cards[0], up, unseen, rules, lambda count: False))
    else:
        ev = brute.mean(brute.one_hand(cards, action, up, unseen, rules))
    if rules.surrender is EARLY and rules.dealer_peeks:
        return ev * (1 - theirs) - theirs
    return ev


@pytest.mark.parametrize(("cards", "up", "unseen", "rules"), SURRENDER_HANDS)
def test_surrender_and_what_it_is_weighed_against(cards, up, unseen, rules):
    evs = advise(HandQuery(cards, up, unseen), rules).evs
    assert Action.SURRENDER in evs
    for action, ev in evs.items():
        assert ev == pytest.approx(float(exact_ev(cards, action, up, unseen, rules)), abs=EXACT), action


@pytest.mark.parametrize("dealer_peeks", [True, False])
def test_a_natural_has_nothing_to_give_up(dealer_peeks):
    advice = advise(HandQuery((1, 10), 1, MIXED), Rules(dealer_peeks=dealer_peeks, surrender=EARLY))
    assert set(advice.evs) == {Action.STAND}
    # A push against the dealer's blackjack. With a peek the figure is for after it, as with no surrender.
    theirs = 0.0 if dealer_peeks else float(brute.blackjack_chance(1, MIXED))
    assert advice.evs[Action.STAND] == pytest.approx(1.5 * (1 - theirs), abs=EXACT)


def test_three_cards_are_past_the_surrender_and_past_the_peek():
    q = HandQuery((4, 2, 10), 10, MIXED)
    early = advise(q, Rules(surrender=EARLY)).evs
    none = advise(q, Rules()).evs
    assert early == pytest.approx(none, abs=EXACT)


@pytest.mark.parametrize("up", [1, 10, 6])
@pytest.mark.parametrize("peek", [True, False])
def test_next_card_odds(up, peek):
    unseen, chances, possible = MIXED, [0] * 10, 0
    for hole, chance, rest in brute.deals(unseen):
        if peek and brute.is_blackjack(up, hole):
            continue
        possible += chance
        for card, then, _ in brute.deals(rest):
            chances[card - 1] += chance * then
    odds = next_card_odds(unseen, up, Rules(dealer_peeks=peek))
    assert odds == pytest.approx([float(c / possible) for c in chances], abs=EXACT)


def test_next_card_odds_between_rounds_are_plain_proportions():
    assert next_card_odds(MIXED, None, Rules()) == pytest.approx([n / sum(MIXED) for n in MIXED])


def test_insurance():
    q = HandQuery((10, 6), 1, MIXED)
    tens = brute.Fraction(MIXED[9], sum(MIXED))
    assert advise(q, Rules()).insurance_ev == pytest.approx(float(2 * tens - (1 - tens)), abs=EXACT)


@pytest.mark.parametrize(
    ("shoe", "rules"),
    [
        ((2, 0, 0, 2, 0, 3, 0, 0, 0, 6), Rules()),
        ((2, 0, 0, 2, 0, 3, 0, 0, 0, 8), Rules(double_after_split=True, hit_soft_17=True)),
        ((3, 1, 0, 2, 1, 0, 0, 2, 0, 5), Rules(surrender=LATE, hit_split_aces=True)),
        ((2, 0, 0, 0, 2, 0, 3, 0, 1, 5), Rules(dealer_peeks=False)),
        ((1, 0, 0, 0, 2, 0, 3, 0, 3, 2), Rules(dealer_peeks=False, blackjack_payout=1.2)),
        ((3, 1, 0, 2, 1, 0, 0, 2, 0, 5), Rules(surrender=SurrenderRule.EARLY)),
        ((2, 0, 0, 2, 0, 3, 0, 0, 0, 8), Rules(surrender=SurrenderRule.EARLY, hit_soft_17=True)),
        ((3, 1, 0, 2, 1, 0, 0, 2, 0, 5), Rules(surrender=SurrenderRule.EARLY, dealer_peeks=False)),
        ((3, 1, 0, 2, 1, 0, 0, 2, 0, 5), Rules(surrender=LATE, dealer_peeks=False)),
    ],
)
def test_edge_before_the_deal(shoe, rules):
    got = next_round_edge(shoe, rules)
    results = brute.whole_round(shoe, rules)
    assert sum(results.values()) == 1
    assert got.edge == pytest.approx(float(brute.mean(results)), abs=EXACT)
    # Two split hands are correlated in a way the engine only approximates; even here, where one card is a
    # tenth of the shoe, that moves the variance by less than one percent.
    assert got.variance == pytest.approx(float(brute.variance(results)), rel=0.01)


@pytest.mark.parametrize(
    ("shoe", "rules"),
    [
        ((2, 0, 0, 2, 0, 3, 0, 0, 0, 8), Rules(max_split_hands=1)),  # insurance is worth taking here
        ((2, 0, 0, 0, 2, 0, 3, 0, 1, 5), Rules(max_split_hands=1, dealer_peeks=False)),
        ((3, 1, 0, 2, 0, 0, 0, 3, 0, 5), Rules(max_split_hands=1, surrender=LATE, hit_soft_17=True)),
        ((3, 1, 0, 2, 0, 0, 0, 3, 0, 5), Rules(max_split_hands=1, surrender=SurrenderRule.EARLY)),
        ((3, 1, 0, 2, 0, 0, 0, 3, 0, 5), Rules(max_split_hands=1, surrender=LATE, dealer_peeks=False)),
    ],
)
def test_variance_is_exact_without_splits(shoe, rules):
    results = brute.whole_round(shoe, rules)
    assert next_round_edge(shoe, rules).variance == pytest.approx(float(brute.variance(results)), abs=EXACT)
