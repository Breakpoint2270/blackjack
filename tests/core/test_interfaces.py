import pytest
from hypothesis import given
from hypothesis import strategies as st

from blackjack_coach.interfaces import (
    Action,
    BettingConfig,
    Calibration,
    DoubleRule,
    HandQuery,
    Rect,
    Rules,
    SurrenderRule,
    Zone,
    full_shoe,
    hand_total,
    is_natural,
    legal_actions,
    remove_cards,
    running_count,
    true_count,
)

EIGHT = full_shoe(8)


def query(*cards, up=6, **kw):
    return HandQuery(tuple(cards), up, remove_cards(EIGHT, (*cards, up)), **kw)


def test_full_shoe_has_52_cards_per_deck():
    assert sum(full_shoe(8)) == 416
    assert full_shoe(1) == (4, 4, 4, 4, 4, 4, 4, 4, 4, 16)


def test_removing_a_card_that_is_not_there_is_an_error():
    with pytest.raises(ValueError, match="no 5 left"):
        remove_cards(full_shoe(1), [5] * 5)


@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        ((10, 6), (16, False)),
        ((1, 6), (17, True)),
        ((1, 6, 10), (17, False)),
        ((1, 1), (12, True)),
        ((1, 1, 9), (21, True)),
        ((1, 10), (21, True)),
        ((10, 6, 9), (25, False)),
        ((), (0, False)),
    ],
)
def test_hand_total(cards, expected):
    assert hand_total(cards) == expected


def test_running_and_true_count_by_hand():
    # Seen: 2, 5, 6 (+3), K, A (-2), 8 (0): running +1 with 410 cards unseen.
    unseen = remove_cards(EIGHT, (2, 5, 6, 10, 1, 8))
    assert running_count(unseen, 8) == 1
    assert true_count(unseen, 8) == pytest.approx(52 / 410)


@given(st.lists(st.integers(1, 10), max_size=60))
def test_counts_return_to_zero_when_the_whole_shoe_is_seen(values):
    unseen = EIGHT
    for v in values:
        if unseen[v - 1]:
            unseen = remove_cards(unseen, (v,))
    # A balanced count: what is seen and what is unseen cancel out.
    unseen_tags = sum(t * n for t, n in zip((-1, 1, 1, 1, 1, 1, 0, 0, 0, -1), unseen, strict=True))
    assert running_count(unseen, 8) == -unseen_tags


def test_true_count_of_an_empty_shoe_is_zero():
    assert true_count((0,) * 10, 8) == 0.0


class TestLegalActions:
    def test_default_rules_first_decision(self):
        assert legal_actions(query(5, 4), Rules()) == (Action.STAND, Action.HIT, Action.DOUBLE)

    def test_pair_can_be_split_once_by_default(self):
        assert Action.SPLIT in legal_actions(query(8, 8), Rules())
        assert Action.SPLIT not in legal_actions(query(8, 8, from_split=True, hands_in_play=2), Rules())

    def test_resplit_up_to_four_hands(self):
        rules = Rules(max_split_hands=4)
        for hands, allowed in ((2, True), (3, True), (4, False)):
            q = query(8, 8, from_split=True, hands_in_play=hands)
            assert (Action.SPLIT in legal_actions(q, rules)) is allowed

    @pytest.mark.parametrize("cards", [(5, 6), (1, 7), (5, 5), (10, 1)])
    def test_never_double_after_a_split_without_das(self, cards):
        q = query(*cards, from_split=True, hands_in_play=2)
        assert Action.DOUBLE not in legal_actions(q, Rules())

    def test_double_after_split_when_the_table_allows_it(self):
        q = query(5, 6, from_split=True, hands_in_play=2)
        assert Action.DOUBLE in legal_actions(q, Rules(double_after_split=True))

    def test_split_aces_get_one_card(self):
        assert legal_actions(query(1, 5, from_split=True, hands_in_play=2), Rules()) == (Action.STAND,)
        rules = Rules(resplit_aces=True, max_split_hands=4)
        q = query(1, 1, from_split=True, hands_in_play=2)
        assert legal_actions(q, rules) == (Action.STAND, Action.SPLIT)
        assert legal_actions(q, Rules(max_split_hands=4)) == (Action.STAND,)

    def test_no_double_or_split_after_a_hit(self):
        assert legal_actions(query(2, 2, 2), Rules()) == (Action.STAND, Action.HIT)

    def test_nothing_to_decide_on_21(self):
        assert legal_actions(query(1, 10), Rules()) == (Action.STAND,)
        assert legal_actions(query(7, 7, 7), Rules()) == (Action.STAND,)

    def test_surrender_only_when_offered_and_only_first(self):
        assert Action.SURRENDER not in legal_actions(query(10, 6, up=10), Rules())
        late = Rules(surrender=SurrenderRule.LATE)
        assert Action.SURRENDER in legal_actions(query(10, 6, up=10), late)
        assert Action.SURRENDER not in legal_actions(query(10, 4, 2, up=10), late)
        assert Action.SURRENDER not in legal_actions(
            query(10, 6, up=10, from_split=True, hands_in_play=2), late
        )

    def test_an_early_surrender_is_offered_on_the_same_hands(self):
        early = Rules(surrender=SurrenderRule.EARLY)
        assert Action.SURRENDER in legal_actions(query(10, 6, up=1), early)
        assert Action.SURRENDER not in legal_actions(query(10, 4, 2, up=1), early)
        assert Rules(surrender="early").surrender is SurrenderRule.EARLY

    def test_restricted_doubling_ignores_soft_hands(self):
        rules = Rules(double_rule=DoubleRule.NINE_TO_ELEVEN)
        assert Action.DOUBLE in legal_actions(query(5, 4), rules)
        assert Action.DOUBLE not in legal_actions(query(5, 3), rules)
        assert Action.DOUBLE not in legal_actions(query(1, 8), rules)


def test_natural_is_a_two_card_21_that_is_not_from_a_split():
    assert is_natural(query(1, 10))
    assert is_natural(query(10, 1))
    assert not is_natural(query(1, 10, from_split=True, hands_in_play=2))
    assert not is_natural(query(7, 7, 7))


@pytest.mark.parametrize(
    "bad",
    [
        {"decks": 0},
        {"decks": 9},
        {"penetration": 0.0},
        {"penetration": 1.5},
        {"blackjack_payout": 3.0},
        {"max_split_hands": 5},
        {"surrender": "sometimes"},
    ],
)
def test_impossible_rules_are_refused(bad):
    with pytest.raises(ValueError):
        Rules(**bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"bankroll": -1},
        {"min_bet": 0},
        {"min_bet": 50, "max_bet": 10},
        {"bet_step": 0},
        {"bet_step": 1e-308},  # a settings file changed by hand: no bet could be calculated
        {"bet_step": 25, "max_bet": 20},
        {"kelly_fraction": 0},
        {"kelly_fraction": 1.5},
        {"max_bankroll_fraction": 0},
    ],
)
def test_impossible_betting_settings_are_refused(bad):
    with pytest.raises(ValueError):
        BettingConfig(**bad)


def test_zones():
    cal = Calibration(Rect(100, 50, 800, 600), (0.0, 0.0, 1.0, 0.4), (0.3, 0.5, 0.7, 1.0))
    assert cal.zone_at(0.5, 0.1) is Zone.DEALER
    assert cal.zone_at(0.5, 0.8) is Zone.PLAYER
    assert cal.zone_at(0.1, 0.8) is Zone.OTHER
