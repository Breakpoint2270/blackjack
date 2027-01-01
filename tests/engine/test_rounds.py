"""One simulated round: worked out by hand, and thousands of them replayed by a slow referee."""

import numpy as np
import pytest
from scipy import stats

from blackjack_coach.engine.rounds import (
    CUT_SPREAD,
    cut_card,
    fresh_shoe,
    play_round,
    player_for,
    random_streams,
    shuffle,
    table_for,
    uniform,
)
from blackjack_coach.engine.strategy import (
    ROW_COUNTS,
    SOFT,
    Chart,
    Strategy,
    basic_strategy,
    count_tables,
)
from blackjack_coach.interfaces import (
    HILO_TAGS,
    Action,
    DoubleRule,
    HandQuery,
    Rules,
    SurrenderRule,
    full_shoe,
    hand_total,
)

DEFAULT = Rules()
H17 = Rules(hit_soft_17=True)
DAS = Rules(double_after_split=True)
FOUR_HANDS = Rules(max_split_hands=4)
SURRENDER = Rules(surrender=SurrenderRule.LATE)
NO_PEEK = Rules(dealer_peeks=False)
EARLY = Rules(surrender=SurrenderRule.EARLY)
NO_PEEK_LATE = Rules(dealer_peeks=False, surrender=SurrenderRule.LATE)
NO_PEEK_EARLY = Rules(dealer_peeks=False, surrender=SurrenderRule.EARLY)

FILLER = 7  # a card without a tag, for the part of the shoe that a round must not reach


def cards(text: str) -> list[int]:
    return [{"A": 1, "T": 10}.get(c) or int(c) for c in text.split()]


def tags(values) -> int:
    return sum(HILO_TAGS[v - 1] for v in values)


def play(text: str, strategy: Strategy, running: int = 0, purse: float = np.inf) -> float:
    """Deal these cards in the middle of an 8-deck shoe. Exactly these must be used, and all be counted."""
    dealt = cards(text)
    shoe = np.full(416, FILLER, np.int64)
    shoe[200 : 200 + len(dealt)] = dealt
    rules = strategy.rules
    result, at, count = play_round(
        shoe, 200, running, 1, table_for(rules), player_for(strategy), purse, np.empty((4, 2), np.int64)
    )
    assert at == 200 + len(dealt), f"used {at - 200} cards, not {len(dealt)}"
    assert count == running + tags(dealt)
    return result


# The order of the cards: player, dealer's upcard, player, hole card, then as they are drawn.
@pytest.mark.parametrize(
    ("what", "rules", "text", "result"),
    [
        ("a natural pays 3 to 2", DEFAULT, "A 6 T T", 1.5),
        ("a natural pays 6 to 5", Rules(blackjack_payout=1.2), "A 6 T T", 1.2),
        ("two naturals are a push", DEFAULT, "A A T T", 0),
        ("a dealer's natural beats 20", DEFAULT, "T A T T", -1),
        ("a dealer's natural ends the round before the split", DEFAULT, "8 T 8 A", -1),
        ("16 has to draw, 17 has to stand", DEFAULT, "T 7 8 9 A", 1),
        ("the dealer goes bust", DEFAULT, "T 6 3 T T", 1),
        ("equal totals are a push", DEFAULT, "T 7 7 T", 0),
        ("the lower total loses", DEFAULT, "T 9 8 T", -1),
        ("hit and bust, the dealer does not draw", DEFAULT, "T T 6 5 9", -1),
        ("hit once and win", DEFAULT, "T 9 2 T 9", 1),
        ("an ace turns from 11 to 1", DEFAULT, "A T 5 8 T 4", 1),
        ("the dealer stands on soft 17", DEFAULT, "T 6 8 A", 1),
        ("the dealer hits soft 17", H17, "T 6 8 A 4", -1),
        ("the dealer stands on soft 18 anyway", H17, "T 7 9 A", 1),
        ("the dealer's ace turns from 11 to 1", DEFAULT, "T 2 8 A 9 5", 1),
        ("a double wins two bets", DEFAULT, "6 6 5 T T T", 2),
        ("a double gets one card and loses two bets", DEFAULT, "6 T 5 T 2", -2),
        ("a double can end in a push", DEFAULT, "6 T 5 T 9", 0),
        ("a soft double", DEFAULT, "A 5 6 T T 4", -2),
        ("no soft double: hit instead", Rules(double_rule=DoubleRule.NINE_TO_ELEVEN), "A 5 6 T T 4", -1),
        ("no double on 9: hit instead", Rules(double_rule=DoubleRule.TEN_ELEVEN), "5 6 4 T T T", 1),
        ("a split: 18 pushes, 11 is hit to 21", DEFAULT, "8 6 8 T T 3 T 2", 1),
        ("double after split: the same cards win two", DAS, "8 6 8 T T 3 T 2", 2),
        ("the second hand waits until the first is done", DEFAULT, "8 7 8 T 2 T 9", 1),
        ("split aces get one card each, 21 pays even", DEFAULT, "A 6 A T T 5 A", 0),
        ("split aces that may draw", Rules(hit_split_aces=True), "A 6 A T T 5 5 A", 2),
        ("a split hand that busts", DEFAULT, "8 T 8 7 6 T 9", -1),
        ("both split hands bust, the dealer does not draw", DEFAULT, "8 T 8 6 6 T 5 9", -2),
        ("no second split", DEFAULT, "8 6 8 T 8 T 2", -1),
        ("four hands, then no more", FOUR_HANDS, "8 6 8 T 8 8 T T 8 T 2", -1),
        ("aces are split only once", FOUR_HANDS, "A 6 A T A T A", 0),
        ("aces split again", Rules(max_split_hands=4, resplit_aces=True), "A 6 A T A T T T A", 3),
        ("no splitting at all", Rules(max_split_hands=1), "8 6 8 T 2", -1),
        ("surrender costs half", SURRENDER, "T T 6 7", -0.5),
        ("surrender comes after the peek", SURRENDER, "T T 6 A", -1),
        ("early surrender comes before the peek", EARLY, "T T 6 A", -0.5),
        ("early surrender against an ace", EARLY, "T A 6 T", -0.5),
        ("early surrender costs half", EARLY, "T T 6 7", -0.5),
        ("no peek: late surrender is lost to a natural", NO_PEEK_LATE, "T T 6 A", -1),
        ("no peek: late surrender otherwise costs half", NO_PEEK_LATE, "T T 6 7", -0.5),
        ("no peek: early surrender keeps half", NO_PEEK_EARLY, "T T 6 A", -0.5),
        ("no surrender with three cards", SURRENDER, "6 T 4 7 6 9", -1),
        ("a pair given up", Rules(surrender=SurrenderRule.LATE, hit_soft_17=True), "8 A 8 7", -0.5),
        ("no peek: a dealer's natural beats 20", NO_PEEK, "T A T T", -1),
        ("no peek: 21 with three cards loses to a natural", NO_PEEK, "5 T 6 A T", -1),
        ("no peek: two naturals are a push", NO_PEEK, "A T T A", 0),
    ],
)
def test_rounds_worked_out_by_hand(what, rules, text, result):
    assert play(text, basic_strategy(rules)) == result


def one_move(rules: Rules, **entries: tuple[int, ...]) -> Strategy:
    """A chart that says yes in these entries against every upcard, and otherwise stands."""
    chart = Chart(
        *(np.zeros((1, 11 if "pair" in f or f == "split" else 2 * SOFT, 11), bool) for f in Chart._fields)
    )
    for part, where in entries.items():
        getattr(chart, part)[0, list(where), 1:] = True
    return Strategy(rules, chart, np.zeros(1), chart)


@pytest.mark.parametrize(
    ("what", "text", "result"),
    [
        ("doubled", "5 T 6 A T", -2),
        ("split", "8 T 8 A T T", -2),
        ("split and doubled", "8 T 8 A 3 T 3 T", -4),
    ],
)
def test_without_a_peek_a_dealers_natural_takes_every_bet(what, text, result):
    rules = Rules(dealer_peeks=False, double_after_split=True)
    assert play(text, one_move(rules, double=(11,), split=(8,))) == result


@pytest.mark.parametrize(
    ("what", "purse", "rules", "text", "result"),
    [
        ("enough to double", 2.0, DEFAULT, "6 6 5 T T T", 2),
        ("too little to double: hit", 1.9, DEFAULT, "6 6 5 T T T", 1),
        ("too little to split: stand on 16", 1.9, DEFAULT, "8 6 8 T T", 1),
        ("too little to split again", 2.9, FOUR_HANDS, "8 6 8 T 8 T 2", -1),
        ("enough to split again", 3.0, FOUR_HANDS, "8 6 8 T 8 T T T 2", 0),
        ("too little to double after the split", 2.9, DAS, "8 6 8 T T 3 T 2", 1),
        ("enough to double after the split", 3.0, DAS, "8 6 8 T T 3 T 2", 2),
    ],
)
def test_nobody_bets_more_than_they_own(what, purse, rules, text, result):
    assert play(text, basic_strategy(rules), purse=purse) == result


@pytest.fixture(scope="module")
def counter() -> Strategy:
    return count_tables(DEFAULT).strategy


@pytest.mark.parametrize(
    ("what", "running", "purse", "text", "result"),
    [
        ("insurance pays 2 to 1 on half a bet", 25, 99, "9 A T T", 0),
        ("insurance lost, 19 against 19", 25, 99, "9 A T 8", -0.5),
        ("an insured natural is worth one bet, whatever the hole card", 25, 99, "A A T T", 1),
        ("the same without the dealer's natural", 25, 99, "A A T 8", 1),
        ("no insurance at a low count", 0, 99, "9 A T T", -1),
        ("no money for insurance", 25, 1.4, "9 A T T", -1),
        ("money for insurance or for a double: insurance comes first", 25, 2.4, "6 A 5 8 T", 0.5),
        ("money for both", 25, 2.5, "6 A 5 8 T", 1.5),
        ("16 against a ten: stand at a high count", 25, 99, "T T 6 5 9", 1),
        ("16 against a ten: hit at a low count", -25, 99, "T T 6 5 9", -1),
        ("12 against a 3: stand at a high count", 25, 99, "T 3 2 T T", 1),
        ("12 against a 3: hit at a low count", -25, 99, "T 3 2 T T", -1),
    ],
)
def test_the_counter_changes_the_play_with_the_count(counter, what, running, purse, text, result):
    assert play(text, counter, running, purse) == result


# -- The referee --------------------------------------------------------------------------------------------


def referee(shoe: list[int], running: int, strategy: Strategy) -> tuple[float, int]:
    """The round again in plain Python, move by move with ``Strategy.choose``, which asks ``legal_actions``.

    ``shoe``: the cards from the first of the round on. Returns the result and the number of cards used.
    """
    rules = strategy.rules
    used: list[int] = []

    def draw() -> int:
        used.append(shoe[len(used)])
        return used[-1]

    first, up, second, hole = draw(), draw(), draw(), draw()

    def true_count() -> float:
        seen = used[:3] + used[4:]
        return (running + tags(seen)) * 52 / (len(shoe) - len(seen))

    def decide(hand: list[int], from_split: bool = False, hands: int = 1) -> Action:
        unseen = np.bincount([hole, *shoe[len(used) :]], minlength=11)[1:]
        q = HandQuery(tuple(hand), up, tuple(unseen.tolist()), from_split, hands)
        return strategy.choose(q, true_count())

    def play_out(
        hand: list[int], action: Action, from_split: bool = False, hands: int = 1
    ) -> tuple[int, int]:
        while action is Action.HIT:
            hand.append(draw())
            action = decide(hand, from_split, hands)
        if action is Action.DOUBLE:
            hand.append(draw())
            return hand_total(hand)[0], 2
        return hand_total(hand)[0], 1

    result = 0.0
    dealer_natural = sorted((up, hole)) == [1, 10]
    if up == 1 and true_count() >= strategy.insurance_from:
        result = 1.0 if dealer_natural else -0.5
    if sorted((first, second)) == [1, 10]:
        return result + (0.0 if dealer_natural else rules.blackjack_payout), 4
    early = rules.surrender is SurrenderRule.EARLY
    if early and decide([first, second]) is Action.SURRENDER:
        return result - 0.5, 4  # given up before the dealer looks
    if dealer_natural and rules.dealer_peeks:
        return result - 1.0, 4
    action = decide([first, second])
    if action is Action.SURRENDER:
        return result - (1.0 if dealer_natural else 0.5), 4  # without a peek a late one comes too late
    finished = []
    if action is Action.SPLIT:
        waiting, hands = [first, second], 2
        while waiting:
            hand = [waiting.pop(), draw()]
            action = decide(hand, True, hands)
            if action is Action.SPLIT:
                waiting += hand
                hands += 1
            else:
                finished.append(play_out(hand, action, True, hands))
    else:
        finished.append(play_out([first, second], action))

    dealer = [up, hole]
    if not dealer_natural and any(total <= 21 for total, _ in finished):
        while True:
            total, soft = hand_total(dealer)
            if total > 17 or (total == 17 and not (soft and rules.hit_soft_17)):
                break
            dealer.append(draw())
    theirs = hand_total(dealer)[0]
    for total, stake in finished:
        if total > 21 or dealer_natural or total < theirs <= 21:
            result -= stake
        elif theirs > 21 or total > theirs:
            result += stake
    return result, len(used)


def random_chart(rules: Rules, luck: np.random.Generator) -> Strategy:
    """Nonsense that differs from count to count, so that every kind of move comes up all the time."""
    shapes = {
        name: (len(ROW_COUNTS), 11 if name in ("split", "surrender_pair") else 2 * SOFT, 11)
        for name in Chart._fields
    }
    chances = Chart(surrender_pair=0.1, split=0.8, surrender=0.1, double=0.4, hit=0.6)
    chart = Chart(*(luck.random(shapes[name]) < getattr(chances, name) for name in Chart._fields))
    return Strategy(rules, chart, ROW_COUNTS, chart, insurance_from=1.0)


RULES = [
    DEFAULT,
    Rules(decks=6, hit_soft_17=True, double_after_split=True, max_split_hands=4, surrender=SurrenderRule.LATE),
    Rules(decks=2, dealer_peeks=False, double_after_split=True, max_split_hands=3, double_rule=DoubleRule.TEN_ELEVEN),
    Rules(max_split_hands=4, resplit_aces=True, hit_split_aces=True, double_after_split=True, blackjack_payout=1.2),
    Rules(decks=1, max_split_hands=1, dealer_peeks=False, surrender=SurrenderRule.LATE, double_rule=DoubleRule.NINE_TO_ELEVEN),
    Rules(max_split_hands=3, resplit_aces=True, hit_soft_17=True),
    Rules(decks=6, surrender=SurrenderRule.EARLY, double_after_split=True, max_split_hands=4),
    Rules(decks=2, surrender=SurrenderRule.EARLY, dealer_peeks=False, hit_soft_17=True),
]  # fmt: skip


@pytest.mark.parametrize("chart", ["basic strategy", "random chart"])
@pytest.mark.parametrize("rules", RULES, ids=range(len(RULES)))
def test_the_referee_agrees_on_every_round(rules, chart):
    luck = np.random.default_rng([2, RULES.index(rules)])
    strategy = basic_strategy(rules) if chart == "basic strategy" else random_chart(rules, luck)
    table, player, finals = table_for(rules), player_for(strategy), np.empty((4, 2), np.int64)
    pairs = 0
    for n in range(2_500):
        shoe = luck.permutation(fresh_shoe(rules))
        at = int(luck.integers(0, len(shoe) - 45))
        if n % 3 == 0:  # pairs are rare, and they are where the difficult rules are
            same = luck.choice(np.setdiff1d(np.flatnonzero(shoe == shoe[at]), [at]))
            shoe[[at + 2, same]] = shoe[[same, at + 2]]
        pairs += shoe[at] == shoe[at + 2]
        running = int(luck.integers(-30, 31))
        expected, used = referee(shoe[at:].tolist(), running, strategy)
        before = shoe.copy()
        got = play_round(shoe, at, running, 1, table, player, np.inf, finals)
        assert got == (expected, at + used, running + tags(shoe[at : at + used])), shoe[at : at + used]
        assert np.array_equal(shoe, before)
    assert pairs > 800


def test_a_shoe_that_runs_out_goes_on_with_the_cards_that_are_not_on_the_table():
    rules = Rules(decks=1, max_split_hands=4, double_after_split=True)
    strategy = basic_strategy(rules)
    table, player, finals = table_for(rules), player_for(strategy), np.empty((4, 2), np.int64)
    luck = np.random.default_rng(3)
    ran_out = 0
    for _ in range(3_000):
        before = luck.permutation(fresh_shoe(rules))
        at = int(luck.integers(40, 52))
        shoe = before.copy()
        result, end, running = play_round(
            shoe, at, 5, int(luck.integers(2**53)), table, player, np.inf, finals
        )
        assert np.array_equal(np.sort(shoe), np.sort(before)), "no card is lost or doubled"
        if np.array_equal(shoe, before):
            assert end <= 52
            continue
        ran_out += 1
        assert end == 52, "the shoe is shuffled before the next round"
        assert np.array_equal(shoe[: 52 - at], before[at:]), "the cards on the table stay as they are"
        expected, used = referee(shoe.tolist(), 0, strategy)
        assert result == expected
        assert running == tags(shoe[:used]), "the count starts again with the cards on the table"
    assert ran_out > 500


def test_after_running_out_every_order_of_the_other_cards_is_equally_likely():
    """Player 10,6 against a ten, and the shoe is empty: the card that comes now is any of the first 48."""
    rules = Rules(decks=1)
    table, player = table_for(rules), player_for(basic_strategy(rules))
    drawn = np.zeros(11, int)
    rest = np.array(
        [*[1] * 4, *[2] * 4, *[3] * 4, *[4] * 4, *[5] * 4, *[6] * 3, *[7] * 4, *[8] * 4, *[9] * 4, *[10] * 13]
    )
    luck = np.random.default_rng(4)
    for _ in range(20_000):
        shoe = np.append(rest, cards("T T 6 T"))
        play_round(shoe, 48, 0, int(luck.integers(2**53)), table, player, np.inf, np.empty((4, 2), np.int64))
        drawn[shoe[4]] += 1
    expected = np.bincount(rest, minlength=11)[1:] * 20_000 / 48
    assert stats.chisquare(drawn[1:], expected).pvalue > 1e-4


# -- Shuffling ----------------------------------------------------------------------------------------------


def test_the_random_numbers_are_those_of_numpy():
    for stream, seed in zip(random_streams(77, 3), np.random.SeedSequence(77).spawn(3), strict=True):
        numpys = np.random.Generator(np.random.SFC64(seed)).random(1_000)
        assert np.array_equal([uniform(stream) for _ in range(1_000)], numpys)


def test_a_shuffle_makes_every_order_equally_likely():
    rng = random_streams(5, 1)[0]
    orders: dict[tuple, int] = {}
    for _ in range(48_000):
        deck = np.array([9, 1, 2, 3, 4])
        shuffle(deck, 1, rng)
        orders[tuple(deck.tolist())] = orders.get(tuple(deck.tolist()), 0) + 1
    assert len(orders) == 24
    assert {order[0] for order in orders} == {9}, "cards before the start stay where they are"
    assert stats.chisquare(list(orders.values())).pvalue > 1e-4


def test_the_cut_card_lies_five_points_around_the_penetration():
    rng = random_streams(6, 1)[0]
    for penetration in (0.5, 0.75):
        cuts = np.array([cut_card(416, penetration, rng) for _ in range(20_000)])
        low, high = (penetration - CUT_SPREAD) * 416, (penetration + CUT_SPREAD) * 416
        assert cuts.min() == int(low)
        assert cuts.max() == int(high)
        assert abs(cuts.mean() + 0.5 - penetration * 416) < 0.5
    assert max(cut_card(416, 1.0, rng) for _ in range(1_000)) == 416


@pytest.mark.parametrize("decks", [1, 6, 8])
def test_a_fresh_shoe_has_the_right_cards(decks):
    assert tuple(np.bincount(fresh_shoe(Rules(decks=decks)))[1:].tolist()) == tuple(full_shoe(decks))
