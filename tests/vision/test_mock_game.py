"""The game behind the mock table must be real blackjack: right cards, right rules, right order."""

import random
from collections import Counter
from dataclasses import replace

import pytest

from blackjack_coach.interfaces import (
    LABEL_TO_VALUE,
    Action,
    HandQuery,
    Rules,
    full_shoe,
    hand_total,
    legal_actions,
)
from blackjack_coach.vision.mock import game as g


def steps_of(seed=1, rounds=0, shoes=0, seats=0, rules=None, policy=g.basic_strategy, **house):
    table = g.Game(
        rules or Rules(),
        g.HouseStyle(**house),
        seats=seats,
        seed=seed,
        shoes=shoes,
        rounds=rounds,
        policy=policy,
    )
    return list(table.steps())


def rounds_of(steps):
    """The steps of each round, from its first card to the clearing of the table."""
    current, out = [], []
    for step in steps:
        current.append(step)
        if isinstance(step, g.EndRound):
            out.append(current)
            current = []
    return out


def dealt(steps):
    """Every card that was turned face up or lies face down, in deal order."""
    return [s.card for s in steps if isinstance(s, g.Deal)]


def test_every_card_comes_from_one_shoe_without_replacement():
    steps = steps_of(seed=5, shoes=1, seats=2)
    count = Counter((c.label, c.suit) for c in dealt(steps))
    assert max(count.values()) <= 8
    assert len(count) == 52  # about 200 of 416 cards: every kind turns up


def test_same_seed_same_game_other_seed_other_game():
    assert steps_of(seed=3, rounds=20, seats=1) == steps_of(seed=3, rounds=20, seats=1)
    assert steps_of(seed=3, rounds=20) != steps_of(seed=4, rounds=20)


@pytest.mark.parametrize("penetration", [0.3, 0.5, 0.75])
def test_reshuffles_at_the_cut_card(penetration):
    rules = replace(Rules(), penetration=penetration)
    steps = steps_of(seed=9, shoes=4, seats=3, rules=rules)
    per_shoe, cards = [], 0
    for step in steps:
        if isinstance(step, g.Deal):
            cards += 1
        elif isinstance(step, g.Shuffle):
            per_shoe.append(cards)
            cards = 0
    assert len(per_shoe) == 4
    assert cards == 0  # the last shoe ends with its shuffle
    for used in per_shoe:
        assert 416 * (penetration - 0.05) - 1 <= used <= 416 * (penetration + 0.05) + 45  # plus a full round
    assert len(set(per_shoe)) > 1


def test_the_dealer_draws_to_seventeen_and_stands_on_soft_seventeen():
    seen_soft_17 = 0
    for part in rounds_of(steps_of(seed=11, rounds=400)):
        cards = [s.card for s in part if isinstance(s, g.Deal) and s.owner == g.DEALER]
        values = [LABEL_TO_VALUE[c.label] for c in cards]
        for n in range(2, len(values)):
            assert hand_total(values[:n])[0] < 17
        mine_alive = any(o in ("win", "lose", "push") for o in part[-1].results[g.ME])
        if mine_alive and part[-1].dealer_played:
            assert hand_total(values)[0] >= 17
        seen_soft_17 += hand_total(values) == (17, True)
    assert seen_soft_17 > 0


def test_every_decision_is_legal_and_basic_strategy():
    checked = 0
    for part in rounds_of(steps_of(seed=21, rounds=300, seats=1)):
        for step in part:
            if isinstance(step, g.Decision):
                q = HandQuery(
                    tuple(LABEL_TO_VALUE[c.label] for c in step.cards),
                    LABEL_TO_VALUE[step.dealer.label],
                    full_shoe(8),
                    step.from_split,
                    step.hands_in_play,
                )
                assert step.action in legal_actions(q, Rules())
                checked += 1
    assert checked > 200


@pytest.mark.parametrize(
    ("cards", "dealer", "from_split", "expected"),
    [
        ("10 6", "10", False, Action.HIT),
        ("10 6", "6", False, Action.STAND),
        ("10 2", "4", False, Action.STAND),
        ("10 2", "3", False, Action.HIT),
        ("6 5", "10", False, Action.DOUBLE),
        ("6 5", "A", False, Action.HIT),
        ("6 5", "6", True, Action.HIT),
        ("5 4", "2", False, Action.HIT),
        ("5 4", "3", False, Action.DOUBLE),
        ("A 7", "2", False, Action.STAND),
        ("A 7", "3", False, Action.DOUBLE),
        ("A 7", "9", False, Action.HIT),
        ("A 7", "3", True, Action.STAND),
        ("A 6", "7", False, Action.HIT),
        ("A 8", "6", False, Action.STAND),
        ("8 8", "10", False, Action.SPLIT),
        ("8 8", "10", True, Action.HIT),
        ("A A", "10", False, Action.SPLIT),
        ("K Q", "6", False, Action.STAND),
        ("5 5", "9", False, Action.DOUBLE),
        ("9 9", "7", False, Action.STAND),
        ("9 9", "8", False, Action.SPLIT),
        ("6 6", "2", False, Action.HIT),
        ("4 4", "5", False, Action.HIT),
    ],
)
def test_basic_strategy_table(cards, dealer, from_split, expected):
    hand = tuple(g.Card(label, "s") for label in cards.split())
    hands = 2 if from_split else 1
    q = HandQuery(tuple(c.value for c in hand), LABEL_TO_VALUE[dealer], full_shoe(8), from_split, hands)
    asked = g.Decide(g.ME, 0, hand, g.Card(dealer, "h"), legal_actions(q, Rules()), from_split, hands)
    assert g.basic_strategy(asked) is expected


def split_whenever_possible(asked):
    return Action.SPLIT if Action.SPLIT in asked.options else g.basic_strategy(asked)


def test_a_split_makes_two_hands_that_play_on_their_own():
    parts = [
        p
        for p in rounds_of(steps_of(seed=2, rounds=400, policy=split_whenever_possible))
        if any(isinstance(s, g.Split) for s in p)
    ]
    assert len(parts) > 30
    for part in parts:
        assert sum(isinstance(s, g.Split) for s in part) == 1  # one split only by default
        at = next(n for n, s in enumerate(part) if isinstance(s, g.Split))
        mine = [s for s in part if isinstance(s, g.Deal) and s.owner == g.ME]
        pair, later = mine[:2], [s for s in part[at:] if isinstance(s, g.Deal) and s.owner == g.ME]
        assert pair[0].card.value == pair[1].card.value
        assert {s.hand for s in later} == {0, 1}
        assert not any(s.doubled for s in later)  # no double after split
        if pair[0].card.label == "A":
            assert len(later) == 2  # one card each


def test_a_table_may_play_the_right_hand_of_a_split_first():
    steps = steps_of(
        seed=2,
        rounds=400,
        policy=split_whenever_possible,
        right_hand_first=True,
        split_hands_filled_together=False,
    )
    parts = [p for p in rounds_of(steps) if any(isinstance(s, g.Split) for s in p)]
    assert len(parts) > 30
    for part in parts:
        at = next(n for n, s in enumerate(part) if isinstance(s, g.Split))
        later = [s for s in part[at:] if isinstance(s, g.Deal) and s.owner == g.ME]
        chosen = [s for s in part[at:] if isinstance(s, g.Decision)]
        assert later[0].hand == 1  # the right hand gets its second card first
        assert [s.hand for s in later] == sorted((s.hand for s in later), reverse=True)
        assert [d.hand for d in chosen] == sorted((d.hand for d in chosen), reverse=True)
        assert {s.hand for s in later} == {0, 1}


def test_split_hands_played_from_right_to_left_can_be_split_again():
    rules = Rules(max_split_hands=4)
    steps = steps_of(
        seed=8,
        rounds=1500,
        rules=rules,
        policy=split_whenever_possible,
        right_hand_first=True,
        split_hands_filled_together=False,
    )
    thrice = 0
    for part in rounds_of(steps):
        splits = sum(isinstance(s, g.Split) for s in part)
        thrice += splits == 3
        results = part[-1].results[g.ME]
        assert len(results) == splits + 1
        # Every hand got its cards, and a hand that bust is called bust although later splits renumbered it.
        hands = [[]]
        for step in part:
            if isinstance(step, g.Split) and step.owner == g.ME:
                hands.insert(step.hand + 1, [hands[step.hand].pop()])
            elif isinstance(step, g.Deal) and step.owner == g.ME:
                hands[step.hand].append(step.card.value)
        for cards, result in zip(hands, results, strict=True):
            assert len(cards) >= 2
            assert (hand_total(cards)[0] > 21) == (result == "bust")
    assert thrice > 0


def test_the_card_of_a_split_ace_and_of_a_double_is_the_last_of_its_hand():
    steps = steps_of(seed=2, rounds=1500, policy=split_whenever_possible, right_hand_first=True)
    aces = others = 0
    for part in rounds_of(steps):
        mine = [s for s in part if isinstance(s, g.Deal) and s.owner == g.ME]
        split = any(isinstance(s, g.Split) for s in part)
        if split and mine[0].card.label == "A" and mine[1].card.label == "A":
            assert [s.split_ace for s in mine] == [False, False, True, True]
            aces += 1
        else:
            assert not any(s.split_ace for s in mine)
            others += 1
    assert aces > 3
    assert others > 100


def test_resplit_when_the_rules_allow_it():
    rules = Rules(max_split_hands=4)
    steps = steps_of(seed=8, rounds=1500, rules=rules, policy=split_whenever_possible)
    most = max(sum(isinstance(s, g.Split) for s in part) for part in rounds_of(steps))
    assert most == 3  # four hands


def test_dealer_blackjack_ends_the_round_at_once():
    found = 0
    for part in rounds_of(steps_of(seed=31, rounds=400)):
        cards = [s for s in part if isinstance(s, g.Deal) and s.owner == g.DEALER]
        if {c.card.value for c in cards[:2]} == {1, 10}:
            found += 1
            assert not any(isinstance(s, g.Decision) for s in part)
            assert any(isinstance(s, g.Reveal) for s in part)
    assert found > 5


def test_the_hole_card_is_dealt_face_down_and_revealed_once():
    for part in rounds_of(steps_of(seed=41, rounds=60, seats=2)):
        hole = [s for s in part if isinstance(s, g.Deal) and not s.face_up]
        shown = [s for s in part if isinstance(s, g.Reveal)]
        assert len(hole) == 1
        assert len(shown) <= 1
        if shown:
            assert shown[0].card == hole[0].card


def test_house_style_can_keep_the_hole_card_hidden_and_clear_busted_hands():
    steps = steps_of(seed=51, rounds=300, show_hole_when_all_bust=False, clear_busted_hands=True)
    hidden = cleared = 0
    for part in rounds_of(steps):
        hidden += not any(isinstance(s, g.Reveal) for s in part)
        cleared += any(isinstance(s, g.ClearHand) for s in part)
    assert hidden > 10
    assert cleared > 10


def test_other_seats_get_cards_and_play():
    for part in rounds_of(steps_of(seed=61, rounds=30, seats=3)):
        owners = Counter(s.owner for s in part if isinstance(s, g.Deal))
        assert set(owners) == {g.DEALER, g.ME, 1, 2, 3}
        assert min(owners[n] for n in (g.ME, 1, 2, 3)) >= 2


def test_results_match_the_cards():
    wins = 0
    parts = rounds_of(steps_of(seed=71, rounds=500))
    for part in parts:
        mine = [s.card.value for s in part if isinstance(s, g.Deal) and s.owner == g.ME]
        dealer = [s.card.value for s in part if isinstance(s, g.Deal) and s.owner == g.DEALER]
        if any(isinstance(s, g.Split) for s in part):
            continue
        total, best = hand_total(mine)[0], hand_total(dealer)[0]
        [result] = part[-1].results[g.ME]
        if total > 21:
            assert result == "bust"
        elif result == "blackjack":
            assert sorted(mine) == [1, 10]
        elif result == "win":
            assert best > 21 or total > best
        elif result == "push":
            assert total == best
        else:
            assert result == "lose"
            assert best >= total
        wins += result in ("win", "blackjack")
    assert 0.35 < wins / len(parts) < 0.52


@pytest.mark.parametrize("right_first", [False, True])
def test_a_round_ends_with_what_each_hand_won_in_bets(right_first):
    rules = Rules(decks=6, blackjack_payout=1.2, double_after_split=True, max_split_hands=4)
    worth = {"win": 1.0, "lose": -1.0, "push": 0.0, "blackjack": 1.2, "bust": -1.0}
    choose = random.Random(11)
    steps = steps_of(
        seed=5,
        rounds=1500,
        seats=1,
        rules=rules,
        policy=lambda asked: choose.choice(asked.options),
        right_hand_first=right_first,
    )
    doubled_splits = 0
    for part in rounds_of(steps):
        doubled = [False]
        for step in part:
            match step:
                case g.Split(owner=g.ME, hand=n):
                    doubled[n : n + 1] = [False, False]
                case g.Deal(owner=g.ME, hand=n, doubled=True):
                    doubled[n] = True
        results = part[-1].results[g.ME]
        won = tuple(worth[r] * (2 if d else 1) for r, d in zip(results, doubled, strict=True))
        assert part[-1].units[g.ME] == pytest.approx(won), (results, doubled)
        assert part[-1].doubled[g.ME] == tuple(doubled), results
        doubled_splits += len(results) > 1 and any(doubled)
    assert doubled_splits > 5
