"""Training and gate must look at the positions a player really meets, as often as they really come up."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise

import pytest

from blackjack_coach.interfaces import (
    Action,
    Advice,
    Rules,
    SurrenderRule,
    full_shoe,
    hand_total,
    legal_actions,
    remove_cards,
)
from blackjack_coach.learning import situations
from blackjack_coach.learning.situations import GATE_SEEDS, TRAINING_SEEDS, play_shoe

from .standins import AlwaysStands, ToyEngine

ENGINE = ToyEngine()


@dataclass(frozen=True)
class Always(ToyEngine):
    """Makes the same move whenever it is allowed, and otherwise stands."""

    move: Action

    def advise(self, q, rules):
        allowed = self.move in legal_actions(q, rules)
        return replace(super().advise(q, rules), best=self.move if allowed else Action.STAND)


@pytest.fixture
def shoes(monkeypatch):
    """Every shoe played in a test, with the cards in the order they were dealt: (card, face down)."""
    watched = []

    class Watched(situations._Shoe):
        def __init__(self, seed, rules):
            self.dealt = []
            super().__init__(seed, rules)
            watched.append(self)

        def deal(self, *, face_down=False):
            card = super().deal(face_down=face_down)
            self.dealt.append((card, face_down))
            return card

    monkeypatch.setattr(situations, "_Shoe", Watched)
    return watched


def rounds_of(shoe):
    """The cards of each round. The fourth one is the hole card, the only one dealt face down."""
    starts = [n - 3 for n, (_, face_down) in enumerate(shoe.dealt) if face_down]
    return [[card for card, _ in shoe.dealt[a:b]] for a, b in pairwise([*starts, None])]


@pytest.fixture(scope="module")
def played():
    """Decisions by shoe, default rules."""
    return [play_shoe(seed, Rules(), ENGINE, rounds=10) for seed in range(300)]


def test_the_same_seed_gives_the_same_shoe():
    first = play_shoe(7, Rules(), ENGINE, rounds=10)
    assert first == play_shoe(7, Rules(), ENGINE, rounds=10)
    assert first != play_shoe(8, Rules(), ENGINE, rounds=10)


def test_every_situation_is_a_real_choice_from_a_possible_shoe(played):
    for advice in (a for shoe in played for a in shoe):
        q = advice.query
        assert isinstance(advice, Advice)
        assert len(legal_actions(q, Rules())) > 1
        # What is on the table and what is unseen fit into one shoe together.
        table = remove_cards(full_shoe(8), (*q.cards, q.dealer_up))
        assert all(0 <= u <= t for u, t in zip(q.unseen, table, strict=True))


def test_the_hole_card_counts_as_unseen():
    """Heads up, the first decision of a full shoe has seen exactly three cards."""
    least = min(
        416 - sum(a.query.unseen) for s in range(400) for a in play_shoe(s, Rules(), ENGINE, rounds=1)
    )
    assert least >= 3
    first = [play_shoe(s, Rules(penetration=0.1, decks=1), ENGINE, rounds=1) for s in range(200)]
    seen = Counter(52 - sum(a.query.unseen) - len(a.query.cards) for shoe in first for a in shoe[:1])
    assert min(seen) == 1  # only the dealer's face-up card besides my own


def test_unseen_is_the_shoe_without_every_card_dealt_so_far_but_the_hole_card(shoes):
    """Over several rounds: the hole card is unseen until the dealer turns it over, and seen from then on."""

    class Checks(ToyEngine):
        def advise(self, q, rules):
            dealt = [card for card, _ in shoes[-1].dealt]
            [*_, hole] = [card for card, face_down in shoes[-1].dealt if face_down]
            dealt.remove(hole)
            assert q.unseen == remove_cards(full_shoe(8), dealt)
            return super().advise(q, rules)

    assert sum(len(play_shoe(seed, Rules(), Checks(), rounds=10)) for seed in range(50)) > 400


@pytest.mark.parametrize("move", [Action.STAND, Action.DOUBLE])
@pytest.mark.parametrize("hit_soft_17", [False, True])
def test_the_dealer_draws_by_the_rules_after_the_player_is_done(shoes, move, hit_soft_17):
    """The cards of these hands leave the shoe, so they decide what is left for the next round."""

    def draws(hand):
        total, soft = hand_total(hand)
        return total < 17 or (hit_soft_17 and soft and total == 17)

    rules = Rules(hit_soft_17=hit_soft_17)
    met = [a for seed in range(150) for a in play_shoe(seed, rules, Always(move), rounds=10)]
    assert {a.best for a in met} == {move}
    played = [cards for shoe in shoes for cards in rounds_of(shoe)]
    assert len(played) > 1_000
    for first, up, second, hole, *rest in played:
        over_at_once = {first, second} == {1, 10} or {up, hole} == {1, 10}
        mine = 1 if move is Action.DOUBLE and not over_at_once else 0
        dealer = [up, hole, *rest[mine:]]
        assert not draws(dealer)
        assert all(draws(dealer[:n]) for n in range(2, len(dealer)))


def test_both_hands_of_a_split_are_played(shoes):
    met = [a.query for seed in range(300) for a in play_shoe(seed, Rules(), Always(Action.SPLIT), rounds=10)]
    pairs = Counter(q.cards[0] for q in met if not q.from_split and q.cards[0] == q.cards[1])
    hands = Counter(q.cards[0] for q in met if q.from_split)
    assert sum(pairs.values()) > 200
    for card in range(2, 10):  # a split ten can become 21, where there is nothing to decide
        assert hands[card] == 2 * pairs[card]


def test_the_cut_card_is_not_always_in_the_same_place(shoes):
    """50% plus or minus 5 points, so the last round of a shoe can start before or after the middle."""
    for seed in range(400):
        play_shoe(seed, Rules(), AlwaysStands(), rounds=10)
    stopped = [len(s.dealt) / 416 for s in shoes if len(rounds_of(s)) < 10]
    assert len(stopped) > 50
    assert min(stopped) < 0.48
    assert max(stopped) > 0.54


def test_training_and_gate_never_share_a_shoe():
    assert TRAINING_SEEDS.stop <= 1_000_000 < 2_000_000 <= GATE_SEEDS.start


def test_situations_follow_each_other_as_the_engine_plays(played):
    """After a hit the same hand comes back with one more card, after a stand it does not."""
    followed = Counter()
    for shoe in played:
        for before, after in pairwise(shoe):
            grew = after.query.cards[:-1] == before.query.cards and after.query.unseen == remove_cards(
                before.query.unseen, after.query.cards[-1:]
            )
            followed[before.best, grew] += 1
    assert followed[Action.HIT, True] > 200
    assert followed[Action.STAND, True] == followed[Action.DOUBLE, True] == 0


def test_hands_of_every_kind_come_up_about_as_often_as_in_real_play(played):
    decisions = [a.query for shoe in played for a in shoe]
    first = [q for q in decisions if len(q.cards) == 2 and not q.from_split]
    kinds = {
        "pairs": sum(q.cards[0] == q.cards[1] for q in first) / len(first),
        "soft": sum(hand_total(q.cards)[1] for q in first) / len(first),
        "more than two cards": sum(len(q.cards) > 2 for q in decisions) / len(decisions),
        "after a split": sum(q.from_split for q in decisions) / len(decisions),
        "dealer ten": sum(q.dealer_up == 10 for q in first) / len(first),
    }
    # Two cards from eight decks: P(pair) = 0.1459 and P(an ace, but no ten) = 0.1006, out of the 0.9525
    # that are not blackjack. Dealer: 4/13 · (1 - 32/415) out of the 0.9525 without a dealer blackjack.
    assert kinds["pairs"] == pytest.approx(0.153, abs=0.03)
    assert kinds["soft"] == pytest.approx(0.106, abs=0.025)
    assert kinds["dealer ten"] == pytest.approx(0.298, abs=0.04)
    assert 0.2 < kinds["more than two cards"] < 0.4
    assert 0.01 < kinds["after a split"] < 0.08


def test_hands_after_a_split_say_so():
    met = [a.query for s in range(300) for a in play_shoe(s, Rules(max_split_hands=4), ENGINE, rounds=10)]
    split = [q for q in met if q.from_split]
    assert {q.hands_in_play for q in met if not q.from_split} == {1}
    assert {2, 3} <= {q.hands_in_play for q in split} <= {2, 3, 4}
    assert not [q for q in split if q.cards[0] == 1]  # split aces get one card and no decision


def test_all_depths_up_to_the_cut_card_are_covered(played):
    seen = [416 - sum(shoe[0].query.unseen) for shoe in played if shoe]
    deepest = max(416 - sum(a.query.unseen) for shoe in played for a in shoe)
    assert min(seen) < 25
    assert sum(seen) / len(seen) == pytest.approx(0.25 * 416, rel=0.15)
    # The cut card comes at 50% plus or minus 5 points, and the round it comes in is played to the end.
    assert 0.5 * 416 < deepest < 0.55 * 416 + 30


def test_no_decision_when_the_dealer_has_checked_and_has_blackjack():
    """With a peek, a decision against an ace is made knowing that the hole card is no ten."""
    peek = [play_shoe(s, Rules(), AlwaysStands(), rounds=1) for s in range(3_000)]
    no_peek = [play_shoe(s, Rules(dealer_peeks=False), AlwaysStands(), rounds=1) for s in range(3_000)]
    against_ace = [sum(bool(m) and m[0].query.dealer_up == 1 for m in met) for met in (peek, no_peek)]
    assert against_ace[0] / against_ace[1] == pytest.approx(1 - 128 / 415, abs=0.08)


def test_a_player_who_always_stands_decides_once_per_round():
    met = play_shoe(3, Rules(), AlwaysStands(), rounds=10)
    assert 6 <= len(met) <= 10  # none on blackjacks
    assert all(len(a.query.cards) == 2 for a in met)


@pytest.mark.parametrize(
    "rules",
    [
        Rules(decks=1, penetration=1.0),
        Rules(decks=1, penetration=0.9, max_split_hands=4, resplit_aces=True, hit_split_aces=True),
        Rules(decks=2, surrender=SurrenderRule.LATE, double_after_split=True, hit_soft_17=True),
        Rules(decks=6, dealer_peeks=False, max_split_hands=1),
    ],
)
def test_every_table_can_be_played(rules):
    met = [a for seed in range(150) for a in play_shoe(seed, rules, ENGINE, rounds=10)]
    assert len(met) > 300
    assert all(a.best in legal_actions(a.query, rules) for a in met)
