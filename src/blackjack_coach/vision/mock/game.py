"""The card game behind the mock table: a real shoe, real rules, players who follow basic strategy.

``Game.steps()`` is a generator. It yields one step after another ("deal this card there", "turn the hole
card over", "clear the table") and knows nothing about pictures, clocks or windows. When I have to decide it
yields a ``Decide`` step and takes the answer through ``send()``. If nobody answers (``None``), the game's own
policy decides. So the automatic player, the buttons of the window and the tests all drive the same game.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass

from ...interfaces import (
    FACE_LABELS,
    LABEL_TO_VALUE,
    Action,
    HandQuery,
    Rules,
    full_shoe,
    hand_total,
    legal_actions,
)

SUITS = "shdc"  # spades, hearts, diamonds, clubs

#: Owners of a hand: the dealer, me, and the other seats 1, 2, 3.
DEALER = -1
ME = 0


@dataclass(frozen=True, slots=True)
class Card:
    label: str
    suit: str

    @property
    def value(self) -> int:
        return LABEL_TO_VALUE[self.label]


# -- Steps: what happens at the table, in order. --


@dataclass(frozen=True, slots=True)
class StartRound:
    shoe: int
    round: int


@dataclass(frozen=True, slots=True)
class Deal:
    owner: int
    hand: int
    card: Card
    face_up: bool = True
    doubled: bool = False
    #: The one card that a split ace gets. No more cards go to this hand.
    split_ace: bool = False


@dataclass(frozen=True, slots=True)
class Reveal:
    """The dealer's hole card is turned over."""

    card: Card


@dataclass(frozen=True, slots=True)
class Decide:
    """I have to choose. Answer with an ``Action`` through ``send()``."""

    owner: int
    hand: int
    cards: tuple[Card, ...]
    dealer: Card
    options: tuple[Action, ...]
    from_split: bool = False
    hands_in_play: int = 1


@dataclass(frozen=True, slots=True)
class Decision:
    """What I chose. Comes before the move itself."""

    hand: int
    cards: tuple[Card, ...]
    dealer: Card
    action: Action
    from_split: bool = False
    hands_in_play: int = 1


@dataclass(frozen=True, slots=True)
class Split:
    """The two cards of ``hand`` separate and become ``hand`` and ``hand + 1``."""

    owner: int
    hand: int


@dataclass(frozen=True, slots=True)
class ClearHand:
    """A busted hand is taken away while the round goes on."""

    owner: int
    hand: int


@dataclass(frozen=True, slots=True)
class EndRound:
    """All results are known; the table is cleared next."""

    shoe: int
    round: int
    #: Per owner and hand: "win", "lose", "push", "blackjack" or "bust".
    results: Mapping[int, tuple[str, ...]]
    dealer_played: bool
    #: Per owner and hand: what it won or lost, in bets of one hand. A doubled hand counts twice.
    units: Mapping[int, tuple[float, ...]]
    #: Per owner and hand: was it doubled?
    doubled: Mapping[int, tuple[bool, ...]]


@dataclass(frozen=True, slots=True)
class Shuffle:
    """``shoe`` is finished and the cards are shuffled."""

    shoe: int


type Step = StartRound | Deal | Reveal | Decide | Decision | Split | ClearHand | EndRound | Shuffle
type Policy = Callable[[Decide], Action]


@dataclass(frozen=True, slots=True)
class HouseStyle:
    """Habits that differ between simulators and that a watcher must not trip over."""

    #: The dealer's first card is the face-down one.
    hole_card_first: bool = False
    #: Turn the hole card over even when every player has busted.
    show_hole_when_all_bust: bool = True
    #: Take a busted hand away at once instead of at the end of the round.
    clear_busted_hands: bool = False
    #: After a split deal the second card to both hands at once; otherwise when each hand's turn comes.
    split_hands_filled_together: bool = True
    #: Play the hands of a split from right to left.
    right_hand_first: bool = False


# -- Basic strategy for 4-8 decks, dealer stands on soft 17. --


def basic_strategy(asked: Decide) -> Action:
    """The usual chart, reduced to what is allowed right now."""
    values = tuple(c.value for c in asked.cards)
    total, soft = hand_total(values)
    up = 11 if asked.dealer.value == 1 else asked.dealer.value
    if Action.SPLIT in asked.options and _split(values[0], up):
        return Action.SPLIT
    if Action.DOUBLE in asked.options and _double(total, soft, up):
        return Action.DOUBLE
    if Action.HIT in asked.options and _hit(total, soft, up):
        return Action.HIT
    return Action.STAND


def _split(value: int, up: int) -> bool:
    return {
        1: True,
        2: 4 <= up <= 7,
        3: 4 <= up <= 7,
        6: 3 <= up <= 6,
        7: 2 <= up <= 7,
        8: True,
        9: up in (2, 3, 4, 5, 6, 8, 9),
    }.get(value, False)


def _double(total: int, soft: bool, up: int) -> bool:
    if soft:
        lowest = {13: 5, 14: 5, 15: 4, 16: 4, 17: 3, 18: 3}.get(total, 99)
        return lowest <= up <= 6
    return {9: 3 <= up <= 6, 10: 2 <= up <= 9, 11: 2 <= up <= 10}.get(total, False)


def _hit(total: int, soft: bool, up: int) -> bool:
    if soft:
        return total <= 17 or (total == 18 and up >= 9)
    if total <= 11:
        return True
    if total == 12:
        return not 4 <= up <= 6
    return total <= 16 and up >= 7


# -- The game --


class Game:
    """Plays round after round from real shoes. ``rounds`` or ``shoes`` of 0 mean no limit."""

    def __init__(
        self,
        rules: Rules,
        style: HouseStyle,
        *,
        seats: int = 0,
        my_place: int = 0,
        seed: int = 0,
        penetration_jitter: float = 0.05,
        shoes: int = 0,
        rounds: int = 0,
        policy: Policy = basic_strategy,
    ) -> None:
        if not 0 <= seats <= 3:
            raise ValueError("the table has room for 0 to 3 other players")
        self.rules = rules
        self.style = style
        others = list(range(1, seats + 1))
        #: Who is dealt to and plays in which order.
        self.order = [*others[:my_place], ME, *others[my_place:]]
        self._rng = random.Random(f"mock game {seed}")
        self._jitter = penetration_jitter
        self._max_shoes = shoes
        self._max_rounds = rounds
        self._policy = policy
        self._shoe: list[Card] = []
        self._cut = 0

    def steps(self) -> Generator[Step, Action | None, None]:
        shoe = round_number = 0
        while True:
            shoe += 1
            self._new_shoe()
            while len(self._shoe) > self._cut:
                if self._max_rounds and round_number >= self._max_rounds:
                    return
                round_number += 1
                yield StartRound(shoe, round_number)
                yield from self._round(shoe, round_number)
            yield Shuffle(shoe)
            if self._max_shoes and shoe >= self._max_shoes:
                return

    def _new_shoe(self) -> None:
        self._shoe = [Card(label, suit) for label in FACE_LABELS for suit in SUITS] * self.rules.decks
        self._rng.shuffle(self._shoe)
        share = self.rules.penetration + self._rng.uniform(-self._jitter, self._jitter)
        # The most a round can need, so that the shoe never runs dry in the middle of one.
        reserve = 12 * (len(self.order) + 1)
        self._cut = max(reserve, round(len(self._shoe) * (1 - min(max(share, 0.05), 1.0))))

    def _round(self, shoe: int, number: int) -> Generator[Step, Action | None, None]:
        hands: dict[int, list[list[Card]]] = {owner: [[]] for owner in self.order}
        dealer: list[Card] = []
        for turn in range(2):
            for owner in self.order:
                yield self._deal(owner, 0, hands[owner][0])
            hidden = (turn == 0) == self.style.hole_card_first
            yield self._deal(DEALER, 0, dealer, face_up=not hidden)
        hole, up = dealer if self.style.hole_card_first else dealer[::-1]

        if up.value in (1, 10) and _blackjack(dealer):
            yield Reveal(hole)
            yield self._end(shoe, number, self._results(hands, dealer, set()), set(), dealer_played=False)
            return

        busted: set[tuple[int, int]] = set()
        doubles: set[tuple[int, int]] = set()
        for owner in self.order:
            yield from self._play(owner, hands[owner], up, busted, doubles)

        alive = [
            hand
            for owner in self.order
            for n, hand in enumerate(hands[owner])
            if (owner, n) not in busted and not (_blackjack(hand) and len(hands[owner]) == 1)
        ]
        if alive or self.style.show_hole_when_all_bust:
            yield Reveal(hole)
        if alive:
            while hand_total([c.value for c in dealer])[0] < 17:
                yield self._deal(DEALER, 0, dealer)
        results = self._results(hands, dealer, busted)
        yield self._end(shoe, number, results, doubles, dealer_played=bool(alive))

    def _end(
        self,
        shoe: int,
        number: int,
        results: Mapping[int, tuple[str, ...]],
        doubles: set[tuple[int, int]],
        *,
        dealer_played: bool,
    ) -> EndRound:
        worth = {"win": 1.0, "lose": -1.0, "bust": -1.0, "push": 0.0}
        worth["blackjack"] = self.rules.blackjack_payout
        doubled = {owner: tuple((owner, n) in doubles for n in range(len(r))) for owner, r in results.items()}
        units = {
            owner: tuple(worth[r] * (2 if d else 1) for r, d in zip(outcome, doubled[owner], strict=True))
            for owner, outcome in results.items()
        }
        return EndRound(shoe, number, results, dealer_played, units, doubled)

    def _play(
        self,
        owner: int,
        hands: list[list[Card]],
        up: Card,
        busted: set[tuple[int, int]],
        doubles: set[tuple[int, int]],
    ) -> Generator[Step, Action | None, None]:
        step = -1 if self.style.right_hand_first else 1
        n = 0
        while 0 <= n < len(hands):
            hand = hands[n]
            if len(hand) == 1:
                yield self._deal_split(owner, n, hands)
            while True:
                asked = self._question(owner, n, hands, up)
                if asked.options == (Action.STAND,):
                    break
                action = self._policy(asked)
                if owner == ME:
                    action = (yield asked) or action
                    if action not in asked.options:
                        raise ValueError(f"{action} is not allowed here, only {asked.options}")
                    yield Decision(n, asked.cards, up, action, asked.from_split, asked.hands_in_play)
                if action is Action.STAND:
                    break
                if action is Action.SPLIT:
                    hands[n : n + 1] = [[hand[0]], [hand[1]]]
                    # Hands to the right have been played when the table starts there. They move up by one.
                    for marked in (busted, doubles):
                        moved = {(o, i + 1 if o == owner and i > n else i) for o, i in marked}
                        marked.clear()
                        marked.update(moved)
                    yield Split(owner, n)
                    if self.style.right_hand_first:
                        n += 1
                    hand = hands[n]
                    yield self._deal_split(owner, n, hands)
                    if self.style.split_hands_filled_together:
                        yield self._deal_split(owner, n + step, hands)
                    continue
                doubled = action is Action.DOUBLE
                if doubled:
                    doubles.add((owner, n))
                yield self._deal(owner, n, hand, doubled=doubled)
                if doubled:
                    break
            if hand_total([c.value for c in hand])[0] > 21:
                busted.add((owner, n))
                if self.style.clear_busted_hands:
                    yield ClearHand(owner, n)
            n += step

    def _deal_split(self, owner: int, n: int, hands: list[list[Card]]) -> Deal:
        """The second card of a hand that was split."""
        split_ace = hands[n][0].value == 1 and not self.rules.hit_split_aces
        return self._deal(owner, n, hands[n], split_ace=split_ace)

    def _question(self, owner: int, n: int, hands: list[list[Card]], up: Card) -> Decide:
        hand = tuple(hands[n])
        query = HandQuery(
            tuple(c.value for c in hand), up.value, full_shoe(self.rules.decks), len(hands) > 1, len(hands)
        )
        options = legal_actions(query, self.rules)
        if owner != ME:
            options = tuple(a for a in options if a is not Action.SPLIT)  # there is no room for their splits
        return Decide(owner, n, hand, up, options, len(hands) > 1, len(hands))

    def _deal(
        self,
        owner: int,
        n: int,
        hand: list[Card],
        *,
        face_up: bool = True,
        doubled: bool = False,
        split_ace: bool = False,
    ) -> Deal:
        card = self._shoe.pop()
        hand.append(card)
        return Deal(owner, n, card, face_up, doubled, split_ace)

    def _results(
        self, hands: dict[int, list[list[Card]]], dealer: list[Card], busted: set[tuple[int, int]]
    ) -> dict[int, tuple[str, ...]]:
        best = hand_total([c.value for c in dealer])[0]
        results = {}
        for owner, theirs in hands.items():
            outcome = []
            for n, hand in enumerate(theirs):
                total = hand_total([c.value for c in hand])[0]
                natural = _blackjack(hand) and len(theirs) == 1
                if (owner, n) in busted:
                    outcome.append("bust")
                elif natural and not _blackjack(dealer):
                    outcome.append("blackjack")
                elif _blackjack(dealer) and not natural:
                    outcome.append("lose")
                elif best > 21 or total > best:
                    outcome.append("win")
                else:
                    outcome.append("push" if total == best else "lose")
            results[owner] = tuple(outcome)
        return results


def _blackjack(hand: list[Card]) -> bool:
    return len(hand) == 2 and {c.value for c in hand} == {1, 10}
