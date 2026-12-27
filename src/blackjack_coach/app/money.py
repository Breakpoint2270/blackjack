"""The money: what each round came to, and what there is left to bet with.

Pure logic, without windows and without files. The app cannot place a bet, so it cannot know what was put down: it
takes the bet that it suggested, unless the user says otherwise. What a round came to is worked out from the cards
alone, and from nothing else. A round whose end the cards do not show is left out, and the panel says so.

The balance is not added up as the game goes along. It is worked out anew from the rounds that the game knows, so
that taking back a card, naming it right or answering a question about the shoe puts the money right, too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..interfaces import LastRound, Rules, SurrenderRule, hand_total


@dataclass(frozen=True, slots=True)
class Played:
    """One hand of mine, by the values of its cards."""

    cards: tuple[int, ...]
    doubled: bool = False
    surrendered: bool = False
    from_split: bool = False


#: Which cards a round had: mine and the dealer's, by value.
type Cards = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class MyRound:
    """A round in which I had cards."""

    #: The ids of my cards, which tell the round apart from all others.
    ids: tuple[int, ...]
    hands: tuple[Played, ...]
    dealer: tuple[int, ...]
    insured: bool = False
    #: It is the present round: more cards may come.
    open: bool = False


# -- What a round came to --


def result(hands: Sequence[Played], dealer: Sequence[int], insured: bool, rules: Rules) -> float | None:
    """In bets: 1.5 for a blackjack at 3 to 2, -2 for a lost double. None if the cards do not say."""
    if not hands:
        return None
    total = 0.0
    for hand in hands:
        value = _hand_result(hand, dealer, rules)
        if value is None:
            return None
        total += value
    if insured:
        blackjack = _dealer_has_blackjack(dealer)
        if blackjack:
            total += 1.0  # half a bet, paid 2 to 1
        elif len(dealer) >= 2 or (rules.dealer_peeks and any(_was_played(h) for h in hands)):
            total -= 0.5
        else:
            return None
    return total


def _hand_result(hand: Played, dealer: Sequence[int], rules: Rules) -> float | None:
    bets = 2.0 if hand.doubled else 1.0
    if hand.surrendered:
        if rules.surrender is SurrenderRule.LATE and not rules.dealer_peeks:
            # The dealer looks only at the end, and with a blackjack nothing is given back.
            if _could_have_blackjack(dealer):
                return None
            return -1.0 if _dealer_has_blackjack(dealer) else -0.5
        return -0.5
    total = hand_total(hand.cards)[0]
    if total > 21:
        return -bets
    if len(hand.cards) < 2:
        return None
    if len(hand.cards) == 2 and total == 21 and not hand.from_split:
        if _dealer_has_blackjack(dealer):
            return 0.0
        return None if _could_have_blackjack(dealer) else rules.blackjack_payout
    if _dealer_has_blackjack(dealer):
        return (
            -1.0 if rules.dealer_peeks else -bets
        )  # where the dealer peeks, nothing was added to the bet yet
    if not _dealer_is_done(dealer, rules):
        return None
    theirs = hand_total(dealer)[0]
    if theirs > 21 or total > theirs:
        return bets
    return -bets if total < theirs else 0.0


def _dealer_has_blackjack(dealer: Sequence[int]) -> bool:
    return len(dealer) >= 2 and {dealer[0], dealer[1]} == {1, 10}


def _could_have_blackjack(dealer: Sequence[int]) -> bool:
    """The hidden card has not been seen, and it might be the one."""
    return not dealer or (len(dealer) == 1 and dealer[0] in (1, 10))


def _dealer_is_done(dealer: Sequence[int], rules: Rules) -> bool:
    if len(dealer) < 2:
        return False
    total, soft = hand_total(dealer)
    return total > 17 or (total == 17 and not (soft and rules.hit_soft_17))


def _was_played(hand: Played) -> bool:
    """A move was made, which the dealer allows only after finding no blackjack."""
    return len(hand.cards) > 2 or hand.from_split or hand.doubled or hand.surrendered


# -- The balance --


class Bankroll:
    """Feed it the bet that is suggested (``offer``) and the rounds that the game knows (``follow``).

    ``counted``: the round that was counted last before the app was closed. It may still lie on the table when the
    app starts to watch again, and it must not be counted a second time.
    """

    def __init__(self, balance: float, *, min_bet: float, counted: Cards | None = None) -> None:
        self._loaded = counted  # None once the first round seen can no longer be that one
        self._old: set[int] = set()  # ids of cards of a round that is a part of the balance already
        self.min_bet = min_bet
        self._base = balance  # without the rounds that can still change
        self._rounds: tuple[MyRound, ...] = ()
        self._rules = Rules()
        self._stakes: dict[int, float] = {}  # by the id of a card of mine in that round
        self._offer = 0.0  # suggested for the next round, 0 to sit out
        self._said: float | None = None  # what the user says the next round's bet is

    @property
    def balance(self) -> float:
        return self._base + sum(self._money(r) for r in self._rounds)

    @property
    def on_a_round(self) -> bool:
        """Cards of mine are on the table."""
        return bool(self._rounds) and self._rounds[-1].open

    @property
    def stake(self) -> float:
        """What I am taken to have on the present round, or will put on the next one. 0: nothing."""
        if self.on_a_round:
            return self._stake(self._rounds[-1])
        return self._offer if self._said is None else self._said

    @property
    def last(self) -> LastRound | None:
        """The newest round whose end has come."""
        for played in reversed(self._rounds):
            if self._old.intersection(played.ids):
                continue
            units = result(played.hands, played.dealer, played.insured, self._rules)
            if units is None and played.open:
                continue
            stake = self._stake(played)
            return LastRound(None if units is None else units * stake, stake)
        return None

    @property
    def counted(self) -> Cards | None:
        """The cards of the newest round that is a part of the balance, to be told apart after a restart."""
        for played in reversed(self._rounds):
            if result(played.hands, played.dealer, played.insured, self._rules) is not None:
                return _cards_of(played)
        return self._loaded

    def offer(self, stake: float) -> None:
        """The panel suggests this bet for the next round. 0: sit it out."""
        self._offer = stake

    def say(self, stake: float) -> None:
        """The user names the bet: of the present round, or of the next one."""
        if self.on_a_round:
            self._stakes.update(dict.fromkeys(self._rounds[-1].ids, stake))
        else:
            self._said = stake

    def correct(self, balance: float) -> None:
        """This is what there is now. Rounds that turn out otherwise later still count the difference."""
        self._base = balance - sum(self._money(r) for r in self._rounds)

    def follow(self, rounds: Sequence[MyRound], rules: Rules, *, forgotten: Sequence[MyRound] = ()) -> None:
        """``rounds``: all that the game knows and could still change its mind about, oldest first.
        ``forgotten``: those that it cannot change any more, from now on a part of the balance.
        """
        self._rules = rules
        self._look_for_the_old_round(rounds)
        for played in (*forgotten, *rounds):
            self._take_stake(played)
        self._base += sum(self._money(r) for r in forgotten)
        self._rounds = tuple(rounds)

    def _look_for_the_old_round(self, rounds: Sequence[MyRound]) -> None:
        """Cards from the screen have ids above 0. What is typed in after a start was never counted."""
        if self._loaded is None or not rounds:
            return
        first = rounds[0]
        if all(i > 0 for i in first.ids) and _cards_of(first) == self._loaded:
            self._old.update(first.ids)
        if len(rounds) > 1:
            self._loaded = None

    def _take_stake(self, played: MyRound) -> None:
        stake = next((self._stakes[i] for i in played.ids if i in self._stakes), None)
        if stake is None:
            stake = self._offer if self._said is None else self._said
            stake = stake or self.min_bet  # cards of mine were dealt, so something was bet
            self._said = None
        self._stakes.update(dict.fromkeys(played.ids, stake))

    def _stake(self, played: MyRound) -> float:
        return self._stakes[played.ids[0]]

    def _money(self, played: MyRound) -> float:
        if self._old.intersection(played.ids):
            return 0.0
        units = result(played.hands, played.dealer, played.insured, self._rules)
        return 0.0 if units is None else units * self._stake(played)


def _cards_of(played: MyRound) -> Cards:
    mine = sorted(card for hand in played.hands for card in hand.cards)
    return tuple(mine), tuple(sorted(played.dealer))
