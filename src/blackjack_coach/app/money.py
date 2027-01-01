"""The money: what each round came to, and what there is left to bet with.

Pure logic, without windows and without files. The app cannot place a bet, so it cannot know what was put down: it
takes the bet that it suggested, unless the user says otherwise. What a round came to is worked out from the cards
alone, and from nothing else. A round whose end the cards do not show is left out, and the panel says so.

The balance is not added up as the game goes along. It is worked out anew from the rounds that the game knows, so
that taking back a card, naming it right or answering a question about the shoe puts the money right, too.

For the session report, every round is also known by what its bet was worth when it was made (``played``).
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ..interfaces import Action, EdgeEstimate, LastRound, PlayedRound, Rules, SurrenderRule, hand_total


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

    #: The ids of my cards, which tell the round apart from all others. Those that they have had before, or for a while,
    #: are among them.
    ids: tuple[int, ...]
    hands: tuple[Played, ...]
    dealer: tuple[int, ...]
    insured: bool = False
    #: It is the present round: more cards may come.
    open: bool = False
    #: All of my cards in it were entered after it had ended.
    added_later: bool = False
    #: A surrender or a double that is taken for granted: the cards do not show it, and the user has not said.
    assumed: Action | None = None
    #: Which one it is: the shoe since the start, and the round in it.
    shoe: int = 1
    number: int = 1


# -- What a round came to --


def result(hands: Sequence[Played], dealer: Sequence[int], insured: bool, rules: Rules) -> float | None:
    """In bets: 1.5 for a blackjack at 3 to 2, -2 for a lost double. None if the cards do not say."""
    if not hands:
        return None
    blackjack = _dealer_has_blackjack(dealer)
    if blackjack and rules.dealer_peeks and all(h.from_split and len(h.cards) < 2 for h in hands):
        # The dealer had looked before I could split, so it is one hand still.
        hands = (Played(tuple(card for h in hands for card in h.cards)),)
    total = 0.0
    for hand in hands:
        value = _hand_result(hand, dealer, rules)
        if value is None:
            return None
        total += value
    if insured:
        if blackjack:
            total += 1.0  # half a bet, paid 2 to 1
        elif len(dealer) >= 2 or (rules.dealer_peeks and any(_was_played(h, rules) for h in hands)):
            total -= 0.5
        else:
            return None
    return total


def _hand_result(hand: Played, dealer: Sequence[int], rules: Rules) -> float | None:
    bets = 2.0 if hand.doubled else 1.0
    if hand.surrendered:
        if rules.surrender is SurrenderRule.LATE:
            # With a blackjack nothing is given back, whether the dealer looks for it first or only at the end.
            if _dealer_has_blackjack(dealer):
                return -1.0
            if not rules.dealer_peeks and _could_have_blackjack(dealer):
                return None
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
    """With more than two cards it is none, whatever the first two: one that was added later stands at the end."""
    return len(dealer) == 2 and set(dealer) == {1, 10}


def _could_have_blackjack(dealer: Sequence[int]) -> bool:
    """The hidden card has not been seen, and it might be the one."""
    return not dealer or (len(dealer) == 1 and dealer[0] in (1, 10))


def _dealer_is_done(dealer: Sequence[int], rules: Rules) -> bool:
    if len(dealer) < 2:
        return False
    total, soft = hand_total(dealer)
    return total > 17 or (total == 17 and not (soft and rules.hit_soft_17))


def _was_played(hand: Played, rules: Rules) -> bool:
    """A move was made, which the dealer allows only after finding no blackjack. An early surrender is none."""
    surrendered = hand.surrendered and rules.surrender is not SurrenderRule.EARLY
    return len(hand.cards) > 2 or hand.from_split or hand.doubled or surrendered


# -- The balance --


@dataclass(frozen=True, slots=True)
class Asked:
    """Which round a question about the bet was about, for an answer that may come after the game has gone on."""

    on_table: frozenset[int]  # ids of my cards on the table; empty if the question was about the next round
    cards: Cards  # of that round
    known: frozenset[int]  # ids of my cards in all the rounds until then


@dataclass(frozen=True, slots=True)
class _Gone:
    """A round that is gone, for the one that takes its place."""

    stake: float
    named: bool  # by the user
    odds: EdgeEstimate | None
    cards: Cards


class Bankroll:
    """Feed it the bet that is suggested before a round is dealt (``offer``), what cards are on the table
    (``round_is``), and the rounds that the game knows (``follow``).

    ``counted``: the round that was counted last before the app was closed. It may still lie on the table when the
    app starts to watch again, and it must not be counted a second time.

    A round is told apart from all others by the ids of my cards in it, of which no two rounds share one. These change
    when cards are taken back and entered again, so the bet of a round that is gone is held ready for the one that takes
    its place. And a round may turn out to be the one before it, which a window had only covered. Then that one has the
    ids of both.
    """

    def __init__(self, balance: float, *, min_bet: float, counted: Cards | None = None) -> None:
        self._loaded = counted  # None once the first round seen can no longer be that one
        self._old: set[int] = set()  # ids of cards of a round that is a part of the balance already
        self.min_bet = min_bet
        self._base = balance  # without the rounds that can still change
        self._rounds: tuple[MyRound, ...] = ()
        self._rules = Rules()
        # What is known of a round, by the id of a card of mine in it.
        self._stakes: dict[int, float] = {}
        self._odds_of: dict[int, EdgeEstimate | None] = {}  # when it was dealt
        self._rules_of: dict[int, Rules] = {}  # those it is played by, which are the ones it is settled by
        self._named: dict[int, int] = {}  # when the user has named the bet of it, as a running number
        self._now = itertools.count()
        self._named_before: set[int] = set()  # and those of a round that had not begun when they did
        #: Suggested for the round on the table, or else for the next one; 0 to sit out. And the odds behind it.
        self._offer: tuple[float, EdgeEstimate | None] = (0.0, None)
        #: For each round that has begun, by the id of its first card.
        self._offers: dict[int, tuple[float, EdgeEstimate | None]] = {}
        self._said: float | None = None  # what the user says the next round's bet is
        self._taken_back: _Gone | None = None
        self._after_empty = False  # the next round that is seen follows a table without a card
        self._settled: list[PlayedRound] = []  # the rounds that cannot change any more
        #: How many decisions were judged, how many were not the best, what they gave up, and how many were not judged,
        #: by shoe and round.
        self._judged: dict[tuple[int, int], tuple[int, int, float, int]] = {}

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
        return self._offer[0] if self._said is None else self._said

    @property
    def played(self) -> tuple[PlayedRound, ...]:
        """The rounds since the start that are over, oldest first. What they won or lost is what the balance has
        gained or lost by them."""
        return (*self._settled, *self._listed(self._rounds))

    def _listed(self, rounds: Sequence[MyRound]) -> list[PlayedRound]:
        listed = []
        for played in rounds:
            units, stake, odds = self._units(played), self._stake(played), self._odds_of[played.ids[0]]
            if self._old.intersection(played.ids) or (units is None and played.open):
                continue
            net = None if units is None else units * stake
            edge, variance = (None, None) if odds is None else (odds.edge, odds.variance)
            judged = self._judged.get((played.shoe, played.number), (0, 0, 0.0, 0))
            listed.append(PlayedRound(played.shoe, played.number, stake, net, edge, variance, *judged))
        return listed

    @property
    def last(self) -> LastRound | None:
        """The newest round whose end has come."""
        for played in reversed(self._rounds):
            if self._old.intersection(played.ids):
                continue
            units = self._units(played)
            if units is None and played.open:
                continue
            stake = self._stake(played)
            return LastRound(None if units is None else units * stake, stake, played.assumed)
        return None

    @property
    def counted(self) -> Cards | None:
        """The cards of the newest round that is a part of the balance, to be told apart after a restart."""
        for played in reversed(self._rounds):
            if self._units(played) is not None:
                return _cards_of(played)
        return self._loaded

    def offer(self, stake: float, odds: EdgeEstimate | None = None) -> None:
        """The panel suggests this bet for the next round, by these odds. 0: sit it out."""
        self._offer = stake, odds

    def round_is(self, ids: Sequence[int]) -> None:
        """The round on the table has these cards, whoever got them: all the ids that they have had, in the order of the
        deal. None: the next round has not begun.

        I bet before the first card is dealt. So what was suggested then holds for the round, also if it seemed to be
        over for a while because something covered the table.
        """
        if ids:
            first = next((i for i in self._offers if i in ids), ids[0])
            self._offer = self._offers.setdefault(first, self._offer)

    def about(self) -> Asked:
        """What a question about the bet is about right now."""
        known = frozenset(i for played in self._rounds for i in played.ids)
        if not self.on_a_round:
            return Asked(frozenset(), ((), ()), known)
        present = self._rounds[-1]
        return Asked(frozenset(present.ids), _cards_of(present), known)

    def say(self, stake: float, asked: Asked | None = None) -> None:
        """The user names the bet: of the round that was on the table when they were asked, or of the next one."""
        asked = asked or self.about()
        newer = [r for r in self._rounds if asked.known.isdisjoint(r.ids)]
        if asked.on_table:
            of_it = [r for r in self._rounds if asked.on_table.intersection(r.ids)]
            of_it = of_it or [r for r in newer if _holds(r, asked.cards)]  # counted anew meanwhile
        else:
            of_it = newer
        if of_it:
            self._name(of_it[0], stake)
        else:
            self._said = stake

    def correct(self, balance: float) -> None:
        """This is what there is now. Rounds that turn out otherwise later still count the difference."""
        self._base = balance - sum(self._money(r) for r in self._rounds)

    def judge(
        self,
        shoe: int,
        number: int,
        *,
        moves: int = 0,
        mistakes: int = 0,
        ev_lost: float = 0.0,
        unjudged: int = 0,
    ) -> None:
        """What is known by now of my decisions in this round: how many were judged, how many of them were not the best,
        what those gave up, in bets, and how many were not judged."""
        key = (shoe, number)
        self._judged[key] = moves, mistakes, ev_lost, unjudged
        self._settled = [
            replace(r, moves=moves, mistakes=mistakes, ev_lost=ev_lost, unjudged=unjudged)
            if (r.shoe, r.number) == key
            else r
            for r in self._settled
        ]

    def forget(self, shoe: int, number: int) -> None:
        """What is known of my decisions in this round is wrong."""
        moves, _, _, unjudged = self._judged.get((shoe, number), (0, 0, 0.0, 0))
        self.judge(shoe, number, unjudged=moves + unjudged)

    def table_was_empty(self) -> None:
        """A table without a card was seen. A round that was counted before can only come back as a whole, when
        what hid it is gone. Cards that arrive one by one belong to a new round, however alike."""
        self._after_empty = True

    def follow(self, rounds: Sequence[MyRound], rules: Rules, *, forgotten: Sequence[MyRound] = ()) -> None:
        """``rounds``: all that the game knows and could still change its mind about, oldest first.
        ``forgotten``: those that it cannot change any more, from now on a part of the balance.
        """
        self._rules = rules
        self._look_for_the_old_round(rounds)
        self._part_the_bets((*forgotten, *rounds))
        self._free_the_bet_for_the_next_round((*forgotten, *rounds))
        self._hold_the_bets_of_rounds_gone((*forgotten, *rounds))
        for played in (*forgotten, *rounds):
            self._take_stake(played)
            self._take_rules(played, rules)
        self._base += sum(self._money(r) for r in forgotten)
        self._settled += self._listed(forgotten)
        self._rounds = tuple(rounds)

    def _look_for_the_old_round(self, rounds: Sequence[MyRound]) -> None:
        """Cards from the screen have ids above 0. What is typed in after a start was never counted."""
        if self._loaded is None or not rounds:
            return
        first = rounds[0]
        mine, dealer = _cards_of(first)
        counted_mine, counted_dealer = self._loaded
        # The dealer may have turned over more cards since.
        same = mine == counted_mine and not Counter(counted_dealer) - Counter(dealer)
        if same and all(i > 0 for i in first.ids):
            self._old.update(first.ids)
        if len(rounds) > 1 or (self._after_empty and not same):
            self._loaded = None
        self._after_empty = False

    def _part_the_bets(self, known: Sequence[MyRound]) -> None:
        """A round may turn out to be two, when the user says that another one lay on the table. What is known of it holds
        for the first. The other gets a bet like any round that begins."""
        for played in self._rounds:
            of_it = [r for r in known if not set(r.ids).isdisjoint(played.ids)]
            for i in (i for other in of_it[1:] for i in other.ids):
                for what in (self._stakes, self._odds_of, self._named, self._rules_of):
                    what.pop(i, None)

    def _free_the_bet_for_the_next_round(self, known: Sequence[MyRound]) -> None:
        """A round may turn out to be a part of the one before. What was named before it seemed to begin is still for the
        next one."""
        for played in known:
            _, *parts = [r for r in self._rounds if not set(r.ids).isdisjoint(played.ids)] or [played]
            for part in parts:
                if self._named_before.isdisjoint(part.ids):
                    continue
                if self._said is None:
                    self._said = self._stake(part)
                for i in part.ids:
                    self._named.pop(i, None)
                    self._stakes.pop(i, None)

    def _hold_the_bets_of_rounds_gone(self, known: Sequence[MyRound]) -> None:
        """A wrong card was taken back, or the user has entered the round anew."""
        ids = {i for played in known for i in played.ids}
        present = {i for played in known if played.open for i in played.ids}
        goes_on = any(not played.open and present.intersection(played.ids) for played in self._rounds)
        for played in self._rounds:
            if not ids.isdisjoint(played.ids):
                continue
            named = self._named_last(played) is not None
            if named and played.open:
                if self._said is None:
                    self._said = self._stake(played)  # theirs, so it goes to the next round that is entered
            elif not (goes_on or played.open):
                # Else it was a part of the round before, which is not over after all, or it has not been played yet:
                # then what was suggested last holds.
                odds = self._odds_of[played.ids[0]]
                self._taken_back = _Gone(self._stake(played), named, odds, _cards_of(played))

    def _take_stake(self, played: MyRound) -> None:
        # What the user has named holds, and of two such bets the newer one.
        named = self._named_last(played)
        stake = next((self._stakes[i] for i in (named, *played.ids) if i in self._stakes), None)
        odds = next((self._odds_of[i] for i in played.ids if i in self._odds_of), None)
        if stake is None:
            gone, self._taken_back = self._taken_back, None
            # The same cards again are the same round, and what was bet on it has not changed. A round that is
            # being put right afterwards is known by the dealer's cards, which stay.
            again = gone is not None and (
                _holds(played, gone.cards) or (played.added_later and _cards_of(played)[1] == gone.cards[1])
            )
            offered, odds = (gone.stake, gone.odds) if again else self._offer
            self._odds_of.update(dict.fromkeys(played.ids, odds))
            if self._said is not None and not played.added_later:  # what was said is about a round to come
                self._name(played, self._said)
                self._named_before, self._said = set(played.ids), None
                return
            if again and gone.named:
                self._name(played, gone.stake)
                return
            stake = offered or self.min_bet  # cards of mine were dealt, so something was bet
        elif named is not None:
            self._named.update(dict.fromkeys(played.ids, self._named[named]))
        self._odds_of.update(dict.fromkeys(played.ids, odds))
        self._stakes.update(dict.fromkeys(played.ids, stake))

    def _name(self, played: MyRound, stake: float) -> None:
        self._stakes.update(dict.fromkeys(played.ids, stake))
        self._named.update(dict.fromkeys(played.ids, next(self._now)))
        self._named_before.difference_update(played.ids)

    def _named_last(self, played: MyRound) -> int | None:
        """The card of mine in it that has the bet which the user named last."""
        return max((i for i in played.ids if i in self._named), key=self._named.__getitem__, default=None)

    def _take_rules(self, played: MyRound, rules: Rules) -> None:
        """The present round follows the rules as they are now; one that is over keeps those it ended with."""
        kept = next((self._rules_of[i] for i in played.ids if i in self._rules_of), None)
        self._rules_of.update(dict.fromkeys(played.ids, rules if played.open or kept is None else kept))

    def _stake(self, played: MyRound) -> float:
        return self._stakes[played.ids[0]]

    def _units(self, played: MyRound) -> float | None:
        """What a round came to, in bets."""
        rules = self._rules_of.get(played.ids[0], self._rules)
        return result(played.hands, played.dealer, played.insured, rules)

    def _money(self, played: MyRound) -> float:
        if self._old.intersection(played.ids):
            return 0.0
        units = self._units(played)
        return 0.0 if units is None else units * self._stake(played)


def _cards_of(played: MyRound) -> Cards:
    mine = sorted(card for hand in played.hands for card in hand.cards)
    return tuple(mine), tuple(sorted(played.dealer))


def _holds(played: MyRound, cards: Cards) -> bool:
    """Are all of my cards of another round among those of this one?"""
    return not Counter(cards[0]) - Counter(_cards_of(played)[0])
