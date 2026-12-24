"""The state of the game: what has been seen, which hands are on the table, what is still to decide.

Pure logic. No threads, no windows, no clock, no maths engine. It keeps a journal of everything that
happened and works out the current state by replaying the journal since the last shuffle. That makes undo
and corrections exact: remove or change one entry and replay.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

import numpy as np

from ..interfaces import (
    LABEL_TO_VALUE,
    Action,
    AddCard,
    Advice,
    AnswerShuffle,
    CardQuestion,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    CardView,
    CorrectCard,
    Counts,
    DecisionRecord,
    HandQuery,
    HandsLayout,
    HandView,
    NewRound,
    NextHand,
    ReportAction,
    Rules,
    SetTarget,
    Shuffle,
    ShuffleQuestion,
    ShuffleSeen,
    Source,
    StartNewRound,
    TableEvent,
    Undo,
    UserCommand,
    Zone,
    full_shoe,
    hand_total,
    legal_actions,
    running_count,
    true_count,
    value_label,
)

#: Ask about a missed shuffle once this much more of the shoe than expected has been dealt.
PENETRATION_MARGIN = 0.25
#: Questions about cards older than this many rounds are dropped; the best guess stays.
QUESTION_LIFETIME = 2


# -- Journal entries. Table events are stored as they are; these are the additional ones. --


@dataclass(frozen=True, slots=True)
class _Moved:
    """The user moved on to another split hand."""

    to: int


@dataclass(frozen=True, slots=True)
class _Reported:
    action: Action


@dataclass(frozen=True, slots=True)
class _Confirmed:
    """The user named the card. ``label`` None: not a card."""

    card_id: int
    label: str | None


type _Entry = (
    CardSeen
    | CardRelabelled
    | CardRetracted
    | HandsLayout
    | NewRound
    | ShuffleSeen
    | _Moved
    | _Reported
    | _Confirmed
)


# -- Working state while replaying --


@dataclass(slots=True)
class _Card:
    event: CardSeen
    label: str
    unsure: bool
    round: int

    @property
    def value(self) -> int:
        return LABEL_TO_VALUE[self.label]


@dataclass(slots=True)
class _Hand:
    cards: list[int]
    from_split: bool = False
    #: The user's move on the current cards, if reported.
    reported: Action | None = None
    #: No more moves on this hand (stood, doubled, surrendered).
    closed: bool = False


@dataclass(frozen=True, slots=True)
class Draft:
    """A decision that was made; its cost is filled in once the engine's numbers are there."""

    round: int
    hand: int
    query: HandQuery
    chosen: Action | None  # None: insurance was possible and nothing was reported
    reported: bool
    insurance: bool = False


@dataclass(slots=True)
class _Replay:
    rules: Rules
    manual: bool
    cards: dict[int, _Card] = field(default_factory=dict)
    seen: list[int] = field(default_factory=lambda: [0] * 10)
    round: int = 1
    hands: list[_Hand] = field(default_factory=list)
    dealer: list[int] = field(default_factory=list)
    others: list[int] = field(default_factory=list)
    active: int = 0
    drafts: list[Draft] = field(default_factory=list)
    #: Drafts of finished rounds by round number.
    finished: dict[int, list[Draft]] = field(default_factory=dict)

    # .. what is known ..

    @property
    def unseen(self) -> Counts:
        full = full_shoe(self.rules.decks)
        return tuple(max(0, f - s) for f, s in zip(full, self.seen, strict=True))  # type: ignore[return-value]

    @property
    def overdrawn(self) -> int | None:
        """A value of which more cards were seen than the shoe holds."""
        full = full_shoe(self.rules.decks)
        for value, (f, s) in enumerate(zip(full, self.seen, strict=True), start=1):
            if s > f:
                return value
        return None

    def values(self, ids: Iterable[int]) -> tuple[int, ...]:
        return tuple(self.cards[i].value for i in ids)

    @property
    def dealer_up(self) -> int | None:
        return self.cards[self.dealer[0]].value if self.dealer else None

    @property
    def dealer_playing(self) -> bool:
        """The hole card is face up, so the player's decisions are over."""
        return len(self.dealer) >= 2

    def query(self, hand: _Hand) -> HandQuery | None:
        up = self.dealer_up
        if up is None or len(hand.cards) < 2:
            return None
        return HandQuery(self.values(hand.cards), up, self.unseen, hand.from_split, max(1, len(self.hands)))

    def status(self, hand: _Hand) -> str:
        cards = self.values(hand.cards)
        total, _ = hand_total(cards)
        if total > 21:
            return "bust"
        if len(cards) == 2 and total == 21 and not hand.from_split:
            return "blackjack"
        if total == 21:
            return "21"
        if hand.closed or self.dealer_playing:
            return "done"
        if len(cards) < 2 or self.dealer_up is None:
            return "waiting"
        query = self.query(hand)
        if query is not None and legal_actions(query, self.rules) == (Action.STAND,):
            return "done"  # split aces with their one card
        return "playing"

    def open(self, hand: _Hand) -> bool:
        return self.status(hand) in ("playing", "waiting")

    # .. what happened ..

    def apply(self, entry: _Entry) -> None:
        match entry:
            case CardSeen():
                self._card(entry)
            case CardRelabelled(card_id=i, label=label):
                self._relabel(i, label, sure=True)
            case _Confirmed(card_id=i, label=None) | CardRetracted(card_id=i):
                self._retract(i)
            case _Confirmed(card_id=i, label=label):
                self._relabel(i, label, sure=True)
            case HandsLayout(hands=groups):
                self._layout(groups)
            case NewRound():
                self._end_round()
            case _Reported(action=action):
                self._report(action)
            case _Moved(to=to):
                self.active = to
            case _:
                raise TypeError(f"unexpected journal entry {entry!r}")

    def _card(self, e: CardSeen) -> None:
        card = _Card(e, e.label, e.needs_confirmation, self.round)
        if e.zone is Zone.PLAYER:
            self._player_card(e, card)
        else:
            if e.zone is Zone.DEALER and len(self.dealer) == 1:
                self._dealer_turns_over(card)
            self.cards[e.card_id] = card
            self.seen[card.value - 1] += 1
            (self.dealer if e.zone is Zone.DEALER else self.others).append(e.card_id)

    def _player_card(self, e: CardSeen, card: _Card) -> None:
        if not self.hands:
            self.hands.append(_Hand([]))
            self.active = 0
        joined = next((n for n, h in enumerate(self.hands) if e.joins in h.cards), self.active)
        self.active = min(joined, len(self.hands) - 1)
        hand = self.hands[self.active]
        doubled = hand.reported is Action.DOUBLE
        if len(hand.cards) >= 2 and self.status(hand) == "playing":
            self._decide(hand, Action.HIT)
        self.cards[e.card_id] = card
        self.seen[card.value - 1] += 1
        hand.cards.append(e.card_id)
        hand.reported = None
        hand.closed = hand.closed or doubled
        self._advance()

    def _advance(self) -> None:
        """After a split, move to the next hand that still needs cards."""
        if not self.manual or len(self.hands) < 2 or self.open(self.hands[self.active]):
            return
        for step in range(1, len(self.hands)):
            i = (self.active + step) % len(self.hands)
            if self.open(self.hands[i]):
                self.active = i
                return

    def _dealer_turns_over(self, hole: _Card) -> None:
        """The dealer's second card appears: every hand still open has been stood on."""
        blackjack = {self.dealer_up, hole.value} == {1, 10}
        for hand in self.hands:
            if self.status(hand) != "playing":
                continue
            if blackjack and self.rules.dealer_peeks and not hand.from_split and len(hand.cards) == 2:
                # The round ended on the peek. The player never got to decide.
                continue
            self._decide(hand, Action.STAND)

    def _relabel(self, card_id: int, label: str, *, sure: bool) -> None:
        card = self.cards.get(card_id)
        if card is None:
            return  # from before the last shuffle
        self.seen[card.value - 1] -= 1
        card.label = label
        card.unsure = card.unsure and not sure
        self.seen[card.value - 1] += 1

    def _retract(self, card_id: int) -> None:
        card = self.cards.pop(card_id, None)
        if card is None:
            return
        self.seen[card.value - 1] -= 1
        for pile in (self.dealer, self.others, *(h.cards for h in self.hands)):
            if card_id in pile:
                pile.remove(card_id)
        self.hands = [h for h in self.hands if h.cards]
        self.active = min(self.active, max(0, len(self.hands) - 1))

    def _layout(self, groups: tuple[tuple[int, ...], ...]) -> None:
        mine = {i for h in self.hands for i in h.cards}
        known = [[i for i in g if i in mine] for g in groups]
        known = [g for g in known if g]
        if not known:
            return
        placed = {i for g in known for i in g}
        first_two = sorted(mine)[:2]
        pair = len(first_two) == 2 and len(set(self.values(first_two))) == 1
        if len(known) > 1 and not pair:
            # Cards laid out with gaps, not a split.
            known = [[i for h in self.hands for i in h.cards if i in placed]]
        if len(known) > len(self.hands):
            splitting = self.hands[self.active] if self.active < len(self.hands) else self.hands[0]
            for hand in self.hands:
                if len(hand.cards) == 2 and not any(set(hand.cards) <= set(g) for g in known):
                    splitting = hand
            if len(splitting.cards) == 2 and self.status(splitting) == "playing":
                self._decide(splitting, Action.SPLIT)
        was = {h.cards[0]: h for h in self.hands if h.cards}
        split = len(known) > 1
        hands = []
        for g in known:
            old = next((was[i] for i in g if i in was), None)
            if old is not None and old.cards == g:
                hands.append(old)
                old.from_split = split
            else:
                hands.append(_Hand(g, from_split=split, closed=bool(old and old.closed and old.from_split)))
        # Cards typed in by hand are not in the tracker's layout: keep them with the hand they were in.
        for number, hand in enumerate(self.hands):
            for i in hand.cards:
                if i not in placed:
                    hands[min(number, len(hands) - 1)].cards.append(i)
        newest = max(placed)
        self.hands = hands
        self.active = next(n for n, h in enumerate(hands) if newest in h.cards or n == len(hands) - 1)
        if not self.open(hands[self.active]):
            self.active = next((n for n, h in enumerate(hands) if self.open(h)), self.active)

    def _report(self, action: Action) -> None:
        if not self.hands:
            return
        self.active = min(self.active, len(self.hands) - 1)
        hand = self.hands[self.active]
        query = self.query(hand)
        if action is Action.INSURANCE:
            if query is not None and query.dealer_up == 1 and len(hand.cards) == 2 and not hand.from_split:
                self.drafts.append(
                    Draft(self.round, self.active, query, Action.INSURANCE, True, insurance=True)
                )
            return
        if query is None or self.status(hand) != "playing" or action not in legal_actions(query, self.rules):
            return
        self._decide(hand, action, reported=True)
        hand.reported = action
        if action in (Action.STAND, Action.SURRENDER):
            hand.closed = True
            self._advance()
        elif action is Action.SPLIT and self.manual:
            first, second = hand.cards
            here = self.hands.index(hand)
            self.hands[here : here + 1] = [_Hand([first], from_split=True), _Hand([second], from_split=True)]
            self.active = here

    def _decide(self, hand: _Hand, action: Action, *, reported: bool = False) -> None:
        """Write down a decision, unless the user has already reported it for these cards."""
        if hand.reported is not None:
            return
        query = self.query(hand)
        if query is not None:
            self.drafts.append(Draft(self.round, self.hands.index(hand), query, action, reported))

    def _end_round(self) -> None:
        if not (self.hands or self.dealer or self.others):
            return
        for hand in self.hands:
            if not self.dealer_playing and self.status(hand) == "playing":
                self._decide(hand, Action.STAND)
        insured = [d for d in self.drafts if d.insurance]
        first = next((d for d in self.drafts if not d.insurance and not d.query.from_split), None)
        if first is not None and first.query.dealer_up == 1 and len(first.query.cards) == 2 and not insured:
            self.drafts.insert(0, Draft(self.round, 0, first.query, None, False, insurance=True))
        self.finished[self.round] = self.drafts
        self.drafts = []
        self.hands, self.dealer, self.others, self.active = [], [], [], 0
        self.round += 1


class GameSession:
    """Feed it events and commands with ``handle``; read the current state from its properties."""

    def __init__(self, rules: Rules, *, manual: bool, auto_target: bool = True) -> None:
        self.rules = rules
        self.manual = manual
        self.auto_target = auto_target
        self._journal: list[_Entry] = []
        self._target: Zone | None = None  # set by the user; None follows the deal
        self._next_id = -1  # typed cards get negative ids, the tracker's are positive
        self._shuffle_question: ShuffleQuestion | None = None
        self._asked_until = 0  # do not ask about a missed shuffle again before this many cards
        self._collected: set[tuple[int, int]] = set()  # (shoe, round) whose decisions were handed out
        self._state = _Replay(rules, manual)

    # .. input ..

    def handle(self, item: TableEvent | UserCommand) -> None:
        match item:
            case CardSeen():
                self._add(item)
            case CardRelabelled() | CardRetracted() | HandsLayout():
                self._add(item)
            case NewRound() | StartNewRound():
                self._target = None
                if self._table_in_use:
                    self._add(item if isinstance(item, NewRound) else NewRound(0.0, Source.MANUAL))
            case ShuffleSeen(needs_confirmation=True):
                self._shuffle_question = ShuffleQuestion(item.reason or "The shoe may have been shuffled.")
            case ShuffleSeen():
                self._shuffle(item)
            case Shuffle():
                self._shuffle(ShuffleSeen(0.0, Source.MANUAL))
            case AnswerShuffle(shuffled=yes):
                self._answer_shuffle(yes)
            case AddCard(value=value):
                self._next_id -= 1
                label = value_label(value)
                self._add(CardSeen(self._next_id, label, self.target, 0.0, Source.MANUAL))
            case SetTarget(zone=zone):
                self._target = zone
            case NextHand():
                if len(self._state.hands) > 1:
                    self._add(_Moved((self._state.active + 1) % len(self._state.hands)))
                    self._target = None if self.auto_target else self._target
            case ReportAction(action=action):
                self._add(_Reported(action))
            case CorrectCard(card_id=card_id, label=label):
                if card_id in self._state.cards:
                    self._add(_Confirmed(card_id, label))
            case Undo():
                self._undo()
            case _:
                raise TypeError(f"the session does not handle {item!r}")

    @property
    def _table_in_use(self) -> bool:
        s = self._state
        return bool(s.hands or s.dealer or s.others)

    def _add(self, entry: _Entry) -> None:
        self._journal.append(entry)
        self._state.apply(entry)
        self._check_shoe()

    def _shuffle(self, entry: ShuffleSeen) -> None:
        if self._table_in_use:
            self._add(NewRound(entry.t, entry.source))
        self._journal.append(entry)
        self._target = None
        self._shuffle_question = None
        self._asked_until = 0
        self._replay()

    def _answer_shuffle(self, yes: bool) -> None:
        """A shuffle that was missed happened before the cards now on the table were dealt."""
        self._shuffle_question = None
        if not yes:
            self._asked_until = sum(self._state.seen) + round(0.1 * 52 * self.rules.decks)
            return
        start = len(self._journal)
        while start > 0 and not isinstance(self._journal[start - 1], NewRound | ShuffleSeen):
            start -= 1
        self._journal.insert(start, ShuffleSeen(0.0, Source.MANUAL, reason="confirmed by the user"))
        self._asked_until = 0
        self._replay()

    def _undo(self) -> None:
        while self._journal:
            entry = self._journal.pop()
            if not isinstance(entry, HandsLayout):
                break
        self._shuffle_question = None
        self._target = None
        self._replay()

    def _replay(self) -> None:
        start = max((n + 1 for n, e in enumerate(self._journal) if isinstance(e, ShuffleSeen)), default=0)
        self._state = _Replay(self.rules, self.manual)
        for entry in self._journal[start:]:
            self._state.apply(entry)
        self._check_shoe()

    def _check_shoe(self) -> None:
        """Does what was seen still fit in one shoe?"""
        if self._shuffle_question is not None:
            return
        seen, size = sum(self._state.seen), 52 * self.rules.decks
        value = self._state.overdrawn
        if value is not None:
            full = full_shoe(self.rules.decks)[value - 1]
            name = "tens" if value == 10 else "aces" if value == 1 else f"{value}s"
            reason = f"I have counted {self._state.seen[value - 1]} {name}, but the shoe only has {full}."
        elif seen > size * min(0.95, self.rules.penetration + PENETRATION_MARGIN):
            reason = f"{seen} of {size} cards are out, more than your usual reshuffle point."
        else:
            return
        if seen >= self._asked_until:
            self._shuffle_question = ShuffleQuestion(f"{reason} Was the shoe shuffled before this round?")

    # .. state ..

    @property
    def unseen(self) -> Counts:
        return self._state.unseen

    @property
    def cards_seen(self) -> int:
        return sum(self._state.seen)

    @property
    def running_count(self) -> int:
        return running_count(self.unseen, self.rules.decks)

    @property
    def true_count(self) -> float:
        return true_count(self.unseen, self.rules.decks)

    @property
    def shoe(self) -> int:
        return 1 + sum(isinstance(e, ShuffleSeen) for e in self._journal)

    @property
    def round(self) -> int:
        return self._state.round

    @property
    def between_rounds(self) -> bool:
        return not self._table_in_use

    @property
    def dealer_up(self) -> int | None:
        return self._state.dealer_up

    @property
    def active_hand(self) -> int:
        return min(self._state.active, max(0, len(self._state.hands) - 1))

    @property
    def can_undo(self) -> bool:
        return bool(self._journal)

    @property
    def target(self) -> Zone:
        """Where the next typed card goes."""
        if self._target is not None:
            return self._target
        if not self.auto_target:
            return Zone.PLAYER
        s = self._state
        mine = sum(len(h.cards) for h in s.hands)
        if not s.dealer:
            return Zone.PLAYER if mine == 0 else Zone.DEALER
        if mine < 2 or any(s.open(h) for h in s.hands):
            return Zone.PLAYER
        return Zone.DEALER

    def queries(self) -> dict[int, HandQuery]:
        """Hands that need the engine's advice right now, by position."""
        wanted = {}
        for n, hand in enumerate(self._state.hands):
            query = self._state.query(hand)
            status = self._state.status(hand)
            insurance_on_blackjack = (
                status == "blackjack" and self.dealer_up == 1 and not self._state.dealer_playing
            )
            if query is not None and (status == "playing" or insurance_on_blackjack):
                wanted[n] = query
        return wanted

    def hand_views(self, advice: Callable[[HandQuery], Advice | None]) -> tuple[HandView, ...]:
        queries = self.queries()
        views = []
        for n, hand in enumerate(self._state.hands):
            total, soft = hand_total(self._state.values(hand.cards))
            found = advice(queries[n]) if n in queries else None
            views.append(
                HandView(
                    cards=self._views(hand.cards),
                    total=total,
                    soft=soft,
                    from_split=hand.from_split,
                    status=self._state.status(hand),
                    advice=found,
                    pending=n in queries and found is None,
                )
            )
        return tuple(views)

    @property
    def dealer_cards(self) -> tuple[CardView, ...]:
        return self._views(self._state.dealer)

    @property
    def other_cards(self) -> tuple[CardView, ...]:
        return self._views(self._state.others)

    def _views(self, ids: Iterable[int]) -> tuple[CardView, ...]:
        return tuple(CardView(i, self._state.cards[i].label, self._state.cards[i].unsure) for i in ids)

    def questions(self) -> tuple[CardQuestion | ShuffleQuestion, ...]:
        """Everything the user should be asked, most urgent first."""
        cards = [
            CardQuestion(i, c.label, c.event.candidates, c.event.picture)
            for i, c in self._state.cards.items()
            if c.unsure and c.round > self._state.round - QUESTION_LIFETIME
        ]
        return (*([self._shuffle_question] if self._shuffle_question else []), *cards)

    def card_image(self, card_id: int) -> tuple[np.ndarray | None, str, float]:
        """(patch, label the recogniser gave, its confidence), for saving a correction."""
        event = self._state.cards[card_id].event
        return event.patch, event.label, event.confidence

    def collect_decisions(self) -> list[tuple[int, Draft]]:
        """(shoe, decision) for every finished round, each round handed out once."""
        shoe, out = self.shoe, []
        for number, drafts in self._state.finished.items():
            if (shoe, number) not in self._collected:
                self._collected.add((shoe, number))
                out.extend((shoe, d) for d in drafts)
        return out


def price_decisions(
    drafts: list[Draft], advice: Callable[[HandQuery], Advice], rules: Rules, *, shoe: int, now: float
) -> list[DecisionRecord]:
    """Turn one round's decisions into log records with their EV loss.

    A double looks the same on screen as a hit followed by standing. Where the user did not say which it
    was, the reading that gives up less EV is logged, marked "inferred".
    """
    records = []
    for number in sorted({d.hand for d in drafts if not d.insurance}):
        hand = [d for d in drafts if d.hand == number and not d.insurance]
        for d in _double_or_hit(hand, advice):
            records.append(_record(d, advice(d.query), rules, shoe, now))
    for d in drafts:
        if d.insurance:
            answer = advice(d.query)
            if answer.insurance_ev is None:
                continue
            evs = {Action.INSURANCE: 0.5 * answer.insurance_ev, Action.STAND: 0.0}
            best = max(evs, key=evs.__getitem__)
            priced = replace(answer, evs=evs, best=best)
            records.insert(0, _record(replace(d, chosen=d.chosen or best), priced, rules, shoe, now))
    return records


def _double_or_hit(hand: list[Draft], advice: Callable[[HandQuery], Advice]) -> list[Draft]:
    if not hand or hand[0].reported or hand[0].chosen is not Action.HIT or len(hand) > 2:
        return hand
    if len(hand) == 2 and (hand[1].reported or hand[1].chosen is not Action.STAND):
        return hand
    first = advice(hand[0].query)
    if Action.DOUBLE not in first.evs:
        return hand
    as_hit = sum(_loss(advice(d.query), d.chosen) for d in hand)
    as_double = _loss(first, Action.DOUBLE)
    return [replace(hand[0], chosen=Action.DOUBLE)] if as_double < as_hit else hand


def _loss(answer: Advice, chosen: Action | None) -> float:
    return max(answer.evs.values()) - answer.evs[chosen] if chosen in answer.evs else 0.0


def _record(d: Draft, answer: Advice, rules: Rules, shoe: int, now: float) -> DecisionRecord:
    assert d.chosen is not None
    return DecisionRecord(
        t=now,
        shoe=shoe,
        round=d.round,
        hand=d.hand,
        cards=d.query.cards,
        dealer_up=d.query.dealer_up,
        unseen=d.query.unseen,
        evs=dict(answer.evs),
        best=answer.best,
        chosen=d.chosen,
        ev_loss=_loss(answer, d.chosen),
        chosen_from="reported" if d.reported else "inferred",
        true_count=true_count(d.query.unseen, rules.decks),
        from_split=d.query.from_split,
        hands_in_play=d.query.hands_in_play,
        advice_source=answer.source,
        rules={
            "decks": rules.decks,
            "hit_soft_17": rules.hit_soft_17,
            "blackjack_payout": rules.blackjack_payout,
            "double_after_split": rules.double_after_split,
            "surrender": str(rules.surrender),
            "max_split_hands": rules.max_split_hands,
        },
    )
