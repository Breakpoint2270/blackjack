"""The state of the game: what has been seen, which hands are on the table, what is still to decide.

Pure logic. No threads, no windows, no clock, no maths engine. It keeps a journal of everything that
happened and works out the current state by replaying the journal since the last shuffle. That makes undo
and corrections exact: remove or change one entry and replay.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from itertools import combinations, filterfalse
from types import MappingProxyType
from typing import Any

import numpy as np

from ..interfaces import (
    LABEL_TO_VALUE,
    Action,
    AddCard,
    Advice,
    AnswerRound,
    AnswerSameCard,
    AnswerShuffle,
    CardQuestion,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    CardView,
    CorrectCard,
    CountCard,
    Counts,
    DecisionRecord,
    HandQuery,
    HandsCleared,
    HandsLayout,
    HandTotal,
    HandView,
    LeaveTotal,
    MoveView,
    NewRound,
    NextHand,
    PickHand,
    Question,
    ReportAction,
    RoundGoesOn,
    RoundQuestion,
    RoundView,
    Rules,
    SameCardQuestion,
    SayMove,
    SetTarget,
    Shuffle,
    ShuffleQuestion,
    ShuffleSeen,
    Source,
    StartNewRound,
    SurrenderRule,
    TableEvent,
    TotalQuestion,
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
from . import rules_check, same_round
from .money import MyRound, Played
from .printed_totals import Counted, Lying, PrintedTotals
from .story import Story

#: Ask about a missed shuffle once this much more of the shoe than expected has been dealt.
PENETRATION_MARGIN = 0.25
#: After this many rounds without their cards, the others are taken to have left the table.
_ALONE_AFTER = 3
#: Questions about cards older than this many rounds are dropped; the best guess stays.
QUESTION_LIFETIME = 2
#: Undo reaches back through the present shoe and so many before it. What is older is forgotten.
SHOES_TO_UNDO = 2
#: So many letters of an entry of the journal are shown to somebody who reads it. One may hold all that came before it.
_JOURNAL_LINE = 1000
#: After a split the second cards of both hands are dealt within this time, in seconds, or else one by one.
DEALT_AT_ONCE = 1.0


# -- Journal entries. Table events are stored as they are; these are the additional ones. --


@dataclass(frozen=True, slots=True)
class _SeenBefore(CardSeen):
    """A card that the screen has reported under several numbers: a new watch gives it a new one, and while a window goes
    away it may be counted a second time. The money knows a round by all the numbers of my cards in it.
    """

    numbers: tuple[int, ...] = ()  # the first one first


@dataclass(frozen=True, slots=True)
class _Moved:
    """The user moved on to another split hand."""

    to: int


@dataclass(frozen=True, slots=True)
class AnswerIsDone(ReportAction):
    """What the user has answered to "test me" is what they do. Unlike a move that they say they have made, this goes
    for the cards that the answer was about, and for no others.
    """


@dataclass(slots=True, eq=False)
class _Reported:
    """What the user says they do with a hand."""

    action: Action
    #: The values of its cards then, by their first numbers, see ``_Card.first``. A card may be put right or taken back
    #: later.
    cards: Mapping[int, int] = field(default_factory=dict)
    dealer_up: int | None = None
    #: It was an answer, see ``AnswerIsDone``.
    answer: bool = False
    #: The cards are still those, or were when the game went on. If not, an answer counts for nothing.
    holds: bool = True


@dataclass(frozen=True, slots=True)
class _Confirmed:
    """The user named the card. ``label`` None: not a card."""

    card_id: int
    label: str | None
    #: It goes with what the user said next, and is taken back with that.
    implied: bool = False


@dataclass(frozen=True, slots=True)
class _Gone:
    """A card that left the table without having been entered. It only counts."""

    card_id: int
    label: str


@dataclass(frozen=True, slots=True)
class _Late:
    """A card of a round that is over, entered afterwards. It is part of that round, but the entry comes at the end
    of the journal, so that Undo takes it back like anything else.
    """

    card: CardSeen
    ends: NewRound  # the entry that ended the round


@dataclass(frozen=True, slots=True)
class _Said:
    """What the user says they did in a round that is over, where its cards leave two moves open."""

    ends: NewRound  # the entry that ended the round
    hand: int
    action: Action


@dataclass(frozen=True, slots=True)
class _Kept:
    """What the user said about the moves of a round that is not over after all. It holds again when the round ends with
    the same hands.
    """

    hands: tuple[tuple[int, ...], ...]  # the ids of my cards
    said: Mapping[int, Action]  # by hand


@dataclass(frozen=True, slots=True)
class _TableRules:
    """From this round on the table is taken to play by these rules. The rounds before it keep theirs."""

    rules: Rules


@dataclass(frozen=True, slots=True)
class _SameCard:
    """A card seen on the screen is one that was typed in before, or typed in after it was seen."""

    seen_id: int
    typed_id: int


@dataclass(frozen=True, slots=True)
class _MaybeSame:
    """A card seen on the screen that may be one that was typed in. Among the other players that cannot be told, so
    both count until the user says.
    """

    seen_id: int
    typed_id: int


@dataclass(frozen=True, slots=True)
class _SameAnswer:
    """The user says whether it is."""

    card_id: int  # of the card seen on the screen
    same: bool
    #: Of the typed card, if the two have counted separately until now.
    typed_id: int | None = None
    #: It goes with what the user said next, and is taken back with that.
    implied: bool = False


@dataclass(frozen=True, slots=True)
class _LeftAsIs:
    """The user says that the cards of the hand with this one are right, whatever the table prints beside it."""

    card_id: int


@dataclass(frozen=True, slots=True)
class _Mode:
    """From here on cards are typed in, or watched."""

    manual: bool


@dataclass(frozen=True, slots=True)
class _Asking:
    """What the user is asked about the shoe."""

    #: Something on the table looked like a shuffle.
    seen: ShuffleQuestion | None = None
    #: What was counted does not fit in one shoe.
    counted: ShuffleQuestion | None = None
    #: The round in which that was noticed.
    counted_in: int = 0
    #: The user has denied it, so do not ask about the count again before this many cards.
    silent_until: int = 0

    @property
    def question(self) -> ShuffleQuestion | None:
        return self.seen or self.counted


@dataclass(frozen=True, slots=True)
class _Shuffled:
    """A new shoe begins, and with it a new round."""

    asking: _Asking  # before that
    source: Source
    #: Split hands were played from the right until then. A new shoe changes nothing about that.
    right_first: bool


@dataclass(frozen=True, slots=True)
class _Answered:
    """The user answered a question that is not about a single card. This is what Undo needs to take that back."""

    asking: _Asking  # before the answer
    shuffle: _Shuffled | None = None  # that it put into the journal
    look: _Look | None = None  # the question about the round, and the journal, before the answer
    journal: tuple[_Entry, ...] = ()


@dataclass(frozen=True, slots=True)
class _Unanswered:
    """What becomes of the first look when the round ends right after this. It is needed again if it did not end: Undo
    takes that back, or it only seemed so.
    """

    look: _Look | None
    covered: frozenset[tuple[int, Zone]]


@dataclass(frozen=True, slots=True)
class _NothingThere(NewRound):
    """There were no cards when watching began. So the round was over, or the table was not in sight yet."""


@dataclass(frozen=True, slots=True)
class _AutoRound(NewRound):
    """A round that a typed card has started, because the dealer of the last one could take no more."""


type _Entry = (
    CardSeen
    | CardRelabelled
    | CardRetracted
    | HandsLayout
    | NewRound
    | _Shuffled
    | _Moved
    | _Reported
    | _Confirmed
    | _Mode
    | _Answered
    | _Unanswered
    | _Gone
    | _Late
    | _Said
    | _Kept
    | _TableRules
    | _SameCard
    | _MaybeSame
    | _SameAnswer
    | _LeftAsIs
)

#: Entries that say what a card seen earlier really is.
_SECOND_THOUGHTS = (CardRelabelled, CardRetracted, _Confirmed, _Late, _Said, _SameCard, _SameAnswer)
#: Entries that Undo passes over: a choice, and what belongs to the card before it.
_NOT_UNDONE = (_Mode, HandsLayout, _Unanswered, _SameCard, _MaybeSame, _Kept, _TableRules)


@dataclass(slots=True, eq=False)
class _Look:
    """The first look at a table, of which it is not certain whether it shows the round that is known."""

    question: RoundQuestion
    same: bool  # the best guess, which counts until the user answers
    events: tuple[TableEvent, ...]
    #: Before it. The last is the number of the last typed card.
    journal: tuple[_Entry, ...]
    asking: _Asking
    typed: int
    #: What has happened since, in case the guess was wrong. Also what comes after the round, which may not be over.
    since: list[TableEvent | UserCommand | _Mode] = field(default_factory=list)


# -- Working state while replaying --


@dataclass(slots=True)
class _Card:
    event: CardSeen
    label: str
    unsure: bool
    round: int
    #: The number that it was counted under first. It keeps that one when the screen sees a card that was typed in, or
    #: the table is chosen again.
    first: int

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
    doubled: bool = False
    surrendered: bool = False
    #: What was known when my turn on this hand was over, if that shows before the dealer turns his card over.
    left: HandQuery | None = None


@dataclass(slots=True)
class _Seat:
    """The cards of another player."""

    after_me: bool  # got his first card after mine, so he also plays after me
    cards: int = 0


@dataclass(frozen=True, slots=True)
class Draft:
    """A decision that was made; its cost is filled in once the engine's numbers are there."""

    round: int
    hand: int
    query: HandQuery
    chosen: Action | None  # None: insurance was possible and nothing was reported. Or see ``made``
    reported: bool
    insurance: bool = False
    #: It is clear which move this was, so it is not read any other way when it is priced.
    settled: bool = False
    #: The cards of the hand by their first numbers, see ``_Card.first``, in the order of ``query.cards``.
    numbers: tuple[int, ...] = field(default=(), compare=False)

    @property
    def made(self) -> bool:
        """If not, the dealer's blackjack came first, and nothing says what I would have done with the hand."""
        return self.insurance or self.chosen is not None


@dataclass(slots=True)
class _Table:
    """What this table has shown about itself."""

    #: The card of a double has been seen lying on its side.
    turns_doubles: bool = False


@dataclass(frozen=True, slots=True)
class _Past:
    """A round that is over, and the entry that ended it."""

    number: int
    ends: NewRound
    dealer: tuple[int, ...]
    hands: tuple[tuple[int, ...], ...]
    others: tuple[int, ...]
    moves: tuple[MoveView, ...] = ()
    #: What the round showed about the rules of the table.
    signs: rules_check.Signs = field(default_factory=rules_check.Signs)
    #: What the user said about the moves, by hand.
    said: Mapping[int, Action] = field(default_factory=dict)


@dataclass(slots=True)
class _Replay:
    rules: Rules
    manual: bool
    #: What cards turned out to be later, by id. None: no card at all. It counts from the moment they were seen, so
    #: the decisions made in between are right, too.
    truth: Mapping[int, str | None] = field(default_factory=dict)
    #: The cards that the user has named, and those that they have said are none.
    named: frozenset[int] = frozenset()
    struck: frozenset[int] = frozenset()
    #: One of those was dealt in this round, which therefore stays a round even without a card.
    struck_here: bool = False
    #: The cards on the screen that may be typed ones, by id: which typed card.
    maybe: dict[int, int] = field(default_factory=dict)
    #: Which typed card each of these cards seen on the screen is, and the other way round.
    typed_as: Mapping[int, int] = field(default_factory=dict)
    seen_as: Mapping[int, int] = field(default_factory=dict)
    #: What the user has said about that, by the id of the card on the screen.
    answers: Mapping[int, bool] = field(default_factory=dict)
    #: Cards entered afterwards, by the ``id`` of the entry that ended their round.
    late: Mapping[int, Sequence[CardSeen]] = field(default_factory=dict)
    #: What the user says about moves afterwards, by the ``id`` of that entry and then by hand.
    said: Mapping[int, Mapping[int, Action]] = field(default_factory=dict)
    #: See ``GameSession._advised``.
    advised: Mapping[HandQuery, tuple[Action, ...]] = field(default_factory=dict)
    #: What was said about this round when it seemed to be over before.
    kept: list[_Kept] = field(default_factory=list)
    table: _Table = field(default_factory=_Table)
    cards: dict[int, _Card] = field(default_factory=dict)
    #: The cards typed in during this shoe that count as typed, oldest first.
    typed: list[int] = field(default_factory=list)
    #: Cards that have left the table without being entered, by id.
    gone: dict[int, str] = field(default_factory=dict)
    #: Cards typed in while watching, that the screen may still show.
    awaited: set[int] = field(default_factory=set)
    #: Cards on the screen that have been taken for typed ones, by id, and in which round.
    merged: dict[int, int] = field(default_factory=dict)
    #: Cards whose hands are right, whatever the table prints beside them.
    left_as_is: set[int] = field(default_factory=set)
    history: list[_Past] = field(default_factory=list)
    seen: list[int] = field(default_factory=lambda: [0] * 10)
    round: int = 1
    hands: list[_Hand] = field(default_factory=list)
    dealer: list[int] = field(default_factory=list)
    others: list[int] = field(default_factory=list)
    #: Which other player each of these cards belongs to, by id.
    seats: dict[int, _Seat] = field(default_factory=dict)
    #: When the last card was dealt.
    latest: float = 0.0
    #: When my first card of this round was dealt, if I have one.
    mine_since: float | None = None
    active: int = 0
    #: At this table split hands are played from the right, as far as has been seen.
    right_first: bool = False
    #: The user took insurance in this round.
    insured: bool = False
    #: The finished rounds in which I had cards.
    played: list[MyRound] = field(default_factory=list)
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

    def first_numbers(self, hand: _Hand) -> tuple[int, ...]:
        return tuple(self.cards[i].first for i in hand.cards)

    def first_values(self, *hands: _Hand) -> dict[int, int]:
        """What the cards of these hands are worth, by their first numbers."""
        return {self.cards[i].first: self.cards[i].value for hand in hands for i in hand.cards}

    def is_new(self, e: CardSeen) -> bool:
        """A card of mine or of the dealer's that had not been counted before, under whichever number. With it the
        game has gone on. It may have been typed, and have the number of the same card on the screen since.
        """
        return e.zone is not Zone.OTHER and any(c.first == _numbers(e)[0] for c in self.cards.values())

    def on_the_table(self) -> list[int]:
        """The ids of all cards of this round."""
        return [*self.dealer, *self.others, *(i for h in self.hands for i in h.cards)]

    @property
    def dealer_up(self) -> int | None:
        if not self.dealer:
            return None
        return self.cards[self.dealer[0]].value

    @property
    def dealer_playing(self) -> bool:
        """The hole card is face up, so the player's decisions are over."""
        return len(self.dealer) >= 2

    def query(self, hand: _Hand) -> HandQuery | None:
        up = self.dealer_up
        if up is None or len(hand.cards) < 2:
            return None
        return HandQuery(self.values(hand.cards), up, self.unseen, hand.from_split, max(1, len(self.hands)))

    def query_before(self, hand: _Hand, e: CardSeen) -> HandQuery | None:
        """The hand's question as it was when I made the move that brought this card. The other cards that turned
        up in the same picture were not there then, whichever of them was reported first.
        """
        query = self.query(hand)
        if query is None or e.source is Source.MANUAL:  # typed cards carry no time
            return query
        unseen = list(query.unseen)
        asked_about = {*hand.cards, *self.dealer[:1]}  # these were there, or there would be no question
        for card in (self.cards[i] for i in self.on_the_table() if i not in asked_about):
            if card.event.source is not Source.MANUAL and card.event.t >= e.t:
                unseen[card.value - 1] += 1
        return replace(query, unseen=tuple(unseen))

    def over(self) -> bool:
        """Can the dealer take no more cards?"""
        if len(self.dealer) < 2:
            return False
        if self._dealer_may_stop():
            return True
        lost = all(h.surrendered or self.status(h) == "bust" for h in self.hands)
        return bool(self.hands) and lost and not self.others

    def _dealer_may_stop(self) -> bool:
        """He has 17 or more, and it is not a soft 17 that he has to hit."""
        total, soft = hand_total(self.values(self.dealer))
        return total > 17 or (total == 17 and not (soft and self.rules.hit_soft_17))

    def could_be(self, e: CardSeen, value: int) -> bool:
        """May this card on the screen be a card of this value?"""
        if e.card_id in self.truth:
            label = self.truth[e.card_id]
            return label is not None and LABEL_TO_VALUE[label] == value
        if LABEL_TO_VALUE[e.label] == value:
            return True
        return e.needs_confirmation and any(LABEL_TO_VALUE.get(label) == value for label, _ in e.candidates)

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

    @property
    def playing(self) -> bool:
        """I have cards in this round."""
        return any(h.cards for h in self.hands)

    def rounds(self) -> list[MyRound]:
        """The rounds in which I had cards, the present one last."""
        return [*self.played, self._my_round(open=True)] if self.playing else list(self.played)

    def _my_round(self, *, open: bool, assumed: Action | None = None) -> MyRound:
        hands = tuple(
            Played(self.values(h.cards), h.doubled, h.surrendered, h.from_split) for h in self.hands
        )
        ids = [i for h in self.hands for i in h.cards]
        late = {card.card_id for cards in self.late.values() for card in cards}
        numbers = [_numbers(self.cards[i].event) for i in ids]
        known_by = (*(first for first, *_ in numbers), *(i for _, *others in numbers for i in others))
        return MyRound(
            known_by,
            hands,
            self.values(self.dealer),
            self.insured,
            open,
            late.issuperset(ids),
            assumed,
            number=self.round,
        )

    def twins_in_doubt(self) -> dict[int, _Card]:
        """Cards on the screen that are, or may be, typed ones, about which the user can still be asked, by id."""
        oldest = self.round - QUESTION_LIFETIME
        counted_once = (i for i in self.merged)
        counted_twice = (i for i, typed in self.maybe.items() if typed in self.cards)
        return {
            i: self.cards[i]
            for i in (*counted_once, *counted_twice)
            if i in self.cards and i not in self.answers and self.cards[i].round > oldest
        }

    def questions(self) -> dict[int, _Card]:
        """Unsure cards that the user can still be asked about, by id."""
        return {i: c for i, c in self.cards.items() if c.unsure and c.round > self.round - QUESTION_LIFETIME}

    # .. what happened ..

    def apply(self, entry: _Entry) -> None:
        match entry:
            case CardSeen():
                self._card(entry)
            case CardRelabelled() | CardRetracted() | _Confirmed():
                pass  # already known, see ``truth``
            case HandsLayout(hands=groups):
                self._layout(groups)
            case NewRound():
                self._end_round(entry)
            case _Gone(card_id=i, label=label):
                self._gone(i, label)
            case _Late() | _Said() | _SameCard() | _SameAnswer():
                pass  # already known, see ``late``, ``typed_as`` and ``answers``
            case _MaybeSame(seen_id=i, typed_id=typed):
                self.maybe[i] = typed
            case _LeftAsIs(card_id=i):
                self.left_as_is.add(i)
            case _Kept():
                self.kept.append(entry)
            case _TableRules(rules=rules):
                self.rules = rules
            case _Reported(action=action, cards=was, holds=holds):
                if holds:
                    self._report(action, tuple(was.values()))
            case _Moved(to=to):
                self.active = to
            case _Mode(manual=manual):
                self.manual = manual
            case _Answered() | _Unanswered():
                pass
            case _:
                raise TypeError(f"unexpected journal entry {entry!r}")

    def _card(self, e: CardSeen) -> None:
        label = self.truth.get(e.card_id, e.label)
        if label is None:
            self.struck_here = self.struck_here or e.card_id in self.struck
            return
        unsure = e.needs_confirmation and e.card_id not in self.truth
        card = _Card(e, label, unsure, self.round, first=_numbers(e)[0])
        if e.source is Source.MANUAL:
            if self._was_seen(card):
                return
        elif self._takes_the_place_of_a_typed_card(card):
            return
        if e.zone is Zone.PLAYER:
            self._player_card(e, card)
        else:
            if e.zone is Zone.OTHER:
                self._other_players_card(e)
            elif len(self.dealer) == 1:
                self._dealer_turns_over(card)
            self.cards[e.card_id] = card
            self.seen[card.value - 1] += 1
            (self.dealer if e.zone is Zone.DEALER else self.others).append(e.card_id)
        self.latest = max(self.latest, e.t)
        if e.source is Source.MANUAL:
            self.typed.append(e.card_id)
            if not self.manual:
                self.awaited.add(e.card_id)

    def _gone(self, card_id: int, label: str) -> None:
        now = self.truth.get(card_id, label)
        if now is None:
            return
        self.gone[card_id] = now
        self.typed.append(card_id)
        self.seen[LABEL_TO_VALUE[now] - 1] += 1

    # .. one card, seen and typed ..

    def _takes_the_place_of_a_typed_card(self, card: _Card) -> bool:
        """This card on the screen was typed in before. It counts once, and is the one on the screen from now on."""
        e = card.event
        typed_id = self.typed_as.get(e.card_id)
        typed = self.cards.get(typed_id) if typed_id in self.awaited else None
        if typed is None or not (self.answers.get(e.card_id) or self.could_be(e, typed.value)):
            return False
        assert typed_id is not None
        if (
            card.value != typed.value and e.card_id not in self.truth
        ):  # an unsure reading: what was typed holds
            card.label = typed.label
        card.unsure, card.round, card.first = False, typed.round, typed.first
        del self.cards[typed_id]
        self.cards[e.card_id] = card
        for pile in (self.dealer, self.others, *(h.cards for h in self.hands)):
            if typed_id in pile:
                pile[pile.index(typed_id)] = e.card_id
        if typed_id in self.seats:
            self.seats[e.card_id] = self.seats.pop(typed_id)
        self.typed.remove(typed_id)
        self.awaited.discard(typed_id)
        self.merged[e.card_id] = card.round
        self.latest = max(self.latest, e.t)
        return True

    def _was_seen(self, typed: _Card) -> bool:
        """This typed card is one that the screen has shown already."""
        seen_id = self.seen_as.get(typed.event.card_id)
        twin = self.cards.get(seen_id) if seen_id is not None else None
        if twin is None or twin.round != self.round:
            return False
        said = self.answers.get(seen_id)
        if not (said or self.could_be(twin.event, typed.value)):
            return False
        if twin.value != typed.value and seen_id not in self.truth:
            self.seen[twin.value - 1] -= 1
            self.seen[typed.value - 1] += 1
            twin.label = typed.label
        twin.unsure = False
        self.merged[twin.event.card_id] = twin.round
        return True

    def _player_card(self, e: CardSeen, card: _Card) -> None:
        if self.mine_since is None:
            self.mine_since = e.t
        if not self.hands:
            self.hands.append(_Hand([]))
            self.active = 0
        joined = next((n for n, h in enumerate(self.hands) if e.joins in h.cards), self.active)
        self.active = min(joined, len(self.hands) - 1)
        hand = self.hands[self.active]
        # Some tables lay the card of a double on its side, which tells without a report that it was one.
        double = e.turned and len(hand.cards) == 2
        if double:
            self.table.turns_doubles = True
        doubled = double or hand.reported is Action.DOUBLE
        chosen = (
            e.source is Source.MANUAL and e.joins is not None
        )  # the user says which hand: that shows no order
        if hand.from_split and len(hand.cards) == 1 and not chosen:
            self._notice_order(self.active)
        # Split hands are played one after the other, from one side to the other. But some tables deal the second
        # card of each before the first one is played.
        at_once = len(hand.cards) < 2 and e.t - self.latest < DEALT_AT_ONCE
        played_before = self.hands[self.active + 1 :] if self.right_first else self.hands[: self.active]
        for earlier in played_before:
            if len(earlier.cards) > 2 or not at_once:
                self._turn_is_over(earlier, e)
        drew = Action.DOUBLE if double else Action.HIT
        # A card that I type in may have been missed before I stood, but not before I doubled or gave up.
        tells = e.source is Source.SCREEN or hand.doubled or hand.surrendered
        if tells and self._is_over_by_my_word(hand):
            self._was_not_over(hand, drew, e)
        elif len(hand.cards) >= 2 and self.status(hand) == "playing":
            self._decide(hand, drew, drawn=e)
        elif len(hand.cards) >= 2 and hand.reported in (None, Action.HIT, Action.DOUBLE):
            self._drew_after_all(hand)
        hand.left = None  # it was not over after all
        self.cards[e.card_id] = card
        self.seen[card.value - 1] += 1
        hand.cards.append(e.card_id)
        hand.reported = None
        hand.doubled = hand.doubled or doubled
        hand.closed = hand.closed or doubled
        self.active = self._played_now(self.active)
        self._advance()

    def _is_over_by_my_word(self, hand: _Hand) -> bool:
        """I have said that I stood on it, gave it up or doubled it, and nothing on the table has shown that."""
        on_its_side = hand.doubled and self.cards[hand.cards[2]].event.turned
        return (hand.closed or hand.surrendered) and not on_its_side

    def _was_not_over(self, hand: _Hand, drew: Action, e: CardSeen) -> None:
        """What I said cannot be: there is one more card on this hand. Cards beat words."""
        doubled = hand.doubled
        hand.closed = hand.doubled = hand.surrendered = False
        hand.reported = None
        over = (Action.STAND, Action.SURRENDER, Action.DOUBLE)
        self.drafts = [
            replace(d, chosen=Action.HIT if doubled else drew, reported=False)
            if d.chosen in over and self._is_about(d, hand)
            else d
            for d in self.drafts
        ]
        if doubled:
            self._decide(hand, drew, drawn=e)

    def _drew_after_all(self, hand: _Hand) -> None:
        """This card shows that I did not stand on the cards before it, as was taken from what the dealer did: it
        was not seen in time.
        """
        doubled = hand.reported is Action.DOUBLE and len(hand.cards) == 2
        drew = Action.DOUBLE if doubled else Action.HIT
        self.drafts = [
            replace(d, chosen=drew, reported=hand.reported is not None)
            if d.chosen is Action.STAND and not d.reported and self._is_about(d, hand, now=True)
            else d
            for d in self.drafts
        ]

    def _is_about(self, d: Draft, hand: _Hand, *, now: bool = False) -> bool:
        """Was this decided about the hand, or even about the cards that it has ``now``? Its cards tell. A hand's
        number does not, as others move up when one is split again.
        """
        held = self.first_numbers(hand)
        return not d.insurance and set(d.numbers) <= set(held) and (len(d.numbers) == len(held) or not now)

    def _notice_order(self, number: int) -> None:
        """A split hand gets its second card while another still waits for one: that one is played later."""
        waiting = [n for n, h in enumerate(self.hands) if n != number and len(h.cards) == 1]
        if waiting:
            self.right_first = min(waiting) < number

    def _in_order_of_play(self, hands: int) -> Sequence[int]:
        return range(hands - 1, -1, -1) if self.right_first else range(hands)

    def _other_players_card(self, e: CardSeen) -> None:
        """If he plays after me, my own moves are over by now, and I did not know this card when I made them."""
        # A card may be reported late, such as one that was taken for mine at first. When it was dealt counts.
        typed = e.source is Source.MANUAL  # typed cards carry no time
        since_mine = self.mine_since is not None and (typed or e.t >= self.mine_since)
        seat = self.seats.get(e.joins) if e.joins is not None else None
        seat = self.seats[e.card_id] = seat or _Seat(after_me=since_mine)
        seat.cards += 1
        his_turn = seat.after_me and seat.cards > 2  # the first two are dealt to everybody
        for hand in self.hands if since_mine else ():
            if his_turn or len(self.hands) > 1 or len(hand.cards) > 2:
                self._turn_is_over(hand, e)

    def _turn_is_over(self, hand: _Hand, e: CardSeen) -> None:
        """This card shows that I have stood on the hand: it was not there when I did."""
        if hand.left is None and self.status(hand) == "playing":
            hand.left = self.query_before(hand, e)

    def _played_now(self, newest: int) -> int:
        """Which hand is, if the last card went to ``newest``. That one, as a rule. But if the table has dealt several
        split hands their second cards at once, none of them has been played yet, and the first one is next.
        """

        def filled(hand: _Hand) -> float | None:
            second = self.cards[hand.cards[1]].event if hand.from_split and len(hand.cards) == 2 else None
            return second.t if second is not None and second.source is Source.SCREEN else None

        when = None if self.manual else filled(self.hands[newest])
        if when is None:
            return newest
        for n in self._in_order_of_play(len(self.hands)):
            t = filled(self.hands[n])
            if t is not None and abs(t - when) < DEALT_AT_ONCE and self.open(self.hands[n]):
                return n
        return newest

    def _advance(self) -> None:
        """After a split, move to the next hand that still needs cards. On the screen it may take a while until that
        one is dealt its second card, and until then there is nothing to say about it.
        """
        if len(self.hands) < 2 or self.open(self.hands[self.active]):
            return
        for step in range(1, len(self.hands)):
            i = (self.active + (-step if self.right_first else step)) % len(self.hands)
            dealt = len(self.hands[i].cards) > 1 and self.hands[i].left is None  # and not played yet
            if self.open(self.hands[i]) and (self.manual or dealt):
                self.active = i
                return

    def _dealer_turns_over(self, hole: _Card) -> None:
        """The dealer's second card appears: every hand still open has been stood on."""
        blackjack = {self.dealer_up, hole.value} == {1, 10}
        for hand in self.hands:
            if self.status(hand) != "playing":
                continue
            if (
                blackjack
                and self.rules.dealer_peeks
                and self.rules.surrender is not SurrenderRule.EARLY  # an early one comes before the peek
                and not hand.from_split
                and len(hand.cards) == 2
            ):
                continue  # The round ended on the peek. The player never got to decide.
            self._decide(hand, Action.STAND)

    def _layout(self, groups: tuple[tuple[int, ...], ...]) -> None:
        mine = {i for h in self.hands for i in h.cards}
        known = [[i for i in g if i in mine] for g in groups]
        known = [g for g in known if g]
        if not known:
            return
        placed = {i for g in known for i in g}
        # Hands that are split stay so. Otherwise the two cards that I was dealt first tell whether they can be. The
        # screen counts in the order of the deal; of a typed card nothing says when it came, so it may be either.
        dealt = [i for i in self.cards if i in mine and i > 0][:2]
        first = [*dealt, *(i for i in mine if i < 0)]
        # A pair is one as it was read or as it is known now: a card may have been corrected since.
        pair = any(h.from_split for h in self.hands) or any(
            self.cards[a].value == self.cards[b].value
            or LABEL_TO_VALUE[self.cards[a].event.label] == LABEL_TO_VALUE[self.cards[b].event.label]
            for a, b in combinations(first, 2)
        )
        if len(known) > 1 and not pair:
            # Cards laid out with gaps, not a split.
            known = [[i for h in self.hands for i in h.cards if i in placed]]
        if len(known) > len(self.hands):
            splitting = self.hands[self.active] if self.active < len(self.hands) else self.hands[0]
            for hand in self.hands:
                if len(hand.cards) == 2 and not any(set(hand.cards) <= set(g) for g in known):
                    splitting = hand
                    if hand.reported is not Action.SPLIT:
                        self._unsay(hand)  # whatever I said, here it is split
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
                hands.append(
                    _Hand(
                        g,
                        from_split=split,
                        closed=bool(old and old.closed and old.from_split),
                        doubled=bool(old and old.doubled),
                        surrendered=bool(old and old.surrendered),
                    )
                )
        # Cards typed in by hand are not in the tracker's layout: keep them with the hand they were in.
        unplaced = [(n, i) for n, hand in enumerate(self.hands) for i in hand.cards if i not in placed]
        for number, i in unplaced:
            hands[min(number, len(hands) - 1)].cards.append(i)
        newest = next(i for i in reversed(self.cards) if i in placed)
        self.hands = hands
        self.active = next(n for n, h in enumerate(hands) if newest in h.cards or n == len(hands) - 1)
        self.active = self._played_now(self.active)
        # A hand with one card has nothing to say about which one is played now.
        if len(hands[self.active].cards) < 2 or not self.open(hands[self.active]):
            order = self._in_order_of_play(len(hands))
            self.active = next((n for n in order if self.open(hands[n])), self.active)

    def _could_split(self, hand: _Hand, was: tuple[int, ...]) -> bool:
        """Could the hand be split when that was reported? ``was`` are the values of its cards at that time. One may
        have been put right or taken away since, but the hands were split.
        """
        up = self.dealer_up
        if up is None or self.dealer_playing or hand.closed or not 1 <= len(hand.cards) <= 2 or len(was) != 2:
            return False
        then = HandQuery(was, up, self.unseen, hand.from_split, max(1, len(self.hands)))
        return Action.SPLIT in legal_actions(then, self.rules)

    def _report(self, action: Action, was: tuple[int, ...] = ()) -> None:
        """I say what I did with the hand. What I say last about the same cards is what counts."""
        if not self.hands:
            return
        self.active = min(self.active, len(self.hands) - 1)
        hand = self.hands[self.active]
        if action is Action.INSURANCE:
            self._insure(hand)
            return
        if action is hand.reported:
            return  # nothing new
        if (action is Action.DOUBLE and self._doubled_already(hand)) or (
            action is Action.HIT and self._only_hit(hand)
        ):
            return
        query = self.query(hand)
        still_there = hand if hand.reported is None else replace(hand, closed=False)
        fits = (
            query is not None
            and self.status(still_there) == "playing"
            and action in legal_actions(query, self.rules)
        )
        if not (fits or (action is Action.SPLIT and self.manual and self._could_split(hand, was))):
            if action in (Action.STAND, Action.SURRENDER) and self._showdown_on_two_cards(hand):
                # Said when the dealer had turned over already. It counts when the round is over.
                hand.reported, hand.surrendered = action, action is Action.SURRENDER
            elif action in (Action.HIT, Action.DOUBLE) and self._drew_unseen(hand):
                hand.reported = action  # likewise
            return
        if fits:
            self._unsay(hand)
            self._decide(hand, action, reported=True)
        hand.reported = action
        hand.surrendered = action is Action.SURRENDER
        if action in (Action.STAND, Action.SURRENDER):
            hand.closed = True
            self._advance()
        elif action is Action.SPLIT and self.manual:
            first, *second = hand.cards
            here = self.hands.index(hand)
            self.hands[here : here + 1] = [_Hand([first], from_split=True), _Hand(second, from_split=True)]
            self.active = here + 1 if self.right_first else here

    def _insure(self, hand: _Hand) -> None:
        query = self.query(hand)
        if query is None or query.dealer_up != 1 or len(hand.cards) != 2 or hand.from_split or self.insured:
            return
        self.insured = True
        numbers = self.first_numbers(hand)
        insured = Draft(
            self.round, self.active, query, Action.INSURANCE, True, insurance=True, numbers=numbers
        )
        self.drafts.append(insured)

    def _unsay(self, hand: _Hand) -> None:
        """What was said about these cards before was not so."""
        if hand.reported is None:
            return
        self.drafts = [d for d in self.drafts if not (d.reported and self._is_about(d, hand, now=True))]
        hand.reported, hand.closed, hand.surrendered = None, False, False

    def _only_hit(self, hand: _Hand) -> bool:
        """By my word the hand was doubled, and now that its card is there I say that it was a hit."""
        if not hand.doubled or len(hand.cards) != 3 or self.dealer_playing:
            return False
        if self.cards[hand.cards[2]].event.turned:
            return False
        self.drafts = [
            replace(d, chosen=Action.HIT, reported=True)
            if d.chosen is Action.DOUBLE and self._is_about(d, hand)
            else d
            for d in self.drafts
        ]
        hand.doubled = hand.closed = False
        return True

    def _showdown_on_two_cards(self, hand: _Hand) -> bool:
        """The dealer has turned over, and my hand is one that I could have given up before he did."""
        query = self.query(hand)
        return (
            self.dealer_playing
            and query is not None
            and self.status(hand) != "blackjack"
            and Action.SURRENDER in legal_actions(query, self.rules)
        )

    def _drew_unseen(self, hand: _Hand) -> bool:
        """The dealer has turned over, and it is the third card of this hand that I speak of: it may have been the card
        of a double, or is still missing here.
        """
        if not self.dealer_playing or len(hand.cards) not in (2, 3) or self.status(hand) == "blackjack":
            return False
        query = self.query(replace(hand, cards=hand.cards[:2]))
        return query is not None and Action.DOUBLE in legal_actions(query, self.rules)

    def _doubled_already(self, hand: _Hand) -> bool:
        """The card of a double has been entered or seen before the double was reported."""
        if len(hand.cards) != 3 or hand.doubled or hand.closed:
            return False
        mine = [d for d in self.drafts if self._is_about(d, hand)]
        # I may have said that I split the pair, but here are all three cards.
        drew = (Action.HIT, Action.SPLIT)
        hit = next((d for d in mine if d.chosen in drew and len(d.query.cards) == 2), None)
        if hit is None or Action.DOUBLE not in legal_actions(hit.query, self.rules):
            return False
        later = [d for d in mine if len(d.query.cards) == 3]  # "stand", taken from what came after
        self.drafts = [
            replace(d, chosen=Action.DOUBLE, reported=True) if d is hit else d
            for d in self.drafts
            if not any(d is other for other in later)
        ]
        hand.doubled = hand.closed = True
        hand.left = None
        self._advance()
        return True

    def _decide(
        self, hand: _Hand, action: Action, *, reported: bool = False, drawn: CardSeen | None = None
    ) -> None:
        """Write down a decision, unless the user has already reported it for these cards. ``drawn`` is the card
        that shows it.
        """
        if hand.reported is not None:
            return
        if action is Action.STAND and not reported and hand.left:
            query = hand.left
        else:
            query = self.query(hand) if drawn is None else self.query_before(hand, drawn)
        if query is not None:
            numbers = self.first_numbers(hand)[: len(query.cards)]
            self.drafts.append(
                Draft(self.round, self.hands.index(hand), query, action, reported, numbers=numbers)
            )

    def _as_the_cards_show(self, d: Draft) -> Draft:
        """The round is over. Each hand has its final number, and a move that I have spoken of, but that is not to be
        seen, was another one: a hit brings a card, and a split brings at least two.
        """
        if d.insurance:
            return d
        number = next((n for n, hand in enumerate(self.hands) if self._is_about(d, hand)), None)
        if number is None:  # it was a pair, and its hands are where its cards are now
            pair = set(d.numbers)
            at = (n for n, hand in enumerate(self.hands) if pair & set(self.first_numbers(hand)))
            return replace(d, hand=next(at, d.hand))
        d = replace(d, hand=number)
        if not (d.reported and self.dealer_playing):  # if he has not played, more may have gone unseen
            return d
        drawn = len(self.hands[number].cards) - len(d.numbers)
        disproved = (
            drawn < 2 if d.chosen is Action.SPLIT else d.chosen in (Action.HIT, Action.DOUBLE) and not drawn
        )
        if self._ended_on_the_peek(hand := self.hands[number]):
            # He had looked before a card could come. But what I have said since then counts.
            disproved &= hand.reported in (Action.STAND, Action.SURRENDER)
        if not disproved:
            return d
        return replace(d, chosen=Action.HIT if drawn else Action.STAND, reported=False)

    # .. moves that leave no mark ..

    def _read_the_moves(self, said: Mapping[int, Action]) -> list[MoveView]:
        """Some moves leave no mark on the table: a surrender looks like a stand, and a double whose card lies
        upright like a hit. Where the cards leave both open, what the user says counts, then what the cards prove,
        and then the move that was advised, as that is what is usually done.
        """
        moves = []
        for number, hand in enumerate(self.hands):
            # A split is no decision on the cards that the hand ends with: it was made on the pair.
            drafts = [d for d in self.drafts if d.chosen is not Action.SPLIT and self._is_about(d, hand)]
            if not drafts:
                continue
            read = self._stood_or_surrendered if len(hand.cards) == 2 else self._hit_or_doubled
            if (move := read(number, hand, drafts, said.get(number))) is not None:
                moves.append(move)
        return moves

    def _said_before(self) -> Mapping[int, Action]:
        """What the user said about the moves of these hands when the round had seemed to be over before."""

        def cards(hands: Iterable[Iterable[int]]) -> list[set[int]]:
            return [{self.typed_as.get(i, i) for i in hand} for hand in hands]

        mine = cards(h.cards for h in self.hands)
        return next((k.said for k in reversed(self.kept) if cards(k.hands) == mine), {})

    def _ended_on_the_peek(self, hand: _Hand) -> bool:
        """The dealer had a blackjack and looked for it, so there was no playing this hand."""
        dealer = self.values(self.dealer)
        return (
            self.rules.dealer_peeks
            and len(dealer) == 2
            and set(dealer) == {1, 10}
            and len(hand.cards) == 2
            and not hand.from_split
        )

    def _cut_short(self) -> list[Draft]:
        """What there would have been to decide if the dealer had not had a blackjack."""
        return [
            Draft(self.round, number, query, None, False, numbers=self.first_numbers(hand))
            for number, hand in enumerate(self.hands)
            if self._ended_on_the_peek(hand)
            and self.status(hand) != "blackjack"
            and not any(self._is_about(d, hand) for d in self.drafts)
            and (query := self.query(hand)) is not None
        ]

    def _stood_or_surrendered(
        self, number: int, hand: _Hand, drafts: list[Draft], said: Action | None
    ) -> MoveView | None:
        first = drafts[0].query
        if Action.SURRENDER not in legal_actions(first, self.rules) or self.status(hand) == "blackjack":
            return None
        if hand.from_split or any(d.chosen not in (Action.STAND, Action.SURRENDER) for d in drafts):
            return None
        # The latest word, which may have come after the dealer turned over. A hit shows by its card, or was none.
        reported = hand.reported if hand.reported in (Action.STAND, Action.SURRENDER) else None
        reported = reported or next((d.chosen for d in reversed(drafts) if d.reported), None)
        chosen = said or reported
        if chosen is None:
            # A dealer who stops short had nobody left to play against.
            short = len(self.dealer) >= 2 and not self.others and not self._dealer_may_stop()
            otherwise = Action.SURRENDER if short else Action.STAND
            chosen = self._likelier(first, Action.STAND, Action.SURRENDER) or otherwise
        known = said is not None or reported is not None
        hand.surrendered = chosen is Action.SURRENDER
        if chosen is Action.STAND and not known and self._ended_on_the_peek(hand):
            # There was nothing to decide but whether to give up early, and nobody says that I should have.
            self._settle(drafts)
        else:
            self._settle(drafts, replace(drafts[0], chosen=chosen, reported=known, settled=True))
        if self._ended_on_the_peek(hand) and self.rules.surrender is SurrenderRule.LATE:
            return None  # he had looked before I could give up, so there is nothing to put right
        other = Action.STAND if chosen is Action.SURRENDER else Action.SURRENDER
        return MoveView(number, chosen, other, assumed=not known)

    def _likelier(self, query: HandQuery, *alike: Action) -> Action | None:
        """Which of these moves, which look alike on the table, there is something to be said for."""
        return next((action for action in self.advised.get(query, ()) if action in alike), None)

    def _hit_or_doubled(
        self, number: int, hand: _Hand, drafts: list[Draft], said: Action | None
    ) -> MoveView | None:
        first, *later = drafts
        if len(hand.cards) != 3 or len(first.query.cards) != 2:
            return None
        if first.chosen not in (Action.HIT, Action.DOUBLE) or any(
            d.chosen is not Action.STAND for d in later
        ):
            return None
        if Action.DOUBLE not in legal_actions(first.query, self.rules):
            return None
        if first.chosen is Action.DOUBLE and not first.reported:
            return None  # the card lies on its side
        reported = any(d.reported for d in drafts)
        if said is None and hand.reported in (Action.HIT, Action.DOUBLE):  # once the dealer's cards showed
            said = hand.reported
        if said is not None:
            doubled = said is Action.DOUBLE
        elif reported:
            doubled = first.chosen is Action.DOUBLE
        elif self.table.turns_doubles and self.cards[hand.cards[2]].event.source is Source.SCREEN:
            doubled = False  # the card would lie on its side
        elif first.query in self.advised:
            doubled = self._likelier(first.query, Action.HIT, Action.DOUBLE) is Action.DOUBLE
        else:  # nothing to go by: the log takes the reading that gives up less
            return MoveView(number, Action.HIT, Action.DOUBLE, assumed=True)
        hand.doubled = doubled
        chosen = Action.DOUBLE if doubled else Action.HIT
        move = replace(first, chosen=chosen, reported=said is not None or first.reported, settled=True)
        if doubled:
            hand.closed = True
            self._settle(drafts, move)
        else:
            self._settle(drafts, move, *(later or self._stood_on(number, hand)))
        other = Action.HIT if doubled else Action.DOUBLE
        return MoveView(number, chosen, other, assumed=said is None and not reported)

    def _stood_on(self, number: int, hand: _Hand) -> list[Draft]:
        """The stand that a hit leaves to be made, unless the hand has nothing left to decide."""
        query = self.query(hand)
        if query is None or hand_total(query.cards)[0] >= 21:
            return []
        stood = Draft(self.round, number, hand.left or query, Action.STAND, False, settled=True)
        return [replace(stood, numbers=self.first_numbers(hand))]

    def _settle(self, old: list[Draft], *new: Draft) -> None:
        """These are the decisions, in place of what was noted before."""
        at = next(n for n, d in enumerate(self.drafts) if d is old[0])
        kept = [d for d in self.drafts if not any(d is gone for gone in old)]
        self.drafts = [*kept[:at], *new, *kept[at:]]

    def _end_round(self, ends: NewRound) -> None:
        for card in self.late.get(id(ends), ()):
            self._card(card)
        if not (self.playing or self.dealer or self.others or self.struck_here):
            return
        for hand in self.hands:
            if not self.dealer_playing and self.status(hand) == "playing":
                self._decide(hand, Action.STAND)
        self.drafts = [self._as_the_cards_show(d) for d in self.drafts]
        said = {**self._said_before(), **self.said.get(id(ends), {})}
        moves = tuple(self._read_the_moves(said))
        insured = [d for d in self.drafts if d.insurance]
        first = next((d for d in self.drafts if not d.insurance and not d.query.from_split), None)
        if first is not None and first.query.dealer_up == 1 and len(first.query.cards) == 2 and not insured:
            offer = Draft(self.round, 0, first.query, None, False, insurance=True, numbers=first.numbers)
            self.drafts.insert(0, offer)
        self.drafts += self._cut_short()
        self.finished[self.round] = self.drafts
        self.drafts = []
        if self.playing:
            taken = (m.counted for m in moves if m.assumed and m.counted in (Action.SURRENDER, Action.DOUBLE))
            self.played.append(self._my_round(open=False, assumed=next(taken, None)))
        hands = tuple(tuple(h.cards) for h in self.hands)
        late = {card.card_id for card in self.late.get(id(ends), ())}
        out_of_order = (late, self.awaited, self.merged)  # typed in, not dealt, in that place
        signs = rules_check.signs(
            self.values(self.dealer),
            [
                rules_check.Hand(self.values(h.cards), h.from_split, h.doubled, h.surrendered)
                for h in self.hands
            ],
            in_order=not any(i in some for i in self.dealer for some in out_of_order),
        )
        others = tuple(self.others)
        past = _Past(self.round, ends, tuple(self.dealer), hands, others, moves, signs, said)
        self.history.append(past)
        self.awaited.clear()
        self.hands, self.dealer, self.others, self.active = [], [], [], 0
        self.seats, self.mine_since, self.insured = {}, None, False
        self.struck_here = False
        self.kept = []
        self.round += 1


class GameSession:
    """Feed it events and commands with ``handle``; read the current state from its properties."""

    def __init__(
        self, rules: Rules, *, manual: bool, auto_target: bool = True, right_first: bool = False
    ) -> None:
        self.story = Story()  # all that was put in
        how = {"rules": rules, "manual": manual, "auto_target": auto_target, "right_first": right_first}
        self.story.tell("begins", how)
        self.rules = rules
        self._auto_target = auto_target
        self._journal: list[_Entry] = []
        self._manual_at_first = manual  # when the journal begins
        self._rules_at_first = rules  # likewise
        self._right_first_at_first = right_first  # likewise
        self._forgotten_shoes = 0  # before the journal begins
        self._target: Zone | None = None  # set by the user; None follows the deal
        self._chosen_when_over = False  # it was set when the dealer could take no more cards
        self._card_put_in = False  # a forgotten card has gone into the finished round since then
        # Every watch numbers its cards from 1 on, so the ids of the present one count from the last one before it, even
        # if that card is not known any more.
        self._first_id = self._last_id = 0
        self._next_id = -1  # typed cards get negative ids
        self._asking = _Asking()
        self._look: _Look | None = None  # with the question whether it showed the same round
        #: Cards of this round that were not found at the first look, and the parts of the table where each may come to
        #: light. Something covers them, so they will be back.
        self._covered: set[tuple[int, Zone]] = set()
        self._collected: set[tuple[int, int]] = set()  # (shoe, round) whose decisions are in the outbox
        self._outbox: list[tuple[int, Draft]] = []
        self._forgotten: list[MyRound] = []  # rounds of shoes that are no longer kept, not handed over yet
        #: The cards that the screen has taken back in the round that it sees now. One that comes again is not a new one,
        #: it only lies somewhere else.
        self._taken_back: set[int] = set()
        #: The entry for the last round that the screen has reported as over, unless the user had said so before.
        self._reported_over: NewRound | None = None
        #: What speaks for a move with these cards if they leave two open: first the move that was advised, where advice
        #: has been shown, then the one that the user had said they would make. Nothing does where the advice was kept
        #: from the user.
        self._advised: dict[HandQuery, tuple[Action, ...]] = {}
        self._table_shows = _Table()
        #: The decisions of each round that was handed out, and those of rounds that have turned out otherwise.
        self._handed: dict[tuple[int, int], tuple[Draft, ...]] = {}
        #: What the rounds of this and earlier shoes showed about the table's rules, by (shoe, round).
        self._signs: dict[tuple[int, int], rules_check.Signs] = {}
        self._rewrites: dict[tuple[int, int], tuple[Draft, ...]] = {}
        self._printed = PrintedTotals()
        #: Hands that were taken off the table during their round, seen in this look, and in those before it.
        self._cleared: tuple[tuple[int, ...], ...] = ()
        self._cleared_before: tuple[tuple[int, ...], ...] = ()
        self._state = self._replayed(())

    # .. input ..

    def handle(self, item: TableEvent | UserCommand) -> None:
        self.story.tell("handle", item)
        self._do(self._numbered(item))

    def _numbered[T](self, item: T) -> T:
        """The same with ids that no other watch has used."""
        item = _renumbered(item, self._first_id)
        if isinstance(item, CardSeen):
            self._last_id = max(self._last_id, item.card_id)
        return item

    def _do(self, item: TableEvent | UserCommand) -> None:
        if not isinstance(item, AnswerRound):
            self._remember(item)
        match item:
            case CardSeen():
                if not (self._lies_elsewhere(item) or self._uncovered(item)):
                    self._add_seen(item)
            case CardRetracted(card_id=card_id):
                self._taken_back.add(card_id)
                if self._is_counted(card_id):
                    self._add(item)
            case CardRelabelled(card_id=card_id):
                self._add(item)
                self._match_again(card_id)
            case HandsLayout():
                self._add(item)
            case HandTotal():
                self._printed.note(item, self._lying())
            case HandsCleared(hands=hands):
                self._cleared = hands
            case RoundGoesOn():
                self._take_out_the_end(item)
            case NewRound() | StartNewRound():
                ends = item if isinstance(item, NewRound) else NewRound(0.0, Source.MANUAL)
                in_use = self._table_in_use
                self._forget_look(undoable=in_use)
                if in_use:
                    self._add(ends)
                if ends.source is Source.SCREEN:
                    self._taken_back, self._reported_over = set(), ends if in_use else None
            case ShuffleSeen(needs_confirmation=True):
                question = ShuffleQuestion(item.reason or "The shoe may have been shuffled.")
                self._asking = replace(self._asking, seen=question)
            case ShuffleSeen(source=source):
                self._shuffle(source)
            case Shuffle():
                self._shuffle(Source.MANUAL)
            case AnswerShuffle(shuffled=yes):
                self._answer_shuffle(yes)
            case AnswerRound(same=same):
                self._answer_round(same)
            case AddCard():
                self._add_typed(item)
            case CountCard(value=value):
                self._next_id -= 1
                self._add(_Gone(self._next_id, value_label(value)))
            case AnswerSameCard(card_id=card_id, same=same):
                if any(isinstance(e, _SameCard) and e.seen_id == card_id for e in self._journal):
                    self._add(_SameAnswer(card_id, same))
                elif card_id in self._state.maybe:
                    self._add(_SameAnswer(card_id, same, self._state.maybe[card_id]))
            case SetTarget(zone=zone):
                self._target = zone
                self._chosen_when_over, self._card_put_in = self.round_done, False
            case NextHand():
                if len(self._state.hands) > 1:
                    step = -1 if self._state.right_first else 1
                    self._go_to((self._state.active + step) % len(self._state.hands))
            case PickHand(hand=number):
                hands = self._state.hands
                if number < len(hands) and self._state.open(hands[number]):
                    self._go_to(number)
            case SayMove(round=number, hand=hand, action=action):
                self._say_move(number, hand, action)
            case ReportAction(action=action):
                self._forget_the_kept_word()
                hands = self._state.hands
                cards = self._state.first_values(hands[self.active_hand]) if hands else {}
                answer = isinstance(item, AnswerIsDone)
                self._add(_Reported(action, cards, self.dealer_up, answer))
            case CorrectCard(card_id=card_id, label=label):
                if card_id in self._state.cards or card_id in self._state.gone:
                    self._correct(card_id, label)
            case LeaveTotal(card_id=card_id):
                self._add(_LeftAsIs(card_id))
            case Undo():
                self._undo()
            case _:
                raise TypeError(f"the session does not handle {item!r}")

    def _go_to(self, hand: int) -> None:
        self._add(_Moved(hand))
        self._target = None if self.auto_target else self._target

    def _remember(self, item: TableEvent | UserCommand | _Mode) -> None:
        """If the user can still say, now or later, that the guess at the first look was wrong, then all that has
        happened since is done again.
        """
        asleep = (e.look for e in reversed(self._journal) if isinstance(e, _Unanswered) and e.look)
        if (look := self._look or next(asleep, None)) is not None:
            look.since.append(item)

    def _correct(self, card_id: int, label: str | None) -> None:
        state = self._state
        typed = state.typed_as.get(card_id) if card_id in state.merged else None
        if typed is not None:  # one card is shown, so this is about that one card, whatever was typed for it
            self._add(_SameAnswer(card_id, True, implied=True))
            if label is None:
                self._add(_Confirmed(typed, None, implied=True))
        self._add(_Confirmed(card_id, label))
        self._match_again(card_id)

    def _say_move(self, number: int, hand: int, action: Action) -> None:
        past = next((p for p in self._state.history if p.number == number), None)
        move = next((m for m in past.moves if m.hand == hand), None) if past else None
        if move is None or action not in (move.counted, move.other):
            return
        if action is move.counted and not move.assumed:
            return  # nothing new
        self._add(_Said(past.ends, hand, action))

    def _add_typed(self, item: AddCard) -> None:
        self._next_id -= 1
        label, state = value_label(item.value), self._state
        if item.round is not None and item.round != state.round:  # of a round that is over
            past = next((p for p in state.history if p.number == item.round), None)
            if past is None:
                return
            zone = item.zone or Zone.PLAYER
            joins = None
            if zone is Zone.PLAYER and item.hand is not None and item.hand < len(past.hands):
                joins = next(iter(past.hands[item.hand]), None)
            card = CardSeen(self._next_id, label, zone, 0.0, Source.MANUAL, joins=joins)
            self._add(_Late(card, past.ends))
            return
        zone, joins = item.zone or self.target, None  # before anything changes
        if self.starts_a_round(item):
            chosen = self._target
            self._do(_AutoRound(0.0, Source.MANUAL))
            self._target, self._chosen_when_over = chosen if chosen is Zone.OTHER else None, False
        elif item.zone is None and self.round_done and self._chosen_when_over:
            self._card_put_in = True
        hands = self._state.hands
        if zone is Zone.PLAYER and item.hand is not None and item.hand < len(hands):
            joins = next(iter(hands[item.hand].cards), None)
        self._add(CardSeen(self._next_id, label, zone, 0.0, Source.MANUAL, joins=joins))

    def _add_seen(self, card: CardSeen) -> None:
        """A card on the screen. It may be one that was typed in."""
        said = self._taken_out(card.card_id)
        known = card if said is None or said.label is None else replace(card, label=said.label)
        if (typed := self._typed_for(known)) is not None:
            self._add(_counted_with(card, typed))
        if said is not None:
            self._add(replace(said, implied=True))
        self._add(card)

    def _typed_for(self, seen: CardSeen, among: Container[int] | None = None) -> int | None:
        """The card typed in while watching that this one on the screen seems to be, if any. It must be of the same
        value and in the same place: matched anywhere, new cards would go missing. After a split the place is the
        hand. Only typed cards ``among`` these count, if that is given.
        """
        state = self._state
        if seen.source is not Source.SCREEN:
            return None
        asked = {typed for i, typed in state.maybe.items() if i in state.cards and i not in state.answers}
        found = [
            i
            for i in state.typed
            if i in state.awaited
            and i in state.cards
            and i not in asked
            and (among is None or i in among)
            and state.cards[i].event.zone is seen.zone
            and state.could_be(seen, state.cards[i].value)
        ]
        if seen.zone is Zone.PLAYER and len(state.hands) > 1:
            hand = next((h.cards for h in state.hands if seen.joins in h.cards), None)
            alone = [
                h.cards for h in state.hands if len(h.cards) == 1
            ]  # it may be the first card of one of these
            found = [i for i in found if (i in hand if hand is not None else [i] in alone)]
        return next(iter(found), None)

    def _match_again(self, card_id: int) -> None:
        """A card on the screen has just been read or named anew. It may be a typed one now."""
        card = self._state.cards.get(card_id)
        if card is None or card.event.source is not Source.SCREEN or card_id in self._state.merged:
            return
        if card_id in self._state.answers or card.round != self._state.round:
            return
        typed = self._typed_for(replace(card.event, label=card.label, needs_confirmation=False))
        if typed is not None:
            self._add(_counted_with(card.event, typed))

    def starts_a_round(self, command: UserCommand) -> bool:
        """Will this card be the first of the next round, without "New round" having been pressed?"""
        if not isinstance(command, AddCard) or command.zone is not None or command.round is not None:
            return False
        return self._moves_on()

    def _moves_on(self) -> bool:
        """Does the next card from the pad start the next round? A place chosen after the dealer was done is for one
        card that was forgotten.
        """
        if not self.round_done:
            return False
        if self._target is None:
            return True
        if not self._chosen_when_over:  # chosen while the round was on
            return self._target is not Zone.OTHER
        if self._card_put_in:
            return True
        # If I sat out, nothing of mine is to be put right, so what is entered belongs to the next round. Not a card of
        # the dealer: that one would pass for its up card, and every advice would be about the wrong one.
        return not self._state.playing and self._target is not Zone.DEALER

    @property
    def round_done(self) -> bool:
        """In manual mode: can the dealer take no more cards?"""
        return self.manual and self.auto_target and self._state.over()

    def set_manual(self, manual: bool) -> None:
        """Cards are typed in from now on, or watched. What is known stays known."""
        self.story.tell("set_manual", manual)
        if manual != self.manual:
            self._remember(_Mode(manual))
            self._add(_Mode(manual))
            self._target = None

    def set_rules(self, rules: Rules) -> None:
        """The same cards, at a table with other rules. The rounds that are over were played by the rules of their
        time, and are read as before.
        """
        self.story.tell("set_rules", rules)
        self.rules = rules
        self._hold_the_rules()
        self._asking = replace(self._asking, counted=None)
        self._replay()

    def _forget_the_kept_word(self) -> None:
        """What the user says now is newer than what they said when this round was counted before."""
        if any(isinstance(e, _Kept) and e.said for e in self._journal[self._start_of_round() :]):
            self._journal = [replace(e, said={}) if isinstance(e, _Kept) else e for e in self._journal]
            self._replay()

    def _hold_the_rules(self) -> None:
        """The present round is played by the rules of now from its first card, whatever has been put back into the
        journal or taken out of it.
        """
        start = self._start_of_round()
        self._journal[start:] = [e for e in self._journal[start:] if not isinstance(e, _TableRules)]
        if _rules_after(self._journal[:start], self._rules_at_first) != self.rules:
            self._journal.insert(start, _TableRules(self.rules))

    @property
    def manual(self) -> bool:
        return self._state.manual

    @property
    def auto_target(self) -> bool:
        """Does the next typed card go where the deal has got to?"""
        return self._auto_target

    @auto_target.setter
    def auto_target(self, value: bool) -> None:
        self.story.tell("auto_target", value)
        self._auto_target = value

    @property
    def right_first(self) -> bool:
        """Split hands are played from the right at this table, as far as has been seen."""
        return self._state.right_first

    @property
    def cards_on_table(self) -> bool:
        """Is a round being dealt or played?"""
        return bool(self._state.on_the_table())

    @property
    def numbers_on_table(self) -> tuple[int, ...]:
        """All the ids that the cards of this round have had, in the order of the deal. The money knows it by them."""
        here = set(self._state.on_the_table())
        return tuple(i for n, c in self._state.cards.items() if n in here for i in _numbers(c.event))

    def numbers_of_hand(self, hand: int) -> tuple[int, ...]:
        """The numbers that its cards were counted under first. They tell it from every other hand, and stay the same
        when rounds and shoes are numbered anew.
        """
        return self._state.first_numbers(self._state.hands[hand])

    @property
    def _table_in_use(self) -> bool:
        return self.cards_on_table

    def _add(self, entry: _Entry) -> None:
        self._journal.append(entry)
        if isinstance(entry, _SECOND_THOUGHTS):
            self._replay()
        else:
            self._state.apply(entry)
            self._check_shoe()

    # .. cards and rounds that the screen sees otherwise now ..

    def _is_counted(self, card_id: int) -> bool:
        return any(isinstance(e, CardSeen) and e.card_id == card_id for e in self._journal)

    def _lies_elsewhere(self, card: CardSeen) -> bool:
        """Has the screen just taken this card back, because it is somebody else's? It is the same card still, and it
        was dealt when it was.
        """
        i = card.card_id
        if i not in self._taken_back or not self._is_counted(i):
            return False
        # In another place it may be another typed card, unless the user has said that it is that one.
        settled = any(isinstance(e, _SameAnswer) and e.card_id == i and e.same for e in self._journal)
        self._journal = [
            e
            for e in _put_elsewhere(self._journal, card)
            if settled or not (isinstance(e, _SameCard | _MaybeSame) and e.seen_id == i)
        ]
        self._replay()
        self._match_again(i)
        return True

    def _taken_out(self, card_id: int) -> _Confirmed | None:
        """The screen had taken this card for one of the last round, but it is the first one of the next. So it comes
        out of the journal, and this is what the user has said about it.
        """
        said: _Confirmed | None = None
        rest: list[_Entry] = []
        for entry in self._journal:
            match entry:
                case _Confirmed(card_id=i) if i == card_id:
                    said = entry
                case (
                    CardSeen(card_id=i)
                    | CardRelabelled(card_id=i)
                    | CardRetracted(card_id=i)
                    | _SameAnswer(card_id=i)
                    | _LeftAsIs(card_id=i)
                    | _SameCard(seen_id=i)
                    | _MaybeSame(seen_id=i)
                ) if i == card_id:
                    pass
                case _:
                    rest.append(entry)
        if len(rest) < len(self._journal):
            self._journal = rest
            self._replay()
        return said

    def _take_out_the_end(self, item: RoundGoesOn) -> None:
        """The screen has reported the last round as over, but a window had only covered the table. So the round goes on
        where it was. What came after its end belongs to it, too, up to where the user has ended it, if they have.
        """
        self._journal = _counted_once(self._journal, dict(item.twice))
        ends, self._reported_over = self._reported_over, None
        end = next((n for n, e in enumerate(self._journal) if e is ends), None)
        if end is None:  # the user had ended it before, or has taken that back
            self._replay()
            return
        start, before = self._start_of_round(end), self._journal[end - 1]
        named = [e.card_id for e in self._journal[end:] if isinstance(e, _Confirmed)]
        round_, rest = self._opened(end)
        # An answer about the shoe is about the cards on the table, which had not gone away.
        shuffle = next((e for e in rest if isinstance(e, NewRound | _Shuffled)), None)
        if not any(isinstance(e, _Answered) and e.shuffle is shuffle for e in rest):
            shuffle = None
        rest = [e for e in rest if e is not shuffle]
        next_end = (n for n, e in enumerate(rest) if isinstance(e, NewRound | _Shuffled))
        n = next(next_end, len(rest))
        # How the cards of the round lie in hands is known. If more of them have come, the screen says it again.
        since = [e for e in rest[:n] if not isinstance(e, HandsLayout)]
        rules = [e for e in (*round_, *since) if isinstance(e, _TableRules)][-1:]
        whole = [*rules, *(e for e in (*round_, *since) if not isinstance(e, _TableRules))]
        since_then = self._covered
        asleep = before if isinstance(before, _Unanswered) else _Unanswered(None, frozenset())
        self._look, self._covered = asleep.look, set(asleep.covered)
        self._journal = [*self._journal[:start], *whole]
        if shuffle is not None:
            self._begin_the_shoe_at(start, shuffle)
        self._replay()
        self._find_again(
            {e.card_id for e in round_ if isinstance(e, CardSeen)}.intersection(item.cards), since
        )
        for card_id in named:
            self._match_again(card_id)
        if later := rest[n:]:  # it is over, but for another reason
            self._fall_asleep()
            self._journal += later
            self._look, self._covered = None, since_then
        self._hold_the_rules()
        self._replay()

    def _find_again(self, old: Container[int], since: Sequence[_Entry]) -> None:
        """Cards that were typed in while the table was covered may be ``old`` ones, and those that the screen has seen
        since then may be ones that had been typed in.
        """
        cards = [e for e in since if isinstance(e, CardSeen)]
        typed = {e.card_id for e in cards if e.source is Source.MANUAL}
        for i, card in [(i, c) for i, c in self._state.cards.items() if i in old]:
            partner = self._state.typed_as.get(i)
            if partner in typed or i in self._state.answers:
                continue
            same = self._typed_for(replace(card.event, label=card.label, joins=i), typed)
            if same is None:
                continue
            if partner is None:
                self._add(_counted_with(card.event, same))
            elif card.event.zone is not Zone.OTHER:  # it has been typed in twice
                self._journal = [
                    e for e in self._journal if not (isinstance(e, CardSeen) and e.card_id == same)
                ]
                self._replay()
        for card in cards:
            if not self._uncovered(card):
                self._match_again(card.card_id)

    def _opened(self, end: int) -> tuple[list[_Entry], list[_Entry]]:
        """The entries of the round that ends there, as if it had not ended, and those that come after that. What was
        added to the round or said about it afterwards is a part of it. What was said about its moves is kept for when
        it is over.
        """
        start = self._start_of_round(end)
        entries, rest = self._as_it_is_now(end)
        round_ = entries[start:]
        if not rest or not isinstance(ends := rest[0], NewRound):
            return round_, rest
        past = next((p for p in self._state.history if p.ends is ends), None)
        round_ = [e for e in round_ if not isinstance(e, _Kept | _Unanswered)]
        if past is not None and past.said:
            round_.append(_Kept(past.hands, past.said))
        return round_, [e for e in rest[1:] if not (isinstance(e, _Said) and e.ends is ends)]

    # .. watching begins ..

    def first_look(self, events: Iterable[TableEvent]) -> None:
        """Watching begins now, and this is what already lies on the table.

        Some of these cards may have been counted before: typed in, or seen before the table was chosen again. If it
        is still the same round, what the screen shows takes the place of what was known. The user is asked if that
        is not certain, and until then the likelier of the two counts.
        """
        events = tuple(events)
        self.story.tell("first_look", events)
        self._forget_look()
        self._journal = [e for e in self._journal if not isinstance(e, _Unanswered)]
        self._first_id = self._last_id
        self._taken_back, self._reported_over = set(), None
        self._cleared, self._cleared_before = (), self._cleared_before + self._cleared
        numbered = tuple(self._numbered(e) for e in events)
        self._take_look(tuple(e for e in numbered if not isinstance(e, HandTotal | HandsCleared)))
        for event in numbered:
            if isinstance(event, HandTotal | HandsCleared):
                self._do(event)

    def _take_look(self, events: tuple[TableEvent, ...], same: bool | None = None) -> None:
        """``same`` is the user's answer, if the question has been asked already."""
        lying, later = _until_cleared(events)
        lying = _once_each(lying)
        shown = _shown(lying)
        end = self._end_of_known_round()
        known = self._not_cleared(self._known_round(self._as_it_is_now(end)[0]), shown)
        pairs = same_round.pair_up(known, shown)
        sure = 0.0
        if shown and any(card.label is not None for card in known):
            sure = same_round.how_sure(known, shown, pairs, self._not_changed(end))
        guess = sure >= 0.5 if same is None else same
        look = None
        if same is None and 1 - same_round.SURE < sure < same_round.SURE:
            reason = f"Counted before: {_in_words(known)}. On the table now: {_in_words(shown)}."
            question = RoundQuestion(f"{reason} The same cards must not count twice.")
            look = _Look(question, guess, events, _light(self._journal), self._asking, self._next_id)
        if guess:
            self._go_on(end, known, pairs, lying)
        else:
            if self._table_in_use:
                self._add(NewRound(0.0) if shown else _NothingThere(0.0))
            later = events
        self._look = look
        for event in later:  # the round may be over by now, and the question with it
            self._do(event)
        if look is not None:
            look.since.clear()

    def _not_cleared(
        self, known: Sequence[same_round.Counted], shown: Sequence[same_round.Shown]
    ) -> list[same_round.Counted]:
        """The cards that are still on the table. A hand that was seen to go is there after all if all of it is shown."""
        gone = {i for hand in self._cleared_before for i in hand}
        lying = [c for c in known if c.id not in gone]
        taken = same_round.pair_up(lying, shown).values()
        left = [s for s in shown if s not in taken]
        for ids in self._cleared_before:
            hand = [c for c in known if c.id in ids]
            pairs = same_round.pair_up(hand, left)
            if len(pairs) == len(hand) and all(c.fits(pairs[c.id]) for c in hand):
                gone.difference_update(ids)
                left = [s for s in left if s not in pairs.values()]
        return [c for c in known if c.id not in gone]

    def _end_of_known_round(self) -> int:
        """Where the present round ends in the journal, or the last one if there are no cards on the table."""
        if self._table_in_use:
            return len(self._journal)
        ends = (n for n, e in enumerate(self._journal) if isinstance(e, NewRound | _Shuffled))
        return max(ends, default=len(self._journal))

    def _not_changed(self, end: int) -> float:
        """How likely the round that ends there still lies on the table, before anybody looks."""
        if end == len(self._journal):
            return same_round.NOT_CHANGED
        ended: Any = self._journal[end]
        if isinstance(ended, _NothingThere):
            return same_round.NOTHING_AT_FIRST
        return same_round.SAID_TO_BE_OVER if ended.source is Source.MANUAL else same_round.SEEN_TO_END

    def _as_it_is_now(self, end: int) -> tuple[list[_Entry], list[_Entry]]:
        """The journal up to ``end``, followed by what was added to the round that ends there, or said about its
        cards, after it had ended; and what else comes after ``end``.
        """
        head, tail = self._journal[:end], self._journal[end:]
        if not tail or not isinstance(ends := tail[0], NewRound):
            return head, tail
        of_it = {e.card_id for e in head[_round_start(head) :] if isinstance(e, CardSeen)}
        of_it |= {e.card.card_id for e in tail if isinstance(e, _Late) and e.ends is ends}
        later: list[_Entry] = []
        rest: list[_Entry] = []
        for entry in tail:
            match entry:
                case _Late(card=card) if entry.ends is ends:
                    later.append(card)
                case _Confirmed(card_id=i) | _SameAnswer(card_id=i) | _LeftAsIs(card_id=i) if i in of_it:
                    later.append(entry)
                case _:
                    rest.append(entry)
        return [*head, *later], rest

    def _known_round(self, entries: Sequence[_Entry]) -> list[same_round.Counted]:
        """The cards of the round that these entries end with, also those that turned out to be none."""
        state = self._replayed(entries)
        read_as: dict[int, str] = {}
        cards: dict[int, CardSeen] = {}
        for entry in entries[_round_start(entries) :]:
            match entry:
                case CardSeen(card_id=i, label=label, source=source):
                    cards[i] = entry
                    if source is Source.SCREEN:
                        read_as[i] = label
                case CardRelabelled(card_id=i, label=label) if i in cards:
                    read_as[i] = label
        named = {e.card_id: e.label for e in entries if isinstance(e, _Confirmed)}
        hidden, manual = set(), self._manual_at_first  # typed in while watching
        for entry in entries:
            manual = _mode_after((entry,), manual)
            if isinstance(entry, CardSeen) and entry.source is Source.MANUAL and not manual:
                hidden.add(entry.card_id)
        # As they lie in their hands. They were dealt to and fro, and two split hands may have the same card.
        place = {i: n for n, i in enumerate(state.on_the_table())}
        return [
            same_round.Counted(
                i,
                state.cards[i].label if i in state.cards else None,
                card.zone,
                read_as.get(i),
                i in named,
                i in hidden,
            )
            for i, card in sorted(cards.items(), key=lambda item: place.get(item[0], len(place)))
            if i in state.cards or (i in named and named[i] is None)
        ]

    def _go_on(
        self,
        end: int,
        known: Sequence[same_round.Counted],
        pairs: Mapping[int, same_round.Shown],
        lying: Sequence[TableEvent],
    ) -> None:
        """The round goes on, and from now on its cards are those that lie on the table."""
        start = self._start_of_round(end)
        round_, rest = self._opened(end)
        before = {e.card_id: e for e in round_ if isinstance(e, CardSeen)}
        now = {e.card_id: e for e in lying if isinstance(e, CardSeen)}
        taken = {}
        for card in known:
            if card.id not in pairs:
                continue
            new = now.pop(pairs[card.id].id)
            if card.certain or (card.fits(pairs[card.id]) and not before[card.id].needs_confirmation):
                new = replace(new, needs_confirmation=False)  # it was clear before
            elif card.read_as is not None and not card.fits(pairs[card.id]):
                new = _read_differently(new, pairs[card.id].label, card.label)
            taken[card.id] = new
        others = [e for e in lying if not isinstance(e, CardSeen) or e.card_id in now]
        doubts = [e for e in others if isinstance(e, ShuffleSeen)]
        new_ones = [e for e in others if not isinstance(e, ShuffleSeen)]
        round_ = _with_cards(round_, taken)
        if rest and isinstance(rest[0], _Shuffled):  # what lies there is from the old shoe, all of it
            self._journal[start:] = [*round_, *new_ones, *rest]
        else:
            self._journal[start:] = [*round_, *rest, *new_ones]
            # The parts of the table may have been marked anew. Then the cards that were found say so.
            as_before = pairs and all(c.zone is pairs[c.id].zone for c in known if c.id in pairs)
            self._covered = {
                (c.id, zone)
                for c in known
                if c.label is not None and c.id not in pairs
                for zone in ((c.zone,) if as_before else Zone)
            }
        self._replay()
        for event in doubts:
            self._do(event)

    def _uncovered(self, seen: CardSeen) -> bool:
        """Is this a card that was counted before the first look, but could not be seen then?"""
        if not self._covered:
            return False
        shown = same_round.Shown(seen.card_id, seen.label, seen.zone)
        known = [
            c
            for c in self._known_round(self._journal)
            if (c.id, seen.zone) in self._covered and c.fits(shown)
        ]
        if not known or seen.source is not Source.SCREEN:
            return False
        card = min(known, key=lambda c: c.zone is not seen.zone)
        start = self._start_of_round()
        round_ = [
            e for e in self._journal[start:] if not (isinstance(e, CardSeen) and e.card_id == seen.card_id)
        ]
        self._journal[start:] = _with_cards(round_, {card.id: seen})
        self._covered = {(i, zone) for i, zone in self._covered if i != card.id}
        self._replay()
        return True

    def _answer_round(self, same: bool) -> None:
        look = self._look
        if look is None:
            return
        answer = _Answered(self._asking, look=look, journal=_light(self._journal))
        self._look = None
        if same is not look.same:
            self._journal, self._asking, self._next_id = list(look.journal), look.asking, look.typed
            self._target, self._taken_back, self._reported_over = None, set(), None
            self._hold_the_rules()
            self._replay()
            self._take_look(look.events, same)
            for item in look.since:
                if isinstance(item, _Mode):
                    self.set_manual(item.manual)
                else:
                    self._do(item)
        self._journal.append(answer)

    def _forget_look(self, *, undoable: bool = False) -> None:
        """Another round begins. What was not answered by now stays as it was guessed, unless that is taken back."""
        if undoable:
            self._fall_asleep()
        self._target, self._card_put_in = None, False
        self._look, self._covered = None, set()

    def _fall_asleep(self) -> None:
        """The round ends with the next entry. If it does not after all, the first look is needed again."""
        if self._look is not None or self._covered:
            self._journal.append(_Unanswered(self._look, frozenset(self._covered)))

    # .. shuffles ..

    def _shuffle(self, source: Source) -> None:
        if self._table_in_use:
            self._state.apply(NewRound(0.0))  # that completes its decisions
        self._forget_look(undoable=True)
        self._gather_decisions(all_of_them=True)
        self._journal.append(_Shuffled(self._asking, source, self._state.right_first))
        self._forget_old_shoes()
        self._asking = _Asking()
        self._replay()

    def _answer_shuffle(self, yes: bool) -> None:
        """A shuffle that was missed happened before the cards now on the table were dealt. If it was the count that gave
        it away, then before those of the round in which it did."""
        before = self._asking
        if before.question is None:
            return
        shuffle = None
        if yes:
            self._gather_decisions(all_of_them=True)
            shuffle = _Shuffled(before, Source.MANUAL, self._state.right_first)
            first = self.round if before.seen is not None else before.counted_in
            ends = next((p.ends for p in self._state.history if p.number == first), None)
            end = next((n for n, e in enumerate(self._journal) if e is ends), None)
            self._begin_the_shoe_at(self._start_of_round(end), shuffle)
            self._asking = _Asking()
        else:
            self._asking = _Asking(silent_until=self.cards_seen + round(0.1 * 52 * self.rules.decks))
        self._journal.append(_Answered(before, shuffle))
        self._replay()

    def _begin_the_shoe_at(self, start: int, shuffle: _Shuffled) -> None:
        """Puts the shuffle before the round that starts there. What was added or said since then about earlier rounds
        belongs to the old shoe all the same, and goes before it, too.
        """
        old, new = self._journal[:start], self._journal[start:]
        shoe = 1 + self._forgotten_shoes + sum(isinstance(e, _Shuffled) for e in old)
        self._forget_rounds((shoe, self._replayed(old).round), (shoe + 1, 0))
        ends = {id(e) for e in old if isinstance(e, NewRound)}
        theirs = {e.card_id for e in old if isinstance(e, CardSeen | _Gone)}
        theirs |= {e.card.card_id for e in new if isinstance(e, _Late) and id(e.ends) in ends}

        def of_the_old(e: _Entry) -> bool:
            if isinstance(e, _Late | _Said):
                return id(e.ends) in ends
            return isinstance(e, _Confirmed | _SameAnswer | _LeftAsIs) and e.card_id in theirs

        self._journal = [*old, *filter(of_the_old, new), shuffle, *(e for e in new if not of_the_old(e))]

    def _undo(self) -> None:
        """Take back the last thing that happened, whole. The mode is no such thing, it is a choice."""
        manual = self.manual
        asking = replace(self._asking, counted=None)  # if it still does not fit, that will be noticed
        for n in reversed(range(len(self._journal))):
            entry = self._journal[n]
            if isinstance(entry, _Mode | _Kept | _TableRules):
                continue
            del self._journal[n]
            if isinstance(entry, HandsLayout | _SameCard | _MaybeSame):
                continue
            while (
                n > 0 and isinstance(said := self._journal[n - 1], _Confirmed | _SameAnswer) and said.implied
            ):
                del self._journal[n - 1]
                n -= 1
            if isinstance(entry, CardSeen) and entry.source is Source.MANUAL:
                start = self._start_of_round(n)
                alone = all(isinstance(e, _NOT_UNDONE) for e in self._journal[start:n])
                if alone and start > 0 and isinstance(self._journal[start - 1], _AutoRound):
                    del self._journal[start - 1]  # it came with that card
                    n -= 1
            if isinstance(entry, _Shuffled | _Answered):
                asking = entry.asking
            if isinstance(entry, _Answered) and entry.look is not None:
                self._look, self._journal = entry.look, list(entry.journal)
            elif isinstance(entry, _Answered) and entry.shuffle is not None:
                self._journal = [e for e in self._journal if e is not entry.shuffle]
            elif n > 0 and isinstance(before := self._journal[n - 1], _Unanswered):
                del self._journal[n - 1]
                self._look, self._covered = before.look, set(before.covered)
            break
        self._asking = asking
        self._target = None
        self._hold_the_rules()
        self._replay()
        if self.manual != manual:
            self._add(_Mode(manual))

    # .. the journal ..

    def _start_of_round(self, end: int | None = None) -> int:
        """Where in the journal the present round begins, or the one that ends at ``end``."""
        return _round_start(self._journal, end)

    def _forget_old_shoes(self) -> None:
        shuffles = [n for n, e in enumerate(self._journal) if isinstance(e, _Shuffled)]
        if len(shuffles) <= SHOES_TO_UNDO:
            return
        end = shuffles[-SHOES_TO_UNDO - 1] + 1
        old, rest = self._journal[:end], self._journal[end:]
        self._forgotten += self._rounds_of_old_shoes(old)
        # The answer that put the last of the old shuffles there cannot be taken back any more.
        self._journal = [e for e in rest if not (isinstance(e, _Answered) and e.shuffle is old[-1])]
        self._forgotten_shoes += sum(isinstance(e, _Shuffled) for e in old)
        self._manual_at_first = _mode_after(old, self._manual_at_first)
        self._rules_at_first = _rules_after(old, self._rules_at_first)
        self._right_first_at_first = old[-1].right_first
        self._collected = {(shoe, n) for shoe, n in self._collected if shoe > self._forgotten_shoes}
        self._handed = {key: d for key, d in self._handed.items() if key[0] > self._forgotten_shoes}

    def _rounds_of_old_shoes(self, journal: Sequence[_Entry]) -> list[MyRound]:
        """The rounds in which I had cards, of every shoe that ends in ``journal``."""
        ends = (n for n, e in enumerate(journal) if isinstance(e, _Shuffled))
        return [
            replace(r, open=False, shoe=shoe)
            for shoe, n in enumerate(ends, start=1 + self._forgotten_shoes)
            for r in self._ended(journal[:n]).rounds()
        ]

    def _ended(self, journal: Sequence[_Entry]) -> _Replay:
        """The state after these entries with the round on the table over, which is how a shuffle leaves it."""
        state = self._replayed(journal)
        if state.on_the_table():
            state.apply(NewRound(0.0))
        return state

    def _replay(self) -> None:
        self._state = self._replayed(self._journal)
        if self._weigh_the_answers():
            self._state = self._replayed(self._journal)
        self._check_shoe()

    def _weigh_the_answers(self) -> bool:
        """An answer says what is done with the cards that it was given for. If one of these turns out to be another
        one before the game has gone on, then the hand is a new question. Says whether anything has changed.
        """
        state, changed = self._state, False
        now = state.first_values(*state.hands)
        last: _Reported | None = None
        for entry in reversed(self._journal[self._start_of_round() :]):
            if isinstance(entry, CardSeen) and state.is_new(entry):
                break
            if not isinstance(entry, _Reported):
                continue
            if last is not None and last.cards.keys().isdisjoint(entry.cards):
                break  # the user has gone on to the next hand
            last = entry
            if entry.answer:
                known = entry.dealer_up == state.dealer_up
                holds = known and all(now.get(number) == value for number, value in entry.cards.items())
                changed = changed or holds is not entry.holds
                entry.holds = holds
        return changed

    def _replayed(self, journal: Sequence[_Entry]) -> _Replay:
        """The state after these entries, of which only those since the last shuffle matter."""
        start = max((n + 1 for n, e in enumerate(journal) if isinstance(e, _Shuffled)), default=0)
        answers: dict[int, bool] = {}
        pairs: dict[int, int] = {}  # by the id of the card on the screen: the typed card that it may be
        struck = set()
        named = set()
        for e in journal[start:]:
            match e:
                case _SameCard(seen_id=i, typed_id=typed):
                    pairs[i] = typed
                case _SameAnswer(card_id=i, same=same, typed_id=typed):
                    answers[i] = same
                    if typed is not None:
                        pairs[i] = typed
                case _Confirmed(card_id=i, label=label):
                    named.add(i)
                    if label is None:
                        struck.add(i)
        same = {i: typed for i, typed in pairs.items() if answers.get(i, True)}
        late: dict[int, list[CardSeen]] = {}
        said: dict[int, dict[int, Action]] = {}
        for e in journal[start:]:
            if isinstance(e, _Late):
                late.setdefault(id(e.ends), []).append(e.card)
            elif isinstance(e, _Said):
                said.setdefault(id(e.ends), {})[e.hand] = e.action
        state = _Replay(
            _rules_after(journal[:start], self._rules_at_first),
            _mode_after(journal[:start], self._manual_at_first),
            _truth(journal[start:]),
            named=frozenset(named),
            struck=frozenset(struck),
            typed_as=same,
            seen_as={typed: i for i, typed in same.items()},
            answers=answers,
            late=late,
            said=said,
            advised=self._advised,
            table=self._table_shows,
            right_first=journal[start - 1].right_first if start else self._right_first_at_first,
        )
        for entry in journal[start:]:
            state.apply(entry)
        return state

    def _check_shoe(self) -> None:
        """Does what was seen still fit in one shoe?"""
        seen, size = self.cards_seen, 52 * self.rules.decks
        value = self._state.overdrawn
        if value is not None:
            full = full_shoe(self.rules.decks)[value - 1]
            name = "tens" if value == 10 else "aces" if value == 1 else f"{value}s"
            reason = f"I have counted {self._state.seen[value - 1]} {name}, but the shoe only has {full}."
        elif seen > size * min(0.95, self.rules.penetration + PENETRATION_MARGIN):
            reason = f"{seen} of {size} cards are out, more than your usual reshuffle point."
        else:
            reason = ""
        asking = self._asking
        if not reason or seen < asking.silent_until:
            self._asking = replace(asking, counted=None)  # a correction may have settled it
        elif asking.question is None:
            question = ShuffleQuestion(f"{reason} Was the shoe shuffled before this round?")
            self._asking = replace(asking, counted=question, counted_in=self._state.round)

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
        return 1 + self._forgotten_shoes + sum(isinstance(e, _Shuffled) for e in self._journal)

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
    def checked_upcard(self) -> int | None:
        """The dealer's card, once I can act. Then the dealer has looked for blackjack and has none, which says a
        little about the hidden card, and so about all the others. None before that, and when it is turned over."""
        dealt = sum(len(h.cards) for h in self._state.hands) >= 2
        return self.dealer_up if dealt and not self._state.dealer_playing else None

    @property
    def active_hand(self) -> int:
        return min(self._state.active, max(0, len(self._state.hands) - 1))

    @property
    def journal(self) -> tuple[str, ...]:
        """What it has made of the ``story``, for somebody who looks for a mistake. Undo takes the last entry back."""
        return tuple(repr(entry)[:_JOURNAL_LINE] for entry in self._journal)

    @property
    def last_thing(self) -> object | None:
        """What Undo would take back: the same thing as long as nothing else happens."""
        return next((e for e in reversed(self._journal) if not isinstance(e, _NOT_UNDONE)), None)

    @property
    def can_undo(self) -> bool:
        return self.last_thing is not None

    @property
    def target(self) -> Zone:
        """Where the next typed card goes."""
        if self._moves_on():
            fresh = self._chosen_when_over and not self._card_put_in  # chosen for the card that comes next
            return self._target if self._target and (fresh or self._target is Zone.OTHER) else Zone.PLAYER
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

    def hand_views(
        self,
        advice: Callable[[HandQuery], Advice | None],
        thinking: Callable[[HandQuery], bool] = lambda query: True,
        said: Mapping[int, Action | None] = MappingProxyType({}),
    ) -> tuple[HandView, ...]:
        """``advice`` gives None if it has no answer, and ``thinking`` says whether there will be one. ``said`` names the
        hands whose advice is shown only after the user has said what they would do, and what that was, or None.
        """
        queries = self.queries()
        views = []
        for n, hand in enumerate(self._state.hands):
            total, soft = hand_total(self._state.values(hand.cards))
            found = advice(queries[n]) if n in queries else None
            answer = said.get(n)
            if n in queries and n in said and answer is None:
                self._advised.setdefault(queries[n], ())
            elif found is not None:
                self._advised[queries[n]] = (found.best,) if answer is None else (found.best, answer)
            views.append(
                HandView(
                    cards=self._views(hand.cards),
                    total=total,
                    soft=soft,
                    from_split=hand.from_split,
                    status=self._state.status(hand),
                    advice=found,
                    pending=n in queries and found is None and thinking(queries[n]),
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
        cards = self._state.cards
        return tuple(
            CardView(i, cards[i].label, cards[i].unsure, cards[i].event.source is Source.MANUAL) for i in ids
        )

    @property
    def typed_cards(self) -> tuple[CardView, ...]:
        """The cards typed in during this shoe that count, oldest first, also those that left the table unseen."""
        state = self._state
        return tuple(
            CardView(i, state.gone[i] if i in state.gone else state.cards[i].label, typed=True)
            for i in state.typed
        )

    def past_rounds(self, number: int = 10) -> tuple[RoundView, ...]:
        """The rounds of this shoe that are over, newest first."""
        return tuple(
            RoundView(
                p.number,
                self._views(p.dealer),
                tuple(self._views(hand) for hand in p.hands),
                self._views(p.others),
                p.moves,
            )
            for p in reversed(self._state.history[-number:])
        )

    def questions(self) -> tuple[Question, ...]:
        """Everything the user should be asked, most urgent first: is it still the same round, then what the present
        move hangs on, and then the shoe and all the rest."""
        state = self._state
        cards = [
            CardQuestion(i, c.label, c.event.candidates, c.event.picture)
            for i, c in state.questions().items()
        ]
        same = [SameCardQuestion(i, c.label, c.event.zone) for i, c in state.twins_in_doubt().items()]
        totals = [question for _, question in self._totals_in_question()]
        decisive = {*state.dealer[:1], *(i for hand in state.hands for i in hand.cards)}

        def is_urgent(question: CardQuestion | SameCardQuestion | TotalQuestion) -> bool:
            if isinstance(question, TotalQuestion):
                return not decisive.isdisjoint(card.card_id for card in question.cards)
            return question.card_id in decisive

        about_cards = (*same, *totals, *cards)
        urgent, others = filter(is_urgent, about_cards), filterfalse(is_urgent, about_cards)
        return tuple(
            filter(None, (self._look and self._look.question, *urgent, self._asking.question, *others))
        )

    def _totals_in_question(self) -> list[tuple[Lying, TotalQuestion]]:
        return self._printed.in_question(self._lying(), self._state.left_as_is)

    def _lying(self) -> list[Lying]:
        """The hands of this round and of the one before it."""
        state = self._state
        hands: list[tuple[int | None, Zone, int | None, Sequence[int]]] = [
            *((None, Zone.PLAYER, n, hand.cards) for n, hand in enumerate(state.hands)),
            (None, Zone.DEALER, None, state.dealer),
            (None, Zone.OTHER, None, state.others),
        ]
        for past in state.history[-1:]:
            if past.number > state.round - QUESTION_LIFETIME:
                hands += [(past.number, Zone.PLAYER, n, ids) for n, ids in enumerate(past.hands)]
                hands += [(past.number, Zone.DEALER, None, past.dealer)]
                hands += [(past.number, Zone.OTHER, None, past.others)]
        return [
            Lying(zone, tuple(map(self._counted, self._views(ids))), n, number)
            for number, zone, n, ids in hands
        ]

    def _counted(self, view: CardView) -> Counted:
        state, i = self._state, view.card_id
        event = state.cards[i].event
        chances = dict(event.candidates) or {event.label: 1.0}
        if view.label != event.label:  # it has been read again since then
            chances = {view.label: 0.95, event.label: 0.05}
        return Counted(view, chances, view.typed or i in state.named or i in state.merged)

    def number_on_screen(self, card_id: int) -> int | None:
        """The number by which whoever watches the table knows this card, if they have seen it."""
        card = self._state.cards.get(card_id)
        if card is None or card.event.source is not Source.SCREEN or card_id <= self._first_id:
            return None
        return card_id - self._first_id

    def label_on_screen(self, number: int) -> str | None:
        """What the card that they know by this number counts as now."""
        card = self._state.cards.get(number + self._first_id)
        return None if card is None else card.label

    def card_image(self, card_id: int) -> tuple[np.ndarray | None, str, float]:
        """(patch, label the recogniser gave, its confidence), for saving a correction.

        There is no patch for a typed card, nor for one that has been taken back in the meantime.
        """
        if card_id not in self._state.cards:
            return None, "", 0.0
        event = self._state.cards[card_id].event
        return event.patch, event.label, event.confidence

    def my_rounds(self) -> tuple[MyRound, ...]:
        """The rounds in which I had cards, as far back as Undo reaches, oldest first. The money follows them."""
        rounds = self._state.rounds()
        if rounds and rounds[-1].open and self._state.over():
            # What it comes to is known, and so is what its moves are taken to have been: the money says so at once.
            rounds[-1] = replace(self._ended(self._journal).rounds()[-1], open=True)
        return (*self._rounds_of_old_shoes(self._journal), *(replace(r, shoe=self.shoe) for r in rounds))

    def take_forgotten(self) -> tuple[MyRound, ...]:
        """Rounds that have dropped out of ``my_rounds`` for good, each handed out once."""
        gone, self._forgotten = tuple(self._forgotten), []
        return gone

    def take_rewrites(self) -> list[tuple[int, int, tuple[Draft, ...]]]:
        """(shoe, round, decisions) of rounds that were handed out and have turned out otherwise since, such as when
        the user says that a double was none. These decisions take the place of the earlier ones. Call this after
        ``collect_decisions``, which notices them.
        """
        rewrites, self._rewrites = self._rewrites, {}
        return [(shoe, number, drafts) for (shoe, number), drafts in rewrites.items()]

    def collect_decisions(self) -> list[tuple[int, Draft]]:
        """(shoe, decision) for every finished round, each round handed out once.

        A round with a card that the user is still being asked about waits for the answer.
        """
        if self._look is None:  # or else the last round may not be over
            self._gather_decisions()
        ready, self._outbox = self._outbox, []
        return ready

    def _note_the_signs(self) -> None:
        """The present shoe as it stands now, which may be less than before: Undo takes rounds back."""
        shoe = self.shoe
        earlier = {key: found for key, found in self._signs.items() if key[0] < shoe}
        self._signs = earlier | {(shoe, p.number): p.signs for p in self._state.history}

    @property
    def alone(self) -> bool:
        """Nobody else has been seen at the table for a while."""
        recent = self._state.history[-_ALONE_AFTER:]
        return not self._state.others and not any(p.others for p in recent)

    def rules_doubt(self) -> str:
        """A sentence for the panel when the cards do not fit the settings, or nothing."""
        if self._look is None:  # or else the last round may not be over
            self._note_the_signs()
        return rules_check.doubt(self._signs, self.rules, self.shoe)

    def _forget_rounds(self, first: tuple[int, int], end: tuple[int, int] | None = None) -> None:
        """There are no such rounds (shoe, number) any more, from the ``first`` one on and before ``end``: they have been
        taken back, or they have got other numbers."""

        def gone(key: tuple[int, int]) -> bool:
            return first <= key and (end is None or key < end)

        self._signs = {key: signs for key, signs in self._signs.items() if not gone(key)}
        for key in [key for key, drafts in self._handed.items() if drafts and gone(key)]:
            self._handed[key] = self._rewrites[key] = ()

    def _gather_decisions(self, *, all_of_them: bool = False) -> None:
        self._note_the_signs()  # before a shuffle puts the shoe out of reach
        shoe = self.shoe
        # One that was over and is on the table again may still be put right. It is written down anew at its end.
        self._forget_rounds((shoe, self._state.round + 1 if self.cards_on_table else self._state.round))
        open_ = (*self._state.questions().values(), *self._state.twins_in_doubt().values())
        totals = (hand.round or self._state.round for hand, _ in self._totals_in_question())
        doubtful = set() if all_of_them else {*(card.round for card in open_), *totals}
        for number, drafts in self._state.finished.items():
            key = (shoe, number)
            if number in doubtful:
                continue
            if key not in self._collected:
                self._collected.add(key)
                self._handed[key] = tuple(drafts)
                self._outbox.extend((shoe, d) for d in drafts)
            elif self._handed.get(key, tuple(drafts)) != tuple(drafts):
                self._handed[key] = self._rewrites[key] = tuple(drafts)


def _round_start(entries: Sequence[_Entry], end: int | None = None) -> int:
    """Where the round begins that the entries end with, or the one that ends at ``end``."""
    start = len(entries) if end is None else end
    while start > 0 and not isinstance(entries[start - 1], NewRound | _Shuffled):
        start -= 1
    return start


def _counted_with(seen: CardSeen, typed_id: int) -> _SameCard | _MaybeSame:
    """What a card on the screen is to a typed one of the same value in the same place. In a hand of mine or of the
    dealer it is taken to be that card. Among the other players it is more likely another hand's card.
    """
    return (_MaybeSame if seen.zone is Zone.OTHER else _SameCard)(seen.card_id, typed_id)


def _rules_after(entries: Iterable[_Entry], rules: Rules) -> Rules:
    """The rules of the table after these entries, if they were ``rules`` before."""
    for entry in entries:
        if isinstance(entry, _TableRules):
            rules = entry.rules
    return rules


def _mode_after(entries: Iterable[_Entry], manual: bool) -> bool:
    """Whether cards are typed in after these entries, if they were (or not) before."""
    for entry in entries:
        if isinstance(entry, _Mode):
            manual = entry.manual
    return manual


def _truth(entries: Iterable[_Entry]) -> dict[int, str | None]:
    """The last word on every card that was read again or named by the user.

    The user knows better than a second reading. But when the tracker takes a card back, it goes in any case: if it
    lies there after all, it is reported again.
    """
    truth: dict[int, str | None] = {}
    named: set[int] = set()
    for entry in entries:
        match entry:
            case _Confirmed(card_id=i, label=label):
                truth[i] = label
                named.add(i)
            case CardRelabelled(card_id=i, label=label) if i not in named:
                truth[i] = label
            case CardRetracted(card_id=i):
                truth[i] = None
    return truth


def _renumbered[T](item: T, first: int) -> T:
    """The same with ids that count from ``first``."""
    match item:
        case CardSeen(card_id=i, joins=joins):
            return replace(item, card_id=i + first, joins=None if joins is None else joins + first)
        case CardRelabelled(card_id=i) | CardRetracted(card_id=i):
            return replace(item, card_id=i + first)
        case HandsLayout(hands=groups) | HandsCleared(hands=groups):
            return replace(item, hands=tuple(tuple(i + first for i in group) for group in groups))
        case HandTotal(cards=cards):
            return replace(item, cards=tuple(i + first for i in cards))
        case RoundGoesOn(cards=cards, twice=twice):
            twice = tuple((second + first, i + first) for second, i in twice)
            return replace(item, cards=tuple(i + first for i in cards), twice=twice)
    return item


def _until_cleared(events: tuple[TableEvent, ...]) -> tuple[tuple[TableEvent, ...], tuple[TableEvent, ...]]:
    """What happened to the cards that lay there first, and what came after them."""
    for n, event in enumerate(events):
        if isinstance(event, NewRound) or (isinstance(event, ShuffleSeen) and not event.needs_confirmation):
            return events[:n], events[n:]
    return events, ()


def _shown(events: Iterable[TableEvent]) -> list[same_round.Shown]:
    """The cards that these events put on the table, in the order in which they lie in my hands."""
    cards: dict[int, same_round.Shown] = {}
    place: dict[int, int] = {}
    for event in events:
        match event:
            case CardSeen(card_id=i, label=label, zone=zone):
                cards[i] = same_round.Shown(i, label, zone)
            case CardRelabelled(card_id=i, label=label) if i in cards:
                cards[i] = replace(cards[i], label=label)
            case CardRetracted(card_id=i):
                cards.pop(i, None)
            case HandsLayout(hands=hands):
                place = {i: n for n, i in enumerate(i for hand in hands for i in hand)}
    return sorted(cards.values(), key=lambda card: place.get(card.id, len(place)))


def _once_each(events: Iterable[TableEvent]) -> tuple[TableEvent, ...]:
    """The same, with each card that was taken back and reported again only as it was reported last."""
    result: list[Any] = []
    for event in events:
        if isinstance(event, CardSeen) and any(
            isinstance(e, CardSeen) and e.card_id == event.card_id for e in result
        ):
            result = _put_elsewhere(result, event)
        else:
            result.append(event)
    return tuple(result)


def _put_elsewhere(entries: Iterable[_Entry], card: CardSeen) -> list[_Entry]:
    """The same entries, with this card where it lies now. It had been taken back."""
    i = card.card_id
    return [
        e for e in _with_cards(entries, {i: card}) if not (isinstance(e, CardRetracted) and e.card_id == i)
    ]


def _numbers(card: CardSeen) -> tuple[int, ...]:
    """All that it has had, first one first."""
    return card.numbers if isinstance(card, _SeenBefore) else (card.card_id,)


def _known_by(card: CardSeen, numbers: Iterable[int]) -> CardSeen:
    """The same card, which has had all of these."""
    known = {f.name: getattr(card, f.name) for f in fields(CardSeen)}
    return _SeenBefore(**known, numbers=tuple(dict.fromkeys(numbers)))


def _with_cards(entries: Iterable[_Entry], taken: Mapping[int, CardSeen]) -> list[_Entry]:
    """The same entries, with each of these cards as it was seen now. The keys are the ids it had before."""

    def now(i: int) -> int:
        return taken[i].card_id if i in taken else i

    result: list[_Entry] = []
    for entry in entries:
        match entry:
            case CardSeen(card_id=i, zone=zone, joins=joins, t=t) if i in taken:
                card = taken[i]
                if zone is card.zone and joins is not None:
                    card = replace(card, joins=now(joins))
                result.append(_known_by(replace(card, t=t), (*_numbers(entry), *_numbers(card))))
            case CardRelabelled(card_id=i) if i in taken:
                pass  # it has just been read anew
            case _:
                result.append(_about(entry, now))
    return result


def _counted_once(entries: Iterable[_Entry], first: Mapping[int, int]) -> list[_Entry]:
    """The same entries without the cards that the screen has counted a second time. ``first``: the number that each of
    them had before, by the second one. What was said about the card under that number is said about the same card.
    """
    entries = list(entries)
    about_typed = (_SameCard, _MaybeSame, _SameAnswer)
    settled = {_seen_id(e) for e in entries if isinstance(e, about_typed)}
    others: dict[int, tuple[int, ...]] = {}
    for entry in entries:
        if isinstance(entry, CardSeen) and (i := first.get(entry.card_id)) is not None:
            others[i] = (*others.get(i, ()), *_numbers(entry))
    result: list[_Entry] = []
    for entry in entries:
        if isinstance(entry, CardSeen) and entry.card_id in others:
            entry = _known_by(entry, (*_numbers(entry), *others[entry.card_id]))
        match entry:
            case CardSeen(card_id=i) | CardRelabelled(card_id=i) | CardRetracted(card_id=i) if i in first:
                pass
            case _Confirmed(card_id=i, label=None) if i in first:
                pass  # no card, that is, none that had not been counted
            case _SameCard() | _MaybeSame() | _SameAnswer() if first.get(_seen_id(entry)) in settled:
                pass
            case _:
                result.append(_about(entry, lambda i: first.get(i, i)))
    return result


def _seen_id(entry: _SameCard | _MaybeSame | _SameAnswer) -> int:
    """Which card on the screen this is about."""
    return entry.card_id if isinstance(entry, _SameAnswer) else entry.seen_id


def _about(entry: _Entry, now: Callable[[int], int]) -> _Entry:
    """The same entry about the same cards under other numbers. A card that was seen keeps its own."""
    match entry:
        case CardSeen(joins=int(i)):
            return replace(entry, joins=now(i))
        case _Late(card=CardSeen(joins=int(i)) as card):
            return replace(entry, card=replace(card, joins=now(i)))
        case _Confirmed(card_id=i) | _SameAnswer(card_id=i) | _LeftAsIs(card_id=i):
            return replace(entry, card_id=now(i))
        case _SameCard(seen_id=i) | _MaybeSame(seen_id=i):
            return replace(entry, seen_id=now(i))
        case HandsLayout(hands=groups) | _Kept(hands=groups):
            return replace(entry, hands=tuple(tuple(now(i) for i in group) for group in groups))
    return entry


def _read_differently(seen: CardSeen, now: str, before: str | None) -> CardSeen:
    """The same card has been read twice, and not as the same. So the user is asked."""
    others = [(label, chance) for label, chance in seen.candidates if label not in (now, before)]
    candidates = [(now, 0.5), *([(before, 0.5)] if before is not None else []), *others]
    return replace(seen, needs_confirmation=True, candidates=tuple(candidates))


def _light(journal: Iterable[_Entry]) -> tuple[_Entry, ...]:
    """To be kept inside the journal, so without the older ones that are kept in there."""
    return tuple(
        e for e in journal if not (isinstance(e, _Unanswered) or (isinstance(e, _Answered) and e.look))
    )


def _in_words(cards: Iterable[same_round.Counted | same_round.Shown]) -> str:
    """My cards against the dealer's."""
    mine, dealers = (
        " ".join(c.label for c in cards if c.zone is zone and c.label) for zone in (Zone.PLAYER, Zone.DEALER)
    )
    return f"{mine or 'nothing'} against {dealers or 'nothing'}"


def price_decisions(
    drafts: list[Draft], advice: Callable[[HandQuery], Advice], rules: Rules, *, shoe: int, now: float
) -> list[DecisionRecord]:
    """Turn one round's decisions into log records with their EV loss.

    A double looks the same on screen as a hit followed by standing. Where the user did not say which it
    was, the reading that gives up less EV is logged, marked "inferred".
    """
    records = []
    drafts = [d for d in drafts if d.made]
    for number in sorted({d.hand for d in drafts if not d.insurance}):
        hand = [d for d in drafts if d.hand == number and not d.insurance]
        split = [d for d in hand if d.chosen is Action.SPLIT]  # comes first
        played = [d for d in hand if d.chosen is not Action.SPLIT]
        for d in (*split, *_double_or_hit(played, advice)):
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
    if not hand or hand[0].reported or hand[0].settled or hand[0].chosen is not Action.HIT or len(hand) > 2:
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
