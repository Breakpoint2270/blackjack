"""Shared vocabulary of Blackjack Coach.

Every part of the app (engine, vision, UI, learning, integration) talks in the types defined here, so
this module depends on nothing but the standard library and numpy. It is owned by the integrator:
other modules import from it and never edit it.

Conventions
-----------
* A card's *value* is an int 1..10: 1 is an ace, 10 is any ten, jack, queen or king.
* A card's *label* is what is printed on it: one of ``FACE_LABELS`` ("A", "2" .. "10", "J", "Q", "K").
* ``Counts`` is a tuple of ten ints; ``counts[value - 1]`` is how many cards of that value it holds.
* "Unseen" cards are all cards of the shoe that have not been seen face up. That includes the dealer's
  face-down hole card and any burnt cards, because we do not know what they are.
* Expected values (EVs) are in units of the original bet: -1.0 means losing the whole bet on average.
* Times are ``time.monotonic()`` seconds.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

# --------------------------------------------------------------------------------------------------
# Cards and shoes
# --------------------------------------------------------------------------------------------------

type Counts = tuple[int, int, int, int, int, int, int, int, int, int]

FACE_LABELS: tuple[str, ...] = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
VALUE_LABELS: tuple[str, ...] = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10")
LABEL_TO_VALUE: dict[str, int] = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "J": 10, "Q": 10, "K": 10,
}  # fmt: skip

#: Hi-Lo tag of each value, indexed by ``value - 1``.
HILO_TAGS: tuple[int, ...] = (-1, 1, 1, 1, 1, 1, 0, 0, 0, -1)


def value_label(value: int) -> str:
    """'A' for 1, '10' for 10, otherwise the digit."""
    return VALUE_LABELS[value - 1]


def full_shoe(decks: int) -> Counts:
    """Counts of a complete, unplayed shoe."""
    return (4 * decks,) * 9 + (16 * decks,)


def remove_cards(counts: Counts, values: Iterable[int]) -> Counts:
    """Counts after taking ``values`` out. Raises ValueError if a card is not there to take."""
    left = list(counts)
    for v in values:
        if left[v - 1] <= 0:
            raise ValueError(f"no {value_label(v)} left in the shoe")
        left[v - 1] -= 1
    return tuple(left)  # type: ignore[return-value]


def running_count(unseen: Counts, decks: int) -> int:
    """Hi-Lo running count implied by the cards no longer unseen."""
    full = full_shoe(decks)
    return sum(tag * (f - u) for tag, f, u in zip(HILO_TAGS, full, unseen, strict=True))


def true_count(unseen: Counts, decks: int) -> float:
    """Running count per 52 unseen cards (exact, not rounded). 0.0 for an empty shoe."""
    left = sum(unseen)
    return running_count(unseen, decks) * 52.0 / left if left else 0.0


def hand_total(cards: Iterable[int]) -> tuple[int, bool]:
    """(best total, is_soft). Totals over 21 are returned as they are."""
    cards = tuple(cards)
    hard = sum(cards)
    if 1 in cards and hard + 10 <= 21:
        return hard + 10, True
    return hard, False


def describe_hand(cards: tuple[int, ...]) -> str:
    """What a player would call this hand: "hard 16", "soft 18", "pair of 8s"."""
    if len(cards) == 2 and cards[0] == cards[1]:
        return "pair of " + {1: "aces", 10: "tens"}.get(cards[0], f"{cards[0]}s")
    total, soft = hand_total(cards)
    return f"{'soft' if soft else 'hard'} {total}"


# --------------------------------------------------------------------------------------------------
# Rules and money
# --------------------------------------------------------------------------------------------------


class SurrenderRule(StrEnum):
    NONE = "none"
    LATE = "late"  # give up half the bet, after the dealer has checked for blackjack
    EARLY = "early"  # give up half the bet before the dealer checks, so it is safe from a blackjack too


class DoubleRule(StrEnum):
    ANY = "any"  # any first two cards
    NINE_TO_ELEVEN = "9-11"  # hard 9, 10, 11 only
    TEN_ELEVEN = "10-11"  # hard 10, 11 only


@dataclass(frozen=True, slots=True)
class Rules:
    """Table rules. The defaults are the ones the user plays."""

    decks: int = 8
    hit_soft_17: bool = False
    blackjack_payout: float = 1.5
    double_after_split: bool = False
    surrender: SurrenderRule = SurrenderRule.NONE
    #: Fraction of the shoe dealt before a reshuffle. Only an expectation: real shuffles are detected.
    penetration: float = 0.5
    #: How many hands one hand can become. 2 = split once. 4 = split again up to four hands.
    max_split_hands: int = 2
    resplit_aces: bool = False
    hit_split_aces: bool = False
    #: True: the dealer looks under an ace/ten and ends the round at once on blackjack.
    #: False: no hole card; a dealer blackjack also takes doubled and split bets.
    dealer_peeks: bool = True
    double_rule: DoubleRule = DoubleRule.ANY

    def __post_init__(self) -> None:
        if not 1 <= self.decks <= 8:
            raise ValueError("decks must be 1 to 8")
        if not 0.1 <= self.penetration <= 1.0:
            raise ValueError("penetration must be between 0.1 and 1.0")
        if not 1.0 <= self.blackjack_payout <= 2.0:
            raise ValueError("blackjack payout must be between 1.0 (even money) and 2.0 (2:1)")
        if not 1 <= self.max_split_hands <= 4:
            raise ValueError("max hands after splitting must be 1 (no splitting) to 4")
        # Accept plain strings (from JSON) but always store the enum.
        object.__setattr__(self, "surrender", SurrenderRule(self.surrender))
        object.__setattr__(self, "double_rule", DoubleRule(self.double_rule))


@dataclass(frozen=True, slots=True)
class BettingConfig:
    """Bankroll, table limits and how cautiously to bet."""

    bankroll: float = 10_000.0
    min_bet: float = 10.0
    max_bet: float = 500.0
    #: Bets are rounded down to a multiple of this.
    bet_step: float = 5.0
    #: Fraction of the full Kelly stake to use.
    kelly_fraction: float = 0.5
    #: Never suggest more than this share of the bankroll on one round.
    max_bankroll_fraction: float = 0.02
    #: False: at a negative edge suggest the table minimum instead of sitting out.
    can_sit_out: bool = True
    #: Nobody else at the table: say when to leave a bad shoe by starting a new one.
    advise_shuffle: bool = True
    #: The true count below which that is said.
    shuffle_below: float = -1.0

    def __post_init__(self) -> None:
        if self.bankroll < 0:
            raise ValueError("bankroll cannot be negative")
        if self.min_bet <= 0 or self.max_bet < self.min_bet:
            raise ValueError("bet limits must satisfy 0 < min bet <= max bet")
        if self.bet_step <= 0:
            raise ValueError("bet step must be positive")
        if self.bet_step < 0.01:
            raise ValueError("bet step must be at least 0.01")
        if self.bet_step > self.max_bet:
            raise ValueError("bet step cannot be larger than the max bet")
        if not 0 < self.kelly_fraction <= 1:
            raise ValueError("Kelly fraction must be above 0 and at most 1")
        if not 0 < self.max_bankroll_fraction <= 1:
            raise ValueError("bankroll cap must be above 0 and at most 1")
        if not -20 <= self.shuffle_below <= 0:
            raise ValueError("the shuffle count must be between -20 and 0")


# --------------------------------------------------------------------------------------------------
# Questions to and answers from the engine
# --------------------------------------------------------------------------------------------------


class Action(StrEnum):
    HIT = "hit"
    STAND = "stand"
    DOUBLE = "double"
    SPLIT = "split"
    SURRENDER = "surrender"
    INSURANCE = "insurance"  # never in Advice.evs or Advice.best; it is a separate side bet


@dataclass(frozen=True, slots=True)
class HandQuery:
    """One player decision and everything the maths needs to answer it."""

    #: The player's cards in this hand (values).
    cards: tuple[int, ...]
    #: The dealer's face-up card (value).
    dealer_up: int
    #: All unseen cards. ``cards``, ``dealer_up`` and every other seen card are already taken out.
    unseen: Counts
    #: This hand came from a split (blackjack is then a plain 21).
    from_split: bool = False
    #: How many hands the player holds right now, this one included.
    hands_in_play: int = 1

    @property
    def split_aces(self) -> bool:
        return self.from_split and self.cards[0] == 1


def is_natural(q: HandQuery) -> bool:
    """A two-card 21 that pays the blackjack bonus."""
    return len(q.cards) == 2 and not q.from_split and sorted(q.cards) == [1, 10]


def legal_actions(q: HandQuery, rules: Rules) -> tuple[Action, ...]:
    """Every move the rules allow on this hand, STAND first. The one definition everybody uses."""
    total, soft = hand_total(q.cards)
    if total >= 21:
        return (Action.STAND,)
    if q.split_aces and not rules.hit_split_aces:
        # Split aces get one card. The only thing that can still be allowed is splitting again.
        can_resplit = q.cards == (1, 1) and rules.resplit_aces and q.hands_in_play < rules.max_split_hands
        return (Action.STAND, Action.SPLIT) if can_resplit else (Action.STAND,)
    actions = [Action.STAND, Action.HIT]
    if len(q.cards) == 2:
        if not q.from_split or rules.double_after_split:
            allowed = {
                DoubleRule.ANY: True,
                DoubleRule.NINE_TO_ELEVEN: not soft and 9 <= total <= 11,
                DoubleRule.TEN_ELEVEN: not soft and 10 <= total <= 11,
            }[rules.double_rule]
            if allowed:
                actions.append(Action.DOUBLE)
        if (
            q.cards[0] == q.cards[1]
            and q.hands_in_play < rules.max_split_hands
            and (not q.split_aces or rules.resplit_aces)
        ):
            actions.append(Action.SPLIT)
        if rules.surrender is not SurrenderRule.NONE and not q.from_split:
            actions.append(Action.SURRENDER)
    return tuple(actions)


@dataclass(frozen=True, slots=True)
class DealerOdds:
    """Chance of each way the dealer's hand can end, given what is unseen now."""

    p17: float
    p18: float
    p19: float
    p20: float
    p21: float  # 21 that is not blackjack
    bust: float
    blackjack: float  # 0.0 when the dealer has already checked and does not have it


#: Two moves whose EVs differ by no more than this are equally good: the rest is rounding.
NOTHING = 1e-9


@dataclass(frozen=True, slots=True)
class Advice:
    """The answer to one HandQuery.

    With ``rules.dealer_peeks`` and a dealer ace or ten showing, ``evs``, ``next_card``, ``bust_if_hit``
    and ``dealer`` are conditional on the dealer not having blackjack: the player only gets to act then.
    Where an early surrender is on offer, ``evs`` are for before the dealer looks, because it is chosen then.
    """

    query: HandQuery
    best: Action
    #: EV of every legal action, in units of the original bet.
    evs: Mapping[Action, float]
    #: Exact chance that the next card dealt has each value (index value - 1). Sums to 1.
    next_card: tuple[float, ...]
    #: Exact chance that one more card busts this hand.
    bust_if_hit: float
    dealer: DealerOdds
    #: EV of insurance per unit *staked on insurance*; None unless the dealer shows an ace and this is
    #: the player's first decision of the round. Worth taking exactly when positive.
    insurance_ev: float | None = None
    source: str = "engine"
    compute_ms: float = 0.0
    #: What basic strategy, which does not count cards, does with this hand. None where that was not asked.
    basic: Action | None = None


@dataclass(frozen=True, slots=True)
class EdgeEstimate:
    """Player's advantage on the *next* round, dealt from the given unseen cards with best play."""

    edge: float  # EV per unit bet; negative means the house is ahead
    variance: float  # variance of one round's result per unit bet
    method: str  # "exact" or "hi-lo"
    compute_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class BetAdvice:
    stake: float  # 0.0 when sitting out
    sit_out: bool
    edge: float
    full_kelly: float  # unrestricted Kelly stake in money, for reference
    reason: str  # one plain sentence for the panel


@runtime_checkable
class StrategyEngine(Protocol):
    """What the app needs from a source of advice. Implemented by the maths engine and the challenger.

    The maths engine exposes the same three callables as module-level functions of
    ``blackjack_coach.engine`` so that worker processes can import them by name.
    """

    def advise(self, q: HandQuery, rules: Rules) -> Advice: ...
    def next_round_edge(self, unseen: Counts, rules: Rules) -> EdgeEstimate: ...
    def warm_up(self, rules: Rules) -> None: ...


# --------------------------------------------------------------------------------------------------
# Vision
# --------------------------------------------------------------------------------------------------


class Zone(StrEnum):
    PLAYER = "player"  # my cards
    DEALER = "dealer"
    OTHER = "other"  # everybody else's


@dataclass(frozen=True, slots=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.right and self.y <= py < self.bottom


@dataclass(frozen=True, slots=True)
class Calibration:
    """Where to look. Chosen once by the user and saved.

    ``region`` is in the coordinates ``mss`` uses for ``grab``. The two zones are relative to the
    region's top-left corner, as fractions 0..1 of its width and height, so they survive display scaling.
    A card whose index lies in neither zone belongs to another player.
    """

    region: Rect
    dealer_zone: tuple[float, float, float, float]  # left, top, right, bottom as fractions
    player_zone: tuple[float, float, float, float]

    def zone_at(self, fx: float, fy: float) -> Zone:
        """Zone of a point given as fractions of the region. The player's zone wins an overlap."""
        for zone, (left, top, right, bottom) in (
            (Zone.PLAYER, self.player_zone),
            (Zone.DEALER, self.dealer_zone),
        ):
            if left <= fx < right and top <= fy < bottom:
                return zone
        return Zone.OTHER


@dataclass(frozen=True, slots=True)
class DetectedCard:
    """One face-up card in one frame."""

    box: Rect  # the rank symbol, in frame pixels
    label: str  # one of FACE_LABELS
    confidence: float  # calibrated probability that the label is right
    zone: Zone
    candidates: tuple[tuple[str, float], ...] = ()  # best guesses, most likely first
    patch: np.ndarray | None = field(default=None, compare=False, repr=False)
    picture: np.ndarray | None = field(default=None, compare=False, repr=False)
    #: It lies in my box but is too small to be mine, so it is taken for another player's: zone says ``OTHER``.
    small: bool = False
    #: The card lies on its side, as the card of a double does at some tables. ``box`` is wider than high then.
    turned: bool = False

    @property
    def rank_height(self) -> int:
        """How high the rank is, as printed: across the box of a card that lies on its side."""
        return self.box.w if self.turned else self.box.h


@dataclass(frozen=True, slots=True)
class FrameObservation:
    """Everything recognised in one captured frame."""

    t: float
    cards: tuple[DetectedCard, ...]
    face_down: int = 0
    #: Text such as "SHUFFLING" found on the table: (what was matched, confidence), or None.
    shuffle_cue: tuple[str, float] | None = None


class Source(StrEnum):
    SCREEN = "screen"
    MANUAL = "manual"


# -- Table events: what happened. Emitted by the tracker (screen) or built by the session (manual). --


@dataclass(frozen=True, slots=True)
class CardSeen:
    """A new card is on the table.

    Every physical card has one number for as long as the table is watched, and is emitted once. Only if the card turns
    out to be somebody else's, or the first one of the next round, it is taken back and comes again, under its number.
    """

    card_id: int  # unique for the life of the tracker
    label: str
    zone: Zone
    t: float  # when it was first visible
    source: Source = Source.SCREEN
    confidence: float = 1.0
    #: For my cards and those of other players: the id of a card already in the same hand. None for the first
    #: card of a hand, and when it is not known.
    joins: int | None = None
    #: Counted with the best guess, but the user should be asked.
    needs_confirmation: bool = False
    candidates: tuple[tuple[str, float], ...] = ()
    #: Normalised image of the rank symbol, exactly what the recogniser was given. Kept for retraining.
    patch: np.ndarray | None = field(default=None, compare=False, repr=False)
    #: Small BGR picture of the card's corner, to show the user when asking.
    picture: np.ndarray | None = field(default=None, compare=False, repr=False)
    #: The card lies on its side, as the card of a double does at some tables.
    turned: bool = False
    #: Where its rank was read, in pixels of the region. For where things are on the screen, not for the game.
    place: Rect | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class CardRelabelled:
    """The tracker read an already counted card again and is now sure it is something else, or that it is what it was
    taken for."""

    card_id: int
    label: str
    confidence: float = 1.0
    #: The total that the table prints beside the hand, if it was this that told.
    total: str = ""


@dataclass(frozen=True, slots=True)
class CardRetracted:
    """An already counted card turned out not to be a card, or has been counted twice. Or it comes again at once, see
    ``CardSeen``.
    """

    card_id: int


@dataclass(frozen=True, slots=True)
class HandsLayout:
    """The player's cards form these hands now: card ids per hand, left to right, in deal order.

    Emitted whenever the grouping changes. The first two cards are always one hand, however far apart they
    lie; a second hand appears only when a pair visibly separates. That separation is reported before the
    ``CardSeen`` of any card dealt to the split hands.
    """

    hands: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class NewRound:
    """The table was cleared. The next card starts a new round."""

    t: float
    source: Source = Source.SCREEN


@dataclass(frozen=True, slots=True)
class HandTotal:
    """What the table itself prints beside a hand, such as "17" or "7/17", while nothing moves there. Comes once for
    each set of cards and each total.
    """

    cards: tuple[
        int, ...
    ]  # the ids of those that had been counted in this hand, in the order in which they came
    total: str


@dataclass(frozen=True, slots=True)
class HandsCleared:
    """These hands have been taken off the table while the round goes on, such as that of a player who has gone bust.

    Emitted whenever that changes, with all of them: a hand that is no longer among them lies there again. Their cards
    stay counted. But whoever looks at the table afresh need not look for them. A new round begins with none.
    """

    hands: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class RoundGoesOn:
    """The table had not been cleared at the last ``NewRound``, something had only covered it. The cards that lay there
    are on it still, under their numbers.
    """

    cards: tuple[int, ...]
    #: Those that were counted again before that was clear: the later number, which is taken back right after this, and
    #: the first one. A card may have been counted several times.
    twice: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class ShuffleSeen:
    """The shoe was shuffled: every card is unseen again."""

    t: float
    source: Source = Source.SCREEN
    confidence: float = 1.0
    #: Do not reset yet; ask the user first.
    needs_confirmation: bool = False
    reason: str = ""


type TableEvent = (
    CardSeen
    | CardRelabelled
    | CardRetracted
    | HandsCleared
    | HandsLayout
    | HandTotal
    | NewRound
    | RoundGoesOn
    | ShuffleSeen
)


# -- Commands: what the user asked for, emitted by the panel and the pad. --


@dataclass(frozen=True, slots=True)
class AddCard:
    """A card typed in by the user. Without a ``zone`` it goes where the deal has got to, which is what the pad does."""

    value: int  # 1..10
    zone: Zone | None = None
    #: Which of my hands, after a split. None: the one being played.
    hand: int | None = None
    #: A round that is over, by its number. None: the present one.
    round: int | None = None


@dataclass(frozen=True, slots=True)
class CountCard:
    """A card that has left the table without having been entered. It counts, and belongs to nobody."""

    value: int  # 1..10


@dataclass(frozen=True, slots=True)
class SetTarget:
    zone: Zone


@dataclass(frozen=True, slots=True)
class NextHand:
    """Move on to the next split hand (wraps round)."""


@dataclass(frozen=True, slots=True)
class PickHand:
    """Go to this one of the split hands, unless it is over: what is typed or said next is about it. A card that the
    screen shows on another one goes on there.
    """

    hand: int  # from the left, the first one is 0


@dataclass(frozen=True, slots=True)
class Undo:
    pass


@dataclass(frozen=True, slots=True)
class StartNewRound:
    pass


@dataclass(frozen=True, slots=True)
class Shuffle:
    pass


@dataclass(frozen=True, slots=True)
class ReportAction:
    """The user says what they did on the active hand. SPLIT also separates the pair in manual mode."""

    action: Action


@dataclass(frozen=True, slots=True)
class AnswerMove:
    """Test me: what the user would do with the active hand, said before they have seen the best move."""

    action: Action


@dataclass(frozen=True, slots=True)
class SayMove:
    """The user says what they did in a round that is over, where its cards leave two moves open."""

    round: int
    hand: int
    action: Action  # STAND or SURRENDER, HIT or DOUBLE


@dataclass(frozen=True, slots=True)
class ForgetDecisions:
    """The cards of a round were read wrong, so what is in the log about it was never decided."""

    t: float  # as in the DecisionRecord, like the other two
    shoe: int
    round: int


@dataclass(frozen=True, slots=True)
class CorrectCard:
    """The user names a card already on the table; label None means "that is not a card"."""

    card_id: int
    label: str | None


@dataclass(frozen=True, slots=True)
class AnswerSameCard:
    """Whether the card seen on the screen is the one the user had added by hand."""

    card_id: int  # of the card seen on the screen
    same: bool


@dataclass(frozen=True, slots=True)
class LeaveTotal:
    """The cards of this hand are right, whatever the table prints beside them."""

    card_id: int  # of the first card in the hand


@dataclass(frozen=True, slots=True)
class AnswerShuffle:
    shuffled: bool


@dataclass(frozen=True, slots=True)
class AnswerRound:
    """Whether the cards on the table are those that were counted before."""

    same: bool


class AppCommand(StrEnum):
    TOGGLE_PAUSE = "toggle_pause"
    CALIBRATE = "calibrate"
    SETTINGS = "settings"
    TRAINER_RULES = "trainer_rules"  # the table of blackjacktrainer.fyi, in one click
    SHOW_PAD = "show_pad"
    COMPACT = "compact"  # the small panel instead of the full one, or back
    MODE_SCREEN = "mode_screen"
    MODE_MANUAL = "mode_manual"
    TEST_ME = "test_me"  # hold the best move back until the user has said theirs, or stop that
    VOICE = "voice"  # say the best move aloud, or stop that
    RETRAIN = "retrain"
    CORRECT_BALANCE = "correct_balance"  # ask what there is to bet with
    CHANGE_BET = "change_bet"  # ask what was put on the round
    REVIEW = "review"  # open the review of the mistakes
    REPORT = "report"  # open the session report
    PROBLEM = "problem"  # something went wrong: pack all that is known about it into one file
    QUIT = "quit"


type UserCommand = (
    AddCard
    | CountCard
    | AnswerSameCard
    | SetTarget
    | NextHand
    | PickHand
    | Undo
    | StartNewRound
    | Shuffle
    | ReportAction
    | AnswerMove
    | SayMove
    | ForgetDecisions
    | CorrectCard
    | LeaveTotal
    | AnswerShuffle
    | AnswerRound
    | AppCommand
)


# --------------------------------------------------------------------------------------------------
# What the panel shows
# --------------------------------------------------------------------------------------------------


class Mode(StrEnum):
    SCREEN = "screen"
    MANUAL = "manual"


class Level(StrEnum):
    OK = "ok"
    BUSY = "busy"
    WARN = "warn"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class CardView:
    card_id: int
    label: str
    unsure: bool = False
    #: Entered by hand, not seen on the screen.
    typed: bool = False


@dataclass(frozen=True, slots=True)
class MoveView:
    """A hand of a finished round whose cards leave two moves open: stand or surrender, hit or double."""

    hand: int
    counted: Action
    other: Action
    #: Taken from the cards or from the advice; the user has not said.
    assumed: bool


@dataclass(frozen=True, slots=True)
class RoundView:
    """The cards of a round that is over."""

    number: int
    dealer: tuple[CardView, ...]
    hands: tuple[tuple[CardView, ...], ...]
    others: tuple[CardView, ...]
    moves: tuple[MoveView, ...] = ()


@dataclass(frozen=True, slots=True)
class Guess:
    """Test me: what the user would have done with a hand, next to the best move."""

    chosen: Action
    best: Action
    #: EV given up against the best move, in bets.
    cost: float

    @property
    def right(self) -> bool:
        """Also with another move than ``best``, if that is exactly as good."""
        return self.cost <= NOTHING


@dataclass(frozen=True, slots=True)
class HandView:
    cards: tuple[CardView, ...]
    total: int
    soft: bool
    from_split: bool = False
    #: "playing", "waiting" (cards still coming), "blackjack", "bust", "21", "done"
    status: str = "playing"
    advice: Advice | None = None
    #: True while the engine is still working on the current cards.
    pending: bool = False
    #: Test me: the user has not said yet what they would do, so nothing may show what is best.
    hidden: bool = False
    #: Test me: what they have said about these cards.
    guess: Guess | None = None


@dataclass(frozen=True, slots=True)
class CardQuestion:
    """Ask the user what a card is."""

    card_id: int
    guess: str
    candidates: tuple[tuple[str, float], ...]
    picture: np.ndarray | None = field(default=None, compare=False, repr=False)  # BGR


@dataclass(frozen=True, slots=True)
class ShuffleQuestion:
    """Ask the user whether the shoe was just shuffled."""

    reason: str


@dataclass(frozen=True, slots=True)
class RoundQuestion:
    """Ask the user whether the cards on the table have been counted already."""

    reason: str


@dataclass(frozen=True, slots=True)
class SameCardQuestion:
    """A card added by hand seems to have turned up on the screen. In a hand of the user's or of the dealer it counts
    once unless they say otherwise; among the other players both count until they say that it is one card.
    """

    card_id: int  # of the card seen on the screen
    label: str
    zone: Zone


@dataclass(frozen=True, slots=True)
class TotalQuestion:
    """The table prints something else beside a hand than its cards make, so one of them was missed, misread or counted
    twice. Or the print is wrong.
    """

    zone: Zone
    cards: tuple[CardView, ...]
    total: str  # what the table prints, such as "17" or "7/17"
    #: What would most likely put that right, if anything would.
    fix: AddCard | CorrectCard | None = None
    #: It is a hand of the round that has just ended.
    past: bool = False


#: All that the user can be asked about the game.
type Question = CardQuestion | ShuffleQuestion | RoundQuestion | SameCardQuestion | TotalQuestion


@dataclass(frozen=True, slots=True)
class LastRound:
    #: What was won or lost, in money. None: the cards did not show how the round ended.
    net: float | None
    stake: float
    #: A surrender or a double that was taken for granted, because the cards do not show it.
    assumed: Action | None = None


@dataclass(frozen=True, slots=True)
class PanelState:
    """A complete snapshot of what the panel and the pad display. The UI holds no game state."""

    #: Increases with every snapshot. The panel reports back which version it has painted.
    version: int = 0
    mode: Mode = Mode.MANUAL
    level: Level = Level.OK
    status: str = ""
    paused: bool = False
    #: Where the next manually entered card goes.
    target: Zone = Zone.PLAYER
    hands: tuple[HandView, ...] = ()
    active_hand: int = 0
    dealer: tuple[CardView, ...] = ()
    others: tuple[CardView, ...] = ()
    #: Exact chance of each value for the next card. During a decision this equals Advice.next_card.
    next_card: tuple[float, ...] = ()
    cards_seen: int = 0
    cards_left: int = 0
    running_count: int = 0
    true_count: float = 0.0
    #: Between two rounds, alone at a bad shoe: start a new one.
    shuffle_now: bool = False
    edge: EdgeEstimate | None = None
    edge_pending: bool = False
    bet: BetAdvice | None = None
    question: Question | None = None
    questions_waiting: int = 0
    #: The cards of hands beside which the table prints something else than they make, whatever is asked at the moment.
    doubted: tuple[int, ...] = ()
    advice_source: str = "engine"
    decisions_logged: int = 0
    ev_lost: float = 0.0  # total EV given up by the logged decisions, in bets
    can_undo: bool = False
    #: The cards typed in last that still count, oldest first.
    added: tuple[CardView, ...] = ()
    #: The rounds of this shoe that are over, newest first.
    past: tuple[RoundView, ...] = ()
    #: In manual mode: the dealer can take no more, so the next card from the pad starts the next round.
    round_done: bool = False
    #: Which shoe this is, counted from 1.
    shoe: int = 1
    #: What there is to bet with.
    balance: float = 0.0
    #: What the user is taken to have on the present round, or will put on the next one. 0: nothing.
    stake: float = 0.0
    last_round: LastRound | None = None
    #: The best move is held back until the user has said theirs.
    test_me: bool = False
    #: Test me: how many answers were right, and how many there were, since the app was started.
    score: tuple[int, int] = (0, 0)
    #: The panel shows only the move, the count and the bet.
    compact: bool = False
    #: Is the best move said aloud? None: this computer cannot do that.
    voice: bool | None = None


# --------------------------------------------------------------------------------------------------
# Session report
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlayedRound:
    """A round in which I had cards, as the session report sees it."""

    shoe: int
    number: int
    #: What I am taken to have bet.
    stake: float
    #: Won or lost, in money. None: the cards did not show how the round ended.
    net: float | None
    #: What a bet of 1 was worth before the first card, played at its best, and the variance of what comes of it.
    #: None: that had not been worked out yet.
    edge: float | None = None
    variance: float | None = None
    #: Decisions of mine that were judged, how many of them were not the best, and what those gave up, in bets.
    moves: int = 0
    mistakes: int = 0
    ev_lost: float = 0.0
    #: And those that were not, because nothing is logged for instance. A mistake among them passes for bad luck.
    unjudged: int = 0


@dataclass(frozen=True, slots=True)
class Reckoning:
    """Where a session stands after a round, in money."""

    result: float
    #: What was to be expected: the worth of the bets, less what mistakes gave up.
    expected: float
    #: The standard deviation of the result, which is how far luck usually goes either way.
    spread: float


@dataclass(frozen=True, slots=True)
class Report:
    """What came out of a number of rounds, and why. All amounts are money."""

    #: So many standard deviations either way hold 19 of 20 results.
    NORMAL: ClassVar[float] = 1.96

    rounds: tuple[PlayedRound, ...] = ()
    #: After each round that counts. Those with an unknown end do not.
    curve: tuple[Reckoning, ...] = ()
    left_out: int = 0
    staked: float = 0.0
    #: What the bets were worth when they were made, played at their best.
    worth: float = 0.0
    #: What the mistakes gave up. Never negative.
    lost: float = 0.0
    moves: int = 0
    mistakes: int = 0
    unjudged: int = 0

    @property
    def counted(self) -> int:
        return len(self.curve)

    @property
    def result(self) -> float:
        return self.curve[-1].result if self.curve else 0.0

    @property
    def expected(self) -> float:
        return self.curve[-1].expected if self.curve else 0.0

    @property
    def spread(self) -> float:
        return self.curve[-1].spread if self.curve else 0.0

    @property
    def luck(self) -> float:
        """What neither the bets nor the mistakes explain."""
        return self.result - self.expected

    @property
    def reach(self) -> float:
        """Normal luck goes so far either way."""
        return self.NORMAL * self.spread

    @property
    def lopsided(self) -> bool:
        """More than a tenth is left out. My own busts always show, so what is left has too many lost rounds."""
        return self.left_out > 0.1 * (self.counted + self.left_out)

    @property
    def blind(self) -> bool:
        """More than a tenth of my moves were not judged, so mistakes cannot be told from bad luck."""
        return self.unjudged > 0.1 * (self.moves + self.unjudged)


@dataclass(frozen=True, slots=True)
class ReportState:
    """A complete snapshot of what the report window displays, as ``PanelState`` is for the panel."""

    session: Report = field(default_factory=Report)
    #: When the app was started, in seconds since 1970.
    started: float = 0.0
    #: The sessions before this one, oldest first: when each began, and what came of it.
    earlier: tuple[tuple[float, Report], ...] = ()
    #: All of those and this one together.
    everything: Report = field(default_factory=Report)


# --------------------------------------------------------------------------------------------------
# Learning
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One decision the player made and what it cost in expected value.

    There is deliberately no field for whether the hand won or lost. One result is noise; the EV loss
    is the signal.
    """

    t: float  # wall clock, time.time()
    shoe: int
    round: int
    hand: int
    cards: tuple[int, ...]
    dealer_up: int
    unseen: Counts
    evs: Mapping[Action, float]
    best: Action
    chosen: Action
    ev_loss: float  # EV(best) - EV(chosen), never negative
    #: "reported": the user pressed the button. "inferred": worked out from the cards that followed.
    chosen_from: str
    true_count: float
    from_split: bool = False
    hands_in_play: int = 1
    advice_source: str = "engine"
    rules: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Habit:
    """One kind of mistake, made once or again and again, and what it has cost so far."""

    hand: str  # as ``describe_hand`` says it, or "insurance"
    dealer_up: int
    chosen: Action
    best: Action
    times: int
    #: EV given up in all, in bets.
    ev_lost: float
    #: The time it cost most.
    example: DecisionRecord


@dataclass(frozen=True, slots=True)
class Review:
    """How well the user has decided, and the mistakes that cost most. From the decision log."""

    decisions: int = 0
    #: How many of them were the best move, or one exactly as good.
    best: int = 0
    #: EV given up, in bets.
    ev_lost: float = 0.0
    #: The costliest first, in both lists.
    habits: tuple[Habit, ...] = ()
    worst: tuple[DecisionRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class ReviewState:
    """A complete snapshot of what the review window displays. None: the log has not answered yet."""

    session: Review | None = None
    everything: Review | None = None
    #: Decisions are being logged.
    logging: bool = True
    #: There was an answer, but it was no.
    unreadable: bool = False


@runtime_checkable
class RankModel(Protocol):
    """Recognises the rank printed on a normalised patch."""

    #: Class names in the order of the probability columns: FACE_LABELS plus "junk" for non-ranks.
    labels: tuple[str, ...]

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        """(n, height, width) uint8 patches in, (n, len(labels)) probabilities out."""
        ...
