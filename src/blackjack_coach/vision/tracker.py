"""Follows the cards from picture to picture and says what happened on the table.

One picture only shows ranks at places. The tracker keeps a list of the physical cards on the table and uses
it to explain every new picture: which of them are known, and which must be new? It relies on a few things
that hold at any table:

* A card that is dealt comes to rest. It is judged once it has been still and has read the same for a few
  pictures; until then it is only a *reading*.
* A hand only grows. When it is moved to make room, its cards keep their order, and they never move apart. The
  exception is a pair that is split.
* Cards leave the table by whole hands. A single card that disappears is covered by something and will be back.
  Only when a round is over do some tables take the cards away one by one. They lay out anew what is left of a hand, but
  that are the same cards in the same order, and only one is gone since the last picture.
* A round is over when the dealer's cards and mine are gone.
* Some tables show the other players' cards smaller than mine, where mine could be, too. That a table does so is
  only known once both sizes lie in my box at the same time. A table that makes a long hand smaller never does.
* Two cards of the same rank need not be told apart, because the count is the same either way. So their suits only tell
  something if those of all known cards of a rank do not go with as many places as seem to be theirs. Then some of these
  are other cards.

This is pure logic. It gets ``FrameObservation``s and knows nothing about pixels, except that it may ask
whether something of a hidden card can still be seen at its place.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations
from statistics import median, median_high, median_low
from typing import NamedTuple

from ..config import VisionConfig
from ..interfaces import (
    LABEL_TO_VALUE,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    DetectedCard,
    FrameObservation,
    HandsCleared,
    HandsLayout,
    HandTotal,
    NewRound,
    Rect,
    RoundGoesOn,
    TableEvent,
    Zone,
    hand_total,
)
from ..totals import fits, judge, numbers_in

#: Asked about a card that was not found: is something of it still visible where it lay?
type StillThere = Callable[[DetectedCard], bool]
#: Asked about such a card and a place on it: did it look the same when the card was read?
type Unchanged = Callable[[DetectedCard, Rect], bool]
#: Asked about two readings of the same rank: do they look like the same card? False only if the suits surely differ,
#: None if that is hard to tell.
type Alike = Callable[[DetectedCard, DetectedCard], bool | None]
#: Asked about a card and something that reads as another rank: does the picture show that card there, or the left part
#: of it? If so, that reading as what it is.
type PieceOf = Callable[[DetectedCard, DetectedCard], DetectedCard | None]
#: Asked about a card that was not found: does something else lie there, so that it may be under it?
type Covered = Callable[[DetectedCard], bool]

#: On one side of the table all ranks are about equally high. A "card" whose rank is so much lower or higher than those
#: of the last so many cards there, and at least so many, may be something else, such as a number under the edge of
#: another window.
_LOWEST, _HIGHEST = 0.7, 1.45
_LATEST_SIZES, _LEAST_SIZES = 15, 3
#: The height of a rank is the middle one of the last reading and of so many before it.
_BEFORE = 4
#: At a table with two sizes of cards, one in my box whose rank is less high than this share of my own and of the
#: dealer's is another player's. One that is even less high than the other share may be something else.
_SMALLEST, _TINY = 0.83, 0.62
#: The ranks which many fonts let hang below the others, with a tail or a hook. Their height says less than that
#: of the others.
_TAILED = ("J", "Q")
#: A J or a Q of mine whose rank is at least so many times as high as the dealer's shows that mine are as high as those.
#: Another player's small one is lower than that, tail or not.
_NO_SMALL_ONE = 0.9
#: A card of mine whose rank is less high than this share of what it was when it was counted, is drawn smaller now.
_SHRUNK = 0.9
#: A tail may make a rank look up to this many times as high as the other ranks of its card, and no more.
_LONGEST_TAIL = 1.35
#: The ranks which some fonts print lower than the others, such as Georgia, and about how low. In bold print they are wide
#: then: at least so many times as wide as high. A 2 or a 10 that looks like that says little about the size of its card.
#: In thinner print it looks like any other, so it may be one of these as well. But another player's cards may be little
#: more than two thirds as large as mine, and then the benefit of the doubt must not reach that far.
_LOW, _HOW_LOW, _MAYBE_LOW = {"2": 0.79, "10": 1.66}, 0.77, 0.87
#: How they are printed is learned from so many of them that lay in one hand with other ranks. From this share on, they
#: are as high as those.
_LOW_ONES, _AS_HIGH = 2, 0.9
#: So many rounds tell how high my ranks are, so that one with something odd in it does not count.
_ROUNDS = 3
#: What is less wide than this share of a whole card is only a strip of one.
_STRIP = 0.6
#: A round has at least two cards of mine and one of the dealer.
_LEAST_ROUND = 3
#: So many seconds the dealer's cards and mine must be gone before the table counts as cleared.
_CLEARED, _CLEARED_DOUBTFUL = 0.6, 1.5
#: My hand must have been gone this long before a card that is dealt to me belongs to a new round, although
#: the dealer still has his.
_HAND_CLEARED = 1.0
#: Cards that are taken away at once are seen last within this time. When a table is cleared hand by hand, it takes
#: no longer than the other, in seconds.
_TOGETHER, _ONE_BY_ONE = 0.3, 1.2
#: When a card is added to a hand, the others have made room for it after so many seconds.
_MAKING_ROOM = 0.6
#: How long another reading of a counted card must last before it is believed.
_SECOND_THOUGHTS = 1.0
#: And how sure it is then is told by so many pictures, the latest ones.
_NEWEST = 3
#: How sure two readings at one place have to be, so that they are of two cards.
_SURELY = 0.95
#: A lone card that was only seen this long and then is gone for that long was none.
_PHANTOM_SEEN, _PHANTOM_GONE = 1.0, 2.0
#: A card that read clearly while it slid to its place has to lie still for only so many pictures, if they are at
#: least this far apart. Two that follow closely look the same when a card only hitches on its way.
_AT_REST, _REST_TIME = 2, 0.15
#: After so many seconds at the same place that holds wherever it was before. A slow computer sees no more of it.
_LONG_REST = 0.25
#: So many cards are remembered that were seen in this round, but lost from sight before they could be counted.
_GLIMPSES = 20
#: A card that left its place this soon after it got there, and that turns up further on within this time, had not
#: arrived yet.
_HITCH, _FLIGHT = 0.75, 1.0
#: A card that is on its way off the table may come to a stop there for so many seconds, when the simulator stutters.
_STUTTER = 1.0
#: If so many of them lie where no hand did, for each thing that cannot be followed from its place, that one leaves, too.
_MANY = 3
#: A reading that may be a new card or a known one that moved waits so many times the usual pictures.
_PATIENCE = 5
#: A card and a reading that were both there for longer than this, at the same time, are two things. One or two
#: pictures with both may be a blur.
_AT_ONCE = 0.1
#: Cards of one hand that are lost from view this many seconds apart were not taken off the table together.
_NOT_AT_ONCE = 1.0
#: Distances in card widths: how far a card may shift when its hand is laid out anew, how far apart
#: neighbours in one hand may lie, how far another player's cards may move at all, and how far mine may.
_SMALL_SHIFT, _NEIGHBOURS, _ONE_SEAT, _FARTHEST = 0.75, 1.4, 1.2, 3.0
#: For how many pictures a card that flies past covers another one.
_FLOWN_OVER = 3
#: How far a card slides at most from one picture to the next when its hand makes room, in card widths.
_SLIDE = 0.5
#: Farther apart than this, in card widths, the first two cards of a hand cannot be one hand.
_SPREAD = 2.0
#: The cosine of the angle by which the way from one card of a hand to another may turn while the hand keeps its
#: shape.
_SAME_WAY = 0.85


class Stage(Enum):
    """How far a round is."""

    EMPTY = "no cards on the table"
    PLAYING = "the dealer has not drawn yet"
    OVER = "the dealer has drawn, but the cards are still there"


@dataclass(slots=True)
class _Pictures:
    """How likely each label was in a number of pictures, added up: so a long while takes up no more than a short one."""

    n: int = 0
    total: dict[str, float] = field(default_factory=dict)

    def __add__(self, other: _Pictures) -> _Pictures:
        total = dict(self.total)
        for label, chance in other.total.items():
            total[label] = total.get(label, 0.0) + chance
        return _Pictures(self.n + other.n, total)

    def likeliest(self) -> list[tuple[str, float]]:
        """The labels with their mean chances, the likeliest first."""
        return sorted(
            ((label, chance / self.n) for label, chance in self.total.items()), key=lambda of: -of[1]
        )


@dataclass(slots=True, eq=False)
class _Reading:
    """A rank that is read at the same place in successive pictures, but does not belong to a known card."""

    first: DetectedCard
    latest: DetectedCard
    #: Since when it has been at this place, and since when it has been on the table at all. A place that has read
    #: as something else for good starts afresh: see ``add``.
    since: float
    appeared: float
    pictures: int = 0
    missed: int = 0
    #: How likely each label was in every picture since the last change of mind, and before that.
    lately: _Pictures = field(default_factory=_Pictures)
    earlier: _Pictures = field(default_factory=_Pictures)
    clearest: DetectedCard | None = None
    #: How sure the latest pictures were, since the last change of mind.
    newest: deque[float] = field(default_factory=lambda: deque(maxlen=_NEWEST))
    #: Pictures in which it read the same, and clearly, while it was still on its way here.
    flown: int = 0
    #: Where it was first read on its way here.
    start: Rect | None = None
    #: A reading somewhere else has taken over from it: the card has gone on.
    followed: bool = False
    #: When it was read at this place last, and when it last began to read differently.
    until: float = 0.0
    turned: float = 0.0
    #: The card has been counted already, under this number, but as one of the last round.
    number: int | None = None
    #: The counted card that may be on its way here: it was lost from sight when this turned up. See ``_is_leaving``.
    leaving: _Card | None = None
    #: The counted card in whose place this is read, so that it may have been misread before.
    doubts: _Card | None = None

    @classmethod
    def of(cls, card: DetectedCard, t: float, enough: int, appeared: float | None = None) -> _Reading:
        reading = cls(card, card, t, t if appeared is None else appeared, until=t, turned=t, start=card.box)
        reading.add(card, t, enough)
        return reading

    def add(self, card: DetectedCard, t: float, enough: int) -> None:
        if card.label != self.latest.label:
            self.earlier += self.lately
            self.lately = _Pictures()
            self.newest.clear()
            self.flown = 0
            self.turned = t
        self.lately += _Pictures(1, dict(card.candidates) or {card.label: card.confidence})
        self.newest.append(card.confidence)
        self.pictures += 1
        self.missed = 0
        self.latest = card
        best = self.clearest
        if best is None or best.label != card.label or card.confidence > best.confidence:
            self.clearest = card
        # Read as something else for good, it is another thing that lies here now: a card has slid onto what was
        # left of a covered one, say. A slip of one or two pictures does not count.
        if self.lately.n == enough and self.earlier.n and self.earlier.likeliest()[0][0] != card.label:
            self.since = self.turned

    def go_on_at(self, card: DetectedCard, t: float, enough: int) -> None:
        """The card that was read has only been pushed aside. So it does not start over."""
        self.first, self.until, self.followed = card, t, False
        self.add(card, t, enough)

    def chances(self, enough: int) -> list[tuple[str, float]]:
        """The likely labels, the likeliest first. After ``enough`` equal readings the ones before are forgotten."""
        return (self.lately if self.lately.n >= enough else self.earlier + self.lately).likeliest()


class _Rank(NamedTuple):
    """What tells how large a card is."""

    height: float
    label: str
    #: It is as wide for its height as if it was printed lower than the other ranks.
    looks_low: bool

    @classmethod
    def of(cls, card: DetectedCard, label: str) -> _Rank:
        high = card.rank_height
        wide = card.box.h if card.turned else card.box.w
        # One pixel more may be an accident, and that is much for a small card.
        return cls(high, label, label in _LOW and wide - 1 >= _LOW[label] * high)


@dataclass(slots=True, eq=False)
class _Card:
    """A physical card that has been counted."""

    id: int
    label: str
    confidence: float
    zone: Zone
    #: As it was read when it was counted, and as it was last read, at the place where it is believed to lie.
    first: DetectedCard
    latest: DetectedCard
    #: A reading that shows how it looks, for telling it from others of its rank. At first as it was counted, but which
    #: of them is which may only turn out later: see ``_tell_apart``.
    look: DetectedCard
    #: Counted before or after which shuffle.
    shoe: int
    unsure: bool
    #: Its rank is not as large as the others on this side of the table.
    odd: bool
    counted_at: float
    #: Since when it has been on the table at all, and where it was first read.
    appeared: float
    start: Rect
    #: When it was seen last, and since when it has been there without a longer break.
    seen_at: float
    there_since: float
    #: How likely each label was in the pictures in which it was read, added up.
    read_as: dict[str, float]
    #: What it is for certain, as the table's own total or the user says, however it reads. A later total may know
    #: better than the one before, but not better than the user.
    truth: str | None = None
    by_user: bool = False
    #: As the user says. Everything else goes on as if it were one, so that it is not found anew.
    no_card: bool = False
    #: Pictures in a row in which it was not found, was found, lay still, and read clearly.
    hidden: int = 0
    shown: int = 0
    still: int = 0
    clear: int = 0
    #: Pictures in which it had the rank, but surely the suit of another card.
    strange: int = 0
    #: Something else lies at its place now, so if it is not found, it may be under it.
    under: bool = False
    #: When it was last thought to lie there although it was not found: under something, or too little of it can be seen
    #: to read it.
    there_at: float = -math.inf
    #: When its place was last looked at, and nothing lay there, neither this card nor anything else.
    bare_at: float = -math.inf
    #: It went under something while it moved, so where it lies now is not known. See ``_parted_unseen``.
    buried: bool = False
    #: When it was last seen to move, and when what may be this card was last read on its way off the table.
    moved_at: float = -math.inf
    left_at: float = -math.inf
    #: The highest that its rank has been read, and how wide the card was then. See ``full_height``.
    tallest: int = 0
    width_then: int = 0
    #: While it is hidden: cards of somebody else were lost from sight together with it. So something lies over them.
    with_others: bool = False
    #: While it is hidden: the card next to it in its hand, and where it lay as seen from that one.
    neighbour: _Card | None = None
    offset: tuple[float, float] = (0.0, 0.0)
    #: While it is hidden: nothing tells whether it has gone with its hand since then.
    adrift: bool = False
    #: How it read before ``latest``.
    before: deque[DetectedCard] = field(default_factory=lambda: deque(maxlen=_BEFORE))
    #: ``height``, as found out with this reading as the latest, and that one as the last before it.
    _height: tuple[DetectedCard | None, DetectedCard | None, int] = (None, None, 0)

    @property
    def gone(self) -> bool:
        """Not found for more than one picture. A single one is just an accident."""
        return self.hidden >= 2

    @property
    def value(self) -> int:
        return LABEL_TO_VALUE[self.truth or self.label]

    @property
    def chances(self) -> dict[str, float]:
        """How likely each label is, as the mean of all pictures in which the card was read."""
        everything = sum(self.read_as.values()) or 1.0
        return {label: chance / everything for label, chance in self.read_as.items()} or {self.label: 1.0}

    def add(self, place: DetectedCard) -> None:
        """It was read once more."""
        for label, chance in place.candidates or ((place.label, place.confidence),):
            self.read_as[label] = self.read_as.get(label, 0.0) + chance

    @property
    def read_value(self) -> int:
        """What it reads as, which may be wrong. For comparing it with what is read elsewhere."""
        return LABEL_TO_VALUE[self.label]

    @property
    def box(self) -> Rect:
        return self.latest.box

    @property
    def face(self) -> Rect:
        """Where the card lies, as far as it can be seen, or about so."""
        return getattr(self.latest, "face", None) or around(self.box)

    @property
    def height(self) -> int:
        """Of the rank, as it was last read. One or two pictures in which it looks much higher or lower are an accident:
        something beside it was taken for a part of it, as happens when a table fades out. Where it was drawn larger
        or smaller than it is now says nothing."""
        now, last = self.latest, self.before[-1] if self.before else None
        if self._height[0] is not now or self._height[1] is not last:
            heights = [now.rank_height, *(c.rank_height for c in self.before if _is_as_wide(c, now))]
            self._height = now, last, median_low(heights)
        return self._height[2]

    @property
    def full_height(self) -> int:
        """Of the rank, as printed. Something that covers the upper part of a card makes its rank look lower, but
        leaves the card as wide as it was. Where the width has changed, the table draws its cards at another size,
        or the card was partly covered before, and only the present reading counts.
        """
        face = getattr(self.latest, "face", None)
        if face is None or not _as_wide(face.w, self.width_then):
            return self.height
        return max(self.height, self.tallest)

    @property
    def shrunk(self) -> bool:
        """Does the table draw it smaller than when it was counted, as some do with the hands of a split?"""
        return self.full_height < _SHRUNK * self.first.rank_height

    def measure(self) -> None:
        """Notes the size of the rank as it was last read, if that is the best so far for a card of this width."""
        face = getattr(self.latest, "face", None)
        if face is not None and (self.height >= self.tallest or not _as_wide(face.w, self.width_then)):
            self.tallest, self.width_then = self.height, face.w

    def start_afresh(self, place: DetectedCard) -> None:
        """It was misread so far, perhaps together with something that touched it. So nothing that was read before tells
        how large it is, or how it looks."""
        self.first = self.look = self.latest = place
        self.before.clear()
        self.tallest = self.width_then = 0

    @property
    def at_its_best(self) -> DetectedCard:
        """As it was last read, with a rank as high as it has ever been read. For telling whose card it is."""
        card, more = self.latest, self.full_height - self.latest.rank_height
        if not more:
            return card
        box = card.box
        wide, high = (more, 0) if card.turned else (0, more)
        return replace(card, box=Rect(box.x, box.y, box.w + wide, box.h + high))

    @property
    def full_rank(self) -> _Rank:
        return _Rank.of(self.at_its_best, self.label)

    @property
    def rank(self) -> _Rank:
        """The same, with the height that was read last. See ``height``."""
        return self.full_rank._replace(height=self.height)

    @property
    def in_my_box(self) -> bool:
        return self.zone is Zone.PLAYER or self.latest.small


@dataclass(slots=True, eq=False)
class _Hand:
    zone: Zone
    cards: list[_Card]
    #: Distance of the first two cards while they were surely one hand.
    apart: float | None = None
    #: Where its cards were when all of them could be seen and lay still.
    layout: dict[_Card, Rect] = field(default_factory=dict)
    #: It was seen to be taken off the table while others stayed.
    cleared: bool = False
    #: The last total beside it did not fit, and it is not known why.
    unexplained: bool = False

    @property
    def real_cards(self) -> list[_Card]:
        """Without what the user has said is none."""
        return [c for c in self.cards if not c.no_card]

    @property
    def pair(self) -> list[_Card]:
        """My first two cards, if they could be split."""
        first = self.cards[:2]
        same = len(first) == 2 and first[0].value == first[1].value
        return first if same and self.zone is Zone.PLAYER else []

    @property
    def last(self) -> _Card | None:
        """The card at its end, as far as it is known where they lie."""
        return max((c for c in self.cards if not c.buried), key=lambda c: c.box.x, default=None)

    @property
    def away(self) -> bool:
        """Several cards that are all gone at once: the hand was taken off the table, not covered."""
        return len(self.cards) >= 2 and all(c.gone and not c.under for c in self.cards)


@dataclass(frozen=True, slots=True)
class HandThere:
    """A hand that lies there as a whole."""

    zone: Zone
    #: The ids of its cards in the order in which they came, and what they are worth.
    cards: tuple[int, ...]
    values: tuple[int, ...]
    #: Around all of its cards, and how high one of them is.
    place: Rect
    card_height: int
    #: Since when nothing about it has changed.
    since: float
    #: Where the ranks of its cards are, and where the same are printed upside down.
    ranks: tuple[Rect, ...] = ()


@dataclass(slots=True)
class _Explained:
    """How a picture fits the known cards."""

    seen: dict[_Card, DetectedCard] = field(default_factory=dict)
    #: At the place of a known card something else was read.
    doubted: dict[_Card, DetectedCard] = field(default_factory=dict)
    #: Hidden cards whose hand was moved.
    shifted: dict[_Card, tuple[float, float]] = field(default_factory=dict)
    rest: list[DetectedCard] = field(default_factory=list)
    #: Those of the rest that are still flying in, so that they are no known cards. See ``_is_arriving``.
    arriving: list[DetectedCard] = field(default_factory=list)


class Tracker:
    """Turns observations into table events. Every physical card is counted once, and keeps its number."""

    def __init__(self, vision: VisionConfig) -> None:
        self._confirm = max(1, vision.confirm_frames)
        self._ask_below = vision.ask_below
        self._next_id = 1
        self._shoe = 0
        self.reset()

    def reset(self) -> None:
        """Forget the table. Card ids go on, they are never used twice."""
        self.forget_sizes()
        self._hands: list[_Hand] = []
        self._readings: list[_Reading] = []
        #: What was read clearly in this round, but lost from sight before it could be counted.
        self._glimpsed: list[_Reading] = []
        #: Cards of the last round that still lie there, such as those of another player not yet cleared.
        self._leftovers: list[_Hand] = []
        #: The round before this one, in case it was not over but only covered.
        self._last_round: list[_Hand] = []
        #: So many rounds have passed since another player's card was last on the table.
        self._rounds_alone = _ROUNDS
        #: Since when the dealer's cards and mine have been gone, and whether nothing of them was left at one time.
        self._bare_since: float | None = None
        self._nothing_left = False
        #: After a picture without any card: the hands that lay there a moment ago, until one of them is back.
        self._vanished: list[list[_Card]] = []
        #: The hands of this round that have been taken off the table already, as last reported.
        self._cleared: tuple[tuple[int, ...], ...] = ()
        self._card_width: float | None = None

    def shuffled(self) -> None:
        """The shoe was shuffled. Cards that still lie on the table are known and stay known."""
        self._shoe += 1

    @property
    def stage(self) -> Stage:
        """How far the round is. The dealer draws last, so with two cards he is as good as done."""
        dealer = sum(len(h.cards) for h in self._hands if h.zone is Zone.DEALER)
        return Stage.EMPTY if not self._hands else Stage.PLAYING if dealer < 2 else Stage.OVER

    @property
    def is_about_to_count(self) -> bool:
        """Was something read in the last picture that is none of the known cards, or not yet?"""
        return any(not reading.missed for reading in self._readings)

    @property
    def places(self) -> dict[int, Rect]:
        """Where the rank of each counted card is, as far as it can be seen right now."""
        return {c.id: c.box for c in self._cards() if not c.hidden}

    def forget_sizes(self) -> None:
        """The table is shown larger or smaller from now on."""
        self._sizes = {zone: deque[float](maxlen=_LATEST_SIZES) for zone in Zone}
        #: Ranks of two sizes have been in my box at once: other players' cards are shown smaller than mine here.
        self._two_sizes = False
        #: The highest rank of mine and of the dealer's in each of the latest rounds.
        self._my_sizes = deque[float](maxlen=_ROUNDS)
        self._dealer_sizes = deque[float](maxlen=_ROUNDS)
        #: How much higher than the other ranks of its hand a J or a Q has been.
        self._tails = {label: deque[float](maxlen=_LATEST_SIZES) for label in _TAILED}
        #: How high a 2 or a 10 has been, as a share of the other ranks of its hand.
        self._lows = deque[float](maxlen=_LATEST_SIZES)

    @property
    def known(self) -> list[tuple[str, Rect]]:
        """What each counted card is taken for, and where its rank was last found, whether it can be seen or not."""
        return [(c.label, c.box) for c in self._cards()]

    @property
    def hidden_cards(self) -> list[DetectedCard]:
        """The counted cards of mine and the dealer's that were not found in the last picture, as they were read last."""
        return [c.latest for c in self._cards() if c.hidden and c.zone is not Zone.OTHER]

    @property
    def hands(self) -> list[HandThere]:
        """The hands of this round that lie there as a whole."""
        out = []
        for hand in self._hands:
            cards = hand.real_cards
            if not cards or not self._is_whole(cards):
                continue
            high = max(max(c.face.w, c.face.h) for c in cards)
            wide = max(min(c.face.w, c.face.h) for c in cards)
            there = HandThere(
                hand.zone,
                tuple(c.id for c in cards),
                tuple(c.value for c in cards),
                _bounding([c.face for c in cards]),
                high,
                max(max(c.counted_at, c.there_since, c.moved_at) for c in cards),
                (*(c.box for c in cards), *(_upside_down(c, wide, high) for c in cards)),
            )
            out.append(there)
        return out

    def _glimpsed_at(self, cards: Sequence[_Card]) -> list[_Reading]:
        """What was seen for a moment beside these cards, which are a hand."""

        def lay_there(reading: _Reading) -> bool:
            card = self._seated(reading)
            return any(
                card.zone is c.zone
                and abs(card.box.y - c.box.y) <= _room(c.box)
                and _distance(card.box, c.box) <= _NEIGHBOURS * self._width(c.box)
                for c in cards
            )

        return [r for r in self._glimpsed if lay_there(r) and not self._has_arrived(r)]

    def _has_arrived(self, glimpse: _Reading) -> bool:
        """Was a card of this rank counted near there just after that? Then it was seen on its way."""
        box, label = glimpse.latest.box, self._best(glimpse)[0]
        return any(
            c.label == label
            and c.counted_at > glimpse.turned
            and c.appeared - glimpse.until <= _FLIGHT
            and _distance(c.box, box) <= _NEIGHBOURS * self._width(box)
            for c in self._cards()
        )

    def _value(self, reading: _Reading) -> int:
        return LABEL_TO_VALUE[self._best(reading)[0]]

    def _seated(self, reading: _Reading) -> DetectedCard:
        """The card that is read there. One in my box can be another player's."""
        card = reading.latest
        if card.zone is Zone.PLAYER and self._is_anothers(card, self._best(reading)[0]):
            return replace(card, zone=Zone.OTHER, small=True)
        return card

    def _is_whole(self, cards: Sequence[_Card]) -> bool:
        """Is each card of this hand still there? Of another player's some may have been pushed so far under the newest
        one that they cannot be read any more. Such a card went out of sight when a later one came."""
        newest, missed = cards[-1], [r.appeared for r in self._glimpsed_at(cards)]

        def lies_under(card: _Card, later: Sequence[_Card]) -> bool:
            if card.zone is not Zone.OTHER or card.under or newest.hidden:
                return False
            came = [*(c.appeared for c in later), *missed]
            return any(-_MAKING_ROOM <= card.seen_at - t <= _FLIGHT for t in came)

        return all(not card.hidden or lies_under(card, cards[n:]) for n, card in enumerate(cards, start=1))

    # .. what is known for certain ..

    def settle(self, card_id: int, label: str | None) -> None:
        """The card with this number is this, whatever it reads as. None: it is no card."""
        for card in [c for c in self._cards() if c.id == card_id]:
            card.by_user, card.no_card = True, label is None
            self._hand_of(card).unexplained = False
            if label is not None:
                self._make_certain(card, label)

    def compare(self, said: HandTotal) -> list[TableEvent]:
        """Compares the cards of a hand with what the table prints beside it: what was in doubt or wrong is settled."""
        hands = ((h, h.real_cards) for h in self._hands)
        hand, cards = next(((h, c) for h, c in hands if {x.id for x in c} == set(said.cards)), (None, []))
        numbers = numbers_in(said.total)
        if hand is None or numbers is None:
            return []
        chances = [c.chances for c in cards]
        known = {n: c.truth for n, c in enumerate(cards) if c.truth is not None}
        verdict = judge(numbers, chances, known)
        if not verdict.fits and verdict.best is None:  # then an earlier total may have been read wrong
            verdict = judge(numbers, chances, {n: label for n, label in known.items() if cards[n].by_user})
        if hand.unexplained and not verdict.fits:
            return []  # a card may have been missed before, and with that one the others may well be right
        events: list[TableEvent] = []
        for card, label in ((cards[n], label) for n, label in verdict.settled.items()):
            if card.unsure or label != (card.truth or card.label):
                events.append(CardRelabelled(card.id, label, total=said.total))
            self._make_certain(card, label)
        events += [self._count_under(hand, missed) for missed in self._missed(numbers, cards)]
        hand.unexplained = not fits(numbers, [c.value for c in hand.real_cards])
        return events

    def _missed(self, numbers: Sequence[int], cards: Sequence[_Card]) -> Sequence[_Reading]:
        """If a hand does not make this, but does together with one or two cards that were seen beside it for a moment,
        these were missed."""
        values, glimpsed = [c.value for c in cards], self._glimpsed_at(cards)
        for number in range(3):
            for some in combinations(glimpsed, number):
                if fits(numbers, [*values, *map(self._value, some)]):
                    return some
        return ()

    def _count_under(self, hand: _Hand, missed: _Reading) -> CardSeen:
        """Counts a card that was missed. By now it lies under the ones that came after it in this hand, but it may have
        been seen on its way, so where is not known."""
        self._glimpsed.remove(missed)
        seen = self._count(missed, missed.until, None, hand)
        card = hand.cards.pop()
        later = [n for n, c in enumerate(hand.cards) if c.counted_at > missed.turned]
        hand.cards.insert(min(later, default=len(hand.cards)), card)
        card.hidden, card.buried = self._confirm, True
        card.truth, card.unsure = card.label, False
        return replace(seen, needs_confirmation=False)

    def _make_certain(self, card: _Card, label: str) -> None:
        card.truth, card.unsure = label, False
        hand = self._hand_of(card)
        # With that it may be a pair, which can be split at any moment.
        if hand.pair and hand.apart is None and all(c.still >= 2 for c in hand.pair):
            hand.apart = _distance(*(c.box for c in hand.pair))

    # .. one picture ..

    def update(
        self,
        seen: FrameObservation,
        still_there: StillThere | None = None,
        unchanged: Unchanged | None = None,
        alike: Alike | None = None,
        covered: Covered | None = None,
        piece_of: PieceOf | None = None,
    ) -> list[TableEvent]:
        """What happened since the last picture, in the order in which it happened."""
        t = seen.t
        cards = (self._as_it_was(c, seen.cards, still_there, unchanged) for c in seen.cards)
        seen = replace(seen, cards=tuple(cards))
        mine = self._drawn_smaller(seen)
        seated = (c if _is_in(c, mine) else self._as_seated(c, seen.cards, still_there) for c in seen.cards)
        seen = replace(seen, cards=tuple(seated))
        if piece_of is not None:
            seen = replace(seen, cards=tuple(self._as_known(card, piece_of) for card in seen.cards))
        self._measure_cards(seen.cards)
        self._note_covered([*self._hands, *self._leftovers], covered, still_there, t)
        explained = self._explain([*self._hands, *self._leftovers], seen.cards, alike)
        if unchanged is not None:
            self._leave_out_parts(explained, unchanged)
        self._find_closed_up(explained, alike)
        events = self._follow(explained, t, still_there)
        self._read([*explained.rest, *explained.doubted.values()], t, still_there, alike)
        closed_up: list[_Card] = []
        for card, place in list(explained.doubted.items()):
            reading = next((r for r in self._readings if r.latest is place), None)
            if reading is None:
                continue
            if self._has_closed_up_for(reading, card, seen.cards):
                closed_up += self._hand_of(card).cards
            elif not self._has_flown_in(reading, card):
                continue
            del explained.doubted[card]  # it is another one, which lies on that card
        for reading in self._readings:
            reading.doubts = next((c for c, d in explained.doubted.items() if d is reading.latest), None)
        self._note_vanished(seen)
        ready = [r for r in self._readings if self._is_ready(r)]
        taken_back, waiting = self._take_back_the_unarrived(ready, still_there, alike)
        events += taken_back
        ready = [r for r in ready if r not in waiting]

        if ready and self._last_round and not self._hands:
            self._note_covered(self._last_round, covered, still_there, t)
            back = self._round_goes_on(seen, alike)
            if back is not None:
                return events + back
        # Where something else is read for a moment, the known card is probably still there. Unless it was gone
        # before.
        replaced = [
            c
            for r in self._readings
            for c, d in explained.doubted.items()
            if d is r.latest and (r in ready or c.hidden > r.pictures + 1)
        ]
        moves, unclear = self._lone_moves(ready, still_there, alike)
        new = [r for r in ready if r not in moves.values() and r not in unclear]
        if self._table_vanished:
            new = ready  # nothing of it is back, so what comes now is not one of the old cards that has moved
        if self._are_all_leaving(new, t, still_there, alike):
            new = []
        misread = [c for c in explained.doubted if c not in replaced]
        if self._is_new_deal(new, [*misread, *closed_up], replaced, still_there, alike):
            gone = max((c.seen_at for c in self._cards() if c.gone), default=t)
            events += self._clear_table(min((r.since for r in new), default=gone), alike, new_deal=True)
            new = [r for r in self._readings if self._is_ready(r)]
        else:
            for card, reading in moves.items():
                self._found(card, reading.latest, t)
                self._readings.remove(reading)
            new = self._carried_along(moves, new, still_there)
            if self._is_bare(seen, still_there):
                events += self._clear_table(self._bare_since or t, alike)
        events += self._separated_pairs(new)
        # A card that has lain there for longer, but needs another look, is reported first.
        unsettled = [
            r.appeared
            for r in self._readings
            if not (r in ready or r.missed or _is_in(r.latest, explained.doubted.values()))
        ]
        new = [r for r in new if r.appeared <= min(unsettled, default=math.inf)]
        new += self._new_after_all(new)
        counted = False
        for reading in self._in_turn(new):
            doubted = next((c for c, d in explained.doubted.items() if d is reading.latest), None)
            if doubted in moves:
                doubted = None  # that one has moved, so this is another card
            if doubted is not None and doubted in self._cards():
                events += self._second_thoughts(doubted, reading, t)
            elif doubted is None or not self._is_leftover(doubted):
                events.append(self._count(reading, t, alike))
                counted = True
        if counted and self._last_round:
            self._note_covered(self._last_round, covered, still_there, t)
            events += self._was_the_same(seen, alike)
        events += self._phantoms(t, still_there)
        events += self._take_back_the_remnants()
        self._notice_new_size()
        events += self._reseat()
        return events + (self._cleared_hands(t) if covered is not None else [])

    def _cleared_hands(self, t: float) -> list[TableEvent]:
        """Reports which hands have been taken off the table while others of this round still lie there. Such a hand
        is only back if its cards are seen again, and not when something else lies in its place later."""
        if all(c.hidden for c in self._cards()):
            return []
        for hand in self._hands:
            if hand.cleared:
                hand.cleared = all(c.gone for c in hand.cards)
            else:
                hand.cleared = hand.away and t - max(c.seen_at for c in hand.cards) >= _CLEARED
        cleared = tuple(sorted(tuple(c.id for c in h.real_cards) for h in self._hands if h.cleared))
        if cleared == self._cleared:
            return []
        self._cleared = cleared
        return [HandsCleared(cleared)]

    @staticmethod
    def _note_covered(
        hands: Iterable[_Hand], covered: Covered | None, still_there: StillThere | None, t: float
    ) -> None:
        for card in (c for hand in hands for c in hand.cards):
            card.under = covered is not None and covered(card.latest)
            if card.under or (card.hidden and still_there is not None and still_there(card.latest)):
                card.there_at = t
            elif card.gone:
                card.bare_at = t

    # .. whose cards ..

    def _my_size(self) -> float | None:
        """How high the ranks of my cards are, as far as that is known."""
        heights = [self._told_height(c.rank) for c in self._cards() if c.in_my_box and not c.odd]
        if self._my_sizes:
            heights.append(median_high(self._my_sizes))
        return max(heights, default=None)

    def _dealer_size(self) -> float | None:
        """How high the ranks of the dealer's cards are."""
        heights = self._usual_heights(self._cards(Zone.DEALER))
        if heights:
            return max(heights)
        return median_high(self._dealer_sizes) if self._dealer_sizes else None

    def _usual_heights(self, cards: Iterable[_Card]) -> list[float]:
        """Of the ranks that tell how large their cards are."""
        ranks = (c.rank for c in cards if not (c.odd or c.label in _TAILED))
        return [self._level(rank) for rank in ranks if not (rank.looks_low and self._how_low is None)]

    @property
    def _how_low(self) -> float | None:
        """How high a 2 and a 10 are at this table, as a share of the other ranks. None if nobody knows yet."""
        if len(self._lows) < _LOW_ONES:
            return None
        share = median(self._lows)
        return share if share < _AS_HIGH else 1.0

    def _misleads(self, rank: _Rank) -> bool:
        """May its height say nothing about whose card it is? That of a 2 or a 10 mostly does."""
        return rank.label in _TAILED or (rank.label in _LOW and self._is_small(rank) is None)

    def _told_height(self, rank: _Rank) -> float:
        """How high the ranks of my cards are at least, if this one in my box is mine."""
        height, label, _ = rank
        if label in _LOW:
            return height / (self._how_low or 1.0)
        dealers = self._dealer_size()
        if label not in _TAILED or (dealers is not None and height >= _NO_SMALL_ONE * dealers):
            return height
        return height / _LONGEST_TAIL

    def _is_as_high(self, card: DetectedCard, other: _Card) -> bool:
        """Is the rank of a card about as high as that of another one, if their tails do not count?"""

        def levels(rank: _Rank) -> tuple[float, float]:
            if rank.label in _TAILED and not self._tails[rank.label]:
                return rank.height / _LONGEST_TAIL, rank.height  # nobody knows yet how long it is
            if rank.looks_low and self._how_low is None:
                return rank.height, self._level(rank)
            return (self._level(rank),) * 2

        low, high = levels(_Rank.of(card, card.label))
        its_low, its_high = levels(other.rank)
        return low <= 1.1 * its_high and high >= 0.9 * its_low

    def _level(self, rank: _Rank) -> float:
        """Its height, so that it can be compared with those of other ranks."""
        height, label, looks_low = rank
        if label in _LOW:
            return height / (self._how_low or (_HOW_LOW if looks_low else 1.0))
        tails = self._tails.get(label)
        return height / median(tails) if tails else height

    def _highest(self, rank: _Rank) -> float:
        """The ranks of its card are no higher than this. A tail only makes one look higher."""
        if rank.label in _LOW and self._how_low is None and not rank.looks_low:
            return rank.height / _MAYBE_LOW
        return self._level(rank) if rank.label in _LOW else rank.height

    def _is_much_lower(self, height: float, than: float | None) -> bool:
        """Is a rank of this height clearly smaller than one of mine of that height, and than the dealer's?"""
        dealers = self._dealer_size()
        return (
            than is not None
            and height < _SMALLEST * than
            and (dealers is None or height < _SMALLEST * dealers)
        )

    def _has_shrunk(self) -> bool:
        """Does the table draw hands of mine smaller than before? Then the size does not tell whose a card is."""
        return any(c.shrunk for c in self._cards(Zone.PLAYER))

    def _their_size(self) -> float | None:
        """How high the ranks of the other players' small cards on the table are."""
        heights = self._usual_heights(c for c in self._cards() if c.latest.small)
        return median_high(heights) if heights else None

    def _is_small(self, rank: _Rank) -> bool | None:
        """Does a rank of this height in my box belong to another player, at a table with two sizes of cards? None if
        the height alone does not tell.
        """
        if not self._has_shrunk():
            mine = self._my_size()
            if self._is_much_lower(self._highest(rank), mine):
                return True
            # Only a tail makes one look higher than it is.
            if rank.label not in _TAILED and not self._is_much_lower(rank.height, mine):
                return False
        theirs = self._their_size()
        # No tail makes one of theirs look that high.
        return False if theirs is not None and rank.height > _LONGEST_TAIL * theirs else None

    def _is_small_outside(self, other: _Card, card: DetectedCard) -> bool:
        """Is a card beside my box a small one, so that a J or a Q in my box may be the next card of that hand?"""
        fits = card.rank_height <= _LONGEST_TAIL * other.height
        return other.zone is Zone.OTHER and fits and bool(self._is_small(other.rank))

    def _is_anothers(self, card: DetectedCard, label: str, beside: Sequence[_Card] | None = None) -> bool:
        """Is a card in my box or beside it another player's? Only a table with two sizes of cards can tell.
        ``beside`` are the cards that it may follow if its height does not tell, by default all on the table.
        """
        if not self._two_sizes:
            return False
        rank = _Rank.of(card, label)
        small = self._is_small(rank)
        if small is not None:
            return small
        # Its height may mislead, but not what it lies with.
        near = _NEIGHBOURS * self._width(card.box)
        mates = [
            c
            for c in (self._cards() if beside is None else beside)
            if _distance(c.box, card.box) <= near and (c.in_my_box or self._is_small_outside(c, card))
        ]
        if mates:
            mate = min(mates, key=lambda c: _distance(c.box, card.box))
            return mate.latest.small or not mate.in_my_box
        return self._is_much_lower(self._level(rank), self._my_size())

    def _known_there(
        self, card: DetectedCard, picture: Sequence[DetectedCard], still_there: StillThere | None
    ) -> _Card | None:
        """The known card whose rank lies right here, even if more of it is seen now, or less, or it reads otherwise,
        as when the mouse pointer touches it. No two ranks that can both be seen share half of their place.

        One that was lost from sight before may have been taken away. Then no part of it can be seen here. And if the
        cards beside it have gone with this picture, it has gone with them, and this one is of the next round.
        """

        def has_gone(known: _Card, hand: _Hand) -> bool:
            if known.hidden:
                return still_there is not None and not still_there(known.latest)
            beside = [c for c in hand.cards if c is not known and not c.hidden]
            left = (d for c in beside for d in picture if d.label == c.label and _is_still(c.box, d.box))
            return bool(beside) and next(left, None) is None

        here = {
            known: _shared(known.box, card.box)
            for hand in (*self._hands, *self._leftovers)
            for known in hand.cards
            if _shared(known.box, card.box) >= 0.5 and not has_gone(known, hand)
        }
        return max(here, key=lambda known: here[known], default=None)

    def _as_it_was(
        self,
        card: DetectedCard,
        picture: Sequence[DetectedCard],
        still_there: StillThere | None,
        unchanged: Unchanged | None,
    ) -> DetectedCard:
        """The same card, or what was known of it, if its rank only looks larger because it is joined with something:
        with its suit by the shadow of the next card, or with the mouse pointer.

        The suit could be seen before, too. What was covered before also looks larger when all of it shows. Such a part
        was lower than the rank beside it, and is as high as that one now.
        """
        known = self._known_there(card, picture, still_there)
        if known is None or known.label != card.label:
            return card
        before = known.latest
        if card.rank_height <= 1.1 * before.rank_height + 1:
            return card
        if unchanged is not None and unchanged(before, _grown_by(card, before)):
            return before
        others = (c for c in self._cards() if c is not known)
        beside = min(others, key=lambda c: _distance(c.box, known.box), default=known)
        return card if known.height < 0.9 * beside.height and self._is_as_high(card, beside) else before

    def _as_seated(
        self, card: DetectedCard, picture: Sequence[DetectedCard], still_there: StillThere | None
    ) -> DetectedCard:
        """The same card, or if it lies in my box but is another player's, as one of his, and the other way round
        if it is one of mine or of the dealer that lies outside. What is read where a known card lies is that card."""
        known = self._known_there(card, picture, still_there)
        if known is not None:
            return replace(card, zone=known.zone, small=known.latest.small)
        if (
            card.zone is Zone.PLAYER
            and self._is_anothers(card, card.label)
            and not self._is_mine_covered(card)
        ):
            return replace(card, zone=Zone.OTHER, small=True)
        if card.zone is Zone.OTHER and self._is_mine_outside(card):
            return replace(card, zone=Zone.PLAYER)
        if card.zone is Zone.OTHER and self._is_dealers_outside(card):
            return replace(card, zone=Zone.DEALER)
        return card

    def _drawn_smaller(self, seen: FrameObservation) -> list[DetectedCard]:
        """My cards that the table draws smaller from one picture to the next, as some do with the hands of a split.

        They look like the small cards of another player. But he does not get one just when mine of that rank has gone.
        """
        mine: list[DetectedCard] = []
        for card in self._cards(Zone.PLAYER):
            if seen.t - card.seen_at > _FLIGHT:
                continue  # by now it would have been found at its new place
            others = [c.box for c in self._cards() if c.label == card.label and c is not card]
            free = [
                c
                for c in seen.cards
                if c.label == card.label
                and c.zone is Zone.PLAYER
                and not _is_in(c, mine)
                and not any(_distance(c.box, box) <= _room(box) for box in others)
            ]
            if free:
                mine.append(min(free, key=lambda c: _distance(c.box, card.box)))
        return mine

    def _is_mine_covered(self, card: DetectedCard) -> bool:
        """Is this a card of mine whose upper part something covers? Its rank then looks low, but it reads as it
        did, about where it did, and the card is as wide as before.
        """
        face = getattr(card, "face", None)
        return face is not None and any(
            c.label == card.label
            and not c.latest.small
            and _distance(c.box, card.box) <= _room(c.box)
            and _as_wide(face.w, getattr(c.latest, "face", face).w)
            for c in self._cards(Zone.PLAYER)
        )

    def _has_run_over(self, card: DetectedCard) -> bool:
        """Where nobody else sits, a card in one row with my hands and not far from them is mine: split, or grown long,
        they may reach beyond the box that was drawn for them. Who else sits at the table has shown by the time I
        hold two cards, as they are dealt in between.
        """
        held = [c for c in self._cards(Zone.PLAYER) if not c.odd]
        if len(held) < 2 or self._leftovers or self._rounds_alone < _ROUNDS or any(self._cards(Zone.OTHER)):
            return False
        if self._is_much_lower(self._highest(_Rank.of(card, card.label)), max(c.height for c in held)):
            return False
        far = _FARTHEST * self._width(card.box)
        return any(
            abs(c.box.y - card.box.y) <= max(c.box.h, card.box.h) and _distance(c.box, card.box) <= far
            for c in held
        )

    def _is_mine_outside(self, card: DetectedCard) -> bool:
        """Is a card beside my box one of mine? Where other players' cards are smaller, one as large as mine that lies
        in one row with mine can be no one else's. Split into three or four, my hands may reach that far."""
        if not self._two_sizes:
            return self._has_run_over(card)
        if self._my_size() is None or self._is_anothers(card, card.label):
            return False
        return any(
            abs(c.box.y - card.box.y) <= max(c.box.h, card.box.h)
            for c in self._cards(Zone.PLAYER)
            if not (c.odd or c.latest.small)
        )

    def _is_dealers_outside(self, card: DetectedCard) -> bool:
        """Does a card beside the dealer's box lie in one row with his hand, and next to it? Then the hand has grown
        longer than that box. Taken for another player's, it would be counted again as soon as the hand closes up."""
        if self._is_much_lower(self._level(_Rank.of(card, card.label)), self._dealer_size()):
            return False
        row = [c for c in self._cards() if not c.hidden and abs(c.box.y - card.box.y) <= _room(card.box)]
        next_to_it = min(row, key=lambda c: _distance(c.box, card.box), default=None)
        return (
            next_to_it is not None
            and next_to_it.zone is Zone.DEALER
            and _distance(next_to_it.box, card.box) <= _NEIGHBOURS * self._width(card.box)
        )

    def _notice_two_sizes(self, *new: _Rank) -> None:
        """A tail makes a J or a Q look higher, never lower: they can show that a card of another player is small,
        but not how high mine are. ``new`` are the ranks of cards that are about to be counted.
        """
        if self._has_shrunk():
            return  # a small card is probably mine now, and a J that looks as high as the dealer's has a tail
        ranks = [c.full_rank for c in self._cards() if c.in_my_box and not (c.odd or c.hidden)]
        ranks += new
        high = max(map(self._told_height, ranks), default=None)
        if ranks and self._is_much_lower(min(map(self._highest, ranks)), high):
            self._two_sizes = True

    def _notice_new_size(self) -> None:
        """If the dealer's cards are suddenly larger or smaller, so is the whole table, and my cards with it."""
        heights = self._usual_heights(self._cards(Zone.DEALER))
        if heights and self._dealer_sizes:
            change = max(heights) / median_high(self._dealer_sizes)
            if not _SMALLEST <= change <= 1 / _SMALLEST:
                self.forget_sizes()

    def _remember_sizes(self, cards: Sequence[_Card]) -> None:
        told = [self._told_height(c.rank) for c in cards if c.in_my_box and not c.odd]
        mine = max(told, default=None)
        # In a round that I sit out, all cards in my box are those of others.
        if mine is not None and not (self._my_sizes and mine < _SMALLEST * median_high(self._my_sizes)):
            self._my_sizes.append(mine)
        dealers = self._usual_heights(c for c in cards if c.zone is Zone.DEALER)
        if dealers:
            self._dealer_sizes.append(max(dealers))
        for hand in self._hands:
            others = self._usual_heights(hand.cards)
            usual = [c.height for c in hand.cards if not (c.odd or c.label in _TAILED or c.label in _LOW)]
            for card in hand.cards:
                if others and card.label in _TAILED:
                    self._tails[card.label].append(card.height / median(others))
                elif usual and card.label in _LOW and not card.odd:
                    share = card.full_height / median(usual)
                    # A low one that is taken for mine may be a small one of another player.
                    if share >= _AS_HIGH or hand.zone is not Zone.PLAYER:
                        self._lows.append(share)

    def _reseat(self) -> list[TableEvent]:
        """Cards in my box that now turn out not to be mine go to the others, and back if that was wrong."""
        if self._has_shrunk():
            return []  # nothing turns out now
        dealers = self._dealer_size()
        for card in self._cards(Zone.PLAYER):
            if card.odd and dealers is not None and _LOWEST <= card.height / dealers <= _HIGHEST:
                # Most of those in my box may be small ones of others. Mine are like the dealer's.
                card.odd = False
        self._notice_two_sizes()
        events: list[TableEvent] = []
        wrong = [
            c
            for c in self._cards()
            if c.in_my_box
            and not self._misleads(c.full_rank)
            and c.latest.small != self._is_anothers(c.at_its_best, c.label)
        ]
        for card in sorted(wrong, key=lambda c: c.counted_at):
            events += self._change_seat(card)
        # A J or a Q follows the card beside it, which may be another one that has followed its own neighbour: so
        # those that lie closest to the others come first. Before them come those whose height tells.
        waiting = [c for c in self._cards() if c.in_my_box and self._misleads(c.full_rank)]
        settled = [c for c in self._cards() if c not in waiting]

        def turn(card: _Card) -> tuple[bool, float]:
            to_settled = min((_distance(card.box, c.box) for c in settled), default=math.inf)
            return self._is_small(card.full_rank) is None, to_settled

        while waiting:
            card = min(waiting, key=turn)
            waiting.remove(card)
            if card.latest.small != self._is_anothers(card.at_its_best, card.label, settled):
                events += self._change_seat(card)
            settled.append(card)
        if events and len(self._my_hands()) > 1:
            events.append(self._layout())
        return events

    def _change_seat(self, card: _Card) -> list[TableEvent]:
        """A card that was taken for mine is another player's, or the other way round."""
        self._remove(card)
        taken_back = CardRetracted(card.id)
        small = not card.latest.small
        zone = Zone.OTHER if small else Zone.PLAYER
        height, sizes = card.height, self._sizes[card.zone]
        if height in sizes:
            sizes.remove(height)
        self._sizes[zone].append(height)
        card.first = replace(card.first, zone=zone, small=small)
        card.latest = replace(card.latest, zone=zone, small=small)
        card.look = replace(card.look, zone=zone, small=small)
        card.zone, card.odd = zone, False
        card.unsure = card.confidence < self._ask_below
        neighbour = self._join(card)
        return [
            taken_back,
            CardSeen(
                card.id,
                card.label,
                card.zone,
                card.counted_at,
                confidence=card.confidence,
                joins=None if neighbour is None else neighbour.id,
                needs_confirmation=card.unsure,
                candidates=card.latest.candidates,
                patch=card.latest.patch,
                picture=card.latest.picture,
                turned=card.latest.turned,
                place=card.latest.box,
            ),
        ]

    # .. known cards ..

    def _cards(self, zone: Zone | None = None) -> Iterator[_Card]:
        """The counted cards of this round."""
        return (c for h in self._hands if zone in (None, h.zone) for c in h.cards)

    def _hand_of(self, card: _Card) -> _Hand:
        return next(h for h in self._hands if card in h.cards)

    def _is_leftover(self, card: _Card) -> bool:
        return any(card in h.cards for h in self._leftovers)

    def _measure_cards(self, cards: Sequence[DetectedCard]) -> None:
        """The width of a card, taken from those that nothing covers."""
        faces = [(face, c) for c in cards if (face := getattr(c, "face", None)) is not None]
        widths = [f.w for f, _ in faces if f.w <= 0.9 * f.h]
        whole = [f.w for f, card in faces if not getattr(card, "laid_on", ())]
        if widths and whole and max(widths) < _STRIP * median(whole):
            # A large mark in the middle can make whole cards look low. Those were only strips of covered cards.
            widths = [median(whole)]
        if widths:
            self._card_width = max(*widths, 0.98 * (self._card_width or 0.0))

    def _width(self, box: Rect) -> float:
        return self._card_width or 4.0 * box.h

    def _as_known(self, place: DetectedCard, piece_of: PieceOf) -> DetectedCard:
        """A half covered card may read as another rank. If the picture shows a part of a known card there, it is that
        one, or another just like it."""
        reach = (_ONE_SEAT if place.zone is Zone.OTHER else _FARTHEST) * self._width(place.box)
        near = sorted(
            (_distance(card.box, place.box), n, card)
            for n, card in enumerate(c for h in (*self._hands, *self._leftovers) for c in h.cards)
            if card.zone is place.zone and _distance(card.box, place.box) <= reach
        )
        if any(c.label == place.label and distance <= _room(c.box) for distance, _, c in near):
            return place
        for _, _, card in near:
            if card.label != place.label:
                for look in (card.look, card.latest):
                    piece = piece_of(look, place)
                    if piece is not None:
                        return replace(piece, label=card.label)
        return place

    def _explain(
        self, hands: Sequence[_Hand], cards: Sequence[DetectedCard], alike: Alike | None = None
    ) -> _Explained:
        """Finds the known cards in a picture."""
        arriving = [d for d in cards if self._is_arriving(d, cards)]
        out = _Explained(rest=[d for d in cards if not _is_in(d, arriving)], arriving=arriving)
        # A hand that lay there until now is more likely to have moved than one that has been away for a while is
        # to be back.
        for some in ([h for h in hands if not h.away], [h for h in hands if h.away]):
            some = [h for h in some if not self._is_replaced(h, out.seen)]
            for hand in some:
                self._find_in_place(hand, out, hands)
                self._find_beside_others(hand, out)
            # Two split hands may have the same ranks. What lies there is the one that is complete.
            for hand in sorted(some, key=lambda h: self._would_miss(h, out)):
                self._find_moved(hand, out, hands, alike)
            for hand in some:
                self._find_slid(hand, out, alike)
        for hand in hands:
            if not self._is_replaced(hand, out.seen):
                self._find_misread(hand, out)
        out.rest += arriving
        return out

    def _is_arriving(self, place: DetectedCard, cards: Sequence[DetectedCard]) -> bool:
        """Is it a card that is flying in, or one that has just landed and is pushed aside already, and not one that lies
        here or has moved over?

        It was read off this row a picture ago, or beside its hand, and nothing else of its rank that has gone from its
        place since was nearer.
        """
        alike = [c for c in self._cards(place.zone) if c.label == place.label]
        if any(c.hidden <= _FLOWN_OVER and _is_still(c.box, place.box) for c in alike):
            return False  # something has only flown over it
        known = [c.box for c in alike if not c.hidden]
        same = [d.box for d in cards if d.label == place.label]

        def nearest(places: Iterable[Rect]) -> float:
            gone = (box for box in places if not any(_is_still(box, there) for there in same))
            return min((_distance(box, place.box) for box in gone), default=math.inf)

        def has_come(reading: _Reading) -> bool:
            before = reading.latest.box
            off = abs(before.center[1] - place.box.center[1]) > _give(place.box)
            aside = reading.doubts is None and self._was_pushed_aside(reading, place)
            return aside or (off and _lies_ahead(reading, place.box))

        read = [r for r in self._readings if not r.missed and r.latest.label == place.label]
        come = nearest(r.latest.box for r in read if has_come(r))
        return come < nearest(known) and come <= _NEIGHBOURS * self._width(place.box)

    def _in_place(self, hand: _Hand, places: Sequence[DetectedCard]) -> dict[_Card, DetectedCard]:
        """Its cards that lie where they lay."""

        def reach(card: _Card) -> float:
            # Two cards of the same rank never lie so close that their ranks touch. In the middle between two places
            # it could be either card, though: a hand moves by half a step when it gets another one.
            spaces = [_distance(c.box, card.box) for c in hand.cards if c is not card]
            return max(3.0, min([_room(card.box), *(0.4 * space for space in spaces)]))

        # A buried card is not where it was last seen: what lies there is another one.
        pairs = sorted(
            (_distance(c.box, d.box), n, m)
            for n, c in enumerate(hand.cards)
            for m, d in enumerate(places)
            if d.label == c.label
            and d.zone is hand.zone
            and not c.buried
            and _distance(c.box, d.box) <= reach(c)
            and (_lies_alike(c, d) or _is_still(c.box, d.box))
            and not self._is_another_one(hand, c, d, places)
        )
        found: dict[_Card, DetectedCard] = {}
        for _, n, m in pairs:
            if hand.cards[n] not in found and not _is_in(places[m], found.values()):
                found[hand.cards[n]] = places[m]
        return found

    def _is_another_one(
        self, hand: _Hand, card: _Card, place: DetectedCard, places: Sequence[DetectedCard]
    ) -> bool:
        """Has an equal card come here, so that it is not this one that lies here?"""
        return self._is_the_last_one(hand, card, place, places) or self._has_followed_here(card, place)

    def _has_followed_here(self, card: _Card, place: DetectedCard) -> bool:
        """Was an equal card, which was lost from its place later than this one, followed from there to here?"""
        near = _NEIGHBOURS * self._width(place.box)
        return any(
            not r.missed
            and (r.latest.label, r.latest.zone) == (place.label, place.zone)
            and _distance(r.latest.box, place.box) <= near
            and self._comes_from_another(r, card)
            for r in self._readings
        )

    @staticmethod
    def _comes_from_another(reading: _Reading, card: _Card) -> bool:
        """Was it followed from the place of an equal card that was lost from sight later than this one?

        No card goes to another player. So one of mine that was covered just now is not the one that lies there.
        """
        other = reading.leaving
        return (
            other is not None
            and other is not card
            and (other.label, other.zone) == (reading.latest.label, reading.latest.zone)
            and other.hidden > 0
            and other.seen_at > card.seen_at + _AT_ONCE
        )

    def _is_the_last_one(
        self, hand: _Hand, card: _Card, place: DetectedCard, places: Sequence[DetectedCard]
    ) -> bool:
        """Has the last card of this hand come here, so that it is not this one that lies here?

        When a hand closes up, its last card slides to about where an equal one before it lay, and covers it.
        """
        last = hand.last
        if last is None or card is last or last.hidden or last.label != place.label:
            return False
        if not card.hidden and _is_still(card.box, place.box):
            return False
        same = [d for d in places if d.label == place.label]
        nearest = min(same, key=lambda d: _distance(last.box, d.box))
        return nearest is place and self._has_slid(last.box, place.box)

    def _in_their_place(
        self, hand: _Hand, hands: Iterable[_Hand], places: Sequence[DetectedCard]
    ) -> list[DetectedCard]:
        """What lies where the cards of other hands lay."""
        others = [h for h in hands if h is not hand and h.zone is hand.zone]
        found = [(h, self._in_place(h, places)) for h in others]
        return [d for h, cards in found if self._is_enough(h, cards) for d in cards.values()]

    def _is_enough(self, hand: _Hand, found: dict[_Card, DetectedCard]) -> bool:
        """One card where a whole hand was taken away is a new card."""
        return not hand.away or 2 * len(found) >= len(hand.cards)

    def _find_in_place(self, hand: _Hand, out: _Explained, hands: Sequence[_Hand]) -> None:
        found = self._in_place(hand, out.rest)
        if not self._is_enough(hand, found) and not self._dealer_is_through(out):
            return
        if len(found) == len(hand.cards):
            out.seen |= found
            _take(out.rest, found.values())
            return
        # In a narrow hand that moves a little, a card can come to lie where an equal one was. And while some
        # cards were covered, their hand may have moved. If that explains more of them, it is so. But what it takes
        # from another hand, which has gone nowhere, is not explained any better.
        theirs = self._in_their_place(hand, hands, out.rest)

        def explains(moved: dict[_Card, DetectedCard]) -> int:
            own = list(found.values())
            return sum(_is_in(d, own) or not _is_in(d, theirs) for d in moved.values())

        moved, shift = self._best_move(hand, hand.cards, out.rest, _SMALL_SHIFT)
        if explains(moved) > max(1, len(found)):
            found = moved
            out.shifted |= {c: shift for c in hand.cards if c not in moved}
        back = [c for c in found if c.gone]
        moved, _ = self._best_move(hand, [c for c in hand.cards if c.gone], out.rest)
        if back and explains(moved) > len(back):
            found = {c: d for c, d in found.items() if c not in back}
        out.seen |= found
        _take(out.rest, found.values())

    def _dealer_is_through(self, out: _Explained) -> bool:
        """Has the dealer drawn, and do all of his cards still lie there? Then nobody gets a new card."""
        cards = list(self._cards(Zone.DEALER))
        return len(cards) >= 2 and all(c in out.seen for c in cards)

    def _find_beside_others(self, hand: _Hand, out: _Explained) -> None:
        """A card that is not where it was last seen, but where it belongs, as seen from another one of its hand.

        While it was covered for a moment, a new card of its rank may have flown past and been taken for it. Or the
        hand was laid out anew, and only a part of it moved the same way.
        """
        moves = [
            _shift(hand.layout[c], out.seen[c].box) for c in hand.cards if c in hand.layout and c in out.seen
        ]
        for card in [c for c in hand.cards if c in hand.layout and c not in out.seen and not c.buried]:
            places = [_moved(hand.layout[card], move) for move in moves]
            found = [
                (min(_distance(place, d.box) for place in places), n)
                for n, d in enumerate(out.rest)
                if places and d.label == card.label and d.zone is hand.zone and _lies_alike(card, d)
            ]
            distance, n = min(found, default=(math.inf, -1))
            if distance <= _room(card.box):
                out.seen[card] = out.rest.pop(n)

    def _find_moved(self, hand: _Hand, out: _Explained, hands: Sequence[_Hand], alike: Alike | None) -> None:
        """A hand that was moved as a whole, to make room or closer together.

        At least two of its cards must turn up. A single one could just as well be a new card of that rank, so
        it is not judged before it has come to rest; see ``_lone_moves``. But when one of my split hands is over
        and was taken away, the other one takes its place, however far that is, and even if it has only one card.
        """
        missing = [c for c in hand.cards if c not in out.seen]
        if not missing:
            return
        theirs = self._in_their_place(hand, hands, out.rest)
        free = [d for d in out.rest if not _is_in(d, theirs)]
        if len(missing) < len(hand.cards):
            # By chance, some of its cards may lie where equal ones were. It has moved if that explains them all.
            places = {c: out.seen[c] for c in hand.cards if c in out.seen}
            seen = [*free, *places.values()]
            found, _ = self._best_move(hand, hand.cards, seen)
            if len(found) == len(hand.cards) and not self._leaves_one_behind(hand, found, seen):
                out.seen |= found
                out.rest += places.values()
                _take(out.rest, found.values())
                return
        found, shift = self._best_move(hand, missing, free)
        # A hand of which a card lies where it lay has gone nowhere.
        gone_from_its_place = len(missing) == len(hand.cards)
        mine = hand.zone is Zone.PLAYER and gone_from_its_place
        over = [h for h in hands if mine and h.zone is hand.zone and self._was_over(h, hand)]
        back = [h for h in over if self._is_back(h, hand, out, alike)]
        for other in back:
            there = self._in_place(other, out.rest)
            out.seen |= there
            _take(out.rest, there.values())
        if back:
            found, shift = self._best_move(hand, missing, [d for d in free if _is_in(d, out.rest)])
        takes_a_place = bool(over) and not back
        if takes_a_place and len(found) < len(hand.cards):
            whole, way = self._best_move(hand, hand.cards, out.rest, math.inf)
            if len(whole) == len(hand.cards):
                found, shift = whole, way
        # As it was read last: that is what lay there until now, whichever of two equal ranks it was.
        if takes_a_place and alike and any(alike(c.latest, d) is False for c, d in found.items()):
            return  # both hands were taken away, and this is the next deal
        if len(found) < (1 if takes_a_place else 2) or 2 * len(found) < len(missing):
            return
        if self._leaves_one_behind(hand, found, out.rest):
            return  # my pair was split; each of the two is judged by itself, when it has come to rest
        if gone_from_its_place:
            out.shifted |= {c: shift for c in missing if c not in found}
        out.seen |= found
        _take(out.rest, found.values())

    def _find_slid(self, hand: _Hand, out: _Explained, alike: Alike | None) -> None:
        """The last card of a hand, when it slides closer to the others to make room for the next one.

        It may be the only one that can still be read. A new card is laid down to the right of it, not to the left. So
        what lies in its row a little further left than a picture ago is this card, although it has not come to rest.
        Otherwise the next card might cover it before that, and nobody would know where the hand lies.
        """
        card = hand.last
        if card is None or card in out.seen or card.hidden or card.buried:
            return
        near = [
            d
            for d in out.rest
            if (d.label, d.zone) == (card.label, hand.zone)
            and _lies_alike(card, d)
            and self._has_slid(card.box, d.box)
            and not _is_another_suit(card, d, alike)
            and not self._was_on_its_way(d)
        ]
        if near:
            out.seen[card] = min(near, key=lambda d: _distance(card.box, d.box))
            _take(out.rest, [out.seen[card]])

    def _was_on_its_way(self, place: DetectedCard) -> bool:
        """Was something of this rank read near this place a picture ago, which does not belong to a known card?"""
        near = _NEIGHBOURS * self._width(place.box)
        return any(
            not r.missed
            and (r.latest.label, r.latest.zone) == (place.label, place.zone)
            and _distance(r.latest.box, place.box) <= near
            for r in self._readings
        )

    def _would_miss(self, hand: _Hand, out: _Explained) -> tuple[int, int]:
        """How many of its cards would still not be found if it has moved? If two hands are equal in that, the longer
        one comes first."""
        missing = [c for c in hand.cards if c not in out.seen]
        found = self._best_move(hand, missing, out.rest)[0] if missing else {}
        return len(missing) - len(found), -len(found)

    def _is_back(self, hand: _Hand, other: _Hand, out: _Explained, alike: Alike | None) -> bool:
        """Was it only covered, and is the other one covered now?

        What lies at its place might be the other one, which has moved there. That one may have got its second card on
        the way, but none after that, for I have to ask for it. But if cards of the dealer or of other players went
        together with either of the two, something lay over them.
        """
        found = self._in_place(hand, out.rest)
        there, others = len(found), len(other.cards)
        if there < others:
            return False
        if alike is not None:
            # Their suits may tell that what lies there is not the other one, or just like this one.
            looks = [{alike(c.latest, d) for d in found.values() if d.label == c.label} for c in other.cards]
            same = there == len(hand.cards) and all(alike(c.latest, d) for c, d in found.items())
            if {False} in looks or (same and not any(True in like for like in looks)):
                return True
        lost = [c for c in self._cards() if c not in out.seen]
        if any(c.with_others or self._is_lost_with(c, lost) for c in (*hand.cards, *other.cards)):
            return True
        if all(c.under for c in other.cards):
            return True
        return there > max(2, others) or (there == len(hand.cards) and others > 1)

    def _leaves_one_behind(
        self, hand: _Hand, found: dict[_Card, DetectedCard], seen: Sequence[DetectedCard]
    ) -> bool:
        """Would moving my pair like that leave one of their rank lying far off, where it was a picture ago, too?

        Then the pair was split: one of the two went there, and what lies beside the other one is the next card.
        """
        if len(hand.cards) != 2 or not hand.pair:
            return False
        far = _NEIGHBOURS * self._width(hand.cards[0].box)

        def has_lain_there(place: DetectedCard) -> bool:
            a_card = any(not c.hidden and _is_still(c.box, place.box) for c in hand.cards)
            return a_card or any(
                not r.missed and r.latest.label == place.label and _is_still(r.latest.box, place.box)
                for r in self._readings
            )

        return any(
            d.zone is hand.zone
            and any(LABEL_TO_VALUE[d.label] == c.read_value for c in hand.cards)
            and all(_distance(d.box, f.box) > far for f in found.values())
            and has_lain_there(d)
            for d in seen
        )

    def _best_move(
        self, hand: _Hand, cards: list[_Card], seen: list[DetectedCard], farthest: float = _FARTHEST
    ) -> tuple[dict[_Card, DetectedCard], tuple[float, float]]:
        """The shift with which most of these cards are found again, and where they are then."""
        places = [d for d in seen if d.zone is hand.zone]
        width = self._width(hand.cards[0].box)

        def in_reach(card: _Card, place: Rect) -> bool:
            if hand.zone is not Zone.OTHER:
                return _distance(card.box, place) <= farthest * width
            # Other players do not change seats. But the more cards a hand gets at once, the farther it moves.
            seat = min(farthest, _ONE_SEAT) * width
            return _distance(card.box, place) <= seat or (
                farthest >= _ONE_SEAT and self._is_same_row(hand, card.box, place, places)
            )

        moves = [
            (_moved_along(cards, c, d, places), _shift(c.box, d.box))
            for c in cards
            if not c.buried
            for d in places
            if d.label == c.label
            and _lies_alike(c, d)
            and in_reach(c, d.box)
            and not self._lay_there_with(d, c)
        ]

        def is_another(card: _Card, place: DetectedCard, found: Mapping[_Card, DetectedCard]) -> bool:
            lie = {c: d.box for c, d in found.items()}
            return self._is_beyond_its_cover(card, place.box, lie) or self._is_another_one(
                hand, card, place, places
            )

        moves = [
            ({c: d for c, d in found.items() if not is_another(c, d, found)}, shift) for found, shift in moves
        ]
        return max(moves, key=lambda m: (len(m[0]), -math.hypot(*m[1])), default=({}, (0.0, 0.0)))

    def _is_beyond_its_cover(self, card: _Card, place: Rect, lie: Mapping[_Card, Rect]) -> bool:
        """Does a later card of its hand, as they ``lie`` now, lie directly left of this place? It went under that one,
        so it does not come out on the right of it."""
        near = _NEIGHBOURS * self._width(place)
        return card.buried and any(
            c.counted_at > card.counted_at and _is_right_of(place, box) and _distance(place, box) <= near
            for c, box in lie.items()
        )

    def _lay_there_with(self, place: DetectedCard, card: _Card) -> bool:
        """Has something been read here while the card was still at its own place? Then that is not the card."""
        return any(
            not r.missed
            and card.seen_at - r.since > _AT_ONCE
            and r.latest.label == place.label
            and _is_still(r.latest.box, place.box)
            for r in self._readings
        )

    def _is_same_row(self, hand: _Hand, before: Rect, now: Rect, seen: Sequence[DetectedCard]) -> bool:
        """Do the cards that lie there now reach from the one place to the other without a gap? A hand never gets
        wider spaces than it had, and to the next seat there is a wider one."""
        if len(hand.cards) < 2:
            return False
        step = max(_space(c.box, _nearest(c, hand.cards).box) for c in hand.cards) + _tolerance(before)
        row, others = [now], [d.box for d in seen if d.box != now]
        while all(_space(before, place) > step for place in row):
            more = [box for box in others if any(_space(box, place) <= step for place in row)]
            if not more:
                return False
            row += more
            others = [box for box in others if box not in more]
        return True

    def _find_misread(self, hand: _Hand, out: _Explained) -> None:
        """Something else is read exactly where a known card must be."""
        for card in hand.cards:
            if (
                card in out.seen
                or card.buried
                or (card not in out.shifted and self._is_left_behind(hand, card))
            ):
                continue
            box = _moved(card.box, out.shifted.get(card, (0.0, 0.0)))
            near = [d for d in out.rest if d.zone is hand.zone and _distance(box, d.box) <= _room(box)]
            if card is hand.last and card.gone:
                # A new card is laid on the last one, a little further on. In a long hand that has moved closer
                # together for it, that is almost the same place.
                near = [d for d in near if d.box.x - box.x <= _tolerance(box)]
            if near:
                out.doubted[card] = min(near, key=lambda d: _distance(box, d.box))
                _take(out.rest, [out.doubted[card]])

    def _leave_out_parts(self, explained: _Explained, unchanged: Unchanged) -> None:
        """Forgets readings that belong to a card whose rank is covered.

        What is left of an 8 may look like a Q. And many court cards show their letter again in the middle. Where a
        banner covers the upper half of a card, what it leaves of the picture may look like any rank.
        """
        for card in [c for h in (*self._hands, *self._leftovers) for c in h.cards if c not in explained.seen]:

            def is_part(found: DetectedCard, card: _Card = card) -> bool:
                if _touch(found.box, card.box):
                    piece = found.box.w * found.box.h <= 0.85 * card.box.w * card.box.h
                    return piece and unchanged(card.latest, found.box)
                # Another card may lie on it by now, so what counts is how it looked at first.
                if found.label == card.label and unchanged(replace(card.look, box=card.box), found.box):
                    return True
                # As long as the card could be seen, nothing was read here, although the place looked the same.
                was_read = any(
                    r.since <= card.seen_at and _is_still(r.latest.box, found.box) for r in self._readings
                )
                return not was_read and unchanged(card.latest, found.box)

            _take(explained.rest, [d for d in explained.rest if is_part(d)])
            if card in explained.doubted and is_part(explained.doubted[card]):
                del explained.doubted[card]

    def _find_closed_up(self, explained: _Explained, alike: Alike | None) -> None:
        """One card has been taken from the table, and what is left of its hand lies elsewhere for that.

        Some tables take the cards away one by one when a round is over, and lay out anew what is left of a hand each
        time. A new deal takes the place of all cards at once. So where only a single card is gone since the last
        picture, and the others on its side of the table are the same ones in the same order, nothing is new.
        """
        new = [
            d
            for d in (*explained.rest, *explained.doubted.values())
            if not _is_in(d, explained.arriving)
            and not any(
                r.pictures > 1
                and not r.missed
                and r.latest.label == d.label
                and _is_still(r.latest.box, d.box)
                for r in self._readings
            )
        ]
        if len({d.zone for d in new}) != 1:
            return
        zone = new[0].zone
        # Now and then a card is not read in a single picture.
        cards = [c for h in (*self._hands, *self._leftovers) for c in h.cards if c.hidden <= 1]
        before = _in_rows([c for c in cards if c.zone is zone], key=lambda c: c.box)
        places = [d for c, d in explained.seen.items() if c.zone is zone] + new
        found = self._same_order(before, _in_rows(places, key=lambda d: d.box), alike)
        taken = [c for c in cards if c not in (found if c.zone is zone else explained.seen)]
        if not found or any(sum(c.hidden == pictures for c in taken) > 1 for pictures in (0, 1)):
            return
        for pair in (h.pair for h in self._hands if h.pair and len(h.cards) == 2):
            if any(c in taken for c in pair) and not self._gets_no_more(self._hand_of(pair[0])):
                return  # it may be about to be split
        explained.seen = {c: d for c, d in explained.seen.items() if c.zone is not zone} | found
        explained.rest += [d for c, d in explained.doubted.items() if c in found]
        explained.doubted = {
            c: d for c, d in explained.doubted.items() if c not in found and not _is_in(d, found.values())
        }
        explained.rest = [d for d in explained.rest if not _is_in(d, found.values())]

    def _same_order(
        self, cards: Sequence[_Card], places: Sequence[DetectedCard], alike: Alike | None
    ) -> dict[_Card, DetectedCard]:
        """Which of the cards lie where, if all the places are taken by these cards, in this order."""
        best, found = (math.inf, math.inf), {}
        if not len(places) < len(cards) <= len(places) + 2:
            return {}
        for some in combinations(cards, len(places)):
            there = list(zip(some, places, strict=True))
            if any(
                c.label != d.label or not _lies_alike(c, d) or _is_another_suit(c, d, alike) for c, d in there
            ):
                continue
            shifts = [_shift(c.box, d.box) for c, d in there]
            ways: list[tuple[float, float]] = []
            for shift, (card, _) in zip(shifts, there, strict=True):
                if not any(math.dist(shift, way) <= _tolerance(card.box) for way in ways):
                    ways.append(shift)
            # Only a whole hand of mine moves far: when the one beside it is gone, it takes the middle.
            far = len(places) > 1 and len(ways) == 1 and cards[0].zone is Zone.PLAYER
            reach = (_FARTHEST if far else _NEIGHBOURS) * self._width(cards[0].box)
            way = (len(ways), sum(math.hypot(*shift) for shift in shifts))
            if way < best and all(math.hypot(*shift) <= reach for shift in shifts):
                best, found = way, dict(there)
        return found

    def _follow(
        self, explained: _Explained, t: float, still_there: StillThere | None = None
    ) -> list[TableEvent]:
        """Notes where the known cards are now."""
        events: list[TableEvent] = []
        for hand in [*self._hands, *self._leftovers]:
            before = {c: c.box for c in hand.cards if not c.gone}
            for card in hand.cards:
                found = explained.seen.get(card)
                if found is not None:
                    self._found(card, found, t)
                    if card.unsure and not card.odd and card.clear >= self._confirm:
                        card.unsure = False
                        events.append(CardRelabelled(card.id, card.label, card.confidence))
                    continue
                if not card.hidden:
                    self._remember_place(card, before, explained.seen)
                card.hidden += 1
                card.clear = card.still = card.shown = 0
        for card, shift in explained.shifted.items():
            if not self._lies_still(card, still_there):
                card.latest = replace(card.latest, box=_moved(card.box, shift))
        for hand in [*self._hands, *self._leftovers]:
            self._carry_along(hand, still_there)
            if all(c.still >= 2 for c in hand.cards):
                hand.layout = {c: c.box for c in hand.cards}
        self._leftovers = [h for h in self._leftovers if any(c.hidden < self._confirm for c in h.cards)]
        lost = [c for c in self._cards() if c.hidden]
        for card in lost:
            card.with_others |= self._is_lost_with(card, lost)
        return events

    @staticmethod
    def _is_lost_with(card: _Card, lost: Iterable[_Card]) -> bool:
        """Have some of these, which are somebody else's, been lost from sight at the same time?"""
        return any(c.zone is not card.zone and abs(c.seen_at - card.seen_at) <= _TOGETHER for c in lost)

    def _remember_place(self, card: _Card, places: dict[_Card, Rect], seen: Container[_Card]) -> None:
        """For a card that is hidden from now on."""
        others = [c for c in places if c is not card]
        others = [c for c in others if c in seen] or others
        card.neighbour = min(others, key=lambda c: _distance(places[c], card.box), default=None)
        if card.neighbour is not None:
            card.offset = _shift(places[card.neighbour], card.box)

    def _lies_still(self, card: _Card, still_there: StillThere | None) -> bool:
        """Can a part of this hidden card still be seen at its place? Not if another card lies there now."""
        if still_there is None or self._is_taken(card) is not False:
            return False
        others = [c for c in self._cards() if c is not card and not c.hidden]
        return not any(_distance(c.box, card.box) <= _room(card.box) for c in others) and still_there(
            card.latest
        )

    def _carry_along(self, hand: _Hand, still_there: StillThere | None) -> None:
        """A hidden card moves with the card next to it, unless they are a pair that may be split, or a part of it
        can still be seen where it was.

        That one may be hidden, too, and go with a third one.
        """
        known = [c for c in hand.cards if not c.hidden]
        for card in hand.cards:
            card.adrift = card not in known
        for mate in known:  # which gets longer on the way
            for card in hand.cards:
                split = card in hand.pair and mate in hand.pair
                if card in known or card.neighbour is not mate or split:
                    continue
                x, y = mate.box.center
                box = Rect(0, 0, card.box.w, card.box.h)
                place = _moved(box, (x + card.offset[0] - box.center[0], y + card.offset[1] - box.center[1]))
                if place != card.box and self._lies_still(card, still_there):
                    card.offset = _shift(mate.box, card.box)
                else:
                    card.latest = replace(card.latest, box=place)
                card.adrift = False
                known.append(card)

    def _carried_along(
        self, moves: Iterable[_Card], new: list[_Reading], still_there: StillThere | None
    ) -> list[_Reading]:
        """The cards that are under one that has moved came with it. Returns the readings that are not one of them.

        Half covered, such a card may read as another one, but not of another value that counts.
        """
        hands = {id(hand): hand for hand in map(self._hand_of, moves)}.values()
        for hand in hands:
            self._carry_along(hand, still_there)
        under = [c for hand in hands for c in hand.cards if c.hidden]
        return [
            r
            for r in new
            if not any(
                c.zone is r.latest.zone
                and c.read_value == LABEL_TO_VALUE[self._best(r)[0]]
                and _distance(c.box, r.latest.box) <= _room(c.box)
                for c in under
            )
        ]

    def _found(self, card: _Card, place: DetectedCard, t: float) -> None:
        if card.hidden >= self._confirm:
            card.there_since = t
        card.shown += 1
        if _is_still(card.box, place.box):
            card.still += 1
        else:
            card.still, card.moved_at = 0, t
        card.clear = card.clear + 1 if place.confidence >= self._ask_below else 0
        card.confidence = max(card.confidence, place.confidence)
        card.measure()  # as it was read so far, before that gives way to this reading
        card.before.append(card.latest)
        card.add(place)
        card.latest, card.hidden, card.seen_at = place, 0, t
        card.buried = card.with_others = False

    # .. readings ..

    def _read(
        self, cards: list[DetectedCard], t: float, still_there: StillThere | None, alike: Alike | None
    ) -> None:
        """Adds what is not explained to the readings at the same places."""
        for reading in self._readings:
            near = [c for c in cards if _is_still(reading.first.box, c.box)]
            if near:
                card = min(near, key=lambda c: _distance(reading.first.box, c.box))
                if card.label != reading.latest.label:
                    self._remember_glimpse(reading)  # another card may have come to lie on it
                reading.add(card, t, self._confirm)
                reading.until = t
                _take(cards, [card])
            else:
                reading.missed += 1
        out_of_nowhere = []
        for card, before in zip(cards, self._read_before(cards), strict=True):
            if before is not None and self._was_pushed_aside(before, card):
                before.go_on_at(card, t, self._confirm)
                continue
            # Another one that was here a moment ago has made room, too. It has to come to rest again, but it does not
            # lose its turn.
            reading = _Reading.of(card, t, self._confirm, before.appeared if before else None)
            if before is None:
                out_of_nowhere.append(reading)
            else:
                reading.start, reading.number, reading.leaving = before.start, before.number, before.leaving
                if before.pictures == 1 and before.lately.total.get(card.label, 0.0) >= self._ask_below:
                    reading.flown = before.flown + 1
            self._readings.append(reading)
        # Where a card has gone on from, what is read next is another one.
        for reading in self._readings:
            if reading.missed > 1 and not reading.followed:
                self._remember_glimpse(reading)
        self._readings = [r for r in self._readings if r.missed <= 1 and not r.followed]
        self._hand_on_flights(out_of_nowhere, t)
        self._follow_off_the_table(out_of_nowhere, t, still_there, alike)

    def _remember_glimpse(self, lost: _Reading) -> None:
        """This cannot be read there any more, and it has not been counted."""
        known = (
            r.latest.label == lost.latest.label
            and _is_still(r.latest.box, lost.latest.box)
            and lost.until - r.until <= _HITCH
            for r in self._glimpsed
        )
        glimpse = replace(lost, earlier=_Pictures())  # what it was before that is another one
        if self._best(glimpse)[1] >= self._ask_below and not any(known):
            self._glimpsed = [*self._glimpsed, glimpse][-_GLIMPSES:]

    def _was_pushed_aside(self, before: _Reading, now: DetectedCard) -> bool:
        """Did a card lie still beside the others of its hand, until that made room for the next one?

        One that only stops on its way goes on further than that, and not along a hand.
        """
        lay = before.latest.box
        beside = _NEIGHBOURS * self._width(lay)
        return self._has_slid(lay, now.box) and any(
            abs(c.box.y - lay.y) <= _room(lay) and 0 < lay.x - c.box.x <= beside
            for c in self._cards(now.zone)
        )

    def _has_slid(self, before: Rect, now: Rect) -> bool:
        """Has a card gone a short way to the left in its row, as one does whose hand makes room for the next one?"""
        left, down = before.x - now.x, now.y - before.y
        return 0 < left <= _SLIDE * self._width(before) and abs(down) <= _give(before)

    def _hand_on_flights(self, turned_up: list[_Reading], t: float) -> None:
        """A card that has flown in lies on top. If an equal one is read on top of it a moment later, out of nowhere,
        that one is the card that flew in. The flight had been followed to what is left to see of the covered card,
        because it was nearer, or because the card itself was not read just then.
        """
        for reading in turned_up:
            top = reading.latest
            beneath = [
                r
                for r in self._readings
                if r.flown
                and not r.missed
                and t - r.since <= _HITCH
                and (r.latest.label, r.latest.zone) == (top.label, top.zone)
                and self._lies_on(top.box, r.latest.box)
            ]
            if beneath:
                under = min(beneath, key=lambda r: _distance(r.latest.box, top.box))
                reading.flown, reading.start, reading.appeared = under.flown, under.start, under.appeared
                under.flown, under.start, under.appeared = 0, under.first.box, under.since

    def _follow_off_the_table(
        self, turned_up: list[_Reading], t: float, still_there: StillThere | None, alike: Alike | None
    ) -> None:
        """Notes which of the counted cards may be on its way where something turns up: one of this rank, and not surely
        of another suit, that was lost from sight a moment ago, or lay under something until then, such as a message. On
        the way off the table, cards pass through the places of others and lie closer and closer together, so one may
        also read as something else near the place where it was read a picture ago.
        """
        turned_up = [*turned_up, *self._mixed_up_on_their_way(alike)]
        for reading in turned_up:
            reading.leaving = None
        followed = {r.leaving for r in self._readings if r.leaving is not None and not r.missed}
        hands = (*self._hands, *self._leftovers, *self._last_round)
        lost = [
            card
            for card in dict.fromkeys(c for h in hands for c in h.cards)
            if card.hidden
            and not card.under
            and t - max(card.seen_at, card.there_at, card.left_at) <= _TOGETHER
        ]

        def fits(card: _Card, reading: _Reading) -> bool:
            return card.label == reading.latest.label and not _is_another_suit(card, reading.latest, alike)

        gone = [c for c in lost if self._has_left_with_its_hand(c, still_there)]
        for cards in (gone, lost):
            free = [c for c in cards if c not in followed]
            unknown = [r for r in turned_up if r.leaving is None]
            for n, m in _pairs(free, unknown, fits).items():
                unknown[n].leaving = free[m]
                followed.add(free[m])
        near = [
            (_distance(before.latest.box, reading.latest.box), n, before.leaving)
            for n, reading in enumerate(turned_up)
            for before in self._readings
            if before.leaving is not None and before.missed
        ]
        for distance, n, card in sorted(near, key=lambda pair: pair[:2]):
            reading = turned_up[n]
            close = distance <= _NEIGHBOURS * self._width(reading.latest.box)
            if close and reading.leaving is None and card not in followed:
                reading.leaving = card
                followed.add(card)
        for card in followed:
            card.left_at = t

    def _mixed_up_on_their_way(self, alike: Alike | None) -> list[_Reading]:
        """What was taken for a counted card on its way, and turns out to have another suit, now that it shows more of
        itself."""
        return [
            r
            for r in self._readings
            if r.leaving is not None
            and not r.missed
            and r.leaving.label == r.latest.label
            and _is_another_suit(r.leaving, r.latest, alike)
        ]

    def _are_all_leaving(
        self, readings: Sequence[_Reading], t: float, still_there: StillThere | None, alike: Alike | None
    ) -> bool:
        """Is everything here on its way off the table?

        One of them may read as another card there. What shows of a 6 and of a queen in a closely packed hand looks like
        a 10, and so does a 5 on its side. But the next round is dealt to where hands lay before.
        """
        leaving = [r for r in readings if self._is_leaving(r, t, still_there, alike)]
        hands = (*self._hands, *self._leftovers, *self._last_round)
        places = [c.box for hand in hands for c in hand.cards]

        def lies_at_one(box: Rect) -> bool:
            shifts = (_shift(box, place) for place in places)
            return any(
                abs(dy) <= _room(box) and abs(dx) <= _NEIGHBOURS * self._width(box) for dx, dy in shifts
            )

        off = [r for r in leaving if not lies_at_one(r.latest.box)]
        return len(off) >= _MANY * (len(readings) - len(leaving))

    def _is_leaving(
        self, reading: _Reading, t: float, still_there: StillThere | None, alike: Alike | None
    ) -> bool:
        """Is this a counted card on its way off the table, which has only come to a stop there for a moment?

        Cards leave the table by whole hands, so neither this one nor any of the others has stayed where it was. What
        is still there after a while is something else, and so is what lies on a hand that has stayed. And no card that
        leaves comes back to its row.
        """
        card, place = reading.leaving, reading.latest
        if card is None or t - reading.since >= _STUTTER or self._has_flown_into_the_row(reading, card):
            return False
        if card.label == place.label and _is_another_suit(card, place, alike):
            return False
        if any(not c.hidden and self._lies_on(place.box, c.box) for c in self._cards(place.zone)):
            return False
        return self._has_left_with_its_hand(card, still_there)

    def _has_left_with_its_hand(self, card: _Card, still_there: StillThere | None) -> bool:
        """Has no card of its hand stayed where it was when this one was seen last?"""
        hands = (*self._hands, *self._last_round, *self._leftovers)
        hand = next((h.cards for h in hands if any(c is card for c in h.cards)), [])

        def has_stayed(other: _Card) -> bool:
            if not other.hidden:
                return other.moved_at < card.seen_at
            # What flies over the place of a card that had gone before does not hide it.
            under = other.under and other.bare_at < other.seen_at
            return under or (still_there is not None and still_there(other.latest))

        return bool(hand) and not any(has_stayed(c) for c in hand)

    def _lies_on(self, upper: Rect, lower: Rect) -> bool:
        """Cards are laid on each other from the left to the right."""
        return abs(upper.y - lower.y) <= _room(lower) and 0 < upper.x - lower.x < self._width(lower)

    def _read_before(self, cards: list[DetectedCard]) -> list[_Reading | None]:
        """For each card, the reading of it from the last picture, which was somewhere else, or None.

        The nearest go together first, so that what a flying card leaves behind goes with it and not with an equal
        one that turns up further off.
        """
        left = [r for r in self._readings if r.missed]
        pairs = sorted(
            (_distance(reading.latest.box, card.box), n, m)
            for n, card in enumerate(cards)
            for m, reading in enumerate(left)
            if (reading.latest.label, reading.latest.zone) == (card.label, card.zone)
        )
        before: list[_Reading | None] = [None] * len(cards)
        for distance, n, m in pairs:
            near = distance <= _NEIGHBOURS * self._width(cards[n].box)
            if near and before[n] is None and not left[m].followed:
                before[n], left[m].followed = left[m], True
        return before

    def _in_turn(self, new: list[_Reading]) -> list[_Reading]:
        """In the order of dealing. Cards that came from one picture to the next are put into the order that is usual
        at the table: my first one, the dealer's first one, all of mine, and only then the others of the dealer.
        """
        count = {zone: sum(1 for _ in self._cards(zone)) for zone in Zone}
        turns = {}
        for reading in sorted(new, key=lambda r: (r.appeared, r.latest.box.x)):
            zone = reading.latest.zone
            first, dealers = not count[zone], zone is Zone.DEALER
            count[zone] += 1
            turns[reading] = (reading.appeared, (0 if first else 2) + dealers, reading.latest.box.x)
        return sorted(new, key=lambda r: turns[r])

    def _new_after_all(self, new: list[_Reading]) -> list[_Reading]:
        """The cards of other players that seemed to be old ones until now, when another one is dealt beside them.

        An old hand gets no more cards. So where the cards that lay beside the old one have gone, this is a new hand,
        and its first card has the same rank as the one that lay there.
        """
        old = [c for h in self._leftovers for c in h.cards]
        found = []
        for hand in list(self._leftovers):
            for card in [c for c in hand.cards if not c.hidden]:
                beside = [
                    r for r in new if r.latest.zone is card.zone and self._lies_on(r.latest.box, card.box)
                ]
                mates = next((h.cards for h in self._last_round if card in h.cards), [])
                lost = len(mates) > 1 and _nearest(card, mates).hidden
                if beside and lost and not any(self._lies_beside(card, c) for c in old if not c.hidden):
                    found.append(_Reading.of(card.latest, min(r.appeared for r in beside), self._confirm))
                    hand.cards.remove(card)
        self._leftovers = [h for h in self._leftovers if h.cards]
        self._readings += found
        return found

    def _lies_beside(self, card: _Card, other: _Card) -> bool:
        return self._lies_on(card.box, other.box) or self._lies_on(other.box, card.box)

    def _has_closed_up_for(self, reading: _Reading, card: _Card, picture: Sequence[DetectedCard]) -> bool:
        """Is what is read at the place of a card that cannot be seen the next one of its hand, which was not seen to
        fly in?"""
        place = reading.latest
        if self._has_flown_in(reading, card):
            return False
        if self._lies_under_another(place, picture):
            return False  # it is what is left to see of the card
        if card not in self._cards():
            return False  # one of the last round, whose hands get no more cards
        # A fan that has no room left puts the next card where the last one lay, which takes at least three cards. That
        # one gives way, from one picture to the next. And to make room, the others move over or go out of sight: in a
        # hand that has not stirred, nothing was dealt.
        hand = self._hand_of(card)
        if (last := hand.last) is None or not last.hidden:
            return False
        if card is not last:
            # The hand may have moved, so that the next one lies where the last but one was. That one was out of sight
            # while the last one could still be read.
            if card.hidden <= last.hidden or _distance(last.box, place.box) > _room(place.box):
                return False
            card = last
        others = [c for c in hand.cards if c is not card]
        at_once = card.hidden <= reading.pictures + 1
        # What is read there had no part in what the hand does later: that is for yet another card.
        soon = [c for c in others if abs(c.moved_at - reading.since) <= _MAKING_ROOM]
        soon += [c for c in others if c.hidden and c.seen_at - reading.since <= _MAKING_ROOM]
        # Or they lie so close together that only the last one could be read since it came. Then they cannot tell.
        buried = all(c.seen_at <= card.counted_at for c in others)
        if len(others) < 2 or not (at_once and (soon or buried)):
            return False
        # It lies further right than a card that lies still may seem to move.
        if place.box.x - card.box.x > _give(card.box):
            return True
        # Or it is surely not the same. But a card can also be misread for a moment after it has landed, and its hand may
        # move in that time. So the hand must lie so much closer together now that the card beside it is covered, too: the
        # nearest one of those that could still be read.
        beside = _nearest(card, [c for c in others if c.hidden <= reading.pictures + 1])
        covered = beside in soon and beside.hidden > 0 and not any(c.under for c in others)
        return (buried or covered) and self._are_both_sure(card, reading)

    def _are_both_sure(self, card: _Card, reading: _Reading) -> bool:
        """Was it read for certain, and is something else read there now as certainly? No card changes its rank."""
        label, chance = self._best(reading)
        sure = min(card.confidence, chance) >= _SURELY and reading.lately.n >= self._confirm
        return sure and label != card.label

    def _lies_under_another(self, place: DetectedCard, picture: Sequence[DetectedCard]) -> bool:
        """Does a card lie over this one?"""
        # One that was not found just this once lies there all the same.
        missed = [c.latest for c in self._cards() if c.hidden == 1]
        missed += [r.latest for r in self._readings if r.missed == 1]
        return any(d.zone is place.zone and self._lies_on(d.box, place.box) for d in (*picture, *missed))

    @staticmethod
    def _has_flown_in(reading: _Reading, card: _Card) -> bool:
        """Has it come from off the row in which the card lies? A card that lies there does not leave it."""
        if not reading.flown or reading.start is None:
            return False
        return abs(reading.start.center[1] - card.box.center[1]) > _room(card.box)

    def _has_flown_into_the_row(self, reading: _Reading, card: _Card) -> bool:
        """Has it come from off the row in which the card lies, to a place in that row? A card that only moves over in
        its row does not leave it on the way."""
        level = abs(reading.latest.box.center[1] - card.box.center[1]) <= _room(card.box)
        return level and self._has_flown_in(reading, card)

    def _has_slid_from(self, reading: _Reading, card: _Card) -> bool:
        """Was it seen on its way from where the card lay? It set off in the same row, a short way from there."""
        if not reading.flown or reading.start is None:
            return False
        level = abs(reading.start.center[1] - card.box.center[1]) <= _room(card.box)
        return level and _distance(card.box, reading.start) <= _SMALL_SHIFT * self._width(card.box)

    def _is_ready(self, reading: _Reading) -> bool:
        if reading.missed:
            return False
        sure = self._best(reading)[1] >= self._ask_below
        # What was clear while the card slid to its place counts, too. At a quick table it may be taken away soon.
        rest, lain = self._confirm, reading.until - reading.since
        if lain >= _REST_TIME:
            least = min(_AT_REST, self._confirm)
            rest = least if lain >= _LONG_REST else max(least, self._confirm - reading.flown)
        if sure and reading.lately.n >= rest:
            return True
        # Give an unclear one some more time. Perhaps something is just passing by.
        return reading.pictures >= 3 * self._confirm

    def _is_other(self, reading: _Reading, label: str) -> bool:
        """Whatever the card is, is it surely not that one?"""
        return dict(reading.chances(self._confirm)).get(label, 0.0) < 1 - self._ask_below

    def _best(self, reading: _Reading) -> tuple[str, float]:
        """What the card is, and how sure that is."""
        label, chance = reading.chances(self._confirm)[0]
        return label, min(1.0, chance)

    def _reads_like(self, reading: _Reading, card: _Card) -> bool:
        """The same rank on the same side of the table. What it reads as in the latest picture may be a slip.

        A table that runs out of room may stand up a card that was dealt on its side. An upright card never lies
        down.
        """
        same = reading.latest.zone is card.zone and (card.latest.turned or not reading.latest.turned)
        return same and self._best(reading)[0] == card.label

    def _second_thoughts(self, card: _Card, reading: _Reading, t: float) -> list[TableEvent]:
        """A counted card reads as something else now.

        If it has landed under the mouse pointer, it may take a while until that is clear. So what counts is how it
        looks now.
        """
        label = reading.latest.label
        confidence = sum(reading.newest) / _NEWEST
        halfway = card.confidence + 0.5 * (1 - card.confidence)
        if t - reading.since < _SECOND_THOUGHTS or confidence < halfway:
            return []
        others = [c for c in self._cards() if c is not card]
        if sum(c.gone and c.under for c in others) > sum(not c.gone for c in others):
            return []  # Something lies over the others, so this one may be of the next round already.
        self._readings.remove(reading)
        card.label, card.confidence, card.unsure = label, confidence, False
        card.start_afresh(reading.latest)
        self._found(card, reading.latest, t)
        # If it is known what the card is, only its looks have changed.
        return [] if card.truth is not None else [CardRelabelled(card.id, card.label, card.confidence)]

    # .. single cards that moved ..

    def _lone_moves(
        self, readings: list[_Reading], still_there: StillThere | None, alike: Alike | None
    ) -> tuple[dict[_Card, _Reading], list[_Reading]]:
        """Known cards that are gone from their places and lie somewhere else now.

        Also returns the readings of which that is not clear yet. They have to wait.
        """
        pairs = []
        cards = [
            c
            for h in self._hands
            for c in (self._left_last(h) if self._is_replaced(h) or self._was_bust(h) else h.cards)
            if c.gone
        ]
        for n, card in enumerate(cards):
            taken = self._is_taken(card)
            lie = {c: c.box for c in self._hand_of(card).cards if not c.hidden}
            for m, reading in enumerate(readings):
                # What lay elsewhere while the card was still at its place is not the card that has moved there. Nor is
                # what has another suit, or has flown in, or comes from where an equal one lay.
                if (
                    self._reads_like(reading, card)
                    and card.seen_at - reading.since <= _AT_ONCE
                    and not self._is_new_one(card, reading.latest, alike)
                    and not self._has_flown_into_the_row(reading, card)
                    and not self._comes_from_another(reading, card)
                    and not self._is_beyond_its_cover(card, reading.latest.box, lie)
                ):
                    # Where another card lies now, what can still be seen belongs to that one.
                    moved = self._has_moved(card, reading, still_there if taken is False else None)
                    if moved and (taken is None or self._is_nearer(card, reading)):
                        moved = None
                    if self._has_closed_the_gap(card, reading.latest.box):
                        moved = True
                    if moved is not False:
                        turns = not _lies_alike(card, reading.latest)
                        pairs.append((moved is None, turns, _distance(card.box, reading.latest.box), n, m))
        moves: dict[_Card, _Reading] = {}
        unclear: list[_Reading] = []
        for doubt, _, _, n, m in sorted(pairs):
            if cards[n] not in moves and readings[m] not in moves.values():
                if doubt:
                    unclear.append(readings[m])
                else:
                    moves[cards[n]] = readings[m]
        for hand in self._hands:
            moves |= self._laid_out_anew(hand, [r for r in readings if r not in moves.values()], moves)
        return moves, [r for r in unclear if r not in moves.values()]

    def _is_new_one(self, card: _Card, place: DetectedCard, alike: Alike | None) -> bool:
        """Is the card at this place surely another one of the same rank?"""
        like = {c: c.latest for c in self._cards(card.zone) if c.label == card.label and not c.hidden}
        return card in self._surely_others({**like, card: place}, alike)

    def _surely_others(self, there: Mapping[_Card, DetectedCard], alike: Alike | None) -> list[_Card]:
        """See ``_strangers``. For cards of this round."""
        return _strangers(there, self._cards(), alike, [r.latest for r in self._readings if not r.missed])

    @staticmethod
    def _was_over(hand: _Hand, other: _Hand) -> bool:
        """Had the first hand already been taken off the table when the other one was last seen?"""
        since = min(c.hidden for c in other.cards)
        return hand.away and all(c.hidden >= since + 2 for c in hand.cards)

    def _is_replaced(self, hand: _Hand, seen: dict[_Card, DetectedCard] | None = None) -> bool:
        """Was the hand taken off the table, and does another one lie at its place now?

        In the picture that is being explained, the others are where ``seen`` says.
        """
        others = [c for h in self._hands if h is not hand and h.zone is hand.zone for c in h.cards]
        places = (
            [c.box for c in others if not c.hidden]
            if seen is None
            else [seen[c].box for c in others if c in seen]
        )
        return hand.away and any(
            _distance(c.box, place) <= _room(place) for c in hand.cards for place in places
        )

    def _was_bust(self, hand: _Hand) -> bool:
        """Was it taken off the table because it was over 21, while another one of mine is still played?

        If cards of the dealer or of other players went together with it, something lay over them.
        """
        total, _ = hand_total([c.value for c in hand.cards])
        others = [h for h in self._my_hands() if h is not hand]
        taken = hand.zone is Zone.PLAYER and hand.away and not any(c.with_others for c in hand.cards)
        return taken and total > 21 and any(not h.away for h in others)

    @staticmethod
    def _left_last(hand: _Hand) -> list[_Card]:
        """The one card of a hand that was still to be seen well after all the others, or was only counted when they
        were out of sight, as the last one of a tight fan is. A hand that is taken off the table goes all at once, so
        this one may only have moved."""
        last, *others = sorted(hand.cards, key=lambda c: c.seen_at, reverse=True)
        apart = bool(others) and (
            last.seen_at - others[0].seen_at >= _NOT_AT_ONCE or last.counted_at > others[0].seen_at
        )
        return [last] if apart else []

    def _is_nearer(self, card: _Card, reading: _Reading) -> bool:
        """Does another one of its rank lie nearer to where the card was, but has not yet come to rest?"""
        far = _distance(card.box, reading.latest.box)
        others = [r for r in self._readings if not (r.missed or self._is_ready(r))]
        return any(self._reads_like(r, card) and _distance(card.box, r.latest.box) < far for r in others)

    def _is_taken(self, card: _Card) -> bool | None:
        """Does a card of another rank lie where this one was? None: it seems so, but it has to be seen again."""

        def here(other: DetectedCard) -> bool:
            other_card = other.zone is card.zone and other.label != card.label
            return other_card and _distance(other.box, card.box) <= _room(card.box)

        if any(here(c.latest) for c in self._cards() if not c.hidden):
            return True
        there = [r for r in self._readings if here(r.latest)]
        sure = any(r.pictures >= self._confirm and self._is_other(r, card.label) for r in there)
        return True if sure else None if there else False

    def _laid_out_anew(
        self, hand: _Hand, readings: list[_Reading], moves: dict[_Card, _Reading]
    ) -> dict[_Card, _Reading]:
        """All cards that are missing from a hand are found again at the same time, only in other places.

        That happens when a pair is split, and when a long hand gets another shape, such as two rows of four
        instead of three. A single card can only have moved if the others show that there is another shape.
        """
        width = self._width(hand.cards[0].box)
        missing, reach = [c for c in hand.pair if c.gone and c not in moves], math.inf
        others: list[Rect] = []
        if len(missing) < 2 and not hand.away:
            missing = [c for c in hand.cards if c.gone and c not in moves]
            others = [c.box for c in hand.cards if not c.gone]
            reach = _FARTHEST * width
        if len(missing) < 2:
            if not missing or not (self._has_new_shape(hand) or self._is_place_given_away(hand, missing[0])):
                return {}
            reach = 0.0

        def in_reach(card: _Card, place: Rect) -> bool:
            # From one end of a row to the other it is far, but there it lies next to another card of its hand.
            beside = any(_distance(box, place) <= _NEIGHBOURS * width for box in others)
            return beside or _distance(card.box, place) <= reach

        found: dict[_Card, _Reading] = {}
        for card in missing:
            near = [
                r
                for r in readings
                if r not in found.values() and self._reads_like(r, card) and in_reach(card, r.latest.box)
            ]
            if not near:
                return {}
            found[card] = min(
                near, key=lambda r: (not _lies_alike(card, r.latest), _distance(card.box, r.latest.box))
            )
        return found

    def _has_new_shape(self, hand: _Hand) -> bool:
        """Does one card lie in another direction from another than before? Cards that only move closer together
        do not."""
        seen = [c for c in hand.cards if c in hand.layout and not c.hidden]
        for one, other in combinations(seen, 2):
            before, now = _shift(hand.layout[one], hand.layout[other]), _shift(one.box, other.box)
            along = before[0] * now[0] + before[1] * now[1]
            if along < _SAME_WAY * math.hypot(*before) * math.hypot(*now):
                return True
        return False

    def _is_place_given_away(self, hand: _Hand, card: _Card) -> bool:
        """Does another card lie now where this one belongs, as seen from the one next to it?"""
        seen = [c for c in hand.cards if c in hand.layout and not c.hidden]
        if card not in hand.layout or not seen:
            return False
        mate = min(seen, key=lambda c: _distance(hand.layout[c], hand.layout[card]))
        home = _moved(hand.layout[card], _shift(hand.layout[mate], mate.box))
        return any(not c.hidden and _distance(c.box, home) <= _room(home) for c in hand.cards)

    def _has_moved(self, card: _Card, reading: _Reading, still_there: StillThere | None) -> bool | None:
        """Did the card move there, or is it covered and that is a new card of the same rank? None: unclear."""
        place, width = reading.latest.box, self._width(card.box)
        far = _distance(card.box, place)
        hand = self._hand_of(card)
        if self._has_slid_from(reading, card) and far > _distance(card.box, reading.start):
            return True  # whatever can be seen at its old place is another one
        if still_there is not None and still_there(card.latest):
            # A third card would lie next to my pair. So the pair was split, and the next card is already there.
            split = len(hand.cards) == 2 and card in hand.pair and not all(c.gone for c in hand.cards)
            return split and all(_distance(c.box, place) > _NEIGHBOURS * width for c in hand.cards)
        if far <= card.box.h or self._is_what_is_left(card, reading):
            return True
        near = far <= _SMALL_SHIFT * width
        # A hand grows to the right or downwards. When it is centred again, its cards move the other way.
        dx, dy = _shift(card.box, place)
        backwards = dx < -_room(card.box) or (abs(dx) <= _room(card.box) and dy < 0)
        patient = reading.pictures < _PATIENCE * self._confirm

        if hand.zone is Zone.OTHER:
            # Other players do not change seats. Their hands may be mixed up here, so the rest of the hand says
            # nothing. A larger hand moves a short way only, unless the card was seen sliding off from its place. And
            # one that is buried has not come to its place yet when it was last seen.
            short = len(hand.cards) > 2 and not card.buried and not self._has_slid_from(reading, card)
            return far <= (_SMALL_SHIFT if short else _ONE_SEAT) * width
        # The cards that came later, and only just now, say nothing about its place. It may make room for them.
        before = card.seen_at - _MAKING_ROOM
        makes_room = [c for c in hand.cards if before < c.counted_at <= card.moved_at]
        # As long as others with which it lay there are on the table, it lies with them. Only a pair is split.
        there = [
            c.box
            for c in hand.cards
            if c is not card and not c.gone and c.counted_at < card.seen_at and c not in makes_room
        ]
        row = _NEIGHBOURS * width * (len(hand.cards) - 1)
        if there and card not in hand.pair and min(_distance(box, place) for box in there) > row:
            return False
        settled = max(card.counted_at, before)
        mates = [c for c in hand.cards if c is not card and c.counted_at <= settled]
        visible = [c for c in mates if not c.gone]
        if mates and not visible:
            # Perhaps the hand was cleared. But then the other side would be gone as well, or get no card.
            other_side = Zone.DEALER if hand.zone is Zone.PLAYER else Zone.PLAYER
            if all(c.gone and not c.under for c in (*mates, *self._cards(other_side))):
                # Unless both cards of my pair are already there again, side by side. Then the other side was only
                # covered, and the pair was split, which shows once both have come to rest.
                return None if patient and self._is_coming_apart(card, reading) else False
        if card in hand.pair:
            other = next(c for c in hand.pair if c is not card)
            if other.gone:
                # A card that has come to lie next to it there since is the next one of its hand.
                return True if backwards or not near or not patient or self._is_followed(reading) else None
            if self._is_apart(hand, _distance(other.box, place)):
                return True
            if len(hand.cards) == 2:
                return None if patient else near  # it may be the third card
        if visible:
            nearest = min(visible, key=lambda c: _distance(c.box, card.box))
            return near and _came_closer(nearest.box, card.box, place)
        if mates and near and not backwards:
            return None if patient else False
        if mates:
            # A card that covers this one lies close to it. So one that shows up farther off right after it was
            # lost from view is this one: its hand has been moved over.
            moved_over = (
                far <= _ONE_SEAT * width
                and abs(dy) <= _room(card.box)
                and reading.since - card.seen_at <= _MAKING_ROOM
                and card in self._left_last(hand)
            )
            return near or moved_over
        others = [c for c in self._cards(hand.zone) if c not in hand.cards and not c.gone]
        if (
            not near
            and min((_distance(c.box, place) for c in others), default=math.inf) <= _NEIGHBOURS * width
        ):
            return False
        # The upcard may make room for a hole card on its left.
        return True if backwards or hand.zone is Zone.DEALER or not patient else None

    def _has_closed_the_gap(self, card: _Card, place: Rect) -> bool:
        """Was this card of another player pushed right beside the one that lay to the left of it?

        The first two cards of a hand can lie side by side until the third one comes. Then the second one is pushed
        towards the first, and that is farther than a card moves otherwise. No new one is ever dealt between the two,
        whatever lies at its old place now.
        """
        if card.zone is not Zone.OTHER:
            return False
        there = [
            c
            for c in self._cards(card.zone)
            if c is not card and not c.hidden and c.counted_at <= card.seen_at
        ]
        row = [c for c in there if c.box.x < card.box.x and abs(c.box.y - card.box.y) <= _room(card.box)]
        if not row:
            return False
        first = max(row, key=lambda c: c.box.x)
        if any(c in there for c in self._hand_of(first).cards if c is not first):
            return False  # A larger hand lies close together already.
        level = abs(first.box.y - place.y) <= _room(place)
        return level and 0 < place.x - first.box.x <= _SLIDE * self._width(place)

    def _is_what_is_left(self, card: _Card, reading: _Reading) -> bool:
        """Was the last other card of its hand just taken away, and has this one moved over for that?

        Some tables take the cards away one by one when a round is over, and lay out anew what is left of a hand. A new
        deal takes the place of all cards at once.
        """
        hand = self._hand_of(card)
        others = [c for c in self._cards() if c is not card]
        went = [c for c in others if c.gone and abs(c.seen_at - card.seen_at) <= _AT_ONCE]
        return (
            len(went) == 1
            and went[0] in hand.cards
            and all(c.gone and not c.under for c in hand.cards)
            and reading.appeared - card.seen_at <= _TOGETHER
            and _distance(card.box, reading.latest.box) <= _NEIGHBOURS * self._width(card.box)
            and self._gets_no_more(hand)
        )

    def _gets_no_more(self, hand: _Hand) -> bool:
        """Is it over, as far as its cards and those on the other side of the table tell?"""
        total, _ = hand_total([c.value for c in hand.cards])
        if hand.zone is Zone.PLAYER:
            return total > 21 or sum(1 for _ in self._cards(Zone.DEALER)) > 1
        mine = list(self._cards(Zone.PLAYER))
        return total > 16 or (bool(mine) and all(c.gone and not c.under for c in mine))

    def _is_followed(self, reading: _Reading) -> bool:
        """Has a later card come to rest just to the right of this one? It may have been counted already: this one
        can be out of sight just then, under a card that flies over it."""
        place = reading.latest.box
        later = [
            r.latest for r in self._readings if r.since > reading.since and not r.missed and self._is_ready(r)
        ]
        later += [c.latest for c in self._cards() if c.counted_at > reading.since and not c.hidden]
        return any(
            card.zone is reading.latest.zone
            and 0 < card.box.x - place.x <= self._width(place)
            and abs(card.box.y - place.y) <= _room(place)
            for card in later
        )

    def _is_coming_apart(self, card: _Card, reading: _Reading) -> bool:
        """Does ``reading`` look like one card of my pair, and is there a second one like the other, in the same row?"""
        pair = self._hand_of(card).pair
        if card not in pair:
            return False
        other = next(c for c in pair if c is not card)

        def in_the_row(of: _Card, r: _Reading) -> bool:
            new = r.since >= of.seen_at - _AT_ONCE
            return new and self._reads_like(r, of) and abs(r.latest.box.y - of.box.y) <= _room(of.box)

        twins = (r for r in self._readings if r is not reading and not r.missed)
        return in_the_row(card, reading) and any(in_the_row(other, r) for r in twins)

    # .. cards that had not arrived ..

    def _take_back_the_unarrived(
        self, ready: list[_Reading], still_there: StillThere | None, alike: Alike | None
    ) -> tuple[list[TableEvent], list[_Reading]]:
        """Takes back cards that were counted while they only stood still for a moment on their way.

        Such a card had only just got to its place when it left it, by itself, and what it was turns up further on.
        It is counted there, in the hand where it lands.

        Also returns the readings of which that cannot be told yet. They have to wait.
        """
        events: list[TableEvent] = []
        waiting: list[_Reading] = []
        for reading in ready:
            for card in list(self._cards()):
                if still_there is None or not self._had_not_arrived(card, reading, still_there, alike):
                    continue
                # A card that has only moved within its hand stays the card that it was. So it does if its rank
                # has turned up there while an equal one turns up further off.
                lately = (
                    r
                    for r in self._readings
                    if not r.missed
                    and r.latest.label == card.label
                    and card.seen_at - r.turned <= _AT_ONCE  # it may lie where something else was read
                )
                moved = [
                    r
                    for r in (reading, *lately)
                    if r.latest.zone is card.zone and self._has_moved(card, r, still_there)
                ]
                if moved:
                    # It may still be on its way there, or not be read clearly yet.
                    there = any(r in ready and self._reads_like(r, card) for r in moved)
                    if not (there or reading in moved):
                        waiting.append(reading)
                    continue
                self._remove(card)
                events.append(CardRetracted(card.id))
                break
        return events, waiting

    def _take_back_the_remnants(self) -> list[TableEvent]:
        """Takes back cards that turn out to be what is left to see of a covered card.

        While the card on top was not found, its hand moved over, and nothing told where the covered one had gone.
        When the cover is found again, the covered card is carried to its place, and a card of its value that has
        been counted since lies exactly there, under the cover. Cards are dealt on top, so that is the covered one.
        """
        events: list[TableEvent] = []
        for card in list(self._cards()):
            cover = card.neighbour
            if not card.hidden or cover is None or cover.hidden:
                continue
            across, down = card.offset  # from the cover to the card
            under = -self._width(card.box) < across < 0 and abs(down) <= _room(card.box)
            if not under or (card in self._hand_of(card).pair and cover in self._hand_of(card).pair):
                continue
            for other in list(self._cards(card.zone)):
                if (
                    other is not cover
                    and not other.hidden
                    and other.read_value == card.read_value
                    and other.counted_at > card.seen_at
                    and other.box.x < cover.box.x
                    and _distance(other.box, card.box) <= _room(card.box)
                ):
                    self._remove(other)
                    events.append(CardRetracted(other.id))
        return events

    def _had_not_arrived(
        self, card: _Card, reading: _Reading, still_there: StillThere, alike: Alike | None
    ) -> bool:
        """Is the card that is read further on this one, which had only stopped for a moment?"""
        flew = card.gone and not card.under and card.seen_at - card.there_since <= _HITCH
        # It may have stopped on the other side of the table, so only the rank counts here.
        if not (flew and self._best(reading)[0] == card.label):
            return False
        if not -_AT_ONCE <= reading.since - card.seen_at <= _FLIGHT:
            return False
        if _distance(card.box, reading.latest.box) <= card.box.h:
            return False
        # One on which others have been laid since lies there for good, even if it can be read only now and then.
        if any(
            c.counted_at > card.counted_at and self._lies_on(c.box, card.box)
            for c in self._hand_of(card).cards
        ):
            return False
        # It left by itself: what is cleared away goes together. But it may lie on another one by now.
        gone_with_it = [
            c
            for c in self._cards()
            if c is not card and c.gone and abs(c.seen_at - card.seen_at) <= _TOGETHER
        ]
        if any(not (c.under or still_there(c.latest)) for c in gone_with_it):
            return False
        if alike is not None and alike(card.latest, reading.latest) is False:
            return False
        return not still_there(card.latest) and self._is_taken(card) is False

    def _remove(self, card: _Card) -> None:
        """Forgets a card as if it had never been counted."""
        hand = self._hand_of(card)
        hand.cards.remove(card)
        hand.layout.pop(card, None)
        for other in hand.cards:
            if other.neighbour is card:
                other.neighbour = None
        if not hand.cards:
            self._hands.remove(hand)
        without = ([c for c in cards if c is not card] for cards in self._vanished)
        self._vanished = [cards for cards in without if cards]

    # .. new cards ..

    def _count(self, reading: _Reading, t: float, alike: Alike | None, hand: _Hand | None = None) -> CardSeen:
        """Counts a card, in the ``hand`` where it lies if that is known."""
        self._readings = [r for r in self._readings if r is not reading]
        label, confidence = self._best(reading)
        latest = reading.latest
        if latest.zone is Zone.PLAYER:
            self._notice_two_sizes(_Rank.of(latest, label))
        reading.latest = latest = self._seated(reading)
        if latest.small:  # sizes of others vary, but one that is tiny may be no card
            mine = self._my_size()
            odd = mine is not None and self._level(_Rank.of(latest, label)) < _TINY * mine
            self._sizes[Zone.OTHER].append(latest.rank_height)
        else:
            odd = self._has_odd_size(reading)
        card = _Card(
            id=self._new_id() if reading.number is None else reading.number,
            label=label,
            confidence=confidence,
            zone=latest.zone,
            first=latest,
            latest=latest,
            look=latest,
            shoe=self._shoe,
            unsure=odd or confidence < self._ask_below,
            odd=odd,
            counted_at=reading.since,
            appeared=reading.appeared,
            start=reading.start or latest.box,
            seen_at=t,
            there_since=reading.since,
            read_as={label: chance * reading.lately.n for label, chance in reading.chances(self._confirm)},
            still=reading.lately.n - 1,
        )
        neighbour = self._join(card, hand)
        self._tell_apart(card, alike)
        clearest = reading.clearest or reading.latest
        return CardSeen(
            card.id,
            card.label,
            card.zone,
            reading.since,
            confidence=confidence,
            joins=neighbour.id if neighbour is not None and card.zone is not Zone.DEALER else None,
            needs_confirmation=card.unsure,
            candidates=tuple(reading.chances(self._confirm)),
            patch=clearest.patch,
            picture=clearest.picture,
            turned=card.latest.turned,
            place=card.latest.box,
        )

    def _tell_apart(self, new: _Card, alike: Alike | None) -> None:
        """Which of the equal ranks is which, now that another one has been counted? Their suits may tell.

        The new one may have been taken for an old one when it landed, and the old one for the new one. Or two old ones
        have been mixed up, when a pair was split. Then each gets the look of what lies at its place.
        """
        old = [c for c in self._cards(new.zone) if c.label == new.label and c is not new]
        in_sight = [c for c in old if c.seen_at >= new.counted_at]  # together with the new one
        away = [c for c in old if c not in in_sight]
        if alike is None or all(alike(c.look, c.latest) is not False for c in in_sight):
            return
        looks = [c.look for c in (*in_sight, *away)]
        for there in (in_sight, [*in_sight, new]):
            places = [c.latest for c in there]
            found = _pairs(looks, places, lambda look, place: alike(look, place) is not False)
            if len(found) == len(in_sight):
                break
        else:
            return  # some of them are surely others
        for m, card in enumerate(there):
            card.look = looks[found[m]] if m in found else places[m]
        # Those that are out of sight share what is left.
        left = [look for n, look in enumerate(looks) if n not in found.values()]
        without = [c for c in away if not _is_in(c.look, left)]
        for card, look in zip(without, [x for x in left if not any(x is c.look for c in away)], strict=True):
            card.look = look

    def _has_odd_size(self, reading: _Reading) -> bool:
        sizes = self._sizes[reading.latest.zone]
        size = median([reading.first.rank_height, reading.latest.rank_height])
        odd = len(sizes) >= _LEAST_SIZES and not _LOWEST <= size / median(sizes) <= _HIGHEST
        sizes.append(size)  # also if it is odd, because the whole table may have been made larger or smaller
        return odd

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1

    def _join(self, card: _Card, known: _Hand | None = None) -> _Card | None:
        """Puts the card into the hand where it lies. Returns the card it was laid next to. ``known``: that hand."""
        hands = [h for h in self._hands if h.zone is card.zone] if known is None else [known]
        if card.zone is Zone.OTHER and known is None:
            near = _NEIGHBOURS * self._width(card.box)
            hands = [h for h in hands if min(_distance(c.box, card.box) for c in h.cards) <= near]

        # The dealer has one hand. Mine is one, however far apart its cards lie, until a pair is split. Of two, one
        # that was taken off the table gets no more cards. But one that the new card lies on, or beside, and none of
        # the others does, is still there: the card hides it. Unless its place had been empty for a while.
        lie = {hand: [c for c in hand.cards if not self._is_left_behind(hand, c)] for hand in hands}
        # Where a card lies that is out of sight is a guess. So it says less than one that can be seen.
        lie = {hand: [c for c in cards if not c.hidden] or cards for hand, cards in lie.items()}

        def reach(hand: _Hand) -> float:
            return min(_distance(c.box, card.box) for c in lie[hand])

        present = [h for h in hands if not h.away]
        width = self._width(card.box)
        for limit in (width, _NEIGHBOURS * width):  # lying on a hand says more than lying beside it
            if touched := [h for h in hands if not h.cleared and reach(h) <= limit]:
                if not any(h in present for h in touched):
                    present += touched
                break
        hands = present or hands
        if not hands:
            self._hands.append(_Hand(card.zone, [card]))
            return None
        hand = min(hands, key=lambda h: min(_step(c.box, card.box) for c in lie[h]))
        neighbour = min(lie[hand], key=lambda c: _step(c.box, card.box))
        near = _NEIGHBOURS * self._width(card.box)
        for under in hand.cards:
            # Each card of mine lies right of those before it. So one that is out of sight and was last seen right of
            # this new one does not lie there any more. Unless the new one lay left of it even then: one that slides to
            # its place is counted later than the one that lies still.
            stale = card.zone is Zone.PLAYER and _is_right_of(under.box, card.box)
            lay_left = card.appeared <= under.seen_at and _is_right_of(under.box, card.start)
            # A fan that has no room left puts each card where the last one lay, and pushes that one aside.
            taken = _is_still(under.box, card.box)
            if under.hidden and (taken or (stale and not lay_left)):
                under.buried = True
            # Covered before anything lay beside it, it goes where this card goes from now on.
            elif under.hidden and under.neighbour is None and _distance(under.box, card.box) <= near:
                under.neighbour, under.offset = card, _shift(card.box, under.box)
        hand.cards.append(card)
        return neighbour

    @staticmethod
    def _is_left_behind(hand: _Hand, card: _Card) -> bool:
        """Is the card out of sight, and has its hand moved on since, while nothing says where the card went?

        A card beside it that can be seen takes it along: see ``_carry_along``.
        """
        if not card.hidden or (card.neighbour is not None and not card.neighbour.hidden):
            return False
        return any(
            not c.hidden and abs(c.box.x - hand.layout.get(c, c.first.box).x) > _room(c.box)
            for c in hand.cards
        )

    def _separated_pairs(self, coming: Sequence[_Reading]) -> list[TableEvent]:
        """My pair was split: its two cards have moved apart. ``coming`` are cards that are about to be counted."""
        split = False
        for hand in [h for h in self._hands if h.pair]:
            first, second, *more = hand.cards
            if first.hidden or second.hidden:
                if not self._parted_unseen(hand, coming):
                    continue
            else:
                apart = _distance(first.box, second.box)
                unmeasured = hand.apart is None and min(first.still, second.still) >= 2
                # Split before they were seen to lie side by side: no hand is spread this far.
                if not (unmeasured and apart > _SPREAD * self._width(first.box)):
                    if unmeasured and not more:
                        hand.apart = apart
                        continue
                    if not self._is_apart(hand, apart):
                        continue
            if first.hidden or second.hidden:
                (first if first.hidden else second).buried = True
            halves = _Hand(Zone.PLAYER, [first]), _Hand(Zone.PLAYER, [second])
            for card in more:  # the separation was noticed late
                min(halves, key=lambda h: min(_step(c.box, card.box) for c in h.cards)).cards.append(card)
            first.neighbour = second.neighbour = None  # they no longer move together
            self._hands.remove(hand)
            self._hands += halves
            split = True
        return [self._layout()] if split else []

    def _parted_unseen(self, hand: _Hand, coming: Sequence[_Reading]) -> bool:
        """Was my pair split with one of its cards going straight under something, such as another player's card?

        Then the other one has moved off, nothing lies over the old place of the first, and a card comes to the one
        that can be seen. Without that card it could be the whole hand that has moved. It may have been counted
        already: after a small move, it takes a while until that is sure.
        """
        first, second, *more = hand.cards
        gone, left = (first, second) if first.hidden else (second, first)
        if gone.hidden < self._confirm or gone.under or left.hidden or left.still < 2:
            return False
        # Where it lay, not where it was last seen: it may have been on its way already. Of two that read alike,
        # it cannot be told which one is left, so the farther place counts.
        lay = [hand.layout.get(c, c.box) for c in (gone, left) if c is gone or c.label == gone.label]
        # Cards that have been counted since lie by the one that is left, or where the other one lay.
        over_there = [c for c in more if _distance(c.box, left.box) >= _distance(c.box, lay[0])]
        if any(c.hidden for c in more) or any(
            _distance(c.box, lay[0]) > self._width(c.box) for c in over_there
        ):
            return False
        came = [c.latest for c in more if c not in over_there]
        came += [r.latest for r in coming if r.latest.zone is Zone.PLAYER]
        return self._is_apart(hand, max(_distance(place, left.box) for place in lay)) and any(
            _distance(c.box, left.box) <= self._width(left.box) for c in came
        )

    def _is_apart(self, hand: _Hand, distance: float) -> bool:
        """Are the first two cards too far apart for one hand?"""
        return hand.apart is not None and distance > 1.3 * hand.apart + 0.5 * hand.cards[0].box.h

    def _my_hands(self) -> list[_Hand]:
        """From left to right."""
        return sorted(
            (h for h in self._hands if h.zone is Zone.PLAYER),
            key=lambda h: (h.cards[0].box.x, h.cards[0].box.y),
        )

    def _layout(self) -> HandsLayout:
        return HandsLayout(tuple(tuple(c.id for c in h.cards) for h in self._my_hands()))

    # .. rounds ..

    def _note_vanished(self, seen: FrameObservation) -> None:
        """Remembers the hands that vanished at about the same time, the dealer's and mine, until one is back.

        A new deal can have an equal card at the same place, too. But then more of the others are strange.
        """

        def makes_room(card: _Card) -> bool:
            """It has just begun to move and is only lost for this picture."""
            return any(
                self._reads_like(r, card)
                and _distance(card.box, r.latest.box) <= _SMALL_SHIFT * self._width(card.box)
                for r in self._readings
            )

        if not seen.cards and not self._vanished:
            hands = [
                h
                for h in self._hands
                if all(
                    seen.t - c.seen_at <= _ONE_BY_ONE and not c.under and not makes_room(c) for c in h.cards
                )
            ]
            if {Zone.DEALER, Zone.PLAYER} <= {h.zone for h in hands}:
                self._vanished = [list(h.cards) for h in hands]
        known = sum(not c.hidden for h in (*self._hands, *self._leftovers) for c in h.cards)
        if 2 * known >= len(seen.cards) and any(
            2 * sum(not c.hidden for c in cards) >= len(cards) for cards in self._vanished
        ):
            self._vanished = []

    @property
    def _table_vanished(self) -> bool:
        cards = [c for hand in self._vanished for c in hand]
        return len(cards) >= _LEAST_ROUND and not any(c.under for c in cards)

    def _is_new_deal(
        self,
        new: list[_Reading],
        misread: list[_Card],
        replaced: list[_Card],
        still_there: StillThere | None,
        alike: Alike | None,
    ) -> bool:
        """Were the cards replaced by a new deal, without the table being empty for long, or ever?

        A few cards may look as if they had stayed: the new deal can have the same ranks at the same places. Now
        and then all of its cards do. Then nothing seems to be ``new``, but some of the old cards are gone.
        """
        if not new and not any(c.hidden >= self._confirm for c in self._cards()):
            return False
        if new and self._table_vanished:
            return True  # if something had covered the cards, they would be back by now
        moving, unclear = self._lone_moves(self._readings, still_there, alike)
        found = {c: c.latest for c in self._cards() if not c.gone} | {c: r.latest for c, r in moving.items()}
        for reading in unclear:
            lost = [c for c in self._cards() if c not in found and self._reads_like(reading, c)]
            if lost:
                nearest = min(lost, key=lambda c: _distance(c.box, reading.latest.box))
                found[nearest] = reading.latest

        def stays(card: _Card) -> bool:
            if card in found or card in misread:
                return True
            # Another card at the same place has the same border, and perhaps the same suit.
            if card in replaced or self._is_taken(card):
                return False
            return card.under or (still_there is not None and still_there(card.latest))

        def share(zone: Zone | None) -> float:
            cards = list(self._cards(zone))
            return sum(stays(c) for c in cards) / max(1, len(cards))

        there = {c: found.get(c, c.latest) for c in self._cards() if stays(c)}
        others = [h for h in self._hands if h.zone is Zone.OTHER]
        others_stay = share(Zone.OTHER) > 0.5 and any(
            c in there and _nearest(c, h.cards) in there for h in others for c in h.cards
        )

        def as_ever() -> bool:
            # Something in front of the cards may be taken for one. But then those beside it look the same as before.
            return alike is not None and bool(there) and not _strangers(there, there, alike, sure=True)

        def amidst(zone: Zone) -> int:
            """So many new cards lie in the midst of mine, or of the dealer's. What was read there while those that
            are gone now could still be seen is one of them."""
            cards = list(self._cards(zone))
            gone = max((c.seen_at for c in cards if c not in there), default=-math.inf)
            # What lies further right than the last one is the next card of this hand.
            last = max(
                (h.last for h in self._hands if h.zone is zone and h.last),
                key=lambda c: c.box.x,
                default=None,
            )
            lie = [r for r in new if r.latest.zone is zone and _is_among(r.latest.box, cards)]
            lie = [r for r in lie if last is None or r.latest.box.x - last.box.x <= _give(last.box)]
            return sum(r.since >= gone - _AT_ONCE for r in lie)

        late = self._come_after_the_dealer(new, there)
        if (len(late) > 1 or (late and not others_stay)) and not as_ever():
            return True
        # A hand only grows, and at its end. What lies in the midst of it, when all but one of its cards are gone, is
        # another hand. After a split it may be my next one of this round.
        for zone in (Zone.PLAYER, Zone.DEALER):
            cards = list(self._cards(zone))
            single = sum(h.zone is zone for h in self._hands) == 1
            gone = len(cards) > 2 and sum(c in there for c in cards) <= 1
            if single and gone and (amidst(zone) > 1 or (amidst(zone) and not as_ever())):
                return True
        if sum(1 for _ in self._cards(Zone.PLAYER)) < 2 or not any(self._cards(Zone.DEALER)):
            # The round is not complete yet, or not all of its cards are known.
            return bool(new) and sum(1 for _ in self._cards()) > 2 and share(None) == 0
        # With something new, the picture has been like this for a while.
        if alike is not None and self._are_others(there, alike, 1 if new else self._confirm):
            return True
        if not new:
            return False
        mine, dealers = share(Zone.PLAYER), share(Zone.DEALER)
        dealt = min((r.since for r in new if r.latest.zone is Zone.PLAYER), default=0.0)
        if mine == 0 and dealers == 0 and dealt:
            return True
        # The same goes for a smaller hand if all of it is gone. The dealer's only card may have been misread, though.
        for zone, left in ((Zone.PLAYER, mine), (Zone.DEALER, dealers)):
            if left == 0 and amidst(zone) and (sum(1 for _ in self._cards(zone)) > 1 or mine < 1):
                return True
        if share(None) < 0.5 and len(replaced) >= 2:
            return True
        if others_stay:
            return False
        if mine <= 0.5 and dealers <= 0.5:
            return True
        # When my hand is over and cleared, the dealer's card stays. Then I get no card before the next round.
        gone = dealt - max(c.seen_at for c in self._cards(Zone.PLAYER))
        return mine == 0 and gone > _HAND_CLEARED and sum(stays(c) for c in self._cards(Zone.DEALER)) == 1

    def _are_others(self, there: dict[_Card, DetectedCard], alike: Alike, pictures: int) -> bool:
        """Do the cards that lie ``there`` only have the ranks of the old ones, while most of the dealer's are gone?

        They must have looked like others in some ``pictures``.
        """
        cards = [c for c in self._cards() if c.zone is not Zone.OTHER]
        gone = [c for c in cards if c not in there]
        if not gone or any(0 < c.hidden < pictures for c in cards):
            return False
        others = self._surely_others({c: there[c] for c in cards if c in there}, alike)
        for card in cards:
            if card in there:
                card.strange = card.strange + 1 if card in others else 0
        strange = [c for c in cards if c in there and c.strange >= pictures]
        dealers = [c for c in cards if c.zone is Zone.DEALER]
        known = [c for c in dealers if c in there and c not in strange]
        return bool(strange) and 2 * len(known) <= len(dealers)

    def _come_after_the_dealer(self, new: list[_Reading], there: dict[_Card, DetectedCard]) -> list[_Reading]:
        """The cards that somebody else gets after the dealer has drawn, if at most one of the dealer's is ``there``.

        He draws last. So these are the cards of another round, and his only one is the new upcard.
        """
        dealers = list(self._cards(Zone.DEALER))
        gone = [c.seen_at for c in dealers if c not in there]
        if len(dealers) < 2 or len(gone) < len(dealers) - 1:
            return []
        return [r for r in new if r.latest.zone is not Zone.DEALER and r.appeared > max(gone)]

    def _is_bare(self, seen: FrameObservation, still_there: StillThere | None) -> bool:
        """Have the dealer's cards and mine been gone for a while?"""
        mine, dealers = list(self._cards(Zone.PLAYER)), list(self._cards(Zone.DEALER))
        others = list(self._cards(Zone.OTHER))
        complete = len(mine) >= 2 and bool(dealers)
        cards = mine + dealers if complete else mine + dealers + others
        zones = {c.zone for c in cards}
        # Something that is read there may be one of them on its way to a new place.
        if not cards or any(not c.hidden for c in cards) or any(d.zone in zones for d in seen.cards):
            self._bare_since = None
            return False
        if any(c.under for c in cards):
            self._bare_since = None
            return False
        if self._bare_since is None:
            self._bare_since, self._nothing_left = seen.t, False
        # Later, something may be there again: the next cards are about to appear.
        if not (self._nothing_left or (still_there and any(still_there(c.latest) for c in cards))):
            self._nothing_left = True
        # A round is over when everything goes. If the last single card goes, or if other players still have
        # theirs, something may just be in the way.
        end = max(c.seen_at for c in cards)
        together = sum(c.seen_at >= end - _TOGETHER for c in cards) >= 2
        clear = complete and together and all(c.hidden for c in others)
        if seen.t - self._bare_since < (_CLEARED if clear else _CLEARED_DOUBTFUL):
            return False
        return self._nothing_left and min(c.hidden for c in cards) >= self._confirm

    def _clear_table(self, since: float, alike: Alike | None, *, new_deal: bool = False) -> list[TableEvent]:
        """Closes the round. Another player's hand may stay for a while, but not until the next deal."""
        gone = [c for c in self._cards() if c.hidden or c.there_since >= since > c.counted_at]
        others_gone = min(since, max((c.seen_at for c in gone if c.hidden), default=since))
        end = max((c.seen_at for c in self._cards() if c.zone is not Zone.OTHER), default=since)

        def stays(card: _Card, hand: _Hand) -> bool:
            """Is this still the old card? If the one beside it has gone, that one must have been taken away by itself.
            When all cards go at once, and one of them seems to be back, it is a new one."""
            beside = _nearest(card, hand.cards)
            by_itself = card.there_since <= beside.seen_at and abs(beside.seen_at - end) > _TOGETHER
            # Another suit tells, unless a card of the same rank has moved over to where this one was.
            if card in _strangers({c: c.latest for c in hand.cards if not c.hidden}, hand.cards, alike):
                return False
            return card not in gone and (beside not in gone or by_itself)

        # The first cards of the next deal may have been counted as some of the last round.
        early = self._came_too_early()
        self._remember_sizes([c for c in self._cards() if c not in early])
        self._rounds_alone = 0 if any(self._cards(Zone.OTHER)) else self._rounds_alone + 1
        events: list[TableEvent] = [CardRetracted(c.id) for c in early]
        for card in (c for c in early if c.hidden):  # it is on its way to another place
            there = [r for r in self._readings if r.number is None and self._reads_like(r, card)]
            if there:
                min(there, key=lambda r: _distance(card.box, r.latest.box)).number = card.id
        for hand in self._hands:
            for card in hand.cards:
                if hand.zone is Zone.OTHER and stays(card, hand) and not new_deal and card not in early:
                    self._leftovers.append(_Hand(Zone.OTHER, [card]))
                elif not card.hidden:
                    # It was dealt since, even if it looks like a card of the last round.
                    reading = _Reading.of(card.latest, max(others_gone, card.there_since), self._confirm)
                    reading.number = card.id if card in early else None
                    since = min(since, reading.since)
                    for _ in range(1, min(card.shown, self._confirm)):
                        reading.add(card.latest, reading.since, self._confirm)
                    self._readings.append(reading)
            hand.cards = [c for c in hand.cards if c not in early]
        self._hands = [h for h in self._hands if h.cards]
        events += self._was_a_part_of_the_last_round(alike)
        self._last_round = self._hands
        self._hands, self._bare_since, self._vanished, self._cleared = [], None, [], ()
        self._glimpsed = []
        return [*events, NewRound(since)]

    def _was_a_part_of_the_last_round(self, alike: Alike | None) -> list[TableEvent]:
        """What had covered the table let a few cards of the last round be seen, and then it covered them again. So the
        round that has just ended was none.
        """
        cards = list(self._cards())
        hidden = {c: c.hidden for h in self._last_round for c in h.cards}
        for card in hidden:
            card.hidden = 0
        found = self._explain(self._last_round, [c.latest for c in cards]).seen
        for card, pictures in hidden.items():
            card.hidden = pictures
        first = {next(c for c in cards if c.latest is place): old for old, place in found.items()}
        if not cards or len(first) < len(cards):
            return []
        if _strangers({old: new.look for new, old in first.items()}, hidden, alike):
            return []
        self._hands = self._last_round
        return self._says_it_goes_on(first)

    def _came_too_early(self) -> list[_Card]:
        """Cards that were counted when all the others, as far as they are gone, had already gone, and that are
        still there, perhaps at another place. The dealer's last card may have come that late, too, but by now it
        has been taken away."""
        early: list[_Card] = []
        others: list[_Card] = []
        for card in sorted(self._cards(), key=lambda c: c.counted_at):
            # Nobody gets a card any more when mine and the dealer's have gone. Other players may still have theirs.
            at_table = [c for c in others if c.zone is not Zone.OTHER]
            over = {c.zone for c in at_table} == {Zone.PLAYER, Zone.DEALER}
            before = at_table if over else others
            last = len(before) >= 2 and all(c.seen_at < card.counted_at for c in before)
            if last and (not card.gone or any(self._reads_like(r, card) for r in self._readings)):
                early.append(card)
            elif card.hidden:
                others.append(card)
        return early

    def _round_goes_on(self, seen: FrameObservation, alike: Alike | None) -> list[TableEvent] | None:
        """Was the table not cleared after all? Something had covered it, or it was drawn again."""
        old = [c for h in self._last_round for c in h.cards]
        hidden = [c.hidden for c in old]
        for card in old:
            card.hidden = 0  # all were covered together, so this does not mean that they were taken away
        explained = self._explain(self._last_round, seen.cards)
        # What lay there until the end must be there again: several cards, or the dealer's only one. The cards of
        # other players that have stayed since say nothing.
        end = max(c.seen_at for c in [c for c in old if c.zone is not Zone.OTHER] or old)
        last = [c for c in old if abs(c.seen_at - end) <= _TOGETHER]
        back = [c for c in last if c in explained.seen]
        stayed = [c.latest for h in self._leftovers for c in h.cards if not c.hidden]
        others = [d for d in seen.cards if not _is_in(d, stayed)]
        alone = len(last) == 1 and last[0].zone is Zone.DEALER and len(others) == 1
        # A card or two may have been dealt behind the cover. More of them are a new deal that has some of the same
        # ranks at the same places. So is a single one where another card is missing, or if one that seems to be back
        # has got another suit.
        strange = [d for d in seen.cards if not _is_in(d, explained.seen.values())]
        settled = [r.latest for r in self._readings if self._is_ready(r)]
        exchanged = {c.zone for c in last if c not in back} & {d.zone for d in strange if _is_in(d, settled)}
        if (
            len(back) < 0.6 * len(last)
            or (len(back) < 2 and not alone)
            or len(strange) > max(1, len(explained.seen) // 2)
            or exchanged
            or any(c in back for c in _strangers(explained.seen, old, alike))
        ):
            for card, pictures in zip(old, hidden, strict=True):
                card.hidden = pictures
            return None
        return self._go_on(explained, seen.t, {}, alike)

    def _was_the_same(self, seen: FrameObservation, alike: Alike | None) -> list[TableEvent]:
        """All cards of the last round lie there once more. So it was not over, and they have been counted twice.

        A new deal can have some of the same cards at the same places, but not all of them, down to the dealer's last.
        """
        old = [c for h in self._last_round for c in h.cards if c.zone is not Zone.OTHER]
        if len(old) < _LEAST_ROUND or {c.zone for c in old} != {Zone.PLAYER, Zone.DEALER}:
            return []
        # Look for them as if this round had not begun.
        now, hidden = self._hands, {c: c.hidden for h in self._last_round for c in h.cards}
        self._hands = self._last_round
        for card in hidden:
            card.hidden = 0
        explained = self._explain(self._last_round, seen.cards)
        # Some may have been counted twice although just now they cannot be seen.
        unseen = [c.latest for h in now for c in h.cards if c.hidden]
        places = self._explain(self._last_round, [*seen.cards, *unseen]).seen if unseen else explained.seen
        self._hands = now
        counted = {id(c.latest): c for c in self._cards()}
        again = {c: counted[id(d)] for c, d in places.items() if id(d) in counted}
        if (
            sum(c in again for c in old) < _LEAST_ROUND
            or any(c not in again and not c.under for c in old)
            or _strangers({c: new.look for c, new in again.items()}, hidden, alike)
        ):
            for card, pictures in hidden.items():
                card.hidden = pictures
            return []
        return self._go_on(explained, seen.t, again, alike)

    def _go_on(
        self, explained: _Explained, t: float, again: Mapping[_Card, _Card], alike: Alike | None
    ) -> list[TableEvent]:
        """The last round is not over, and its cards are the ones that lie there. ``again``: as which cards they have
        been counted a second time.
        """
        first = {second: card for card, second in again.items()}
        new = [c for c in self._cards() if c not in first]  # these were dealt behind the cover
        # Or they are old ones, too, which were taken for others while only a part of the table could be seen. Those do
        # not lie anywhere now.
        left_over = [c for c in new if c.gone and not c.under]
        new = [c for c in new if c not in left_over]
        for card in left_over:
            like = [
                c for h in self._last_round for c in h.cards if c.zone is card.zone and c.label == card.label
            ]
            if like:
                first[card] = min(like, key=lambda c: _distance(c.box, card.box))
        self._hands, self._last_round, self._leftovers, self._vanished = self._last_round, [], [], []
        self._readings = [r for r in self._readings if not _is_in(r.latest, explained.seen.values())]
        events = self._says_it_goes_on(first)
        events += [CardRetracted(c.id) for c in left_over if c not in first]
        events += self._follow(explained, t)
        for card in new:
            if card.neighbour is not None:
                card.neighbour = first.get(card.neighbour, card.neighbour)
            self._join(card)
            self._tell_apart(card, alike)
        if any(c.zone is Zone.PLAYER for c in new) and len(self._my_hands()) > 1:
            events.append(self._layout())
        return events

    def _says_it_goes_on(self, first: Mapping[_Card, _Card]) -> list[TableEvent]:
        """``first``: the cards that were counted a second time, and as which ones they had been counted before."""
        twice = tuple(sorted((second.id, card.id) for second, card in first.items()))
        cards = tuple(sorted(c.id for c in self._cards()))
        return [RoundGoesOn(cards, twice), *(CardRetracted(second) for second, _ in twice)]

    def _phantoms(self, t: float, still_there: StillThere | None) -> list[TableEvent]:
        """Takes back a lone "card" that was there for a moment and then vanished without a trace, all by itself."""
        if still_there is None:
            return []
        visible = sum(1 for c in self._cards() if not c.hidden)
        events: list[TableEvent] = []
        for hand in [h for h in self._hands if len(h.cards) == 1]:
            card = hand.cards[0]
            brief = card.seen_at - card.counted_at < _PHANTOM_SEEN and not card.under
            others = [c for c in self._cards() if c is not card]
            if any(c.gone and abs(c.seen_at - card.seen_at) <= _TOGETHER for c in others):
                continue  # it was taken away with the hand to which it belonged
            if brief and t - card.seen_at > _PHANTOM_GONE and visible >= 2 and not still_there(card.latest):
                self._hands.remove(hand)
                events.append(CardRetracted(card.id))
        return events


# --------------------------------------------------------------------------------------------------
# Places
# --------------------------------------------------------------------------------------------------


def _in_rows[T](things: Iterable[T], key: Callable[[T], Rect]) -> list[T]:
    """As one reads them: row by row, and from the left to the right."""
    rows: list[list[T]] = []
    for thing in sorted(things, key=lambda thing: key(thing).center[1]):
        box = key(thing)
        if not rows or box.center[1] - key(rows[-1][0]).center[1] > _room(box):
            rows.append([])
        rows[-1].append(thing)
    return [thing for row in rows for thing in sorted(row, key=lambda thing: key(thing).x)]


def around(rank: Rect) -> Rect:
    """About where a card lies whose rank is there."""
    return Rect(rank.x - rank.h // 4, rank.y - rank.h // 4, 3 * rank.h, 4 * rank.h)


def _bounding(places: Sequence[Rect]) -> Rect:
    left, top = min(p.x for p in places), min(p.y for p in places)
    return Rect(left, top, max(p.right for p in places) - left, max(p.bottom for p in places) - top)


def _shift(a: Rect, b: Rect) -> tuple[float, float]:
    return b.center[0] - a.center[0], b.center[1] - a.center[1]


def _grown_by(card: DetectedCard, before: DetectedCard) -> Rect:
    """Where the rank of a card reaches further than it did, above or below. Another card may begin at its right edge."""
    now, then = card.box, before.box
    if card.turned:
        left, right = then.x - now.x, now.right - then.right
        return Rect(now.x, now.y, left, now.h) if left > right else Rect(then.right, now.y, right, now.h)
    above, below = then.y - now.y, now.bottom - then.bottom
    wide = round(0.8 * now.w)
    return Rect(now.x, now.y, wide, above) if above > below else Rect(now.x, then.bottom, wide, below)


def _distance(a: Rect, b: Rect) -> float:
    return math.hypot(*_shift(a, b))


def _is_right_of(a: Rect, b: Rect) -> bool:
    """Does the card with the one rank lie in the same row as the one with the other, but further right?"""
    right, down = _shift(b, a)
    return right > _room(b) and abs(down) <= _room(b)


def _space(a: Rect, b: Rect) -> float:
    """From one card to the next. Their ranks stand flush left or centred, and not all of them are equally wide."""
    return min(_distance(a, b), math.hypot(b.x - a.x, b.y - a.y))


def _nearest(card: _Card, cards: Sequence[_Card]) -> _Card:
    """The card next to it, or itself if it is alone."""
    others = [c for c in cards if c is not card]
    return min(others, key=lambda c: _distance(c.box, card.box), default=card)


def _is_among(box: Rect, cards: Sequence[_Card]) -> bool:
    """Does it lie between the outermost of these cards, or where one of them was?"""
    x, y = box.center
    places, room = [c.box.center for c in cards], _room(cards[0].box)
    return all(
        min(p[axis] for p in places) - room <= value <= max(p[axis] for p in places) + room
        for axis, value in enumerate((x, y))
    )


def _step(a: Rect, b: Rect) -> float:
    """Distance from a card to one laid next to it. Cards are laid to the right, hardly ever to the left."""
    dx, dy = _shift(a, b)
    return math.hypot(dx if dx > 0 else 1.7 * dx, dy)


def _tolerance(box: Rect) -> float:
    return max(3.0, 0.25 * box.h)


def _room(box: Rect) -> float:
    """Within this distance there is no room for another card's rank."""
    return max(3.0, 0.5 * box.h)


def _as_wide(width: float, other: float) -> bool:
    """The same width, as far as a picture can tell."""
    return abs(width - other) <= 0.05 * other


def _upside_down(card: _Card, wide: int, high: int) -> Rect:
    """Where its rank is printed once more, in the opposite corner. Other cards may cover that, and a part of the card."""
    w, h = (high, wide) if card.latest.turned else (wide, high)
    box, face = card.box, card.face
    return Rect(2 * face.x + w - box.right, 2 * face.y + h - box.bottom, box.w, box.h)


def _is_as_wide(card: DetectedCard, now: DetectedCard) -> bool:
    """Is a card drawn as large in two of its readings, as far as that is known?"""
    one, other = getattr(card, "face", None), getattr(now, "face", None)
    return one is None or other is None or _as_wide(one.w, other.w)


def _touch(a: Rect, b: Rect) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


def _lies_ahead(reading: _Reading, place: Rect) -> bool:
    """Does what was read on its way fly straight to this place? That cannot be told if it was read only once."""
    now = reading.latest.box
    (x, y), (dx, dy) = _shift(reading.start or now, now), _shift(now, place)
    far = math.hypot(x, y)
    if far <= _give(now):
        return True
    return x * dx + y * dy > 0 and abs(x * dy - y * dx) / far <= _room(place)


def _give(box: Rect) -> float:
    """How far the rank of a card that lies still may seem to move from picture to picture."""
    return max(3.0, 0.1 * box.h)


def _is_still(a: Rect, b: Rect) -> bool:
    return _distance(a, b) <= _give(a)


def _moved(box: Rect, shift: tuple[float, float]) -> Rect:
    return Rect(round(box.x + shift[0]), round(box.y + shift[1]), box.w, box.h)


def _came_closer(fixed: Rect, before: Rect, after: Rect) -> bool:
    """Did a card move towards another one, without passing it?"""
    (x0, y0), (x1, y1) = _shift(fixed, before), _shift(fixed, after)
    same_side = x0 * x1 + y0 * y1 > 0
    return same_side and math.hypot(x1, y1) <= math.hypot(x0, y0) + _tolerance(fixed)


def _moved_along(
    missing: list[_Card], card: _Card, place: DetectedCard, rest: list[DetectedCard]
) -> dict[_Card, DetectedCard]:
    """The cards that are found if the whole hand moved like ``card`` to ``place``."""
    shift = _shift(card.box, place.box)
    found = {card: place}
    for other in missing:
        if other is card:
            continue
        box = _moved(other.box, shift)
        near = [
            d
            for d in rest
            if d.label == other.label and _lies_alike(other, d) and not _is_in(d, found.values())
        ]
        best = min(near, key=lambda d: _distance(box, d.box), default=None)
        if best is None:
            continue
        # Cards may also move closer together, the more the farther they are apart, but not farther apart, as long as it
        # is known where both of them have been. And a row stays a row.
        slack = _tolerance(other.box)
        apart = zip(_shift(card.box, other.box), _shift(place.box, best.box), strict=True)
        adrift = card.adrift or other.adrift
        if all(
            abs(now - before) <= slack + 0.35 * abs(before) and (adrift or abs(now) <= abs(before) + slack)
            for before, now in apart
        ):
            found[other] = best
    return found


def _lies_alike(card: _Card, place: DetectedCard) -> bool:
    """Does it lie the same way, upright or on its side?"""
    return card.latest.turned == place.turned


def _strangers(
    there: Mapping[_Card, DetectedCard],
    known: Iterable[_Card],
    alike: Alike | None,
    seen: Iterable[DetectedCard] = (),
    *,
    sure: bool = False,
) -> list[_Card]:
    """The cards at whose places surely others of the same rank lie, by their suits.

    ``there`` says where the ``known`` cards seem to lie. Of equal ranks nobody knows which card is which: each may have
    been taken for another one, for one that is out of sight, or for one of those that are ``seen`` but not counted
    yet. So it is only sure if the suits of the known ones do not go with as many places as seem to be theirs.

    With ``sure`` also those that cannot be told from others. Then the rest are surely the ones that they seem to be.
    """
    if alike is None:
        return []

    def fits(card: _Card, place: DetectedCard) -> bool:
        same = alike(card.look, place)
        return bool(same) if sure else same is not False

    known, seen = list(known), list(seen)
    found = []
    for zone, label in dict.fromkeys((c.zone, c.label) for c in there):
        here = {c: d for c, d in there.items() if (c.zone, c.label) == (zone, label)}
        doubtful = [c for c, d in here.items() if not fits(c, d)]
        if not doubtful:
            continue
        places = list(here.values())
        places += [d for d in seen if (d.zone, d.label) == (zone, label) and not _is_in(d, places)]
        cards = [c for c in known if (c.zone, c.label) == (zone, label)]
        if len(_pairs(cards, places, fits)) < len(here):
            found += doubtful
    return found


def _is_another_suit(card: _Card, place: DetectedCard, alike: Alike | None) -> bool:
    """Is this surely not the same card, going by its suit?"""
    return alike is not None and alike(card.latest, place) is False


def _pairs[A, B](some: Sequence[A], others: Sequence[B], fit: Callable[[A, B], bool]) -> dict[int, int]:
    """As many pairs as possible of one of each, if only those that fit go together: for the numbers of the others,
    those of their partners. What stands at the same place in both goes together if that makes no fewer pairs."""
    go_together = [[fit(one, other) for one in some] for other in others]
    partner: dict[int, int] = {}

    def finds_one(m: int, asked: set[int]) -> bool:
        for n in sorted(range(len(some)), key=lambda n: n != m):
            if go_together[m][n] and n not in asked:
                asked.add(n)
                taken = next((other for other, one in partner.items() if one == n), None)
                if taken is None or finds_one(taken, asked):
                    partner[m] = n
                    return True
        return False

    for m in sorted(range(len(others)), key=lambda m: not (m < len(some) and go_together[m][m])):
        finds_one(m, set())
    return partner


def _shared(a: Rect, b: Rect) -> float:
    """How much of the smaller one lies within the other, from 0 to 1."""
    wide = max(0, min(a.right, b.right) - max(a.x, b.x))
    high = max(0, min(a.bottom, b.bottom) - max(a.y, b.y))
    return wide * high / min(a.w * a.h, b.w * b.h)


def _is_in(card: DetectedCard, cards: Iterable[DetectedCard]) -> bool:
    """Is it this very object? Equal ones elsewhere do not count."""
    return any(card is c for c in cards)


def _take(cards: list[DetectedCard], taken: Iterable[DetectedCard]) -> None:
    gone = {id(c) for c in taken}
    cards[:] = [c for c in cards if id(c) not in gone]
