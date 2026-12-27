"""Turns the steps of a game into things that move on a virtual clock.

The timeline knows for every moment where each card lies, whether it is sliding or turning over, which banner
is up and where the mouse pointer is. It draws nothing. It also writes the truth: what a perfect observer
would have seen, and when.

Positions are in *scene units*: final pixels divided by the look's zoom.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ...interfaces import Action, Zone, hand_total
from . import game as g
from . import trainer
from .cards import CardArt
from .looks import Area, CardStyle, Fan, Look

NEVER = math.inf

#: Texts between the rounds. The first list must be recognised as a shuffle, the others must not.
SHUFFLE_TEXTS = (
    "SHUFFLING", "Shuffling", "Shuffling...", "Shuffling the shoe...", "Shuffling cards", "SHUFFLE", "Shuffle",
    "Reshuffling", "RESHUFFLE", "Reshuffling the shoe", "New shoe", "NEW SHOE", "New Shoe", "Shuffling the deck",
    "Dealer is shuffling", "Cards are being shuffled", "SHUFFLING THE SHOE", "Shuffle in progress",
    "Cut card - shuffling",
)  # fmt: skip
BET_TEXTS = (
    "Place your bets", "PLACE YOUR BETS", "Place your bet", "Good luck!", "GOOD LUCK", "No more bets",
    "New round", "NEW HAND", "Next hand", "Dealing...", "Bets please", "Click DEAL to start", "New game",
)  # fmt: skip
RESULT_TEXTS = {
    "win": ("You win!", "YOU WIN", "Winner!", "WIN +50", "You win 25", "Dealer busts"),
    "lose": ("Dealer wins", "DEALER WINS", "You lose", "House wins", "Lose -10", "Better luck next time"),
    "push": ("Push", "PUSH", "It's a push", "Stand-off", "Bet returned"),
    "blackjack": ("BLACKJACK!", "Blackjack", "Blackjack pays 3 to 2", "BLACKJACK +75"),
    "bust": ("BUST", "Bust!", "Busted", "Too many"),
}  # fmt: skip


#: What a human player can press, next to "Deal".
_BUTTONS = (Action.HIT, Action.STAND, Action.DOUBLE, Action.SPLIT)


@dataclass(frozen=True, slots=True)
class Truth:
    """Something that became true at scene time ``t``. ``data`` is a line of the truth file."""

    t: float
    data: dict[str, Any]


class Path:
    """A position that changes over time: a list of eased moves."""

    def __init__(self, x: float, y: float) -> None:
        self._moves: list[tuple[float, float, float, float, float, float]] = [(-NEVER, -NEVER, x, y, x, y)]

    def at(self, t: float) -> tuple[float, float]:
        for start, end, x0, y0, x1, y1 in reversed(self._moves):
            if t >= start:
                if t >= end:
                    return x1, y1
                u = (t - start) / (end - start)
                u = 1 - (1 - u) ** 3  # fast at first, then settling
                return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        return self._moves[0][2], self._moves[0][3]

    @property
    def end(self) -> tuple[float, float]:
        return self._moves[-1][4], self._moves[-1][5]

    def go(self, start: float, duration: float, x: float, y: float) -> None:
        here = self.at(start)
        self._moves = [m for m in self._moves if m[0] < start]
        self._moves.append((start, start + duration, *here, x, y))

    def moving(self, t: float) -> bool:
        return any(start <= t < end for start, end, *_ in self._moves)


@dataclass(slots=True)
class CardSprite:
    number: int  # deal order
    card: g.Card
    owner: int
    hand: int
    round: int
    art: CardArt
    path: Path
    born: float
    at_rest: float  # when it first lies still and, if it is dealt open, face up
    face_from: float = 0.0  # its face shows from the middle of this turn on; NEVER while hidden
    turn: tuple[float, float] | None = None
    fade_in: float = 0.0
    leaves: tuple[float, float] = (NEVER, NEVER)
    #: No more cards go to its hand after it: a double, or the card of a split ace.
    last: bool = False
    #: It lies on its side.
    sideways: bool = False
    dealt_sideways: bool = False

    @property
    def size(self) -> tuple[float, float]:
        """Width and height of the room it takes on the table."""
        wide, high = self.art.width, self.art.height
        return (high, wide) if self.sideways else (wide, high)

    @property
    def zone(self) -> Zone:
        return {g.DEALER: Zone.DEALER, g.ME: Zone.PLAYER}.get(self.owner, Zone.OTHER)

    def squeeze(self, t: float) -> float:
        """Width of the card while it turns over: 1 flat, 0 edge-on."""
        if self.turn is None or not self.turn[0] < t < self.turn[1]:
            return 1.0
        return abs(math.cos(math.pi * (t - self.turn[0]) / (self.turn[1] - self.turn[0])))

    def face_up(self, t: float) -> bool:
        return t >= self.face_from

    def opacity(self, t: float) -> float:
        start, end = self.leaves
        out = 1.0 if t < start else 0.0 if t >= end else 1 - (t - start) / (end - start)
        coming = 1.0 if not self.fade_in else min(1.0, max(0.0, (t - self.born) / self.fade_in))
        return out * coming


@dataclass(frozen=True, slots=True)
class Note:
    """A text that is on the table for a while."""

    text: str
    kind: str  # "bets", "result", "shuffle" or "question"
    start: float
    end: float


@dataclass(slots=True)
class _Schedule:
    """Intervals in which something moves, so that still pictures need not be drawn again."""

    spans: list[tuple[float, float]] = field(default_factory=list)

    def add(self, start: float, end: float | None = None) -> None:
        self.spans.append((start, start if end is None else end))

    def any_between(self, since: float, until: float) -> bool:
        self.spans = [s for s in self.spans if s[1] >= since]
        return any(start <= until and end > since for start, end in self.spans)


def place(
    area: tuple[float, float, float, float],
    card: tuple[float, float],
    count: int,
    fan: Fan,
    strip: tuple[float, float],
) -> list[tuple[float, float]]:
    """Top left corners of ``count`` cards of one hand inside ``area``.

    Cards move closer together when the hand gets long, but the index of a covered card (``strip``: its width
    and height) always stays visible, as in any usable simulator.
    """
    left, top, right, bottom = area
    w, h = card
    if fan.kind == "rows":
        in_row = max(3, math.ceil(count / 2))
        dx = max(min(fan.dx * w, (right - left - w) / (in_row - 1)), strip[0])
        dy = max(min(fan.dy * h, bottom - top - h), strip[1])
        wide, tall = w + dx * (min(count, in_row) - 1), h + dy * ((count - 1) // in_row)
        x, y = ((left + right - wide) / 2, (top + bottom - tall) / 2) if fan.centred else (left, top)
        return [(x + dx * (n % in_row), y + dy * (n // in_row)) for n in range(count)]
    gaps = max(1, count - 1)
    dx = max(min(fan.dx * w, (right - left - w) / gaps), strip[0]) if fan.kind != "cascade" else fan.dx * w
    dy = min(abs(fan.dy) * h, max(0.0, bottom - top - h) / gaps)
    if fan.kind == "cascade":
        dy = max(dy, strip[1])
    wide, tall = w + dx * (count - 1), h + dy * (count - 1)
    x = (left + right - wide) / 2 if fan.centred else left
    if fan.centred:
        y = (top + bottom - tall) / 2
    else:
        # Room for a hand of five, so that the first card has a fixed place.
        y = top + max(0.0, bottom - top - h - 4 * dy) / 2
    if fan.dy < 0:  # climbing: the first card is the lowest
        y += dy * (count - 1) if fan.centred else min(4 * dy, max(0.0, bottom - top - h))
        dy = -dy
    return [(x + dx * n, y + dy * n) for n in range(count)]


def total_text(cards: Iterable[g.Card], rng_style: int) -> str:
    """What a badge next to a hand says."""
    values = [c.value for c in cards]
    if not values:
        return ""
    total, soft = hand_total(values)
    if soft and total < 21 and rng_style == 0:
        return f"{total - 10}/{total}"
    if len(values) == 2 and total == 21 and rng_style != 2:
        return "BJ"
    return str(total)


class Timeline:
    """Plays a game on a virtual clock. ``advance(t)`` must be called with growing times."""

    def __init__(
        self,
        look: Look,
        game: g.Game,
        size: tuple[int, int],
        *,
        speed: float = 1.0,
        decision_delay: float = 0.6,
        interactive: bool = False,
    ) -> None:
        self.size = (size[0] / look.zoom, size[1] / look.zoom)
        self.game = game
        self.interactive = interactive
        self._speed = speed
        self._delay = decision_delay
        self._rng = random.Random(f"mock timeline {look.seed}")
        self.look = look
        if look.board.name != "trainer":  # which keeps its sizes, and places its cards by rules of its own
            self.look = look = replace(look, card=self._fitting_style(look, game.rules.max_split_hands))
        self.arts = {
            g.DEALER: self._art(look.dealer_scale),
            g.ME: self._art(1.0),
            **{
                n: self._art(look.others_scale, look.others_card) for n in range(1, len(look.board.seats) + 1)
            },
        }
        self.cards: list[CardSprite] = []
        self.notes: list[Note] = []
        #: Totals next to the hands: (owner, hand) -> [(from when, text), ...]
        self.badges: dict[tuple[int, int], list[tuple[float, str]]] = {}
        #: Which hand is highlighted from when on.
        self.focus: list[tuple[float, tuple[int, int] | None]] = [(0.0, None)]
        self.pointer = Path(self.size[0] * 0.6, self.size[1] * 0.93) if look.motion.pointer else None
        self.waiting: g.Decide | None = None
        self.waiting_for_deal = interactive
        self.finished_at: float | None = None
        self.shoe = self.round = 1
        self._dealt: list[tuple[float, int]] = [(-NEVER, 0)]
        self._hands: dict[tuple[int, int], list[CardSprite]] = {}
        #: My hands that were taken away before the round ended: was one of their cards laid on its side?
        self._turned_gone: dict[int, bool] = {}
        self._steps = game.steps()
        self._queue: list[g.Step] = []
        self._answer: Action | None = None
        self._clock = 0.4
        self._numbers = itertools.count(1)
        self._truth: list[tuple[float, int, dict[str, Any]]] = []
        self._order = itertools.count()
        self._changes = _Schedule()
        self._badge_style = self._rng.randrange(3)
        w, h = self.size
        self._shoe_spot = (w * self._rng.choice([0.93, 0.9, 1.05]), h * self._rng.uniform(-0.1, 0.12))
        self._tray = (w * self._rng.choice([-0.15, 0.05]), h * self._rng.uniform(-0.2, 0.1))

    # .. asking ..

    @property
    def dealer_zone(self) -> tuple[float, float, float, float]:
        return self._zone(self.look.board.dealer)

    @property
    def player_zone(self) -> tuple[float, float, float, float]:
        return self._zone(self.look.board.player)

    def _zone(self, area: Area) -> tuple[float, float, float, float]:
        """What a user would draw around the hand: the area with a little margin."""
        return (
            max(0.0, area.left - 0.012), max(0.0, area.top - 0.02),
            min(1.0, area.right + 0.012), min(1.0, area.bottom + 0.02),
        )  # fmt: skip

    def moved(self, since: float, until: float) -> bool:
        """Could the picture at ``until`` differ from the one at ``since``?"""
        return self._changes.any_between(since, until)

    def truth(self, t: float) -> list[Truth]:
        """Everything that became true up to ``t`` and was not handed out before."""
        out = []
        while self._truth and self._truth[0][0] <= t:
            when, _, data = heapq.heappop(self._truth)
            out.append(Truth(when, data))
        return out

    def cards_left(self, t: float) -> int:
        dealt = next(count for when, count in reversed(self._dealt) if when <= t)
        return 52 * self.game.rules.decks - dealt

    def active_hand(self, t: float) -> tuple[int, int] | None:
        return next((key for when, key in reversed(self.focus) if when <= t), None)

    # .. playing ..

    def advance(self, t: float) -> None:
        self.cards = [c for c in self.cards if c.leaves[1] > t]
        self.notes = [n for n in self.notes if n.end > t]
        self.focus = self.focus[-12:]
        while self._clock <= t and self.finished_at is None and self.waiting is None:
            if self.waiting_for_deal:
                return
            step = self._next()
            if step is None:
                self.finished_at = self._clock
                self._tell(self._clock, {"type": "exit"})
                return
            self._perform(step)

    def answer(self, action: Action, t: float) -> None:
        """I pressed a button of the window."""
        if self.waiting is None or action not in self.waiting.options:
            return
        self.waiting, self._answer = None, action
        self._clock = max(self._clock, t)

    def deal(self, t: float) -> None:
        if self.waiting_for_deal:
            self.waiting_for_deal = False
            self._clock = max(self._clock, t)

    def _next(self) -> g.Step | None:
        if self._queue:
            return self._queue.pop(0)
        try:
            answer, self._answer = self._answer, None
            return self._steps.send(answer) if answer is not None else next(self._steps)
        except StopIteration:
            return None

    def _perform(self, step: g.Step) -> None:
        match step:
            case g.StartRound():
                self._start_round(step)
            case g.Deal():
                self._deal(step)
            case g.Reveal():
                self._reveal()
            case g.Decide():
                self._decide(step)
            case g.Decision():
                self._decision(step)
            case g.Split():
                self._split(step)
            case g.ClearHand(owner=owner, hand=hand):
                if owner == g.ME:
                    self._turned_gone[hand] = any(
                        card.dealt_sideways for card in self._hands.get((owner, hand), [])
                    )
                self._clock += self._time(0.45)
                self._clear([(owner, hand)], self._clock)
                self._clock += self._time(0.4)
            case g.EndRound():
                self._end_round(step)
            case g.Shuffle(shoe=shoe):
                self._shuffle(shoe)

    # .. one method per step ..

    def _start_round(self, step: g.StartRound) -> None:
        self.shoe, self.round = step.shoe, step.round
        if self.look.motion.bets_message and not self.interactive:
            self._note(self._rng.choice(BET_TEXTS), "bets", self._clock, self._time(0.8))
            self._clock += self._time(self._rng.choice([0.5, 0.9, 1.1]))
        self._wander()

    def _deal(self, step: g.Deal) -> None:
        look, start = self.look, self._clock
        key = (step.owner, step.hand)
        hand = self._hands.setdefault(key, [])
        art = self.arts[step.owner]
        motion = look.motion
        opening = len(hand) < 2 and not any(h > 0 for _, h in self._hands)
        style = motion.arrival
        slide = self._time(motion.slide)
        turn = self._time(motion.flip) if style == "slide and flip" and step.face_up else 0.0
        path = Path(*self._shoe_spot)
        sprite = CardSprite(next(self._numbers), step.card, *key, self.round, art, path, start, start)
        if step.owner == g.DEALER and look.hole_card_left and len(hand) == 1:
            # The hidden card goes to the left of the open one, whichever was dealt first.
            hand.insert(0 if not step.face_up else 1, sprite)
        else:
            hand.append(sprite)
        sprite.last = (
            self.look.board.name == "trainer" and step.owner == g.ME and (step.doubled or step.split_ace)
        )
        self._settle(key, start, skip=sprite)
        x, y, sprite.sideways = self._spots(key)[hand.index(sprite)]
        sprite.dealt_sideways = sprite.sideways
        if style in ("slide", "slide and flip"):
            sprite.path.go(start, slide, x, y)
            sprite.at_rest = start + slide + turn
            if turn:
                sprite.turn = (start + slide, sprite.at_rest)
                sprite.face_from = start + slide + turn / 2
        else:
            sprite.path = Path(x, y)
            if style == "fade":
                sprite.fade_in = self._time(0.2)
                sprite.at_rest = start + sprite.fade_in
        self._changes.add(start, sprite.at_rest)
        # A card laid to the left of another is tucked under it, or it would hide that card's index.
        place = hand.index(sprite) + 1
        self.cards.insert(self.cards.index(hand[place]) if place < len(hand) else len(self.cards), sprite)
        self._dealt = [*self._dealt[-20:], (start, self._dealt[-1][1] + 1)]
        if step.face_up:
            self._tell(sprite.at_rest, self._card_line(sprite))
            self._update_badge(key, sprite.at_rest)
        else:
            sprite.face_from = NEVER
            self._tell(sprite.at_rest, {"type": "hole"})
        if not (motion.deal_at_once and opening):
            self._clock += max(self._time(motion.interval), sprite.at_rest - start)
        elif step.owner == g.DEALER and len(hand) == 2:
            self._clock += self._time(motion.interval)

    def _reveal(self) -> None:
        hand = self._hands[(g.DEALER, 0)]
        hole = next(c for c in hand if c.face_from == NEVER)
        start, turn = self._clock + self._time(0.15), self._time(self.look.motion.flip)
        if turn:
            hole.turn = (start, start + turn)
        hole.face_from = start + turn / 2
        self._changes.add(start, start + turn)
        self._tell(start + turn, self._card_line(hole))
        self._update_badge((g.DEALER, 0), start + turn)
        self._focus((g.DEALER, 0), start)
        self._clock = start + turn + self._time(self.look.motion.interval * 0.8)

    def _decide(self, step: g.Decide) -> None:
        self._focus((step.owner, step.hand), self._clock)
        if (
            step.dealer.value == 1
            and len(step.cards) == 2
            and not step.from_split
            and self._rng.random() < 0.5
        ):
            self._note("Insurance?", "question", self._clock, self._time(0.6))
        if self.interactive:
            self.waiting = step
            return
        delay = self._time(self._delay) * self._rng.uniform(0.8, 1.2)
        self._point_at(self.button_spot(self._rng.randrange(4)), self._clock + 0.4 * delay, 0.5 * delay)
        self._clock += delay

    def _decision(self, step: g.Decision) -> None:
        self._tell(
            self._clock,
            {
                "type": "decision",
                "hand": step.hand,
                "cards": [c.label for c in step.cards],
                "dealer": step.dealer.label,
                "action": str(step.action),
            },
        )
        if self._rng.random() < 0.3:
            self._wander()
        self._clock += self._time(0.1)

    def _split(self, step: g.Split) -> None:
        start, shift = self._clock, self._time(self.look.motion.shift)
        mine = sorted(h for owner, h in self._hands if owner == step.owner)
        for n in reversed([h for h in mine if h > step.hand]):
            self._rename((step.owner, n), (step.owner, n + 1))
        if step.owner == g.ME:
            self._turned_gone = {n + (n > step.hand): flag for n, flag in self._turned_gone.items()}
        first, second = self._hands[(step.owner, step.hand)]
        second.hand = step.hand + 1
        self._hands[(step.owner, step.hand)] = [first]
        self._hands[(step.owner, step.hand + 1)] = [second]
        for owner, n in list(self._hands):
            if owner == step.owner:
                self._settle((owner, n), start)
        for n in (step.hand, step.hand + 1):
            self._update_badge((step.owner, n), start)
        self._tell(start + shift, {"type": "split"})
        self._clock = start + shift + self._time(0.3)

    def _end_round(self, step: g.EndRound) -> None:
        motion = self.look.motion
        mine = step.results[g.ME]
        self._focus(None, self._clock)
        lasting = self._time(motion.result_time)
        text = self._rng.choice(RESULT_TEXTS[mine[0]])
        if self._rng.random() < 0.8:
            self._note(text, "result", self._clock + 0.25 * lasting, 0.75 * lasting)
        end = self._clock + lasting
        following = self._next()
        if isinstance(following, g.Shuffle) and motion.shuffle_before_clearing:
            following = None
            end = self._clock + 0.5 * lasting
            self._banner(step.shoe, end)
            end += self._time(motion.shuffle_time) + 0.2
        if following is not None:
            self._queue.append(following)
        owners = sorted(self._hands)
        present = {
            n: any(card.dealt_sideways for card in hand)
            for (who, n), hand in self._hands.items()
            if who == g.ME
        }
        sideways = self._turned_gone | present
        turned = [sideways.get(n, False) for n in range(len(step.units[g.ME]))]
        self._turned_gone = {}
        gone = self._clear(owners, end)
        paid = {"units": list(step.units[g.ME]), "doubled": list(step.doubled[g.ME]), "turned": turned}
        self._tell(gone, {"type": "round_end"} | paid)
        self.badges.clear()
        self._changes.add(end)
        self._clock = gone + self._time(motion.empty_time)
        self._hands = {}
        self.waiting_for_deal = self.interactive

    def _shuffle(self, shoe: int) -> None:
        self._clock += self._time(0.2)
        self._banner(shoe, self._clock)
        self._clock += self._time(self.look.motion.shuffle_time + self._rng.uniform(0.0, 0.6))

    def _banner(self, shoe: int, start: float) -> None:
        self.shoe = shoe
        self._dealt.append((start, 0))
        text = self._rng.choice(SHUFFLE_TEXTS)
        self._note(text, "shuffle", start, self._time(self.look.motion.shuffle_time))
        self._tell(start, {"type": "shuffle"})

    # .. helpers ..

    def _time(self, seconds: float) -> float:
        return seconds / self._speed

    def _tell(self, t: float, data: dict[str, Any]) -> None:
        kind = data["type"]
        if kind != "exit":
            data["shoe"] = self.shoe
        if kind not in ("exit", "shuffle"):
            data["round"] = self.round
        heapq.heappush(self._truth, (t, next(self._order), data))

    def _card_line(self, sprite: CardSprite) -> dict[str, Any]:
        return {
            "type": "card",
            "seq": sprite.number,
            "label": sprite.card.label,
            "suit": sprite.card.suit,
            "zone": str(sprite.zone),
            "hand": sprite.hand,
        }

    def _note(self, text: str, kind: str, start: float, lasting: float) -> None:
        self.notes.append(Note(text, kind, start, start + lasting))
        self._changes.add(start)
        self._changes.add(start + lasting)

    def _focus(self, key: tuple[int, int] | None, t: float) -> None:
        self.focus.append((t, key))
        self._changes.add(t)

    def _update_badge(self, key: tuple[int, int], t: float) -> None:
        shown = [c.card for c in self._hands[key] if c.face_from != NEVER]
        self.badges.setdefault(key, []).append((t, total_text(shown, self._badge_style)))
        self._changes.add(t)

    def _rename(self, old: tuple[int, int], new: tuple[int, int]) -> None:
        self._hands[new] = self._hands.pop(old)
        for sprite in self._hands[new]:
            sprite.hand = new[1]
        if old in self.badges:
            self.badges[new] = self.badges.pop(old)

    def _clear(self, keys: Sequence[tuple[int, int]], start: float) -> float:
        """Takes hands off the table. Returns when the last card is gone."""
        motion = self.look.motion
        lasting = 0.0 if motion.clear == "vanish" else self._time(0.25)
        end = start
        for n, key in enumerate(keys):
            begin = start + (self._time(0.18) * n if motion.clear_one_by_one else 0.0)
            for sprite in self._hands.pop(key, []):
                end = begin + lasting
                if motion.clear == "sweep":
                    sprite.path.go(begin, lasting * 1.2, *self._tray)
                sprite.leaves = (end if motion.clear == "sweep" else begin, end)
                self._changes.add(begin, end)
            self.badges.pop(key, None)
        return end

    def _wander(self) -> None:
        """The pointer crosses the table on its way to somewhere, sometimes stopping for a moment."""
        if self.pointer is None or self._rng.random() < 0.4:
            return
        w, h = self.size
        start = self._clock + self._time(self._rng.uniform(0.0, 0.5))
        over = (w * self._rng.uniform(0.2, 0.8), h * self._rng.uniform(0.15, 0.8))
        self._point_at(over, start, self._time(0.35))
        away = (w * self._rng.uniform(0.1, 0.9), h * self._rng.uniform(0.9, 0.97))
        self._point_at(away, start + self._time(self._rng.uniform(0.4, 0.8)), self._time(0.35))

    def _point_at(self, spot: tuple[float, float], start: float, lasting: float) -> None:
        if self.pointer is not None:
            self.pointer.go(start, lasting, *spot)
            self._changes.add(start, start + lasting)

    def button_spot(self, n: int) -> tuple[float, float]:
        """Centre of the n-th action button."""
        x, y, w, h = self.button_box(n)
        return x + w * 0.6, y + h * 0.6

    def button_box(self, n: int) -> tuple[float, float, float, float]:
        w, h = self.size
        if self.look.table.buttons == "column":
            return w * 0.885, h * (0.68 + 0.058 * n), w * 0.1, h * 0.048
        return w * (0.27 + 0.12 * n), h * 0.925, w * 0.105, h * 0.058

    def choices(self) -> list[tuple[str, tuple[float, float, float, float], bool]]:
        """The buttons for a human player: text, place, and whether it can be pressed now."""
        w, h = self.size
        options = self.waiting.options if self.waiting is not None else ()
        texts = [("Deal", self.waiting_for_deal)]
        texts += [(str(action).capitalize(), action in options) for action in _BUTTONS]
        return [
            (text, (w * (0.23 + 0.11 * n), h * 0.925, w * 0.1, h * 0.058), ready)
            for n, (text, ready) in enumerate(texts)
        ]

    def press(self, x: float, y: float, t: float) -> None:
        """Somebody clicked at this place, in scene units."""
        for text, (left, top, wide, high), ready in self.choices():
            if ready and left <= x < left + wide and top <= y < top + high:
                self._changes.add(t)
                if text == "Deal":
                    self.deal(t)
                else:
                    self.answer(Action(text.lower()), t)
                return

    # .. layout ..

    def _area(self, key: tuple[int, int]) -> tuple[float, float, float, float]:
        """The part of the table that belongs to one hand, in scene units."""
        owner, hand = key
        board = self.look.board
        area = {g.DEALER: board.dealer, g.ME: board.player}.get(owner) or board.seats[owner - 1]
        w, h = self.size
        left, right = area.left * w, area.right * w
        hands = max(1, sum(1 for o, _ in self._hands if o == owner))
        if hands > 1:
            order = sorted(n for o, n in self._hands if o == owner)
            gap = 0.03 * (right - left)
            width = (right - left - gap * (hands - 1)) / hands
            left += order.index(hand) * (width + gap)
            right = left + width
        return left, area.top * h, right, area.bottom * h

    def _spots(self, key: tuple[int, int]) -> list[tuple[float, float, bool]]:
        """Where each card of a hand belongs, and whether it lies on its side."""
        if self.look.board.name != "trainer":
            return [(x, y, False) for x, y in self._places(key)]
        owner, hand = key
        w, h = self.size
        middle, z = w / 2, self.look.zoom

        def lying(mine: int) -> int | None:
            return next((n for n, c in enumerate(self._hands[(g.ME, mine)]) if c.last), None)

        mine = sorted(n for o, n in self._hands if o == g.ME)
        held = [(len(self._hands[(g.ME, n)]), lying(n)) for n in mine]
        seated = len(self.look.board.seats)
        if owner == g.ME:
            places = trainer.my_hands(held, alone=not seated)[mine.index(hand)]
            top = trainer.MY_TOP * h
            found = [(middle + x, top + y, side) for x, y, side in places]
        elif owner == g.DEALER:
            found = [
                (middle + x, trainer.DEALER_TOP * h, False) for x in trainer.dealer(len(self._hands[key]))
            ]
        else:
            counts = [len(self._hands.get((n, 0), ())) for n in range(1, seated + 1)]
            rows = trainer.seats(counts, my_place=self.look.board.my_place, gap=trainer.seat_gap(held))
            found = [(middle + x, trainer.SEAT_TOP * h, False) for x in rows[owner - 1]]
        return [(round(x * z) / z, round(y * z) / z, side) for x, y, side in found]

    def _places(self, key: tuple[int, int]) -> list[tuple[float, float]]:
        art = self.arts[key[0]]
        count = len(self._hands[key])
        reserved = 0
        if key[0] == g.DEALER and self.look.hole_card_left and count == 1:
            reserved = 1 if self._hands[key][0].face_from != NEVER else 0
            count = 2
        fan = fan_of(self.look, key[0])
        spots = place(self._area(key), (art.width, art.height), count, fan, self._strip(art))
        # Most programs put resting cards on whole pixels.
        z = self.look.zoom
        return [(round(x * z) / z, round(y * z) / z) for x, y in spots][reserved:]

    def _strip(self, art: CardArt) -> tuple[float, float]:
        """How much of a covered card must stay visible: its index and a little paper after it."""
        paper = max(0.045 * art.width, 4.0 / self.look.zoom)
        return art.index_width + paper, art.index_height + paper

    def _settle(self, key: tuple[int, int], start: float, skip: CardSprite | None = None) -> None:
        """Moves the cards of a hand to where they belong now."""
        shift = self._time(self.look.motion.shift)
        # On the trainer's table, one hand's cards move all the others.
        for each in list(self._hands) if self.look.board.name == "trainer" else [key]:
            for sprite, (x, y, sideways) in zip(self._hands[each], self._spots(each), strict=True):
                if sprite is skip or sprite.path.end == (x, y):
                    continue
                sprite.sideways = sideways
                sprite.path.go(start, shift, x, y)
                self._changes.add(start, start + shift)

    # .. sizes ..

    def _art(self, scale: float, style: CardStyle | None = None) -> CardArt:
        look = self.look
        height = max(look.card.height * scale, 66.0) / look.zoom
        return CardArt(style or look.card, height, look.seed, look.zoom)

    def _fitting_style(self, look: Look, max_hands: int) -> CardStyle:
        """Smaller cards, and if need be a smaller index, until every hand has room."""
        board, style = look.board, look.card
        demands = [
            (board.dealer, fan_of(look, g.DEALER), 6, 1, look.dealer_scale),
            (board.player, fan_of(look, g.ME), 5, max_hands, 1.0),
            *((seat, fan_of(look, 1), 5, 1, look.others_scale) for seat in board.seats),
        ]
        while not all(self._fits(style, *demand) for demand in demands):
            if style.height > 78:
                style = replace(style, height=style.height * 0.95)
            elif style.rank_height * style.height > 9.5:
                style = replace(style, rank_height=style.rank_height * 0.93)
                if style.face == "jumbo" and style.rank_height < 0.24:
                    style = replace(style, face="big suit")
            else:
                break
        return style

    def _fits(self, style: CardStyle, area: Area, fan: Fan, cards: int, hands: int, scale: float) -> bool:
        """Has a hand of that many cards room in the area, when it is shared by that many hands?"""
        w, h = self.size
        art = CardArt(style, max(style.height * scale, 66.0) / self.look.zoom, 0, self.look.zoom)
        strip_x, strip_y = self._strip(art)
        room_x = (area.right - area.left) * w * (1 - 0.03 * (hands - 1)) / hands
        room_y = (area.bottom - area.top) * h
        if fan.kind == "cascade":
            return art.height + strip_y * (cards - 1) <= room_y and art.width <= room_x
        if fan.kind == "rows":
            return art.height + strip_y <= room_y and art.width + strip_x * 2 <= room_x
        return art.width + strip_x * (cards - 1) <= room_x and art.height <= room_y


def fan_of(look: Look, owner: int) -> Fan:
    """How somebody's cards are fanned. Other players: like mine, but side by side takes too much room."""
    if owner == g.DEALER:
        return look.dealer_fan
    if owner == g.ME or look.my_fan.kind != "side":
        return look.my_fan
    return replace(look.my_fan, kind="fan", dx=0.4)
