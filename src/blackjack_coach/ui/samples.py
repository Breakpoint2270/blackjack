"""Example states: one for everything the panel, the pad, the report and the review can look like.

They serve the preview pictures (``python -m blackjack_coach.ui.preview``) and the tests, so a state that is
drawn in the README is also a state that is tested.

The numbers are not invented. Every state belongs to one of three shoes, counts and next-card odds are
worked out from it here, and the EVs, bust chances and edges are what the maths engine answered for exactly
these cards. The rounds in the reports are drawn by lot, with the chances of real ones.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter

from ..interfaces import (
    LABEL_TO_VALUE,
    Action,
    AddCard,
    Advice,
    BetAdvice,
    CardQuestion,
    CardView,
    Counts,
    DealerOdds,
    DecisionRecord,
    EdgeEstimate,
    Guess,
    Habit,
    HandQuery,
    HandView,
    LastRound,
    Level,
    Mode,
    PanelState,
    PlayedRound,
    ReportState,
    Review,
    ReviewState,
    RoundQuestion,
    RoundView,
    SameCardQuestion,
    ShuffleQuestion,
    TotalQuestion,
    Zone,
    describe_hand,
    full_shoe,
    hand_total,
    remove_cards,
    running_count,
    true_count,
)
from ..reckoning import reckon
from . import theme

DECKS = 8


def _shoe(*seen: int) -> Counts:
    return tuple(f - s for f, s in zip(full_shoe(DECKS), seen, strict=True))  # type: ignore[return-value]


FRESH = full_shoe(DECKS)
RICH = _shoe(10, 14, 15, 13, 16, 14, 13, 12, 12, 52)  # running +10
TENS = _shoe(12, 17, 16, 18, 17, 19, 14, 13, 14, 44)  # running +31
POOR = _shoe(13, 12, 12, 11, 13, 12, 12, 12, 11, 54)  # running -7


@dataclass(frozen=True, slots=True)
class _Answer:
    """What the engine said about one hand."""

    evs: Mapping[Action, float]
    bust: float
    dealer_bust: float
    insurance: float | None = None


S, H, D, P, R = Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT, Action.SURRENDER

_ENGINE = {
    "sixteen": _Answer({S: -0.554746, H: -0.561324, D: -1.122648}, 0.6196, 0.2226),
    "eleven": _Answer({S: -0.136093, H: 0.368473, D: 0.736946}, 0.0, 0.4320),
    "soft": _Answer({S: -0.193306, H: -0.116101, D: -0.312109}, 0.0, 0.2220),
    "eights": _Answer({S: -0.549352, H: -0.562019, D: -1.124038, P: -0.507605}, 0.6196, 0.2253),
    # The same pair at a table with resplits, double after split and late surrender.
    "liberal": _Answer({S: -0.549352, H: -0.562019, D: -1.124038, P: -0.490233, R: -0.5}, 0.6196, 0.2253),
    "natural": _Answer({S: 1.5}, 0.0, 0.1687, -0.0702),
    "nineteen": _Answer({S: 0.272454, H: -0.713652, D: -1.427304}, 0.8391, 0.1693, -0.0702),
    "nineteen_tens": _Answer({S: 0.283981, H: -0.735939, D: -1.471877}, 0.8519, 0.1966, 0.0873),
    "nineteen_seven": _Answer({S: 0.629320, H: -0.694927, D: -1.389853}, 0.8347, 0.2606),
    "twelve": _Answer({S: -0.231231, H: -0.197804, D: -0.395608}, 0.2915, 0.3844),
    "two_first": _Answer({S: -0.479150, H: 0.299342}, 0.0, 0.2604),
    "two_second": _Answer({S: 0.409957, H: -0.588469}, 0.7667, 0.2604),
    "four_first": _Answer({S: 0.413258, H: -0.586943, D: -1.173886}, 0.7660, 0.2560),
    "four_second": _Answer({S: -0.487908, H: 0.298919, D: 0.482860}, 0.0, 0.2560),
    "four_third": _Answer({S: -0.487908, H: -0.392508}, 0.5447, 0.2560),
    "four_fourth": _Answer({S: -0.111723, H: -0.471882, D: -0.943763}, 0.6851, 0.2560),
}


class _Table:
    """Lays out cards and turns them into a consistent ``PanelState``."""

    def __init__(self, shoe: Counts, *, dealer: str = "", others: str = "", unsure: str = "") -> None:
        self._shoe = shoe
        self._unsure = unsure
        self._next_id = 1
        self._hands: list[tuple[tuple[CardView, ...], str, str | None, bool]] = []
        self.dealer = self._lay(dealer)
        self.others = self._lay(others)

    def _lay(self, labels: str) -> tuple[CardView, ...]:
        views = []
        for label in labels.split():
            views.append(CardView(self._next_id, label, label == self._unsure))
            self._next_id += 1
        return tuple(views)

    def hand(
        self, labels: str, status: str = "playing", answer: str | None = None, *, split: bool = False
    ) -> _Table:
        self._hands.append((self._lay(labels), status, answer, split))
        return self

    def state(self, *, edge: float | None = None, stake: float = 0, kelly: float = 0, **fields) -> PanelState:
        mine = [cards for cards, *_ in self._hands]
        on_table = [LABEL_TO_VALUE[c.label] for pile in (*mine, self.dealer, self.others) for c in pile]
        unseen = remove_cards(self._shoe, on_table)
        up = LABEL_TO_VALUE[self.dealer[0].label] if self.dealer else None
        hands = tuple(self._view(*spec, up, unseen) for spec in self._hands)
        deciding = any(h.status == "playing" for h in hands)
        estimate = None if edge is None else EdgeEstimate(edge, 1.3, "exact")
        bet = None if estimate is None else _bet(estimate, stake, kelly)
        return PanelState(
            **{
                "version": 1,
                "hands": hands,
                "dealer": self.dealer,
                "others": self.others,
                "next_card": _next_card_odds(unseen, up if deciding else None),
                "cards_seen": 52 * DECKS - sum(unseen),
                "cards_left": sum(unseen),
                "running_count": running_count(unseen, DECKS),
                "true_count": true_count(unseen, DECKS),
                "edge": estimate,
                "bet": bet,
                "can_undo": True,
                "decisions_logged": 42,
                "ev_lost": 0.312,
                "balance": 10_250.0,
                "stake": stake or 10.0,
                "last_round": LastRound(25.0, 25.0),
                **fields,
            }
        )

    def _view(self, cards, status, answer, split, up, unseen) -> HandView:
        values = tuple(LABEL_TO_VALUE[c.label] for c in cards)
        total, soft = hand_total(values)
        advice = None
        if answer is not None:
            a = _ENGINE[answer]
            advice = Advice(
                query=HandQuery(values, up, unseen, split, len(self._hands)),
                best=max(a.evs, key=a.evs.__getitem__),
                evs=a.evs,
                next_card=_next_card_odds(unseen, up),
                bust_if_hit=a.bust,
                dealer=DealerOdds(0.0, 0.0, 0.0, 0.0, 0.0, a.dealer_bust, 0.0),
                insurance_ev=a.insurance,
            )
        pending = status == "playing" and advice is None
        return HandView(cards, total, soft, split, status, advice, pending)


def _bet(edge: EdgeEstimate, stake: float, kelly: float) -> BetAdvice:
    if edge.edge <= 0:
        reason = f"The house has the edge ({100 * edge.edge:+.2f}%). Sit this one out."
        return BetAdvice(0.0, True, edge.edge, 0.0, reason)
    return BetAdvice(
        stake, False, edge.edge, kelly, f"Edge {100 * edge.edge:+.2f}%, half Kelly suggests {stake:g}."
    )


def _next_card_odds(unseen: Counts, up: int | None) -> tuple[float, ...]:
    """Chance of each value for the next card. With an ace or ten up the dealer has already checked for
    blackjack, so the hole card is known not to complete one, and that shifts the odds a little."""
    total = sum(unseen)
    plain = [n / total for n in unseen]
    if up not in (1, 10):
        return tuple(plain)
    completes = unseen[(10 if up == 1 else 1) - 1]
    no_blackjack = 1 - completes / total
    return tuple(
        p * (1 - (completes - (value == (10 if up == 1 else 1))) / (total - 1)) / no_blackjack
        for value, p in enumerate(plain, start=1)
    )


def card_corner(label: str, *, blur: bool = True) -> np.ndarray:
    """A picture of a card's corner as the capture delivers it (BGR), a bit out of focus."""
    small = QImage(26, 34, QImage.Format.Format_BGR888)
    small.fill(theme.color("#F7F5F0"))
    painter = QPainter(small)
    painter.setPen(theme.color("#B3261E"))
    painter.setFont(theme.font(24, theme.STRONG))
    painter.drawText(QPointF(6, 26), label)
    if blur:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.color("#3D6BB3"))
        painter.drawEllipse(QPointF(24, 32), 13, 12)  # a chip lies over the edge
    painter.end()
    shown = small.scaled(52, 68, mode=Qt.TransformationMode.SmoothTransformation)
    shown = shown.convertToFormat(QImage.Format.Format_BGR888)
    rows = np.frombuffer(shown.constBits(), np.uint8).reshape(shown.height(), shown.bytesPerLine())
    return rows[:, : 3 * shown.width()].reshape(shown.height(), shown.width(), 3).copy()


def table_picture(width: int, height: int) -> QImage:
    """A plain blackjack table filling the middle of a desktop, for the region selector."""
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(theme.color("#8A99A8"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(width / 1280, height / 800)
    painter.fillRect(180, 110, 760, 560, theme.color("#D9DDE0"))  # the window of the simulator
    painter.fillRect(184, 136, 752, 530, theme.color("#2C6B4A"))
    piles = (((500, 170), "K"), ((470, 480), "10 6"), ((250, 400), "9 5"), ((740, 400), "A 7 2"))
    for (x, y), labels in piles:
        for n, label in enumerate(labels.split()):
            card = QRectF(x + 30 * n, y - 4 * n, 64, 92)
            painter.setPen(theme.color("#4A4A4A"))
            painter.setBrush(theme.color("#FBFAF6"))
            painter.drawRoundedRect(card, 6, 6)
            painter.setPen(theme.color("#B3261E" if n % 2 else "#1E1E1E"))
            painter.setFont(theme.font(24, theme.STRONG))
            painter.drawText(card.topLeft() + QPointF(6, 26), label)
    painter.end()
    return image


FIRST_START = "Preparing the maths, this takes up to a minute the first time"
LONG_WARNING = (
    "The table looks different from before. Its window may have been moved, or have another size than when you "
    "chose it. Choose it again from the menu, or switch to manual entry until it is back in its old place."
)
MISSED_SHUFFLE = (
    "318 of 416 cards are out, more than your usual reshuffle point. Was the shoe shuffled before this round?"
)
SAME_ROUND = (
    "Counted before: 10 4 against 9. On the table now: K 4 against 5. The same cards must not count twice."
)
MISSED_CARD = TotalQuestion(
    Zone.PLAYER, (CardView(2, "10"), CardView(3, "2")), "17", AddCard(5, Zone.PLAYER, hand=0)
)


def _finished_rounds() -> tuple[RoundView, ...]:
    """The two rounds before the one of the "stand" sample, newest first."""

    def lay(labels: str, first_id: int) -> tuple[CardView, ...]:
        return tuple(CardView(first_id + n, label) for n, label in enumerate(labels.split()))

    return (
        RoundView(2, lay("9 8", 200), (lay("10 3 5", 210),), lay("4 J 7", 220)),
        RoundView(1, lay("A K", 240), (lay("9 9", 250),), lay("2 Q", 260)),
    )


def panel_samples() -> dict[str, PanelState]:
    """Name to state, in the order of a round."""
    manual, screen = {"mode": Mode.MANUAL}, {"mode": Mode.SCREEN}
    fresh = {"decisions_logged": 0, "ev_lost": 0.0, "can_undo": False}
    rich = {"edge": 0.006518, "stake": 25, "kelly": 50.2}
    sixteen = {"edge": 0.005294, "stake": 20, "kelly": 40.9}
    split_four = {"edge": 0.013332, "stake": 45, "kelly": 99.8}

    decision = _Table(RICH, dealer="K").hand("10 6", answer="sixteen").state(**screen, **sixteen)
    decision = replace(decision, past=_finished_rounds())
    sixteen_v_ten = decision.hands[0]
    testing = replace(decision, hands=(replace(sixteen_v_ten, hidden=True),), test_me=True, score=(7, 9))
    answer = Guess(Action.HIT, Action.STAND, 0.0057)
    answered = replace(testing, hands=(replace(sixteen_v_ten, guess=answer),), score=(7, 10))
    four = (
        _Table(RICH, dealer="7")
        .hand("8 K", answer="four_first", split=True)
        .hand("8 3", answer="four_second", split=True)
        .hand("8 5 2", answer="four_third", split=True)
        .hand("8 9", answer="four_fourth", split=True)
    )
    unsure = _Table(RICH, dealer="7", unsure="9").hand("10 9", answer="nineteen_seven")
    question = CardQuestion(3, "9", (("9", 0.71), ("8", 0.16), ("6", 0.07), ("3", 0.02)), card_corner("9"))

    states = {
        "first-start": _Table(FRESH).state(
            **manual, **fresh, level=Level.BUSY, status=FIRST_START, edge_pending=True
        ),
        "idle-manual": _Table(FRESH).state(**manual, **fresh, edge=-0.006072),
        "idle-screen": _Table(RICH).state(**screen, **rich),
        "sitting-out": _Table(POOR).state(**screen, edge=-0.011833),
        "waiting-manual": _Table(RICH).hand("10", "waiting").state(**manual, **sixteen, target=Zone.DEALER),
        "waiting-screen": _Table(RICH, others="5 K").hand("10 6", "waiting").state(**screen, **sixteen),
        "thinking": _Table(RICH, dealer="K")
        .hand("10 6 2")
        .state(**screen, edge=0.006073, stake=20, kelly=46.9),
        "stand": decision,
        "test-me": testing,
        "test-me-answered": answered,
        "double": _Table(RICH, dealer="6")
        .hand("6 5", answer="eleven")
        .state(**screen, edge=0.009746, stake=35, kelly=74.9),
        "soft-hit": _Table(RICH, dealer="9")
        .hand("A 7", answer="soft")
        .state(**screen, edge=0.005783, stake=20, kelly=44.5),
        "split": _Table(RICH, dealer="Q")
        .hand("8 8", answer="eights")
        .state(**manual, edge=0.005670, stake=20, kelly=43.7),
        "five-options": _Table(RICH, dealer="J")
        .hand("8 8", answer="liberal")
        .state(**manual, edge=0.009115, stake=30, kelly=69.5),
        "insurance-bad": _Table(RICH, dealer="A")
        .hand("10 9", answer="nineteen")
        .state(**screen, edge=0.004033, stake=15, kelly=31.1),
        "insurance-good": _Table(TENS, dealer="A")
        .hand("10 9", answer="nineteen_tens")
        .state(**screen, edge=0.030862, stake=110, kelly=228.6),
        "blackjack": _Table(RICH, dealer="6 K Q")
        .hand("A K", "blackjack")
        .state(**screen, edge=0.003130, stake=10, kelly=24.3),
        "blackjack-ace": _Table(RICH, dealer="A")
        .hand("A K", "blackjack", "natural")
        .state(**screen, edge=0.003196, stake=10, kelly=24.6),
        "bust": _Table(RICH, dealer="K")
        .hand("10 6 9", "bust")
        .state(**screen, edge=0.004997, stake=15, kelly=38.7),
        "two-hands": _Table(RICH, dealer="7")
        .hand("8 3", answer="two_first", split=True)
        .hand("8 K", answer="two_second", split=True)
        .state(**manual, edge=0.007364, stake=25, kelly=56.7),
        "four-hands": four.state(**manual, **split_four, active_hand=1),
        "others": _Table(POOR, dealer="4", others="5 K 9 2")
        .hand("10 2", answer="twelve")
        .state(**screen, edge=-0.010216),
        "question": unsure.state(
            **screen, edge=0.005891, stake=20, kelly=45.3, question=question, questions_waiting=2
        ),
        "shuffle-question": replace(decision, question=ShuffleQuestion(MISSED_SHUFFLE), questions_waiting=0),
        "round-question": replace(decision, question=RoundQuestion(SAME_ROUND), questions_waiting=0),
        "same-card-question": replace(
            decision, question=SameCardQuestion(2, "6", Zone.PLAYER), questions_waiting=0
        ),
        "total-question": _Table(POOR, dealer="4")
        .hand("10 2", answer="twelve")
        .state(**screen, edge=-0.010216, question=MISSED_CARD, questions_waiting=0, doubted=(2, 3)),
        "paused": replace(decision, paused=True, status="Paused"),
        "warning": replace(decision, level=Level.WARN, status=LONG_WARNING),
        "error": _Table(RICH).state(
            **screen, **rich, level=Level.ERROR, status="The screen could not be captured. Trying again."
        ),
    }
    crowd = "K 5 9 2 10 Q 7 4 J 3 8 A 6 10 2 K 9 5 7 J"
    fullest = (
        _Table(RICH, dealer="7", others=crowd, unsure="5")
        .hand("8 K", answer="four_first", split=True)
        .hand("8 3", answer="four_second", split=True)
        .hand("8 5 2", answer="four_third", split=True)
        .hand("8 9", answer="four_fourth", split=True)
    )
    states["fullest"] = fullest.state(
        **screen,
        **split_four,
        active_hand=2,
        question=CardQuestion(3, "5", (("5", 0.58), ("6", 0.21), ("3", 0.09)), card_corner("5")),
        questions_waiting=3,
        level=Level.WARN,
        status=LONG_WARNING,
    )
    return states


# -- The session report --

_MORNING = 1_798_790_400.0
_DAY = 86_400.0


def _rounds(
    seed: int, number: int, *, bets: tuple[float, ...] = (10.0,), unseen: float = 0.0, logged: bool = True
) -> list[PlayedRound]:
    """As they come at a real table: 43 of 100 are won and 48 lost, some at double the bet or paid 3 to 2."""
    lot, played = random.Random(seed), []
    for n in range(number):
        (units,) = lot.choices((-2.0, -1.0, 0.0, 1.0, 1.5, 2.0), (4.2, 43.9, 8.6, 33.3, 4.5, 5.5))
        edge = lot.gauss(-0.005, 0.006)
        bet = lot.choice(bets) if edge > 0 else bets[0]
        wrong = logged and lot.random() < 0.07
        net = None if lot.random() < unseen else units * bet
        lost = lot.choice((0.008, 0.02, 0.055, 0.16)) if wrong else 0.0
        moves = (1, int(wrong), lost, 0) if logged else (0, 0, 0.0, 1)
        played.append(PlayedRound(1 + n // 40, 1 + n % 40, bet, net, edge, 1.31, *moves))
    return played


def report_samples() -> dict[str, ReportState]:
    """Name -> state, for every kind of thing the report can look like."""

    def state(rounds: list[PlayedRound], *earlier: list[PlayedRound]) -> ReportState:
        everything, sessions = reckon([]), []
        for n, session in enumerate(earlier):
            sessions.append((_MORNING + n * _DAY, reckon(session)))
            everything = reckon(session, everything)
        today = _MORNING + len(earlier) * _DAY + 3600
        return ReportState(reckon(rounds), today, tuple(sessions), reckon(rounds, everything))

    spread = (25.0, 50.0, 75.0)
    return {
        "empty": state([]),
        "first-round": state([PlayedRound(1, 1, 10.0, 15.0, -0.0061, 1.31, 1, 0, 0.0)]),
        "normal": state(
            _rounds(4, 62, bets=(10.0, *spread), unseen=0.04),
            *(_rounds(n, 90, bets=spread) for n in range(5)),
        ),
        "rare-luck": state(
            _rounds(4, 24) + [PlayedRound(2, n, 10.0, 15.0, 0.004, 1.31) for n in range(1, 13)]
        ),
        "left-out": state(_rounds(8, 40, unseen=0.4)),
        "not-logged": state(_rounds(11, 30, logged=False)),
        "partly-logged": state(_rounds(8, 60, unseen=0.05) + _rounds(9, 4, logged=False)),
        "long": state(
            _rounds(1, 400, bets=(25.0, 100.0, 400.0)),
            *(_rounds(20 + n, 500, bets=(25.0, 100.0, 400.0)) for n in range(40)),
        ),
    }


# -- The review of the mistakes --


def _mistake(
    cards: str,
    up: str,
    shoe: Counts,
    chosen: Action,
    evs: Mapping[Action, float],
    *,
    days_ago: int = 0,
    decks: int = DECKS,
    hit_soft_17: bool = False,
    from_split: bool = False,
) -> DecisionRecord:
    mine, dealer = tuple(LABEL_TO_VALUE[c] for c in cards.split()), LABEL_TO_VALUE[up]
    unseen = remove_cards(shoe, (*mine, dealer))
    best = max(evs, key=evs.__getitem__)
    return DecisionRecord(
        t=_MORNING + (30 - days_ago) * _DAY,
        shoe=1 + len(mine),
        round=40 - days_ago,
        hand=0,
        cards=mine,
        dealer_up=dealer,
        unseen=unseen,
        evs=evs,
        best=best,
        chosen=chosen,
        ev_loss=evs[best] - evs[chosen],
        chosen_from="reported",
        true_count=true_count(unseen, decks),
        from_split=from_split,
        rules={"decks": decks, "hit_soft_17": hit_soft_17},
    )


def _habit(example: DecisionRecord, times: int) -> Habit:
    what = "insurance" if Action.INSURANCE in example.evs else describe_hand(example.cards)
    lost = times * example.ev_loss
    return Habit(what, example.dealer_up, example.chosen, example.best, times, lost, example)


def review_samples() -> dict[str, ReviewState]:
    """Name -> state, for every kind of thing the review can look like."""
    insurance = Action.INSURANCE
    sixteen = _mistake("10 6", "K", POOR, S, {S: -0.540166, H: -0.522417, D: -1.044835})
    eighteen = _mistake("A 7", "9", RICH, S, {S: -0.193306, H: -0.116101, D: -0.312109}, days_ago=3)
    eleven = _mistake("6 5", "6", RICH, H, {S: -0.136093, H: 0.368473, D: 0.736946}, days_ago=8)
    aces = _mistake("A A", "6", FRESH, H, {S: -0.147712, H: 0.187459, D: 0.187954, P: 0.678612}, days_ago=12)
    both_aces = {S: -0.666586, H: -0.021787, D: -0.621280, P: 0.122585}
    worst_case = _mistake("A A", "A", FRESH, S, both_aces, days_ago=14)
    nine = _mistake("5 4", "5", FRESH, H, {S: -0.158799, H: 0.168199, D: 0.262734}, days_ago=5)
    insured = _mistake("10 9", "A", RICH, insurance, {insurance: -0.035124, S: 0.0}, days_ago=1)
    declined = _mistake("10 9", "A", TENS, S, {insurance: 0.043668, S: 0.0}, days_ago=29)
    many = _mistake("2 A 3 2 4 4", "A", FRESH, S, {S: -0.665628, H: -0.527917}, days_ago=2)
    most = _mistake("A 2 A 3 A 2 2 4", "Q", RICH, H, {S: -0.559001, H: -0.581488}, days_ago=20)
    table = {"decks": 6, "hit_soft_17": True}
    shoe = tuple(f - s for f, s in zip(full_shoe(6), (10, 14, 15, 13, 16, 14, 13, 12, 12, 52), strict=True))
    given = {S: -0.566579, H: -0.577980, D: -1.155960, R: -0.5}
    surrender = _mistake("10 6", "J", shoe, H, given, days_ago=4, **table)
    gave_up = _mistake("6 5", "6", RICH, R, {**eleven.evs, R: -0.5}, days_ago=9, **table)
    after_split = replace(eighteen, from_split=True, t=eighteen.t + 3600, round=3)

    def lost(*habits: Habit) -> float:
        return sum(habit.ev_lost for habit in habits)

    today = _habit(sixteen, 2), _habit(insured, 1)
    ever = (
        _habit(aces, 1), _habit(eleven, 1), _habit(insured, 9), _habit(eighteen, 4), _habit(sixteen, 11),
    )  # fmt: skip
    longest = (
        _habit(gave_up, 1_204), _habit(worst_case, 318), _habit(insured, 412),
        _habit(declined, 207), _habit(surrender, 96),
    )  # fmt: skip
    nothing = Review()
    one = Review(1, 0, eleven.ev_loss, (_habit(eleven, 1),), (eleven,))
    return {
        "reading": ReviewState(),
        "unreadable": ReviewState(unreadable=True),
        "empty": ReviewState(nothing, nothing),
        "not-logged": ReviewState(nothing, nothing, logging=False),
        "no-mistake": ReviewState(Review(30, 30), Review(412, 412)),
        "first-mistake": ReviewState(one, one),
        "normal": ReviewState(
            Review(61, 58, lost(*today), today, (insured, sixteen)),
            Review(1_284, 1_251, lost(*ever) + 0.41, ever, (aces, eleven, many, nine, after_split)),
        ),
        "long": ReviewState(
            Review(1, 0, surrender.ev_loss, (_habit(surrender, 1),), (surrender,)),
            Review(83_412, 78_004, lost(*longest) + 91.3, longest, (gave_up, many, eighteen, declined, most)),
        ),
    }
