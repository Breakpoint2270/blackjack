"""Was everything on the panel right, and in time?

``moments`` goes through what really happened at the table, card by card, and works out what could be known
from then on. ``Witness`` writes down what the app painted and when. ``judge`` compares the two. The app's own
ideas about the table play no part in what is expected: that comes from the dealt cards alone.
"""

from __future__ import annotations

import sqlite3
import statistics
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer

from .. import engine
from ..app.coach import Coach
from ..app.diary import Diary
from ..config import AppConfig
from ..interfaces import (
    LABEL_TO_VALUE,
    NOTHING,
    Action,
    Counts,
    HandQuery,
    PanelState,
    PlayedRound,
    Zone,
    full_shoe,
    running_count,
    value_label,
)
from ..reckoning import reckon

#: Advice must be on the panel so many seconds after the card can be seen on the table.
ADVICE_LIMIT = 1.0
#: The window must never be busy with one thing for longer than this, in seconds.
FREEZE_LIMIT = 0.25

type Cards = Counter[tuple[Zone, str]]


@dataclass(frozen=True, slots=True)
class Moment:
    """Something happened, and this is what is known from then on."""

    kind: str  # "card", "decision", "cleared" or "shuffle"
    mono: float  # when it could be seen
    shoe: int
    round: int  # of this shoe
    unseen: Counts
    table: Cards  # what lies there; for "cleared" what lay there
    query: HandQuery | None = None  # for "decision"
    action: Action | None = None  # what the player did
    last_card: float = 0.0  # when the last card before it could be seen
    units: tuple[float, ...] = ()  # for "cleared": what each hand of mine won, in bets of one hand
    doubled: tuple[bool, ...] = ()  # for "cleared": which of my hands were doubled
    turned: tuple[bool, ...] = ()  # for "cleared": which of my hands had a card that was dealt on its side


def _paid(fact: Mapping[str, Any]) -> dict[str, tuple[Any, ...]]:
    units = tuple(fact["units"])
    turned = tuple(fact.get("turned", (False,) * len(units)))  # typed games have no cards on their sides
    return {"units": units, "doubled": tuple(fact["doubled"]), "turned": turned}


def moments(facts: Iterable[Mapping[str, Any]], decks: int) -> list[Moment]:
    """``facts`` are lines of the mock table's truth file."""
    out: list[Moment] = []
    shoe, number, last_card = 1, 1, 0.0
    unseen, table, hands = list(full_shoe(decks)), Counter(), 1

    def note(kind: str, mono: float, **more: Any) -> None:
        out.append(
            Moment(kind, mono, shoe, number, tuple(unseen), Counter(table), last_card=last_card, **more)
        )

    for fact in facts:
        mono = fact["mono"]
        match fact["type"]:
            case "card":
                unseen[LABEL_TO_VALUE[fact["label"]] - 1] -= 1
                table[Zone(fact["zone"]), fact["label"]] += 1
                last_card = mono
                note("card", mono)
            case "split":
                hands += 1
            case "decision":
                cards = tuple(LABEL_TO_VALUE[label] for label in fact["cards"])
                query = HandQuery(cards, LABEL_TO_VALUE[fact["dealer"]], tuple(unseen), hands > 1, hands)
                note("decision", mono, query=query, action=Action(fact["action"]))
            case "round_end" if table:
                note("cleared", mono, **_paid(fact))
                table, hands, number = Counter(), 1, number + 1
            case "round_end" if out:  # noted already, when the cards were shuffled with these still there
                n = max(n for n, m in enumerate(out) if m.kind == "cleared")
                out[n] = replace(out[n], **_paid(fact))
            case "shuffle":
                if table:
                    note("cleared", mono)
                shoe, number = shoe + 1, 1
                unseen, table, hands = list(full_shoe(decks)), Counter(), 1
                note("shuffle", mono)
    return out


@dataclass(frozen=True, slots=True)
class Painted:
    """A state of the panel and when it was on the screen."""

    mono: float
    state: PanelState
    shoe: int
    round: int
    unseen: Counts

    @property
    def table(self) -> Cards:
        s = self.state
        mine = [card for hand in s.hands for card in hand.cards]
        lying = ((Zone.DEALER, s.dealer), (Zone.OTHER, s.others), (Zone.PLAYER, mine))
        return Counter((zone, card.label) for zone, cards in lying for card in cards)


class Witness(QObject):
    """Notes every painted state, and the longest time in which the window could not have reacted."""

    def __init__(self, coach: Coach) -> None:
        super().__init__()
        self.painted: list[Painted] = []
        self.longest_pause = 0.0
        self.questions: list[object] = []
        self._coach = coach
        self._due: dict[int, tuple[PanelState, int, int, Counts]] = {}
        self._last_beat: float | None = None
        coach.shown.connect(self._shown)
        coach.panel.painted.connect(self._paint)
        self._heart = QTimer(self, interval=5, timerType=Qt.TimerType.PreciseTimer)
        self._heart.timeout.connect(self._beat)

    def watch_the_pulse(self) -> None:
        self._last_beat = time.monotonic()
        self._heart.start()

    def stop(self) -> None:
        self._heart.stop()

    def _beat(self) -> None:
        now = time.monotonic()
        assert self._last_beat is not None
        self.longest_pause = max(self.longest_pause, now - self._last_beat)
        self._last_beat = now

    def _shown(self, state: PanelState) -> None:
        session = self._coach.session
        self._due[state.version] = state, session.shoe, session.round, session.unseen
        if state.question is not None and state.question not in self.questions:
            self.questions.append(state.question)

    def _paint(self, version: int, mono: float) -> None:
        state, *known = self._due[version]
        self.painted.append(Painted(mono, state, *known))
        for old in [v for v in self._due if v <= version]:
            del self._due[old]


@dataclass(slots=True)
class Check:
    name: str
    passed: bool
    says: str
    #: What was wrong, one line each.
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        first = f"  {self.name:<16}{'PASS' if self.passed else 'FAIL'}  {self.says}"
        shown = self.notes[:8] + ([f"... and {len(self.notes) - 8} more"] if len(self.notes) > 8 else [])
        return "\n".join([first, *(f"{'':24}{note}" for note in shown)])


@dataclass(frozen=True, slots=True)
class Files:
    """What the app has written down."""

    decisions: Sequence[Mapping[str, Any]]
    rounds: Sequence[PlayedRound]  # of all sessions


def read_files(home: Path) -> Files:
    """``home``: the folder of an app that has been closed."""
    log = home / "decisions.sqlite"
    sessions = Diary(home / "sessions", 0.0).earlier()
    return Files(_read_log(log) if log.exists() else [], [r for s in sessions for r in s.rounds])


def judge(
    happened: Sequence[Moment], painted: Sequence[Painted], files: Files, config: AppConfig, *, typed: bool
) -> list[Check]:
    """``typed``: the cards were typed in, so all tens look alike and every move was reported."""
    return [
        _cards(happened, painted, config, typed),
        _shuffles(happened, painted),
        *_advice(happened, painted, config),
        _balance(happened, painted, config, typed),
        _next_bet(happened, painted, config),
        _decisions(happened, files.decisions, config, typed),
        _report(happened, files, config, typed),
    ]


def _cards(happened: Sequence[Moment], painted: Sequence[Painted], config: AppConfig, typed: bool) -> Check:
    """The last picture of every round must have every card of it, once, and the right count."""
    ends = {(m.shoe, m.round): m for m in happened if m.kind == "cleared"}
    last: dict[tuple[int, int], Painted] = {}
    for p in painted:
        if p.table:
            last[p.shoe, p.round] = p
    notes, dealt, missed, extra = [], 0, 0, 0
    for (shoe, number), end in ends.items():
        dealt += end.table.total()
        shown = last.pop((shoe, number), None)
        there = _alike(end.table) if typed else end.table
        seen = Counter() if shown is None else _alike(shown.table) if typed else shown.table
        lacking, surplus = there - seen, seen - there
        missed, extra = missed + lacking.total(), extra + surplus.total()
        if lacking or surplus:
            notes.append(
                f"shoe {shoe}, round {number}: not shown {_names(lacking)}, wrongly shown {_names(surplus)}"
            )
        elif shown is not None:
            count = running_count(end.unseen, config.rules.decks)
            if shown.unseen != end.unseen or shown.state.running_count != count:
                notes.append(
                    f"shoe {shoe}, round {number}: the count is {shown.state.running_count}, not {count}"
                )
    notes += [f"shoe {shoe}, round {number}: there was no such round" for shoe, number in last]
    says = f"{len(ends)} rounds, {dealt} cards: {missed} missing, {extra} too many or wrong, counts right"
    return Check(
        "cards", bool(ends) and not notes, says if not notes else says.replace(", counts right", ""), notes
    )


def _shuffles(happened: Sequence[Moment], painted: Sequence[Painted]) -> Check:
    shuffled = sum(m.kind == "shuffle" for m in happened)
    found = max(p.shoe for p in painted) - 1 if painted else 0
    return Check("shuffles", found == shuffled, f"{shuffled} of the shoe, {found} noticed")


def _advice(happened: Sequence[Moment], painted: Sequence[Painted], config: AppConfig) -> list[Check]:
    """For every decision: exactly the engine's numbers for the cards that were really there, and in time."""
    decisions = [m for m in happened if m.kind == "decision"]
    first_shown: dict[tuple[int, HandQuery], tuple[float, Any]] = {}  # by shoe and question
    for p in painted:
        for hand in p.state.hands:
            if hand.advice is not None:
                first_shown.setdefault((p.shoe, in_any_order(hand.advice.query)), (p.mono, hand.advice))
    notes, late, waits = [], [], []
    for m in decisions:
        assert m.query is not None
        what = f"{_hand(m.query)}, shoe {m.shoe}, round {m.round}"
        if (m.shoe, in_any_order(m.query)) not in first_shown:
            notes.append(f"{what}: no advice for exactly these cards")
            continue
        mono, advice = first_shown[m.shoe, in_any_order(m.query)]
        if advice.evs != engine.advise(advice.query, config.rules).evs:
            notes.append(f"{what}: the numbers are not the engine's")
        waits.append(mono - m.last_card)
        if waits[-1] >= ADVICE_LIMIT:
            late.append(f"{what}: after {waits[-1]:.2f} s")
    right = f"{len(decisions) - len(notes)} of {len(decisions)} decisions had exactly the right numbers"
    return [
        Check("advice", bool(decisions) and not notes, right, notes),
        Check(
            "time to advice", bool(waits) and not late, f"{_spread(waits)} (limit {ADVICE_LIMIT:.0f} s)", late
        ),
    ]


def in_any_order(query: HandQuery) -> HandQuery:
    """The same for the same cards in any order. Only of a split hand it matters which card was there first.

    On the table the first card may have to make room for the second one, and is still on its way when that has
    come to rest.
    """
    first = 1 if query.from_split else 0
    return replace(query, cards=(*query.cards[:first], *sorted(query.cards[first:])))


def _balance(happened: Sequence[Moment], painted: Sequence[Painted], config: AppConfig, typed: bool) -> Check:
    """The bet of every round must be the one the panel showed when it was dealt, and the balance must follow
    from these bets and from what the table paid.

    What was painted is told apart by the cards that were left unseen, not by when it was painted.
    """
    # Every card changes what is left. So the last bet shown with these cards left is the one that was shown when
    # the next card was dealt, also if the old cards were still on the table then.
    deal: dict[tuple[int, Counts], PanelState] = {}  # the last with these cards left that suggests a bet
    done: dict[tuple[int, Counts], PanelState] = {}  # the last with these cards left and mine on the table
    for p in painted:
        if p.state.hands and p.state.hands[0].cards:
            done[p.shoe, p.unseen] = p.state
        if p.state.bet is not None:
            deal[p.shoe, p.unseen] = p.state
    notes: list[str] = []
    balance, unseen = config.betting.bankroll, tuple(full_shoe(config.rules.decks))
    rounds, unseen_doubles = 0, 0
    for m in happened:
        if m.kind == "shuffle":
            unseen = m.unseen
        if m.kind != "cleared":
            continue
        rounds += 1
        what = f"shoe {m.shoe}, round {m.round}"
        before, unseen = deal.get((m.shoe, unseen)), m.unseen
        shown = done.get((m.shoe, m.unseen))
        if shown is None:
            notes.append(f"{what}: the panel never showed it in full")
            continue
        if before is None:
            notes.append(f"{what}: no bet was shown before it was dealt")
        else:
            suggested = before.bet.stake or config.betting.min_bet  # dealt in although sitting out
            if shown.stake != suggested:
                notes.append(f"{what}: {shown.stake:g} was taken as the bet, not {suggested:g}")
        allowed = [balance + shown.stake * sum(units) for units in _may_have_won(m, typed)]
        matching = [n for n, right in enumerate(allowed) if abs(shown.balance - right) < 0.005]
        if not matching:
            notes.append(f"{what}: the balance is {shown.balance:.2f}, not {allowed[0]:.2f}")
        else:
            unseen_doubles += matching[0] > 0
        balance = shown.balance  # one mistake is one note
    says = f"{rounds - len(notes)} of {rounds} rounds, ending at {balance:.2f}"
    if unseen_doubles:
        says += f"; in {unseen_doubles} a double was not seen"
    last = max((n for n, m in enumerate(happened) if m.kind == "cleared"), default=None)
    over = last is not None and not any(m.kind == "card" for m in happened[last:])
    if over and painted and abs(painted[-1].state.balance - balance) >= 0.005:
        notes.append(
            f"after the last round the balance is {painted[-1].state.balance:.2f}, not {balance:.2f}"
        )
    return Check("balance", bool(rounds) and not notes, says, notes)


def _next_bet(happened: Sequence[Moment], painted: Sequence[Painted], config: AppConfig) -> Check:
    """After the last card of every round: the edge and the bet for the next one, for exactly the cards left."""
    notes, waits, rounds = [], [], 0
    first: dict[tuple[int, Counts], tuple[float, Any, Any, float]] = {}
    for p in painted:
        if not p.state.edge_pending and p.state.edge is not None:
            first.setdefault((p.shoe, p.unseen), (p.mono, p.state.edge, p.state.bet, p.state.balance))
    for m, following in zip(happened, [*happened[1:], None], strict=True):
        if m.kind != "cleared" or (following is not None and following.kind == "shuffle"):
            continue
        rounds += 1
        if (m.shoe, m.unseen) not in first:
            notes.append(f"shoe {m.shoe}, after round {m.round}: no bet for exactly these cards")
            continue
        mono, edge, bet, balance = first[m.shoe, m.unseen]
        waits.append(mono - m.last_card)
        if waits[-1] >= ADVICE_LIMIT:
            notes.append(f"shoe {m.shoe}, after round {m.round}: only after {waits[-1]:.2f} s")
        right = engine.next_round_edge(m.unseen, config.rules)
        betting = replace(config.betting, bankroll=max(0.0, balance))  # the bet is sized from what is left
        if edge.edge != right.edge or bet != engine.suggest_bet(right, betting):
            notes.append(f"shoe {m.shoe}, after round {m.round}: {edge.edge:+.3%} is not {right.edge:+.3%}")
    says = f"right after {rounds - len(notes)} of {rounds} rounds, {_spread(waits)} after the last card"
    return Check("next bet", bool(waits) and not notes, says, notes)


def _decisions(
    happened: Sequence[Moment], log: Sequence[Mapping[str, Any]], config: AppConfig, typed: bool
) -> Check:
    """Every move is on file with what it cost. On the screen a double looks like a hit and nothing more."""
    rows = {
        (
            row["shoe"],
            row["round"],
            tuple(sorted(map(int, row["cards"].split(",")))),
            row["hands_in_play"],
        ): row
        for row in log
        if row["situation"] != "insurance"
    }
    notes, alike, made, lost = [], 0, 0, 0.0
    for m in happened:
        if m.kind != "decision":
            continue
        made += 1
        assert m.query is not None and m.action is not None
        what = f"{_hand(m.query)}, shoe {m.shoe}, round {m.round}: {m.action}"
        row = rows.get((m.shoe, m.round, tuple(sorted(m.query.cards)), m.query.hands_in_play))
        if row is None:
            notes.append(f"{what} is not on file")
            continue
        chosen = Action(row["chosen"])
        if chosen is not m.action:
            if typed or {chosen, m.action} != {Action.HIT, Action.DOUBLE}:
                notes.append(f"{what} is on file as {chosen}")
            else:
                alike += 1
            continue
        evs = engine.advise(m.query, config.rules).evs
        loss = max(evs.values()) - evs[chosen]
        lost += loss
        if abs(row["ev_loss"] - loss) > 1e-9:
            notes.append(f"{what} cost {loss:.4f}, not {row['ev_loss']:.4f}")
    says = f"{made - len(notes)} of {made} moves on file, {lost:.3f} bets given up in all"
    if alike:
        says += f"; {alike} could be a hit or a double"
    return Check("decision log", bool(made) and not notes, says, notes)


def _report(happened: Sequence[Moment], files: Files, config: AppConfig, typed: bool) -> Check:
    """What the session report is made of: for every round the engine's odds for the cards that were left before it, the
    bet that goes with them, what the table paid, and what the moves gave up, which is what the log says."""
    given_up: dict[tuple[int, int], list[float]] = {}
    for row in files.decisions:
        given_up.setdefault((row["shoe"], row["round"]), []).append(row["ev_loss"])
    on_file = {(r.shoe, r.number): r for r in files.rounds}
    notes, rounds, unseen = [], 0, tuple(full_shoe(config.rules.decks))
    balance = config.betting.bankroll
    for m in happened:
        if m.kind == "shuffle":
            unseen = m.unseen
        if m.kind != "cleared":
            continue
        rounds += 1
        what, before, unseen = f"shoe {m.shoe}, round {m.round}", unseen, m.unseen
        played = on_file.pop((m.shoe, m.round), None)
        if played is None:
            notes.append(f"{what} is not on file")
            continue
        odds = engine.next_round_edge(before, config.rules)
        if (played.edge, played.variance) != (odds.edge, odds.variance):
            notes.append(f"{what}: {played.edge} is on file as the edge, not {odds.edge}")
        betting = replace(config.betting, bankroll=max(0.0, balance))
        bet = engine.suggest_bet(odds, betting).stake or betting.min_bet  # dealt in although sitting out
        if played.stake != bet:
            notes.append(f"{what}: {played.stake:g} is on file as the bet, not {bet:g}")
        paid = [played.stake * sum(units) for units in _may_have_won(m, typed)]
        if played.net is None or not any(abs(played.net - net) < 0.005 for net in paid):
            notes.append(f"{what}: {played.net} is on file as the result, not {paid[0]:.2f}")
        balance += played.net or 0.0
        costs = given_up.get((m.shoe, m.round), [])
        mistakes = sum(cost > NOTHING for cost in costs)
        if (played.moves, played.mistakes) != (len(costs), mistakes) or abs(
            played.ev_lost - sum(costs)
        ) > 1e-9:
            notes.append(
                f"{what}: {played.mistakes} mistakes in {played.moves} moves are on file for {played.ev_lost:.4f} bets, "
                f"not {mistakes} in {len(costs)} for {sum(costs):.4f}"
            )
    if happened and happened[-1].kind in (
        "card",
        "decision",
    ):  # the last round may be over, but still lie there
        on_file.pop((happened[-1].shoe, happened[-1].round), None)
    notes += [f"shoe {shoe}, round {number}: there was no such round" for shoe, number in on_file]
    report = reckon(files.rounds)
    says = (
        f"{rounds} rounds, {report.result:+.2f}: {report.worth:+.2f} expected from the bets, {-report.lost:+.2f} from "
        f"mistakes, {report.luck:+.2f} luck"
    )
    return Check("report", bool(rounds) and not notes, says, notes)


def _may_have_won(end: Moment, typed: bool) -> list[tuple[float, ...]]:
    """What my hands won, in bets. On the screen a double that stands like any card may look like a hit. Then the app
    counts that hand once. What really happened comes first."""
    choices = [
        (u, u / 2) if double and not (typed or turned) else (u,)
        for u, double, turned in zip(end.units, end.doubled, end.turned, strict=True)
    ]
    return list(product(*choices))


def _read_log(path: Path) -> list[dict[str, Any]]:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in connection.execute("SELECT * FROM decisions ORDER BY id")]
    finally:
        connection.close()


def _alike(cards: Cards) -> Cards:
    """As they look when typed: J, Q and K are tens."""
    out: Cards = Counter()
    for (zone, label), number in cards.items():
        out[zone, value_label(LABEL_TO_VALUE[label])] += number
    return out


def _names(cards: Cards) -> str:
    return ", ".join(f"{zone} {label}" for zone, label in sorted(cards.elements())) or "nothing"


def _hand(query: HandQuery) -> str:
    return f"{'+'.join(map(value_label, query.cards))} against {value_label(query.dealer_up)}"


def _spread(waits: Sequence[float]) -> str:
    if not waits:
        return "never shown"
    ordered = sorted(waits)
    most = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return f"median {statistics.median(ordered):.2f} s, 95% within {most:.2f} s, longest {ordered[-1]:.2f} s"
