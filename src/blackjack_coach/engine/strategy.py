"""Strategy charts worked out from the exact EVs: basic strategy, and how it changes with the Hi-Lo count.

The engine's own advice looks at every single card. A chart may only look at the total, whether it is soft,
the pair and the dealer's upcard, so one entry has to serve many different hands. An entry says "hit" when
hitting gains EV over standing *on average over those hands*, each weighted by how often it comes up. The
same goes for doubling, splitting and surrendering.

For a counter the gains are worked out for every true count, with the average shoe at that count. The count
at which a gain changes its sign is the *index* of that play: "stand on 16 against a ten from 0 on".

``python -m blackjack_coach.engine.strategy`` prints the chart and the indexes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ..interfaces import (
    HILO_TAGS,
    Action,
    HandQuery,
    Rules,
    SurrenderRule,
    full_shoe,
    hand_total,
    legal_actions,
    value_label,
)
from .advice import AgainstUpcard, two_card_hand
from .kernels import DOUBLE, HIT, STAND
from .play import how_often, without
from .tables import player_hands

#: A chart entry is the total, plus this much if the total is soft.
SOFT = 22
ENTRIES = 2 * SOFT

#: The counting chart has a row for each of these true counts. Beyond the ends nothing changes any more.
ROW_COUNTS = np.arange(-10.0, 10.25, 0.5)
#: True counts before the deal for which the maths is done. Everything in between is interpolated.
_KNOWN_COUNTS = np.arange(-12.0, 13.0)

_TAGS = np.array(HILO_TAGS, np.float64)


class Chart(NamedTuple):
    """Read from the top: the first True that the rules allow is the move, and if there is none, stand.

    The first axis is the true count (basic strategy has a single row), the last one the upcard 1 .. 10.
    """

    surrender_pair: np.ndarray  # [row, value of the pair, upcard]
    split: np.ndarray  # [row, value of the pair, upcard]
    surrender: np.ndarray  # [row, entry, upcard], not for pairs
    double: np.ndarray  # [row, entry, upcard]
    hit: np.ndarray  # [row, entry, upcard]


@dataclass(frozen=True, slots=True)
class Strategy:
    rules: Rules
    chart: Chart
    #: True count of each row.
    counts: np.ndarray
    #: The same shape as the chart: average EV gained by the move over what comes after it in the chart.
    gains: Chart
    #: Insure from this true count on.
    insurance_from: float = np.inf

    def choose(self, q: HandQuery, true_count: float = 0.0) -> Action:
        """The chart's move, as far as the rules allow it for this hand."""
        legal = legal_actions(q, self.rules)
        total, soft = hand_total(q.cards)
        if len(legal) == 1:
            return legal[0]
        row = int(np.abs(self.counts - true_count).argmin())
        entry = (row, total + SOFT * soft, q.dealer_up)
        first_two_equal = len(q.cards) == 2 and q.cards[0] == q.cards[1]
        pair = (row, q.cards[0], q.dealer_up)
        surrender = self.chart.surrender_pair[pair] if first_two_equal else self.chart.surrender[entry]
        for action, wanted in (
            (Action.SURRENDER, surrender),
            (Action.SPLIT, first_two_equal and self.chart.split[pair]),
            (Action.DOUBLE, self.chart.double[entry]),
            (Action.HIT, self.chart.hit[entry]),
        ):
            if wanted and action in legal:
                return action
        return Action.STAND


# -- Working the chart out ----------------------------------------------------------------------------------


class _Column(NamedTuple):
    """Every hand against one upcard, given the unseen cards before the round."""

    weight: np.ndarray  # [hand] how often the player gets to decide on it
    ev: np.ndarray  # [hand, STAND | HIT | DOUBLE] with perfect play afterwards; -inf: not allowed
    split: np.ndarray  # [value of the pair], -inf: not allowed
    insurance: np.ndarray  # [hand] EV of insurance if this were the first decision
    give_up: np.ndarray  # [hand] what surrendering is worth, on the terms of ``ev``; -inf: not offered


def _column(shoe: np.ndarray, up: int, rules: Rules) -> tuple[_Column, float, float]:
    """The column and, for the edge, the EV and expected square of a round against this upcard."""
    hands = player_hands()
    unseen = without(shoe, up)
    left = np.maximum(unseen.sum() - hands.size, 1.0)
    theirs = np.zeros(len(left))  # chance that the hidden card gives the dealer blackjack
    if up in (1, 10):
        hole = 9 if up == 1 else 0
        theirs = (unseen[hole] - hands.cards[:, hole]) / left
    act = np.maximum(1.0 - theirs, 1e-9) if rules.dealer_peeks else np.ones(len(left))
    match rules.surrender:  # what giving up the hand is worth, to be compared with ``ev``
        case SurrenderRule.NONE:
            give_up = np.full(len(left), -np.inf)
        case SurrenderRule.LATE:
            give_up = -0.5 - (0.0 if rules.dealer_peeks else 0.5 * theirs) * np.ones(len(left))
        case SurrenderRule.EARLY:
            # -0.5 before the dealer looks. ``ev`` is for after the look: act * ev - (1 - act) before it.
            give_up = 0.5 / act - 1.0
    table = AgainstUpcard(unseen, up, rules)
    reached, _ = how_often(unseen, table.start, table.played.move)
    split = np.full(11, -np.inf)
    for v, pair in table.splits.items():
        split[v] = pair.value(2) / act[two_card_hand(v, v)]
    column = _Column(
        weight=np.where(hands.size >= 2, reached * act, 0.0),
        ev=table.played.ev / act[:, None],
        split=split,
        insurance=3.0 * (unseen[9] - hands.cards[:, 9]) / left - 1.0,
        give_up=give_up,
    )
    return column, *table.average()


def _gains(column: _Column, rules: Rules) -> Chart:
    """One column of the chart, as gains: positive means "do it"."""
    hands = player_hands()
    soft = (hands.cards[:, 0] > 0) & (hands.pips <= 11)
    entries = hands.pips + np.where(soft, 10 + SOFT, 0)
    pairs = [two_card_hand(v, v) for v in range(1, 11)]
    is_pair = np.zeros(len(entries), np.bool_)
    is_pair[pairs] = True
    stand, hit, double = column.ev[:, STAND], column.ev[:, HIT], column.ev[:, DOUBLE]
    give_up = column.give_up
    # A pair is one exact hand, so its entry simply follows the EVs of that hand.
    otherwise = column.ev[pairs].max(axis=1)
    split = np.append(-1.0, column.split[1:] - otherwise)
    surrender_pair = np.append(-1.0, give_up[pairs] - np.maximum(column.split[1:], otherwise))

    # Pairs that are split are not played as a total. They hardly count here, but they decide the entry
    # where no other hand has that total (a pair that may not be split any more is played by it).
    weight = column.weight.copy()
    weight[pairs] *= np.where((split > 0) | (surrender_pair > 0), 1e-9, 1.0)[1:]

    def gain(better: np.ndarray, than: np.ndarray, among: np.ndarray) -> np.ndarray:
        difference = np.where(among, better, 0.0) - np.where(among, than, 0.0)
        return np.bincount(entries, weight * difference, ENTRIES)

    hits = gain(hit, stand, np.isfinite(hit))
    move = np.where(hits[entries] > 0, hit, stand)
    may_double = np.isfinite(double)
    doubles = gain(double, move, may_double)
    move = np.where(may_double & (doubles[entries] > 0), double, move)
    first = (hands.size == 2) & ~is_pair
    surrenders = gain(give_up, move, first & np.isfinite(give_up))
    return Chart(surrender_pair, split, surrenders, doubles, hits)


def _strategy(rules: Rules, rows: list[list[Chart]], counts: np.ndarray, insurance_from: float) -> Strategy:
    """Put the columns together: ``rows[row][up - 1]`` holds the gains for one count and one upcard."""
    gains = []
    for part in range(len(Chart._fields)):
        table = np.array([[column[part] for column in row] for row in rows])  # [row, up - 1, entry]
        table = np.pad(table, ((0, 0), (1, 0), (0, 0)))  # upcard 0 stays empty: an upcard is its own index
        gains.append(np.ascontiguousarray(table.transpose(0, 2, 1)))
    return Strategy(rules, Chart(*(g > 0 for g in gains)), counts, Chart(*gains), insurance_from)


@lru_cache(maxsize=32)
def basic_strategy(rules: Rules) -> Strategy:
    """The chart for somebody who does not count: best on average for a round from a full shoe."""
    shoe = np.array(full_shoe(rules.decks), np.float64)
    row = [_gains(_column(shoe, up, rules)[0], rules) for up in range(1, 11)]
    return _strategy(rules, [row], np.zeros(1), np.inf)


# -- With the count -----------------------------------------------------------------------------------------


def average_shoe(decks: int, true_count: float) -> np.ndarray:
    """A shoe that stands for all shoes with this true count.

    Hi-Lo counts 2 to 6 as +1, tens and aces as -1, so the count tells how many more high than low cards are
    left: ``true_count`` more in every 52. Within each group all ranks are equally likely to be missing, and
    7, 8 and 9 are not counted. That fixes the shares, usually with fractions of cards.

    The size is that of a *full* shoe, however many cards are really left: averaged over all the ways a
    shoe can have been dealt, the next cards come exactly as they would from a fresh one, pairs and all. Half
    a shoe with exactly the average shares would come out slightly too good.
    """
    low = decks * (40.0 - true_count) / 10.0
    ace = decks * (40.0 + true_count) / 10.0
    return np.array([ace, *[low] * 5, *[4.0 * decks] * 3, 4.0 * ace])


class CountTables(NamedTuple):
    """What a Hi-Lo counter needs to know. ``edge`` and ``variance`` belong to ``counts`` before the deal."""

    strategy: Strategy
    counts: np.ndarray
    edge: np.ndarray
    variance: np.ndarray


@lru_cache(maxsize=8)
def count_tables(rules: Rules) -> CountTables:
    """The counting chart, the insurance index and the edge at every true count. Takes a few seconds."""
    columns: list[list[_Column]] = [[] for _ in range(11)]
    edge, variance = np.zeros(len(_KNOWN_COUNTS)), np.zeros(len(_KNOWN_COUNTS))
    for n, count in enumerate(_KNOWN_COUNTS):
        shoe = average_shoe(rules.decks, count)
        square = 0.0
        for up in range(1, 11):
            column, ev, ev_square = _column(shoe, up, rules)
            columns[up].append(column)
            edge[n] += shoe[up - 1] / shoe.sum() * ev
            square += shoe[up - 1] / shoe.sum() * ev_square
        variance[n] = square - edge[n] ** 2

    known = [_Column(*map(np.stack, zip(*c, strict=True))) if c else None for c in columns]
    rows, insurance = [], []
    for count in ROW_COUNTS:
        row = [_at_decision(known[up], up, count, rules) for up in range(1, 11)]
        rows.append([_gains(column, rules) for column in row])
        first = player_hands().size == 2
        insurance.append(np.average(row[0].insurance[first], weights=row[0].weight[first]))
    index = float(np.interp(0.0, insurance, ROW_COUNTS))
    return CountTables(_strategy(rules, rows, ROW_COUNTS, index), _KNOWN_COUNTS, edge, variance)


def _at_decision(known: _Column, up: int, true_count: float, rules: Rules) -> _Column:
    """The column for a true count *when the player decides*, with the upcard and the hand counted as well.

    ``known`` holds a column for each of ``_KNOWN_COUNTS`` before the deal. The same count at the decision
    means a different count before the deal for every hand, because every hand has its own tags.
    """
    hands = player_hands()
    before_deal = 52.0 * rules.decks
    tags = _TAGS[up - 1] + hands.cards @ _TAGS
    count = (true_count * (before_deal - 1 - hands.size) - 52.0 * tags) / before_deal
    place = np.clip(count - _KNOWN_COUNTS[0], 0.0, len(_KNOWN_COUNTS) - 1.001)
    lower, share = place.astype(np.int64), place % 1.0

    def between(values: np.ndarray, hand: np.ndarray) -> np.ndarray:
        """Interpolate ``values[count, item]``, item number k belonging to ``hand[k]``."""
        items = np.arange(len(hand))
        a, b = values[lower[hand], items], values[lower[hand] + 1, items]
        with np.errstate(invalid="ignore"):
            return np.where(np.isfinite(a), a + share[hand] * (b - a), a)

    every = np.arange(len(hands.size))
    pairs = np.array([0, *(two_card_hand(v, v) for v in range(1, 11))])
    return _Column(
        weight=between(known.weight, every),
        ev=np.stack([between(known.ev[:, :, move], every) for move in (STAND, HIT, DOUBLE)], axis=1),
        split=between(known.split, pairs),
        insurance=between(known.insurance, every),
        give_up=between(known.give_up, every),
    )


class IndexPlay(NamedTuple):
    """Below the true count ``index`` one move is right, from there on the other."""

    hand: str
    dealer_up: int
    index: float
    from_there: str
    below: str


def index_plays(rules: Rules, limit: float = 6.0) -> list[IndexPlay]:
    """Every chart entry that changes at a true count within ``limit``, those nearest to 0 first."""
    strategy = count_tables(rules).strategy
    counts, gains, chart = strategy.counts, strategy.gains, strategy.chart
    found = [IndexPlay("insurance", 1, strategy.insurance_from, "take it", "decline")]

    def look(hand: str, up: int, gain: np.ndarray, move: str, others: Callable[[int], str]) -> None:
        for row in np.flatnonzero((gain[:-1] > 0) != (gain[1:] > 0)):
            here, there = gain[row], gain[row + 1]
            index = float(counts[row] + (counts[row + 1] - counts[row]) * here / (here - there))
            if there > 0:
                found.append(IndexPlay(hand, up, index, move, others(row)))
            else:
                found.append(IndexPlay(hand, up, index, others(row + 1), move))

    for up in range(1, 11):
        for v in range(1, 11):
            if rules.max_split_hands > 1:
                pair = f"{value_label(v)},{value_label(v)}"
                look(pair, up, gains.split[:, v, up], "split", lambda row: "do not split")
        for soft, totals in ((0, range(5, 21)), (SOFT, range(13, 21))):
            for total in totals:
                hand, entry = f"{'soft' if soft else 'hard'} {total}", total + soft

                def hit_or_stand(row: int, entry: int = entry, up: int = up) -> str:
                    return "hit" if chart.hit[row, entry, up] else "stand"

                look(hand, up, gains.hit[:, entry, up], "hit", lambda row: "stand")
                look(hand, up, gains.double[:, entry, up], "double", hit_or_stand)
                look(hand, up, gains.surrender[:, entry, up], "surrender", hit_or_stand)
    return sorted((p for p in found if abs(p.index) <= limit), key=lambda p: abs(p.index))


# -- Printing ------------------------------------------------------------------------------------------------


def format_chart(strategy: Strategy, true_count: float = 0.0) -> str:
    """The chart as text, equal neighbouring rows joined."""
    row = int(np.abs(strategy.counts - true_count).argmin())
    chart = Chart(*(part[row] for part in strategy.chart))
    ups = [*range(2, 11), 1]

    def total(entry: int, up: int) -> str:
        fallback = "H" if chart.hit[entry, up] else "S"
        if chart.surrender[entry, up]:
            return f"R{fallback.lower()}"
        if chart.double[entry, up]:
            return "D" if fallback == "H" else "Ds"
        return fallback

    def pair(value: int, up: int) -> str:
        if chart.surrender_pair[value, up]:
            return "Rp" if chart.split[value, up] else "R"
        return "P" if chart.split[value, up] else total(2 * value if value > 1 else 12 + SOFT, up)

    rows: list[tuple[str, list[str]]] = []
    for first, last, soft, name in ((5, 20, 0, "hard"), (13, 20, SOFT, "soft")):
        start = first
        for t in range(first, last + 1):
            moves = [total(t + soft, up) for up in ups]
            if t == last or moves != [total(t + 1 + soft, up) for up in ups]:
                rows.append((f"{name} {start}" + (f"-{t}" if t > start else ""), moves))
                start = t + 1
    if strategy.rules.max_split_hands > 1:
        rows += [
            (f"{value_label(v)},{value_label(v)}", [pair(v, up) for up in ups]) for v in (*range(2, 11), 1)
        ]
    lines = [f"{'dealer shows':12}" + "".join(f"{value_label(up):>4}" for up in ups)]
    lines += [f"{name:12}" + "".join(f"{move:>4}" for move in moves) for name, moves in rows]
    legend = "H hit, S stand, D double (else hit), Ds double (else stand), P split"
    if strategy.rules.surrender is not SurrenderRule.NONE:
        legend += ", R surrender (else: h hit, s stand, p split)"
    return "\n".join([*lines, legend])


def describe(rules: Rules) -> str:
    parts = [
        f"{rules.decks} deck{'s' if rules.decks > 1 else ''}",
        f"dealer {'hits' if rules.hit_soft_17 else 'stands on'} soft 17",
        f"blackjack pays {rules.blackjack_payout:g} to 1",
        f"{'' if rules.double_after_split else 'no '}double after split",
        "no surrender" if rules.surrender is SurrenderRule.NONE else f"{rules.surrender} surrender",
        f"up to {rules.max_split_hands} hands after splitting"
        if rules.max_split_hands > 1
        else "no splitting",
    ]
    if rules.double_rule != "any":
        parts.append(f"doubling on {rules.double_rule.value} only")
    if rules.resplit_aces:
        parts.append("aces can be split again")
    if rules.hit_split_aces:
        parts.append("split aces can draw")
    if not rules.dealer_peeks:
        parts.append("dealer does not check for blackjack")
    return ", ".join(parts)


def add_rule_options(parser: argparse.ArgumentParser) -> None:
    """Command-line options for the rules that change the numbers most. The defaults are the app's."""
    d = Rules()
    parser.add_argument("--decks", type=int, default=d.decks, help=f"1 to 8 (default {d.decks})")
    parser.add_argument("--h17", action="store_true", help="dealer hits soft 17")
    parser.add_argument("--payout", type=float, default=d.blackjack_payout, help="1.5 for 3:2, 1.2 for 6:5")
    parser.add_argument("--das", action="store_true", help="double after split allowed")
    surrender = parser.add_mutually_exclusive_group()
    surrender.add_argument("--surrender", action="store_true", help="late surrender offered")
    surrender.add_argument("--early-surrender", action="store_true", help="early surrender offered")
    parser.add_argument(
        "--resplit", type=int, default=d.max_split_hands, metavar="HANDS",
        help=f"hands one hand can become, 1 to 4 (default {d.max_split_hands}: split once)",
    )  # fmt: skip
    parser.add_argument(
        "--penetration", type=float, default=d.penetration, help="share of the shoe dealt before a reshuffle"
    )


def rules_from(args: argparse.Namespace) -> Rules:
    return Rules(
        decks=args.decks,
        hit_soft_17=args.h17,
        blackjack_payout=args.payout,
        double_after_split=args.das,
        surrender=SurrenderRule.EARLY
        if args.early_surrender
        else SurrenderRule.LATE
        if args.surrender
        else SurrenderRule.NONE,
        penetration=args.penetration,
        max_split_hands=args.resplit,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print basic strategy and the Hi-Lo index plays.")
    add_rule_options(parser)
    args = parser.parse_args(argv)
    try:
        rules = rules_from(args)
    except ValueError as problem:
        parser.error(str(problem))
    print(f"Basic strategy: {describe(rules)}\n\n{format_chart(basic_strategy(rules))}\n")
    print("Changes with the Hi-Lo true count (running count per 52 unseen cards)\n")
    print(f"{'hand':10} {'dealer':7} {'from':>5}  {'move':13} below that")
    for play in index_plays(rules):
        count = round(play.index, 1) + 0.0  # no "-0.0"
        print(
            f"{play.hand:10} {value_label(play.dealer_up):7} {count:+5.1f}  {play.from_there:13} {play.below}"
        )


if __name__ == "__main__":
    main()
