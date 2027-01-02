"""What a total that the table prints beside a hand says about the cards in it.

Most tables print what a hand makes: "17", or "7/17" for a soft one. That is a second opinion on every card of the
hand. If it agrees, all doubts about them are settled. If not, a card was read wrong, missed or counted twice, and
often only one of these is likely: a 5 that could also be a 3, in a hand that should make two less, is that 3.

How likely each explanation is follows from how sure the reader was of each card, and from how often cards are missed
or counted twice at all. The printed number may be wrong, too, or not up to date.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass, field

from .interfaces import LABEL_TO_VALUE, value_label

_TOTAL = re.compile(r"(\d{1,2})(?:/(\d{1,2}))?\+?")
#: No hand makes more: with 21 nobody draws.
_HIGHEST = 31
#: How often a card is missed, or one is counted twice, and how often a printed number is misread or out of date.
_MISSED, _TWICE, _WRONG = 1e-3, 5e-4, 2e-3
#: Even if the reader does not think of it at all, a card can be something else so often. And one that the user has
#: typed: they hit the wrong key more often, but each other card is missed still more often where they have to type.
_UNTHOUGHT, _SLIP = 2e-5, 5e-5
#: The cards must explain the number so surely, and then a card its part in it, before anybody believes it.
_SURE, _CERTAIN = 0.9, 0.95

#: How likely each label of a card is, as far as the reader has thought of it.
type Chances = Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Misread:
    """This card of the hand is something else."""

    card: int
    label: str


@dataclass(frozen=True, slots=True)
class Missed:
    """There is another card."""

    label: str


@dataclass(frozen=True, slots=True)
class Surplus:
    """This card of the hand is none, or was counted twice."""

    card: int


@dataclass(frozen=True, slots=True)
class Verdict:
    #: The cards make what is printed.
    fits: bool
    #: What its cards are for certain now, by their place in the hand, as far as the total can tell.
    settled: Mapping[int, str] = field(default_factory=dict)
    #: If the total does not fit: the simplest thing that could be wrong, and how likely it is.
    best: Misread | Missed | Surplus | None = None
    chance: float = 0.0


def numbers_in(text: str) -> tuple[int, ...] | None:
    """The one or two numbers of a printed total, the lower one first. None if it is no total."""
    found = _TOTAL.fullmatch(text)
    if found is None:
        return None
    numbers = tuple(sorted(int(n) for n in found.groups() if n is not None))
    possible = numbers[0] > 0 and numbers[-1] <= _HIGHEST and numbers[-1] - numbers[0] in (0, 10)
    return numbers if possible else None


def fits(numbers: Sequence[int], values: Sequence[int]) -> bool:
    """Can these be what the table prints for a hand with cards of these values?"""
    return _fits(numbers, sum(values), 1 in values)


def _fits(numbers: Sequence[int], hard: int, ace: bool) -> bool:
    return hard > 0 and all(n == hard or (ace and hard <= 11 and n == hard + 10) for n in numbers)


def judge(
    numbers: Sequence[int],
    cards: Sequence[Chances],
    known: Mapping[int, str] | None = None,
    typed: Container[int] = (),
) -> Verdict:
    """Compares a printed total with the cards of a hand. ``known``: what some of them are for certain, by place. Those
    that the user has ``typed`` can still be what is wrong."""
    known = known or {}
    now = [known.get(n) or max(chances, key=chances.__getitem__) for n, chances in enumerate(cards)]
    values = [LABEL_TO_VALUE[label] for label in now]
    each = [
        _by_value({now[n]: 1.0}, 0.0) if n in known else _by_value(chances, _UNTHOUGHT)
        for n, chances in enumerate(cards)
    ]
    as_counted = _weight(numbers, each)
    unknown = [4 / 13 if value == 10 else 1 / 13 for value in range(1, 11)]
    one_more = _MISSED * _weight(numbers, [*each, unknown])
    one_less = [_TWICE * _weight(numbers, [*each[:n], *each[n + 1 :]]) for n in range(len(each))]
    everything = as_counted + one_more + sum(one_less) + _WRONG

    settled = {}
    if as_counted >= _SURE * everything:
        for n, chances in enumerate(cards):
            value, sure = _most_likely(numbers, each, n)
            if sure >= _CERTAIN:
                settled[n] = now[n] if value == values[n] else _label(value, chances)
    if fits(numbers, values):
        return Verdict(True, settled)

    # One thing at a time, while all other cards are what they seem to be.
    right = [chance[value - 1] for chance, value in zip(each, values, strict=True)]
    ways: list[tuple[float, Misread | Missed | Surplus]] = []
    for value in range(1, 11):
        if fits(numbers, [*values, value]):
            ways.append((_MISSED * unknown[value - 1] * _product(right), Missed(value_label(value))))
    for n in reversed(range(len(cards))):
        others, rest = _product([*right[:n], *right[n + 1 :]]), [*values[:n], *values[n + 1 :]]
        if fits(numbers, rest):
            ways.append((_TWICE * others, Surplus(n)))
        for value in range(1, 11):
            chance = max(each[n][value - 1], _SLIP if n in typed else 0.0)
            if value != values[n] and fits(numbers, [*rest, value]) and chance > 0:
                ways.append((chance * others, Misread(n, _label(value, cards[n]))))
    weight, best = max(ways, key=lambda way: way[0], default=(0.0, None))
    return Verdict(False, settled, best, weight / everything)


def _by_value(chances: Chances, least: float) -> list[float]:
    """How likely each value from 1 to 10 is."""
    each = [least] * 10
    for label, chance in chances.items():
        if label in LABEL_TO_VALUE:
            each[LABEL_TO_VALUE[label] - 1] += chance
    return [chance / sum(each) for chance in each]


def _label(value: int, chances: Chances) -> str:
    """The likeliest label with this value."""
    thought_of = [label for label in chances if LABEL_TO_VALUE.get(label) == value]
    return max(thought_of, key=chances.__getitem__, default=value_label(value))


def _sums(each: Sequence[Sequence[float]]) -> dict[tuple[int, bool], float]:
    """How likely the cards add up to what, with or without an ace among them."""
    sums = {(0, False): 1.0}
    for chances in each:
        after: dict[tuple[int, bool], float] = defaultdict(float)
        for (hard, ace), so_far in sums.items():
            for value, chance in enumerate(chances, start=1):
                if chance > 0:
                    after[hard + value, ace or value == 1] += so_far * chance
        sums = after
    return sums


def _weight(numbers: Sequence[int], each: Sequence[Sequence[float]]) -> float:
    """How likely cards like these make what is printed."""
    return sum(chance for (hard, ace), chance in _sums(each).items() if _fits(numbers, hard, ace))


def _most_likely(numbers: Sequence[int], each: Sequence[Sequence[float]], n: int) -> tuple[int, float]:
    """The likeliest value of a card if all of them together make what is printed, and how likely it is then."""
    rest = _sums([*each[:n], *each[n + 1 :]])
    weights = [
        chance * sum(w for (hard, ace), w in rest.items() if _fits(numbers, hard + value, ace or value == 1))
        for value, chance in enumerate(each[n], start=1)
    ]
    best = max(range(10), key=weights.__getitem__)
    return best + 1, weights[best] / (sum(weights) or 1.0)


def _product(numbers: Sequence[float]) -> float:
    product = 1.0
    for number in numbers:
        product *= number
    return product
