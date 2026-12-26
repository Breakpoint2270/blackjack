"""How often is the count wrong, unasked, when a table is looked at again? Measured on made-up rounds.

``python -m blackjack_coach.verify.look_again`` watches or types in part of a random round, looks at the table again,
and compares the number of cards counted with the number that were dealt. A table that was watched before shows the
same round, or another one. The rounds are dealt card by card from a fresh deck each, so two of them look alike as
often as two real ones would. Nothing is read from a picture here, and no card is misread.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from dataclasses import dataclass

from ..app.session import GameSession
from ..interfaces import (
    FACE_LABELS,
    LABEL_TO_VALUE,
    AddCard,
    AnswerRound,
    CardSeen,
    RoundQuestion,
    Rules,
    SetTarget,
    StartNewRound,
    Zone,
)


@dataclass(frozen=True, slots=True)
class Kind:
    """What happens between the two looks."""

    name: str
    same_round: bool = False
    typed: bool = False
    new_round_pressed: bool = False


SAME = Kind("the same round", same_round=True)
ANOTHER = Kind("another round")
ANOTHER_AFTER_NEW_ROUND = Kind("another round, New round pressed", new_round_pressed=True)
TYPED_THEN_ANOTHER = Kind("another round, the one before was typed", typed=True)
TYPED_THEN_NEW_ROUND = Kind("another round, typed, New round pressed", typed=True, new_round_pressed=True)
KINDS = (SAME, ANOTHER, ANOTHER_AFTER_NEW_ROUND, TYPED_THEN_ANOTHER, TYPED_THEN_NEW_ROUND)


@dataclass(frozen=True, slots=True)
class Result:
    cases: int
    #: How often the user was asked whether it is the same round, and answered truly.
    asked: int
    #: How often the count was wrong although nothing was asked, and how often although something was.
    silently_wrong: int
    wrong_after_asking: int


def _deal(rng: random.Random, seats: int, cards: int) -> list[tuple[str, object]]:
    """The first cards of a round, as rank and place. The other players' places are numbered."""
    others = [f"other {n}" for n in range(seats)]
    order: list[object] = [Zone.PLAYER, *others, Zone.DEALER, Zone.PLAYER, *others]
    order += [Zone.PLAYER] * rng.randint(0, 3)
    order += [place for place in others for _ in range(rng.randint(0, 2))]
    order += [Zone.DEALER] * rng.randint(1, 4)
    return [(rng.choice(FACE_LABELS), place) for place in order[:cards]]


def _seen(cards: Sequence[tuple[str, object]]) -> list[CardSeen]:
    """The events with which the watching of these cards begins."""
    events: list[CardSeen] = []
    first: dict[object, int] = {}
    for number, (label, place) in enumerate(cards, 1):
        zone = place if isinstance(place, Zone) else Zone.OTHER
        joins = None if zone is Zone.DEALER else first.get(place)
        events.append(CardSeen(number, label, zone, float(number), joins=joins))
        first.setdefault(place, number)
    return events


def _case(rng: random.Random, kind: Kind) -> tuple[bool, int]:
    """Whether the user was asked, and by how many cards the count is off afterwards."""
    seats = rng.choice((0, 0, 0, 1, 2))
    least = 3 + 2 * seats
    seen = rng.randint(1, least + 4)
    now = rng.randint(seen, least + 6) if kind.same_round else rng.randint(1, least + 4)
    before = _deal(rng, seats, max(seen, now))
    first = before[:seen]
    second = before[:now] if kind.same_round else _deal(rng, seats, now)

    session = GameSession(Rules(), manual=kind.typed)
    if kind.typed:
        for label, place in first:
            session.handle(SetTarget(place if isinstance(place, Zone) else Zone.OTHER))
            session.handle(AddCard(LABEL_TO_VALUE[label]))
    else:
        for event in _seen(first):
            session.handle(event)
    if kind.new_round_pressed:
        session.handle(StartNewRound())
    if kind.typed:
        session.set_manual(False)
    session.first_look(_seen(second))
    asked = any(isinstance(question, RoundQuestion) for question in session.questions())
    if asked:
        session.handle(AnswerRound(kind.same_round))
    dealt = len(second) if kind.same_round else len(first) + len(second)
    return asked, session.cards_seen - dealt


def measure(kind: Kind, cases: int, seed: int) -> Result:
    rng = random.Random(f"{seed} {kind.name}")
    asked = silently = after = 0
    for _ in range(cases):
        was_asked, off = _case(rng, kind)
        asked += was_asked
        silently += bool(off) and not was_asked
        after += bool(off) and was_asked
    return Result(cases, asked, silently, after)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.verify.look_again", description=__doc__)
    parser.add_argument("--cases", type=int, default=4000, help="of each kind")
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args(argv)
    print(f"{options.cases:,} cases of each kind, seed {options.seed}")
    print(f"{'':42}{'asked':>8}{'wrong, unasked':>18}{'wrong, asked':>14}")
    for kind in KINDS:
        result = measure(kind, options.cases, options.seed)
        print(
            f"{kind.name:42}{result.asked / result.cases:8.1%}"
            f"{result.silently_wrong:8,} = {result.silently_wrong / result.cases:6.2%}"
            f"{result.wrong_after_asking:14,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
