"""Does the app show every card with the one who has it?

The checks that play at mock tables ask this whenever the table has been at rest for a moment. The count alone does not
tell: it stays right if a card of the dealer is taken for another player's, or if a split hand is not noticed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import permutations

from ..app.session import GameSession
from ..interfaces import LABEL_TO_VALUE, Zone
from ..vision.mock.scene import VisibleCard


def wrongly_shown(session: GameSession, cards: Iterable[VisibleCard], missing: int = 0) -> list[str]:
    """What is wrong with the cards that the app shows, next to those of this round that lie on the table, or nothing.

    So many of these have not been counted, and nobody can expect to see them. Names the values, lowest first.
    """
    lying: defaultdict[tuple[Zone, int], list[int]] = defaultdict(list)
    for card in cards:
        lying[card.zone, card.hand if card.zone is Zone.PLAYER else 0].append(LABEL_TO_VALUE[card.label])
    for values in lying.values():
        values.sort()
    mine = [lying[place] for place in sorted(lying) if place[0] is Zone.PLAYER]
    shown = [_values(hand.cards) for hand in session.hand_views(lambda query: None) if hand.cards]
    dealers, others = _values(session.dealer_cards), _values(session.other_cards)

    wrong = []
    if not _are_these(shown, mine):
        wrong.append(f"my hands {shown} instead of {mine}")
    for name, got, want in (
        ("dealer", dealers, lying[Zone.DEALER, 0]),
        ("others", others, lying[Zone.OTHER, 0]),
    ):
        if Counter(got) - Counter(want):
            wrong.append(f"{name} {got} instead of {want}")
    hidden = sum(map(len, lying.values())) - sum(map(len, (*shown, dealers, others)))
    if not wrong and hidden > missing:
        wrong.append(f"counted, but not shown: {hidden - missing} card{'s' * (hidden - missing > 1)}")
    return wrong


def _values(cards: Iterable) -> list[int]:
    return sorted(LABEL_TO_VALUE[card.label] for card in cards)


def _are_these(shown: list[list[int]], mine: list[list[int]]) -> bool:
    """Is every hand that is shown another one of mine, perhaps with a card less?"""
    return any(
        not any(Counter(got) - Counter(want) for got, want in zip(shown, some, strict=True))
        for some in permutations(mine, len(shown))
    )
