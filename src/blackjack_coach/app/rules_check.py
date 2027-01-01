"""Tells from the cards of finished rounds that the table does not play by the rules in the settings.

Only what cards can prove is looked at: what the dealer does on a soft 17, a card laid sideways on a split hand,
more hands than may be had after splitting, and split aces that take another card. A dealer who hits a soft 17
shows it by the card. One who stands on it only shows that no card came, which a missed card does too, so that is
said the second time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..interfaces import Rules, hand_total


@dataclass(frozen=True, slots=True)
class Hand:
    """One of my hands, at the end of its round."""

    cards: tuple[int, ...]
    from_split: bool = False
    doubled: bool = False
    surrendered: bool = False


@dataclass(frozen=True, slots=True)
class Signs:
    """What one finished round showed."""

    hit_soft_17: bool = False
    stood_soft_17: bool = False
    hands: int = 1
    doubled_after_split: bool = False
    split_ace_drew: bool = False


def _soft_17(cards: Sequence[int]) -> bool:
    return hand_total(cards) == (17, True)


def _in_the_dealers_way(hand: Hand) -> bool:
    """A hand that makes the dealer play his out."""
    total = hand_total(hand.cards)[0]
    natural = len(hand.cards) == 2 and total == 21 and not hand.from_split
    return bool(hand.cards) and not hand.surrendered and total <= 21 and not natural


def signs(dealer: Sequence[int], hands: Sequence[Hand], *, in_order: bool = True) -> Signs:
    """``in_order``: the dealer's cards are listed as they were dealt, so what he had before each one is known."""
    hit = in_order and any(_soft_17(dealer[:n]) for n in range(2, len(dealer)))
    stood = len(dealer) >= 2 and _soft_17(dealer) and any(map(_in_the_dealers_way, hands))
    return Signs(
        hit,
        stood,
        len(hands),
        any(h.from_split and h.doubled for h in hands),
        any(h.from_split and h.cards[:1] == (1,) and len(h.cards) > 2 for h in hands),
    )


def doubt(seen: Mapping[tuple[int, int], Signs], rules: Rules, shoe: int) -> str:
    """One sentence for the panel, or nothing. ``seen`` is by (shoe, round); ``shoe`` is the present one."""

    def rounds_with(shows) -> list[tuple[int, int]]:
        return sorted(key for key, found in seen.items() if shows(found))

    def where(key: tuple[int, int]) -> str:
        return f"Round {key[1]}" if key[0] == shoe else "An earlier shoe"

    hit = rounds_with(lambda s: s.hit_soft_17)
    stood = rounds_with(lambda s: s.stood_soft_17)
    if not rules.hit_soft_17 and len(hit) > len(stood):
        return f"{where(hit[-1])}: the dealer hit a soft 17. Your settings say the dealer stands on it."
    if (
        rules.hit_soft_17 and len(stood) >= 2 and len(stood) > 2 * len(hit)
    ):  # a card that was seen weighs more
        first, last = stood[-2], stood[-1]
        both = (
            f"in rounds {first[1]} and {last[1]}"
            if first[0] == last[0] == shoe
            else "twice, the last time in " + where(last).lower()
        )
        return f"The dealer stood on a soft 17 {both}. Your settings say the dealer hits it."
    if not rules.double_after_split and (found := rounds_with(lambda s: s.doubled_after_split)):
        return f"{where(found[-1])}: a split hand was doubled. Your settings do not allow that."
    if found := rounds_with(lambda s: s.hands > max(1, rules.max_split_hands)):
        allowed = (
            f"allow {rules.max_split_hands} after splitting"
            if rules.max_split_hands > 1
            else "say you cannot split"
        )
        return f"{where(found[-1])}: you had {seen[found[-1]].hands} hands. Your settings {allowed}."
    if not rules.hit_split_aces and (found := rounds_with(lambda s: s.split_ace_drew)):
        return (
            f"{where(found[-1])}: a split ace was given a second card. Your settings say split aces take one."
        )
    return ""
