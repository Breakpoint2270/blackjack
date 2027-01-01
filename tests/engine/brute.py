"""Blackjack by brute force: straight from the rules, in exact fractions, slow and simple on purpose.

Nothing here is shared with the engine or uses its shortcuts. Cards are dealt in the order of a real table:
the dealer's hole card first, then the player's cards, then the dealer's. Every possible card is tried every
time. That is only affordable for a shoe of about a dozen cards.

``Results`` is a complete distribution: how likely the player is to win (or lose) each amount, in units of the
bet, with the dealer having blackjack or not. Averages and variances both follow from it.
"""

from collections.abc import Callable, Iterator
from fractions import Fraction
from functools import cache

from blackjack_coach.interfaces import (
    Action,
    Counts,
    HandQuery,
    Rules,
    SurrenderRule,
    hand_total,
    legal_actions,
)

type Results = dict[tuple[Fraction, bool], Fraction]  # (amount won, dealer had blackjack) -> chance

BUST = 0


def deals(shoe: Counts) -> Iterator[tuple[int, Fraction, Counts]]:
    """Every card that can come next: (value, chance, shoe without it)."""
    for i, count in enumerate(shoe):
        if count:
            yield i + 1, Fraction(count, sum(shoe)), (*shoe[:i], count - 1, *shoe[i + 1 :])


def without(shoe: Counts, *cards: int) -> Counts:
    left = list(shoe)
    for card in cards:
        left[card - 1] -= 1
    assert min(left) >= 0
    return tuple(left)


def is_blackjack(a: int, b: int) -> bool:
    return {a, b} == {1, 10}


def blackjack_chance(up: int, seen: Counts) -> Fraction:
    """Chance that the hidden card gives the dealer blackjack."""
    return sum((chance for hole, chance, _ in deals(seen) if is_blackjack(up, hole)), Fraction(0))


def two_ways(no_blackjack: tuple[Fraction, Fraction], blackjack: tuple[Fraction, Fraction]) -> Results:
    """Results from (amount won, chance) without and with a dealer blackjack. What cannot happen is left out."""
    ways = {(no_blackjack[0], False): no_blackjack[1], (blackjack[0], True): blackjack[1]}
    return {key: chance for key, chance in ways.items() if chance}


def add(results: dict, key, chance: Fraction) -> None:
    results[key] = results.get(key, Fraction(0)) + chance


def mean(results: Results) -> Fraction:
    return sum(won * chance for (won, _), chance in results.items())


def variance(results: Results) -> Fraction:
    return sum(won**2 * chance for (won, _), chance in results.items()) - mean(results) ** 2


@cache
def dealer_totals(cards: tuple[int, ...], shoe: Counts, hits_soft_17: bool) -> dict[int, Fraction]:
    """Chance of every final dealer total, BUST for more than 21."""
    total, soft = hand_total(cards)
    if total > 21:
        return {BUST: Fraction(1)}
    if total > 17 or (total == 17 and not (soft and hits_soft_17)):
        return {total: Fraction(1)}
    finals: dict[int, Fraction] = {}
    for card, chance, left in deals(shoe):
        for final, then in dealer_totals((*cards, card), left, hits_soft_17).items():
            add(finals, final, chance * then)
    return finals


def settle(hands: tuple[tuple[int, int], ...], up: int, hole: int, shoe: Counts, rules: Rules) -> Results:
    """Pay out hands given as (final total, stake)."""
    if is_blackjack(up, hole):
        return {(Fraction(-sum(stake for _, stake in hands)), True): Fraction(1)}
    results: Results = {}
    for dealer, chance in dealer_totals((up, hole), shoe, rules.hit_soft_17).items():
        won = 0
        for total, stake in hands:
            if total == BUST or total < dealer:
                won -= stake
            elif total > dealer:
                won += stake
        add(results, (Fraction(won), False), chance)
    return results


def endings(
    cards: tuple[int, ...], move: Action, up: int, seen: Counts, real: Counts, rules: Rules, from_split: bool
) -> Iterator[tuple[int, int, Fraction, Counts]]:
    """All ways the player's hand can end when ``move`` is made now and the best moves after that.

    ``seen``: the unseen cards as the player knows them; the hole card is still among them. ``real``: the
    cards actually left in the shoe. Yields (final total, stake, chance, cards left).
    """
    if move is Action.STAND:
        yield hand_total(cards)[0], 1, Fraction(1), real
        return
    for card, chance, left in deals(real):
        hand = (*cards, card)
        total, _ = hand_total(hand)
        if total > 21:
            yield BUST, 2 if move is Action.DOUBLE else 1, chance, left
        elif move is Action.DOUBLE:
            yield total, 2, chance, left
        else:
            now_seen = without(seen, card)
            then = best_move(hand, up, now_seen, rules, from_split)
            for final, stake, p, rest in endings(hand, then, up, now_seen, left, rules, from_split):
                yield final, stake, chance * p, rest


@cache
def _best_move(cards: tuple[int, ...], up: int, seen: Counts, rules: Rules, from_split: bool) -> Action:
    # At the split limit, so that SPLIT is never among the moves.
    q = HandQuery(cards, up, seen, from_split, rules.max_split_hands)
    moves = [a for a in legal_actions(q, rules) if a is not Action.SURRENDER]
    return max(moves, key=lambda move: mean(one_hand(cards, move, up, seen, rules, from_split)))


def best_move(cards: tuple[int, ...], up: int, seen: Counts, rules: Rules, from_split: bool) -> Action:
    # Only the first card matters for the rules (split aces); the order of the others does not.
    return _best_move((cards[0], *sorted(cards[1:])), up, seen, rules, from_split)


@cache
def one_hand(
    cards: tuple[int, ...], move: Action, up: int, seen: Counts, rules: Rules, from_split: bool = False
) -> Results:
    """Everything that can happen after ``move``, given that the player gets to act."""
    results: Results = {}
    possible = Fraction(0)
    for hole, chance, real in deals(seen):
        if rules.dealer_peeks and is_blackjack(up, hole):
            continue  # the round is over before the player can act
        possible += chance
        for final, stake, p, left in endings(cards, move, up, seen, real, rules, from_split):
            for key, q in settle(((final, stake),), up, hole, left, rules).items():
                add(results, key, chance * p * q)
    return {key: chance / possible for key, chance in results.items()}


def split(pair: int, up: int, seen: Counts, rules: Rules, again: Callable[[int], bool]) -> Results:
    """Split a pair (both cards already gone from ``seen``) and play the hands one after the other.

    ``again(hands)``: with that many hands on the table, is a new pair split again?
    """
    results: Results = {}
    possible = Fraction(0)
    one_card_only = pair == 1 and not rules.hit_split_aces
    for hole, hole_chance, shoe in deals(seen):
        if rules.dealer_peeks and is_blackjack(up, hole):
            continue
        possible += hole_chance
        # (hands still to play, hands on the table, finished hands, cards left) -> chance
        open_rounds = {(2, 2, (), shoe): hole_chance}
        while open_rounds:
            (waiting, count, done, real), so_far = open_rounds.popitem()
            if not waiting:
                for key, p in settle(done, up, hole, real, rules).items():
                    add(results, key, so_far * p)
                continue
            for card, chance, left in deals(real):
                if card == pair and count < rules.max_split_hands and again(count):
                    add(open_rounds, (waiting + 1, count + 1, done, left), so_far * chance)
                    continue
                hand, now_seen = (pair, card), without(seen, card)
                move = Action.STAND if one_card_only else best_move(hand, up, now_seen, rules, True)
                for final, stake, p, rest in endings(hand, move, up, now_seen, left, rules, True):
                    finished = tuple(sorted((*done, (final, stake))))
                    add(open_rounds, (waiting - 1, count, finished, rest), so_far * chance * p)
    return {key: chance / possible for key, chance in results.items()}


def whole_round(shoe: Counts, rules: Rules) -> Results:
    """One round dealt from ``shoe`` with the best play: at most one split, insurance when worth it."""
    results: Results = {}
    for first, p1, shoe1 in deals(shoe):
        for up, p2, shoe2 in deals(shoe1):
            for second, p3, seen in deals(shoe2):
                deal = p1 * p2 * p3
                insured = up == 1 and Fraction(3 * seen[9], sum(seen)) > 1
                natural = is_blackjack(first, second)
                no_blackjack = Fraction(0)
                rest: Results = {}
                for hole, chance, _ in deals(seen):
                    if not is_blackjack(up, hole):
                        no_blackjack += chance
                    elif rules.dealer_peeks or natural:
                        add(rest, (Fraction(0 if natural else -1), True), chance)
                if natural:
                    add(rest, (Fraction(rules.blackjack_payout), False), no_blackjack)
                elif no_blackjack or not rules.dealer_peeks:
                    act = no_blackjack if rules.dealer_peeks else Fraction(1)
                    for key, p in best_play((first, second), up, seen, rules).items():
                        add(rest, key, act * p)
                # An early surrender is decided before anybody knows of a blackjack, so against all of the above.
                if rules.surrender is SurrenderRule.EARLY and not natural and mean(rest) < Fraction(-1, 2):
                    theirs = blackjack_chance(up, seen)
                    rest = two_ways((Fraction(-1, 2), 1 - theirs), (Fraction(-1, 2), theirs))
                for (won, blackjack), p in rest.items():
                    side = (Fraction(1) if blackjack else Fraction(-1, 2)) if insured else 0
                    add(results, (won + side, blackjack), deal * p)
    return results


@cache
def best_play(cards: tuple[int, int], up: int, seen: Counts, rules: Rules) -> Results:
    if cards[0] > cards[1]:
        return best_play((cards[1], cards[0]), up, seen, rules)
    options = []
    for action in legal_actions(HandQuery(cards, up, seen), rules):
        if action is Action.SURRENDER:
            if rules.surrender is SurrenderRule.LATE:  # an early one is weighed up in whole_round
                # With a peek the dealer has no blackjack by now; without one it takes the whole bet after all.
                theirs = Fraction(0) if rules.dealer_peeks else blackjack_chance(up, seen)
                options.append(two_ways((Fraction(-1, 2), 1 - theirs), (Fraction(-1), theirs)))
        elif action is Action.SPLIT:
            assert rules.max_split_hands == 2
            options.append(split(cards[0], up, seen, rules, lambda count: False))
        else:
            options.append(one_hand(cards, action, up, seen, rules))
    return max(options, key=mean)
