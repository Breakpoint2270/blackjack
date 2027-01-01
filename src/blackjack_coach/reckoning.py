"""What came of a number of rounds, what was to be expected of them, and how much of it was luck.

Every bet has a worth before the first card is dealt: the edge at that moment, times the bet. What mistakes give up
comes off it. That is what was to be expected, whatever the cards then did. The rest of the result is luck.

How far luck usually goes is known, too. Every round adds the variance of its result, so after four times as many
rounds luck reaches twice as far, while what was to be expected has become four times as much. In one evening luck is
by far the larger of the two.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from .interfaces import PlayedRound, Reckoning, Report


def reckon(rounds: Sequence[PlayedRound], since: Report | None = None) -> Report:
    """``rounds``: oldest first. ``since``: what has come of the rounds before them, to go on from there."""
    before = since or Report()
    curve: list[Reckoning] = []
    result, variance = before.result, before.spread**2
    staked, worth, lost = before.staked, before.worth, before.lost
    moves, mistakes, unjudged = before.moves, before.mistakes, before.unjudged
    for r in _with_odds(rounds):
        if r.net is None or r.edge is None or r.variance is None:
            continue
        result += r.net
        staked += r.stake
        worth += r.stake * r.edge
        lost += r.stake * r.ev_lost
        variance += r.stake**2 * r.variance
        moves += r.moves
        mistakes += r.mistakes
        unjudged += r.unjudged
        curve.append(Reckoning(result, worth - lost, math.sqrt(variance)))
    left_out = before.left_out + len(rounds) - len(curve)
    everything, whole = (*before.rounds, *rounds), (*before.curve, *curve)
    return Report(everything, whole, left_out, staked, worth, lost, moves, mistakes, unjudged)


def _with_odds(rounds: Sequence[PlayedRound]) -> list[PlayedRound]:
    """A round can begin before the maths is ready. A few cards change the odds very little, so it takes those of the
    round after it, and one at the end those of the round before."""
    filled = list(rounds)
    for order in (reversed(range(len(filled))), range(len(filled))):
        known: PlayedRound | None = None
        for n in order:
            if filled[n].edge is not None and filled[n].variance is not None:
                known = filled[n]
            elif known is not None:
                filled[n] = replace(filled[n], edge=known.edge, variance=known.variance)
    return filled
