"""How much to bet on the next round: a cautious fraction of the Kelly stake, inside the table limits.

The formula is one compiled function, ``kelly_stake``. The app reaches it through ``suggest_bet`` and the
simulator calls it directly, so a simulated bankroll is bet exactly the way the panel advises.
"""

from __future__ import annotations

from math import floor, isfinite

from numba import njit

from ..interfaces import BetAdvice, BettingConfig, EdgeEstimate

# Why the stake is what it is.
KELLY, SHARE_CAP, TABLE_MAX, ROUNDED_UP = 0, 1, 2, 3  # a real bet
HOUSE_EDGE, TOO_SMALL, NO_MONEY = 4, 5, 6  # sit out, or the table minimum for a player who has to bet


@njit(nogil=True, cache=True)
def kelly_stake(
    edge, variance, bankroll, min_bet, max_bet, bet_step, kelly_fraction, max_bankroll_fraction, can_sit_out
):  # fmt: skip
    """Return (stake, full Kelly stake, reason code). A stake of 0 means sitting out.

    * Full Kelly is edge / variance * bankroll, and never more than the bankroll.
    * The stake is ``kelly_fraction`` of it, at most ``max_bankroll_fraction`` of the bankroll and the table
      maximum, rounded down to a multiple of ``bet_step``.
    * Is that below the table minimum, then the minimum is still right as long as full Kelly covers it.
    * Otherwise, and whenever the edge is not positive: sit out, or bet the minimum if that is not possible.
    """
    if bankroll < min_bet:
        return 0.0, 0.0, NO_MONEY
    if edge <= 0.0:
        return (0.0 if can_sit_out else min_bet), 0.0, HOUSE_EDGE
    full = min(bankroll, edge / variance * bankroll) if variance > 0.0 else bankroll
    stake, why = kelly_fraction * full, KELLY
    if stake > max_bankroll_fraction * bankroll:
        stake, why = max_bankroll_fraction * bankroll, SHARE_CAP
    if stake > max_bet:
        stake, why = max_bet, TABLE_MAX
    # The tiny extra keeps 0.3 / 0.1 from counting as less than 3 steps.
    stake = min(stake, floor(stake / bet_step + 1e-9) * bet_step)
    if stake >= min_bet:
        return stake, full, why
    if min_bet <= full:
        return min_bet, full, ROUNDED_UP
    return (0.0 if can_sit_out else min_bet), full, TOO_SMALL


def suggest_bet(edge: EdgeEstimate, betting: BettingConfig) -> BetAdvice:
    """The stake for a round with this edge, and one sentence that says why."""
    if not (isfinite(edge.edge) and isfinite(edge.variance)):
        raise ValueError("The edge is not a number, so there is no bet to suggest.")
    b = betting
    stake, full, why = kelly_stake(
        float(edge.edge), float(edge.variance), float(b.bankroll), float(b.min_bet), float(b.max_bet),
        float(b.bet_step), float(b.kelly_fraction), float(b.max_bankroll_fraction), b.can_sit_out,
    )  # fmt: skip
    return BetAdvice(stake, stake == 0.0, edge.edge, full, _reason(why, stake, edge.edge, betting))


def _reason(why: int, stake: float, edge: float, b: BettingConfig) -> str:
    percent = f"{edge:+.2%}"
    if why == NO_MONEY:
        return f"A bankroll of {money(b.bankroll)} does not cover the table minimum of {money(b.min_bet)}."
    if why == HOUSE_EDGE:
        house = f"The house has the edge ({percent})." if edge < -0.00005 else "Neither side has an edge."
        return f"{house} Sit this one out." if stake == 0 else f"{house} Bet the minimum of {money(stake)}."
    if why == TOO_SMALL:
        small = (
            f"Edge {percent} is too small for a bankroll of {money(b.bankroll)} "
            f"and a table minimum of {money(b.min_bet)}."
        )
        return f"{small} Sit this one out." if stake == 0 else f"{small} Bet no more than the minimum."
    kelly = {1.0: "full", 0.5: "half", 0.25: "quarter"}.get(b.kelly_fraction, f"{b.kelly_fraction:.0%}")
    if why == ROUNDED_UP:
        return f"Edge {percent} is small: bet the table minimum of {money(stake)}."
    if why == TABLE_MAX:
        return f"Edge {percent}, {kelly} Kelly would go above the table maximum of {money(stake)}."
    if why == SHARE_CAP:
        share = f"{b.max_bankroll_fraction:.2%}".rstrip("%").rstrip("0").rstrip(".")
        return f"Edge {percent}, limited to {share}% of your bankroll: {money(stake)}."
    return f"Edge {percent}, {kelly} Kelly suggests {money(stake)}."


def money(amount: float) -> str:
    """'10,000' or '12.50': no decimals unless they are needed."""
    return f"{amount:,.0f}" if abs(amount - round(amount)) < 0.005 else f"{amount:,.2f}"
