"""How much to bet on the next round: a cautious fraction of the Kelly stake, inside the table limits.

The formula is one function, ``kelly_stake``. The app reaches it through ``suggest_bet`` and the
simulator calls it directly, so a simulated bankroll is bet exactly the way the panel advises.
"""

from __future__ import annotations

from math import floor, isfinite

from numba import njit

from ..interfaces import BetAdvice, BettingConfig, EdgeEstimate

# Why the stake is what it is.
KELLY, SHARE_CAP, TABLE_MAX, ROUNDED_UP = 0, 1, 2, 3  # a real bet
# Sit out, or the table minimum for a player who has to bet.
HOUSE_EDGE, TOO_SMALL, OVER_SHARE, NO_MONEY = 4, 5, 6, 7


@njit(nogil=True, cache=True)
def kelly_stake(
    edge, variance, bankroll, min_bet, max_bet, bet_step, kelly_fraction, max_bankroll_fraction, can_sit_out
):  # fmt: skip
    """Return (stake, full Kelly stake, reason code). A stake of 0 means sitting out.

    * Full Kelly is edge / variance * bankroll, and never more than the bankroll.
    * The stake is ``kelly_fraction`` of it, at most ``max_bankroll_fraction`` of the bankroll and the table
      maximum, rounded down to a multiple of ``bet_step``.
    * Is that below the table minimum, then the minimum is still right as long as full Kelly covers it and it is no
      more than ``max_bankroll_fraction`` of the bankroll.
    * Otherwise, and whenever the edge is not positive: sit out, or bet the minimum if that is not possible.
    """
    if bankroll < min_bet:
        return 0.0, 0.0, NO_MONEY
    if edge <= 0.0:
        return (0.0 if can_sit_out else min_bet), 0.0, HOUSE_EDGE
    full = min(bankroll, edge / variance * bankroll) if variance > 0.0 else bankroll
    stake, why, share = kelly_fraction * full, KELLY, max_bankroll_fraction * bankroll
    if stake > share:
        stake, why = share, SHARE_CAP
    if stake > max_bet:
        stake, why = max_bet, TABLE_MAX
    # The tiny extra keeps 0.3 / 0.1 from counting as less than 3 steps.
    stake = min(stake, floor(stake / bet_step + 1e-9) * bet_step)
    if stake >= min_bet:
        return stake, full, why
    if min_bet <= min(full, share * (1 + 1e-9)):
        return min_bet, full, ROUNDED_UP
    return (0.0 if can_sit_out else min_bet), full, (OVER_SHARE if min_bet <= full else TOO_SMALL)


def suggest_bet(edge: EdgeEstimate, betting: BettingConfig) -> BetAdvice:
    """The stake for a round with this edge, and one sentence that says why."""
    if not (isfinite(edge.edge) and isfinite(edge.variance)):
        raise ValueError("The edge is not a number, so there is no bet to suggest.")
    b = betting
    # Without compiling, which would take half a second on the window's own thread. It is the same function.
    stake, full, why = kelly_stake.py_func(
        float(edge.edge), float(edge.variance), float(b.bankroll), float(b.min_bet), float(b.max_bet),
        float(b.bet_step), float(b.kelly_fraction), float(b.max_bankroll_fraction), b.can_sit_out,
    )  # fmt: skip
    return BetAdvice(stake, stake == 0.0, edge.edge, full, _reason(why, stake, full, edge.edge, betting))


def _reason(why: int, stake: float, full: float, edge: float, b: BettingConfig) -> str:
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
    share = f"{b.max_bankroll_fraction:.2%}".rstrip("%").rstrip("0").rstrip(".")
    if why == OVER_SHARE:
        least = f"Edge {percent}, but the table minimum of {money(b.min_bet)} is more than {share}% of your bankroll."
        return f"{least} Sit this one out." if stake == 0 else f"{least} Bet no more than the minimum."
    kelly = {1.0: "full", 0.5: "half", 0.25: "quarter"}.get(b.kelly_fraction, f"{b.kelly_fraction:.0%}")
    if why == ROUNDED_UP:
        small = " is small" if b.kelly_fraction * full < b.min_bet else ""  # or the steps are too large
        return f"Edge {percent}{small}: bet the table minimum of {money(stake)}."
    if why == TABLE_MAX:
        above = f"Edge {percent}, {kelly} Kelly would go above the table maximum of {money(b.max_bet)}"
        return f"{above}." if stake == b.max_bet else f"{above}: bet {money(stake)}."
    if why == SHARE_CAP:
        return f"Edge {percent}, limited to {share}% of your bankroll: {money(stake)}."
    return f"Edge {percent}, {kelly} Kelly suggests {money(stake)}."


def money(amount: float) -> str:
    """'10,000' or '12.50': no decimals unless they are needed."""
    return f"{amount:,.0f}" if abs(amount - round(amount)) < 0.005 else f"{amount:,.2f}"
