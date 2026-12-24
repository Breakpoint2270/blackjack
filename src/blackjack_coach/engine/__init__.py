"""The maths engine: exact expected values from the cards that are still unseen, and bet sizes.

The functions below are the whole public interface. They keep no state, and everything they take and return
can be pickled, so they can run in worker processes.
"""

from .advice import advise, next_card_odds, next_round_edge, warm_up
from .betting import suggest_bet

__all__ = ["advise", "next_card_odds", "next_round_edge", "suggest_bet", "warm_up"]
