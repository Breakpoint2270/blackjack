"""The maths engine as an object.

``blackjack_coach.engine`` is a module, and a module cannot be sent to a worker process or be replaced by a
small stand-in for a test. An instance of this class can.
"""

from __future__ import annotations

from ..interfaces import Advice, Counts, EdgeEstimate, HandQuery, Rules


class MathsEngine:
    """A ``StrategyEngine`` that asks ``blackjack_coach.engine``."""

    def advise(self, q: HandQuery, rules: Rules) -> Advice:
        from .. import engine

        return engine.advise(q, rules)

    def next_round_edge(self, unseen: Counts, rules: Rules) -> EdgeEstimate:
        from .. import engine

        return engine.next_round_edge(unseen, rules)

    def warm_up(self, rules: Rules) -> None:
        from .. import engine

        engine.warm_up(rules)
