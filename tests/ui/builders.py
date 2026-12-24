"""Small helpers that build panel states for the UI tests."""

from blackjack_coach.interfaces import (
    LABEL_TO_VALUE,
    Action,
    Advice,
    CardView,
    DealerOdds,
    HandQuery,
    HandView,
    PanelState,
    full_shoe,
    hand_total,
)

EVEN_ODDS = (0.077, 0.077, 0.077, 0.077, 0.077, 0.077, 0.077, 0.077, 0.077, 0.307)


def cards(*labels, first_id=1, unsure=()):
    """CardViews with ids counting up from ``first_id``; ``unsure`` holds the positions to mark."""
    return tuple(CardView(first_id + n, label, n in unsure) for n, label in enumerate(labels))


def advice(mine, up, evs, *, bust=0.5, dealer_bust=0.25, insurance=None, source="engine", **query):
    """An answer of the engine with the given EVs; the best move is the one with the highest EV."""
    q = HandQuery(tuple(LABEL_TO_VALUE[c] for c in mine), LABEL_TO_VALUE[up], full_shoe(8), **query)
    odds = DealerOdds(0.15, 0.15, 0.15, 0.15, 0.15, dealer_bust, 0.0)
    return Advice(q, max(evs, key=evs.get), evs, EVEN_ODDS, bust, odds, insurance, source)


def hand(*labels, first_id=1, status="playing", advice=None, unsure=(), **kw):
    total, soft = hand_total(LABEL_TO_VALUE[c] for c in labels)
    return HandView(
        cards(*labels, first_id=first_id, unsure=unsure), total, soft, status=status, advice=advice, **kw
    )


SIXTEEN_V_TEN = {Action.STAND: -0.540827, Action.HIT: -0.535975, Action.DOUBLE: -1.071950}


def sixteen_against_ten(**state):
    """The classic close decision, ready to be shown."""
    answer = advice(("10", "6"), "10", SIXTEEN_V_TEN, bust=0.616, dealer_bust=0.23)
    view = hand("10", "6", advice=answer)
    return PanelState(
        **{"hands": (view,), "dealer": cards("K", first_id=90), "next_card": EVEN_ODDS, **state}
    )
