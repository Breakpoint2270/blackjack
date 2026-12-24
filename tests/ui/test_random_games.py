"""Random games through the real game session. Whatever happens at the table, sensible or not, panel and pad
have to show it without a warning and without anything being cut off."""

import random

import pytest

from blackjack_coach.app.session import GameSession
from blackjack_coach.interfaces import (
    LABEL_TO_VALUE,
    Action,
    AddCard,
    Advice,
    BetAdvice,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    CorrectCard,
    DealerOdds,
    EdgeEstimate,
    HandsLayout,
    Mode,
    NewRound,
    NextHand,
    PanelState,
    ReportAction,
    Rules,
    SetTarget,
    Shuffle,
    ShuffleSeen,
    StartNewRound,
    SurrenderRule,
    Undo,
    Zone,
    legal_actions,
)
from blackjack_coach.ui.pad import ManualPad
from blackjack_coach.ui.panel import SidePanel

from .inspection import hard_to_read, overflow

LABELS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
#: What is dealt: many aces and eights, for insurance and for splits.
DEALT = (*LABELS, *("A", "8") * 4)
EVERYTHING_ALLOWED = Rules(
    double_after_split=True, surrender=SurrenderRule.LATE, max_split_hands=4, resplit_aces=True,
    hit_split_aces=True,
)  # fmt: skip


class Game:
    """Plays at random. The engine is replaced by one that answers at once, with made-up numbers."""

    def __init__(self, seed: int, mode: Mode) -> None:
        self.dice = random.Random(seed)
        self.mode = mode
        self.session = GameSession(EVERYTHING_ALLOWED, manual=mode is Mode.MANUAL)
        self.version = 0

    def step(self) -> PanelState:
        self.version += 1
        self.session.handle(self._typed() if self.mode is Mode.MANUAL else self._seen())
        return self._state()

    def _typed(self):
        """Something a person might enter."""
        dice, old_card = self.dice, self._old_card()
        return self._one_of(
            (50, AddCard(LABEL_TO_VALUE[dice.choice(DEALT)])),
            (10, SetTarget(dice.choice(list(Zone)))),
            (10, ReportAction(Action.SPLIT)),
            (10, ReportAction(dice.choice(list(Action)))),
            (5, NextHand()),
            (4, Undo()),
            (100 if self._over() else 2, StartNewRound()),
            (0.5, Shuffle()),
            (3 if old_card else 0, CorrectCard(old_card, dice.choice((*LABELS, None)))),
        )

    def _seen(self):
        """Something the tracker might report."""
        dice, old_card = self.dice, self._old_card()
        mine = [card.card_id for hand in self._hands() for card in hand.cards]
        zone = self._one_of(
            (5, Zone.PLAYER), (1 if self.session.dealer_cards else 5, Zone.DEALER), (5, Zone.OTHER)
        )
        unsure, piles = dice.random() < 0.05, dice.randint(1, 4)
        new_card = CardSeen(
            self.version, dice.choice(DEALT), zone, 0.0,
            joins=dice.choice(mine) if mine and zone is Zone.PLAYER else None,
            needs_confirmation=unsure,
            candidates=tuple(zip(dice.sample(LABELS, 3), (0.5, 0.3, 0.1), strict=True)) if unsure else (),
        )  # fmt: skip
        layout = HandsLayout(tuple(tuple(mine[n::piles]) for n in range(piles)))
        return self._one_of(
            (50, new_card),
            (10 if len(mine) >= piles else 0, layout),
            (100 if self._over() else 2, NewRound(0.0)),
            (0.5, ShuffleSeen(0.0)),
            (0.5, ShuffleSeen(0.0, needs_confirmation=True)),
            (2 if old_card else 0, CardRelabelled(old_card, dice.choice(LABELS))),
            (2 if old_card else 0, CardRetracted(old_card)),
            (2 if old_card else 0, CorrectCard(old_card, dice.choice((*LABELS, None)))),
        )

    def _hands(self):
        return self.session.hand_views(lambda _: None)

    def _over(self) -> bool:
        """Nothing left to decide, or the dealer has drawn: time for the next round."""
        hands = self._hands()
        done = bool(hands) and all(hand.status in ("bust", "done", "21") for hand in hands)
        return done or len(self.session.dealer_cards) > 2

    def _one_of(self, *weighted):
        weights, things = zip(*weighted, strict=True)
        return self.dice.choices(things, weights)[0]

    def _old_card(self) -> int | None:
        """The id of any card on the table."""
        piles = (*(h.cards for h in self._hands()), self.session.dealer_cards, self.session.other_cards)
        ids = [card.card_id for pile in piles for card in pile]
        return self.dice.choice(ids) if ids else None

    def _answer(self, query) -> Advice | None:
        if self.dice.random() < 0.2:
            return None  # still working on it
        evs = {action: self.dice.uniform(-2, 2) for action in legal_actions(query, EVERYTHING_ALLOWED)}
        odds = DealerOdds(0.1, 0.1, 0.1, 0.1, 0.1, self.dice.random(), 0.0)
        insurance = self.dice.uniform(-0.2, 0.2) if query.dealer_up == 1 else None
        return Advice(
            query, max(evs, key=evs.get), evs, self._next_card(), self.dice.random(), odds, insurance
        )

    def _next_card(self) -> tuple[float, ...]:
        unseen = self.session.unseen
        return tuple(n / sum(unseen) for n in unseen)

    def _state(self) -> PanelState:
        s, edge = self.session, self.dice.uniform(-0.05, 0.05)
        questions = s.questions()
        if edge > 0:
            bet = BetAdvice(self.dice.choice((5, 45, 12.5, 100_000)), False, edge, 50.0, "The shoe is good.")
        else:
            bet = BetAdvice(0.0, True, edge, 0.0, "The house has the edge. Sit this one out.")
        return PanelState(
            version=self.version, mode=self.mode, status="Watching the table", target=s.target,
            hands=s.hand_views(self._answer), active_hand=s.active_hand,
            dealer=s.dealer_cards, others=s.other_cards, next_card=self._next_card(),
            cards_seen=s.cards_seen, cards_left=sum(s.unseen),
            running_count=s.running_count, true_count=s.true_count,
            edge=EdgeEstimate(edge, 1.3, "exact"), bet=bet,
            question=questions[0] if questions else None, questions_waiting=max(0, len(questions) - 1),
            can_undo=s.can_undo,
        )  # fmt: skip


@pytest.mark.parametrize("mode", list(Mode))
def test_panel_and_pad_can_show_it(shown, qtlog, mode):
    panel, pad = shown(SidePanel()), shown(ManualPad())
    pad.set_rules(EVERYTHING_ALLOWED)
    for seed in range(4):
        game = Game(seed, mode)
        for _ in range(100):
            state = game.step()
            panel.render(state)
            pad.render(state)
            assert overflow(panel) == [], state
            assert overflow(pad) == [], state
        assert hard_to_read(panel) == [], state
    assert [record.message for record in qtlog.records] == []
