import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from blackjack_coach.app.session import GameSession, price_decisions
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    Advice,
    AnswerShuffle,
    CardQuestion,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    CorrectCard,
    DealerOdds,
    HandsLayout,
    NewRound,
    NextHand,
    ReportAction,
    Rules,
    SetTarget,
    Shuffle,
    ShuffleQuestion,
    ShuffleSeen,
    StartNewRound,
    Undo,
    Zone,
    full_shoe,
    legal_actions,
    remove_cards,
)

EIGHT = full_shoe(8)
NO_DEALER = DealerOdds(0, 0, 0, 0, 0, 1, 0)


def manual(rules=None, **kw):
    return GameSession(rules or Rules(), manual=True, **kw)


def screen(rules=None):
    return GameSession(rules or Rules(), manual=False)


def play(session, *items):
    """Numbers are typed cards, everything else is passed on."""
    for item in items:
        session.handle(AddCard(item) if isinstance(item, int) else item)
    return session


def seen(card_id, label, zone=Zone.PLAYER, **kw):
    return CardSeen(card_id, label, zone, t=float(card_id), **kw)


def cards_of(session):
    return [tuple(c.label for c in h.cards) for h in session.hand_views(lambda q: None)]


def fake_advice(evs):
    """An engine that values every action at a fixed number."""

    def advise(q):
        rated = {a: evs.get(a, -1.0) for a in legal_actions(q, Rules())}
        insurance = evs.get(Action.INSURANCE) if q.dealer_up == 1 else None
        return Advice(q, max(rated, key=rated.get), rated, (0.1,) * 10, 0.5, NO_DEALER, insurance)

    return advise


def records(session, evs, rules=None):
    drafts = [d for _, d in session.collect_decisions()]
    return price_decisions(drafts, fake_advice(evs), rules or Rules(), shoe=1, now=0.0)


class TestCounting:
    def test_every_card_leaves_the_shoe_once(self):
        s = play(manual(), 10, 6, 5)
        assert s.unseen == remove_cards(EIGHT, (10, 6, 5))
        assert s.cards_seen == 3
        assert s.running_count == 1

    def test_new_round_keeps_the_count(self):
        s = play(manual(), 10, 6, 5, StartNewRound(), 2)
        assert s.unseen == remove_cards(EIGHT, (10, 6, 5, 2))
        assert cards_of(s) == [("2",)]
        assert s.round == 2

    def test_empty_new_rounds_do_not_add_up(self):
        s = play(manual(), StartNewRound(), StartNewRound(), 5, StartNewRound(), StartNewRound())
        assert s.round == 2

    def test_shuffle_puts_everything_back(self):
        s = play(manual(), 10, 6, 5, Shuffle())
        assert s.unseen == EIGHT
        assert s.running_count == 0
        assert s.between_rounds
        assert s.shoe == 2

    @given(st.lists(st.sampled_from([*range(1, 11), "new", "undo", "shuffle", "D", "O", "P"]), max_size=60))
    @settings(max_examples=200, deadline=None)
    def test_the_shoe_always_adds_up(self, steps):
        s = manual()
        history = [()]  # cards seen since the last shuffle, one entry per undoable step
        for step in steps:
            if isinstance(step, int):
                play(s, step)
                history.append((*history[-1], step))
            elif step == "new":
                if not s.between_rounds:
                    history.append(history[-1])
                play(s, StartNewRound())
            elif step == "shuffle":
                if not s.between_rounds:
                    history.append(history[-1])  # a shuffle first ends the round
                play(s, Shuffle())
                history.append(())
            elif step == "undo":
                play(s, Undo())
                if len(history) > 1:
                    history.pop()
            else:
                play(s, SetTarget({"D": Zone.DEALER, "O": Zone.OTHER, "P": Zone.PLAYER}[step]))
            assert s.unseen == remove_cards(EIGHT, history[-1])


class TestTarget:
    def test_follows_the_deal(self):
        s = manual()
        targets = []
        for card in (10, 6, 2):
            targets.append(s.target)
            play(s, card)
        assert targets == [Zone.PLAYER, Zone.DEALER, Zone.PLAYER]
        assert s.target is Zone.PLAYER  # 12 against 6 is still my turn
        assert cards_of(s) == [("10", "2")]
        assert s.dealer_up == 6

    def test_moves_to_the_dealer_when_my_hand_is_finished(self):
        assert play(manual(), 10, 6, 2, 10).target is Zone.DEALER  # bust
        assert play(manual(), 10, 6, 7, ReportAction(Action.STAND)).target is Zone.DEALER
        assert play(manual(), 10, 6, 1).target is Zone.DEALER  # blackjack

    def test_my_choice_wins_until_the_next_round(self):
        s = play(manual(), SetTarget(Zone.OTHER), 5, 6)
        assert [c.label for c in s.other_cards] == ["5", "6"]
        assert play(s, StartNewRound()).target is Zone.PLAYER

    def test_can_be_switched_off(self):
        assert play(manual(auto_target=False), 10).target is Zone.PLAYER


class TestHands:
    def test_a_decision_waits_for_both_cards_and_the_dealer(self):
        s = manual()
        for card, wanted in ((10, 0), (6, 0), (2, 1)):
            play(s, card)
            assert len(s.queries()) == wanted

    def test_query_holds_exactly_what_is_known(self):
        q = play(manual(), 10, 6, 2).queries()[0]
        assert (sorted(q.cards), q.dealer_up, q.from_split, q.hands_in_play) == ([2, 10], 6, False, 1)
        assert q.unseen == remove_cards(EIGHT, (10, 6, 2))

    def test_blackjack_needs_no_decision_except_insurance(self):
        assert play(manual(), 10, 6, 1).queries() == {}
        assert len(play(manual(), 10, 1, 1).queries()) == 1

    def test_no_advice_once_the_dealer_plays(self):
        s = play(manual(), 10, 6, 7, SetTarget(Zone.DEALER), 10)
        assert s.queries() == {}
        assert s.hand_views(lambda q: None)[0].status == "done"

    def test_double_takes_one_card_and_closes_the_hand(self):
        s = play(manual(), 6, 6, 5, ReportAction(Action.DOUBLE), 2)
        assert s.hand_views(lambda q: None)[0].status == "done"
        assert s.queries() == {}


class TestManualSplit:
    def test_pair_separates_and_play_moves_on(self):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT))
        assert cards_of(s) == [("8",), ("8",)]
        play(s, 10)  # 18 on the first hand
        assert cards_of(s) == [("8", "10"), ("8",)]
        play(s, ReportAction(Action.STAND))
        assert s.active_hand == 1
        play(s, 3)
        assert cards_of(s) == [("8", "10"), ("8", "3")]
        q = s.queries()[1]
        assert q.from_split
        assert q.hands_in_play == 2
        assert Action.DOUBLE not in legal_actions(q, s.rules)  # 11, but no double after split

    def test_split_aces_get_one_card_each(self):
        s = play(manual(), 1, 6, 1, ReportAction(Action.SPLIT), 5, 9)
        assert cards_of(s) == [("A", "5"), ("A", "9")]
        assert s.queries() == {}
        assert s.target is Zone.DEALER

    def test_next_hand_switches_back_and_forth(self):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT), 2, NextHand(), 3, NextHand(), 4)
        assert cards_of(s) == [("8", "2", "4"), ("8", "3")]

    def test_reporting_a_split_on_a_non_pair_changes_nothing(self):
        s = play(manual(), 8, 6, 7, ReportAction(Action.SPLIT))
        assert cards_of(s) == [("8", "7")]

    def test_resplit_when_the_rules_allow_it(self):
        s = play(manual(Rules(max_split_hands=4)), 8, 6, 8, ReportAction(Action.SPLIT), 8)
        play(s, ReportAction(Action.SPLIT))
        assert cards_of(s) == [("8",), ("8",), ("8",)]


class TestScreenHands:
    def test_split_seen_by_the_tracker(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1, 3),)))
        play(s, HandsLayout(((1,), (3,))), seen(4, "K", joins=1), HandsLayout(((1, 4), (3,))))
        assert cards_of(s) == [("8", "K"), ("8",)]
        assert all(h.from_split for h in s.hand_views(lambda q: None))

    def test_a_new_card_goes_to_the_hand_it_lies_on(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1,), (3,))))
        play(s, seen(4, "2", joins=3))
        assert cards_of(s) == [("8",), ("8", "2")]
        assert list(s.queries()) == [1]

    def test_cards_laid_out_with_gaps_are_one_hand(self):
        s = play(screen(), seen(1, "9"), seen(2, "6", Zone.DEALER), seen(3, "5"), HandsLayout(((1,), (3,))))
        assert cards_of(s) == [("9", "5")]
        assert not s.hand_views(lambda q: None)[0].from_split

    def test_tens_of_different_rank_can_be_split(self):
        s = play(screen(), seen(1, "K"), seen(2, "6", Zone.DEALER), seen(3, "J"), HandsLayout(((1,), (3,))))
        assert cards_of(s) == [("K",), ("J",)]

    def test_events_from_before_a_shuffle_are_ignored(self):
        s = play(screen(), seen(1, "8"), ShuffleSeen(2.0))
        play(s, CardRelabelled(1, "9"), CardRetracted(1), HandsLayout(((1,),)), NewRound(3.0))
        assert s.unseen == EIGHT


class TestUncertainty:
    def test_unsure_card_counts_and_asks(self):
        s = play(screen(), seen(1, "8", needs_confirmation=True, candidates=(("8", 0.6), ("3", 0.3))))
        assert s.cards_seen == 1
        question = s.questions()[0]
        assert isinstance(question, CardQuestion)
        assert question.guess == "8"

    def test_the_answer_replaces_the_guess(self):
        s = play(screen(), seen(1, "8", needs_confirmation=True), CorrectCard(1, "3"))
        assert s.unseen == remove_cards(EIGHT, (3,))
        assert s.questions() == ()

    def test_confirming_the_guess_is_also_an_answer(self):
        s = play(screen(), seen(1, "8", needs_confirmation=True), CorrectCard(1, "8"))
        assert s.unseen == remove_cards(EIGHT, (8,))
        assert s.questions() == ()

    def test_not_a_card(self):
        s = play(screen(), seen(1, "8", needs_confirmation=True), CorrectCard(1, None))
        assert s.unseen == EIGHT
        assert s.between_rounds

    def test_correcting_a_card_from_an_earlier_round(self):
        s = play(screen(), seen(1, "8"), NewRound(2.0), seen(2, "5"), CorrectCard(1, "9"))
        assert s.unseen == remove_cards(EIGHT, (9, 5))

    def test_old_questions_expire(self):
        s = play(screen(), seen(1, "8", needs_confirmation=True), NewRound(2.0))
        assert len(s.questions()) == 1
        play(s, seen(2, "5"), NewRound(3.0))
        assert s.questions() == ()
        assert s.cards_seen == 2


class TestMissedShuffle:
    def test_asks_when_a_card_cannot_exist(self):
        s = play(manual(Rules(decks=1, penetration=1.0)), SetTarget(Zone.OTHER), 5, 5, 5, 5)
        assert s.questions() == ()
        play(s, 5)
        assert isinstance(s.questions()[0], ShuffleQuestion)
        assert "5 5s" in s.questions()[0].reason
        assert s.unseen[4] == 0  # never negative

    def test_yes_keeps_only_the_cards_on_the_table(self):
        s = play(
            manual(Rules(decks=1, penetration=1.0)), SetTarget(Zone.OTHER), 5, 5, 5, 5, StartNewRound(), 5
        )
        play(s, AnswerShuffle(True))
        assert s.unseen == remove_cards(full_shoe(1), (5,))
        assert s.questions() == ()

    def test_no_is_respected_for_a_while(self):
        s = manual(Rules(decks=1, penetration=0.5))
        play(s, SetTarget(Zone.OTHER), *[10] * 14, *range(1, 10), *range(1, 10), *range(1, 9))
        assert isinstance(s.questions()[0], ShuffleQuestion)  # 40 of 52 is beyond 75%
        play(s, AnswerShuffle(False), 9)
        assert s.questions() == ()

    def test_screen_is_unsure_so_nothing_is_reset_yet(self):
        s = play(screen(), seen(1, "8"), ShuffleSeen(2.0, needs_confirmation=True, reason="saw a banner"))
        assert s.cards_seen == 1
        assert s.questions()[0].reason == "saw a banner"
        play(s, AnswerShuffle(True))
        assert s.shoe == 2


class TestUndo:
    def test_undo_a_shuffle_brings_the_shoe_back(self):
        s = play(manual(), 10, 6, 5, StartNewRound(), Shuffle(), Undo())
        assert s.unseen == remove_cards(EIGHT, (10, 6, 5))

    def test_undo_a_split(self):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT), Undo())
        assert cards_of(s) == [("8", "8")]

    def test_undo_takes_the_layout_with_the_card(self):
        s = play(screen(), seen(1, "8"), HandsLayout(((1,),)), seen(2, "9"), HandsLayout(((1, 2),)), Undo())
        assert cards_of(s) == [("8",)]

    def test_undo_on_an_empty_session_is_harmless(self):
        assert play(manual(), Undo()).unseen == EIGHT


class TestDecisionLog:
    HIT_IS_BEST = {Action.HIT: 0.1, Action.STAND: -0.2, Action.DOUBLE: -0.3}

    def test_hit_then_stand(self):
        s = play(manual(), 10, 9, 2, 5, SetTarget(Zone.DEALER), 10, StartNewRound())
        got = records(s, {Action.HIT: -0.1, Action.STAND: -0.3, Action.DOUBLE: -0.9})
        assert [(r.cards, r.chosen, r.chosen_from) for r in got] == [
            ((10, 2), Action.HIT, "inferred"),
            ((10, 2, 5), Action.STAND, "inferred"),
        ]
        assert [r.ev_loss for r in got] == pytest.approx([0.0, 0.2])

    def test_double_is_inferred_when_it_explains_the_cards_better(self):
        s = play(manual(), 6, 6, 5, 2, SetTarget(Zone.DEALER), 10, StartNewRound())
        got = records(s, {Action.HIT: 0.3, Action.STAND: -0.2, Action.DOUBLE: 0.6})
        assert [(r.cards, r.chosen, r.ev_loss) for r in got] == [((6, 5), Action.DOUBLE, 0.0)]

    def test_a_reported_move_is_never_reinterpreted(self):
        s = play(manual(), 6, 6, 5, ReportAction(Action.HIT), 2, SetTarget(Zone.DEALER), 10, StartNewRound())
        got = records(s, {Action.HIT: 0.3, Action.STAND: -0.2, Action.DOUBLE: 0.6})
        assert [(r.chosen, r.chosen_from) for r in got] == [
            (Action.HIT, "reported"),
            (Action.STAND, "inferred"),
        ]
        assert got[0].ev_loss == pytest.approx(0.3)

    def test_no_decision_when_the_dealer_had_blackjack(self):
        s = play(manual(), 10, 10, 6, SetTarget(Zone.DEALER), 1, StartNewRound())
        assert records(s, self.HIT_IS_BEST) == []

    def test_split_from_the_screen(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1, 3),)))
        play(s, HandsLayout(((1,), (3,))), seen(4, "K", joins=1), HandsLayout(((1, 4), (3,))))
        play(s, seen(5, "J", joins=3), HandsLayout(((1, 4), (3, 5))), seen(6, "9", Zone.DEALER))
        play(s, NewRound(9.0))
        got = records(s, {Action.SPLIT: 0.4, Action.STAND: 0.2})
        assert [(r.cards, r.chosen) for r in got] == [
            ((8, 8), Action.SPLIT),
            ((8, 10), Action.STAND),
            ((8, 10), Action.STAND),
        ]

    def test_insurance_taken_is_logged_with_its_cost(self):
        s = play(manual(), 10, 1, 6, ReportAction(Action.INSURANCE), 4, StartNewRound())
        got = records(s, {**self.HIT_IS_BEST, Action.INSURANCE: -0.08})
        assert (got[0].chosen, got[0].best, got[0].chosen_from) == (
            Action.INSURANCE,
            Action.STAND,
            "reported",
        )
        assert got[0].ev_loss == pytest.approx(0.04)

    def test_unreported_insurance_is_assumed_to_follow_the_advice(self):
        s = play(manual(), 10, 1, 6, 4, StartNewRound())
        got = records(s, {**self.HIT_IS_BEST, Action.INSURANCE: -0.08})
        assert (got[0].chosen, got[0].ev_loss, got[0].chosen_from) == (Action.STAND, 0.0, "inferred")

    def test_each_round_is_handed_out_once(self):
        s = play(manual(), 10, 9, 2, 5, StartNewRound())
        assert len(s.collect_decisions()) == 2
        assert s.collect_decisions() == []
        play(s, Undo(), StartNewRound())
        assert s.collect_decisions() == []

    def test_an_undone_card_leaves_no_trace(self):
        s = play(manual(), 10, 9, 2, 5, Undo(), 6, SetTarget(Zone.DEALER), 10, StartNewRound())
        got = records(s, {Action.HIT: -0.1, Action.STAND: -0.3, Action.DOUBLE: -0.9})
        assert [r.cards for r in got] == [(10, 2), (10, 2, 6)]

    def test_records_do_not_know_who_won(self):
        s = play(manual(), 10, 9, 2, 5, StartNewRound())
        fields = set(records(s, self.HIT_IS_BEST)[0].__dataclass_fields__)
        assert not fields & {"won", "win", "result", "outcome", "payout", "profit"}
