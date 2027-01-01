import random
from dataclasses import replace
from typing import ClassVar

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from blackjack_coach.app.money import Played
from blackjack_coach.app.session import GameSession, price_decisions
from blackjack_coach.interfaces import (
    LABEL_TO_VALUE,
    Action,
    AddCard,
    Advice,
    AnswerRound,
    AnswerSameCard,
    AnswerShuffle,
    CardQuestion,
    CardRelabelled,
    CardRetracted,
    CardSeen,
    CorrectCard,
    CountCard,
    DealerOdds,
    HandsCleared,
    HandsLayout,
    NewRound,
    NextHand,
    PickHand,
    ReportAction,
    RoundGoesOn,
    RoundQuestion,
    Rules,
    SameCardQuestion,
    SayMove,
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


#: How a window goes away that had covered the table: all cards are there again in one picture, or they come to light
#: one after the other, so that the screen counts them a second time before it knows better.
AT_ONCE, BIT_BY_BIT = "at once", "bit by bit"


def a_window_passes(*cards, way=AT_ONCE, second=100, meanwhile=()):
    """What the screen reports when a window covers the table until the round seems to be over, and then goes away. These
    ``cards`` lie there. If each is counted a second time, then under its number plus ``second``. ``meanwhile``: what
    happens while all is covered.
    """
    numbers = tuple(card.card_id for card in cards)
    twice = tuple((i + second, i) for i in numbers) if way == BIT_BY_BIT else ()
    again = [
        replace(c, card_id=i, t=60.0 + i, joins=None if c.joins is None else c.joins + second)
        for (i, _), c in zip(twice, cards, strict=False)
    ]
    taken_back = (CardRetracted(i) for i, _ in twice)
    return [NewRound(50.0), *meanwhile, *again, RoundGoesOn(numbers, twice), *taken_back]


def over_and_back(session, *cards, **kw):
    return play(session, *a_window_passes(*cards, **kw))


def cards_of(session):
    return [tuple(c.label for c in h.cards) for h in session.hand_views(lambda q: None)]


def round_questions(session):
    return [q for q in session.questions() if isinstance(q, RoundQuestion)]


def known(s):
    """What the session knows. Two that have been through the same must agree in all of this."""
    rounds = [(r.hands, r.dealer, r.open) for r in s.my_rounds()]
    views = cards_of(s), labels(s.dealer_cards), labels(s.other_cards), s.queries(), s.past_rounds(), rounds
    return *views, s.unseen, s.shoe, s.round, s.questions(), s.cards_on_table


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

    def test_what_the_dealers_check_says_counts_only_while_i_can_act(self):
        s = manual()
        known = []
        for card in (10, 1, 6, 5):  # me, the dealer, me, me
            play(s, card)
            known.append(s.checked_upcard)
        play(s, SetTarget(Zone.DEALER), 9)
        assert [*known, s.checked_upcard] == [None, None, 1, 1, None]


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

    def test_split_hands_stay_apart_when_a_card_of_the_pair_is_read_again(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1,), (3,))))
        play(s, CardRelabelled(1, "4"), seen(4, "K", joins=3), HandsLayout(((1,), (3, 4))))
        assert cards_of(s) == [("4",), ("8", "K")]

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


class TestLastWord:
    """A card can be read twice, and the user can name it. Who is right?"""

    def test_the_tracker_may_correct_itself(self):
        s = play(screen(), seen(1, "8"), CardRelabelled(1, "3"))
        assert cards_of(s) == [("3",)]
        assert s.unseen == remove_cards(EIGHT, (3,))

    def test_the_users_answer_beats_a_later_reading(self):
        s = play(screen(), seen(1, "8", needs_confirmation=True), CorrectCard(1, "3"), CardRelabelled(1, "8"))
        assert cards_of(s) == [("3",)]
        play(s, Undo(), Undo())  # the reading, then the answer
        assert cards_of(s) == [("8",)]
        assert len(s.questions()) == 1

    def test_not_a_card_stays_not_a_card(self):
        s = play(screen(), seen(1, "8"), CorrectCard(1, None), CardRelabelled(1, "7"))
        assert s.unseen == EIGHT

    def test_a_card_that_was_taken_back_does_not_count(self):
        s = play(screen(), seen(1, "8"), CorrectCard(1, "3"), CardRetracted(1), seen(2, "3"))
        assert s.unseen == remove_cards(EIGHT, (3,))

    def test_a_correction_also_corrects_the_decision_made_before_it(self):
        s = play(
            screen(),
            seen(1, "10"),
            seen(2, "9", Zone.DEALER),
            seen(3, "8", joins=1),
            seen(4, "2", joins=3),
            CorrectCard(3, "3"),
            NewRound(5.0),
        )
        hit, stand = (d for _, d in s.collect_decisions())
        assert (hit.query.cards, hit.chosen) == ((10, 3), Action.HIT)
        assert hit.query.unseen == remove_cards(EIGHT, (10, 9, 3))
        assert (stand.query.cards, stand.chosen) == ((10, 3, 2), Action.STAND)


class TestMissedShuffle:
    def test_asks_when_a_card_cannot_exist(self):
        s = play(manual(Rules(decks=1, penetration=1.0)), SetTarget(Zone.OTHER), 5, 5, 5, 5)
        assert s.questions() == ()
        play(s, 5)
        assert isinstance(s.questions()[0], ShuffleQuestion)
        assert "5 5s" in s.questions()[0].reason
        assert s.unseen[4] == 0  # never negative

    def test_a_correction_can_settle_it(self):
        s = play(screen(Rules(decks=1, penetration=1.0)), *(seen(n, "5", Zone.OTHER) for n in range(1, 6)))
        assert isinstance(s.questions()[0], ShuffleQuestion)
        play(s, CorrectCard(5, "6"))
        assert s.questions() == ()

    def test_yes_keeps_only_the_cards_on_the_table(self):
        s = play(
            manual(Rules(decks=1, penetration=1.0)), SetTarget(Zone.OTHER), 5, 5, 5, 5, StartNewRound(), 5
        )
        play(s, AnswerShuffle(True))
        assert s.unseen == remove_cards(full_shoe(1), (5,))
        assert s.questions() == ()

    def test_yes_is_about_the_round_in_which_the_question_came_up(self):
        """I answer when that round is over, or later still. All its cards came out of the new shoe."""
        one = Rules(decks=1, penetration=1.0)
        s = play(manual(one), SetTarget(Zone.OTHER), 5, 5, 5, 5, StartNewRound(), SetTarget(Zone.OTHER), 2)
        play(s, 5, 10, StartNewRound())
        question = s.questions()
        later = play(
            manual(one), SetTarget(Zone.OTHER), 5, 5, 5, 5, StartNewRound(), SetTarget(Zone.OTHER), 2
        )
        play(later, 5, 10, StartNewRound(), 9, 9, 9)
        assert later.questions() == question
        play(s, AnswerShuffle(True))
        play(later, AnswerShuffle(True))
        assert s.unseen == remove_cards(full_shoe(1), (2, 5, 10))
        assert later.unseen == remove_cards(full_shoe(1), (2, 5, 10, 9, 9, 9))
        assert (s.shoe, s.round) == (later.shoe, later.round) == (2, 2)
        assert [labels(p.others) for p in later.past_rounds()] == [["2", "5", "10"]]
        play(s, Undo())
        assert (s.shoe, s.round, s.cards_seen, s.questions()) == (1, 3, 7, question)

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

    def test_one_undo_takes_back_a_shuffle_in_the_middle_of_a_round(self):
        s = play(manual(), 10, 6, 5, Shuffle(), Undo())
        assert s.unseen == remove_cards(EIGHT, (10, 6, 5))
        assert cards_of(s) == [("10", "5")] and s.round == 1

    @pytest.mark.parametrize("yes", [True, False])
    def test_undo_takes_back_the_answer_about_a_shuffle(self, yes):
        s = play(
            manual(Rules(decks=1, penetration=1.0)), SetTarget(Zone.OTHER), *(5,) * 4, StartNewRound(), 5
        )
        before, question = s.unseen, s.questions()
        play(s, AnswerShuffle(yes), 9, Undo(), Undo())
        assert s.unseen == before and s.shoe == 1
        assert s.questions() == question  # the other answer may be the right one
        play(s, AnswerShuffle(not yes))
        assert s.shoe == (1 if yes else 2) and s.questions() == ()

    def test_undo_of_a_card_does_not_drop_the_question_about_something_seen(self):
        s = play(screen(), seen(1, "8"), ShuffleSeen(2.0, needs_confirmation=True, reason="saw a banner"))
        play(s, seen(2, "9"), Undo())
        assert s.questions()[0].reason == "saw a banner"

    @pytest.mark.parametrize("seed", range(40))
    def test_one_undo_takes_back_one_thing(self, seed):
        def look(s):
            hands = [
                ([(c.card_id, c.label) for c in h.cards], h.status) for h in s.hand_views(lambda q: None)
            ]
            asked = [type(q) for q in s.questions()]
            return s.unseen, s.round, s.shoe, hands, s.dealer_cards, s.other_cards, s.active_hand, asked

        rnd = random.Random(2_900_700 + seed)
        s = manual(Rules(decks=1, max_split_hands=4))
        for _ in range(80):
            cards = [
                *s.dealer_cards,
                *s.other_cards,
                *(c for h in s.hand_views(lambda q: None) for c in h.cards),
            ]
            things = [AddCard(rnd.randint(1, 10))] * 12 + [StartNewRound(), Shuffle(), NextHand()]
            things += [ReportAction(rnd.choice(list(Action))), ReportAction(Action.SPLIT)]
            things += [CorrectCard(rnd.choice(cards).card_id, rnd.choice(("A", "7", None)))] if cards else []
            things += [AnswerShuffle(rnd.random() < 0.5)] * 9 if s.questions() else []
            thing, before, entries = rnd.choice(things), look(s), len(s._journal)
            play(s, thing)
            if len(s._journal) == entries:  # it changed nothing, or a shoe was forgotten
                continue
            play(s, Undo())
            assert look(s) == before, thing
            play(s, thing)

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

    def test_a_stand_is_judged_by_what_was_known_when_it_was_made(self):
        """Players after me draw before the dealer turns his card over. Only then is it clear that I stood."""
        s = play(screen(), seen(1, "10"), seen(2, "9", Zone.OTHER), seen(3, "6", Zone.DEALER), seen(4, "2"))
        play(s, seen(5, "3", Zone.OTHER, joins=2))  # still the first round of cards
        play(s, seen(6, "4", Zone.OTHER, joins=5), seen(7, "5", Zone.OTHER, joins=6))
        play(s, seen(8, "K", Zone.DEALER), NewRound(9.0))
        [stand] = records(s, {Action.STAND: 0.1})
        assert (stand.cards, stand.chosen) == ((10, 2), Action.STAND)
        assert stand.unseen == remove_cards(EIGHT, (10, 9, 6, 2, 3))

    def test_what_players_before_me_drew_was_known_to_me(self):
        s = play(screen(), seen(1, "9", Zone.OTHER), seen(2, "10"), seen(3, "6", Zone.DEALER))
        play(s, seen(4, "3", Zone.OTHER, joins=1), seen(5, "2"), seen(6, "4", Zone.OTHER, joins=4))
        play(s, seen(7, "K", Zone.DEALER), NewRound(8.0))
        [stand] = records(s, {Action.STAND: 0.1})
        assert stand.unseen == remove_cards(EIGHT, (9, 10, 6, 3, 2, 4))

    def test_a_card_that_was_first_taken_for_mine_keeps_its_place_in_the_dealing_order(self):
        """His cards are smaller than mine, which only shows once mine lies beside his. He still plays before me."""
        s = play(screen(), seen(1, "9"), seen(2, "10"), CardRetracted(1))
        play(s, replace(seen(3, "9", Zone.OTHER), t=1.0), seen(4, "6", Zone.DEALER))
        play(s, seen(5, "3", Zone.OTHER, joins=3), seen(6, "2"), seen(7, "4", Zone.OTHER, joins=5))
        play(s, seen(8, "K", Zone.DEALER), NewRound(9.0))
        [stand] = records(s, {Action.STAND: 0.1})
        assert (stand.cards, stand.unseen) == ((10, 2), remove_cards(EIGHT, (9, 10, 6, 3, 2, 4)))

    def test_cards_that_turn_up_with_the_one_i_drew_were_not_there_when_i_drew(self):
        """A table without animation shows my card and the next player's in one picture, in any order."""
        s = play(screen(), seen(1, "10"), seen(2, "6"), seen(3, "10", Zone.DEALER))
        play(s, CardSeen(4, "6", Zone.OTHER, 5.0), CardSeen(5, "J", Zone.PLAYER, 5.0, joins=2))
        play(s, seen(8, "K", Zone.DEALER), NewRound(9.0))
        [hit] = records(s, {Action.HIT: -0.5, Action.STAND: -0.4, Action.DOUBLE: -0.9})
        assert (hit.cards, hit.chosen, hit.unseen) == ((10, 6), Action.HIT, remove_cards(EIGHT, (10, 6, 10)))

    def test_what_i_hold_was_out_of_the_shoe_when_i_drew_even_if_it_is_all_seen_at_once(self):
        """Watching may begin in the middle of a round: every card turns up in the first picture."""
        s = play(screen(), CardSeen(1, "10", Zone.DEALER, 5.0), CardSeen(2, "5", Zone.PLAYER, 5.0))
        play(s, CardSeen(3, "4", Zone.PLAYER, 5.0, joins=2), CardSeen(4, "3", Zone.PLAYER, 5.0, joins=3))
        play(s, CardSeen(5, "K", Zone.DEALER, 9.0), NewRound(12.0))
        hit, _ = records(s, {Action.HIT: -0.4, Action.STAND: -0.5, Action.DOUBLE: -0.9})
        assert (hit.cards, hit.unseen) == ((5, 4), remove_cards(EIGHT, (10, 5, 4)))

    def test_the_card_i_drew_is_out_of_the_shoe_when_i_stand_on_it(self):
        s = play(screen(), seen(1, "10"), seen(2, "2"), seen(3, "10", Zone.DEALER))
        play(s, CardSeen(5, "3", Zone.PLAYER, 5.0, joins=2), CardSeen(4, "6", Zone.OTHER, 5.0))
        play(s, seen(8, "K", Zone.DEALER), NewRound(9.0))
        _, stand = records(s, {Action.HIT: -0.4, Action.STAND: -0.5, Action.DOUBLE: -0.9})
        assert (stand.cards, stand.unseen) == ((10, 2, 3), remove_cards(EIGHT, (10, 2, 10, 3)))

    def test_after_i_have_drawn_any_other_players_card_means_that_i_stood(self):
        s = play(manual(), 10, 6, 2, 5, SetTarget(Zone.OTHER), 7, 8, SetTarget(Zone.DEALER), 10)
        play(s, StartNewRound())
        got = records(s, {Action.HIT: -0.1, Action.STAND: -0.3, Action.DOUBLE: -0.9})
        assert [(r.cards, r.unseen) for r in got] == [
            ((10, 2), remove_cards(EIGHT, (10, 6, 2))),
            ((10, 2, 5), remove_cards(EIGHT, (10, 6, 2, 5))),
        ]

    def test_i_had_not_stood_after_all(self):
        s = play(manual(), 10, 6, 2, 2, SetTarget(Zone.OTHER), 7, SetTarget(Zone.PLAYER), 3)
        play(s, SetTarget(Zone.DEALER), 10, StartNewRound())
        got = records(s, {Action.HIT: -0.1, Action.STAND: -0.3, Action.DOUBLE: -0.9})
        assert [(r.cards, r.chosen, r.unseen) for r in got] == [
            ((10, 2), Action.HIT, remove_cards(EIGHT, (10, 6, 2))),
            ((10, 2, 2), Action.HIT, remove_cards(EIGHT, (10, 6, 2, 2, 7))),
            ((10, 2, 2, 3), Action.STAND, remove_cards(EIGHT, (10, 6, 2, 2, 7, 3))),
        ]

    @pytest.mark.parametrize("at_once", [True, False])
    def test_a_split_hand_is_judged_by_what_was_known_before_the_next_one_was_played(self, at_once):
        """Whether the second cards come together or one by one can only be told by the time between them."""
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1, 3),)))
        play(s, HandsLayout(((1,), (3,))), CardSeen(4, "K", Zone.PLAYER, 10.0, joins=1))
        play(s, CardSeen(5, "2", Zone.PLAYER, 10.4 if at_once else 12.0, joins=3))
        play(s, CardSeen(6, "9", Zone.PLAYER, 14.0, joins=5), seen(20, "9", Zone.DEALER), NewRound(21.0))
        got = records(s, {Action.SPLIT: 0.4, Action.STAND: 0.2, Action.HIT: 0.3})
        assert [(r.cards, r.chosen) for r in got] == [
            ((8, 8), Action.SPLIT),
            ((8, 10), Action.STAND),
            ((8, 2), Action.HIT),
            ((8, 2, 9), Action.STAND),
        ]
        known = (8, 6, 8, 10, 2) if at_once else (8, 6, 8, 10)
        assert got[1].unseen == remove_cards(EIGHT, known)

    @pytest.mark.parametrize("at_once", [True, False])
    def test_split_hands_that_are_played_from_the_right_are_judged_in_that_order(self, at_once):
        """The user's simulator plays the right hand first: it gets its second card while the left one waits."""
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1, 3),)))
        play(s, HandsLayout(((1,), (3,))), CardSeen(4, "K", Zone.PLAYER, 10.0, joins=3))
        assert s.active_hand == 1
        play(s, CardSeen(5, "2", Zone.PLAYER, 10.4 if at_once else 12.0, joins=1))
        assert s.active_hand == (1 if at_once else 0)  # dealt at once, neither has been played yet
        play(s, CardSeen(6, "9", Zone.PLAYER, 14.0, joins=5), seen(20, "9", Zone.DEALER), NewRound(21.0))
        got = records(s, {Action.SPLIT: 0.4, Action.STAND: 0.2, Action.HIT: 0.3})
        assert [(r.hand, r.cards, r.chosen) for r in got] == [
            (0, (8, 8), Action.SPLIT),
            (0, (8, 2), Action.HIT),
            (0, (8, 2, 9), Action.STAND),
            (1, (8, 10), Action.STAND),
        ]
        known = (8, 6, 8, 10, 2) if at_once else (8, 6, 8, 10)
        assert got[3].unseen == remove_cards(EIGHT, known)

    def test_once_the_right_hand_was_played_first_it_comes_first_after_the_next_split(self):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT))
        assert s.active_hand == 0
        play(s, NextHand(), 10, ReportAction(Action.STAND))
        assert s.active_hand == 0
        play(
            s, 3, ReportAction(Action.STAND), SetTarget(Zone.DEALER), 10, 3, StartNewRound(), SetTarget(None)
        )
        play(s, 8, 6, 8, ReportAction(Action.SPLIT))
        assert s.active_hand == 1
        play(s, 10, ReportAction(Action.STAND))
        assert s.active_hand == 0

    @pytest.mark.parametrize("then", [(StartNewRound(), Shuffle()), (Shuffle(),)])
    def test_the_order_of_play_is_remembered_after_a_shuffle(self, then):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT), NextHand(), 3)
        play(s, SetTarget(None), *then, 8, 6, 8, ReportAction(Action.SPLIT))
        assert s.active_hand == 1

    def test_the_order_of_play_stays_when_a_later_shoe_is_undone(self):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT), NextHand(), 3, StartNewRound(), Shuffle())
        play(s, 10, Undo(), Undo(), Shuffle(), 8, 6, 8, ReportAction(Action.SPLIT))
        assert s.active_hand == 1

    def test_the_order_of_play_is_still_known_when_the_shoe_it_was_seen_in_is_forgotten(self):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT), NextHand(), 3, StartNewRound(), Shuffle())
        play(s, 10, Shuffle(), 10, Shuffle())  # now only the last two shoes can be undone
        play(s, Undo(), Undo(), Undo(), Undo(), 8, 6, 8, ReportAction(Action.SPLIT))
        assert s.active_hand == 1

    def test_hands_on_the_screen_that_wait_for_their_card_are_advised_in_the_order_of_play(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1, 3),)))
        play(s, HandsLayout(((1,), (3,))), seen(4, "A", joins=3))  # 19, nothing left to do there
        assert s.active_hand == 1
        play(s, seen(5, "K", joins=1))
        assert s.active_hand == 0 and list(s.queries()) == [0, 1]

    def dealt_at_once(self, *cards):
        """8 and 8 against a 6 are split, and each hand gets its second card before the first one is played."""
        s = play(
            screen(Rules(double_after_split=True)), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8")
        )
        play(s, HandsLayout(((1,), (3,))))
        for number, (label, joins) in enumerate(cards, start=4):
            play(s, CardSeen(number, label, Zone.PLAYER, 9.6 + 0.1 * number, joins=joins))
        return s

    def test_of_two_hands_that_are_filled_at_once_the_first_one_is_played_now(self):
        s = self.dealt_at_once(("3", 1), ("K", 3))
        assert s.active_hand == 0
        assert self.dealt_at_once(("K", 3), ("3", 1)).active_hand == 1
        play(s, HandsLayout(((1, 4), (3, 5))))  # the screen may say so once more
        assert s.active_hand == 0

    @pytest.mark.parametrize(
        "ends",
        [
            seen(11, "K", joins=1),  # 21
            seen(11, "9", joins=1, turned=True),  # doubled
            ReportAction(Action.STAND),
        ],
    )
    def test_and_then_the_other_one(self, ends):
        s = play(self.dealt_at_once(("3", 1), ("K", 3)), ends)
        assert s.active_hand == 1 and list(s.queries()) == [1]

    def test_and_then_the_other_one_after_a_bust(self):
        s = play(self.dealt_at_once(("K", 1), ("K", 3)), seen(11, "9", joins=1))
        assert s.active_hand == 1

    def test_a_hand_that_has_no_second_card_yet_has_to_wait(self):
        s = play(self.dealt_at_once(("K", 1)), seen(11, "9", joins=1))
        assert s.active_hand == 0 and s.hand_views(lambda q: None)[0].status == "bust"
        play(s, seen(12, "K", joins=3))
        assert s.active_hand == 1

    def test_a_hand_that_i_have_stood_on_does_not_come_back(self):
        """Nothing on the table shows a stand, but the other hand has got cards since."""
        s = play(self.dealt_at_once(("3", 1)), seen(11, "2", joins=1), seen(15, "K", joins=3))
        play(s, seen(18, "9", joins=3))  # a bust
        assert s.active_hand == 1

    def test_a_card_that_i_add_to_a_hand_is_not_dealt_at_once_with_another(self):
        s = play(self.dealt_at_once(("3", 1)), seen(11, "9", joins=1), AddCard(10, Zone.PLAYER, 1))
        assert s.active_hand == 1

    def test_two_fresh_split_hands_are_advised_from_the_one_that_is_played_first(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"))
        play(s, HandsLayout(((1, 3),)), HandsLayout(((1,), (3,))))
        assert s.active_hand == 0
        play(s, seen(4, "K", joins=3), seen(5, "2", joins=1), seen(6, "9", Zone.DEALER), NewRound(7.0))
        play(s, seen(8, "8"), seen(9, "6", Zone.DEALER), seen(10, "8"))
        play(s, HandsLayout(((8, 10),)), HandsLayout(((8,), (10,))))
        assert s.active_hand == 1

    def test_next_hand_goes_through_the_hands_in_the_order_of_play(self):
        s = play(manual(Rules(max_split_hands=4)), 8, 6, 8, ReportAction(Action.SPLIT), NextHand(), 8)
        assert s.active_hand == 1
        play(s, ReportAction(Action.SPLIT))
        assert (cards_of(s), s.active_hand) == ([("8",), ("8",), ("8",)], 2)
        play(s, NextHand())
        assert s.active_hand == 1

    def test_i_can_pick_the_split_hand_that_i_want_to_see(self):
        s = self.dealt_at_once(("3", 1), ("K", 3))
        assert play(s, PickHand(1)).active_hand == 1
        assert play(s, PickHand(0)).active_hand == 0
        assert play(s, PickHand(2)).active_hand == 0  # there is none
        assert play(s, PickHand(1), seen(11, "4", joins=1)).active_hand == 0  # this is where the game goes on

    def test_a_hand_that_is_over_cannot_be_picked(self):
        """The next card that I type goes to the hand that is being played."""
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT), 10, ReportAction(Action.STAND), 5)
        assert play(s, PickHand(0)).active_hand == 1
        play(s, 3)
        assert cards_of(s) == [("8", "10"), ("8", "5", "3")]
        play(s, ReportAction(Action.STAND), PickHand(1), 10)
        assert labels(s.dealer_cards) == ["6", "10"]

    def test_a_typed_card_of_another_player_comes_after_what_is_on_the_screen(self):
        s = play(screen(), seen(1, "10"), seen(2, "6", Zone.DEALER), seen(3, "2"), seen(4, "3"))
        play(s, SetTarget(Zone.OTHER), 4, SetTarget(None), seen(9, "K", Zone.DEALER), NewRound(10.0))
        stand = records(s, {Action.HIT: 0.1, Action.STAND: 0.2})[-1]
        assert (stand.cards, stand.unseen) == ((10, 2, 3), remove_cards(EIGHT, (10, 6, 2, 3)))

    def test_a_card_that_lies_on_its_side_was_a_double(self):
        s = play(screen(), seen(1, "5"), seen(2, "10", Zone.DEALER), seen(3, "6"), seen(4, "3", turned=True))
        assert s.hand_views(lambda q: None)[0].status == "done"
        play(s, seen(5, "9", Zone.DEALER), NewRound(6.0))
        [double] = records(s, {Action.DOUBLE: 0.5, Action.HIT: 0.2, Action.STAND: -0.5})
        assert (double.cards, double.chosen, double.chosen_from) == ((5, 6), Action.DOUBLE, "inferred")

    def test_the_card_of_a_split_ace_that_lies_on_its_side_is_no_double(self):
        s = play(screen(), seen(1, "A"), seen(2, "6", Zone.DEALER), seen(3, "A"), HandsLayout(((1, 3),)))
        play(s, HandsLayout(((1,), (3,))), seen(4, "5", joins=3, turned=True))
        play(s, seen(5, "7", joins=1, turned=True), seen(6, "K", Zone.DEALER), NewRound(7.0))
        got = records(s, {Action.SPLIT: 0.5})
        assert [(r.cards, r.chosen) for r in got] == [((1, 1), Action.SPLIT)]

    def test_no_decision_when_the_dealer_had_blackjack(self):
        s = play(manual(), 10, 10, 6, SetTarget(Zone.DEALER), 1, StartNewRound())
        assert records(s, self.HIT_IS_BEST) == []

    def test_but_what_there_was_to_decide_is_told(self):
        """In "Test me" I may have said what I would do."""
        s = play(manual(), 10, 1, 6, SetTarget(Zone.DEALER), 10, StartNewRound())
        ((_, cut_short),) = s.collect_decisions()
        assert cut_short.query.cards == (10, 6) and cut_short.query.dealer_up == 1
        assert cut_short.chosen is None and not cut_short.made and len(cut_short.numbers) == 2

    def test_unless_there_was_nothing_to_decide(self):
        s = play(manual(), 10, 1, 1, SetTarget(Zone.DEALER), 10, StartNewRound())  # I have a blackjack, too
        assert s.collect_decisions() == []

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

    def test_insurance_that_is_said_twice_is_taken_once(self):
        twice = (ReportAction(Action.INSURANCE), ReportAction(Action.INSURANCE))
        s = play(manual(), 10, 1, 6, *twice, 4, StartNewRound())
        got = records(s, {**self.HIT_IS_BEST, Action.INSURANCE: -0.08})
        assert [r.chosen for r in got] == [Action.INSURANCE, Action.HIT, Action.STAND]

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

    def test_a_shuffle_in_the_middle_of_a_round_loses_no_decision(self):
        s = play(manual(), 10, 10, 6, ReportAction(Action.HIT), 5, 10, Shuffle())
        assert [d.chosen for _, d in s.collect_decisions()] == [Action.HIT]
        assert s.collect_decisions() == []

    def test_a_confirmed_missed_shuffle_loses_no_decision(self):
        s = play(manual(), 10, 10, 6, 5, 10, StartNewRound(), 9, 10, 9)
        play(s, ShuffleSeen(1.0, needs_confirmation=True), AnswerShuffle(True))
        assert [d.chosen for _, d in s.collect_decisions()] == [Action.HIT]

    def test_a_round_that_turns_out_to_be_of_the_next_shoe_is_written_down_once(self):
        s = play(manual(Rules(decks=1, penetration=1.0)), SetTarget(Zone.OTHER), 5, 5, 5, 5, StartNewRound())
        play(s, 10, 5, 6, 4, StartNewRound())
        log = {}

        def write():
            for shoe, draft in s.collect_decisions():
                log.setdefault((shoe, draft.round), []).append(draft.chosen)
            for shoe, number, drafts in s.take_rewrites():
                log[shoe, number] = [d.chosen for d in drafts]
            return {number: moves for number, moves in log.items() if moves}

        moves = [Action.HIT, Action.STAND]
        assert write() == {(1, 2): moves}
        play(s, AnswerShuffle(True))
        assert write() == {(2, 1): moves}
        play(s, Undo())
        assert write() == {(1, 2): moves}
        play(s, AnswerShuffle(True), 10, 5, 6, 4, StartNewRound())
        assert write() == {(2, 1): moves, (2, 2): moves}

    def test_rounds_that_were_taken_back_are_not_written_down(self):
        s = play(manual(), 10, 5, 6, 4, StartNewRound(), 9, 5, 6, 4, StartNewRound())
        assert [(shoe, d.round) for shoe, d in s.collect_decisions()] == [(1, 1)] * 2 + [(1, 2)] * 2
        play(s, *[Undo()] * 4)
        assert s.collect_decisions() == [] and s.take_rewrites() == []  # it is being put right
        play(s, Undo())
        assert s.collect_decisions() == [] and s.take_rewrites() == [(1, 2, ())]
        play(s, 9, 5, 6, StartNewRound())
        assert s.collect_decisions() == []
        ((shoe, number, drafts),) = s.take_rewrites()
        assert (shoe, number, [d.chosen for d in drafts]) == (1, 2, [Action.STAND])

    def test_a_round_with_an_open_question_waits_for_the_answer(self):
        s = play(
            screen(),
            seen(1, "10"),
            seen(2, "9", Zone.DEALER),
            seen(3, "8", joins=1, needs_confirmation=True),
            seen(4, "10", Zone.DEALER),
            NewRound(5.0),
        )
        assert s.collect_decisions() == []
        play(s, CorrectCard(3, "3"))
        assert [d.query.cards for _, d in s.collect_decisions()] == [(10, 3)]

    def test_a_question_nobody_answers_does_not_hold_the_log_up_for_ever(self):
        s = play(
            screen(),
            seen(1, "10"),
            seen(2, "9", Zone.DEALER),
            seen(3, "8", joins=1, needs_confirmation=True),
            NewRound(4.0),
            seen(5, "2"),
            NewRound(6.0),
        )
        assert [d.query.cards for _, d in s.collect_decisions()] == [(10, 8)]


class TestSwitchingModes:
    """Cards on the table must not count again because somebody else looks at them now."""

    SAME_TABLE = (seen(11, "K"), seen(12, "9", Zone.DEALER), seen(13, "6", joins=11))

    def test_watching_begins_on_an_empty_table(self):
        s = manual()
        s.set_manual(False)
        s.first_look([])
        play(s, seen(1, "5"))
        assert s.unseen == remove_cards(EIGHT, (5,))
        assert not s.manual

    def test_typed_cards_that_lie_on_the_table_count_once(self):
        s = play(manual(), 2, 3, StartNewRound(), 10, 9, 6)
        s.set_manual(False)
        s.first_look(self.SAME_TABLE)
        assert s.unseen == remove_cards(EIGHT, (2, 3, 10, 9, 6))
        assert cards_of(s) == [("K", "6")]
        assert s.round == 2
        # and the tracker's ids are in use now
        play(s, seen(14, "4", joins=13))
        assert cards_of(s) == [("K", "6", "4")]

    def test_cards_that_were_not_typed_are_added(self):
        s = play(manual(), 10, 9)
        s.set_manual(False)
        s.first_look([*self.SAME_TABLE, seen(14, "2", Zone.OTHER)])
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 2))
        assert s.round == 1

    def test_another_round_lies_on_the_table(self):
        s = play(manual(), 10, 5, 7)
        s.set_manual(False)
        s.first_look(self.SAME_TABLE)
        assert s.unseen == remove_cards(EIGHT, (10, 5, 7, 10, 9, 6))
        assert s.round == 2

    def test_the_same_values_in_other_places_are_the_same_cards(self):
        s = play(manual(), 9, 10, 6)  # typed in the wrong order: the nine is the dealer's
        s.set_manual(False)
        s.first_look(self.SAME_TABLE)
        assert s.unseen == remove_cards(EIGHT, (9, 10, 6))
        assert cards_of(s) == [("K", "6")]
        assert s.dealer_up == 9

    def split_fives(self):
        """Each hand has a five, and the left one has got another."""
        s = play(
            screen(Rules(double_after_split=True)), seen(1, "5"), seen(2, "2", Zone.DEALER), seen(3, "5")
        )
        return play(s, HandsLayout(((1,), (3,))), seen(4, "5", joins=1))

    def test_the_same_card_in_two_split_hands_stays_where_it_is(self):
        """The cards were dealt to and fro, but the first look goes from one hand to the next."""
        s = self.split_fives()
        s.first_look(
            [seen(11, "5"), seen(12, "2", Zone.DEALER), seen(13, "5", joins=11), seen(14, "5", joins=13)]
        )
        play(s, seen(15, "10", joins=13), seen(16, "6", joins=14))
        assert cards_of(s) == [("5", "5", "10"), ("5", "6")]

    def test_and_so_does_a_double_if_the_first_look_tells_the_hands_apart(self):
        """Then its cards may come in any order."""
        s = play(self.split_fives(), seen(5, "K", joins=4), seen(6, "5", joins=3))
        play(s, ReportAction(Action.DOUBLE), seen(7, "9", joins=6))
        look = [seen(n, label) for n, label in enumerate("555K59", start=11)]
        s.first_look([*look, seen(17, "2", Zone.DEALER), HandsLayout(((11, 13, 14), (12, 15, 16)))])
        assert s.my_rounds()[-1].hands == (
            Played((5, 5, 10), from_split=True),
            Played((5, 5, 9), doubled=True, from_split=True),
        )

    #: My 10 and 6, the dealer's 9, and another player who has gone bust with 9, 3 and Q.
    BUST = (
        seen(1, "10"),
        seen(2, "9", Zone.DEALER),
        seen(3, "6", joins=1),
        seen(4, "9", Zone.OTHER),
        seen(5, "3", Zone.OTHER, joins=4),
        seen(6, "Q", Zone.OTHER, joins=5),
    )

    def test_a_card_like_one_that_was_cleared_away_is_a_new_one(self):
        """The zoom was changed after another player's hand had been taken off the table."""
        s = play(screen(), *self.BUST, HandsCleared(((4, 5, 6),)))
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        assert s.round == 1 and s.questions() == ()
        play(s, seen(4, "3", joins=3), seen(5, "9", Zone.DEALER, joins=2))
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10, 3, 9))

    def test_also_after_another_look(self):
        s = play(screen(), *self.BUST, HandsCleared(((4, 5, 6),)))
        for _ in range(2):
            s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        play(s, seen(4, "3", joins=3))
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10, 3))

    def test_a_card_like_one_that_was_only_covered_is_that_one(self):
        """It was cleared away for a moment, as it seemed, but it was back before the first look."""
        s = play(screen(), *self.BUST, HandsCleared(((4, 5, 6),)), HandsCleared(()))
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        others = (
            seen(4, "9", Zone.OTHER),
            seen(5, "3", Zone.OTHER, joins=4),
            seen(6, "Q", Zone.OTHER, joins=5),
        )
        play(s, AnswerRound(True), *others)
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10))

    def test_a_hand_that_seemed_to_be_cleared_away_but_lies_there_is_not_counted_again(self):
        s = play(screen(), *self.BUST, HandsCleared(((4, 5, 6),)))
        s.first_look(self.BUST)
        assert s.round == 1 and s.questions() == ()
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10))

    def test_many_cards_that_were_cleared_away_are_no_sign_of_another_round(self):
        """Nobody has to be asked. Only my hand and the dealer's are left of the cards of five players."""
        others = [seen(10 + n, label, Zone.OTHER) for n, label in enumerate("48K37J5TQ".replace("T", "9"))]
        s = play(
            screen(), *self.BUST[:3], *others, HandsCleared((tuple(range(10, 15)), tuple(range(15, 19))))
        )
        before = s.unseen
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        assert s.round == 1 and s.questions() == () and s.unseen == before

    def test_the_answer_about_the_round_remembers_what_was_cleared_away(self):
        s = play(screen(), *self.BUST, HandsCleared(((4, 5, 6),)))
        s.first_look([seen(1, "10"), seen(2, "4", Zone.DEALER), seen(3, "2", joins=1)])
        (question,) = s.questions()
        assert isinstance(question, RoundQuestion) and "9, 3" not in question.reason
        play(s, AnswerRound(True), seen(4, "3", joins=3))
        assert s.round == 1 and s.unseen[2] == 8 * 4 - 2

    def test_what_is_cleared_away_during_the_first_look_counts_for_the_next_one(self):
        s = screen()
        s.first_look([*self.BUST, HandsCleared(((4, 5, 6),))])
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        play(s, seen(4, "3", joins=3))
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10, 3))

    def test_the_table_is_empty_so_the_round_is_over(self):
        s = play(manual(), 10, 9, 6)
        s.set_manual(False)
        s.first_look([])
        assert s.between_rounds
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6))

    def test_what_happens_within_the_first_look_is_understood(self):
        s = play(manual(), 10, 9, 6)
        s.set_manual(False)
        misread = seen(12, "Q", Zone.DEALER)
        s.first_look(
            [
                seen(11, "K"),
                misread,
                CardRelabelled(12, "9"),
                seen(13, "6", joins=11),
                seen(14, "2"),
                CardRetracted(14),
            ]
        )
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6))
        assert s.round == 1

    def test_the_round_ends_within_the_first_look(self):
        s = play(manual(), 10, 9, 6)
        s.set_manual(False)
        s.first_look([*self.SAME_TABLE, NewRound(1.0), seen(15, "3")])
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 3))
        assert s.round == 2

    def test_choosing_the_table_again_changes_nothing(self):
        s = play(
            screen(),
            seen(1, "4"),
            NewRound(2.0),
            seen(3, "K"),
            seen(4, "9", Zone.DEALER),
            seen(5, "6", joins=3),
        )
        s.first_look(self.SAME_TABLE)
        assert s.unseen == remove_cards(EIGHT, (4, 10, 9, 6))
        assert s.round == 2

    def test_typing_goes_on_where_watching_stopped(self):
        s = play(screen(), *self.SAME_TABLE)
        s.set_manual(True)
        play(s, 4)
        assert cards_of(s) == [("K", "6", "4")]
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 4))

    def test_undo_takes_back_cards_and_not_the_mode(self):
        s = play(screen(), *self.SAME_TABLE)
        s.set_manual(True)
        play(s, Undo())
        assert s.manual
        assert cards_of(s) == [("K",)]
        play(s, Undo(), Undo())
        assert not s.can_undo
        assert s.manual

    def test_a_split_made_by_hand_survives_the_switch(self):
        s = play(manual(), 8, 6, 8, ReportAction(Action.SPLIT), 3)
        assert cards_of(s) == [("8", "3"), ("8",)]
        s.set_manual(False)
        play(s, seen(20, "K", Zone.OTHER), Undo())  # replays the round
        assert cards_of(s) == [("8", "3"), ("8",)]


class TestLookingAgain:
    """What is known of the round and what the screen shows can differ, and still be the same cards."""

    TABLE = (seen(1, "8"), seen(2, "K", Zone.DEALER), seen(3, "5", joins=1))
    COUNTED = remove_cards(EIGHT, (8, 10, 5))

    def test_a_corrected_card_stays_corrected(self):
        s = play(screen(), *self.TABLE, CorrectCard(1, "3"))
        s.first_look(self.TABLE)  # it is misread again
        assert s.unseen == remove_cards(EIGHT, (3, 10, 5))
        assert cards_of(s) == [("3", "5")]
        assert s.questions() == ()

    @pytest.mark.parametrize("now", ["misread again", "read rightly"])
    @pytest.mark.parametrize("wrong", [1, 3])
    def test_so_does_one_beside_another_card_of_the_rank_that_it_was_read_as(self, wrong, now):
        """Two nines, one of which is a six. If only one of them is read as a nine now, that is the real one."""
        table = (seen(1, "9"), seen(2, "K", Zone.DEALER), seen(3, "9", joins=1))
        s = play(screen(), *table, CorrectCard(wrong, "6"))
        before = cards_of(s)
        if now == "read rightly":
            table = tuple(replace(c, label="6") if c.card_id == wrong else c for c in table)
        s.first_look(table)
        assert s.unseen == remove_cards(EIGHT, (9, 10, 6))
        assert cards_of(s) == before
        assert s.questions() == ()

    def test_what_is_no_card_stays_none(self):
        s = play(screen(), *self.TABLE, seen(4, "7", joins=3), CorrectCard(4, None))
        s.first_look([*self.TABLE, seen(4, "7", joins=3)])
        assert s.unseen == self.COUNTED
        assert cards_of(s) == [("8", "5")]

    def test_a_card_that_is_covered_at_first_counts_once(self):
        s = play(screen(), *self.TABLE)
        s.first_look(self.TABLE[:2])
        assert s.unseen == self.COUNTED
        play(s, seen(3, "5", joins=1), HandsLayout(((1, 3),)))  # the pointer has moved on
        assert s.unseen == self.COUNTED
        assert cards_of(s) == [("8", "5")]
        play(s, seen(4, "5", joins=3))  # and this is another five
        assert s.unseen == remove_cards(EIGHT, (8, 10, 5, 5))

    def test_a_hole_card_is_none_of_a_hand_that_has_gone(self):
        """Another player was bust. The hand was taken away while the table changed its size, so nobody saw it go."""
        bust = (
            seen(4, "9", Zone.OTHER),
            seen(5, "7", Zone.OTHER, joins=4),
            seen(6, "Q", Zone.OTHER, joins=5),
        )
        s = play(screen(), *bust, *self.TABLE)
        s.first_look(self.TABLE)
        play(s, AnswerRound(True), seen(7, "9", Zone.DEALER))
        assert s.unseen == remove_cards(self.COUNTED, (9, 7, 10, 9))
        assert labels(s.dealer_cards) == ["K", "9"]

    def test_a_covered_card_is_found_elsewhere_if_the_others_are_too(self):
        """The parts of the table were chosen anew, because mine was too small."""
        others = [replace(e, zone=Zone.OTHER) if e.zone is Zone.PLAYER else e for e in self.TABLE]
        s = play(screen(), *others)
        s.first_look(self.TABLE[:2])
        play(s, self.TABLE[2])
        assert s.unseen == self.COUNTED
        assert cards_of(s) == [("8", "5")] and s.other_cards == ()

    def test_a_mistyped_card_is_put_right(self):
        s = play(manual(), 8, 10, 6)
        s.set_manual(False)
        s.first_look(self.TABLE)
        assert s.unseen == self.COUNTED
        assert cards_of(s) == [("8", "5")]

    def test_the_round_was_not_over_yet(self):
        s = play(manual(), 8, 10, 5, StartNewRound())
        s.set_manual(False)
        s.first_look(self.TABLE)
        assert s.unseen == self.COUNTED
        assert s.round == 1 and cards_of(s) == [("8", "5")]
        play(s, NewRound(9.0), seen(7, "2"))
        assert s.round == 2 and s.unseen == remove_cards(EIGHT, (8, 10, 5, 2))

    def test_cards_from_before_a_shuffle_do_not_count_in_the_new_shoe(self):
        s = play(manual(), 8, 10, 5, Shuffle())
        s.set_manual(False)
        s.first_look(self.TABLE)  # not cleared yet
        assert s.unseen == EIGHT and s.shoe == 2
        play(s, NewRound(9.0), seen(7, "2"))
        assert s.unseen == remove_cards(EIGHT, (2,))
        play(s, Undo(), Undo())
        assert s.shoe == 1 and s.unseen == self.COUNTED

    def test_my_cards_were_taken_for_those_of_others(self):
        others = [replace(e, zone=Zone.OTHER) if e.zone is Zone.PLAYER else e for e in self.TABLE]
        s = play(screen(), *others)
        s.first_look(self.TABLE)
        assert s.unseen == self.COUNTED
        assert cards_of(s) == [("8", "5")] and s.other_cards == ()

    def test_another_watch_uses_the_same_numbers_for_other_cards(self):
        s = play(screen(), *self.TABLE, CorrectCard(1, "3"), NewRound(5.0))
        s.first_look([])
        play(s, seen(1, "K"), seen(2, "9", Zone.DEALER), seen(3, "4", joins=1), HandsLayout(((1, 3),)))
        assert cards_of(s) == [("K", "4")]
        assert s.unseen == remove_cards(EIGHT, (3, 10, 5, 10, 9, 4))
        play(s, CardRelabelled(3, "6"))
        assert cards_of(s) == [("K", "6")]

    def test_decisions_of_the_round_are_kept(self):
        s = play(screen(), *self.TABLE, seen(4, "2", joins=3))
        s.first_look([*self.TABLE, seen(4, "2", joins=3)])
        play(s, seen(5, "7", Zone.DEALER), NewRound(9.0))
        assert [(d.query.cards, d.chosen) for _, d in s.collect_decisions()] == [
            ((8, 5), Action.HIT),
            ((8, 5, 2), Action.STAND),
        ]

    @pytest.mark.parametrize("right", ["5", "6"])
    def test_a_card_that_is_read_differently_now_is_asked_about_and_counts_once(self, right):
        s = play(screen(), *self.TABLE)
        s.first_look([*self.TABLE[:2], seen(3, "6", joins=1)])
        assert s.unseen == remove_cards(EIGHT, (8, 10, 6))
        (question,) = s.questions()
        assert isinstance(question, CardQuestion)
        assert [label for label, _ in question.candidates] == ["6", "5"]
        play(s, CorrectCard(question.card_id, right))
        assert s.unseen == remove_cards(EIGHT, (8, 10, int(right)))
        assert s.questions() == ()

    def test_what_the_user_has_said_outweighs_every_reading(self):
        s = play(screen(), *self.TABLE, CorrectCard(3, "6"))
        s.first_look([*self.TABLE[:2], seen(3, "9", joins=1)])
        assert s.unseen == remove_cards(EIGHT, (8, 10, 6))
        assert s.questions() == ()

    def test_the_cards_were_out_of_sight_for_a_moment(self):
        """Nothing is there at first, for example because the window opens slowly, and then the same cards."""
        s = play(screen(), *self.TABLE)
        s.first_look([])
        s.first_look(self.TABLE)
        assert s.unseen == self.COUNTED
        assert s.round == 1 and cards_of(s) == [("8", "5")]

    def test_other_cards_after_an_empty_table_are_a_new_round(self):
        s = play(screen(), *self.TABLE)
        s.first_look([])
        s.first_look([seen(1, "2"), seen(2, "9", Zone.DEALER), seen(3, "4", joins=1)])
        assert s.unseen == remove_cards(EIGHT, (8, 10, 5, 2, 9, 4))
        assert s.round == 2 and s.questions() == ()

    def test_a_card_that_was_certain_is_not_asked_about(self):
        s = play(screen(), *self.TABLE)
        s.first_look([replace(self.TABLE[0], needs_confirmation=True), *self.TABLE[1:]])
        assert s.questions() == ()


class TestIsItTheSameRound:
    """If that is not clear, the user is asked, and the likelier answer counts until then."""

    def unclear(self):
        s = play(manual(), 7, 7, StartNewRound(), 10, 9, 4)
        s.set_manual(False)
        s.first_look([seen(1, "K"), seen(2, "5", Zone.DEALER), seen(3, "4", joins=1)])
        assert isinstance(s.questions()[0], RoundQuestion)
        return s

    ONCE, TWICE = remove_cards(EIGHT, (7, 7, 10, 5, 4)), remove_cards(EIGHT, (7, 7, 10, 9, 4, 10, 5, 4))

    def test_the_question_names_the_cards(self):
        reason = self.unclear().questions()[0].reason
        assert "10 4 against 9" in reason and "K 4 against 5" in reason

    @pytest.mark.parametrize("same", [True, False])
    def test_the_answer_decides(self, same):
        s = play(self.unclear(), AnswerRound(same))
        assert s.questions() == ()
        assert s.unseen == (self.ONCE if same else self.TWICE)
        assert s.round == (2 if same else 3)
        assert cards_of(s) == [("K", "4")]

    @pytest.mark.parametrize("end", [StartNewRound(), Shuffle(), NewRound(5.0)])
    @pytest.mark.parametrize("same", [True, False])
    def test_undo_brings_the_question_back(self, end, same):
        s = play(self.unclear(), end)
        assert s.questions() == ()
        play(s, Undo())
        assert isinstance(s.questions()[0], RoundQuestion)
        play(s, AnswerRound(same))
        assert s.unseen == (self.ONCE if same else self.TWICE)

    @pytest.mark.parametrize("same", [True, False])
    def test_what_happened_before_the_answer_is_kept(self, same):
        s = play(self.unclear(), seen(4, "2", joins=3), 3, Undo(), 8, CardRelabelled(4, "A"))
        typed = s.hand_views(lambda q: None)[0].cards[-1]
        play(s, CorrectCard(typed.card_id, "9"), AnswerRound(same))
        assert cards_of(s) == [("K", "4", "A", "9")]
        assert s.unseen == remove_cards(self.ONCE if same else self.TWICE, (1, 9))

    @pytest.mark.parametrize("same", [True, False])
    def test_undo_takes_the_answer_back(self, same):
        s = self.unclear()
        before, question = s.unseen, s.questions()
        play(s, AnswerRound(same), seen(4, "2", joins=3), Undo(), Undo())
        assert s.unseen == before and s.questions() == question
        play(s, AnswerRound(not same))
        assert s.unseen == (self.TWICE if same else self.ONCE)

    def test_the_question_goes_with_the_round(self):
        s = play(self.unclear(), NewRound(9.0))
        assert s.questions() == ()
        play(s, AnswerRound(True), AnswerRound(False))  # too late
        assert s.between_rounds

    def test_decisions_wait_for_the_answer(self):
        s = self.unclear()
        assert s.collect_decisions() == []
        play(s, AnswerRound(False))
        assert [d.query.cards for _, d in s.collect_decisions()] == [(10, 4)]

    def test_the_mode_can_be_changed_before_the_answer(self):
        s = self.unclear()
        s.set_manual(True)
        play(s, 2, AnswerRound(True))
        assert s.manual and cards_of(s) == [("K", "4", "2")]
        play(s, AnswerRound(False), Undo(), Undo())
        assert s.manual and cards_of(s) == [("K", "4")]


@pytest.mark.parametrize("guess", [True, False])
class TestIsItTheSameRoundAndAWindow:
    """A window covers the table while the user is asked. The question goes with the cards and comes back with them."""

    BEFORE = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1), seen(4, "8", Zone.DEALER))
    #: What lies there when the table is chosen again, by whether it is taken to be the same round.
    NOW: ClassVar = {True: (*BEFORE[:2], seen(3, "5", joins=1)), False: BEFORE[:3]}

    def asked(self, guess):
        s = play(screen(), *self.BEFORE, *(() if guess else (NewRound(5.0),)))
        s.first_look(self.NOW[guess])
        assert round_questions(s) and s.cards_seen == (4 if guess else 7)
        return s

    @pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
    def test_it_is_asked_again(self, guess, way):
        free, covered = self.asked(guess), self.asked(guess)
        over_and_back(covered, *self.NOW[guess], way=way)
        assert covered.questions() == free.questions()
        for answer in (AnswerRound(True), Undo(), AnswerRound(False)):
            play(free, answer), play(covered, answer)
            assert known(covered) == known(free)
        for s in (free, covered):
            play(s, seen(200, "2", joins=3), NewRound(300.0))
        assert known(covered) == known(free) and covered.collect_decisions() == free.collect_decisions()

    @pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
    def test_also_after_a_second_window(self, guess, way):
        s = self.asked(guess)
        questions = s.questions()
        for second in (100, 200):
            over_and_back(s, *self.NOW[guess], way=way, second=second)
        assert s.questions() == questions
        play(s, AnswerRound(not guess))
        assert s.cards_seen == (7 if guess else 4)

    @pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
    @pytest.mark.parametrize("same", [True, False])
    def test_what_i_enter_under_the_window_is_kept(self, guess, same, way):
        s = over_and_back(self.asked(guess), *self.NOW[guess], way=way, meanwhile=(4, Undo(), 3))
        before = s.cards_seen
        play(s, CorrectCard(s.typed_cards[-1].card_id, "2"), AnswerRound(same))
        assert [hand[-1] for hand in cards_of(s)] == ["2"] and len(cards_of(s)[0]) == 3
        assert s.cards_seen == before + 3 * (guess - same)

    def test_it_does_not_come_back_with_a_round_that_i_have_ended(self, guess):
        s = play(self.asked(guess), NewRound(50.0), 3, StartNewRound(), RoundGoesOn((1, 2, 3)))
        assert not round_questions(s) and not s.cards_on_table
        play(s, Undo())
        assert round_questions(s) and len(cards_of(s)[0]) == 3
        play(s, AnswerRound(not guess))
        assert s.cards_seen == (8 if guess else 5)

    def test_nor_with_the_next_one(self, guess):
        s = play(self.asked(guess), NewRound(50.0), seen(4, "2"), NewRound(60.0), seen(5, "3"))
        play(s, NewRound(70.0), RoundGoesOn((5,)))
        assert cards_of(s) == [("3",)] and not round_questions(s)


def test_what_i_take_back_before_the_answer_stays_so():
    """Also if it was there already when the table was chosen."""
    one, two, three, four = TestIsItTheSameRoundAndAWindow.BEFORE
    s = play(screen(), one, two, three, four)
    s.first_look([one, two, seen(3, "5", joins=1), NewRound(9.0), seen(4, "2")])
    assert not round_questions(s) and cards_of(s) == [("2",)]
    play(s, Undo(), Undo())
    assert round_questions(s) and cards_of(s) == [("10", "5")]
    play(s, AnswerRound(False))
    assert cards_of(s) == [("10", "5")] and s.cards_seen == 7


class TestAnyTable:
    """The count is right whatever is typed, misread, covered or looked at again, if the user answers truly."""

    LABELS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")

    @pytest.mark.parametrize("seed", range(60))
    def test_every_card_counts_once(self, seed):
        rnd = random.Random(2_900_600 + seed)
        s = screen(Rules(decks=8, penetration=1.0))
        dealt, table, numbers, covered = [], [], {}, set()  # table: (label, zone, misread as)
        number = 0

        def report(n):
            nonlocal number
            number += 1
            numbers[n] = number
            _, zone, looks_like = table[n]
            joins = next((numbers[k] for k in range(n) if table[k][1] is zone and k in numbers), None)
            return CardSeen(number, looks_like, zone, float(len(dealt)), joins=joins)

        def correct_what_is_wrong():
            views = [
                *s.dealer_cards,
                *s.other_cards,
                *(c for h in s.hand_views(lambda q: None) for c in h.cards),
            ]
            for view in views:
                n = next((n for n, i in numbers.items() if i + s._first_id == view.card_id), None)
                if n is not None and view.label != table[n][0]:
                    s.handle(CorrectCard(view.card_id, table[n][0]))

        for _ in range(12):
            table.clear(), numbers.clear(), covered.clear()
            for zone in (
                Zone.PLAYER,
                Zone.DEALER,
                Zone.PLAYER,
                Zone.OTHER,
                *[Zone.PLAYER] * rnd.randint(0, 3),
            ):
                label = rnd.choice(self.LABELS)
                misread = rnd.random() < 0.1
                table.append((label, zone, rnd.choice(self.LABELS) if misread else label))
                dealt.append(LABEL_TO_VALUE[label])
                s.handle(report(len(table) - 1))
                correct_what_is_wrong()
                if (
                    len(table) >= 3 and rnd.random() < 0.3
                ):  # the table is chosen again, or a setting is changed
                    number = 0
                    numbers.clear()
                    hidden = {rnd.randrange(len(table))} if rnd.random() < 0.3 else set()
                    s.first_look([report(n) for n in range(len(table)) if n not in hidden])
                    while isinstance(next(iter(s.questions()), None), RoundQuestion):
                        s.handle(AnswerRound(True))
                    for n in hidden:
                        s.handle(report(n))
                    correct_what_is_wrong()
                assert s.unseen == remove_cards(EIGHT, dealt), (table, dealt)
            s.handle(NewRound(float(len(dealt))))


class TestChangingTheRules:
    def test_the_same_cards_from_another_shoe(self):
        s = play(manual(), 10, 9, 6, StartNewRound(), 5)
        s.set_rules(Rules(decks=2))
        assert s.unseen == remove_cards(full_shoe(2), (10, 9, 6, 5))
        assert s.round == 2
        assert cards_of(s) == [("5",)]

    def test_a_question_that_the_new_rules_answer_is_gone(self):
        s = play(manual(Rules(decks=1)), *(5,) * 5)
        assert isinstance(s.questions()[0], ShuffleQuestion)
        s.set_rules(Rules(decks=8))
        assert s.questions() == ()


class TestLongSessions:
    def test_old_shoes_are_forgotten_but_still_counted(self):
        s = manual()
        for _ in range(50):
            play(s, 10, 9, 6, Shuffle())
        assert s.shoe == 51
        assert len(s._journal) < 20
        play(s, Undo())
        assert s.shoe == 50
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6))
        assert len({shoe for shoe, _ in s.collect_decisions()}) == 50


class TestThinking:
    def test_no_answer_is_not_the_same_as_not_yet(self):
        s = play(manual(), 10, 9, 6)
        assert s.hand_views(lambda q: None)[0].pending
        assert s.hand_views(lambda q: None, lambda q: True)[0].pending
        assert not s.hand_views(lambda q: None, lambda q: False)[0].pending


class TestMyRounds:
    """What the money is worked out from: the rounds in which I had cards."""

    def test_a_round_that_is_filled_in_afterwards_says_so(self):
        s = play(manual(), SetTarget(Zone.DEALER), 10, 7, StartNewRound(), 9)
        play(s, AddCard(10, Zone.PLAYER, round=1), AddCard(9, Zone.PLAYER, round=1))
        assert [r.added_later for r in s.my_rounds()] == [True, False]

    def test_a_round_holds_my_hands_and_the_dealers_cards(self):
        s = play(manual(), 10, 10, 9, ReportAction(Action.STAND), 7)
        (now,) = s.my_rounds()
        assert now.hands == (Played((10, 9)),)
        assert now.dealer == (10, 7)
        assert now.open and not now.insured
        assert len(now.ids) == 2

        play(s, StartNewRound())
        (before,) = s.my_rounds()
        assert before == replace(now, open=False)

    def test_a_round_without_cards_of_mine_is_none_of_mine(self):
        s = play(manual(), SetTarget(Zone.DEALER), 10, 7, StartNewRound())
        assert s.my_rounds() == ()

    def test_a_double_is_told_by_the_report(self):
        s = play(manual(), 5, 10, 6, ReportAction(Action.DOUBLE), 10, 7)
        (now,) = s.my_rounds()
        assert now.hands == (Played((5, 6, 10), doubled=True),)

    def test_a_double_is_told_by_a_card_on_its_side(self):
        s = play(screen(), seen(1, "5"), seen(2, "10", Zone.DEALER), seen(3, "6"), seen(4, "9", turned=True))
        (now,) = s.my_rounds()
        assert now.hands == (Played((5, 6, 9), doubled=True),)

    def test_a_surrender(self):
        s = play(manual(Rules(surrender="late")), 10, 10, 6, ReportAction(Action.SURRENDER))
        (now,) = s.my_rounds()
        assert now.hands == (Played((10, 6), surrendered=True),)

    def test_split_hands(self):
        s = play(manual(), 8, 10, 8, ReportAction(Action.SPLIT), 10, ReportAction(Action.STAND))
        play(s, 3, ReportAction(Action.STAND), 7)
        (now,) = s.my_rounds()
        assert now.hands == (Played((8, 10), from_split=True), Played((8, 3), from_split=True))
        assert now.dealer == (10, 7)

    def test_insurance(self):
        s = play(manual(), 10, 1, 9, ReportAction(Action.INSURANCE), ReportAction(Action.STAND), 10)
        (now,) = s.my_rounds()
        assert now.insured
        assert now.dealer == (1, 10)

    def test_the_insurance_of_one_round_is_not_carried_to_the_next(self):
        s = play(manual(), 10, 1, 9, ReportAction(Action.INSURANCE), StartNewRound(), 10, 9, 8)
        assert [r.insured for r in s.my_rounds()] == [True, False]

    def test_a_shuffle_ends_the_round_and_keeps_it(self):
        s = play(manual(), 10, 10, 9, Shuffle(), 10, 10, 8)
        first, second = s.my_rounds()
        assert (first.hands, first.open) == ((Played((10, 9)),), False)
        assert (second.hands, second.open) == ((Played((10, 8)),), True)

    def test_a_shuffle_that_was_missed_keeps_both_rounds(self):
        s = play(manual(), 10, 10, 9, StartNewRound(), 10, 10, 8)
        before = s.my_rounds()
        assert [(r.shoe, r.number) for r in before] == [(1, 1), (1, 2)]
        play(s, ShuffleSeen(0.0, needs_confirmation=True), AnswerShuffle(True))
        assert s.shoe == 2
        first, second = before
        assert s.my_rounds() == (first, replace(second, shoe=2, number=1))

    def test_taking_back_the_new_round_opens_it_again(self):
        s = play(manual(), 10, 10, 9, StartNewRound(), Undo())
        (now,) = s.my_rounds()
        assert now.open

    def test_a_round_says_which_one_it_is(self):
        s = play(manual(), 10, 10, 9, StartNewRound(), 10, 9, 8, Shuffle(), 10, 10, 7)
        assert [(r.shoe, r.number) for r in s.my_rounds()] == [(1, 1), (1, 2), (2, 1)]

    def test_rounds_and_decisions_go_by_the_same_numbers(self):
        s = play(manual(), 10, 10, 6, StartNewRound(), 10, 9, 6, Shuffle(), 10, 10, 5)
        for cards in ((10, 9, 5), (10, 8, 5), (10, 7, 5)):
            play(s, Shuffle(), *cards)
        play(s, StartNewRound())
        mine = [(r.shoe, r.number) for r in (*s.take_forgotten(), *s.my_rounds())]
        assert mine == [(1, 1), (1, 2), (2, 1), (3, 1), (4, 1), (5, 1)]
        assert [(shoe, d.round) for shoe, d in s.collect_decisions()] == mine

    def test_rounds_of_shoes_that_are_forgotten_are_handed_over_once(self):
        s = play(manual(), 10, 10, 9, Shuffle(), 10, 10, 8, Shuffle(), 10, 10, 7)
        assert len(s.my_rounds()) == 3
        assert s.take_forgotten() == ()

        play(s, Shuffle())
        (gone,) = s.take_forgotten()
        assert gone.hands == (Played((10, 9)),)
        assert not gone.open
        assert [r.hands[0].cards for r in s.my_rounds()] == [(10, 8), (10, 7)]
        assert s.take_forgotten() == ()


def labels(views):
    return [c.label for c in views]


def same_card_questions(session):
    return [q for q in session.questions() if isinstance(q, SameCardQuestion)]


class TestAddingByHand:
    """A card is added to a place of one's choosing, to fill a gap in what the app has seen."""

    def test_to_any_place_while_watching(self):
        s = play(
            screen(),
            AddCard(6, Zone.DEALER),
            AddCard(10, Zone.PLAYER),
            AddCard(2, Zone.OTHER),
        )
        assert labels(s.dealer_cards) == ["6"]
        assert cards_of(s) == [("10",)]
        assert labels(s.other_cards) == ["2"]
        assert s.unseen == remove_cards(EIGHT, (6, 10, 2))

    def test_the_place_chosen_on_the_pad_is_not_changed_by_it(self):
        s = play(manual(), SetTarget(Zone.OTHER), AddCard(6, Zone.DEALER))
        assert s.target is Zone.OTHER

    def test_to_the_split_hand_it_was_asked_for(self):
        s = play(manual(), 8, AddCard(10, Zone.DEALER), 8, ReportAction(Action.SPLIT))
        play(s, AddCard(3, Zone.PLAYER, 1))
        assert cards_of(s) == [("8",), ("8", "3")]

    def test_a_card_off_the_table_only_counts(self):
        s = play(screen(), CountCard(5), CountCard(10))
        assert s.unseen == remove_cards(EIGHT, (5, 10))
        assert s.running_count == 0
        assert s.cards_seen == 2
        assert s.between_rounds
        assert not s.dealer_cards and not s.other_cards and not cards_of(s)

    def test_it_stays_counted_in_later_rounds_and_goes_with_the_shoe(self):
        s = play(manual(), CountCard(5), 9, StartNewRound())
        assert s.unseen == remove_cards(EIGHT, (5, 9))
        play(s, Shuffle())
        assert s.unseen == EIGHT

    def test_it_changes_no_hand_and_no_target(self):
        s = play(manual(), 10, 6)
        before = (cards_of(s), labels(s.dealer_cards), s.target)
        play(s, CountCard(4))
        assert (cards_of(s), labels(s.dealer_cards), s.target) == before

    def test_the_cards_typed_in_are_listed_oldest_first(self):
        s = play(manual(), 10, CountCard(5), 6, StartNewRound(), 2)
        assert labels(s.typed_cards) == ["10", "5", "6", "2"]
        assert [c.typed for c in s.typed_cards] == [True] * 4

    def test_any_of_them_can_be_taken_back_by_its_number(self):
        s = play(manual(), CountCard(5), 9)
        play(s, CorrectCard(s.typed_cards[0].card_id, None))
        assert s.unseen == remove_cards(EIGHT, (9,))
        assert labels(s.typed_cards) == ["9"]
        play(s, Undo())  # taking it back can itself be taken back
        assert s.unseen == remove_cards(EIGHT, (9, 5))

    def test_undo_takes_back_a_card_off_the_table(self):
        s = play(screen(), CountCard(5), Undo())
        assert s.unseen == EIGHT
        assert not s.typed_cards

    def test_cards_on_the_table_know_whether_they_were_typed(self):
        s = play(screen(), seen(1, "10"), AddCard(6, Zone.PLAYER))
        assert [c.typed for c in s.hand_views(lambda q: None)[0].cards] == [False, True]


class TestCountedOnce:
    """A card that was added while watching may turn up on the screen after all."""

    def added_then_seen(self, label="K", zone=Zone.DEALER, **kw):
        s = play(screen(), AddCard(10, Zone.DEALER))
        play(s, seen(1, label, zone, **kw))
        return s

    def test_the_two_are_one_card(self):
        s = self.added_then_seen()
        assert s.cards_seen == 1
        assert labels(s.dealer_cards) == ["K"]
        assert not s.typed_cards
        (question,) = same_card_questions(s)
        assert question == SameCardQuestion(1, "K", Zone.DEALER)

    def test_yes_ends_the_question(self):
        s = self.added_then_seen()
        play(s, AnswerSameCard(1, True))
        assert not s.questions()
        assert s.cards_seen == 1

    def test_no_counts_both(self):
        s = self.added_then_seen()
        play(s, AnswerSameCard(1, False))
        assert not s.questions()
        assert s.cards_seen == 2
        assert labels(s.dealer_cards) == ["10", "K"]

    def test_after_no_the_added_card_is_still_waited_for(self):
        s = self.added_then_seen()
        play(s, AnswerSameCard(1, False), seen(2, "10", Zone.DEALER))
        assert s.cards_seen == 2
        assert labels(s.dealer_cards) == ["10", "K"]
        assert [q.card_id for q in same_card_questions(s)] == [2]

    def test_the_answer_can_be_undone(self):
        s = self.added_then_seen()
        play(s, AnswerSameCard(1, False), Undo())
        assert s.cards_seen == 1
        assert same_card_questions(s)

    def test_undo_of_the_seen_card_leaves_the_added_one(self):
        s = self.added_then_seen()
        play(s, Undo())
        assert s.cards_seen == 1
        assert labels(s.dealer_cards) == ["10"]
        assert not s.questions()

    def test_a_card_in_another_place_is_another_card(self):
        s = self.added_then_seen(zone=Zone.OTHER)
        assert s.cards_seen == 2
        assert not s.questions()

    def test_another_value_is_another_card(self):
        s = self.added_then_seen(label="9")
        assert s.cards_seen == 2
        assert not s.questions()

    def test_what_is_dealt_in_the_next_round_is_new(self):
        s = play(screen(), AddCard(10, Zone.DEALER), NewRound(5.0), seen(1, "10", Zone.DEALER))
        assert s.cards_seen == 2
        assert not s.questions()

    def test_cards_typed_in_manual_mode_are_left_to_the_first_look(self):
        s = play(manual(), AddCard(10, Zone.DEALER))
        s.set_manual(False)
        play(s, seen(1, "10", Zone.DEALER))
        assert s.cards_seen == 2

    def test_each_added_card_is_one_of_those_seen(self):
        s = play(screen(), AddCard(5, Zone.DEALER), AddCard(5, Zone.DEALER))
        play(s, seen(1, "5", Zone.DEALER), seen(2, "5", Zone.DEALER), seen(3, "5", Zone.DEALER))
        assert s.cards_seen == 3
        assert [q.card_id for q in same_card_questions(s)] == [1, 2]

    def test_in_a_split_the_one_of_the_same_hand_goes_first(self):
        s = screen()
        play(s, seen(1, "8"), seen(2, "8"), seen(3, "10", Zone.DEALER), HandsLayout(((1,), (2,))))
        play(s, AddCard(3, Zone.PLAYER, 0), AddCard(3, Zone.PLAYER, 1))
        play(s, seen(4, "3", joins=2))
        assert cards_of(s) == [("8", "3"), ("8", "3")]
        assert [c.typed for c in s.hand_views(lambda q: None)[1].cards] == [False, False]
        assert [c.typed for c in s.hand_views(lambda q: None)[0].cards] == [False, True]

    def test_an_unsure_reading_that_may_be_the_added_card_is_taken_for_it(self):
        s = play(screen(), AddCard(5, Zone.PLAYER))
        play(s, seen(1, "3", needs_confirmation=True, candidates=(("3", 0.5), ("5", 0.4))))
        assert cards_of(s) == [("5",)]
        assert [type(q) for q in s.questions()] == [SameCardQuestion]

    def test_a_correction_can_make_them_one(self):
        s = play(screen(), AddCard(5, Zone.PLAYER), seen(1, "3"))
        assert s.cards_seen == 2
        play(s, CorrectCard(1, "5"))
        assert s.cards_seen == 1
        assert cards_of(s) == [("5",)]
        assert same_card_questions(s)
        play(s, Undo())
        assert s.cards_seen == 2

    def test_a_second_reading_can_make_them_one(self):
        s = play(screen(), AddCard(5, Zone.PLAYER), seen(1, "3"), CardRelabelled(1, "5"))
        assert s.cards_seen == 1

    def test_a_card_added_after_it_was_seen_is_not_merged(self):
        s = play(screen(), seen(1, "10"), AddCard(10, Zone.PLAYER))
        assert s.cards_seen == 2
        assert not s.questions()

    def test_a_retracted_card_leaves_the_added_one_to_be_found_again(self):
        s = self.added_then_seen()
        play(s, CardRetracted(1))
        assert s.cards_seen == 1
        assert labels(s.dealer_cards) == ["10"]
        play(s, seen(2, "10", Zone.DEALER))
        assert s.cards_seen == 1
        assert [q.card_id for q in same_card_questions(s)] == [2]

    def test_a_missed_hit_that_turns_up_is_one_decision(self):
        s = play(screen(), seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "2"))
        play(s, AddCard(5, Zone.PLAYER))
        play(s, seen(4, "5"))
        assert cards_of(s) == [("10", "2", "5")]
        play(s, AnswerSameCard(4, True), NewRound(9.0))
        assert [r.chosen for r in records(s, {})] == [Action.HIT, Action.STAND]

    def test_a_missed_up_card_that_turns_up_is_not_taken_for_the_hole_card(self):
        s = play(screen(), seen(1, "8"), seen(2, "8"), AddCard(10, Zone.DEALER))
        play(s, seen(3, "10", Zone.DEALER))
        assert labels(s.dealer_cards) == ["10"]
        assert s.hand_views(lambda q: None)[0].status == "playing"

    def test_questions_about_it_expire_like_those_about_cards(self):
        s = self.added_then_seen()
        play(s, NewRound(5.0), seen(2, "2"), NewRound(6.0), seen(3, "3"))
        assert not s.questions()
        assert s.cards_seen == 3


class TestNewRoundByItself:
    """In manual mode, once the dealer can take no more cards, the next card belongs to the next round."""

    def finished(self, s=None, *dealer):
        """I hold 18 and stand; the dealer shows 10 and draws to what is given."""
        s = s or manual()
        play(s, 10, AddCard(10, Zone.DEALER), 8, ReportAction(Action.STAND))
        play(s, *(AddCard(v, Zone.DEALER) for v in dealer or (9,)))
        return s

    def test_the_next_card_is_my_first_of_the_next_round(self):
        s = self.finished()
        assert s.round_done
        assert s.target is Zone.PLAYER
        play(s, 5)
        assert cards_of(s) == [("5",)]
        assert not s.dealer_cards
        assert s.round == 2
        assert not s.round_done

    def test_one_undo_takes_back_both(self):
        s = self.finished()
        play(s, 5, Undo())
        assert cards_of(s) == [("10", "8")]
        assert s.round == 1

    def test_the_finished_round_is_kept_for_the_money_and_the_log(self):
        s = self.finished()
        play(s, 5)
        assert [r.open for r in s.my_rounds()] == [False, True]
        assert [r.chosen for r in records(s, {})] == [Action.STAND]

    def test_not_while_the_dealer_has_to_draw(self):
        s = self.finished(None, 6)
        assert not s.round_done
        play(s, 3)
        assert labels(s.dealer_cards) == ["10", "6", "3"]

    @pytest.mark.parametrize(("hits_soft_17", "done"), [(False, True), (True, False)])
    def test_soft_17_by_the_rules(self, hits_soft_17, done):
        s = manual(Rules(hit_soft_17=hits_soft_17))
        play(s, 10, AddCard(1, Zone.DEALER), 8, ReportAction(Action.STAND), AddCard(6, Zone.DEALER))
        assert s.round_done is done

    def test_the_dealers_blackjack_ends_it(self):
        s = play(manual(), 10, AddCard(1, Zone.DEALER), 8, AddCard(10, Zone.DEALER))
        assert s.round_done

    def test_when_every_hand_of_mine_is_over_and_nobody_else_plays(self):
        s = play(manual(), 10, AddCard(9, Zone.DEALER), 6, 10, AddCard(5, Zone.DEALER))
        assert s.round_done  # I am bust: the dealer shows the hole card and draws nothing

    def test_but_not_while_others_may_still_be_playing(self):
        s = play(manual(), 10, AddCard(9, Zone.DEALER), 6, 10, AddCard(2, Zone.OTHER))
        play(s, AddCard(5, Zone.DEALER))
        assert not s.round_done

    def test_not_when_following_the_deal_is_off(self):
        s = manual(auto_target=False)
        play(s, SetTarget(Zone.PLAYER), 10, AddCard(10, Zone.DEALER), 8, ReportAction(Action.STAND))
        play(s, AddCard(9, Zone.DEALER), 5)
        assert s.round == 1

    def test_not_while_watching(self):
        s = play(screen(), seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "8"), seen(4, "9", Zone.DEALER))
        assert not s.round_done
        play(s, 5)
        assert s.round == 1

    def test_a_place_chosen_once_the_dealer_is_done_is_respected(self):
        s = self.finished()
        play(s, SetTarget(Zone.DEALER), 2)
        assert s.round == 1
        assert labels(s.dealer_cards) == ["10", "9", "2"]

    def test_a_place_chosen_during_the_round_does_not_hold_up_the_next(self):
        s = play(manual(), 10, AddCard(10, Zone.DEALER), 8, SetTarget(Zone.DEALER))
        play(s, 9, 5)
        assert s.round == 2
        assert cards_of(s) == [("5",)]

    def test_others_chosen_once_the_dealer_is_done_are_entered_late(self):
        s = self.finished()
        play(s, SetTarget(Zone.OTHER), 5)
        assert s.round == 1
        assert labels(s.other_cards) == ["5"]

    def test_but_when_i_sat_out_they_are_the_first_of_the_next_round(self):
        s = play(manual(), AddCard(10, Zone.DEALER), AddCard(9, Zone.DEALER))
        play(s, SetTarget(Zone.OTHER))
        assert s.target is Zone.OTHER
        play(s, 5)
        assert s.round == 2
        assert labels(s.other_cards) == ["5"]
        assert not s.dealer_cards

    def test_a_chosen_place_is_for_one_forgotten_card(self):
        s = self.finished()
        play(s, SetTarget(Zone.PLAYER), 2)
        assert cards_of(s) == [("10", "8", "2")]
        assert s.target is Zone.PLAYER
        play(s, 5)
        assert s.round == 2
        assert cards_of(s) == [("5",)]

    def test_after_a_forgotten_dealer_card_the_next_one_is_mine(self):
        s = self.finished()
        play(s, SetTarget(Zone.DEALER), 2, 5)
        assert s.round == 2
        assert cards_of(s) == [("5",)]
        assert not s.dealer_cards

    def test_two_forgotten_cards_need_the_place_twice(self):
        s = self.finished()
        play(s, SetTarget(Zone.DEALER), 2, SetTarget(Zone.DEALER), 3)
        assert labels(s.dealer_cards) == ["10", "9", "2", "3"]
        assert s.round == 1

    def test_others_who_are_dealt_first_are_in_the_next_round(self):
        s = self.finished()
        play(s, SetTarget(Zone.OTHER), 5, 6)
        assert s.round == 2
        assert labels(s.other_cards) == ["6"]
        assert s.target is Zone.OTHER
        play(s, SetTarget(Zone.PLAYER), 9)
        assert cards_of(s) == [("9",)]

    def test_when_i_sat_out_my_next_card_is_in_the_next_round(self):
        s = play(manual(), AddCard(10, Zone.DEALER), AddCard(9, Zone.DEALER))
        play(s, SetTarget(Zone.PLAYER))
        assert s.target is Zone.PLAYER
        play(s, 6)
        assert s.round == 2
        assert cards_of(s) == [("6",)] and not s.dealer_cards

    def test_when_i_sat_out_a_dealers_card_is_still_a_forgotten_one(self):
        """In the next round it would pass for the up card, and every advice would be about the wrong one."""
        s = play(manual(), AddCard(10, Zone.DEALER), AddCard(9, Zone.DEALER))
        play(s, SetTarget(Zone.DEALER), 2)
        assert s.round == 1
        assert labels(s.dealer_cards) == ["10", "9", "2"]
        play(s, 5)
        assert s.round == 2
        assert cards_of(s) == [("5",)] and not s.dealer_cards

    def test_a_card_added_to_a_row_stays_in_this_round(self):
        s = self.finished()
        play(s, AddCard(2, Zone.OTHER))
        assert s.round == 1
        play(s, CountCard(3))
        assert s.round == 1

    def test_a_new_round_that_would_start_can_be_asked_about(self):
        s = self.finished()
        assert s.starts_a_round(AddCard(5))
        assert not s.starts_a_round(AddCard(5, Zone.DEALER))
        assert not s.starts_a_round(CountCard(5))
        assert not s.starts_a_round(Undo())


class TestDoubleSaidAfterTheCard:
    def test_it_counts(self):
        s = play(manual(), 6, AddCard(10, Zone.DEALER), 5, 9, ReportAction(Action.DOUBLE))
        assert s.my_rounds()[-1].hands[0].doubled
        assert s.target is Zone.DEALER
        play(s, 7, StartNewRound())
        (record,) = records(s, {})
        assert record.chosen is Action.DOUBLE

    def test_after_the_dealer_has_drawn(self):
        s = play(screen(), seen(1, "6"), seen(2, "10", Zone.DEALER), seen(3, "5"), seen(4, "9"))
        play(s, seen(5, "7", Zone.DEALER), ReportAction(Action.DOUBLE))
        assert s.my_rounds()[-1].hands[0].doubled
        play(s, NewRound(9.0))
        assert [r.chosen for r in records(s, {})] == [Action.DOUBLE]

    def test_not_with_four_cards(self):
        s = play(manual(), 2, AddCard(10, Zone.DEALER), 3, 4, 2, ReportAction(Action.DOUBLE))
        assert not s.my_rounds()[-1].hands[0].doubled

    def test_not_where_the_rules_forbid_it(self):
        s = play(manual(), 8, AddCard(10, Zone.DEALER), 8, ReportAction(Action.SPLIT))
        play(s, 3, 4, ReportAction(Action.DOUBLE))
        assert not any(h.doubled for h in s.my_rounds()[-1].hands)

    def test_not_after_i_stood(self):
        s = play(manual(), 2, AddCard(10, Zone.DEALER), 3, 4, ReportAction(Action.STAND))
        play(s, ReportAction(Action.DOUBLE))
        assert not s.my_rounds()[-1].hands[0].doubled


def round_labels(view):
    return (labels(view.dealer), [labels(h) for h in view.hands], labels(view.others))


class TestEarlierRounds:
    """A card that was missed or misread can still be put right after the table has moved on."""

    def two_rounds(self):
        s = play(manual(), 10, AddCard(6, Zone.DEALER), 8, AddCard(2, Zone.OTHER), StartNewRound())
        return play(s, 5, AddCard(9, Zone.DEALER), StartNewRound(), 4)

    def test_the_rounds_that_are_over_can_be_looked_at_newest_first(self):
        s = self.two_rounds()
        assert [r.number for r in s.past_rounds()] == [2, 1]
        assert round_labels(s.past_rounds()[1]) == (["6"], [["10", "8"]], ["2"])
        assert round_labels(s.past_rounds()[0]) == (["9"], [["5"]], [])

    def test_only_so_many_of_them(self):
        s = manual()
        for _ in range(12):
            play(s, 5, StartNewRound())
        assert [r.number for r in s.past_rounds(3)] == [12, 11, 10]

    def test_a_card_of_an_earlier_round_can_be_changed(self):
        s = self.two_rounds()
        wrong = s.past_rounds()[1].hands[0][1]
        play(s, CorrectCard(wrong.card_id, "3"))
        assert round_labels(s.past_rounds()[1])[1] == [["10", "3"]]
        assert s.unseen == remove_cards(EIGHT, (10, 3, 6, 2, 5, 9, 4))

    def test_a_missed_card_can_be_added_to_it(self):
        s = self.two_rounds()
        play(s, AddCard(7, Zone.DEALER, round=1))
        assert round_labels(s.past_rounds()[1])[0] == ["6", "7"]
        assert cards_of(s) == [("4",)]
        assert s.round == 3
        assert s.unseen == remove_cards(EIGHT, (10, 8, 6, 7, 2, 5, 9, 4))

    def test_to_one_of_its_split_hands(self):
        s = play(manual(), 8, AddCard(10, Zone.DEALER), 8, ReportAction(Action.SPLIT), StartNewRound())
        play(s, AddCard(3, Zone.PLAYER, 1, round=1))
        assert round_labels(s.past_rounds()[0])[1] == [["8"], ["8", "3"]]

    def test_it_stays_there_when_something_else_is_put_right(self):
        s = self.two_rounds()
        play(s, AddCard(7, Zone.DEALER, round=1))
        play(s, CorrectCard(s.past_rounds()[0].hands[0][0].card_id, "6"))
        assert round_labels(s.past_rounds()[1])[0] == ["6", "7"]

    def test_undo_takes_it_out_again(self):
        s = self.two_rounds()
        play(s, AddCard(7, Zone.DEALER, round=1), Undo())
        assert round_labels(s.past_rounds()[1])[0] == ["6"]
        assert cards_of(s) == [("4",)]

    def test_it_changes_the_money_of_that_round(self):
        s = self.two_rounds()
        play(s, AddCard(1, Zone.PLAYER, round=2))
        assert s.my_rounds()[1].hands[0].cards == (5, 1)

    def test_the_decisions_of_a_round_are_logged_once(self):
        s = play(manual(), 10, AddCard(6, Zone.DEALER), 6, ReportAction(Action.STAND), StartNewRound())
        assert len(records(s, {})) == 1
        play(s, AddCard(2, Zone.DEALER, round=1), 5)
        assert not records(s, {})

    def test_after_a_shuffle_there_are_none(self):
        s = self.two_rounds()
        play(s, Shuffle())
        assert not s.past_rounds()

    def test_a_round_that_is_not_known_changes_nothing(self):
        s = self.two_rounds()
        before = s.unseen
        play(s, AddCard(7, Zone.DEALER, round=9))
        assert s.unseen == before

    def test_it_stays_counted_when_the_round_turns_out_not_to_be_over(self):
        s = play(manual(), 10, AddCard(6, Zone.DEALER), 8, StartNewRound(), AddCard(7, Zone.DEALER, round=1))
        s.set_manual(False)
        s.first_look([seen(1, "10"), seen(2, "6", Zone.DEALER), seen(3, "8")])
        assert s.cards_seen == 4
        assert s.round == 1
        assert s.unseen == remove_cards(EIGHT, (10, 6, 8, 7))


class TestTheLogWaitsForTheAnswer:
    def a_round_with_the_question_open(self):
        s = play(screen(), seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6"), AddCard(2, Zone.OTHER))
        return play(s, seen(4, "2", Zone.OTHER), NewRound(9.0))

    def test_about_a_card_that_may_be_one_card_or_two(self):
        s = self.a_round_with_the_question_open()
        assert not s.collect_decisions()
        play(s, AnswerSameCard(4, True))
        assert [d.round for _, d in s.collect_decisions()] == [1]

    def test_but_not_for_ever(self):
        s = self.a_round_with_the_question_open()
        play(s, seen(5, "3"), NewRound(10.0))
        assert [d.round for _, d in s.collect_decisions()] == [1]


class TestCountedOnceInARowOfSeveralHands:
    """After a split, and among the other players, a row holds more than one hand. There a card of the same value
    is more often another hand's card than the one that was added."""

    def split(self):
        s = screen()
        play(s, seen(1, "8"), seen(2, "8"), seen(3, "10", Zone.DEALER), HandsLayout(((1,), (2,))))
        return s

    def test_a_card_dealt_to_the_other_split_hand_is_another_card(self):
        s = play(self.split(), AddCard(10, Zone.PLAYER, 0), seen(4, "10", joins=2))
        assert cards_of(s) == [("8", "10"), ("8", "10")]
        assert s.cards_seen == 5
        assert not same_card_questions(s)

    def test_a_card_of_the_same_split_hand_is_the_added_one(self):
        s = play(self.split(), AddCard(10, Zone.PLAYER, 0), seen(4, "10", joins=1))
        assert cards_of(s) == [("8", "10"), ("8",)]
        assert s.cards_seen == 4
        assert same_card_questions(s)

    def two_among_the_others(self):
        return play(screen(), seen(1, "6", Zone.DEALER), AddCard(10, Zone.OTHER), seen(2, "10", Zone.OTHER))

    def test_among_the_others_both_count_and_it_is_asked(self):
        s = self.two_among_the_others()
        assert s.cards_seen == 3
        assert labels(s.other_cards) == ["10", "10"]
        assert same_card_questions(s) == [SameCardQuestion(2, "10", Zone.OTHER)]

    def test_said_to_be_the_same_it_counts_once(self):
        s = play(self.two_among_the_others(), AnswerSameCard(2, True))
        assert s.cards_seen == 2
        assert labels(s.other_cards) == ["10"]
        assert not s.questions()

    def test_said_to_be_another_both_stay(self):
        s = play(self.two_among_the_others(), AnswerSameCard(2, False))
        assert s.cards_seen == 3
        assert not s.questions()

    @pytest.mark.parametrize("same", [True, False])
    def test_the_answer_can_be_undone(self, same):
        s = play(self.two_among_the_others(), AnswerSameCard(2, same), Undo())
        assert s.cards_seen == 3
        assert same_card_questions(s) == [SameCardQuestion(2, "10", Zone.OTHER)]

    def test_one_added_card_is_asked_about_once(self):
        s = play(self.two_among_the_others(), seen(3, "10", Zone.OTHER))
        assert [q.card_id for q in same_card_questions(s)] == [2]
        assert s.cards_seen == 4

    def test_after_no_the_next_one_is_asked_about(self):
        s = play(self.two_among_the_others(), AnswerSameCard(2, False), seen(3, "10", Zone.OTHER))
        assert [q.card_id for q in same_card_questions(s)] == [3]

    def test_the_log_waits_for_the_answer(self):
        s = play(screen(), seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "8"), AddCard(10, Zone.OTHER))
        play(s, seen(4, "10", Zone.OTHER), NewRound(9.0))
        assert not s.collect_decisions()
        play(s, AnswerSameCard(4, False))
        assert s.collect_decisions()


class TestCorrectingACardThatWasCountedOnce:
    """One card is shown, so what is said about it is said about that one card."""

    def merged(self):
        return play(screen(), AddCard(10, Zone.DEALER), seen(1, "K", Zone.DEALER))

    def test_a_new_name_leaves_one_card(self):
        s = play(self.merged(), CorrectCard(1, "9"))
        assert labels(s.dealer_cards) == ["9"]
        assert s.cards_seen == 1
        assert not s.questions()

    def test_not_a_card_takes_it_away(self):
        s = play(self.merged(), CorrectCard(1, None))
        assert not s.dealer_cards
        assert s.cards_seen == 0

    @pytest.mark.parametrize("label", ["9", None])
    def test_one_undo_takes_that_back(self, label):
        s = play(self.merged(), CorrectCard(1, label), Undo())
        assert labels(s.dealer_cards) == ["K"]
        assert s.cards_seen == 1
        assert same_card_questions(s)


class TestWatchingAgain:
    """The table is looked at again after a round that is over was put right: nothing may count twice."""

    DEALT = (10, 6, 9, ReportAction(Action.STAND), 10, 5, StartNewRound())  # 19 against 6, 10, 5

    def table(self, mine=("10", "9"), dealer=("6", "10", "5"), others=()):
        rows = ((Zone.PLAYER, mine), (Zone.DEALER, dealer), (Zone.OTHER, others))
        cards = [(zone, label) for zone, labels_ in rows for label in labels_]
        return [seen(n, label, zone) for n, (zone, label) in enumerate(cards, start=1)]

    def test_a_card_added_afterwards_is_the_one_that_lies_there(self):
        s = play(manual(), *self.DEALT, AddCard(7, Zone.OTHER, round=1))
        s.set_manual(False)
        s.first_look(self.table(others=("7",)))
        assert s.cards_seen == 6
        assert labels(s.other_cards) == ["7"]
        assert s.round == 1
        assert not s.questions()

    def test_one_that_is_not_in_sight_stays_counted_and_is_not_counted_again(self):
        s = play(manual(), *self.DEALT, AddCard(7, Zone.OTHER, round=1))
        s.set_manual(False)
        s.first_look(self.table())
        assert s.cards_seen == 6
        play(s, seen(20, "7", Zone.OTHER))
        assert s.cards_seen == 6
        assert labels(s.other_cards) == ["7"]

    def test_a_card_that_was_changed_afterwards_stays_changed(self):
        s = play(manual(), *self.DEALT)
        play(s, CorrectCard(s.past_rounds()[0].dealer[2].card_id, "4"))
        s.set_manual(False)
        s.first_look(self.table(dealer=("6", "10", "4")))
        assert labels(s.dealer_cards) == ["6", "10", "4"]
        assert s.cards_seen == 5
        assert not s.questions()

    def test_even_if_the_screen_still_reads_what_it_read_before(self):
        s = play(screen(), *self.table(), NewRound(20.0))
        play(s, CorrectCard(3 + 2, "4"))
        s.first_look(self.table())
        assert labels(s.dealer_cards) == ["6", "10", "4"]
        assert s.cards_seen == 5

    def test_a_card_that_was_removed_afterwards_stays_removed(self):
        s = play(screen(), *self.table(), NewRound(20.0))
        play(s, CorrectCard(5, None))
        s.first_look(self.table())
        assert labels(s.dealer_cards) == ["6", "10"]
        assert s.cards_seen == 4


class TestAShuffleThatWasMissedAndWhatWasPutRight:
    """The new shoe began with the round on the table. What was put right before belongs to the old one."""

    def shuffled(self, s):
        return play(s, 5, 6, ShuffleSeen(9.0, needs_confirmation=True, reason="x"), AnswerShuffle(True))

    def test_a_changed_card_stays_changed(self):
        s = play(manual(), 10, 10, 9, ReportAction(Action.STAND), 7, StartNewRound())
        play(s, CorrectCard(s.past_rounds()[0].dealer[1].card_id, "K"))
        self.shuffled(s)
        assert s.my_rounds()[0].dealer == (10, 10)
        assert s.cards_seen == 2

    def test_an_added_card_stays_added(self):
        s = play(manual(), 10, 6, 9, ReportAction(Action.STAND), StartNewRound())
        play(s, AddCard(10, Zone.DEALER, round=1), AddCard(2, Zone.DEALER, round=1))
        self.shuffled(s)
        assert s.my_rounds()[0].dealer == (6, 10, 2)
        assert s.cards_seen == 2

    def test_undo_of_the_answer_keeps_it(self):
        s = play(manual(), 10, 6, 9, ReportAction(Action.STAND), StartNewRound())
        play(s, AddCard(10, Zone.DEALER, round=1))
        self.shuffled(s)
        play(s, Undo())
        assert s.my_rounds()[0].dealer == (6, 10)
        assert s.cards_seen == 6


@pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
class TestACoveredTable:
    """A window over the table makes it look cleared. When it has gone, the round goes on as if nothing had been."""

    LATE = Rules(surrender="late")
    SIXTEEN = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "6", joins=1))
    ELEVEN = (seen(1, "5"), seen(2, "10", Zone.DEALER), seen(3, "6", joins=1))

    def test_the_round_is_the_same_one(self, way):
        s = over_and_back(play(screen(), *self.SIXTEEN), *self.SIXTEEN, way=way)
        assert cards_of(s) == [("10", "6")] and labels(s.dealer_cards) == ["10"]
        assert s.cards_seen == 3 and s.unseen == remove_cards(EIGHT, (10, 10, 6))
        assert s.round == 1 and s.past_rounds() == ()
        (now,) = s.my_rounds()
        assert now.open

    def test_the_next_card_goes_on_from_there(self, way):
        s = over_and_back(play(screen(), *self.SIXTEEN), *self.SIXTEEN, way=way)
        play(s, seen(200, "4", joins=3), NewRound(300.0))
        assert [(d.chosen, d.query.cards) for _, d in s.collect_decisions()] == [
            (Action.HIT, (10, 6)),
            (Action.STAND, (10, 6, 4)),
        ]

    def test_a_card_that_was_dealt_behind_the_cover_is_a_part_of_it(self, way):
        four = seen(4, "4", joins=3)
        s = play(screen(), *self.SIXTEEN, NewRound(50.0))
        if way == AT_ONCE:
            play(s, RoundGoesOn((1, 2, 3)), four)
        else:
            twice = ((11, 1), (13, 3), (12, 2))
            play(
                s,
                seen(11, "10"),
                seen(13, "6", joins=11),
                replace(four, joins=13),
                seen(12, "10", Zone.DEALER),
            )
            play(s, RoundGoesOn((1, 2, 3, 4), twice), *(CardRetracted(i) for i, _ in twice))
        assert cards_of(s) == [("10", "6", "4")] and s.cards_seen == 4 and s.past_rounds() == ()

    def test_a_surrender_that_was_reported_stays(self, way):
        s = play(screen(self.LATE), *self.SIXTEEN, ReportAction(Action.SURRENDER))
        over_and_back(s, *self.SIXTEEN, way=way)
        (now,) = s.my_rounds()
        assert now.hands == (Played((10, 6), surrendered=True),)
        assert [h.status for h in s.hand_views(lambda q: None)] == ["done"]

    def test_a_double_that_was_reported_before_its_card_came_stays(self, way):
        s = play(screen(), *self.ELEVEN, ReportAction(Action.DOUBLE))
        play(over_and_back(s, *self.ELEVEN, way=way), seen(200, "9", joins=3))
        (now,) = s.my_rounds()
        assert now.hands == (Played((5, 6, 9), doubled=True),)

    def test_a_double_that_has_its_card_stays(self, way):
        nine = seen(4, "9", joins=3)
        s = play(screen(), *self.ELEVEN, ReportAction(Action.DOUBLE), nine)
        over_and_back(s, *self.ELEVEN, nine, way=way)
        (now,) = s.my_rounds()
        assert now.hands == (Played((5, 6, 9), doubled=True),)

    def test_insurance_that_was_reported_stays(self, way):
        table = (seen(1, "10"), seen(2, "A", Zone.DEALER), seen(3, "9"))
        s = over_and_back(play(screen(), *table, ReportAction(Action.INSURANCE)), *table, way=way)
        (now,) = s.my_rounds()
        assert now.insured

    def test_a_round_that_is_reported_over_twice_keeps_it_still(self, way):
        s = play(screen(self.LATE), *self.SIXTEEN, ReportAction(Action.SURRENDER))
        over_and_back(s, *self.SIXTEEN, way=way)
        over_and_back(s, *self.SIXTEEN, way=way, second=200)
        (now,) = s.my_rounds()
        assert now.hands == (Played((10, 6), surrendered=True),)
        assert s.cards_seen == 3

    def test_a_card_that_was_put_right_stays_so(self, way):
        s = play(screen(), *self.SIXTEEN, CorrectCard(3, "5"))
        over_and_back(s, *self.SIXTEEN, way=way)
        assert cards_of(s) == [("10", "5")] and s.cards_seen == 3

    def test_a_card_that_was_read_again_stays_as_it_was_read_last(self, way):
        s = play(screen(), *self.SIXTEEN, CardRelabelled(3, "5"))
        over_and_back(s, *self.SIXTEEN[:2], replace(self.SIXTEEN[2], label="5"), way=way)
        assert cards_of(s) == [("10", "5")] and s.cards_seen == 3

    def test_a_split_stays_one(self, way):
        table = (seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"))
        rest = (seen(4, "3", joins=1), seen(5, "10", joins=3))
        s = play(screen(), *table, HandsLayout(((1,), (3,))), *rest, HandsLayout(((1, 4), (3, 5))))
        over_and_back(s, *table, *rest, way=way)
        assert cards_of(s) == [("8", "3"), ("8", "10")]
        play(s, seen(200, "2", joins=5))
        assert cards_of(s) == [("8", "3"), ("8", "10", "2")] and s.cards_seen == 6

    @pytest.mark.parametrize("seen_by", ["the count", "the screen"])
    @pytest.mark.parametrize("yes", [True, False])
    def test_an_answer_about_the_shoe_is_about_the_cards_under_the_window(self, way, yes, seen_by):
        """I do not see that the app takes the round for over. What I say holds as if nothing lay over the table."""
        rules = Rules(decks=1, penetration=1.0 if seen_by == "the screen" else 0.5)
        before = [seen(20 + n, str(2 + n % 9), Zone.OTHER) for n in range(38)]
        doubt = (ShuffleSeen(45.0, needs_confirmation=True, reason="x"),) if seen_by == "the screen" else ()
        free = play(screen(rules), *before, NewRound(40.0), *self.SIXTEEN, *doubt)
        covered = play(screen(rules), *before, NewRound(40.0), *self.SIXTEEN, *doubt)
        assert [type(q) for q in free.questions()] == [ShuffleQuestion]
        play(free, AnswerShuffle(yes))
        over_and_back(covered, *self.SIXTEEN, way=way, meanwhile=[AnswerShuffle(yes)])

        assert covered.cards_on_table and known(covered) == known(free)
        for s in (free, covered):
            s.collect_decisions(), s.take_rewrites()
            play(s, seen(300, "2", joins=3), NewRound(400.0))
        assert known(covered) == known(free)
        assert covered.collect_decisions() == free.collect_decisions() != []
        for s in (free, covered):
            play(s, *[Undo()] * 3)
        assert known(covered) == known(free) and covered.shoe == 1

    def test_undo_takes_back_what_came_before_the_window(self, way):
        s = over_and_back(play(screen(), *self.SIXTEEN), *self.SIXTEEN, way=way)
        play(s, Undo())
        assert cards_of(s) == [("10",)] and labels(s.dealer_cards) == ["10"]
        play(s, Undo(), Undo())
        assert s.cards_seen == 0 and not s.can_undo

    def test_a_card_that_i_had_taken_back_does_not_return(self, way):
        s = play(screen(), *self.SIXTEEN, Undo())
        over_and_back(s, *self.SIXTEEN, way=way)
        assert cards_of(s) == [("10",)] and s.cards_seen == 2

    def test_what_was_done_about_the_last_round_goes_along_with_it(self, way):
        nine = seen(4, "9", Zone.DEALER)
        s = play(screen(self.LATE), *self.SIXTEEN, nine)
        said = (SayMove(1, 0, Action.SURRENDER), AddCard(2, Zone.OTHER, round=1), CorrectCard(4, "8"))
        over_and_back(s, *self.SIXTEEN, nine, way=way, meanwhile=said)
        assert s.cards_seen == 5 and labels(s.other_cards) == ["2"] and labels(s.dealer_cards) == ["10", "8"]
        play(s, NewRound(300.0))
        assert s.past_rounds()[0].moves[0].counted is Action.SURRENDER

    def test_the_rules_of_the_round_are_those_of_now(self, way):
        s = play(screen(), *self.SIXTEEN, NewRound(50.0))
        s.set_rules(self.LATE)
        twice = ((11, 1),) if way == BIT_BY_BIT else ()
        play(s, *[seen(11, "10")][: len(twice)], RoundGoesOn((1, 2, 3), twice))
        play(s, ReportAction(Action.SURRENDER))
        (now,) = s.my_rounds()
        assert now.hands == (Played((10, 6), surrendered=True),)

    def test_a_round_that_i_had_ended_stays_over(self, way):
        s = play(screen(), *self.SIXTEEN, StartNewRound())
        over_and_back(s, *self.SIXTEEN, way=way)
        assert [round_labels(r) for r in s.past_rounds()] == [(["10"], [["10", "6"]], [])]
        assert s.round == 2 and not s.cards_on_table and s.cards_seen == 3

    def test_also_if_i_ended_it_while_it_was_coming_back(self, way):
        s = play(screen(), *self.SIXTEEN, NewRound(50.0))
        twice = ((11, 1), (12, 2), (13, 3)) if way == BIT_BY_BIT else ()
        if twice:
            play(s, seen(11, "10"), StartNewRound(), seen(12, "10", Zone.DEALER), seen(13, "6", joins=11))
        else:
            play(s, AddCard(3, Zone.OTHER), StartNewRound())
        play(s, RoundGoesOn((1, 2, 3), twice), *(CardRetracted(i) for i, _ in twice))
        others = [] if twice else ["3"]
        assert [round_labels(r) for r in s.past_rounds()] == [(["10"], [["10", "6"]], others)]
        assert s.round == 2 and not s.cards_on_table and s.cards_seen == 3 + len(others)

    def test_it_is_still_known_under_its_first_numbers(self, way):
        """The money finds its bet by them."""
        s = play(screen(), *self.SIXTEEN)
        (before,) = s.my_rounds()
        over_and_back(s, *self.SIXTEEN, way=way)
        (now,) = s.my_rounds()
        assert now.ids == before.ids + ((101, 103) if way == BIT_BY_BIT else ())


class TestEveryRoundHasNumbersOfItsOwn:
    """The money tells the rounds apart by the numbers of my cards, so no two rounds may share one."""

    THREE = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1))
    TABLE = (*THREE, seen(4, "8", Zone.DEALER))
    ANOTHER = (*THREE[:2], seen(3, "5", joins=1))

    def has_rounds_of_its_own(self, s, number):
        rounds = [set(r.ids) for r in s.my_rounds()]
        return len(rounds) == number == len(s.my_rounds()) and sum(map(len, rounds)) == len(
            set().union(*rounds)
        )

    def test_a_new_watch_uses_none_that_cards_had_while_a_window_went_away(self):
        s = over_and_back(play(screen(), *self.TABLE), *self.TABLE, way=BIT_BY_BIT, second=4)
        play(s, NewRound(70.0))
        s.first_look([])
        play(s, *self.ANOTHER)
        assert self.has_rounds_of_its_own(s, 2)

    def test_nor_any_of_a_round_that_i_have_taken_back(self):
        s = play(screen(), *self.TABLE, NewRound(5.0), seen(5, "8"))
        gone = s.my_rounds()[-1]
        play(s, Undo())
        s.first_look([])
        play(s, *self.ANOTHER)
        assert set(gone.ids).isdisjoint(s.my_rounds()[-1].ids)

    @pytest.mark.parametrize(
        ("before", "now", "guess"), [((), ANOTHER, True), ((NewRound(5.0),), THREE, False)]
    )
    def test_whatever_i_say_about_the_round_and_take_back_again(self, before, now, guess):
        s = play(screen(), *self.TABLE, *before)
        s.first_look(now)
        assert isinstance(s.questions()[0], RoundQuestion)
        assert self.has_rounds_of_its_own(s, 1 if guess else 2)
        for same in (False, True, False):
            assert self.has_rounds_of_its_own(play(s, AnswerRound(same)), 1 if same else 2)
            play(s, Undo())


class TestTheNumbersOnTheTable:
    """The purse knows a round by them, also if I have no card in it yet."""

    TABLE = (seen(1, "10", Zone.OTHER), seen(2, "9"), seen(3, "6", Zone.DEALER))

    def test_they_are_in_the_order_of_the_deal(self):
        assert play(screen(), *self.TABLE).numbers_on_table == (1, 2, 3)

    def test_there_are_none_between_rounds(self):
        assert play(screen(), *self.TABLE, NewRound(5.0)).numbers_on_table == ()

    def test_a_card_keeps_those_that_it_has_had(self):
        s = over_and_back(play(screen(), *self.TABLE), *self.TABLE, way=BIT_BY_BIT)
        assert s.numbers_on_table == (1, 101, 2, 102, 3, 103)
        s.first_look(self.TABLE)
        assert s.numbers_on_table[0] == 1 and {2, 3} < set(s.numbers_on_table)

    def test_what_is_no_card_has_none(self):
        assert play(screen(), *self.TABLE, CorrectCard(1, None)).numbers_on_table == (2, 3)

    def test_another_shoe_changes_nothing(self):
        s = play(screen(), *self.TABLE, ShuffleSeen(4.0, needs_confirmation=True), AnswerShuffle(True))
        assert s.shoe == 2 and s.numbers_on_table == (1, 2, 3)


class TestWhatIsSaidOfACardThatIsCountedTwice:
    TABLE = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "6", joins=1))
    TWICE = ((11, 1), (13, 3), (12, 2))

    def over_and_back(self, *meanwhile, typed=()):
        s = play(screen(), *self.TABLE[:2], *typed, self.TABLE[2])
        play(s, NewRound(50.0), seen(11, "10"), seen(13, "6", joins=11), *meanwhile)
        play(s, seen(12, "10", Zone.DEALER), RoundGoesOn((1, 2, 3), self.TWICE))
        return play(s, *(CardRetracted(i) for i, _ in self.TWICE))

    def test_another_name_is_kept(self):
        s = self.over_and_back(CorrectCard(13, "5"))
        assert cards_of(s) == [("10", "5")] and s.cards_seen == 3

    def test_another_name_tells_that_it_is_one_that_i_had_typed(self):
        assert self.over_and_back(typed=[AddCard(5, Zone.PLAYER)]).cards_seen == 4
        s = self.over_and_back(CorrectCard(13, "5"), typed=[AddCard(5, Zone.PLAYER)])
        assert cards_of(s) == [("10", "5")] and s.cards_seen == 3

    def test_that_it_is_none_only_means_that_it_was_counted_already(self):
        s = self.over_and_back(CorrectCard(13, None))
        assert cards_of(s) == [("10", "6")] and s.cards_seen == 3

    def test_undo_of_the_second_count_changes_nothing(self):
        s = self.over_and_back(Undo())
        assert cards_of(s) == [("10", "6")] and s.cards_seen == 3

    def test_an_answer_about_a_typed_card_is_kept(self):
        s = play(screen(), seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "8", Zone.OTHER), NewRound(50.0))
        play(s, AddCard(8, Zone.OTHER), seen(13, "8", Zone.OTHER))
        assert [q.card_id for q in same_card_questions(s)] == [13]
        play(s, AnswerSameCard(13, True), seen(11, "10"), seen(12, "9", Zone.DEALER))
        play(s, RoundGoesOn((1, 2, 3), self.TWICE), *(CardRetracted(i) for i, _ in self.TWICE))
        assert labels(s.other_cards) == ["8"] and s.cards_seen == 3 and not same_card_questions(s)


@pytest.mark.parametrize("way", [AT_ONCE, BIT_BY_BIT])
class TestACoveredTableAndCardsThatWereTyped:
    """A card under a window is typed in. Then the table seems cleared and comes back: it still counts once."""

    TWO = (seen(1, "10"), seen(2, "6", Zone.DEALER))
    THREE = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "5", joins=1))

    def test_it_goes_along_with_its_round(self, way):
        s = play(screen(), *self.TWO, AddCard(9, Zone.PLAYER))
        over_and_back(s, *self.TWO, way=way)
        assert s.cards_seen == 3 and cards_of(s) == [("10", "9")]
        assert not s.past_rounds() and len(s.my_rounds()) == 1

    def test_and_is_the_one_that_shows_after_that(self, way):
        s = play(screen(), *self.TWO, AddCard(9, Zone.PLAYER))
        play(over_and_back(s, *self.TWO, way=way), seen(200, "9", joins=1))
        assert s.cards_seen == 3 and cards_of(s) == [("10", "9")]

    def test_or_that_shows_while_the_others_come_back(self, way):
        s = play(screen(), *self.TWO, AddCard(9, Zone.PLAYER), NewRound(50.0))
        nine = seen(60, "9", joins=1)
        if way == AT_ONCE:
            play(s, RoundGoesOn((1, 2)), nine)
        else:
            play(s, seen(11, "10"), replace(nine, joins=11), seen(12, "6", Zone.DEALER))
            play(s, RoundGoesOn((1, 2, 60), ((11, 1), (12, 2))), CardRetracted(11), CardRetracted(12))
        assert s.cards_seen == 3 and cards_of(s) == [("10", "9")] and not s.past_rounds()

    def test_a_card_that_was_on_the_table_before_is_not_the_typed_one(self, way):
        s = play(screen(), *self.TWO, AddCard(10, Zone.PLAYER))
        over_and_back(s, *self.TWO, way=way)
        assert s.cards_seen == 3 and cards_of(s) == [("10", "10")]

    def test_one_that_had_been_found_is_not_counted_twice(self, way):
        nine = seen(3, "9", joins=1)
        s = play(screen(), *self.TWO, AddCard(9, Zone.PLAYER), nine)
        over_and_back(s, *self.TWO, nine, way=way)
        assert s.cards_seen == 3 and cards_of(s) == [("10", "9")]

    def test_an_answer_about_it_is_kept(self, way):
        table = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "8", Zone.OTHER))
        s = play(screen(), *table[:2], AddCard(8, Zone.OTHER), table[2])
        play(s, AnswerSameCard(3, True))
        over_and_back(s, *table, way=way)
        assert s.cards_seen == 3 and not same_card_questions(s)

    def test_a_question_about_it_stays_until_it_is_answered(self, way):
        table = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "8", Zone.OTHER))
        s = play(screen(), *table[:2], AddCard(8, Zone.OTHER), table[2])
        over_and_back(s, *table, way=way)
        assert s.cards_seen == 4
        assert [q.card_id for q in same_card_questions(s)] == [3]
        play(s, AnswerSameCard(3, True))
        assert s.cards_seen == 3

    def test_of_two_equal_cards_it_stays_the_one_that_it_was(self, way):
        table = (seen(1, "5", Zone.DEALER), seen(2, "5", Zone.DEALER))
        s = play(screen(), table[0], AddCard(5, Zone.DEALER), table[1])
        play(s, AnswerSameCard(2, True))
        over_and_back(s, *table, way=way)
        assert s.cards_seen == 2 and not same_card_questions(s)

    def test_also_after_the_table_was_chosen_again(self, way):
        table = (seen(1, "9"), seen(2, "2"))
        s = play(screen(), table[0], AddCard(2, Zone.PLAYER), table[1])
        play(s, AnswerSameCard(2, True))
        s.first_look(table)
        over_and_back(s, *table, way=way)
        assert s.cards_seen == 2 and cards_of(s) == [("9", "2")]

    def test_and_for_a_card_that_came_back_into_sight_after_that(self, way):
        nine = seen(3, "9", joins=1)
        s = play(screen(), *self.TWO, AddCard(9, Zone.PLAYER), nine)
        s.first_look(self.TWO)
        play(s, nine)  # it was covered when the table was chosen
        over_and_back(s, *self.TWO, nine, way=way)
        assert s.cards_seen == 3 and cards_of(s) == [("10", "9")]

    def test_one_in_a_split_hand_stays_in_it(self, way):
        table = (seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"))
        rest = (seen(4, "3", joins=1), seen(5, "10", joins=3))
        s = play(screen(), *table, HandsLayout(((1,), (3,))), *rest, HandsLayout(((1, 4), (3, 5))))
        play(s, AddCard(2, Zone.PLAYER, hand=1))
        over_and_back(s, *table, *rest, way=way)
        assert cards_of(s) == [("8", "3"), ("8", "10", "2")]
        assert s.cards_seen == 6 and len(s.my_rounds()) == 1

    def test_a_hole_card_does_not_become_the_up_card(self, way):
        s = play(screen(), *self.THREE, AddCard(10, Zone.DEALER))
        over_and_back(s, *self.THREE, way=way)
        assert labels(s.dealer_cards) == ["9", "10"] and s.dealer_up == 9 and s.cards_seen == 4

    def test_an_up_card_stays_the_up_card(self, way):
        table = (seen(1, "10"), seen(2, "9", joins=1), seen(3, "10", Zone.DEALER))
        s = play(screen(), table[0], AddCard(6, Zone.DEALER), *table[1:])
        over_and_back(s, *table, way=way)
        assert labels(s.dealer_cards) == ["6", "10"] and s.cards_seen == 4

    def test_twice_over(self, way):
        s = play(screen(), *self.THREE, AddCard(10, Zone.DEALER))
        over_and_back(s, *self.THREE, way=way)
        over_and_back(s, *self.THREE, way=way, second=200)
        assert labels(s.dealer_cards) == ["9", "10"] and s.cards_seen == 4 and not s.past_rounds()

    def test_the_cards_that_i_type_because_they_are_covered_count_once(self, way):
        typed = AddCard(10, Zone.PLAYER), AddCard(9, Zone.DEALER), AddCard(5, Zone.PLAYER)
        s = over_and_back(play(screen(), *self.THREE), *self.THREE, way=way, meanwhile=typed)
        assert s.cards_seen == 3 and cards_of(s) == [("10", "5")] and labels(s.dealer_cards) == ["9"]
        assert not s.past_rounds()

    def test_a_card_that_i_type_twice_counts_once(self, way):
        nine = seen(3, "9", joins=1)
        s = play(screen(), *self.TWO, AddCard(9, Zone.PLAYER), nine)
        over_and_back(s, *self.TWO, nine, way=way, meanwhile=(AddCard(9, Zone.PLAYER),))
        assert s.cards_seen == 3 and cards_of(s) == [("10", "9")]

    def test_one_that_had_been_misread_is_found_when_i_put_the_screen_right(self, way):
        misread = seen(3, "6", joins=1)
        s = play(screen(), *self.TWO, AddCard(9, Zone.PLAYER), misread)
        assert s.cards_seen == 4
        over_and_back(s, *self.TWO, misread, way=way, meanwhile=(CorrectCard(3, "9"),))
        assert s.cards_seen == 3 and cards_of(s) == [("10", "9")]

    def test_a_card_that_i_type_because_it_came_behind_the_cover_counts(self, way):
        s = play(screen(), *self.THREE)
        over_and_back(s, *self.THREE, way=way, meanwhile=(AddCard(2, Zone.PLAYER),))
        assert s.cards_seen == 4 and cards_of(s) == [("10", "5", "2")]
        play(s, seen(200, "2", joins=3))
        assert s.cards_seen == 4 and cards_of(s) == [("10", "5", "2")]


class TestACardThatChangesItsPlace:
    """The screen takes a card back and reports it again under its number: it is another player's, or the first of the
    next round. It is still the same card, so what the user has said about it holds.
    """

    TABLE = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", needs_confirmation=True))
    ELSEWHERE = CardRetracted(3), seen(3, "6", Zone.OTHER, needs_confirmation=True)

    def moved(self, said):
        return play(screen(), *self.TABLE, CorrectCard(3, said), *self.ELSEWHERE)

    def test_it_counts_once_and_there(self):
        s = play(screen(), *self.TABLE, *self.ELSEWHERE)
        assert labels(s.other_cards) == ["6"] and cards_of(s) == [("10",)] and s.cards_seen == 3

    def test_a_corrected_card_stays_corrected(self):
        s = self.moved("5")
        assert labels(s.other_cards) == ["5"] and cards_of(s) == [("10",)]
        assert s.unseen == remove_cards(EIGHT, (10, 9, 5))

    def test_what_has_been_answered_is_not_asked_again(self):
        s = self.moved("6")
        assert labels(s.other_cards) == ["6"] and s.questions() == ()

    def test_what_is_no_card_stays_none(self):
        s = self.moved(None)
        assert s.other_cards == () and s.cards_seen == 2

    def test_also_if_it_changes_its_place_once_more(self):
        s = play(self.moved("5"), CardRetracted(3), seen(3, "6"))
        assert cards_of(s) == [("10", "5")] and s.other_cards == ()

    def test_it_keeps_its_turn(self):
        """The 5 came before the 4, so I hit a 15 and not a 14."""
        s = play(screen(), seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "5", Zone.OTHER), seen(4, "4"))
        play(s, CardRetracted(3), seen(3, "5", joins=1), NewRound(9.0))
        assert [d.query.cards for _, d in s.collect_decisions()] == [(10, 5), (10, 5, 4)]

    def test_what_was_read_last_holds(self):
        s = play(screen(), *self.TABLE, CardRelabelled(3, "8"), CardRetracted(3), seen(3, "6", Zone.OTHER))
        assert labels(s.other_cards) == ["6"]

    def test_undo_takes_it_back_as_one_card(self):
        s = play(screen(), *self.TABLE, *self.ELSEWHERE, Undo())
        assert s.cards_seen == 2 and s.other_cards == ()
        assert play(s, Undo()).dealer_cards == ()

    def test_one_that_i_had_taken_back_counts_at_its_right_place(self):
        s = play(screen(), *self.TABLE, Undo(), *self.ELSEWHERE)
        assert cards_of(s) == [("10",)] and labels(s.other_cards) == ["6"]

    def test_a_card_added_by_hand_may_be_that_one(self):
        s = play(screen(), *self.TABLE, CorrectCard(3, "5"), AddCard(5, Zone.OTHER), *self.ELSEWHERE)
        assert [q.card_id for q in same_card_questions(s)] == [3]

    def test_but_not_one_that_was_added_where_it_lay_before(self):
        s = play(screen(), *self.TABLE[:2], AddCard(6, Zone.PLAYER), self.TABLE[2])
        assert s.cards_seen == 3
        play(s, *self.ELSEWHERE)
        assert cards_of(s) == [("10", "6")] and labels(s.other_cards) == ["6"] and s.cards_seen == 4

    def test_in_a_round_that_i_have_ended_it_changes_there(self):
        s = play(screen(), *self.TABLE, StartNewRound(), *self.ELSEWHERE)
        assert [round_labels(r) for r in s.past_rounds()] == [(["9"], [["10"]], ["6"])]
        assert s.cards_seen == 3 and not s.cards_on_table

    def test_when_watching_begins(self):
        s = screen()
        s.first_look([*self.TABLE, *self.ELSEWHERE])
        assert labels(s.other_cards) == ["6"] and cards_of(s) == [("10",)] and s.cards_seen == 3

    def test_when_the_table_is_chosen_again(self):
        s = play(screen(), *self.TABLE, CorrectCard(3, "5"))
        s.first_look([*self.TABLE, seen(4, "8", Zone.OTHER), CardRetracted(4), seen(4, "8"), *self.ELSEWHERE])
        assert labels(s.other_cards) == ["5"] and cards_of(s) == [("10", "8")] and s.cards_seen == 4


class TestACardThatWasCountedTooEarly:
    """It was taken for a card of the last round, but it is the first one of the next."""

    TABLE = (
        seen(1, "10"),
        seen(2, "9", Zone.DEALER),
        seen(3, "6", joins=1),
        seen(4, "8", Zone.DEALER),
        seen(5, "6", Zone.OTHER),
    )
    NEXT = CardRetracted(5), NewRound(9.0), seen(5, "6", Zone.OTHER)

    def test_it_counts_in_the_next_round(self):
        s = play(screen(), *self.TABLE, *self.NEXT)
        assert s.round == 2 and labels(s.other_cards) == ["6"] and s.cards_seen == 5
        assert [round_labels(r) for r in s.past_rounds()] == [(["9", "8"], [["10", "6"]], [])]

    def test_with_what_was_said_about_it(self):
        s = play(screen(), *self.TABLE, CorrectCard(5, "5"), *self.NEXT)
        assert s.round == 2 and labels(s.other_cards) == ["5"]
        play(s, Shuffle(), Undo())
        assert labels(s.other_cards) == ["5"]

    def test_also_if_the_shoe_was_shuffled_in_between(self):
        s = play(screen(), *self.TABLE, CorrectCard(5, "5"), *self.NEXT[:2], ShuffleSeen(9.5), self.NEXT[2])
        assert s.shoe == 2 and labels(s.other_cards) == ["5"] and s.cards_seen == 1

    def test_undo_takes_it_back_with_what_was_said(self):
        s = play(screen(), *self.TABLE, CorrectCard(5, "5"), *self.NEXT, Undo())
        assert s.round == 2 and s.cards_seen == 4
        play(s, Undo())
        assert s.round == 1 and s.cards_seen == 4 and s.other_cards == ()

    def test_a_card_that_i_typed_for_it_stays_in_its_round(self):
        s = play(screen(), *self.TABLE, AddCard(6, Zone.OTHER), AnswerSameCard(5, True), *self.NEXT)
        assert [round_labels(r) for r in s.past_rounds()] == [(["9", "8"], [["10", "6"]], ["6"])]
        assert labels(s.other_cards) == ["6"] and s.cards_seen == 6


def test_a_new_deal_with_the_same_cards_is_another_round():
    s = play(screen(Rules(surrender="late")), seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "6"))
    play(s, ReportAction(Action.SURRENDER), NewRound(5.0))
    play(s, seen(4, "10"), seen(5, "10", Zone.DEALER), seen(6, "6"))
    assert [r.hands for r in s.my_rounds()] == [(Played((10, 6), surrendered=True),), (Played((10, 6)),)]


class TestLookingAgainWithCardsThatTheScreenCannotSee:
    """The screen misses cards, the user types them in, and then the table is chosen again. That those cards are
    not there to be seen is no sign that it is another round.
    """

    HIDDEN = (AddCard(1, Zone.DEALER), AddCard(4, Zone.DEALER), AddCard(5, Zone.DEALER))

    @pytest.mark.parametrize(("same", "counted"), [(True, 4), (False, 5)])
    def test_it_is_asked_and_until_then_nothing_counts_twice(self, same, counted):
        s = play(screen(), seen(1, "6", Zone.OTHER), *self.HIDDEN)
        s.first_look([seen(1, "6", Zone.OTHER)])
        assert round_questions(s) and s.cards_seen == 4
        play(s, AnswerRound(same))
        assert s.cards_seen == counted

    def test_a_card_that_cannot_be_seen_is_not_taken_for_one_that_has_just_been_dealt(self):
        s = play(screen(), seen(1, "10"), AddCard(7, Zone.PLAYER), AddCard(9, Zone.DEALER))
        s.first_look([seen(1, "10"), seen(2, "4")])
        assert s.cards_seen == 4  # also before the question is answered
        if round_questions(s):
            play(s, AnswerRound(True))
        assert [sorted(hand) for hand in cards_of(s)] == [["10", "4", "7"]]
        assert labels(s.dealer_cards) == ["9"] and s.cards_seen == 4

    def test_two_found_cards_are_proof_enough(self):
        s = play(screen(), seen(1, "10"), seen(2, "6", Zone.DEALER), AddCard(9, Zone.PLAYER))
        s.first_look([seen(1, "10"), seen(2, "6", Zone.DEALER)])
        assert not round_questions(s) and s.cards_seen == 3

    def test_cards_that_were_typed_because_it_was_manual_mode_say_what_they_did_before(self):
        s = play(manual(), 10, AddCard(6, Zone.DEALER), 9)
        s.set_manual(False)
        s.first_look([seen(1, "2"), seen(2, "3", Zone.DEALER)])
        assert not round_questions(s) and s.cards_seen == 5


class TestAddedCardsAndASplit:
    def split(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"))
        return play(s, HandsLayout(((1,), (3,))))

    def test_a_card_added_to_the_hand_being_played_does_not_join_the_hands(self):
        s = play(self.split(), AddCard(5))
        play(s, seen(4, "9", joins=3), HandsLayout(((1,), (3, 4))))
        assert cards_of(s) == [("8", "5"), ("8", "9")]

    def test_nor_does_one_added_to_the_other_hand(self):
        s = play(self.split(), AddCard(2, Zone.PLAYER, hand=1))
        play(s, seen(4, "9", joins=1), HandsLayout(((1, 4), (3,))))
        assert cards_of(s) == [("8", "9"), ("8", "2")]

    def test_a_card_of_the_pair_that_was_typed_in_does_not_stop_the_split(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), AddCard(8, Zone.PLAYER))
        play(s, seen(3, "3", joins=1), HandsLayout(((1,), (3,))))
        assert len(cards_of(s)) == 2


class TestARoundThatWasEmptiedByHand:
    """Its only card was a misreading. The rounds after it keep their numbers."""

    def three_rounds(self):
        s = play(screen(), seen(1, "K", Zone.OTHER), NewRound(1.0))
        play(s, seen(2, "10"), seen(3, "10", Zone.DEALER), seen(4, "9"), seen(5, "7", Zone.DEALER))
        play(s, NewRound(2.0))
        return s

    def test_it_stays_a_round(self):
        s = play(self.three_rounds(), CorrectCard(1, None))
        assert [p.number for p in s.past_rounds()] == [2, 1]
        assert s.past_rounds()[1].others == ()
        assert s.round == 3

    def test_so_the_round_after_it_is_still_logged(self):
        s = self.three_rounds()
        assert [d.round for _, d in s.collect_decisions()] == [2]
        play(s, CorrectCard(1, None), seen(6, "10"), seen(7, "9", Zone.DEALER), seen(8, "8"), NewRound(3.0))
        assert [d.round for _, d in s.collect_decisions()] == [3]

    def test_the_right_card_can_be_put_in(self):
        s = play(self.three_rounds(), CorrectCard(1, None), AddCard(5, Zone.OTHER, round=1))
        assert round_labels(s.past_rounds()[1]) == ([], [], ["5"])


class TestASplitThatIsPutRight:
    """The hands were split. A card of the pair that is corrected later does not make them one hand again."""

    DEALT = (
        *(8, 10, 8, ReportAction(Action.SPLIT), 10, ReportAction(Action.STAND)),
        *(9, ReportAction(Action.STAND), 7, StartNewRound()),
    )

    def test_a_changed_card_stays_in_its_hand(self):
        s = play(manual(), *self.DEALT)
        play(s, CorrectCard(s.past_rounds()[0].hands[0][0].card_id, "7"))
        assert round_labels(s.past_rounds()[0])[1] == [["7", "10"], ["8", "9"]]

    def test_a_removed_card_leaves_two_hands(self):
        s = play(manual(), *self.DEALT)
        play(s, CorrectCard(s.past_rounds()[0].hands[1][0].card_id, None))
        assert round_labels(s.past_rounds()[0])[1] == [["8", "10"], ["9"]]
