"""Surrender and double: two moves that the cards do not always show."""

import pytest

from blackjack_coach.app.money import Bankroll, Played
from blackjack_coach.app.session import price_decisions
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    Advice,
    CardRelabelled,
    CardRetracted,
    HandsLayout,
    MoveView,
    NewRound,
    NextHand,
    ReportAction,
    RoundGoesOn,
    Rules,
    SayMove,
    Shuffle,
    StartNewRound,
    Undo,
    Zone,
)

from .test_session import NO_DEALER, manual, play, screen, seen

LATE = Rules(surrender="late")
H17_LATE = Rules(surrender="late", hit_soft_17=True)


def answer(q, best, evs):
    return Advice(q, best, evs, (0.1,) * 10, 0.5, NO_DEALER)


def told(session, best, **kw):
    """The panel shows ``best`` as the move to make with the cards as they are now."""
    session.hand_views(lambda q: answer(q, best, {best: 0.1, Action.STAND: 0.0}), **kw)


def asked(session, best, said=None):
    """Test me: the panel keeps ``best`` to itself until I have ``said`` what I would do."""
    told(session, best, said={0: said})


def priced(session, evs=None, rules=LATE):
    """What the log would get, with an engine that values every move at a fixed number."""
    evs = evs or {Action.STAND: -0.5, Action.SURRENDER: -0.4, Action.HIT: -0.6, Action.DOUBLE: -0.9}
    drafts = [d for _, d in session.collect_decisions()]
    return price_decisions(
        drafts, lambda q: answer(q, max(evs, key=evs.__getitem__), evs), rules, shoe=1, now=0.0
    )


def dealer(value):
    return AddCard(value, Zone.DEALER)


def hands(session):
    return session.my_rounds()[-1].hands


def sixteen(rules=LATE, up=10, advised=None):
    """I hold 16, the dealer shows ``up``, and the panel has said what to do."""
    s = play(manual(rules), 10, dealer(up), 6)
    if advised is not None:
        told(s, advised)
    return s


class TestSurrenderThatTheDealerProves:
    def test_the_dealer_would_have_had_to_draw_if_i_were_still_in(self):
        s = play(sixteen(), dealer(5), StartNewRound())
        assert hands(s) == (Played((10, 6), surrendered=True),)
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.SURRENDER, "inferred")]

    def test_a_soft_17_that_the_dealer_must_hit(self):
        s = play(sixteen(H17_LATE, up=6), dealer(1), StartNewRound())
        assert hands(s)[0].surrendered

    def test_a_soft_17_that_the_dealer_stands_on(self):
        s = play(sixteen(LATE, up=6), dealer(1), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_a_hidden_card_that_was_never_entered_proves_nothing(self):
        s = play(sixteen(), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_not_at_a_table_without_surrender(self):
        s = play(sixteen(Rules()), dealer(5), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_a_reported_stand_is_not_argued_with(self):
        s = play(sixteen(), ReportAction(Action.STAND), dealer(5), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_a_hand_that_was_hit_cannot_have_been_surrendered(self):
        s = play(manual(LATE), 10, dealer(10), 2, 4, dealer(5), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_a_blackjack_is_not_surrendered(self):
        s = play(manual(LATE), 10, dealer(6), 1, dealer(5), StartNewRound())
        assert not hands(s)[0].surrendered


class TestSurrenderThatWasAdvised:
    def test_the_cards_fit_both_so_the_advice_counts(self):
        s = play(sixteen(advised=Action.SURRENDER), dealer(9), StartNewRound())
        assert hands(s) == (Played((10, 6), surrendered=True),)
        assert [(r.chosen, r.ev_loss) for r in priced(s)] == [(Action.SURRENDER, 0.0)]

    def test_and_so_does_advice_to_stand(self):
        s = play(sixteen(advised=Action.STAND), dealer(9), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_without_any_advice_it_was_a_stand(self):
        s = play(sixteen(), dealer(9), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_a_reported_stand_beats_the_advice(self):
        s = sixteen(advised=Action.SURRENDER)
        play(s, ReportAction(Action.STAND), dealer(9), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_a_stand_said_after_the_dealer_turned_over_beats_the_advice(self):
        s = sixteen(advised=Action.SURRENDER)
        play(s, dealer(9), ReportAction(Action.STAND), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_advice_to_stand_leaves_a_dealer_who_stops_short_unexplained(self):
        """A card of his is probably missing. The round is left out of the money, as before."""
        s = play(sixteen(advised=Action.STAND), dealer(5), StartNewRound())
        assert not hands(s)[0].surrendered

    def test_one_move_is_logged_when_it_is_said_after_the_dealer_turned_over(self):
        s = play(sixteen(), dealer(9), ReportAction(Action.SURRENDER), StartNewRound())
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.SURRENDER, "reported")]


def eleven(advised):
    s = play(manual(), 6, dealer(6), 5)
    told(s, advised)
    return s


class TestDoubleWithTheCardUpright:
    def test_advised_it_counts_as_a_double(self):
        s = play(eleven(Action.DOUBLE), 9, dealer(10), dealer(7), StartNewRound())
        assert hands(s) == (Played((6, 5, 9), doubled=True),)
        assert [(r.cards, r.chosen) for r in priced(s)] == [((6, 5), Action.DOUBLE)]

    def test_not_advised_it_counts_as_a_hit_and_a_stand(self):
        s = play(eleven(Action.HIT), 2, dealer(10), dealer(7), StartNewRound())
        assert not hands(s)[0].doubled
        # Even where standing on what came was so bad that a double would explain it better.
        got = priced(s, {Action.HIT: 0.1, Action.STAND: -0.8, Action.DOUBLE: -0.1})
        assert [r.chosen for r in got] == [Action.HIT, Action.STAND]

    def test_a_doubled_hand_that_busts(self):
        s = play(manual(), 6, dealer(6), 6)
        told(s, Action.DOUBLE)
        play(s, 10, dealer(10), StartNewRound())
        assert hands(s) == (Played((6, 6, 10), doubled=True),)

    def test_a_reported_hit_beats_the_advice(self):
        s = eleven(Action.DOUBLE)
        play(s, ReportAction(Action.HIT), 2, dealer(10), dealer(7), StartNewRound())
        assert not hands(s)[0].doubled

    def test_a_hand_that_took_two_cards_was_not_doubled(self):
        s = play(eleven(Action.DOUBLE), 2, 3, dealer(10), dealer(7), StartNewRound())
        assert not hands(s)[0].doubled

    def test_not_after_a_split_where_that_is_not_allowed(self):
        s = play(manual(), 6, dealer(6), 6, ReportAction(Action.SPLIT))
        play(s, 5)
        told(s, Action.DOUBLE)
        play(s, 9, NextHand(), 10, dealer(10), dealer(7), StartNewRound())
        assert [h.doubled for h in hands(s)] == [False, False]
        assert s.past_rounds()[0].moves == ()

    def das_split(self, first_advice, second_advice):
        """Two eights, split at a table that lets me double after that."""
        s = play(manual(Rules(double_after_split=True)), 8, dealer(6), 8, ReportAction(Action.SPLIT))
        play(s, 3)
        told(s, first_advice)
        play(s, 10, 3)  # 21 ends the first hand, so the next card goes to the second
        told(s, second_advice)
        return play(s, 9, dealer(10), dealer(7), StartNewRound())

    def test_each_hand_after_a_split_is_read_by_itself(self):
        s = self.das_split(Action.DOUBLE, Action.HIT)
        assert [h.doubled for h in hands(s)] == [True, False]
        assert [(m.hand, m.counted) for m in s.past_rounds()[0].moves] == [
            (0, Action.DOUBLE),
            (1, Action.HIT),
        ]
        got = priced(
            s,
            {Action.SPLIT: 0.5, Action.DOUBLE: 0.4, Action.HIT: 0.3, Action.STAND: -0.5},
            Rules(double_after_split=True),
        )
        assert [(r.hand, r.chosen) for r in got] == [
            (0, Action.SPLIT),
            (0, Action.DOUBLE),
            (1, Action.HIT),
            (1, Action.STAND),
        ]

    def test_a_double_that_was_reported_can_be_taken_back(self):
        s = play(
            eleven(Action.DOUBLE), 2, ReportAction(Action.DOUBLE), dealer(10), dealer(7), StartNewRound()
        )
        assert hands(s)[0].doubled
        play(s, SayMove(1, 0, Action.HIT))
        assert not hands(s)[0].doubled
        assert [(r.cards, r.chosen) for r in priced(s)] == [((6, 5), Action.HIT), ((6, 5, 2), Action.STAND)]

    def test_a_table_that_lays_doubles_on_their_side_shows_that_an_upright_card_was_a_hit(self):
        s = play(screen(), seen(1, "5"), seen(2, "10", Zone.DEALER), seen(3, "6"))
        play(s, seen(4, "9", turned=True), seen(5, "7", Zone.DEALER), NewRound(6.0))
        play(s, seen(11, "6"), seen(12, "10", Zone.DEALER), seen(13, "5"))
        told(s, Action.DOUBLE)
        play(s, seen(14, "2"), seen(15, "7", Zone.DEALER), NewRound(16.0))
        assert [h.doubled for r in s.my_rounds() for h in r.hands] == [True, False]


class TestACardBeatsMyWord:
    """I have said what I did, and then the screen shows one more card on that hand."""

    FOURTEEN = (seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "4"))

    @pytest.mark.parametrize("said", [Action.STAND, Action.SURRENDER])
    def test_it_was_a_hit_then(self, said):
        s = play(screen(LATE), *self.FOURTEEN, ReportAction(said), seen(4, "2"))
        assert s.queries()[0].cards == (10, 4, 2)  # there is something to decide again
        play(s, seen(5, "7", Zone.DEALER), NewRound(9.0))
        assert hands(s) == (Played((10, 4, 2)),)
        assert [(r.cards, r.chosen, r.chosen_from) for r in priced(s)] == [
            ((10, 4), Action.HIT, "inferred"),
            ((10, 4, 2), Action.STAND, "inferred"),
        ]

    def test_also_when_the_dealer_has_turned_over_by_then(self):
        """The card was there before, and was seen late."""
        s = play(screen(LATE), *self.FOURTEEN, ReportAction(Action.SURRENDER), seen(5, "7", Zone.DEALER))
        play(s, seen(6, "2"), NewRound(9.0))
        assert hands(s) == (Played((10, 4, 2)),)
        assert [(r.cards, r.chosen) for r in priced(s)] == [((10, 4), Action.HIT)]

    def test_a_second_card_after_the_double_that_i_spoke_of(self):
        nine = seen(1, "5"), seen(2, "10", Zone.DEALER), seen(3, "4")
        s = play(screen(LATE), *nine, ReportAction(Action.DOUBLE), seen(4, "2"))
        assert hands(s) == (Played((5, 4, 2), doubled=True),) and not s.queries()
        play(s, seen(5, "3"))
        assert hands(s) == (Played((5, 4, 2, 3)),) and s.queries()[0].cards == (5, 4, 2, 3)
        play(s, seen(6, "7", Zone.DEALER), NewRound(9.0))
        assert [(r.cards, r.chosen) for r in priced(s)] == [
            ((5, 4), Action.HIT),
            ((5, 4, 2), Action.HIT),
            ((5, 4, 2, 3), Action.STAND),
        ]

    def test_a_double_that_lies_on_its_side_stays_one(self):
        nine = seen(1, "5"), seen(2, "10", Zone.DEALER), seen(3, "4")
        s = play(screen(LATE), *nine, seen(4, "2", turned=True), seen(5, "3"))
        assert hands(s)[0].doubled and not s.queries()

    def test_a_card_that_i_type_in_is_one_that_was_missed(self):
        """It says nothing about when it was dealt, and I had stood."""
        for s in (manual(LATE), screen(LATE)):
            play(s, *self.FOURTEEN, ReportAction(Action.STAND), AddCard(2, Zone.PLAYER))
            assert not s.queries()

    @pytest.mark.parametrize("make", [manual, screen])
    def test_but_no_card_was_missed_before_i_gave_up(self, make):
        """That can only be done with the first two."""
        s = play(make(LATE), *self.FOURTEEN, ReportAction(Action.SURRENDER), AddCard(5, Zone.PLAYER))
        assert hands(s) == (Played((10, 4, 5)),) and s.queries()[0].cards == (10, 4, 5)
        play(s, dealer(7), StartNewRound())
        assert settled(s) == 10.0
        assert [(r.cards, r.chosen) for r in priced(s)] == [((10, 4), Action.HIT), ((10, 4, 5), Action.STAND)]

    @pytest.mark.parametrize("make", [manual, screen])
    def test_nor_before_i_doubled(self, make):
        """It gives the hand one card. A second one shows that I have hit."""
        s = play(make(LATE), *self.FOURTEEN, ReportAction(Action.DOUBLE), AddCard(2, Zone.PLAYER))
        assert hands(s) == (Played((10, 4, 2), doubled=True),) and not s.queries()
        play(s, AddCard(3, Zone.PLAYER))
        assert hands(s) == (Played((10, 4, 2, 3)),) and s.queries()[0].cards == (10, 4, 2, 3)
        play(s, dealer(7), StartNewRound())
        assert settled(s) == 10.0
        assert [r.chosen for r in priced(s)] == [Action.HIT, Action.HIT, Action.STAND]

    def test_only_the_hand_that_gets_the_card(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1,), (3,))))
        play(s, seen(4, "10", joins=1), ReportAction(Action.STAND), seen(5, "3", joins=3))
        assert list(s.queries()) == [1]
        play(s, seen(6, "2", joins=3))
        assert list(s.queries()) == [1]
        play(s, seen(7, "2", joins=1))
        assert sorted(s.queries()) == [0, 1]


def did(*moves):
    return [ReportAction(move) for move in moves]


class TestASecondWord:
    """What I say last about the same cards is what I did. The first word was a slip, or I have changed my mind."""

    @pytest.mark.parametrize("first", [Action.SURRENDER, Action.HIT, Action.DOUBLE, Action.STAND])
    def test_i_stood_after_all(self, first):
        s = play(sixteen(), *did(first, Action.STAND))
        assert s.target is Zone.DEALER
        play(s, 6, 10, StartNewRound())
        assert hands(s) == (Played((10, 6)),) and settled(s) == 10
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.STAND, "reported")]

    @pytest.mark.parametrize("first", [Action.SURRENDER, Action.STAND, Action.DOUBLE])
    def test_i_hit_after_all(self, first):
        s = play(sixteen(), *did(first, Action.HIT))
        assert s.target is Zone.PLAYER
        play(s, 2, ReportAction(Action.STAND), 7, StartNewRound())
        assert hands(s) == (Played((10, 6, 2)),) and settled(s) == 10
        assert [(r.cards, r.chosen) for r in priced(s)] == [
            ((10, 6), Action.HIT),
            ((10, 6, 2), Action.STAND),
        ]

    @pytest.mark.parametrize("first", [Action.SURRENDER, Action.STAND, Action.HIT])
    def test_i_doubled_after_all(self, first):
        s = play(manual(LATE), 6, dealer(6), 5, *did(first, Action.DOUBLE), 9)
        assert s.target is Zone.DEALER
        play(s, 10, 7, StartNewRound())
        assert hands(s) == (Played((6, 5, 9), doubled=True),)
        assert [(r.cards, r.chosen, r.chosen_from) for r in priced(s)] == [
            ((6, 5), Action.DOUBLE, "reported")
        ]

    @pytest.mark.parametrize("first", [Action.HIT, Action.STAND, Action.DOUBLE])
    def test_i_gave_up_after_all(self, first):
        s = play(sixteen(), *did(first, Action.SURRENDER), StartNewRound())
        assert hands(s) == (Played((10, 6), surrendered=True),)
        assert [r.chosen for r in priced(s)] == [Action.SURRENDER]

    def test_i_split_after_all(self):
        s = play(manual(), 8, dealer(6), 8, *did(Action.HIT, Action.SPLIT), 3)
        assert [h.cards for h in hands(s)] == [(8, 3), (8,)]
        play(s, StartNewRound())
        assert [r.chosen for r in priced(s)][:1] == [Action.SPLIT]

    def test_also_on_the_screen(self):
        s = play(screen(LATE), seen(1, "6"), seen(2, "6", Zone.DEALER), seen(3, "5"))
        play(s, *did(Action.DOUBLE, Action.HIT), seen(4, "9"))
        assert s.hand_views(lambda q: None)[0].status == "playing"
        play(s, seen(5, "10", Zone.DEALER), seen(6, "7", Zone.DEALER), NewRound(9.0))
        assert hands(s) == (Played((6, 5, 9)),)

    def test_it_was_a_hit_says_the_card_that_had_been_taken_for_the_one_of_a_double(self):
        s = play(eleven(Action.DOUBLE), ReportAction(Action.DOUBLE), 2)
        assert s.target is Zone.DEALER
        play(s, ReportAction(Action.HIT))
        assert s.target is Zone.PLAYER and len(s.queries()) == 1
        play(s, 7, StartNewRound())
        assert hands(s) == (Played((6, 5, 2, 7)),)
        assert [(r.cards, r.chosen) for r in priced(s)] == [
            ((6, 5), Action.HIT),
            ((6, 5, 2), Action.HIT),
            ((6, 5, 2, 7), Action.STAND),
        ]

    def test_not_if_that_card_lies_on_its_side(self):
        s = play(screen(LATE), seen(1, "6"), seen(2, "6", Zone.DEALER), seen(3, "5"))
        play(s, seen(4, "9", turned=True), ReportAction(Action.HIT))
        assert hands(s) == (Played((6, 5, 9), doubled=True),)

    def test_to_stand_on_a_doubled_hand_says_nothing_new(self):
        s = play(eleven(Action.DOUBLE), ReportAction(Action.DOUBLE), 2, ReportAction(Action.STAND))
        assert hands(s) == (Played((6, 5, 2), doubled=True),) and s.target is Zone.DEALER

    def test_a_move_that_the_hand_does_not_have_changes_nothing(self):
        s = play(sixteen(), *did(Action.SURRENDER, Action.SPLIT), StartNewRound())
        assert hands(s) == (Played((10, 6), surrendered=True),)

    def test_the_same_word_twice_is_one_move(self):
        s = play(sixteen(), *did(Action.STAND, Action.STAND), 7, StartNewRound())
        assert [r.chosen for r in priced(s)] == [Action.STAND]

    def test_undo_brings_the_first_word_back(self):
        s = play(eleven(Action.HIT), *did(Action.DOUBLE, Action.HIT), Undo(), 9)
        assert hands(s) == (Played((6, 5, 9), doubled=True),)

    def test_only_the_hand_that_was_spoken_about_changes(self):
        s = play(manual(DAS_LATE), 8, dealer(6), 8, ReportAction(Action.SPLIT))
        play(s, 10, ReportAction(Action.STAND), 3)  # 18 and 11
        play(s, *did(Action.DOUBLE, Action.HIT), 2, StartNewRound())
        assert hands(s) == (Played((8, 10), from_split=True), Played((8, 3, 2), from_split=True))
        assert [(r.cards, r.chosen) for r in priced(s)] == [
            ((8, 8), Action.SPLIT),
            ((8, 10), Action.STAND),
            ((8, 3), Action.HIT),
            ((8, 3, 2), Action.STAND),
        ]

    def test_the_last_split_hand_can_be_opened_again(self):
        s = play(manual(DAS_LATE), 8, dealer(6), 8, ReportAction(Action.SPLIT))
        play(s, 10, ReportAction(Action.STAND), 5, *did(Action.STAND, Action.HIT), 7)
        assert [h.cards for h in hands(s)] == [(8, 10), (8, 5, 7)]

    def test_after_the_dealer_has_turned_over(self):
        s = play(sixteen(), *did(Action.SURRENDER), dealer(6), *did(Action.STAND), dealer(10))
        assert hands(s) == (Played((10, 6)),)


class TestAMoveThatTheTableDoesNotShow:
    """I have said what I do, and then did something else: no card came, or no second hand."""

    PAIR = (seen(1, "8"), seen(2, "10", Zone.DEALER), seen(3, "8"))

    @pytest.mark.parametrize("said", [Action.HIT, Action.DOUBLE])
    def test_without_a_card_i_stood(self, said):
        s = play(screen(LATE), seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "2"), ReportAction(said))
        play(s, seen(4, "7", Zone.DEALER), NewRound(9.0))
        assert hands(s) == (Played((10, 2)),)
        assert s.past_rounds()[0].moves == (MoveView(0, Action.STAND, Action.SURRENDER, assumed=True),)
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.STAND, "inferred")]

    def test_a_card_that_was_missed_shows_that_it_was_so_after_all(self):
        s = play(screen(LATE), seen(1, "10"), seen(2, "10", Zone.DEALER), seen(3, "2"))
        play(s, ReportAction(Action.HIT), seen(4, "7", Zone.DEALER), NewRound(9.0))
        play(s, AddCard(5, Zone.PLAYER, round=1))
        assert hands(s) == (Played((10, 2, 5)),)
        assert [(r.cards, r.chosen, r.chosen_from) for r in priced(s)] == [
            ((10, 2), Action.HIT, "reported"),
            ((10, 2, 5), Action.STAND, "inferred"),
        ]

    def test_as_long_as_the_dealer_has_not_played_the_card_may_still_come(self):
        """Nothing was seen of the end of this round, so there is only my word."""
        s = play(sixteen(), ReportAction(Action.HIT), StartNewRound())
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.HIT, "reported")]

    def test_a_pair_that_was_not_split_but_stood_on(self):
        s = play(screen(LATE), *self.PAIR, ReportAction(Action.SPLIT), seen(4, "7", Zone.DEALER))
        play(s, NewRound(9.0))
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.STAND, "inferred")]

    def test_a_pair_that_was_not_split_but_hit(self):
        s = play(screen(LATE), *self.PAIR, ReportAction(Action.SPLIT), seen(4, "3"))
        play(s, seen(5, "7", Zone.DEALER), NewRound(9.0))
        assert [(r.cards, r.chosen, r.chosen_from) for r in priced(s)] == [
            ((8, 8), Action.HIT, "inferred"),
            ((8, 8, 3), Action.STAND, "inferred"),
        ]

    def test_four_cards_do_not_show_that_i_did_not_split(self):
        """Then the split may have gone unnoticed."""
        s = play(screen(LATE), *self.PAIR, ReportAction(Action.SPLIT), seen(4, "3"), seen(5, "9"))
        play(s, seen(6, "7", Zone.DEALER), NewRound(9.0))
        first, *_ = priced(s)
        assert (first.chosen, first.chosen_from) == (Action.SPLIT, "reported")

    @pytest.mark.parametrize("said", [Action.HIT, Action.STAND, Action.DOUBLE, Action.SURRENDER])
    def test_a_pair_that_was_split_after_all(self, said):
        s = play(screen(LATE), *self.PAIR, ReportAction(said), HandsLayout(((1,), (3,))))
        play(s, seen(4, "10", joins=1), seen(5, "9", joins=3))
        assert len(s.queries()) == 2
        play(s, seen(6, "7", Zone.DEALER), NewRound(9.0))
        assert [(r.cards, r.chosen) for r in priced(s)] == [
            ((8, 8), Action.SPLIT),
            ((8, 10), Action.STAND),
            ((8, 9), Action.STAND),
        ]
        assert hands(s) == (Played((8, 10), from_split=True), Played((8, 9), from_split=True))

    def test_also_a_split_hand_that_i_had_said_i_stood_on(self):
        s = play(screen(AGAIN), *self.PAIR, HandsLayout(((1,), (3,))), seen(4, "8", joins=1))
        play(s, ReportAction(Action.STAND), HandsLayout(((1,), (4,), (3,))), seen(5, "3", joins=1))
        assert s.queries()[0].cards == (8, 3)
        play(s, seen(6, "7", Zone.DEALER), NewRound(9.0))
        assert [r.chosen for r in priced(s, rules=AGAIN)][:2] == [Action.SPLIT, Action.SPLIT]


#: A table where a hand can be split again and doubled after it.
AGAIN = Rules(double_after_split=True, max_split_hands=4)


class TestTheLeftHandIsSplitAgainAfterTheRightOneWasPlayed:
    """Then the right one is the third hand, and it had been the second when it was played."""

    SPLIT = (seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1,), (3,))))
    END = (seen(20, "10", Zone.DEALER), seen(21, "10", Zone.DEALER), NewRound(30.0))

    def test_a_double_that_was_advised_is_one_on_every_hand(self):
        s = play(screen(AGAIN), *self.SPLIT, seen(4, "3", joins=3))
        told(s, Action.DOUBLE)
        play(s, seen(5, "10", joins=3), seen(6, "8", joins=1), HandsLayout(((1,), (6,), (3, 4, 5))))
        play(s, seen(7, "2", joins=6))
        told(s, Action.DOUBLE)
        play(s, seen(8, "9", joins=6), seen(9, "5", joins=1), *self.END)
        assert [(h.cards, h.doubled) for h in hands(s)] == [
            ((8, 5), False),
            ((8, 2, 9), True),
            ((8, 3, 10), True),
        ]
        assert [(m.hand, m.counted) for m in s.past_rounds()[0].moves] == [
            (1, Action.DOUBLE),
            (2, Action.DOUBLE),
        ]
        assert [(r.hand, r.cards, r.chosen) for r in priced(s, rules=AGAIN)] == [
            (0, (8, 8), Action.SPLIT),
            (0, (8, 8), Action.SPLIT),
            (0, (8, 5), Action.STAND),
            (1, (8, 2), Action.DOUBLE),
            (2, (8, 3), Action.DOUBLE),
        ]

    def test_without_advice_every_hand_is_read_in_the_way_that_gives_up_less(self):
        """A card on 11 and then no more is a double, or a hit and a stand, also on the hand that was split."""
        s = play(screen(AGAIN), *self.SPLIT, seen(4, "3", joins=1), seen(5, "5", joins=1))
        play(s, seen(6, "3", joins=3), seen(7, "5", joins=3), *self.END)
        evs = {Action.STAND: -0.5, Action.HIT: 0.1, Action.DOUBLE: 0.5, Action.SPLIT: 0.6}
        assert [(r.hand, r.cards, r.chosen) for r in priced(s, evs, AGAIN)] == [
            (0, (8, 8), Action.SPLIT),
            (0, (8, 3), Action.DOUBLE),
            (1, (8, 3), Action.DOUBLE),
        ]

    def test_a_card_beats_my_word_about_the_hand_that_gets_it_only(self):
        s = play(screen(AGAIN), *self.SPLIT, seen(4, "9", joins=3), ReportAction(Action.STAND))
        play(s, seen(6, "8", joins=1), ReportAction(Action.SPLIT), HandsLayout(((1,), (6,), (3, 4))))
        play(s, seen(7, "10", joins=6), ReportAction(Action.STAND), seen(8, "5", joins=6))
        play(s, seen(9, "10", joins=1), *self.END)
        assert [(r.hand, r.cards, r.chosen) for r in priced(s, rules=AGAIN)][2:] == [
            (0, (8, 10), Action.STAND),
            (1, (8, 10), Action.HIT),
            (2, (8, 9), Action.STAND),
        ]


class TestTheBestMoveWasKeptFromMe:
    """Test me. What I have not been shown says nothing about what I did."""

    def test_two_cards_were_a_stand(self):
        s = sixteen()
        asked(s, Action.SURRENDER)
        play(s, dealer(9), StartNewRound())
        assert hands(s) == (Played((10, 6)),)
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.STAND, "inferred")]

    def test_unless_the_dealer_had_nobody_left_to_play_against(self):
        s = sixteen()
        asked(s, Action.STAND)
        play(s, dealer(5), StartNewRound())
        assert hands(s)[0].surrendered

    def test_one_more_card_was_a_hit_in_the_balance_and_in_the_log(self):
        s = play(manual(), 6, dealer(6), 5)
        asked(s, Action.DOUBLE)
        play(s, 9, dealer(10), dealer(7), StartNewRound())
        assert hands(s) == (Played((6, 5, 9)),)
        assert s.past_rounds()[0].moves == (MoveView(0, Action.HIT, Action.DOUBLE, assumed=True),)
        got = priced(s, {Action.HIT: 0.3, Action.STAND: 0.1, Action.DOUBLE: 0.6})
        assert [(r.cards, r.chosen) for r in got] == [((6, 5), Action.HIT), ((6, 5, 9), Action.STAND)]

    def test_also_while_the_maths_is_still_at_it(self):
        s = play(manual(), 6, dealer(6), 5)
        s.hand_views(lambda q: None, said={0: None})
        play(s, 9, dealer(10), dealer(7), StartNewRound())
        got = priced(s, {Action.HIT: 0.3, Action.STAND: 0.1, Action.DOUBLE: 0.6})
        assert [r.chosen for r in got] == [Action.HIT, Action.STAND]

    def test_after_my_answer_it_is_advice_like_any_other(self):
        s = sixteen()
        asked(s, Action.SURRENDER)
        asked(s, Action.SURRENDER, said=Action.STAND)
        play(s, dealer(9), StartNewRound())
        assert hands(s)[0].surrendered

    def test_a_move_that_was_in_view_before_i_wanted_to_be_tested(self):
        s = sixteen(advised=Action.SURRENDER)
        asked(s, Action.SURRENDER)
        play(s, dealer(9), StartNewRound())
        assert hands(s)[0].surrendered


class TestTheCardsRuleOutTheBetterMove:
    """Test me: I have answered wrong, and have not played the move that the panel named then. So I did what I said."""

    def test_i_gave_up_where_i_should_have_hit(self):
        s = sixteen()
        asked(s, Action.HIT, said=Action.SURRENDER)
        play(s, dealer(9), StartNewRound())
        assert hands(s)[0].surrendered

    def test_i_doubled_where_i_should_have_stood(self):
        s = play(manual(), 6, dealer(6), 6)
        asked(s, Action.STAND, said=Action.DOUBLE)
        play(s, 8, dealer(10), dealer(7), StartNewRound())
        assert hands(s)[0].doubled

    def test_a_move_that_the_cards_rule_out_as_well_says_nothing(self):
        s = sixteen()
        asked(s, Action.SPLIT, said=Action.HIT)
        play(s, dealer(9), StartNewRound())
        assert hands(s) == (Played((10, 6)),)


class TestTheUserSetsItRight:
    def surrendered(self):
        return play(sixteen(advised=Action.SURRENDER), dealer(9), StartNewRound())

    def test_the_round_shows_what_was_taken_and_that_it_was_assumed(self):
        (past,) = self.surrendered().past_rounds()
        assert past.moves == (MoveView(0, Action.SURRENDER, Action.STAND, assumed=True),)

    def test_and_so_does_the_money(self):
        assert self.surrendered().my_rounds()[-1].assumed is Action.SURRENDER

    def test_i_stood_instead(self):
        s = play(self.surrendered(), SayMove(1, 0, Action.STAND))
        assert not hands(s)[0].surrendered
        assert s.past_rounds()[0].moves == (MoveView(0, Action.STAND, Action.SURRENDER, assumed=False),)
        assert s.my_rounds()[-1].assumed is None
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.STAND, "reported")]

    def test_i_surrendered_after_all(self):
        s = play(sixteen(), dealer(9), StartNewRound(), SayMove(1, 0, Action.SURRENDER))
        assert hands(s)[0].surrendered

    def test_yes_that_is_what_i_did(self):
        s = play(self.surrendered(), SayMove(1, 0, Action.SURRENDER))
        assert hands(s)[0].surrendered
        assert not s.past_rounds()[0].moves[0].assumed

    def test_i_only_hit(self):
        s = play(eleven(Action.DOUBLE), 2, dealer(10), dealer(7), StartNewRound())
        play(s, SayMove(1, 0, Action.HIT))
        assert not hands(s)[0].doubled
        assert [r.chosen for r in priced(s)] == [Action.HIT, Action.STAND]

    def test_i_doubled(self):
        s = play(eleven(Action.HIT), 9, dealer(10), dealer(7), StartNewRound())
        assert s.past_rounds()[0].moves == (MoveView(0, Action.HIT, Action.DOUBLE, assumed=True),)
        play(s, SayMove(1, 0, Action.DOUBLE))
        assert hands(s)[0].doubled
        assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.DOUBLE, "reported")]

    def test_a_move_that_the_cards_rule_out_changes_nothing(self):
        s = self.surrendered()
        before = s.my_rounds()
        play(s, SayMove(1, 0, Action.DOUBLE), SayMove(1, 3, Action.STAND), SayMove(9, 0, Action.STAND))
        assert s.my_rounds() == before

    def test_undo_takes_it_back(self):
        s = play(self.surrendered(), SayMove(1, 0, Action.STAND), Undo())
        assert hands(s)[0].surrendered
        assert s.past_rounds()[0].moves[0].assumed

    def test_a_round_that_was_logged_is_handed_out_again(self):
        s = self.surrendered()
        assert [d.chosen for _, d in s.collect_decisions()] == [Action.SURRENDER]
        assert s.take_rewrites() == []
        play(s, SayMove(1, 0, Action.STAND))
        assert s.collect_decisions() == []
        ((shoe, number, drafts),) = s.take_rewrites()
        assert (shoe, number, [d.chosen for d in drafts]) == (1, 1, [Action.STAND])
        assert s.take_rewrites() == []


def settled(session, rules=LATE, bet=10):
    """What the rounds of the session came to, in chips, with the same bet on each."""
    bank = Bankroll(1000, min_bet=bet)
    bank.offer(bet)
    bank.follow(session.my_rounds(), rules)
    return bank.balance - 1000


DAS_LATE = Rules(surrender="late", double_after_split=True)


def test_i_doubled_a_pair_that_i_had_wanted_to_split():
    """I may say so when the card lies there, as after any other word."""
    s = play(screen(DAS_LATE), seen(1, "4"), seen(2, "6", Zone.DEALER), seen(3, "4"), *did(Action.SPLIT))
    play(s, seen(4, "10"), *did(Action.DOUBLE))
    assert hands(s) == (Played((4, 4, 10), doubled=True),) and not s.queries()
    play(s, seen(5, "10", Zone.DEALER), seen(6, "10", Zone.DEALER), NewRound(9.0))
    assert settled(s, DAS_LATE) == 20.0
    assert [(r.chosen, r.chosen_from) for r in priced(s)] == [(Action.DOUBLE, "reported")]


class TestTheShuffleEndsTheRoundToo:
    """ "Shuffle" may be pressed with the finished round still on the table."""

    def test_after_a_double_that_was_advised(self):
        s = play(manual(DAS_LATE), 5, dealer(10), 6)
        told(s, Action.DOUBLE)
        play(s, 9, dealer(8))
        before = settled(s, DAS_LATE)
        play(s, Shuffle())
        assert (before, settled(s, DAS_LATE)) == (20.0, 20.0)
        assert [d.chosen for _, d in s.collect_decisions()] == [Action.DOUBLE]

    def test_after_a_surrender_that_was_advised(self):
        s = sixteen(advised=Action.SURRENDER)
        play(s, dealer(7))
        before = settled(s)
        play(s, Shuffle())
        assert (before, settled(s)) == (-5.0, -5.0)


def missed_double(*, turned_one_before=False):
    """The screen shows 5 and 6 against a 10, the panel says to double, and the dealer's second card turns up
    without my third one having been seen."""
    s = screen(DAS_LATE)
    if turned_one_before:
        play(s, seen(20, "5"), seen(21, "10", zone=Zone.DEALER), seen(22, "4"), seen(23, "9", turned=True))
        play(s, seen(24, "8", zone=Zone.DEALER), NewRound(24.5))
        s.collect_decisions()
    play(s, seen(31, "5"), seen(32, "10", zone=Zone.DEALER), seen(33, "6"))
    told(s, Action.DOUBLE)
    return play(s, seen(34, "8", zone=Zone.DEALER))


class TestADoubleCardThatWasNotSeen:
    @pytest.mark.parametrize("when", ["before the round is over", "in Last round"])
    def test_typed_in_after_the_dealer_turned_over(self, when):
        s = missed_double()
        if when == "in Last round":
            play(s, NewRound(35.0), AddCard(9, Zone.PLAYER, round=1))
        else:
            play(s, AddCard(9, Zone.PLAYER), NewRound(35.0))
        assert hands(s) == (Played((5, 6, 9), doubled=True),)
        assert settled(s, DAS_LATE) == 20.0
        assert [(d.chosen, d.query.cards) for _, d in s.collect_decisions()] == [(Action.DOUBLE, (5, 6))]
        (move,) = s.past_rounds()[-1].moves
        assert (move.counted, move.other, move.assumed) == (Action.DOUBLE, Action.HIT, True)

    def test_i_only_hit_can_still_be_said(self):
        s = play(missed_double(), AddCard(9, Zone.PLAYER), NewRound(35.0), SayMove(1, 0, Action.HIT))
        assert hands(s) == (Played((5, 6, 9)),) and settled(s, DAS_LATE) == 10.0
        drafts = [d for _, d in s.collect_decisions()]
        assert [(d.chosen, len(d.query.cards)) for d in drafts] == [(Action.HIT, 2), (Action.STAND, 3)]

    def test_i_doubled_is_heard(self):
        s = play(missed_double(), AddCard(9, Zone.PLAYER), ReportAction(Action.DOUBLE), NewRound(35.0))
        assert hands(s)[0].doubled
        (move,) = s.past_rounds()[-1].moves
        assert not move.assumed

    def test_a_typed_card_does_not_say_how_it_lay(self):
        s = missed_double(turned_one_before=True)
        play(s, AddCard(9, Zone.PLAYER), NewRound(35.0))
        assert hands(s)[0].doubled


EARLY = Rules(surrender="early")


class TestEarlySurrenderAgainstADealerWithBlackjack:
    """The surrender comes before the dealer looks, so it saves half even against a blackjack."""

    def test_as_advised(self):
        s = sixteen(EARLY, advised=Action.SURRENDER)
        play(s, dealer(1), StartNewRound())
        assert hands(s)[0].surrendered and settled(s, EARLY) == -5.0
        assert [d.chosen for _, d in s.collect_decisions() if not d.insurance] == [Action.SURRENDER]

    def test_not_advised_so_nothing_was_decided_but_it_can_still_be_said(self):
        s = sixteen(EARLY, advised=Action.HIT)
        play(s, dealer(1), StartNewRound())
        assert not hands(s)[0].surrendered and settled(s, EARLY) == -10.0
        assert [(d.chosen, d.made) for _, d in s.collect_decisions() if not d.insurance] == [(None, False)]
        (move,) = s.past_rounds()[-1].moves
        assert move.other is Action.SURRENDER
        play(s, SayMove(1, 0, Action.SURRENDER))
        assert settled(s, EARLY) == -5.0
        s.collect_decisions()
        assert [d.chosen for _, _, ds in s.take_rewrites() for d in ds] == [Action.SURRENDER]

    def test_where_the_surrender_is_late_the_round_is_just_over(self):
        s = sixteen(LATE, advised=Action.SURRENDER)
        play(s, dealer(1), StartNewRound())
        assert not hands(s)[0].surrendered and s.past_rounds()[-1].moves == ()


class TestADealersBlackjackThatLeavesNoTimeForMyMove:
    """He has looked for it before anybody may play. So what I had said a moment before he showed it did not happen, and
    that is not the same as another move.
    """

    EIGHTS = (seen(1, "8"), seen(2, "10", Zone.DEALER), seen(3, "8"))
    HIS_ACE = seen(4, "A", Zone.DEALER)

    def decided(self, s):
        return [(d.chosen, d.reported) for _, d in s.collect_decisions() if not d.insurance]

    @pytest.mark.parametrize(
        ("rules", "best"),
        [(Rules(), Action.SPLIT), (LATE, Action.SURRENDER), (EARLY, Action.SURRENDER)],
        ids=["no surrender", "late", "early"],
    )
    @pytest.mark.parametrize("said", [Action.HIT, Action.DOUBLE, Action.SPLIT, Action.STAND])
    def test_what_i_said_is_what_i_decided(self, rules, best, said):
        s = play(screen(rules), *self.EIGHTS)
        told(s, best)
        play(s, ReportAction(said), self.HIS_ACE, NewRound(9.0))
        assert self.decided(s) == [(said, True)]
        assert settled(s, rules) == -10.0

    def test_a_late_surrender_would_have_come_too_late(self):
        s = play(screen(LATE), *self.EIGHTS, ReportAction(Action.SURRENDER))
        assert settled(s) == -5.0
        play(s, self.HIS_ACE)
        assert settled(s) == -10.0
        play(s, NewRound(9.0))
        assert settled(s) == -10.0
        assert s.past_rounds()[-1].moves == ()
        assert self.decided(s) == [(Action.SURRENDER, True)]

    @pytest.mark.parametrize(("rules", "came_to"), [(LATE, -10.0), (EARLY, -5.0)], ids=["late", "early"])
    def test_what_i_say_last_counts(self, rules, came_to):
        s = play(screen(rules), *self.EIGHTS, ReportAction(Action.HIT), self.HIS_ACE)
        play(s, ReportAction(Action.SURRENDER), NewRound(9.0))
        assert self.decided(s) == [(Action.SURRENDER, True)]
        assert settled(s, rules) == came_to

    def test_where_he_does_not_look_there_was_time_and_no_card_came(self):
        rules = Rules(dealer_peeks=False)
        s = play(screen(rules), *self.EIGHTS, ReportAction(Action.HIT), self.HIS_ACE, NewRound(9.0))
        assert self.decided(s) == [(Action.STAND, False)]

    def test_a_pair_that_i_typed_is_split_by_my_word_alone_and_still_costs_one_bet(self):
        s = play(manual(LATE), 8, dealer(10), 8, ReportAction(Action.SPLIT), dealer(1), StartNewRound())
        assert settled(s) == -10.0


class TestWhatWasSaidOutlastsASecondLook:
    def round_with_my_word(self):
        s = screen(LATE)
        play(s, seen(1, "10"), seen(2, "10", zone=Zone.DEALER), seen(3, "6"))
        told(s, Action.SURRENDER)
        play(s, seen(4, "9", zone=Zone.DEALER), NewRound(9.0), SayMove(1, 0, Action.STAND))
        assert settled(s) == -10.0
        return s

    def test_the_table_is_chosen_again(self):
        s = self.round_with_my_word()
        s.set_manual(True)
        s.set_manual(False)
        s.first_look(
            [seen(1, "10"), seen(2, "10", zone=Zone.DEALER), seen(3, "6"), seen(4, "9", zone=Zone.DEALER)]
        )
        play(s, NewRound(30.0))
        assert not hands(s)[0].surrendered and settled(s) == -10.0

    def test_a_window_covered_the_table(self):
        s = self.round_with_my_word()
        play(s, RoundGoesOn((1, 2, 3, 4)), NewRound(20.0))
        assert not hands(s)[0].surrendered and settled(s) == -10.0

    def test_it_is_not_put_on_another_hand(self):
        s = self.round_with_my_word()
        play(s, *[CardRetracted(i) for i in (1, 2, 3, 4)])
        play(s, seen(11, "10"), seen(12, "7", zone=Zone.DEALER), seen(13, "6"))
        told(s, Action.SURRENDER)
        play(s, seen(14, "10", zone=Zone.DEALER), NewRound(20.0))
        assert hands(s)[0].surrendered

    def test_nor_on_the_same_hand_with_one_more_card(self):
        s = self.round_with_my_word()
        play(s, RoundGoesOn((1, 2, 3, 4)), seen(5, "3"), NewRound(20.0))
        assert [c.label for c in s.past_rounds()[0].hands[0]] == ["10", "6", "3"]
        assert s.past_rounds()[0].moves[0].counted is Action.HIT and settled(s) == 0.0


def test_a_dealer_who_stops_short_proves_nothing_when_others_are_playing():
    s = screen(LATE)
    play(s, seen(1, "10"), seen(2, "7", zone=Zone.DEALER), seen(9, "9", zone=Zone.OTHER), seen(3, "6"))
    play(s, seen(10, "9", zone=Zone.OTHER))
    told(s, Action.HIT)
    play(s, seen(11, "5", zone=Zone.DEALER), NewRound(20.0))  # he had 12; a card of his was not seen
    assert not hands(s)[0].surrendered


class TestAMoveThatIsSaidBeforeItsCardIsEntered:
    """The dealer has turned over already, and I notice that a card of mine is missing."""

    def logged(self, s):
        return [(d.chosen, d.query.cards, d.reported) for _, d in s.collect_decisions()]

    def test_one_more_hit(self):
        s = play(manual(), 5, dealer(10), 3, 4, dealer(8), ReportAction(Action.HIT), AddCard(6, Zone.PLAYER))
        play(s, StartNewRound())
        assert [(chosen, cards) for chosen, cards, _ in self.logged(s)] == [
            (Action.HIT, (5, 3)),
            (Action.HIT, (5, 3, 4)),
        ]

    @pytest.mark.parametrize("advised", [Action.HIT, Action.DOUBLE])
    @pytest.mark.parametrize("move", [Action.HIT, Action.DOUBLE])
    def test_the_third_card(self, move, advised):
        s = play(manual(), 5, dealer(10), 6)
        told(s, advised)
        play(s, dealer(7), ReportAction(move), AddCard(9, Zone.PLAYER), StartNewRound())
        assert self.logged(s)[0] == (move, (5, 6), True)
        assert settled(s, Rules()) == (20.0 if move is Action.DOUBLE else 10.0)

    @pytest.mark.parametrize("move", [Action.HIT, Action.DOUBLE])
    def test_without_a_card_it_is_still_a_stand(self, move):
        s = play(manual(LATE), 10, dealer(10), 6, dealer(7), ReportAction(move), StartNewRound())
        assert self.logged(s) == [(Action.STAND, (10, 6), False)]
        assert settled(s) == -10.0
        assert s.past_rounds()[0].moves == (MoveView(0, Action.STAND, Action.SURRENDER, assumed=True),)

    def test_a_double_that_the_rules_do_not_allow_is_a_hit(self):
        s = play(manual(), 8, dealer(10), 8, ReportAction(Action.SPLIT), 3, 9, 9, dealer(7))
        play(s, ReportAction(Action.DOUBLE), AddCard(2, Zone.PLAYER), StartNewRound())
        assert not any(h.doubled for h in hands(s))


class TestRulesThatAreChangedMidShoe:
    """What is over was played by the rules of its time. Nothing about it is read, priced or paid anew."""

    def test_logged_decisions_are_not_priced_again(self):
        s = play(manual(Rules()), *(10, dealer(10), 7, dealer(8), StartNewRound()) * 3)
        assert len(s.collect_decisions()) == 3
        s.set_rules(LATE)
        play(s, 10)
        assert s.collect_decisions() == [] and s.take_rewrites() == []

    def test_a_surrender_stays_one_where_the_new_table_has_none(self):
        s = sixteen(advised=Action.SURRENDER)
        play(s, dealer(7), StartNewRound())
        s.collect_decisions()
        s.set_rules(Rules())
        assert hands(s)[0].surrendered and settled(s, Rules()) != 0
        assert s.collect_decisions() == [] and s.take_rewrites() == []

    def test_the_round_on_the_table_is_played_by_the_new_rules(self):
        s = sixteen(Rules())
        s.set_rules(LATE)
        play(s, ReportAction(Action.SURRENDER), dealer(7), StartNewRound())
        assert hands(s)[0].surrendered

    def test_undo_takes_back_a_card_and_not_the_rules(self):
        s = play(manual(Rules()), 10, dealer(10), 6)
        s.set_rules(LATE)
        play(s, Undo(), 6, ReportAction(Action.SURRENDER), StartNewRound())
        assert s.rules == LATE and hands(s)[0].surrendered

    def test_old_shoes_keep_theirs(self):
        s = sixteen(advised=Action.SURRENDER)
        play(s, dealer(7), Shuffle())
        s.set_rules(Rules())  # no surrender at this table
        assert s.my_rounds()[0].hands[0].surrendered
        for _ in range(50):
            play(s, 10, dealer(10), 7, dealer(8), Shuffle())
        assert s.take_forgotten()[0].hands[0].surrendered  # also when the shoe drops out for good


class TestTheMoneyOfARoundThatIsOverButStillOnTheTable:
    """Typed cards stay until the next one. The balance does not wait for that to know what was surrendered."""

    def test_a_surrender(self):
        s = sixteen(advised=Action.SURRENDER)
        play(s, dealer(7))
        assert s.round_done and settled(s) == -5.0

    def test_a_double(self):
        s = play(manual(DAS_LATE), 5, dealer(10), 6)
        told(s, Action.DOUBLE)
        play(s, 9, dealer(8))
        assert s.round_done and settled(s, DAS_LATE) == 20.0
        assert [d for _, d in s.collect_decisions()] == []  # it may yet be put right


def back_for_a_moment(session, *cards):
    """A window lay over a finished round, which is now cleared for good."""
    return play(session, RoundGoesOn(cards), NewRound(40.0))


class TestARoundWithATypedCardThatWasOnlyCovered:
    """What was read from it, and what was logged, stays as it was."""

    @pytest.mark.parametrize("when", ["before the dealer's card", "after it", "in Last round"])
    def test_my_double_card(self, when):
        s = screen(DAS_LATE)
        play(s, seen(1, "5"), seen(2, "10", zone=Zone.DEALER), seen(3, "6"))
        told(s, Action.DOUBLE)
        hole = seen(4, "8", zone=Zone.DEALER)
        if when == "before the dealer's card":
            play(s, AddCard(9, Zone.PLAYER), hole, NewRound(9.0))
        elif when == "after it":
            play(s, hole, AddCard(9, Zone.PLAYER), NewRound(9.0))
        else:
            play(s, hole, NewRound(9.0), AddCard(9, Zone.PLAYER, round=1))
        assert len(s.collect_decisions()) == 1 and settled(s, DAS_LATE) == 20.0
        back_for_a_moment(s, 1, 2, 3, 4)
        assert settled(s, DAS_LATE) == 20.0
        assert [c.label for c in s.past_rounds()[-1].hands[0]] == ["5", "6", "9"]
        assert s.collect_decisions() == [] and s.take_rewrites() == []

    def test_the_dealers_hole_card(self):
        s = screen(LATE)
        play(s, seen(1, "10"), seen(2, "10", zone=Zone.DEALER), seen(3, "6"))
        told(s, Action.SURRENDER)
        play(s, AddCard(9, Zone.DEALER), NewRound(9.0))
        assert len(s.collect_decisions()) == 1 and settled(s) == -5.0
        back_for_a_moment(s, 1, 2, 3)
        assert settled(s) == -5.0 and s.past_rounds()[-1].moves[0].counted is Action.SURRENDER
        assert [c.label for c in s.past_rounds()[-1].dealer] == ["10", "9"]
        assert s.collect_decisions() == [] and s.take_rewrites() == []

    def test_a_card_that_reads_otherwise_now_is_read_anew(self):
        s = screen(DAS_LATE)
        play(s, seen(1, "5"), seen(2, "10", zone=Zone.DEALER), seen(3, "6"))
        told(s, Action.DOUBLE)
        play(s, AddCard(9, Zone.PLAYER), seen(4, "8", zone=Zone.DEALER), NewRound(9.0))
        s.collect_decisions()
        play(s, RoundGoesOn((1, 2, 3, 4)), CardRelabelled(3, "7"), NewRound(40.0))
        assert s.collect_decisions() == []
        assert [drafts[0].query.cards for _, _, drafts in s.take_rewrites()] == [(5, 7)]


def round_i_say_i_stood():
    s = screen(LATE)
    play(s, seen(1, "10"), seen(2, "10", zone=Zone.DEALER), seen(3, "6"))
    told(s, Action.SURRENDER)
    return play(s, seen(4, "9", zone=Zone.DEALER), NewRound(9.0), SayMove(1, 0, Action.STAND))


def test_a_newer_word_beats_the_kept_one():
    s = round_i_say_i_stood()
    s.set_manual(True)
    s.set_manual(False)
    s.first_look(
        [seen(1, "10"), seen(2, "10", zone=Zone.DEALER), seen(3, "6"), seen(4, "9", zone=Zone.DEALER)]
    )
    play(s, ReportAction(Action.SURRENDER), NewRound(30.0))
    assert settled(s) == -5.0


def test_undo_takes_a_round_that_a_card_began_after_the_rules_changed():
    s = play(manual(Rules()), 10, dealer(10), 9, dealer(8), 5)
    s.set_rules(LATE)
    play(s, Undo())
    assert s.round == 1 and [c.label for c in s.dealer_cards] == ["10", "8"]


class TestWhileTheFinishedRoundIsStillOnTheTable:
    def doubled(self):
        s = play(manual(DAS_LATE), 5, dealer(10), 6)
        told(s, Action.DOUBLE)
        return play(s, 9, dealer(8))

    def test_the_result_says_what_was_taken_for_granted(self):
        assert self.doubled().my_rounds()[-1].assumed is Action.DOUBLE

    def test_i_only_hit_can_be_said_there_and_then(self):
        s = play(self.doubled(), ReportAction(Action.HIT))
        assert settled(s, DAS_LATE) == 10.0 and s.my_rounds()[-1].assumed is None
        play(s, StartNewRound())
        assert settled(s, DAS_LATE) == 10.0
        drafts = [d for _, d in s.collect_decisions()]
        assert [(d.chosen, d.reported) for d in drafts] == [(Action.HIT, True), (Action.STAND, False)]


def test_an_early_surrender_that_i_say_i_did_not_make_after_his_blackjack_shows():
    s = sixteen(EARLY, advised=Action.SURRENDER)
    play(s, dealer(1), ReportAction(Action.STAND), StartNewRound())
    assert settled(s, EARLY) == -10.0
    assert [(d.chosen, d.reported) for _, d in s.collect_decisions() if not d.insurance] == [
        (Action.STAND, True)
    ]
