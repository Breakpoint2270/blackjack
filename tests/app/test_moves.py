"""Surrender and double: two moves that the cards do not always show."""

from blackjack_coach.app.money import Played
from blackjack_coach.app.session import price_decisions
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    Advice,
    MoveView,
    NewRound,
    NextHand,
    ReportAction,
    Rules,
    SayMove,
    StartNewRound,
    Undo,
    Zone,
)

from .test_session import NO_DEALER, manual, play, screen, seen

LATE = Rules(surrender="late")
H17_LATE = Rules(surrender="late", hit_soft_17=True)


def answer(q, best, evs):
    return Advice(q, best, evs, (0.1,) * 10, 0.5, NO_DEALER)


def told(session, best):
    """The panel shows ``best`` as the move to make with the cards as they are now."""
    session.hand_views(lambda q: answer(q, best, {best: 0.1, Action.STAND: 0.0}))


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
