"""What the game makes of the totals that the table prints beside its hands."""

from __future__ import annotations

import pytest

from blackjack_coach.interfaces import (
    Action,
    AddCard,
    CardQuestion,
    CardRelabelled,
    CardRetracted,
    CorrectCard,
    HandsLayout,
    HandTotal,
    LeaveTotal,
    NewRound,
    Shuffle,
    ShuffleQuestion,
    ShuffleSeen,
    TotalQuestion,
    Undo,
    Zone,
)

from .test_session import a_window_passes, cards_of, labels, manual, play, records, screen, seen

MINE, TWO = seen(1, "10"), seen(3, "2")
DEALERS = seen(2, "9", Zone.DEALER)
DEAL = (MINE, DEALERS, TWO)


def asked(session) -> list[TotalQuestion]:
    return [q for q in session.questions() if isinstance(q, TotalQuestion)]


def test_a_total_that_fits_raises_no_question():
    assert asked(play(screen(), *DEAL, HandTotal((1, 3), "12"), HandTotal((2,), "9+"))) == []


def test_a_card_that_was_missed_is_added_with_one_click():
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"))
    [question] = asked(s)
    assert (question.zone, question.total, labels(question.cards)) == (Zone.PLAYER, "17", ["10", "2"])
    assert question.fix == AddCard(5, Zone.PLAYER, hand=0) and not question.past
    play(s, question.fix)
    assert asked(s) == [] and cards_of(s) == [("10", "2", "5")]
    play(s, Undo())
    assert asked(s) == [question]


def test_a_card_that_the_dealer_has_and_nobody_saw():
    s = play(screen(), *DEAL, HandTotal((2,), "19"))
    [question] = asked(s)
    assert question.zone is Zone.DEALER and question.fix == AddCard(10, Zone.DEALER)
    play(s, question.fix)
    assert asked(s) == [] and labels(s.dealer_cards) == ["9", "10"]


def test_a_card_that_may_have_been_misread_is_put_right_with_one_click():
    five = seen(3, "5", candidates=(("5", 0.97), ("3", 0.03)))
    s = play(screen(), MINE, DEALERS, five, HandTotal((1, 3), "13"))
    [question] = asked(s)
    assert question.fix == CorrectCard(3, "3")
    play(s, question.fix)
    assert asked(s) == [] and cards_of(s) == [("10", "3")]


def test_a_card_that_was_counted_twice_is_taken_out_with_one_click():
    s = play(screen(), *DEAL, seen(4, "2"), HandTotal((1, 3, 4), "12"))
    [question] = asked(s)
    assert question.fix == CorrectCard(4, None)
    play(s, question.fix)
    assert asked(s) == [] and cards_of(s) == [("10", "2")]


def test_a_total_that_nothing_explains_is_still_worth_a_look():
    s = play(screen(), MINE, DEALERS, seen(3, "9"), seen(4, "9"), HandTotal((1, 3, 4), "8"))
    [question] = asked(s)
    assert question.fix is None


def test_i_can_say_that_the_cards_are_right():
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"))
    play(s, LeaveTotal(1))
    assert asked(s) == []
    # It is the same with the next card of this hand.
    play(s, seen(4, "3"), HandTotal((1, 3, 4), "20"))
    assert asked(s) == []
    play(s, NewRound(9.0), seen(5, "10"), seen(6, "9", Zone.DEALER), seen(7, "2"), HandTotal((5, 7), "17"))
    assert len(asked(s)) == 1


def test_undo_takes_back_that_the_cards_are_right_and_no_card():
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), LeaveTotal(1), Undo())
    assert cards_of(s) == [("10", "2")] and len(asked(s)) == 1
    play(s, LeaveTotal(1), NewRound(9.0))
    assert asked(s) == []
    play(s, Undo(), Undo())
    assert len(asked(s)) == 1 and cards_of(s) == [("10", "2")]


def test_cards_that_are_right_stay_so_when_the_table_is_looked_at_afresh():
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), LeaveTotal(1))
    s.first_look([*DEAL, HandTotal((1, 3), "17")])
    assert cards_of(s) == [("10", "2")] and asked(s) == []
    # Also when it was said after the round had ended, and the shoe is found to be a new one.
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), NewRound(9.0), LeaveTotal(1))
    s.first_look([*DEAL, HandTotal((1, 3), "17")])
    assert cards_of(s) == [("10", "2")] and asked(s) == []


def test_a_total_from_before_the_last_card_says_nothing_about_it():
    s = play(screen(), *DEAL, HandTotal((1, 3), "12"), seen(4, "5"))
    assert asked(s) == []
    play(s, HandTotal((1, 3, 4), "12"))  # it has not changed
    assert len(asked(s)) == 1
    play(s, HandTotal((1, 3, 4), "17"))  # now it has
    assert asked(s) == []


def test_a_card_added_by_hand_counts_too():
    s = play(screen(), *DEAL, AddCard(5), HandTotal((1, 3), "17"))
    assert asked(s) == []
    s = play(screen(), *DEAL, AddCard(4), HandTotal((1, 3), "17"))
    [question] = asked(s)
    assert labels(question.cards) == ["10", "2", "4"] and question.fix == AddCard(1, Zone.PLAYER, hand=0)


def test_a_card_that_i_add_after_the_total_is_not_held_against_it():
    """The table printed 12 for the 10 and the 2. Then I took a 5, which the camera missed."""
    s = play(screen(), *DEAL, HandTotal((1, 3), "12"), AddCard(5))
    assert asked(s) == []
    play(s, HandTotal((1, 3), "17"))
    assert asked(s) == []


def test_a_card_that_i_add_to_the_dealer_or_to_the_last_round_is_not_held_against_it_either():
    s = play(screen(), *DEAL, HandTotal((2,), "9+"), AddCard(8, Zone.DEALER))
    assert asked(s) == [] and labels(s.dealer_cards) == ["9", "8"]
    s = play(screen(), *DEAL, HandTotal((1, 3), "12"), NewRound(9.0), AddCard(5, Zone.PLAYER, 0, round=1))
    assert asked(s) == []


def test_a_wrong_card_that_i_add_is_doubted_when_the_table_says_what_the_hand_makes():
    s = play(screen(), *DEAL, HandTotal((1, 3), "12"), AddCard(6))
    assert asked(s) == []
    play(s, HandTotal((1, 3), "17"))
    [question] = asked(s)
    assert labels(question.cards) == ["10", "2", "6"]
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), AddCard(6))  # the other way round
    [question] = asked(s)
    assert labels(question.cards) == ["10", "2", "6"]


def test_a_card_that_i_mistyped_is_the_one_in_question():
    """Was a 5 missed? Yes, but I hit the 6. It took a 2 that had been read clearly for an ace then."""
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), AddCard(6))
    [question] = asked(s)
    assert question.fix == CorrectCard(question.cards[2].card_id, "5")
    play(s, seen(4, "2"), HandTotal((1, 3, 4), "19"))
    [question] = asked(s)
    assert labels(question.cards) == ["10", "2", "6", "2"]
    assert question.fix == CorrectCard(question.cards[2].card_id, "5")


def test_a_typed_card_that_has_made_a_total_is_not_mistyped():
    s = play(screen(), *DEAL, AddCard(5), HandTotal((1, 3), "17"), seen(4, "3"), HandTotal((1, 3, 4), "19"))
    [question] = asked(s)
    assert question.fix != CorrectCard(question.cards[2].card_id, "4")


def test_of_two_cards_that_i_add_one_may_be_in_the_total_already():
    s = play(screen(), *DEAL, HandTotal((1, 3), "14"), AddCard(2), AddCard(5))
    assert asked(s) == []


def test_a_new_total_for_the_same_cards_tells_of_one_that_was_missed():
    s = play(screen(), *DEAL, HandTotal((1, 3), "12"), HandTotal((1, 3), "17"))
    [question] = asked(s)
    assert labels(question.cards) == ["10", "2"] and question.fix == AddCard(5, Zone.PLAYER, hand=0)


def test_a_card_that_has_made_a_total_is_not_doubted_by_the_next_one():
    """A 5 was missed. The 2 could have been a 7, as far as the camera knows, but not for 10 and 2 that made 12."""
    two = seen(3, "2", candidates=(("2", 0.97), ("7", 0.03)))
    s = play(screen(), MINE, DEALERS, two, HandTotal((1, 3), "12"), seen(4, "3"), HandTotal((1, 3, 4), "20"))
    [question] = asked(s)
    assert question.fix == AddCard(5, Zone.PLAYER, hand=0)
    # If no card explains it, the total before may have been read wrong.
    play(s, HandTotal((1, 3, 4), "9"), HandTotal((1, 3, 4), "10"))
    [question] = asked(s)
    assert question.fix is not None


def test_a_card_that_was_missed_before_is_still_the_one_that_is_missing():
    two = seen(3, "2", candidates=(("2", 0.97), ("7", 0.03)))
    s = play(screen(), MINE, DEALERS, HandTotal((1,), "15"), two, HandTotal((1, 3), "17"))
    [question] = asked(s)
    assert question.fix == AddCard(5, Zone.PLAYER, hand=0)
    play(s, seen(4, "A"), HandTotal((1, 3, 4), "18"))
    [question] = asked(s)
    assert question.fix == AddCard(5, Zone.PLAYER, hand=0)
    play(s, seen(5, "A"), HandTotal((1, 3, 4, 5), "21"))  # no, it must be something else
    [question] = asked(s)
    assert question.fix == CorrectCard(3, "7") or question.fix == AddCard(7, Zone.PLAYER, hand=0)


@pytest.mark.parametrize(
    ("before", "makes"),
    [
        ((TWO, HandTotal((1, 3), "9"), AddCard(5)), 16),  # I have added it
        ((HandTotal((1,), "7"), TWO, HandTotal((1, 3), "4")), 11),  # there was none, as the next total says
    ],
)
def test_once_a_missed_card_is_there_the_next_fault_is_another_one(before, makes):
    """A 2 and a 2. Then a 7 comes that reads as another 2."""
    third = seen(4, "2", candidates=(("2", 0.97), ("7", 0.03)))
    s = play(screen(), seen(1, "2"), DEALERS, *before, third, HandTotal((1, 3, 4), str(makes)))
    [question] = asked(s)
    assert question.fix == CorrectCard(4, "7")


def test_a_card_has_only_made_a_total_if_that_did_fit():
    two = seen(3, "2", candidates=(("2", 0.97), ("7", 0.03)))
    [question] = asked(play(screen(), MINE, DEALERS, two, HandTotal((1, 3), "17")))
    assert question.fix == CorrectCard(3, "7")


def test_a_card_that_reads_as_something_else_by_now_has_not_made_the_total_before():
    """The 2 made 12 with the 10. Since then it reads as a 7, and a 5 has come."""
    s = play(screen(), *DEAL, HandTotal((1, 3), "12"))
    play(s, CardRelabelled(3, "7"), seen(4, "5"))
    [question] = asked(play(s, HandTotal((1, 3, 4), "17")))
    assert question.fix == CorrectCard(3, "2")


def test_a_card_that_i_have_added_by_mistake_is_found_by_the_next_total():
    s = play(screen(), *DEAL, HandTotal((1, 3), "12"), AddCard(5))
    mistake = s.hand_views(lambda _: None)[0].cards[-1]
    [question] = asked(play(s, seen(4, "3"), HandTotal((1, 3, 4), "15")))
    assert question.fix == CorrectCard(mistake.card_id, None)


def test_a_card_that_is_none_does_not_count():
    s = play(screen(), *DEAL, seen(4, "5"), CorrectCard(4, None), HandTotal((1, 3, 4), "12"))
    assert asked(s) == []


def test_what_i_have_named_is_not_doubted():
    five = seen(3, "5", candidates=(("5", 0.6), ("3", 0.4)))
    s = play(screen(), MINE, DEALERS, five, CorrectCard(3, "5"), HandTotal((1, 3), "13"))
    [question] = asked(s)
    assert question.fix != CorrectCard(3, "3")


def test_a_card_i_am_asked_about_already_comes_first():
    doubtful = seen(3, "5", candidates=(("5", 0.6), ("7", 0.4)), needs_confirmation=True)
    s = play(screen(), MINE, DEALERS, doubtful, HandTotal((1, 3), "12"))
    assert [type(q) for q in s.questions()] == [CardQuestion]
    play(s, CorrectCard(3, "5"))
    assert [type(q) for q in s.questions()] == [TotalQuestion]


def test_a_card_that_the_total_has_put_right_raises_no_question():
    five = seen(3, "5", candidates=(("5", 0.7), ("3", 0.3)), needs_confirmation=True)
    s = play(screen(), MINE, DEALERS, five, CardRelabelled(3, "3", total="13"), HandTotal((1, 3), "13"))
    assert s.questions() == () and cards_of(s) == [("10", "3")]


def test_what_the_present_move_hangs_on_is_asked_first():
    """My cards and the dealer's first one. The shoe, other players and the round before can wait, and the user need
    not answer at all."""
    doubt = {"needs_confirmation": True}
    s = play(
        screen(),
        *DEAL,
        HandTotal((1, 3), "17"),
        NewRound(4.0),
        ShuffleSeen(4.5, **doubt),
        seen(5, "8", Zone.OTHER, **doubt),
        seen(6, "10"),
        seen(7, "9", Zone.DEALER, **doubt),
        seen(8, "2"),
        HandTotal((6, 8), "17"),
    )
    kinds = [(type(q), getattr(q, "past", None), getattr(q, "card_id", None)) for q in s.questions()]
    ids = {label: card.card_id for label, card in zip(["8", "10", "9", "2"], this_round(s), strict=True)}
    assert kinds == [
        (TotalQuestion, False, None),
        (CardQuestion, None, ids["9"]),
        (ShuffleQuestion, None, None),
        (TotalQuestion, True, None),
        (CardQuestion, None, ids["8"]),
    ]


def this_round(session):
    """The card of the other player, and then mine and the dealer's as they were dealt."""
    (first, second), (dealers,) = session.hand_views(lambda q: None)[0].cards, session.dealer_cards
    return *session.other_cards, first, dealers, second


def test_split_hands_have_a_total_each():
    eights = (seen(1, "8"), seen(2, "9", Zone.DEALER), seen(3, "8"))
    s = play(screen(), *eights, HandsLayout(((1,), (3,))), seen(4, "3", joins=1), seen(5, "4", joins=3))
    play(s, HandTotal((1, 4), "11"), HandTotal((3, 5), "22"))
    [question] = asked(s)
    assert labels(question.cards) == ["8", "4"] and question.fix == AddCard(10, Zone.PLAYER, hand=1)
    play(s, question.fix)
    assert asked(s) == [] and cards_of(s) == [("8", "3"), ("8", "4", "10")]


def test_the_hands_of_the_others():
    others = [seen(n, label, Zone.OTHER) for n, label in ((4, "10"), (5, "7"), (6, "3"), (7, "4"))]
    s = play(screen(), *DEAL, *others, HandTotal((4, 6), "13"), HandTotal((5, 7), "21"))
    [question] = asked(s)
    assert labels(question.cards) == ["7", "4"] and question.fix == AddCard(10, Zone.OTHER)
    play(s, question.fix)
    assert asked(s) == []


def test_the_question_stays_for_one_more_round():
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), NewRound(9.0))
    [question] = asked(s)
    assert question.past and question.fix == AddCard(5, Zone.PLAYER, hand=0, round=1)
    play(s, question.fix)
    assert asked(s) == [] and s.cards_seen == 4
    play(s, Undo())
    play(s, seen(5, "10"), seen(6, "9", Zone.DEALER), seen(7, "2"))
    assert len(asked(s)) == 1
    play(s, NewRound(19.0))
    assert asked(s) == []


def test_my_hand_comes_before_the_others():
    s = play(screen(), *DEAL, seen(4, "10", Zone.OTHER), seen(5, "7", Zone.OTHER))
    play(s, HandTotal((4, 5), "19"), HandTotal((2,), "19"), HandTotal((1, 3), "17"))
    assert [q.zone for q in asked(s)] == [Zone.PLAYER, Zone.DEALER, Zone.OTHER]


def test_a_shuffle_ends_it():
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), Shuffle())
    assert asked(s) == []


def test_a_window_that_passes_changes_nothing():
    s = play(screen(), *DEAL, HandTotal((1, 3), "17"), *a_window_passes(*DEAL))
    assert len(asked(s)) == 1 and not asked(s)[0].past


def test_a_card_that_the_screen_takes_back():
    s = play(screen(), *DEAL, seen(4, "5"), HandTotal((1, 3, 4), "12"), CardRetracted(4))
    assert asked(s) == []


def test_watching_begins_while_a_total_does_not_fit():
    s = screen()
    s.first_look([*DEAL, HandTotal((1, 3), "17")])
    assert len(asked(s)) == 1
    # The table is chosen again: the cards get new numbers.
    s.first_look([*DEAL, HandTotal((1, 3), "17")])
    [question] = asked(s)
    assert labels(question.cards) == ["10", "2"]
    play(s, LeaveTotal(question.cards[0].card_id))
    assert asked(s) == []


def test_a_round_is_not_logged_while_its_cards_are_in_question():
    dealt = (seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "2"))
    s = play(screen(), *dealt, HandTotal((1, 3), "17"), seen(4, "10", Zone.DEALER), NewRound(9.0))
    assert records(s, {Action.STAND: 0.1}) == []
    play(s, asked(s)[0].fix)
    [hit] = records(s, {Action.STAND: 0.1})  # with the card that was missed, I did not stand on 12
    assert (hit.cards, hit.chosen) == ((10, 2), Action.HIT)


@pytest.mark.parametrize("card_id, number", [(1, 1), (2, 2), (99, None)])
def test_by_which_number_the_screen_knows_a_card(card_id, number):
    s = play(screen(), *DEAL)
    assert s.number_on_screen(card_id) == number


def test_by_which_number_the_screen_knows_a_card_after_the_table_was_chosen_again():
    s = screen()
    s.first_look([seen(1, "4"), seen(2, "5", Zone.DEALER), NewRound(3.0), seen(4, "10"), seen(5, "7")])
    s.first_look([seen(1, "10"), seen(2, "7"), seen(3, "9", Zone.DEALER)])
    ten, seven = (c.card_id for h in s.hand_views(lambda q: None) for c in h.cards)
    assert [s.number_on_screen(i) for i in (ten, seven)] == [1, 2]
    typed = play(manual(), 10, 9, 7)
    [hand] = typed.hand_views(lambda q: None)
    assert [typed.number_on_screen(c.card_id) for c in hand.cards] == [None, None]
