"""What a round came to, worked out from its cards, and the balance that follows from it."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from blackjack_coach.app.money import Bankroll, LastRound, MyRound, Played, result
from blackjack_coach.interfaces import EdgeEstimate, PlayedRound, Rules
from blackjack_coach.vision.mock import game as mock

S17 = Rules()
H17 = Rules(hit_soft_17=True)
LATE = Rules(surrender="late")


def one(*cards: int, **flags: bool) -> tuple[Played, ...]:
    return (Played(cards, **flags),)


# -- What a round came to --


@pytest.mark.parametrize(
    ("hands", "dealer", "came_to"),
    [
        (one(10, 9), (10, 7), 1.0),
        (one(10, 7), (10, 9), -1.0),
        (one(10, 8), (9, 9), 0.0),
        (one(10, 6, 10), (10,), -1.0),  # bust: what the dealer has does not matter
        (one(10, 9), (10, 6, 10), 1.0),  # the dealer went bust
        (one(5, 6, 10, doubled=True), (10, 8), 2.0),
        (one(5, 6, 2, doubled=True), (10, 8), -2.0),
        (one(1, 10), (9,), 1.5),  # blackjack, and the dealer cannot have one
        (one(1, 10), (10, 1), 0.0),  # both have it
        (one(1, 10), (1, 9), 1.5),
        (one(10, 10), (1, 10), -1.0),  # the dealer has blackjack
        (one(1, 10, from_split=True), (10, 8), 1.0),  # 21 after a split is paid like any 21
        ((Played((8, 10), from_split=True), Played((8, 6), from_split=True)), (10, 7), 0.0),
        ((Played((8, 10), from_split=True), Played((8, 3, 9), True, from_split=True)), (10, 9), 1.0),
    ],
)
def test_a_round_is_worth_what_the_cards_say(hands, dealer, came_to) -> None:
    assert result(hands, dealer, False, S17) == came_to


@pytest.mark.parametrize(
    ("hands", "dealer"),
    [
        (one(10, 8), (10,)),  # the dealer's hidden card was not seen
        (one(10, 8), (10, 6)),  # the dealer still has to draw
        (one(1, 10), (10,)),  # a blackjack, but the dealer may have one too
        (one(10), (10, 8)),  # a card of mine is missing
        (one(10, 8), ()),
        ((), (10, 8)),
        ((Played((8, 10), from_split=True), Played((8,), from_split=True)), (10, 7)),
    ],
)
def test_a_round_whose_end_the_cards_do_not_show_is_worth_nothing_known(hands, dealer) -> None:
    assert result(hands, dealer, False, S17) is None


def test_the_dealer_draws_to_a_soft_17_only_where_the_table_says_so() -> None:
    assert result(one(10, 8), (1, 6), False, S17) == 1.0
    assert result(one(10, 8), (1, 6), False, H17) is None
    assert result(one(10, 8), (1, 6, 1), False, H17) == 0.0


def test_blackjack_is_paid_what_the_table_pays() -> None:
    assert result(one(1, 10), (7,), False, Rules(blackjack_payout=1.2)) == 1.2


def test_a_surrender_loses_half_the_bet() -> None:
    assert result(one(10, 6, surrendered=True), (10,), False, LATE) == -0.5


def test_an_early_surrender_says_nothing_about_the_dealers_hidden_card() -> None:
    """It comes before the dealer looks, so the round that shows no more may still have been a blackjack."""
    early = Rules(surrender="early")
    given_up = one(10, 6, surrendered=True)
    assert result(given_up, (1,), False, early) == -0.5
    assert result(given_up, (1,), True, early) is None  # did the insurance win?
    assert result(given_up, (1,), True, LATE) == -1.0  # no: the dealer had looked
    assert result(given_up, (1, 10), True, early) == 0.5  # half a bet lost, the insurance won


def test_nothing_is_given_back_if_i_give_up_after_the_dealer_has_found_a_blackjack() -> None:
    """Where he looks before a late surrender, it can only have been said, but not been done."""
    given_up = one(10, 6, surrendered=True)
    assert result(given_up, (10, 1), False, LATE) == -1.0
    assert result(given_up, (1, 10), True, LATE) == 0.0  # the insurance makes up for it
    assert result(given_up, (10, 1), False, Rules(surrender="early")) == -0.5


def test_a_pair_that_is_split_when_the_dealer_has_found_a_blackjack_is_still_one_bet() -> None:
    split = (Played((8,), from_split=True), Played((8,), from_split=True))
    assert result(split, (10, 1), False, S17) == -1.0
    assert result(split, (1, 10), True, S17) == 0.0
    assert (
        result(split, (10, 1), False, Rules(dealer_peeks=False)) is None
    )  # it has, and its cards are missing


def test_without_a_look_for_blackjack_it_takes_doubled_bets_too_and_late_surrender() -> None:
    no_peek = Rules(dealer_peeks=False, surrender="late")
    assert result(one(5, 6, 10, doubled=True), (10, 1), False, no_peek) == -2.0
    assert result(one(10, 6, surrendered=True), (10,), False, no_peek) is None
    assert result(one(10, 6, surrendered=True), (10, 1), False, no_peek) == -1.0
    assert result(one(10, 6, surrendered=True), (10, 9), False, no_peek) == -0.5


@pytest.mark.parametrize(
    ("hands", "dealer", "came_to"),
    [
        (one(10, 10), (1, 10), 0.0),  # the hand loses one bet, the insurance wins one
        (one(10, 9), (1, 7), 1.5 - 1.0),  # the hand wins, the half bet of the insurance is lost
        (one(10, 6, 9), (1,), -1.5),  # I drew, so the dealer had no blackjack
        (one(1, 10), (1, 10), 1.0),  # even money
    ],
)
def test_insurance_is_paid_2_to_1(hands, dealer, came_to) -> None:
    assert result(hands, dealer, True, S17) == came_to


def test_insurance_without_the_hidden_card_stays_open() -> None:
    assert result(one(10, 9), (1,), True, S17) is None


def test_agrees_with_the_made_up_tables_own_scoring_over_thousands_of_rounds() -> None:
    """The practice table scores its rounds by itself. Random moves give splits, doubles and busts."""
    rules = Rules(decks=6, double_after_split=True, max_split_hands=4)
    choose = random.Random(11)
    table = mock.Game(
        rules,
        mock.HouseStyle(),
        seats=2,
        seed=5,
        rounds=3000,
        policy=lambda asked: choose.choice(asked.options),
    )
    worth = {"win": 1.0, "lose": -1.0, "push": 0.0, "blackjack": 1.5, "bust": -1.0}
    seen: dict[str, int] = {}
    for step in table.steps():
        match step:
            case mock.StartRound():
                hands, doubled, dealer, hidden = [[]], [False], [], []
            case mock.Deal(owner=mock.ME, hand=n, card=card, doubled=twice):
                hands[n].append(card.value)
                doubled[n] = doubled[n] or twice
            case mock.Deal(owner=mock.DEALER, card=card, face_up=face_up):
                (dealer if face_up else hidden).append(card.value)
            case mock.Split(owner=mock.ME, hand=n):
                hands[n : n + 1] = [[hands[n][0]], [hands[n][1]]]
                doubled[n : n + 1] = [False, False]
            case mock.Reveal():
                dealer += hidden
            case mock.EndRound(results=results):
                mine = tuple(
                    Played(tuple(cards), double, from_split=len(hands) > 1)
                    for cards, double in zip(hands, doubled, strict=True)
                )
                scored = sum(
                    worth[r] * (2 if d else 1) for r, d in zip(results[mock.ME], doubled, strict=True)
                )
                assert result(mine, dealer, False, rules) == scored, (mine, dealer, results[mock.ME])
                for outcome in results[mock.ME]:
                    seen[outcome] = seen.get(outcome, 0) + 1
                seen["split"] = seen.get("split", 0) + (len(hands) > 1)
                seen["double"] = seen.get("double", 0) + any(doubled)
    assert min(seen.values()) > 20, seen


# -- The balance --


def won(card: int = 1) -> MyRound:
    return MyRound((card, card + 1), one(10, 9), (10, 7))


def lost(card: int = 1) -> MyRound:
    return MyRound((card, card + 1), one(10, 7), (10, 9))


def dealing(card: int = 1) -> MyRound:
    return MyRound((card, card + 1), one(10, 7), (10,), open=True)


def money_with(offer: float = 25.0, balance: float = 1000.0) -> Bankroll:
    money = Bankroll(balance, min_bet=10.0)
    money.offer(offer)
    return money


def test_a_round_is_played_for_the_bet_that_was_suggested() -> None:
    money = money_with()
    money.follow([won()], S17)

    assert money.balance == 1025.0
    assert money.last == LastRound(25.0, 25.0)


def test_the_bet_of_a_round_is_the_one_suggested_when_it_began() -> None:
    money = money_with()
    money.follow([dealing()], S17)
    money.offer(40.0)  # for the round after this one

    assert money.stake == 25.0
    money.follow([lost()], S17)
    assert money.balance == 975.0
    assert money.stake == 40.0


def test_the_bet_of_a_round_holds_when_it_goes_on_after_a_window() -> None:
    """The others have got cards, and I have not. Then something covers the table, which seems to be empty."""
    money = money_with(offer=100.0)
    money.round_is([7, 8])
    money.round_is([])
    money.offer(15.0)  # for what seems to be the next round
    assert money.stake == 15.0

    money.round_is([7, 8])
    assert money.stake == 100.0
    money.follow([dealing()], S17)
    assert money.stake == 100.0


def test_a_part_of_a_round_that_seemed_to_be_the_next_one_changes_no_bet() -> None:
    money = money_with(offer=100.0)
    money.round_is([7, 8])
    money.offer(15.0)
    money.round_is([17])  # the first of its cards that come to light again, which is counted a second time
    assert money.stake == 15.0
    money.round_is([7, 17, 8, 18])  # the numbers that they have had
    assert money.stake == 100.0

    money.offer(40.0)
    money.round_is([19])
    assert money.stake == 40.0


def test_a_round_that_begins_anew_gets_the_newest_bet() -> None:
    """Its first card was none, and has been taken back."""
    money = money_with(offer=100.0)
    money.round_is([7])
    money.round_is([])
    money.offer(40.0)
    money.round_is([8])
    assert money.stake == 40.0


def test_a_card_that_was_counted_too_early_does_not_bring_its_bet_along() -> None:
    """It was taken for one of the last round, and is the first of the next one."""
    money = money_with(offer=100.0)
    money.round_is([7, 8])
    money.offer(40.0)
    money.round_is([8])
    assert money.stake == 40.0


def test_a_round_that_was_played_although_it_should_not_have_been_counts_as_the_minimum() -> None:
    money = money_with(offer=0.0)
    assert money.stake == 0.0
    money.follow([lost()], S17)

    assert money.balance == 990.0


def test_what_the_user_says_they_bet_counts_for_one_round() -> None:
    money = money_with()
    money.say(100.0)
    assert money.stake == 100.0
    money.follow([won(1)], S17)
    assert money.balance == 1100.0

    money.follow([won(1), won(3)], S17)
    assert money.balance == 1125.0


def test_the_bet_of_the_present_round_can_still_be_changed() -> None:
    money = money_with()
    money.follow([dealing()], S17)
    money.say(50.0)
    money.follow([lost()], S17)

    assert money.balance == 950.0


def test_a_round_that_is_taken_back_is_paid_back() -> None:
    money = money_with()
    money.follow([won()], S17)
    money.follow([], S17)

    assert money.balance == 1000.0
    assert money.last is None


def test_a_round_keeps_its_bet_when_a_card_of_it_is_taken_back() -> None:
    money = money_with()
    money.follow([MyRound((1, 2, 3), one(10, 2, 5), (10,), open=True)], S17)
    money.offer(40.0)
    money.follow([MyRound((2, 3), one(10, 9), (10, 7))], S17)

    assert money.balance == 1025.0


def test_a_corrected_balance_stays_right_when_a_round_turns_out_otherwise() -> None:
    money = money_with(offer=10.0)
    money.follow([lost()], S17)
    money.correct(500.0)
    assert money.balance == 500.0

    money.follow([won()], S17)  # a card was named wrong
    assert money.balance == 520.0


def test_rounds_of_shoes_that_are_forgotten_stay_counted() -> None:
    money = money_with(offer=10.0)
    money.follow([won()], S17)
    money.follow([], S17, forgotten=[won()])

    assert money.balance == 1010.0


def test_a_round_whose_end_was_not_seen_changes_nothing_and_that_is_said() -> None:
    money = money_with()
    money.follow([MyRound((1, 2), one(10, 8), (10,))], S17)

    assert money.balance == 1000.0
    assert money.last == LastRound(None, 25.0)


def test_the_last_round_is_still_the_one_before_while_the_next_is_dealt() -> None:
    money = money_with()
    money.follow([won(1)], S17)
    money.follow([won(1), dealing(3)], S17)

    assert money.last == LastRound(25.0, 25.0)


def test_a_round_counts_as_soon_as_its_end_shows() -> None:
    money = money_with()
    money.follow([MyRound((1, 2), one(10, 9), (10, 7), open=True)], S17)

    assert money.balance == 1025.0
    assert money.last == LastRound(25.0, 25.0)


def test_a_round_that_still_lies_on_the_table_after_a_restart_is_not_counted_twice() -> None:
    before = money_with()
    before.follow([won(1)], S17)
    money = Bankroll(before.balance, min_bet=10.0, counted=before.counted)
    money.offer(25.0)
    money.follow([MyRound((1, 2), one(9, 10), (7, 10), open=True)], S17)  # the same cards, found lying there

    assert money.balance == 1025.0 and money.last is None
    money.follow([won(1), lost(3)], S17)
    assert money.balance == 1000.0


def test_only_the_first_round_after_a_restart_can_be_one_that_was_counted_before() -> None:
    money = Bankroll(1000.0, min_bet=10.0, counted=((9, 10), (7, 10)))
    money.offer(25.0)
    money.follow([lost(1)], S17)
    money.follow([lost(1), MyRound((3, 4), one(10, 9), (10, 7))], S17)

    assert money.balance == 1000.0  # lost one, won one


def test_typed_cards_are_always_counted() -> None:
    money = Bankroll(1000.0, min_bet=10.0, counted=((9, 10), (7, 10)))
    money.offer(25.0)
    money.follow([MyRound((-2, -3), one(10, 9), (10, 7))], S17)

    assert money.balance == 1025.0


def test_what_was_counted_last_is_the_newest_round_that_has_ended() -> None:
    money = money_with()
    assert money.counted is None
    money.follow([won(1), dealing(3)], S17)

    assert money.counted == ((9, 10), (7, 10))


# -- A bet the user named stays with its round --


def test_a_named_bet_is_not_lost_when_its_round_is_taken_back_and_entered_again() -> None:
    money = money_with()
    money.follow([dealing(1)], S17)
    money.say(100.0)
    money.follow([], S17)  # a wrong card was taken back
    money.offer(30.0)
    money.follow([won(3)], S17)

    assert money.balance == 1100.0 and money.last == LastRound(100.0, 100.0)


def test_a_bet_named_for_the_next_round_outlasts_cards_that_were_taken_for_mine() -> None:
    money = money_with()
    money.say(100.0)
    money.follow([dealing(1)], S17)  # they turn out to be another player's
    money.follow([], S17)
    money.follow([won(3)], S17)

    assert money.balance == 1100.0


def test_a_round_entered_again_keeps_the_bet_it_was_dealt_for() -> None:
    money = money_with()
    money.follow([won(1)], S17)
    money.follow([], S17)
    money.offer(40.0)  # worked out from what was seen until then
    money.follow([won(3)], S17)

    assert money.balance == 1025.0


def test_a_round_that_goes_on_keeps_its_bet_and_leaves_none_to_the_next_one() -> None:
    """A window had covered it, and when its cards were counted a second time they seemed to be another round."""
    money = money_with()
    money.follow([dealing(1)], S17)
    money.offer(40.0)
    money.follow([won(1), dealing(3)], S17)
    assert money.stake == 40.0

    money.follow([MyRound((1, 2, 3, 4), one(10, 9), (10,), open=True)], S17)
    assert money.stake == 25.0
    money.offer(60.0)
    money.follow([MyRound((1, 2, 3, 4), one(10, 9), (10, 7)), dealing(5)], S17)
    assert money.stake == 60.0 and money.balance == 1025.0


@pytest.mark.parametrize("named_before", [False, True])
def test_a_bet_named_for_cards_that_were_counted_a_second_time_is_that_of_their_round(named_before) -> None:
    money = money_with()
    money.follow([dealing(1)], S17)
    if named_before:
        money.say(50.0)
    money.follow([won(1), dealing(3)], S17)
    money.say(100.0)
    money.follow([MyRound((1, 2, 3, 4), one(10, 9), (10, 7))], S17)
    assert money.balance == 1100.0


def test_the_bet_that_was_named_last_holds_whichever_cards_of_the_round_come_back() -> None:
    money = money_with(offer=10)
    money.say(5)
    money.follow([MyRound((1, 2), one(10, 6), (10,), open=True)], S17)
    money.follow([MyRound((2,), one(6), (10,), open=True)], S17)  # the first card was none of mine
    money.say(75)
    money.follow([MyRound((2, 1), one(6, 10), (10,), open=True)], S17)  # it was, after all
    assert money.stake == 75


def test_a_bet_named_for_the_next_round_is_still_for_that_one_when_the_present_one_goes_on() -> None:
    """The table was covered, so the round seemed to be over, and the panel asked for the bet on the next one."""
    money = money_with(offer=10)
    money.follow([dealing(1)], S17)
    money.follow([won(1)], S17)
    money.say(50)
    money.follow([won(1), dealing(3)], S17)  # the old cards, one after the other
    money.follow([won(1), MyRound((3, 4, 5), one(10, 9, 2), (10,), open=True)], S17)
    assert money.stake == 50

    goes_on = MyRound((1, 2, 3, 4, 5), one(10, 9), (10,), open=True)
    money.follow([goes_on], S17)
    assert money.stake == 10
    money.follow([goes_on], S17)
    over = MyRound((1, 2, 3, 4, 5), one(10, 9), (10, 7))
    money.follow([over], S17)
    assert money.balance == 1010 and money.stake == 50
    money.follow([over, dealing(6)], S17)
    assert money.stake == 50
    money.follow([over, lost(6), dealing(8)], S17)
    assert money.stake == 10 and money.balance == 960


def test_a_round_that_went_on_leaves_no_bet_behind_even_if_none_of_its_cards_count() -> None:
    """I had taken back a 10 that the screen had found. Then a window covered the table, and the 10 was the first card
    to come to light: it looked like a new round."""
    money = money_with(offer=10)
    money.follow([dealing(1)], S17)
    over = MyRound((1, 2), one(10, 6), (10,))
    money.offer(20)
    money.follow([over, MyRound((9,), one(10), (), open=True)], S17)
    money.follow([MyRound((1, 2), one(10, 6), (10,), open=True)], S17)  # it was the old one
    money.follow([over], S17)
    money.offer(25)
    money.follow([over, MyRound((11,), one(10), (), open=True)], S17)
    assert money.stake == 25


def test_the_next_round_does_not_get_the_bet_of_a_card_that_was_never_its_own() -> None:
    """The same again, and a second window covered the table before the next picture: the old round went on and seemed
    to be over at once."""
    money = money_with(offer=10)
    money.follow([dealing(1)], S17)
    over = MyRound((1, 2), one(10, 6), (10,))
    money.follow([over, MyRound((9,), one(10), (), open=True)], S17)
    money.follow([over], S17)
    money.offer(25)
    money.follow([over, MyRound((11,), one(10), (), open=True)], S17)
    assert money.stake == 25


def test_a_round_that_turns_out_to_be_two_leaves_the_later_one_the_bet_that_was_suggested() -> None:
    """The table was chosen again, its cards seemed to be the same ones, and I say that they are not."""
    money = Bankroll(1000, min_bet=10)
    money.offer(20)
    money.follow([MyRound((1, 2), one(10, 6), (9,), open=True)], S17)
    money.say(50)
    money.follow([MyRound((1, 2, 11, 12), one(10, 5), (9,), open=True)], S17)
    assert money.stake == 50
    first = MyRound((1, 2), one(10, 6), (9, 8))
    money.follow([first, MyRound((11, 12), one(10, 5), (9,), open=True)], S17)
    assert money.stake == 20 and money.last == LastRound(-50, 50)
    money.follow([first, MyRound((11, 12), one(10, 5), (9, 8))], S17)
    assert money.balance == 930


def test_the_bet_of_a_round_that_was_never_mine_is_not_carried_to_another_one() -> None:
    money = money_with()
    money.follow([won(1)], S17)
    money.follow([], S17)
    money.offer(40.0)
    money.follow([lost(3)], S17)  # other cards altogether

    assert money.balance == 960.0


def test_a_bet_of_nothing_is_taken_at_its_word() -> None:
    money = money_with()
    money.say(0.0)
    money.follow([lost(1)], S17)

    assert money.balance == 1000.0 and money.last == LastRound(0.0, 0.0)


def test_an_answer_about_the_round_on_the_table_does_not_land_on_the_next_one() -> None:
    money = money_with()
    money.follow([dealing(1)], S17)
    asked = money.about()
    money.follow([lost(1), dealing(3)], S17)  # dealt on while the question was open
    money.say(100.0, asked)

    assert money.balance == 900.0
    assert money.stake == 25.0


def test_an_answer_about_the_next_round_finds_it_even_if_it_has_been_dealt_meanwhile() -> None:
    money = money_with()
    money.follow([won(1)], S17)
    asked = money.about()
    money.follow([won(1), lost(3)], S17)
    money.say(100.0, asked)

    assert money.balance == 925.0


def test_an_answer_finds_its_round_although_its_cards_were_counted_anew() -> None:
    money = money_with()
    money.follow([dealing(1)], S17)
    asked = money.about()
    money.follow([dealing(3)], S17)  # the same cards under new numbers
    money.say(100.0, asked)

    assert money.stake == 100.0


def test_a_dealer_with_three_cards_has_no_blackjack() -> None:
    """One that was added afterwards stands at the end, so a 10 and an ace may seem to have come first."""
    assert result(one(10, 8), (10, 1, 6), False, S17) == 1.0


# -- What a round came to does not change afterwards --


def test_a_round_keeps_being_settled_by_the_rules_it_was_played_by() -> None:
    soft = MyRound((1, 2), one(10, 8), (1, 6))  # the dealer stands on a soft 17, or not
    money = money_with(offer=10.0)
    money.follow([soft], S17)
    money.follow([soft], H17)  # another table from now on

    assert money.balance == 1010.0 and money.last == LastRound(10.0, 10.0)


def test_the_round_on_the_table_follows_rules_that_are_put_right() -> None:
    money = money_with(offer=10.0)
    money.follow([MyRound((1, 2), one(10, 8), (1, 6), open=True)], H17)
    money.follow([MyRound((1, 2), one(10, 8), (1, 6))], S17)

    assert money.balance == 1000.0  # it ended under H17, where the dealer had to draw
    money = money_with(offer=10.0)
    money.follow([MyRound((1, 2), one(10, 8), (1, 6), open=True)], H17)
    money.follow([MyRound((1, 2), one(10, 8), (1, 6), open=True)], S17)
    assert money.balance == 1010.0


@pytest.mark.parametrize(
    ("kept", "found"),
    [
        (((6, 10, 10), (10,)), MyRound((1, 2, 3), one(10, 6, 10), (10, 7))),  # bust, then the card was turned
        (((1, 10), (6,)), MyRound((1, 2), one(1, 10), (6, 9))),  # a blackjack, likewise
    ],
)
def test_a_round_is_known_again_after_a_restart_although_the_dealer_has_turned_more(kept, found) -> None:
    money = Bankroll(1000.0, min_bet=10.0, counted=kept)
    money.offer(25.0)
    money.follow([found], S17)

    assert money.balance == 1000.0


def test_a_new_round_with_the_same_cards_and_less_of_the_dealer_is_counted_after_a_restart() -> None:
    money = Bankroll(1000.0, min_bet=10.0, counted=((9, 10), (7, 10)))
    money.offer(25.0)
    money.follow([MyRound((1, 2), one(10, 9), (10,), open=True)], S17)
    money.follow([MyRound((1, 2), one(10, 9), (10, 8))], S17)

    assert money.balance == 1025.0


# -- Rounds that are put right after they ended --


def filled_in(*cards: int, ids: tuple[int, ...], dealer: tuple[int, ...] = (10, 7)) -> MyRound:
    """A round that is over, in which all of my cards were entered afterwards."""
    return MyRound(ids, one(*cards), dealer, added_later=True)


def test_a_named_bet_is_for_the_next_round_not_for_an_old_one_that_is_filled_in() -> None:
    money = money_with(offer=0.0)
    money.say(200.0)
    money.follow([filled_in(10, 9, ids=(-1, -2))], S17)

    assert money.stake == 200.0
    assert money.balance == 1010.0  # the old one counts as the smallest bet


def test_the_bet_of_a_round_stays_when_my_cards_in_it_are_put_right_afterwards() -> None:
    money = money_with(offer=100.0)
    money.follow([won(1)], S17)
    money.offer(10.0)
    money.follow([], S17)  # both cards of mine taken away
    money.follow([filled_in(10, ids=(-6,))], S17)  # the right ones, one by one
    money.follow([filled_in(10, 10, ids=(-6, -7))], S17)

    assert money.balance == 1100.0 and money.last == LastRound(100.0, 100.0)


def test_and_so_does_a_bet_that_was_named() -> None:
    money = money_with()
    money.follow([dealing(1)], S17)
    money.say(100.0)
    money.follow([won(1)], S17)
    money.follow([], S17)
    money.follow([filled_in(10, 10, ids=(-6, -7))], S17)

    assert money.balance == 1100.0 and money.stake == 25.0


# -- What the session report needs to know --

GOOD, BAD = EdgeEstimate(0.01, 1.2, "exact"), EdgeEstimate(-0.02, 1.3, "exact")


def test_every_round_is_listed_with_its_bet_and_with_what_that_was_worth_before_the_deal() -> None:
    money = Bankroll(1000.0, min_bet=10.0)
    money.offer(25.0, GOOD)
    money.follow([dealing()], S17)
    assert money.played == ()  # it is not over

    money.offer(40.0, BAD)  # for the round after this one
    money.follow([replace(lost(), shoe=2, number=7)], S17)
    assert money.played == (PlayedRound(2, 7, 25.0, -25.0, 0.01, 1.2),)


def test_a_round_counts_in_the_list_from_when_it_counts_in_the_balance() -> None:
    money = money_with()
    money.follow([MyRound((1, 2), one(10, 9), (10, 7), open=True)], S17)
    assert [r.net for r in money.played] == [25.0]


def test_a_round_whose_end_was_not_seen_is_listed_as_such() -> None:
    money = money_with()
    money.follow([MyRound((1, 2), one(10, 8), (10,)), won(3)], S17)
    assert [(r.net, r.stake) for r in money.played] == [(None, 25.0), (25.0, 25.0)]


def test_a_round_that_begins_before_the_maths_is_ready_has_no_odds() -> None:
    money = Bankroll(1000.0, min_bet=10.0)
    money.follow([lost()], S17)
    (played,) = money.played
    assert (played.stake, played.edge, played.variance) == (10.0, None, None)


def test_rounds_of_shoes_that_are_forgotten_stay_in_the_list_and_in_their_order() -> None:
    money = money_with(offer=10.0)
    first, second, third = (replace(won(1 + 2 * n), number=1 + n) for n in range(3))
    money.follow([first, second], S17)
    money.follow([second, third], S17, forgotten=[first])
    money.follow([third], S17, forgotten=[second])

    assert [r.number for r in money.played] == [1, 2, 3]
    assert money.balance == 1000.0 + sum(r.net for r in money.played)


def test_a_round_that_was_counted_before_a_restart_is_not_listed_again() -> None:
    money = Bankroll(1025.0, min_bet=10.0, counted=((9, 10), (7, 10)))
    money.offer(25.0)
    money.follow([MyRound((1, 2), one(9, 10), (7, 10), open=True)], S17)
    assert money.played == ()
    money.follow([won(1), lost(3)], S17)
    assert [r.net for r in money.played] == [-25.0]
    money.follow([lost(3)], S17, forgotten=[won(1)])
    assert [r.net for r in money.played] == [-25.0]


def test_a_round_entered_again_keeps_the_odds_it_was_dealt_with() -> None:
    money = Bankroll(1000.0, min_bet=10.0)
    money.offer(25.0, GOOD)
    money.follow([won(1)], S17)
    money.follow([], S17)
    money.offer(40.0, BAD)
    money.follow([won(3)], S17)
    assert [(r.stake, r.edge) for r in money.played] == [(25.0, 0.01)]

    money.follow([], S17)
    money.follow([lost(5)], S17)  # other cards altogether
    assert [(r.stake, r.edge) for r in money.played] == [(40.0, -0.02)]


def test_a_named_bet_changes_nothing_about_the_odds() -> None:
    money = Bankroll(1000.0, min_bet=10.0)
    money.offer(25.0, GOOD)
    money.say(100.0)
    money.follow([won(1)], S17)
    assert [(r.stake, r.net, r.edge) for r in money.played] == [(100.0, 100.0, 0.01)]


def test_the_odds_of_a_round_hold_when_it_goes_on_after_a_window() -> None:
    money = Bankroll(1000.0, min_bet=10.0)
    money.offer(25.0, GOOD)
    money.round_is([1, 2])
    money.round_is([])
    money.offer(15.0, BAD)  # for what seems to be the next round
    money.round_is([1, 2])
    money.follow([won(1)], S17)
    assert [(r.stake, r.edge) for r in money.played] == [(25.0, 0.01)]


def test_what_mistakes_gave_up_belongs_to_their_round() -> None:
    money = money_with(offer=10.0)
    first, second = won(1), replace(lost(3), number=2)
    money.follow([first, second], S17)
    money.judge(1, 2, moves=3, mistakes=1, ev_lost=0.25)
    assert [(r.moves, r.mistakes, r.ev_lost) for r in money.played] == [(0, 0, 0.0), (3, 1, 0.25)]

    money.judge(1, 2, moves=2, mistakes=0, ev_lost=0.0)  # the round has turned out otherwise
    assert [(r.moves, r.mistakes, r.ev_lost) for r in money.played] == [(0, 0, 0.0), (2, 0, 0.0)]

    money.judge(1, 2, moves=1, mistakes=0, ev_lost=0.0, unjudged=2)
    assert [(r.moves, r.unjudged) for r in money.played] == [(0, 0), (1, 2)]


def test_a_judgement_that_comes_late_still_reaches_its_round() -> None:
    money = money_with(offer=10.0)
    money.follow([won(1)], S17)
    money.follow([], S17, forgotten=[won(1)])
    money.judge(1, 1, moves=1, mistakes=1, ev_lost=0.5, unjudged=1)
    assert [(r.moves, r.mistakes, r.ev_lost, r.unjudged) for r in money.played] == [(1, 1, 0.5, 1)]
