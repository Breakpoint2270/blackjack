"""The settings say how the table plays. When the cards show otherwise, the panel says so."""

import pytest

from blackjack_coach.interfaces import (
    Action,
    AddCard,
    CorrectCard,
    HandsLayout,
    NewRound,
    ReportAction,
    Rules,
    Shuffle,
    StartNewRound,
    Undo,
    Zone,
)

from .test_session import manual, play, screen, seen

H17 = Rules(hit_soft_17=True)
LATE = Rules(surrender="late", hit_soft_17=True)


def me(value):
    return AddCard(value, Zone.PLAYER)


def dealer(value):
    return AddCard(value, Zone.DEALER)


def draws_on_soft_17():
    """I stand on 19. The dealer has 6 and an ace, and takes another card."""
    return (me(10), dealer(6), me(9), dealer(1), dealer(5), StartNewRound())


def stands_on_soft_17():
    """I stand on 19. The dealer has 6 and an ace, and takes no more."""
    return (me(10), dealer(6), me(9), dealer(1), StartNewRound())


class TestTheDealerAndSoft17:
    def test_he_draws_at_a_table_where_he_should_stand(self):
        doubt = play(manual(), *draws_on_soft_17()).rules_doubt()
        assert doubt == "Round 1: the dealer hit a soft 17. Your settings say the dealer stands on it."

    def test_he_draws_where_he_should(self):
        assert play(manual(H17), *draws_on_soft_17()).rules_doubt() == ""

    def test_he_stands_where_he_should(self):
        assert play(manual(), *stands_on_soft_17()).rules_doubt() == ""

    def test_standing_is_said_the_second_time(self):
        """A card of his may simply be missing, which looks the same."""
        s = play(manual(H17), *stands_on_soft_17())
        assert s.rules_doubt() == ""
        play(s, *stands_on_soft_17())
        assert s.rules_doubt() == (
            "The dealer stood on a soft 17 in rounds 1 and 2. Your settings say the dealer hits it."
        )

    def test_one_round_of_each_is_no_ground_for_either(self):
        s = play(manual(H17), *stands_on_soft_17(), *draws_on_soft_17(), *stands_on_soft_17())
        assert s.rules_doubt() == ""  # two against one is not enough where the rounds disagree
        assert play(manual(), *draws_on_soft_17(), *stands_on_soft_17()).rules_doubt() == ""

    @pytest.mark.parametrize(
        "mine",
        [
            pytest.param((me(10), dealer(6), me(9), me(5)), id="I am bust"),
            pytest.param((me(1), dealer(6), me(10)), id="I have a blackjack"),
        ],
    )
    def test_he_need_not_draw_when_i_am_out(self, mine):
        s = manual(H17)
        for _ in range(2):
            play(s, *mine, dealer(1), StartNewRound())
        assert s.rules_doubt() == ""

    def test_nor_when_i_have_surrendered(self):
        s = manual(LATE)
        for _ in range(2):
            play(s, me(10), dealer(6), me(5), ReportAction(Action.SURRENDER), dealer(1), StartNewRound())
        assert s.rules_doubt() == ""

    def test_a_hard_17_is_no_soft_one(self):
        s = manual(H17)
        for _ in range(2):
            play(s, me(10), dealer(10), me(9), dealer(7), StartNewRound())
        assert s.rules_doubt() == ""


class TestACardThatWasTypedInAfterwards:
    """Its place among the dealer's cards says nothing about when it was dealt. Here he had 6, 10 and an ace: a
    hard 17, not a soft one that he went on to hit."""

    def table(self):
        cards = (seen(1, "10"), seen(2, "6", Zone.DEALER), seen(3, "9"), seen(4, "A", Zone.DEALER))
        return play(screen(), *cards)

    def test_while_the_round_is_on(self):
        s = play(self.table(), dealer(10))
        assert s.rules_doubt() == ""
        play(s, NewRound(9.0))
        assert s.rules_doubt() == ""

    def test_after_the_round_is_over(self):
        s = play(self.table(), NewRound(9.0), AddCard(10, Zone.DEALER, round=1))
        assert s.rules_doubt() == ""


class TestWhatIsPutRight:
    def test_a_card_that_was_read_wrong(self):
        s = play(manual(), *draws_on_soft_17())
        ace = next(c for c in s.past_rounds()[0].dealer if c.label == "A")
        play(s, CorrectCard(ace.card_id, "10"))
        assert s.rules_doubt() == ""

    def test_a_round_that_is_taken_back(self):
        s = play(manual(), *draws_on_soft_17())
        play(s, Undo(), Undo())
        assert s.rules_doubt() == ""

    def test_new_settings(self):
        s = play(manual(), *draws_on_soft_17())
        s.set_rules(H17)
        assert s.rules_doubt() == ""


class TestAShuffle:
    def test_what_was_seen_is_not_forgotten(self):
        s = play(manual(), *draws_on_soft_17(), Shuffle())
        assert (
            s.rules_doubt()
            == "An earlier shoe: the dealer hit a soft 17. Your settings say the dealer stands on it."
        )

    def test_the_round_on_the_table_when_the_shuffle_comes_counts_too(self):
        s = play(manual(), me(10), dealer(6), me(9), dealer(1), dealer(5), Shuffle())
        assert "hit a soft 17" in s.rules_doubt()

    def test_a_shuffle_that_is_taken_back(self):
        s = play(manual(), *draws_on_soft_17(), Shuffle(), Undo())
        assert s.rules_doubt().startswith("Round 1:")


def split_eights(*more):
    """Two eights against a six, split, seen on the screen."""
    cards = (seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1,), (3,))))
    return (*cards, *more)


class TestAfterASplit:
    def test_a_doubled_hand_where_that_is_not_allowed(self):
        s = play(screen(), *split_eights(seen(4, "3", joins=1), seen(5, "K", joins=1, turned=True)))
        play(s, seen(6, "10", Zone.DEALER), StartNewRound())
        assert s.rules_doubt() == "Round 1: a split hand was doubled. Your settings do not allow that."

    def test_and_where_it_is(self):
        rules = Rules(double_after_split=True)
        s = play(screen(rules), *split_eights(seen(4, "3", joins=1), seen(5, "K", joins=1, turned=True)))
        play(s, seen(6, "10", Zone.DEALER), StartNewRound())
        assert s.rules_doubt() == ""

    def test_more_hands_than_the_table_allows(self):
        s = play(screen(), seen(1, "8"), seen(2, "6", Zone.DEALER), seen(3, "8"), HandsLayout(((1,), (3,))))
        play(s, seen(4, "8", joins=1), HandsLayout(((1,), (4,), (3,))), StartNewRound())
        assert s.rules_doubt() == "Round 1: you had 3 hands. Your settings allow 2 after splitting."

    def test_split_aces_that_took_more_than_one_card(self):
        s = play(screen(), seen(1, "A"), seen(2, "6", Zone.DEALER), seen(3, "A"), HandsLayout(((1,), (3,))))
        play(s, seen(4, "5", joins=1), seen(5, "3", joins=1), StartNewRound())
        assert s.rules_doubt() == (
            "Round 1: a split ace was given a second card. Your settings say split aces take one."
        )

    def test_split_aces_where_they_may(self):
        rules = Rules(hit_split_aces=True)
        s = play(screen(rules), seen(1, "A"), seen(2, "6", Zone.DEALER), seen(3, "A"))
        play(s, HandsLayout(((1,), (3,))), seen(4, "5", joins=1), seen(5, "3", joins=1), StartNewRound())
        assert s.rules_doubt() == ""
