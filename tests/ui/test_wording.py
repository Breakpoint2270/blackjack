"""What the panel says. No widgets here: a state goes in, words and numbers come out."""

from dataclasses import replace

import pytest

from blackjack_coach.interfaces import (
    Action,
    BetAdvice,
    CardView,
    EdgeEstimate,
    Guess,
    LastRound,
    Level,
    Mode,
    PanelState,
    ShuffleQuestion,
    Zone,
)
from blackjack_coach.ui.wording import (
    AdviceMemory,
    Tone,
    balance_text,
    bet_text,
    call_for,
    decisions_text,
    edge_text,
    footer_status,
    guidance,
    heat_text,
    insurance_line,
    last_text,
    money,
    options,
    percent,
    signed,
    signed_percent,
    stake_text,
    status_text,
    why_line,
)

from .builders import advice, cards, hand, sixteen_against_ten


def call(state, memory=None):
    memory = memory or AdviceMemory()
    memory.update(state)
    return call_for(state, memory)


class TestNumbers:
    @pytest.mark.parametrize(
        ("value", "text"),
        [
            (0.678829, "+0.679"),
            (-0.516139, "−0.516"),
            (0.0, "0.000"),
            (-0.0004, "0.000"),
            (-1.07195, "−1.072"),
        ],
    )
    def test_evs_have_a_sign_and_three_decimals(self, value, text):
        assert signed(value, 3) == text

    def test_percentages(self):
        assert percent(0.61634) == "61.6%"
        assert percent(1) == "100.0%"
        assert signed_percent(0.0042) == "+0.42%"
        assert signed_percent(-0.0061) == "−0.61%"
        assert signed_percent(0.00001) == "0.00%"

    @pytest.mark.parametrize(("amount", "text"), [(25, "25"), (1250.0, "1,250"), (12.5, "12.50"), (0, "0")])
    def test_money_shows_cents_only_when_there_are_some(self, amount, text):
        assert money(amount) == text


class TestOptions:
    def test_best_first_with_what_each_one_costs(self):
        rows = options(sixteen_against_ten().hands[0].advice)
        assert [r.action for r in rows] == [Action.HIT, Action.STAND, Action.DOUBLE]
        assert [r.ev_text for r in rows] == ["−0.536", "−0.541", "−1.072"]
        assert [r.loss_text for r in rows] == ["best", "−0.005", "−0.536"]
        assert rows[0].loss == 0

    def test_the_named_best_move_comes_first_even_in_a_tie(self):
        tied = replace(advice(("9", "2"), "6", {Action.HIT: 0.3, Action.DOUBLE: 0.3}), best=Action.DOUBLE)
        assert [r.action for r in options(tied)] == [Action.DOUBLE, Action.HIT]

    def test_a_tiny_difference_is_not_shown_as_nothing(self):
        rows = options(advice(("9", "2"), "6", {Action.HIT: 0.30001, Action.STAND: 0.3}))
        assert rows[1].loss_text == "under 0.001"


class TestCall:
    def test_a_decision(self):
        got = call(sixteen_against_ten())
        assert got.word == "Hit"
        assert got.ev_text == "−0.536"
        assert got.tone is Tone.MOVE and got.action is Action.HIT
        assert got.detail == "16 against 10"

    def test_soft_hand_against_an_ace(self):
        answer = advice(("A", "7"), "A", {Action.HIT: -0.095, Action.STAND: -0.100}, insurance=-0.07)
        got = call(PanelState(hands=(hand("A", "7", advice=answer),), dealer=cards("A", first_id=90)))
        assert got.detail == "Soft 18 against an ace"

    def test_an_unsure_card_in_the_decision_is_mentioned(self):
        state = sixteen_against_ten()
        mine = replace(state.hands[0], cards=cards("10", "6", unsure=(1,)))
        assert call(replace(state, hands=(mine,))).detail == "16 against 10, check the marked card"
        dealer = cards("K", first_id=90, unsure=(0,))
        assert call(replace(state, dealer=dealer)).detail == "16 against 10, check the marked card"

    def test_a_total_that_does_not_fit_makes_the_decision_doubtful(self):
        state = sixteen_against_ten()
        mine, dealers = state.hands[0].cards, state.dealer

        def detail(*doubted, **kw):
            ids = tuple(card.card_id for card in doubted)
            return call(replace(state, doubted=ids, **kw)).detail

        assert detail(*mine) == "16 against 10, check the cards"
        assert detail(*dealers) == "16 against 10, check the cards"
        assert detail(*cards("9", "9", first_id=50)) == "16 against 10"
        other = ShuffleQuestion("The shoe looks full again.")
        assert detail(*mine, question=other) == "16 against 10, check the cards", "whatever is being asked"

    def test_split_hands_say_which_one(self):
        first = hand("8", "K", status="done", from_split=True)
        evs = {Action.HIT: -0.2, Action.STAND: -0.5}
        second = hand(
            "8", "4", first_id=5, from_split=True, advice=advice(("8", "4"), "7", evs, from_split=True)
        )
        state = PanelState(hands=(first, second), active_hand=1, dealer=cards("7", first_id=90))
        assert call(state).detail == "Right hand: 12 against 7"

    @pytest.mark.parametrize(
        ("mode", "mine", "dealer", "detail"),
        [
            (Mode.SCREEN, (), ("7",), "Waiting for your first card"),
            (Mode.SCREEN, ("10",), (), "Waiting for the dealer's card"),
            (Mode.SCREEN, ("10", "6"), (), "Waiting for the dealer's card"),
            (Mode.SCREEN, ("10",), ("7",), "Waiting for your second card"),
            (Mode.MANUAL, ("10",), (), "Enter the dealer's card"),
            (Mode.MANUAL, ("10",), ("7",), "Enter your second card"),
        ],
    )
    def test_cards_still_missing(self, mode, mine, dealer, detail):
        hands = (hand(*mine, status="waiting"),) if mine else ()
        got = call(PanelState(mode=mode, hands=hands, dealer=cards(*dealer, first_id=90)))
        assert (got.word, got.detail, got.tone) == ("Dealing", detail, Tone.QUIET)

    def test_a_split_hand_waits_for_its_second_card(self):
        one = hand("8", status="waiting", from_split=True)
        two = hand("8", first_id=2, status="waiting", from_split=True)
        state = PanelState(mode=Mode.MANUAL, hands=(one, two), active_hand=1, dealer=cards("7", first_id=90))
        assert call(state).detail == "Enter a card for the right hand"

    @pytest.mark.parametrize(
        ("guess", "detail"),
        [
            (Guess(Action.SPLIT, Action.SPLIT, 0.0), "Good split. Enter a card for the left hand"),
            (Guess(Action.SPLIT, Action.HIT, 0.0), "Good split. Enter a card for the left hand"),
            (Guess(Action.SPLIT, Action.STAND, 0.506), "You said split. Stand is 0.506 better."),
        ],
    )
    def test_until_then_it_says_whether_the_split_was_right(self, guess, detail):
        hands = tuple(hand("8", first_id=n, status="waiting", from_split=True, guess=guess) for n in (1, 2))
        state = PanelState(mode=Mode.MANUAL, test_me=True, hands=hands, dealer=cards("7", first_id=90))
        assert (call(state).word, call(state).detail) == ("Dealing", detail)

    def test_more_than_two_split_hands_are_numbered_from_the_left(self):
        hands = tuple(hand("8", first_id=n, status="waiting", from_split=True) for n in (1, 2, 3))
        state = PanelState(mode=Mode.MANUAL, hands=hands, active_hand=2, dealer=cards("7", first_id=90))
        assert call(state).detail == "Enter a card for hand 3"

    @pytest.mark.parametrize(
        ("labels", "status", "word", "detail"),
        [
            (("A", "K"), "blackjack", "Blackjack", "Nothing to decide"),
            (("10", "6", "9"), "bust", "Bust", "25 is over 21"),
            (("10", "6", "5"), "21", "21", "Nothing to decide"),
            (("10", "8"), "done", "Done", "No more moves on this hand"),
        ],
    )
    def test_finished_hands(self, labels, status, word, detail):
        got = call(PanelState(hands=(hand(*labels, status=status),), dealer=cards("6", first_id=90)))
        assert (got.word, got.detail, got.tone) == (word, detail, Tone.QUIET)

    def test_between_rounds_the_call_is_the_bet(self):
        bet = BetAdvice(25, False, 0.0042, 40.0, "Half Kelly on a small edge.")
        got = call(PanelState(bet=bet, edge=EdgeEstimate(0.0042, 1.3, "exact")))
        assert (got.word, got.detail, got.tone) == ("Bet 25", "Half Kelly on a small edge.", Tone.ACT)

    def test_sitting_out(self):
        bet = BetAdvice(0, True, -0.0061, 0.0, "The house is ahead by 0.61%.")
        got = call(PanelState(bet=bet))
        assert (got.word, got.detail, got.tone) == ("Sit out", "The house is ahead by 0.61%.", Tone.QUIET)

    @pytest.mark.parametrize(
        ("reason", "shown"),
        [
            ("The house has the edge (-0.61%). Sit this one out.", "The house has the edge (−0.61%)."),
            ("Sit this one out.", "Sit this one out."),
            ("Bets of 10-500 are possible.", "Bets of 10-500 are possible."),
        ],
    )
    def test_the_reason_does_not_repeat_the_call_and_uses_a_real_minus(self, reason, shown):
        assert call(PanelState(bet=BetAdvice(0, True, -0.0061, 0.0, reason))).detail == shown

    def test_before_the_first_card(self):
        assert call(PanelState(mode=Mode.MANUAL)).detail == "Enter the first card on the pad"
        assert call(PanelState(mode=Mode.SCREEN)).detail == "Waiting for the first card"

    def test_next_bet_still_being_worked_out(self):
        got = call(PanelState(edge_pending=True))
        assert (got.word, got.detail) == ("Thinking", "Working out the next bet")

    @pytest.mark.parametrize(
        ("level", "word"), [(Level.BUSY, "Getting ready"), (Level.ERROR, "Needs attention")]
    )
    def test_messages_take_the_call_while_nothing_is_dealt(self, level, word):
        got = call(PanelState(level=level, status="Something to read."))
        assert (got.word, got.detail) == (word, "Something to read.")

    def test_an_error_never_hides_a_decision(self):
        assert call(sixteen_against_ten(level=Level.ERROR, status="Capture stopped.")).word == "Hit"

    def test_paused_comes_before_everything(self):
        got = call(sixteen_against_ten(paused=True))
        assert (got.word, got.tone) == ("Paused", Tone.QUIET)
        assert got.detail == "Press play to go on"
        assert "not being followed" in call(PanelState(mode=Mode.SCREEN, paused=True)).detail

    def test_no_answer_and_none_on_its_way(self):
        state = PanelState(hands=(hand("10", "6"),), dealer=cards("K", first_id=90))
        assert call(state).word == "No advice"


class TestThinking:
    def test_a_new_situation_shows_no_old_advice(self):
        memory = AdviceMemory()
        call(sixteen_against_ten(), memory)
        next_card = hand("10", "6", "2", pending=True)
        got = call(PanelState(hands=(next_card,), dealer=cards("K", first_id=90)), memory)
        assert (got.word, got.detail, got.ev_text) == ("Thinking", "18 against 10", "")

    def test_the_same_situation_keeps_its_advice_while_the_numbers_are_refreshed(self):
        """Another player's card changes the shoe a little. The panel must not blink for that."""
        memory = AdviceMemory()
        call(sixteen_against_ten(), memory)
        state = sixteen_against_ten()
        waiting = replace(state, hands=(replace(state.hands[0], advice=None, pending=True),))
        got = call(waiting, memory)
        assert (got.word, got.ev_text, got.stale) == ("Hit", "−0.536", True)
        assert call(waiting, memory).word == "Hit", "it holds for as long as the engine needs"

    def test_advice_is_forgotten_with_its_hand(self):
        memory = AdviceMemory()
        state = sixteen_against_ten()
        call(state, memory)
        call(PanelState(), memory)
        waiting = replace(state, hands=(replace(state.hands[0], advice=None, pending=True),))
        assert call(waiting, memory).word == "Thinking"

    def test_a_different_dealer_card_is_a_different_situation(self):
        memory = AdviceMemory()
        state = sixteen_against_ten()
        call(state, memory)
        waiting = replace(
            state, hands=(replace(state.hands[0], advice=None, pending=True),), dealer=cards("6")
        )
        assert call(waiting, memory).word == "Thinking"


class TestInsurance:
    def ask(self, ev):
        answer = advice(("10", "9"), "A", {Action.STAND: -0.1, Action.HIT: -0.6}, insurance=ev)
        return insurance_line(answer)

    def test_good(self):
        line = self.ask(0.0421)
        assert (line.text, line.ev_text, line.take) == ("Take insurance", "+0.042", True)

    def test_bad(self):
        line = self.ask(-0.0733)
        assert (line.text, line.ev_text, line.take) == ("Skip insurance", "−0.073", False)

    def test_exactly_fair_is_not_worth_taking(self):
        assert self.ask(0.0).take is False

    def test_not_offered(self):
        assert self.ask(None) is None
        assert insurance_line(None) is None


class TestTheRest:
    def test_edge_and_bet(self):
        state = PanelState(
            edge=EdgeEstimate(-0.0061, 1.3, "exact"), bet=BetAdvice(0, True, -0.0061, 0, "No.")
        )
        assert edge_text(state) == "−0.61%"
        assert bet_text(state) == "Sit out"
        assert bet_text(PanelState(bet=BetAdvice(1250, False, 0.01, 1300, ""))) == "1,250"
        assert (edge_text(PanelState()), bet_text(PanelState())) == ("–", "–")

    def test_the_balance_and_what_is_on_the_round(self):
        state = PanelState(balance=10_037.5, stake=25.0)
        assert (balance_text(state), stake_text(state)) == ("10,037.50", "25")
        assert stake_text(PanelState(stake=0.0)) == "–"

    def test_the_last_round(self):
        assert last_text(PanelState()) == "–"
        assert last_text(PanelState(last_round=LastRound(25.0, 25.0))) == "+25"
        assert last_text(PanelState(last_round=LastRound(-12.5, 25.0))) == "−12.50"
        assert last_text(PanelState(last_round=LastRound(0.0, 25.0))) == "even"
        assert last_text(PanelState(last_round=LastRound(None, 25.0))) == "unclear"

    def test_the_table_is_hot_when_the_cards_left_favour_the_player(self):
        assert heat_text(PanelState()) == "–"
        assert heat_text(PanelState(edge=EdgeEstimate(0.004, 1.3, "exact"))) == "Hot"
        assert heat_text(PanelState(edge=EdgeEstimate(-0.004, 1.3, "exact"))) == "Cold"
        assert heat_text(PanelState(edge=EdgeEstimate(0.0, 1.3, "exact"))) == "Cold"

    def test_decisions(self):
        assert decisions_text(PanelState()) == "No decisions logged yet"
        assert (
            decisions_text(PanelState(decisions_logged=1, ev_lost=0.004))
            == "1 decision logged, 0.00 bets given up"
        )
        assert (
            decisions_text(PanelState(decisions_logged=42, ev_lost=0.312))
            == "42 decisions logged, 0.31 bets given up"
        )

    def test_the_status_is_said_once(self):
        ready = PanelState(status="All good")
        assert footer_status(ready, call(ready)) == "All good"
        failed = PanelState(status="No screen.", level=Level.ERROR)
        assert call(failed).detail == "No screen."
        assert footer_status(failed, call(failed)) == ""
        failed_in_a_hand = sixteen_against_ten(status="No screen.", level=Level.ERROR)
        assert footer_status(failed_in_a_hand, call(failed_in_a_hand)) == "No screen."
        paused = PanelState(paused=True)
        assert footer_status(paused, call(paused)) == ""

    def test_guidance_only_before_the_first_card(self):
        assert "every card you see" in guidance(PanelState(mode=Mode.MANUAL))
        assert "Click a card" in guidance(PanelState(mode=Mode.SCREEN))
        assert "+" in guidance(PanelState(mode=Mode.SCREEN))
        assert "+" in guidance(PanelState(mode=Mode.MANUAL))
        assert guidance(sixteen_against_ten()) == ""
        assert guidance(PanelState(others=cards("5"))) == ""

    def test_status_is_never_empty(self):
        assert status_text(PanelState(status="All good")) == "All good"
        assert status_text(PanelState(mode=Mode.SCREEN)) == "Watching the table"
        assert status_text(PanelState(mode=Mode.MANUAL)) == "Cards are entered by hand"
        assert status_text(PanelState(mode=Mode.SCREEN, paused=True)) == "Paused"

    def test_nothing_ever_sounds_like_a_prediction(self):
        """A shuffled shoe is random (SPEC, ground rule 1)."""
        states = [sixteen_against_ten(), PanelState(), PanelState(target=Zone.DEALER)]
        for state in states:
            text = f"{call(state).word} {call(state).detail}".lower()
            assert "predict" not in text and "will be" not in text


class TestWhyTheMoveIsNotTheBooks:
    """The line says so when the best move here is not what basic strategy does, and what makes the difference."""

    def answer(self, basic):
        stand_is_best = {Action.STAND: -0.50, Action.HIT: -0.52}
        return replace(advice(("10", "6"), "10", stand_is_best), basic=basic)

    def test_a_high_or_low_count(self):
        assert why_line(self.answer(Action.HIT), 3.21) == "Basic strategy: hit. Count +3.2: stand."
        assert why_line(self.answer(Action.HIT), -1.0) == "Basic strategy: hit. Count −1.0: stand."

    def test_near_zero_it_is_the_cards_themselves(self):
        assert why_line(self.answer(Action.HIT), 0.4) == "Basic strategy: hit. These cards: stand."

    def test_nothing_where_both_agree_or_nothing_is_known(self):
        assert why_line(self.answer(Action.STAND), 3.0) == ""
        assert why_line(self.answer(None), 3.0) == ""
        assert why_line(None, 3.0) == ""


class TestShuffleNow:
    def test_it_takes_the_place_of_the_bet(self):
        state = PanelState(shuffle_now=True, true_count=-1.4, mode=Mode.MANUAL)
        got = call(state)
        assert (got.word, got.tone) == ("Shuffle", Tone.ACT)
        assert got.detail == "Count −1.4 and you are alone. Start a new shoe, then press Shuffle."


class TestTestMe:
    """The best move is held back until the user has said what they would do."""

    def held_back(self, **hand):
        ready = sixteen_against_ten(test_me=True)
        return replace(ready, hands=(replace(ready.hands[0], hidden=True, **hand),))

    def answered(self, chosen, cost, **hand):
        ready = sixteen_against_ten(test_me=True)
        return replace(ready, hands=(replace(ready.hands[0], guess=Guess(chosen, Action.HIT, cost), **hand),))

    def test_the_call_asks_and_gives_nothing_away(self):
        asked = call(self.held_back())
        assert (asked.word, asked.detail, asked.tone) == ("Your move?", "16 against 10", Tone.ACT)
        assert asked.action is None and asked.ev_text == ""

    def test_a_card_that_needs_a_look_is_still_pointed_out(self):
        state = self.held_back(cards=(CardView(1, "10"), CardView(2, "6", unsure=True)))
        assert call(state).detail == "16 against 10, check the marked card"

    def test_while_the_maths_works_out_a_new_hand_it_says_so(self):
        assert call(self.held_back(advice=None, pending=True)).word == "Thinking"

    def test_what_was_said_is_kept_from_the_memory_of_earlier_advice(self):
        """Another player's card sends the engine back to work. The best move must not show in the meantime."""
        memory = AdviceMemory()
        state = self.held_back()
        memory.update(state)
        refreshed = self.held_back(advice=None, pending=True)
        memory.update(refreshed)
        assert call_for(refreshed, memory).word == "Your move?"

    @pytest.mark.parametrize(
        ("chosen", "cost", "text"),
        [
            (Action.HIT, 0.0, "You said hit. That is best."),
            (Action.DOUBLE, 0.536, "You said double. Hit is 0.536 better."),
            (Action.STAND, 0.0004, "You said stand. Hit is under 0.001 better."),
            (Action.STAND, 0.0, "You said stand. Hit is no better."),  # two moves that are exactly as good
        ],
    )
    def test_the_call_says_how_the_answer_was(self, chosen, cost, text):
        playing = call(self.answered(chosen, cost))
        assert (playing.word, playing.detail, playing.tone) == ("Hit", text, Tone.MOVE)
        done = call(self.answered(chosen, cost, status="done", advice=None))  # I said that I did it
        assert (done.word, done.detail) == ("Done", text)

    def test_the_score_stands_where_the_log_is_counted(self):
        state = PanelState(test_me=True, score=(7, 9), decisions_logged=12, ev_lost=0.5)
        assert decisions_text(state) == "Test me: 7 of 9 right"
        assert decisions_text(replace(state, score=(0, 0))) == "Test me: say what you would do"
        assert "12 decisions" in decisions_text(replace(state, test_me=False))
