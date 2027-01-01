"""Cards the screen missed: a + at the end of every row, a picker that stays open, and the rounds that are
over, so that a card that was missed or misread can still be put right after the table has moved on."""

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton

from blackjack_coach.interfaces import (
    Action,
    AddCard,
    CardView,
    CorrectCard,
    CountCard,
    LastRound,
    Mode,
    MoveView,
    PanelState,
    RoundView,
    SayMove,
    Zone,
)
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import panel_samples

from .builders import cards, hand, sixteen_against_ten
from .inspection import hard_to_read, key, overflow, texts, unnamed, visible

LEFT_BUTTON = Qt.MouseButton.LeftButton


@pytest.fixture
def panel(shown):
    panel = shown(SidePanel())
    panel.got = []
    panel.command.connect(panel.got.append)
    return panel


@pytest.fixture(scope="module")
def samples(themed):
    return panel_samples()


def click(panel, name):
    QTest.mouseClick(key(panel, name), LEFT_BUTTON)


def button_names(panel):
    return {b.accessibleName() for b in visible(panel, QAbstractButton)}


def split_table(**state):
    hands = (
        hand("8", "K", from_split=True, status="done"),
        hand("8", "3", first_id=20, from_split=True),
    )
    return PanelState(**{"hands": hands, "active_hand": 1, "dealer": cards("7", first_id=90), **state})


def typed(card_id, label):
    return CardView(card_id, label, typed=True)


def a_round(number, mine=("10", "6"), dealer=("K", "9"), others=(), first_id=200):
    ids = iter(range(first_id + 100 * number, first_id + 100 * number + 50))

    def lay(labels):
        return tuple(CardView(next(ids), label) for label in labels)

    return RoundView(number, lay(dealer), (lay(mine),) if mine else (), lay(others))


class TestPlusOnEveryRow:
    def test_dealer_you_and_others(self, panel):
        panel.render(sixteen_against_ten(others=cards("9", first_id=50)))
        assert {"Add a card to Dealer", "Add a card to You", "Add a card to Others"} <= button_names(panel)
        assert overflow(panel) == []

    def test_also_when_nothing_has_been_seen(self, panel):
        """The screen may have seen none of them."""
        panel.render(PanelState(mode=Mode.SCREEN))
        assert {"Add a card to Dealer", "Add a card to You", "Add a card to Others"} <= button_names(panel)

    def test_one_for_every_split_hand(self, panel):
        panel.render(split_table())
        assert {"Add a card to Left", "Add a card to Right"} <= button_names(panel)
        assert "Add a card to You" not in button_names(panel)

    def test_a_long_row_keeps_room_for_it(self, panel):
        many = ["A", "A", "2", "A", "3", "A", "2", "A", "A"]
        state = PanelState(hands=(hand(*many),), dealer=cards(*(["2"] * 9), first_id=100),
                           others=cards(*(["5"] * 30), first_id=300))  # fmt: skip
        panel.render(state)
        assert overflow(panel) == []
        assert {"Add a card to Dealer", "Add a card to You", "Add a card to Others"} <= button_names(panel)


class TestThePicker:
    @pytest.mark.parametrize(
        ("row", "title", "command"),
        [
            ("Dealer", "Add to the dealer", AddCard(9, Zone.DEALER)),
            ("You", "Add to your hand", AddCard(9, Zone.PLAYER)),
            ("Others", "Add to the others", AddCard(9, Zone.OTHER)),
        ],
    )
    def test_the_row_clicked_is_where_the_cards_go(self, panel, row, title, command):
        panel.render(sixteen_against_ten())
        click(panel, f"Add a card to {row}")
        assert title in texts(panel)
        assert panel.adding.isVisible() and not panel.odds.isVisible()
        click(panel, "9")
        assert panel.got == [command]
        assert overflow(panel) == [] and hard_to_read(panel) == []

    def test_it_stays_open_for_the_next_card(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        for label in ("A", "10", "10"):
            click(panel, label)
        assert panel.got == [AddCard(1, Zone.DEALER), AddCard(10, Zone.DEALER), AddCard(10, Zone.DEALER)]
        assert panel.adding.isVisible()

    def test_every_value_has_a_key(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to You")
        assert [k.accessibleName() for k in panel.adding.ranks] == ["A", *map(str, range(2, 11))]

    def test_a_split_hand_is_named(self, panel):
        panel.render(split_table())
        click(panel, "Add a card to Right")
        assert "Add to hand 2" in texts(panel)
        click(panel, "4")
        click(panel, "Destination: Hand 1")
        click(panel, "5")
        assert panel.got == [AddCard(4, Zone.PLAYER, 1), AddCard(5, Zone.PLAYER, 0)]
        assert overflow(panel) == []

    def test_the_destination_can_be_changed(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        click(panel, "Destination: Others")
        click(panel, "2")
        click(panel, "Destination: You")
        click(panel, "3")
        assert panel.got == [AddCard(2, Zone.OTHER), AddCard(3, Zone.PLAYER)]

    def test_off_the_table_only_counts_it(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        click(panel, "Destination: Off table")
        assert "Count a card off the table" in texts(panel)
        click(panel, "7")
        assert panel.got == [CountCard(7)]

    def test_the_number_keys_go_to_the_same_place(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        QTest.keyClick(panel, Qt.Key.Key_5)
        QTest.keyClick(panel, Qt.Key.Key_J)
        QTest.keyClick(panel, Qt.Key.Key_U)  # undo means what it always means
        click(panel, "Done")
        QTest.keyClick(panel, Qt.Key.Key_5)
        assert panel.got[:2] == [AddCard(5, Zone.DEALER), AddCard(10, Zone.DEALER)]
        assert panel.got[-1] == AddCard(5)
        assert len(panel.got) == 4

    @pytest.mark.parametrize("how", ["Done", "Escape"])
    def test_closing(self, panel, how):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        if how == "Done":
            click(panel, "Done")
        else:
            QTest.keyClick(panel, Qt.Key.Key_Escape)
        assert panel.odds.isVisible() and not panel.adding.isVisible()
        assert panel.got == []

    def test_says_what_was_added_and_takes_the_last_one_back(self, panel):
        before = sixteen_against_ten(added=(typed(-1, "2"),))
        panel.render(before)
        click(panel, "Add a card to Dealer")
        assert "Take back" not in button_names(panel), "nothing has been added with the picker yet"
        panel.render(replace(before, added=(typed(-1, "2"), typed(-2, "10"), typed(-3, "5"))))
        assert "Added: 10, 5" in texts(panel)
        click(panel, "Take back")
        assert panel.got == [CorrectCard(-3, None)]
        assert overflow(panel) == []

    def test_a_long_list_keeps_the_newest(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        added = (*tuple(typed(-n, "10") for n in range(1, 16)), typed(-16, "4"))
        panel.render(sixteen_against_ten(added=added))
        said = next(t for t in texts(panel) if t.startswith("Added:"))
        assert said.endswith("10, 4") and "…" in said
        assert overflow(panel) == []

    def test_updates_do_not_close_it(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        panel.render(sixteen_against_ten(others=cards("9", first_id=50)))
        assert panel.adding.isVisible()

    def test_it_replaces_the_correction_picker_and_the_other_way_round(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "You: 6")
        click(panel, "Add a card to Dealer")
        assert panel.adding.isVisible() and not panel.picker.isVisible()
        click(panel, "You: 6")
        assert panel.picker.isVisible() and not panel.adding.isVisible()

    def test_fits_in_the_smallest_room_there_is(self, panel, samples):
        panel.render(samples["fullest"])
        click(panel, "Add a card to Hand 3")
        assert overflow(panel, may_be_cut=(panel.footer.status,)) == []
        assert unnamed(panel) == []

    def test_reachable_by_keyboard(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        wanted = set(visible(panel, QAbstractButton))
        reached = set()
        panel.setFocus()
        for _ in range(3 * len(wanted)):
            QTest.keyClick(panel.focusWidget(), Qt.Key.Key_Right)
            reached.add(panel.focusWidget())
        assert reached >= wanted, [b.accessibleName() for b in wanted - reached]


class TestTheRoundsThatAreOver:
    def test_no_key_without_one(self, panel):
        panel.render(sixteen_against_ten())
        assert "Show the last round" not in button_names(panel)

    def test_shows_its_cards_in_place_of_the_table(self, panel):
        panel.render(sixteen_against_ten(past=(a_round(3, ("8", "4"), ("6", "10", "5"), ("2",)),)))
        click(panel, "Show the last round")
        assert "Last round" in texts(panel)
        assert {"You: 8", "You: 4", "Dealer: 6", "Dealer: 5", "Others: 2"} <= button_names(panel)
        assert "You: 6" not in button_names(panel), "the cards of this round are put away"
        assert "Show the last round" not in button_names(panel), "it is what is shown"
        assert panel.band.word.text() == "Hit" and panel.figures.isVisible(), "the call stays"
        assert not panel.options.isVisible()
        assert overflow(panel) == [] and hard_to_read(panel) == []

    def test_back_to_this_round(self, panel):
        panel.render(sixteen_against_ten(past=(a_round(3),)))
        click(panel, "Show the last round")
        click(panel, "Back to this round")
        assert panel.options.isVisible() and "You: 6" in button_names(panel)

    def test_a_card_of_it_can_be_changed_or_removed(self, panel):
        finished = a_round(3, ("8", "4"))
        panel.render(sixteen_against_ten(past=(finished,)))
        click(panel, "Show the last round")
        click(panel, "You: 4")
        assert "Change this 4 to" in texts(panel)
        click(panel, "9")
        assert panel.got == [CorrectCard(finished.hands[0][1].card_id, "9")]
        assert "Last round" in texts(panel) and not panel.picker.isVisible()
        assert overflow(panel) == []

    def test_a_card_can_be_added_to_it(self, panel):
        panel.render(sixteen_against_ten(past=(a_round(3),)))
        click(panel, "Show the last round")
        click(panel, "Add a card to Dealer")
        assert "Destination: Off table" not in button_names(panel)
        click(panel, "5")
        QTest.keyClick(panel, Qt.Key.Key_6)
        assert panel.got == [AddCard(5, Zone.DEALER, round=3), AddCard(6, Zone.DEALER, round=3)]
        assert overflow(panel) == []

    def test_every_round_of_the_shoe_can_be_reached(self, panel):
        past = (a_round(3, ("2",)), a_round(2, ("3",)), a_round(1, ("4",)))
        panel.render(sixteen_against_ten(past=past))
        click(panel, "Show the last round")
        assert "Newer round" not in button_names(panel)
        click(panel, "Older round")
        assert "2 rounds ago" in texts(panel) and "You: 3" in button_names(panel)
        click(panel, "Older round")
        assert "3 rounds ago" in texts(panel) and "Older round" not in button_names(panel)
        click(panel, "Newer round")
        assert "2 rounds ago" in texts(panel)

    def test_stays_on_the_round_when_another_one_ends(self, panel):
        panel.render(sixteen_against_ten(past=(a_round(3, ("2",)),)))
        click(panel, "Show the last round")
        panel.render(sixteen_against_ten(past=(a_round(4, ("7",)), a_round(3, ("2",)))))
        assert "2 rounds ago" in texts(panel) and "You: 2" in button_names(panel)

    def test_closes_when_the_round_is_gone(self, panel):
        panel.render(sixteen_against_ten(past=(a_round(3),)))
        click(panel, "Show the last round")
        click(panel, "Add a card to Dealer")
        panel.render(sixteen_against_ten())  # the shoe was shuffled
        assert panel.options.isVisible() and panel.table.isVisible()
        assert not panel.adding.isVisible()

    def test_says_that_the_cards_go_into_a_new_round_when_the_table_is_clear(self, panel):
        """Just after a round has ended, the row looks like the place for the card that was missed in it."""
        panel.render(PanelState(past=(a_round(1),)))
        click(panel, "Add a card to Dealer")
        assert "Add to the dealer, new round" in texts(panel)
        assert overflow(panel) == [] and hard_to_read(panel) == []
        panel.render(sixteen_against_ten(past=(a_round(1),)))
        assert "Add to the dealer" in texts(panel)

    def test_a_new_shoe_closes_the_picker(self, panel):
        """What was being added belongs to the old shoe. It must not go into the new one."""
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        panel.render(sixteen_against_ten(shoe=2))
        assert not panel.adding.isVisible() and panel.odds.isVisible()
        QTest.keyClick(panel, Qt.Key.Key_5)
        assert panel.got == [AddCard(5)]  # an ordinary key again, and no longer the dealer's

    def test_a_new_shoe_closes_the_card_being_changed(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "You: 6")
        panel.render(sixteen_against_ten(shoe=2))
        assert not panel.picker.isVisible()

    def test_a_round_that_ends_while_adding_is_still_the_one_added_to(self, panel):
        """The table moves on quickly. The card goes where it was meant to, not into the next round."""
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        finished = RoundView(1, cards("K", first_id=90), (cards("10", "6"),), ())
        panel.render(PanelState(past=(finished,)))
        assert panel.adding.isVisible() and "Last round" in texts(panel)
        click(panel, "7")
        assert panel.got == [AddCard(7, Zone.DEALER, round=1)]
        assert overflow(panel) == []

    def test_a_round_that_ends_while_correcting_is_still_the_one_corrected(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "You: 6")
        finished = RoundView(1, cards("K", first_id=90), (cards("10", "6"),), ())
        panel.render(PanelState(past=(finished,)))
        assert panel.picker.isVisible() and "Last round" in texts(panel)
        click(panel, "5")
        assert panel.got == [CorrectCard(2, "5")]

    def test_adding_off_the_table_does_not_move_with_the_round(self, panel):
        panel.render(sixteen_against_ten())
        click(panel, "Add a card to Dealer")
        click(panel, "Destination: Off table")
        panel.render(PanelState(past=(a_round(1),)))
        click(panel, "7")
        assert panel.got == [CountCard(7)] and panel.table.isVisible()

    def test_the_fullest_round_fits_with_the_picker(self, panel):
        hands = tuple(cards("8", "3", first_id=20 * n + 1) for n in range(4))
        finished = RoundView(
            2, cards("A", "2", "3", "4", first_id=100), hands, cards(*(["5"] * 20), first_id=300)
        )
        panel.render(PanelState(past=(finished,)))
        click(panel, "Show the last round")
        assert overflow(panel) == []
        click(panel, "Add a card to Hand 4")
        assert overflow(panel) == []
        click(panel, "4")
        assert panel.got == [AddCard(4, Zone.PLAYER, 3, round=2)]


class TestTypedCards:
    def test_a_typed_card_is_removed_not_denied(self, panel):
        mine = hand("10", "6")
        mine = replace(mine, cards=(mine.cards[0], typed(-4, "6")))
        panel.render(sixteen_against_ten(hands=(mine,)))
        click(panel, "You: 6")
        assert "Not a card" not in button_names(panel)
        click(panel, "Remove")
        assert panel.got == [CorrectCard(-4, None)]


class TestAMoveThatTheCardsDoNotShow:
    """A surrender looks like a stand, and a double whose card lies upright like a hit."""

    def a_round_with(self, *moves, mine=("6", "5", "9")):
        return replace(a_round(3, mine), moves=moves)

    def look_at(self, panel, past, **state):
        panel.render(sixteen_against_ten(past=(past,), **state))
        click(panel, "Show the last round")

    @pytest.mark.parametrize(
        "counted, other, line, offered",
        [
            (Action.DOUBLE, Action.HIT, "Counted as doubled", "I only hit"),
            (Action.HIT, Action.DOUBLE, "Counted as hit", "I doubled"),
            (Action.SURRENDER, Action.STAND, "Counted as surrendered", "I stood"),
            (Action.STAND, Action.SURRENDER, "Counted as stood", "I surrendered"),
        ],
    )
    def test_the_round_says_what_was_taken_and_offers_the_other(self, panel, counted, other, line, offered):
        self.look_at(panel, self.a_round_with(MoveView(0, counted, other, assumed=True)))
        assert line in texts(panel) and offered in button_names(panel)
        assert overflow(panel) == [] and hard_to_read(panel) == [] and unnamed(panel) == []
        click(panel, offered)
        assert panel.got == [SayMove(3, 0, other)]

    def test_what_i_said_is_not_called_counted(self, panel):
        self.look_at(panel, self.a_round_with(MoveView(0, Action.HIT, Action.DOUBLE, assumed=False)))
        assert "You hit" in texts(panel) and "I doubled" in button_names(panel)

    def test_each_hand_of_a_split_has_its_own(self, panel):
        finished = replace(
            a_round(3, ("8", "3", "10")),
            hands=(cards("8", "3", "10", first_id=300), cards("8", "3", "9", first_id=310)),
            moves=(
                MoveView(0, Action.DOUBLE, Action.HIT, assumed=True),
                MoveView(1, Action.HIT, Action.DOUBLE, assumed=True),
            ),
        )
        self.look_at(panel, finished)
        assert {"Left: I only hit", "Right: I doubled"} <= button_names(panel)
        assert overflow(panel) == []
        click(panel, "Right: I doubled")
        assert panel.got == [SayMove(3, 1, Action.DOUBLE)]

    def test_nothing_of_the_kind_where_the_cards_say_it_all(self, panel):
        self.look_at(panel, a_round(3))
        assert not {"I only hit", "I doubled", "I stood", "I surrendered"} & button_names(panel)

    def test_it_goes_with_the_round_that_is_shown(self, panel):
        newer = a_round(4, ("10", "7"))
        older = self.a_round_with(MoveView(0, Action.DOUBLE, Action.HIT, assumed=True))
        panel.render(sixteen_against_ten(past=(newer, older)))
        click(panel, "Show the last round")
        assert "I only hit" not in button_names(panel)
        click(panel, "Older round")
        assert "I only hit" in button_names(panel)
        click(panel, "Back to this round")
        assert "I only hit" not in button_names(panel)

    def test_it_makes_room_while_a_card_is_being_added(self, panel):
        self.look_at(panel, self.a_round_with(MoveView(0, Action.DOUBLE, Action.HIT, assumed=True)))
        click(panel, "Add a card to Dealer")
        assert "I only hit" not in button_names(panel)
        assert overflow(panel) == []

    def test_the_money_line_says_what_was_taken_and_leads_to_it(self, panel):
        past = self.a_round_with(MoveView(0, Action.SURRENDER, Action.STAND, assumed=True), mine=("10", "6"))
        lost = LastRound(-5.0, 10.0, assumed=Action.SURRENDER)
        panel.render(sixteen_against_ten(past=(past,), last_round=lost))
        assert "Surrender" in texts(panel) and "Last round" not in texts(panel)
        assert overflow(panel) == []
        QTest.mouseClick(panel.figures.last, LEFT_BUTTON)
        assert "I stood" in button_names(panel)

    def test_a_double_is_named_there_too(self, panel):
        panel.render(sixteen_against_ten(past=(a_round(3),), last_round=LastRound(20.0, 10.0, Action.DOUBLE)))
        assert "Doubled" in texts(panel)
        panel.render(sixteen_against_ten(past=(a_round(3),), last_round=LastRound(10.0, 10.0)))
        assert "Last round" in texts(panel) and "Doubled" not in texts(panel)
