import re


def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/interfaces.py", ('''@dataclass(frozen=True, slots=True)
class CardsCleared:
    """These cards have been taken off the table while the round goes on, such as those of a player who has gone bust.

    Emitted whenever that changes, with all of them: a card that is no longer among them lies there again.
    """

    cards: tuple[int, ...]


''', ''), ('''@dataclass(frozen=True, slots=True)
class RoundGoesOn:
''', '''@dataclass(frozen=True, slots=True)
class HandsCleared:
    """These hands have been taken off the table while the round goes on, such as that of a player who has gone bust.

    Emitted whenever that changes, with all of them: a hand that is no longer among them lies there again. Their cards
    stay counted. But whoever looks at the table afresh need not look for them.
    """

    hands: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class RoundGoesOn:
'''), ('''    | CardsCleared
    | HandsLayout
''', '''    | HandsCleared
    | HandsLayout
'''))
patch("src/blackjack_coach/vision/tracker.py", ('''    CardsCleared,
''', ''), ('''    HandsLayout,
''', '''    HandsCleared,
    HandsLayout,
'''), ('''    #: Where its cards were when all of them could be seen and lay still.
    layout: dict[_Card, Rect] = field(default_factory=dict)
''', '''    #: Where its cards were when all of them could be seen and lay still.
    layout: dict[_Card, Rect] = field(default_factory=dict)
    #: It was seen to be taken off the table while others stayed.
    cleared: bool = False
'''), ('''        #: The cards of this round that are known to have been taken off the table, as last reported.
        self._taken_off: tuple[int, ...] = ()
''', '''        #: The hands of this round that have been taken off the table already, as last reported.
        self._cleared: tuple[tuple[int, ...], ...] = ()
'''), ('''        return events + self._reseat() + self._note_taken_off(t)

    def _note_taken_off(self, t: float) -> list[TableEvent]:
        """Hands that are gone while others of this round still lie there."""
        gone = [h for h in self._hands if h.away and t - max(c.seen_at for c in h.cards) >= _CLEARED]
        cards = tuple(sorted(c.id for hand in gone for c in hand.real_cards))
        if cards == self._taken_off or all(c.hidden for c in self._cards()):
            return []
        self._taken_off = cards
        return [CardsCleared(cards)]
''', '''        events += self._reseat()
        return events + (self._cleared_hands(t) if covered is not None else [])

    def _cleared_hands(self, t: float) -> list[TableEvent]:
        """Reports which hands have been taken off the table while others of this round still lie there. Such a hand
        is only back if its cards are seen again, and not when something else lies in its place later."""
        if all(c.hidden for c in self._cards()):
            return []
        for hand in self._hands:
            if hand.cleared:
                hand.cleared = all(c.gone for c in hand.cards)
            else:
                hand.cleared = hand.away and t - max(c.seen_at for c in hand.cards) >= _CLEARED
        cleared = tuple(sorted(tuple(c.id for c in h.real_cards) for h in self._hands if h.cleared))
        if cleared == self._cleared:
            return []
        self._cleared = cleared
        return [HandsCleared(cleared)]
'''))
patch("src/blackjack_coach/app/session.py", ('''    CardsCleared,
''', ''), ('''    HandsLayout,
''', '''    HandsCleared,
    HandsLayout,
'''), ('''        #: Cards that were taken off the table, as far as that was seen in this look, and in those before it.
        self._cleared, self._cleared_before = frozenset[int](), frozenset[int]()
''', '''        #: Hands that were taken off the table during their round, seen in this look, and in those before it.
        self._cleared: tuple[tuple[int, ...], ...] = ()
        self._cleared_before: tuple[tuple[int, ...], ...] = ()
'''), ('''            case CardsCleared(cards=cards):
                self._cleared = frozenset(cards)
''', '''            case HandsCleared(hands=hands):
                self._cleared = hands
'''), ('''        self._cleared, self._cleared_before = frozenset(), self._cleared_before | self._cleared
        numbered = tuple(self._numbered(e) for e in events)
        self._take_look(tuple(e for e in numbered if not isinstance(e, HandTotal | CardsCleared)))
        for event in numbered:
            if isinstance(event, HandTotal | CardsCleared):
                self._do(event)
''', '''        self._cleared, self._cleared_before = (), self._cleared_before + self._cleared
        numbered = tuple(self._numbered(e) for e in events)
        self._take_look(tuple(e for e in numbered if not isinstance(e, HandTotal | HandsCleared)))
        for event in numbered:
            if isinstance(event, HandTotal | HandsCleared):
                self._do(event)
'''), ('''        known = [c for c in self._known_round(self._as_it_is_now(end)[0]) if c.id not in self._cleared_before]
''', '''        known = self._not_cleared(self._known_round(self._as_it_is_now(end)[0]), shown)
'''), ('''    def _end_of_known_round(self) -> int:
''', '''    def _not_cleared(
        self, known: Sequence[same_round.Counted], shown: Sequence[same_round.Shown]
    ) -> list[same_round.Counted]:
        """The cards that are still on the table. A hand that was seen to go is there after all if all of it is shown."""
        gone = {i for hand in self._cleared_before for i in hand}
        lying = [c for c in known if c.id not in gone]
        taken = same_round.pair_up(lying, shown).values()
        left = [s for s in shown if s not in taken]
        for ids in self._cleared_before:
            hand = [c for c in known if c.id in ids]
            pairs = same_round.pair_up(hand, left)
            if len(pairs) == len(hand) and all(c.fits(pairs[c.id]) for c in hand):
                gone.difference_update(ids)
                left = [s for s in left if s not in pairs.values()]
        return [c for c in known if c.id not in gone]

    def _end_of_known_round(self) -> int:
'''), ('''        case HandsLayout(hands=groups):
''', '''        case HandsLayout(hands=groups) | HandsCleared(hands=groups):
'''), ('''        case HandTotal(cards=cards) | CardsCleared(cards=cards):
''', '''        case HandTotal(cards=cards):
'''))

# The tests.
patch("tests/vision/test_tracker.py", ('''    CardsCleared,
''', ''), ('''    HandsLayout,
''', '''    HandsCleared,
    HandsLayout,
'''), ('''def test_a_hand_that_is_taken_off_the_table_while_the_round_goes_on_is_told():
    """Another player has gone bust. Whoever looks at the table afresh later should not look for these cards."""
    table = Table()
    number = numbers(table.show(f"{ROUND} {BUST}", pictures=10))
    gone = CardsCleared(tuple(number[label] for label in ("8", "5", "K")))
    assert table.seconds(3, ROUND) == [gone]
    assert table.seconds(1) == [NewRound(pytest.approx(table.t - 1 + 1 / 15))]


def test_cards_that_lie_there_again_were_not_taken_off_the_table():
    table = Table()
    table.show(f"{ROUND} {BUST}", pictures=10)
    table.seconds(2, ROUND)
    assert table.seconds(1, f"{ROUND} {BUST}") == [CardsCleared(())]


@pytest.mark.parametrize("why", ["something lies over it", "only for a moment", "a single card"])
def test_a_hand_that_cannot_be_seen_is_not_always_taken_off_the_table(why):
    table, hand = Table(), BUST.split()[0] if why == "a single card" else BUST
    table.show(f"{ROUND} {hand}", pictures=10)
    if why == "something lies over it":
        table.covered = lambda place: True
    assert table.seconds(0.3 if why == "only for a moment" else 3, ROUND) == []
''', '''def bust_neighbour() -> tuple[Table, HandsCleared]:
    """Another player has gone bust, and then that hand is taken off the table."""
    table = Table()
    table.covered = lambda place: False
    number = numbers(table.show(f"{ROUND} {BUST}", pictures=10))
    return table, HandsCleared((tuple(number[label] for label in ("8", "5", "K")),))


def test_a_hand_that_is_taken_off_the_table_while_the_round_goes_on_is_told():
    """Whoever looks at the table afresh later should not look for these cards."""
    table, gone = bust_neighbour()
    assert table.seconds(3, ROUND) == [gone]
    bare = table.t + 1 / 15
    assert table.seconds(1) == [NewRound(pytest.approx(bare))]
    assert table.show("2p@500,400", pictures=3)[0] == HandsCleared(())


def test_a_hand_that_lies_there_again_was_not_taken_off_the_table():
    table, gone = bust_neighbour()
    assert table.seconds(2, ROUND) == [gone]
    assert table.seconds(1, f"{ROUND} {BUST}") == [HandsCleared(())]


def test_a_hand_that_was_taken_off_the_table_is_not_back_when_something_else_lies_there():
    table, gone = bust_neighbour()
    assert table.seconds(2, ROUND) == [gone]
    table.covered = lambda place: True
    assert table.seconds(2, ROUND) == []


@pytest.mark.parametrize("why", ["something lies over it", "only for a moment", "nobody can tell"])
def test_a_hand_that_cannot_be_seen_is_not_always_taken_off_the_table(why):
    table, _ = bust_neighbour()
    if why == "something lies over it":
        table.covered = lambda place: True
    elif why == "nobody can tell":
        table.covered = None
    assert table.seconds(0.3 if why == "only for a moment" else 3, ROUND) == []


def test_a_single_card_that_cannot_be_seen_was_not_taken_off_the_table():
    """The mouse pointer may lie on it."""
    table = Table()
    table.covered = lambda place: False
    table.show(f"{ROUND} 8o@100,300", pictures=10)
    assert table.seconds(3, ROUND) == []
'''))
p = "tests/app/test_session.py"
s = open(p).read()
s = s.replace("    CardsCleared,\n", "")
assert s.count("    HandsLayout,\n") == 1
s = s.replace("    HandsLayout,\n", "    HandsCleared,\n    HandsLayout,\n")
s = s.replace("CardsCleared((4, 5, 6))", "HandsCleared(((4, 5, 6),))").replace("CardsCleared(())", "HandsCleared(())")
s = s.replace("CardsCleared(tuple(range(10, 19)))", "HandsCleared((tuple(range(10, 15)), tuple(range(15, 19))))")
assert "CardsCleared" not in s
old = s[s.index("    def test_a_card_like_one_that_was_only_covered_is_that_one(self):"):s.index("    def test_many_cards_that_were_cleared_away_are_no_sign_of_another_round(self):")]
new = '''    def test_a_card_like_one_that_was_only_covered_is_that_one(self):
        """It was cleared away for a moment, as it seemed, but it was back before the first look."""
        s = play(screen(), *self.BUST, HandsCleared(((4, 5, 6),)), HandsCleared(()))
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        others = seen(4, "9", Zone.OTHER), seen(5, "3", Zone.OTHER, joins=4), seen(6, "Q", Zone.OTHER, joins=5)
        play(s, AnswerRound(True), *others)
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10))

    def test_a_hand_that_seemed_to_be_cleared_away_but_lies_there_is_not_counted_again(self):
        s = play(screen(), *self.BUST, HandsCleared(((4, 5, 6),)))
        s.first_look(self.BUST)
        assert s.round == 1 and s.questions() == ()
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10))

'''
s = s.replace(old, new)
open(p, "w").write(s)
