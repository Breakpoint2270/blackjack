def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/interfaces.py", ('''@dataclass(frozen=True, slots=True)
class RoundGoesOn:
''', '''@dataclass(frozen=True, slots=True)
class CardsCleared:
    """These cards have been taken off the table while the round goes on, such as those of a player who has gone bust.

    Emitted whenever that changes, with all of them: a card that is no longer among them lies there again.
    """

    cards: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RoundGoesOn:
'''), ('''type TableEvent = (
    CardSeen | CardRelabelled | CardRetracted | HandsLayout | HandTotal | NewRound | RoundGoesOn | ShuffleSeen
)''', '''type TableEvent = (
    CardSeen
    | CardRelabelled
    | CardRetracted
    | CardsCleared
    | HandsLayout
    | HandTotal
    | NewRound
    | RoundGoesOn
    | ShuffleSeen
)'''))
patch("src/blackjack_coach/vision/tracker.py", ('''    CardRetracted,
''', '''    CardRetracted,
    CardsCleared,
'''), ('''        #: After a picture without any card: the hands that lay there a moment ago, until one of them is back.
        self._vanished: list[list[_Card]] = []
''', '''        #: After a picture without any card: the hands that lay there a moment ago, until one of them is back.
        self._vanished: list[list[_Card]] = []
        #: The cards of this round that are known to have been taken off the table, as last reported.
        self._taken_off: tuple[int, ...] = ()
'''), ('''        events += self._phantoms(t, still_there)
        events += self._take_back_the_remnants()
        self._notice_new_size()
        return events + self._reseat()
''', '''        events += self._phantoms(t, still_there)
        events += self._take_back_the_remnants()
        self._notice_new_size()
        return events + self._reseat() + self._note_taken_off(t)

    def _note_taken_off(self, t: float) -> list[TableEvent]:
        """Hands that are gone while others of this round still lie there."""
        gone = [h for h in self._hands if h.away and t - max(c.seen_at for c in h.cards) >= _CLEARED]
        cards = tuple(sorted(c.id for hand in gone for c in hand.real_cards))
        if cards == self._taken_off or all(c.hidden for c in self._cards()):
            return []
        self._taken_off = cards
        return [CardsCleared(cards)]
'''))
patch("src/blackjack_coach/app/session.py", ('''        self._printed = PrintedTotals()
        self._state = self._replayed(())
''', '''        self._printed = PrintedTotals()
        #: Cards that were taken off the table, as far as that was seen in this look, and in those before it.
        self._cleared, self._cleared_before = frozenset[int](), frozenset[int]()
        self._state = self._replayed(())
'''), ('''            case HandTotal():
                self._printed.note(item)
            case RoundGoesOn():
''', '''            case HandTotal():
                self._printed.note(item)
            case CardsCleared(cards=cards):
                self._cleared = frozenset(cards)
            case RoundGoesOn():
'''), ('''        self._first_id = self._last_id
        self._taken_back, self._reported_over = set(), None
        numbered = tuple(self._numbered(e) for e in events)
        self._take_look(tuple(e for e in numbered if not isinstance(e, HandTotal)))
        for event in numbered:
            if isinstance(event, HandTotal):
                self._do(event)
''', '''        self._first_id = self._last_id
        self._taken_back, self._reported_over = set(), None
        self._cleared, self._cleared_before = frozenset(), self._cleared_before | self._cleared
        numbered = tuple(self._numbered(e) for e in events)
        self._take_look(tuple(e for e in numbered if not isinstance(e, HandTotal | CardsCleared)))
        for event in numbered:
            if isinstance(event, HandTotal | CardsCleared):
                self._do(event)
'''), ('''        known = self._known_round(self._as_it_is_now(end)[0])
''', '''        known = [c for c in self._known_round(self._as_it_is_now(end)[0]) if c.id not in self._cleared_before]
'''), ('''        case HandTotal(cards=cards):
            return replace(item, cards=tuple(i + first for i in cards))
''', '''        case HandTotal(cards=cards) | CardsCleared(cards=cards):
            return replace(item, cards=tuple(i + first for i in cards))
'''))
import re
for p, after in (("src/blackjack_coach/app/session.py", "    CardRetracted,\n"), ("tests/app/test_session.py", "    CardRetracted,\n")):
    s = open(p).read()
    assert s.count(after) == 1, (p, s.count(after))
    s = s.replace(after, after + "    CardsCleared,\n")
    open(p, "w").write(s)
