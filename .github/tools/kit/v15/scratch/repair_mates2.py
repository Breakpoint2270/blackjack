from pathlib import Path
p = Path("src/blackjack_coach/vision/tracker.py"); s = p.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
sub('''        seen = replace(seen, cards=tuple(self._as_it_was(c, still_there) for c in seen.cards))
        mine = self._drawn_smaller(seen)
        seated = (c if _is_in(c, mine) else self._as_seated(c, still_there) for c in seen.cards)
''', '''        seen = replace(seen, cards=tuple(self._as_it_was(c, seen.cards, still_there) for c in seen.cards))
        mine = self._drawn_smaller(seen)
        seated = (c if _is_in(c, mine) else self._as_seated(c, seen.cards, still_there) for c in seen.cards)
''')
sub('''    def _known_there(self, card: DetectedCard, still_there: StillThere | None) -> _Card | None:
''', '''    def _known_there(
        self, card: DetectedCard, picture: Sequence[DetectedCard], still_there: StillThere | None
    ) -> _Card | None:
''')
sub('''        One that was lost from sight before may have been taken away. Then no part of it can be seen here.
        """
        known = [c for hand in (*self._hands, *self._leftovers) for c in hand.cards]
        here = [c for c in known if _shared(c.box, card.box) >= 0.5]
        here = [c for c in here if not c.hidden or still_there is None or still_there(c.latest)]
        return max(here, key=lambda c: _shared(c.box, card.box), default=None)
''', '''        One that was lost from sight before may have been taken away. Then no part of it can be seen here. And if the
        cards beside it have gone with this picture, it has gone with them, and this one is of the next round.
        """

        def has_gone(known: _Card, hand: _Hand) -> bool:
            if known.hidden:
                return still_there is not None and not still_there(known.latest)
            beside = [c for c in hand.cards if c is not known and not c.hidden]
            left = (d for c in beside for d in picture if d.label == c.label and _is_still(c.box, d.box))
            return bool(beside) and next(left, None) is None

        here = {
            known: _shared(known.box, card.box)
            for hand in (*self._hands, *self._leftovers)
            for known in hand.cards
            if _shared(known.box, card.box) >= 0.5 and not has_gone(known, hand)
        }
        return max(here, key=lambda known: here[known], default=None)
''')
sub('''    def _as_it_was(self, card: DetectedCard, still_there: StillThere | None) -> DetectedCard:
''', '''    def _as_it_was(
        self, card: DetectedCard, picture: Sequence[DetectedCard], still_there: StillThere | None
    ) -> DetectedCard:
''')
sub('''    def _as_seated(self, card: DetectedCard, still_there: StillThere | None) -> DetectedCard:
''', '''    def _as_seated(
        self, card: DetectedCard, picture: Sequence[DetectedCard], still_there: StillThere | None
    ) -> DetectedCard:
''')
sub("known = self._known_there(card, still_there)", "known = self._known_there(card, picture, still_there)", 2)
p.write_text(s)
