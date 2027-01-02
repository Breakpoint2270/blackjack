from pathlib import Path
p = Path("src/blackjack_coach/vision/tracker.py"); s = p.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
sub('''        """The known card whose rank lies right here, even if more of it is seen now, or less, or it reads otherwise,
        such as when the mouse pointer touches it.

        One that was lost from sight before may have been taken away. Then no part of it can be seen here.
        """
        known = [c for hand in (*self._hands, *self._leftovers) for c in hand.cards]
        here = [
            c for c in known if _shared(c.box, card.box) >= 0.5
        ]  # no two ranks that can be seen share that much
        here = [c for c in here if not c.hidden or still_there is None or still_there(c.latest)]
        return max(here, key=lambda c: _shared(c.box, card.box), default=None)
''', '''        """The known card whose rank lies right here, even if more of it is seen now, or less, or it reads otherwise,
        as when the mouse pointer touches it. No two ranks that can both be seen share half of their place.

        One that was lost from sight before may have been taken away. Then no part of it can be seen here.
        """
        known = [c for hand in (*self._hands, *self._leftovers) for c in hand.cards]
        here = [c for c in known if _shared(c.box, card.box) >= 0.5]
        here = [c for c in here if not c.hidden or still_there is None or still_there(c.latest)]
        return max(here, key=lambda c: _shared(c.box, card.box), default=None)
''')
p.write_text(s)
