from pathlib import Path
p = Path("src/blackjack_coach/vision/tracker.py"); s = p.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
sub('''        if _distance(card.box, reading.latest.box) <= card.box.h:
            return False
        # It left by itself:''', '''        if _distance(card.box, reading.latest.box) <= card.box.h:
            return False
        # One on which others have been laid since lies there for good, even if it can be read only now and then.
        if any(
            c.counted_at > card.counted_at and self._lies_on(c.box, card.box) for c in self._hand_of(card).cards
        ):
            return False
        # It left by itself:''')
p.write_text(s)
