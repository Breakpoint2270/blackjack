from pathlib import Path
p = Path("src/blackjack_coach/vision/tracker.py"); s = p.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
sub('''        """The known card whose rank lies right here, even if more of it is seen now, or less, or it reads otherwise.

        One that was lost from sight before may have been taken away. Then no part of it can be seen here.
        """
        for known in (c for hand in (*self._hands, *self._leftovers) for c in hand.cards):
            if not (_contains(card.box, known.box) or _contains(known.box, card.box)):
                continue
            if not known.hidden or still_there is None or still_there(known.latest):
                return known
        return None
''', '''        """The known card whose rank lies right here, even if more of it is seen now, or less, or it reads otherwise,
        such as when the mouse pointer touches it.

        One that was lost from sight before may have been taken away. Then no part of it can be seen here.
        """
        known = [c for hand in (*self._hands, *self._leftovers) for c in hand.cards]
        here = [c for c in known if _shared(c.box, card.box) >= 0.5]  # no two ranks that can be seen share that much
        here = [c for c in here if not c.hidden or still_there is None or still_there(c.latest)]
        return max(here, key=lambda c: _shared(c.box, card.box), default=None)
''')
sub('''def _contains(box: Rect, part: Rect) -> bool:
    """Is the one within the other, give or take two pixels?"""
    return (
        box.x <= part.x + 2
        and box.y <= part.y + 2
        and part.right <= box.right + 2
        and part.bottom <= box.bottom + 2
    )
''', '''def _shared(a: Rect, b: Rect) -> float:
    """How much of the smaller one lies within the other, from 0 to 1."""
    wide = max(0, min(a.right, b.right) - max(a.x, b.x))
    high = max(0, min(a.bottom, b.bottom) - max(a.y, b.y))
    return wide * high / min(a.w * a.h, b.w * b.h)
''')
# R2
sub('''        others = [c for c in hand.cards if c is not card]
        at_once = card.hidden <= reading.pictures + 1
        made_room = any(c.hidden or c.moved_at >= reading.since - _MAKING_ROOM for c in others)
        if len(others) < 2 or not (last and at_once and made_room):
            return False
''', '''        others = [c for c in hand.cards if c is not card]
        at_once = card.hidden <= reading.pictures + 1
        # What is read there had no part in what the hand does later: that is for yet another card.
        soon = [c for c in others if abs(c.moved_at - reading.since) <= _MAKING_ROOM]
        soon += [c for c in others if c.hidden and c.seen_at - reading.since <= _MAKING_ROOM]
        if len(others) < 2 or not (last and at_once and soon):
            return False
''')
sub('''        beside = _nearest(card, others)
        covered = 0 < beside.hidden <= reading.pictures + 1
        return covered and self._are_both_sure''', '''        beside = _nearest(card, others)
        covered = beside in soon and 0 < beside.hidden <= reading.pictures + 1
        return covered and self._are_both_sure''')
p.write_text(s)
