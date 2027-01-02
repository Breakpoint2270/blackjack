from pathlib import Path
p = Path("src/blackjack_coach/vision/tracker.py"); s = p.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
sub('''        late = self._come_after_the_dealer(new, there)
''', '''        def amidst(zone: Zone) -> int:
            """So many new cards lie in the midst of mine, or of the dealer's. What was read there while those that
            are gone now could still be seen is one of them."""
            cards = list(self._cards(zone))
            gone = max((c.seen_at for c in cards if c not in there), default=-math.inf)
            lie = [r for r in new if r.latest.zone is zone and _is_among(r.latest.box, cards)]
            return sum(r.since >= gone - _AT_ONCE for r in lie)

        late = self._come_after_the_dealer(new, there)
''')
sub('''            if single and len(cards) > 2 and sum(c in there for c in cards) <= 1:
                amidst = sum(r.latest.zone is zone and _is_among(r.latest.box, cards) for r in new)
                if amidst > 1 or (amidst and not as_ever()):
                    return True
''', '''            if single and len(cards) > 2 and sum(c in there for c in cards) <= 1:
                if amidst(zone) > 1 or (amidst(zone) and not as_ever()):
                    return True
''')
sub('''            cards = list(self._cards(zone))
            amidst = any(r.latest.zone is zone and _is_among(r.latest.box, cards) for r in new)
            if left == 0 and amidst and (len(cards) > 1 or mine < 1):
                return True
''', '''            if left == 0 and amidst(zone) and (sum(1 for _ in self._cards(zone)) > 1 or mine < 1):
                return True
''')
p.write_text(s)
t = Path("tests/vision/test_tracker.py"); s = t.read_text()
sub('''    table.look([*rest, replace(hit, confidence=0.87, candidates=(("8", 0.87), ("3", 0.13)))], 20)
    assert ("3", Zone.PLAYER) in on_the_table(table.events)
    table.look([*rest, replace(hit, confidence=0.999, candidates=(("8", 0.999), ("3", 0.001)))], 5)
    assert on_the_table(table.events)[-1] == ("8", Zone.PLAYER)
    assert len(on_the_table(table.events)) == 4
''', '''    assert table.look([*rest, replace(hit, confidence=0.87, candidates=(("8", 0.87), ("3", 0.13)))], 20) == []
    now = table.look([*rest, replace(hit, confidence=0.999, candidates=(("8", 0.999), ("3", 0.001)))], 5)
    assert [(type(e), e.label) for e in now] == [(CardRelabelled, "8")]
''')
p = t; p.write_text(s)
