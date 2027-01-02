from pathlib import Path
p = Path("src/blackjack_coach/vision/tracker.py"); s = p.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
sub('''            cards = list(self._cards(zone))
            single = sum(h.zone is zone for h in self._hands) == 1
            if single and len(cards) > 2 and sum(c in there for c in cards) <= 1:
                if amidst(zone) > 1 or (amidst(zone) and not as_ever()):
                    return True
''', '''            cards = list(self._cards(zone))
            single = sum(h.zone is zone for h in self._hands) == 1
            gone = len(cards) > 2 and sum(c in there for c in cards) <= 1
            if single and gone and (amidst(zone) > 1 or (amidst(zone) and not as_ever())):
                return True
''')
p.write_text(s)
t = Path("tests/vision/test_tracker.py"); s = t.read_text()
sub('''    rest = [card(c) for c in "6p@420,400 10p@500,400 9d@500,100 5p@100,400~ 8p@120,400~".split()]
    table.look(rest, 15)
    his =''', '''    rest = [card(c) for c in ("6p@420,400", "10p@500,400", "9d@500,100", "5p@100,400~", "8p@120,400~")]
    table.look(rest, 15)
    his =''')
t.write_text(s)
