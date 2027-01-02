import pathlib
p = pathlib.Path("src/blackjack_coach/vision/memory.py")
s = p.read_text()

old = """_LEAST_OF_AN_EDGE, _MOST_OF_THE_EDGE, _OTHER_EDGE = 6, 0.5, 0.5
"""
new = """_LEAST_OF_AN_EDGE, _MOST_OF_THE_EDGE, _OTHER_EDGE = 6, 0.5, 0.5
#: A square is the same to the letter if so much of it is.
_UNCHANGED = 0.98
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """    def fewer(self, number: int) -> _Details:
"""
new = """    def outside(self, places: np.ndarray) -> _Details:
        \"\"\"Only those that are in none of these places.\"\"\"
        some = ~places[self.y, self.x]
        return _Details(*(getattr(self, name)[some] for name in self.__slots__))

    def fewer(self, number: int) -> _Details:
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """            if self._dark and known.details.compare(grey, hidden, faint=True).share >= _FAINT:
                return True
"""
new = """            if self._dark and known.details.compare(grey, hidden, faint=True).share >= _FAINT:
                return True
            rest = known.details.outside(_gone(known, table, ~hidden))
            if rest.compare(grey, hidden).share >= _FITS:
                return True
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """    colours, both, strange = _compare(known, table, visible)
    same = both & ~strange
    number, places = cv2.connectedComponents(strange.astype(np.uint8), connectivity=4)
    gone, come"""
new = """    colours, both, strange = _compare(known, table, visible)
    # Another window that has been moved by a little shows its paper there as before, but not its text.
    as_it_was = (cv2.absdiff(known.table, table).max(axis=2) <= _SAME).astype(np.float32)
    same = both & ~strange
    same &= cv2.resize(as_it_was, _cells(table), interpolation=cv2.INTER_AREA) >= _UNCHANGED
    number, places = cv2.connectedComponents(strange.astype(np.uint8), connectivity=4)
    gone, come"""
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
