def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/vision/memory.py", ('''        if known.details.compare(grey, hidden).share >= _STILL_THERE:
            self._least = _STILL_THERE
            return True
        if known.coloured(table, hidden) >= _SURELY_COLOURED:  # there is other print on it now
            self.forget()
            return True
        return False
''', '''        if known.details.compare(grey, hidden).share >= _STILL_THERE:
            self._least = _STILL_THERE
            return True
        return False

    def has_the_colours(self, table: np.ndarray, covered: Iterable[Rect] = ()) -> bool:
        """Of a place where nothing of the table's print is to be seen: is this its felt all the same? Then there may be
        other print on it now. But it may just as well be shown in another size."""
        known = self._print
        if known is None or not known.enough or known.table.shape != table.shape:
            return False
        return known.coloured(table, _mask(table, covered)) >= _SURELY_COLOURED
'''))
patch("src/blackjack_coach/app/eyes.py", ('''        #: The same for the search on all screens, and how often in a row that was in vain.
        self._next_tour, self._toured, self._vain = 0.0, 0.0, 0
''', '''        #: The same for the search on all screens, and how often in a row that was in vain.
        self._next_tour, self._toured, self._vain = 0.0, 0.0, 0
        #: Its felt is at the old place, but not its print.
        self._looks_different = False
'''), ('''        place = self._memory.find(taken.picture, (here.w, here.h), covered)
        if place is None:
            self._searched = taken.t
            return None
        return self._go_on_at(place, taken, here)
''', '''        place = self._memory.find(taken.picture, (here.w, here.h), covered)
        if place is not None:
            return self._go_on_at(place, taken, here)
        self._searched = taken.t
        self._looks_different = self._memory.has_the_colours(taken.part(here).picture, covered_here)
        if self._looks_different:
            if self._toured > self._missing or not self._known_by_its_print():
                return self._has_other_print(taken, here)
            self._asked = taken.t
            self._watch.look_everywhere()  # it may be shown in another size
        return None

    def _has_other_print(self, taken: _Taken, here: Rect) -> _Taken | None:
        """It is at its place and nowhere else, and looks like this from now on."""
        self._memory.forget()
        return self._go_on_at((here.x - taken.region.x, here.y - taken.region.y), taken, here)
'''))
