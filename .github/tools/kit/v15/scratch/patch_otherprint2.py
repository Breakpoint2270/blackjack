def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/app/eyes.py", ('''        #: Its felt is at the old place, but not its print.
        self._looks_different = False
''', '''        #: Its felt is still at its place, but not its print.
        self._other_print = False
'''), ('''        self._searched = taken.t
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
''', '''        self._searched = taken.t
        self._other_print = self._is_only_felt(taken, here)
        if self._other_print and self._toured < self._missing and self._known_by_its_print():
            self._asked = taken.t
            self._watch.look_everywhere()  # it may be shown in another size
            return None
        return self._with_other_print(taken, here) if self._other_print else None

    def _is_only_felt(self, taken: _Taken, here: Rect) -> bool:
        table = taken.part(here)
        return self._memory.has_the_colours(table.picture, table.covered_parts(self._watch.covered))

    def _with_other_print(self, taken: _Taken, here: Rect) -> _Taken | None:
        """It is at its place and nowhere else. So this is how it looks from now on."""
        self._memory.forget()
        return self._go_on_at((here.x - taken.region.x, here.y - taken.region.y), taken, here)
'''), ('''        if not (self.lost or self._watch.off_screen):
            return None  # it is back by now
''', '''        if not (self.lost or self._watch.off_screen or self._other_print):
            return None  # it is back by now
'''), ('''        self._next_tour = taken.t + _WAITS[min(self._vain, len(_WAITS) - 1)]
        self._vain += 1
        return None
''', '''        self._next_tour = taken.t + _WAITS[min(self._vain, len(_WAITS) - 1)]
        self._vain += 1
        if self._other_print and self._is_only_felt(taken, here):
            return self._with_other_print(taken, here)
        return None
'''), ('''        self._missing = self._asked = self._finder = None
''', '''        self._missing = self._asked = self._finder = None
        self._other_print = False
'''))
