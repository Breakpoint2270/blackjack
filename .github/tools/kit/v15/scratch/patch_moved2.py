def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/verify/moved_window.py", ('''    "zoomed": _Kind(_zoomed, zooms=True),
    "minimised": _Kind(_minimised),
''', '''    "minimised": _Kind(_minimised),
'''), ('''    "somewhere else on another day": _Kind(''', '''    "zoomed": _Kind(_zoomed, zooms=True),
    "somewhere else on another day": _Kind('''), ('''    @property
    def _scene(self) -> Scene:
        return self._in_zoom(self.desktop.zoom)
''', '''    @property
    def _scene(self) -> Scene:
        return self._in_zoom(self.desktop.zoom)

    @property
    def _table_now(self) -> np.ndarray:
        """Drawn anew only if something has changed."""
        if self._frame is None or self._frame[0] != self.desktop.zoom:
            self._frame = self.desktop.zoom, self._scene.frame(self._played).copy()
        return self._frame[1]
'''), ('''        picture = self.desktop.picture(self._scene.frame(self._played), region)
''', '''        picture = self.desktop.picture(self._table_now, region)
'''), ('''        if self._line.moved(before, self._played):
            self._rest = 0.0
''', '''        if self._line.moved(before, self._played):
            self._frame, self._rest = None, 0.0
'''), ('''        self._played = 0.0  # seconds of the game, which may stand still
        line = self._line''', '''        self._played = 0.0  # seconds of the game, which may stand still
        self._frame: tuple[float, np.ndarray] | None = None  # the table as last drawn, and in which zoom
        line = self._line'''), ('''    def play(self) -> None:
        while not self._is_over:
            self.watch._follow_the_table()
            if self.watch._over.is_set() and not self._is_over:
                self.watch = self._watch(just_chosen=True)
                self.chosen += 1
''', '''    def play(self) -> None:
        while not self._is_over:
            self.watch._follow_the_table()
            if self.watch._over.is_set() and not self._is_over:
                self._choose_again()

    def _choose_again(self) -> None:
        now = self._pictures / FPS
        assert self._waiting is not None
        self.waited.append(now - self._waiting)
        self._waiting, self._waits_until = None, now + TO_LOOK
        self.watch = self._watch(just_chosen=True)
        self.chosen += 1
'''))
