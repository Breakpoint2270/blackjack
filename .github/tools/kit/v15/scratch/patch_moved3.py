def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/verify/moved_window.py", ('''        #: The same game in every zoom that was used so far.
        self._scenes: dict[float, Scene] = {}
        self._played = 0.0  # seconds of the game, which may stand still
        self._frame: tuple[float, np.ndarray] | None = None  # the table as last drawn, and in which zoom
        line = self._line = self._in_zoom(1.0).timeline
        self._mishap = MISHAPS[table.mishap]
''', '''        self._begin()
        self._mishap = MISHAPS[table.mishap]
'''), ('''        self.dealt: list[str] = []
        self.happened''', '''        self.happened'''), ('''        if self._mishap.at_once and rng.random() < 0.7:  # a round has begun
            while len(self.dealt) < 3 or not self._my_turn():
                self._play_on()
            # Nobody can know which cards have gone by then.
            self.dealt = [card.label for card in self._scene.cards_at(self._played)]
        self._zones = line.dealer_zone, line.player_zone
''', '''        if self._mishap.at_once and not calm and rng.random() < 0.7:  # a round has begun
            while not self._is_finished() and (len(self.dealt) < 3 or not self._my_turn()):
                self._play_on()
            if self._is_finished():  # without any turn of mine
                self._begin()
            # Nobody can know which cards have gone by then.
            self.dealt = [card.label for card in self._scene.cards_at(self._played)]
        self._zones = self._line.dealer_zone, self._line.player_zone
'''), ('''    def _in_zoom(self, zoom: float) -> Scene:
''', '''    def _begin(self) -> None:
        #: The same game in every zoom that was used so far.
        self._scenes: dict[float, Scene] = {}
        self._played = 0.0  # seconds of the game, which may stand still
        self._frame: tuple[float, np.ndarray] | None = None  # the table as last drawn, and in which zoom
        self._line = self._in_zoom(1.0).timeline
        self.dealt: list[str] = []

    def _is_finished(self) -> bool:
        return self._line.finished_at is not None and self._played > self._line.finished_at

    def _in_zoom(self, zoom: float) -> Scene:
'''), ('''        finished = self._line.finished_at is not None and self._played > self._line.finished_at
        self._is_over = finished and self._rest > AT_REST
''', '''        self._is_over = self._is_finished() and self._rest > AT_REST
'''), ('''    """What the app has on file about this table after a round in which nothing happened."""
    game = _Game(replace(table, rounds=1), calm=True)
''', '''    """What the app has on file about this table after two rounds in which nothing happened."""
    game = _Game(replace(table, rounds=2), calm=True)
'''))
