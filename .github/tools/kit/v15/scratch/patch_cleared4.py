def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/vision/tracker.py", ('''        self._last_round = self._hands
        self._hands, self._bare_since, self._vanished = [], None, []
        return [*events, NewRound(since)]
''', '''        self._last_round = self._hands
        self._hands, self._bare_since, self._vanished, self._cleared = [], None, [], ()
        return [*events, NewRound(since)]
'''))
patch("src/blackjack_coach/interfaces.py", ('''    Emitted whenever that changes, with all of them: a hand that is no longer among them lies there again. Their cards
    stay counted. But whoever looks at the table afresh need not look for them.
''', '''    Emitted whenever that changes, with all of them: a hand that is no longer among them lies there again. Their cards
    stay counted. But whoever looks at the table afresh need not look for them. A new round begins with none.
'''))
patch("tests/vision/test_tracker.py", ('''    assert table.show("2p@500,400", pictures=3)[0] == HandsCleared(())
''', '''    assert labels(new := table.show("2p@500,400", pictures=3)) == ["2"] and len(new) == 1
'''))
