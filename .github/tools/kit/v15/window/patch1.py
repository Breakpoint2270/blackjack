import pathlib
p = pathlib.Path("src/blackjack_coach/vision/memory.py")
s = p.read_text()

old = """* its *print*: all fine details that are there apart from the cards. It is learned once, when the watching begins.
  What was under a card then is added when it comes to light. Nothing else is, because a window that lies over the
  table for a while is no part of it. But if a card lies where something else was, that was no part of the table
  either, and the place around the card is learned anew.
"""
new = """* its *print*: all fine details that are there apart from the cards. It is learned once, when the watching begins.
  What was under a card then is added when it comes to light. Nothing else is, because a window that lies over the
  table for a while is no part of it. But if a card lies where something else was, that was no part of the table
  either, and the place around the card is learned anew. So is the place of what lay there at first and has gone.
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """#: What was learned about the place around a card is wrong if so much of it looks different.
_WRONG = 0.7
"""
new = """#: What was learned about the place around a card is wrong if so much of it looks different.
_WRONG = 0.7
#: Something that lay over the table when it was learned has gone if its edge has gone, with at least so many pairs of
#: squares on both sides of it. Of all the pairs around that place it must be this share, and for each so many at most
#: may have got an edge since then.
_LEAST_OF_AN_EDGE, _MOST_OF_THE_EDGE, _OTHER_EDGE = 6, 0.5, 0.5
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """            wrong = _mask(table, self._wrong_places(known, table, visible, cards))
"""
new = """            wrong = _mask(table, self._wrong_places(known, table, visible, cards)) | _gone(known, table, visible)
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """def _with_shadow(card: Rect) -> Rect:
"""
new = '''def _gone(known: _Print, table: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Which places show the table only now, because something else lay there when they were learned, such as another
    window. It had an edge, and where that was, the table goes on now. If something has come to lie over the table since
    then, it is the other way round."""
    colours, both, strange = _compare(known, table, visible)
    same = both & ~strange
    number, places = cv2.connectedComponents(strange.astype(np.uint8), connectivity=4)
    gone, come, neither = np.zeros((3, number), int)
    down, across = (np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])
    for inside, outside in (down, down[::-1], across, across[::-1]):
        pairs = strange[inside] & same[outside]
        place = places[inside][pairs]
        then, now = (
            np.abs(squares[inside] - squares[outside]).max(axis=2)[pairs] > _SAME_COLOUR
            for squares in (known.colours, colours)
        )
        for count, chosen in ((gone, then & ~now), (come, now & ~then), (neither, ~then & ~now)):
            count += np.bincount(place[chosen], minlength=number)
    wrong = (gone >= _LEAST_OF_AN_EDGE) & (come <= _OTHER_EDGE * gone)
    wrong &= gone >= _MOST_OF_THE_EDGE * (gone + come + neither)
    # Its edge may reach a little into the next squares.
    squares = cv2.dilate(wrong[places].astype(np.uint8), np.ones((3, 3), np.uint8))
    height, width = table.shape[:2]
    return cv2.resize(squares, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def _with_shadow(card: Rect) -> Rect:
'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
