import re


def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


p = "tests/vision/test_finder.py"
s = open(p).read()
start = s.index("def test_the_back_of_a_card_is_not_the_table():")
end = s.index("def test_a_table_without_print_cannot_be_found():")
s = s[:start] + '''def test_the_back_of_the_dealers_card_is_not_the_table():
    """It has more edges than all the print together, and may lie where four parts of the table meet. It moves aside
    when the next card comes."""
    known = TableFinder(look_of("web", seed=3, seats=0))
    shown, place = screen(table("web", 9.0, 2.0, seed=3, seats=0)[0], -79, -138)
    found = known.find(shown)
    assert found is None or off(found, place) <= 8


''' + s[end:]
open(p, "w").write(s)
patch(p, ('''def table(theme: str, t: float, times: float = 1.0) -> tuple[np.ndarray, list[Rect]]:
    """A practice table at this moment of its game, and where its cards lie."""
    look = themed_look(theme, seed=5, seats=1)
    scene = mock_scene(5, seats=1, size=SIZE, rounds=3, look=look, decision_delay=2.5, times=times)
''', '''def table(
    theme: str, t: float, times: float = 1.0, *, seed: int = 5, seats: int = 1
) -> tuple[np.ndarray, list[Rect]]:
    """A practice table at this moment of its game, and where its cards lie."""
    look = themed_look(theme, seed=seed, seats=seats)
    scene = mock_scene(seed, seats=seats, size=SIZE, rounds=3, look=look, decision_delay=2.5, times=times)
'''), ('''def look_of(theme: str) -> TableLook:
    memory = TableMemory()
    picture, cards = table(theme, 20.0)
''', '''def look_of(theme: str, **which: int) -> TableLook:
    memory = TableMemory()
    picture, cards = table(theme, 20.0, **which)
'''))
