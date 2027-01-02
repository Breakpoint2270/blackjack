import pathlib
p = pathlib.Path("tests/vision/test_memory.py")
s = p.read_text()
old = """def test_what_lies_beside_a_card_does_not_become_a_part_of_the_table(moment):
"""
new = '''@pytest.mark.parametrize("size", [(0.4, 0.95), (0.6, 0.8), (0.9, 0.9), (0.35, 0.4)])
@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("step", [0, 60, 230])
def test_a_window_that_lay_over_the_table_at_first_is_forgotten_when_it_goes(game, size, dark, step):
    """The watching began while it lay there. Once it has been dragged aside, perhaps not in one go, nothing of it is
    taken for a part of the table any more."""
    table = game[len(game) // 2]
    window = letter(round(size[0] * WIDTH), round(size[1] * HEIGHT))
    window = 285 - window if dark else window
    x, y = (WIDTH - window.shape[1]) // 2, (HEIGHT - window.shape[0]) // 2
    known = TableMemory()
    for n, way in enumerate((0, step)):
        covered = table.picture.copy()
        put(covered, window, x + way, y)
        known.remember(covered, float(n))
    known.remember(table.picture, 2.0, table.cards)
    look = known.look
    assert look is not None
    assert (look.picture[look.known] == table.picture[look.known]).all()
    assert look.known.mean() > 0.7


def test_a_window_that_was_there_at_first_does_not_lead_to_the_table_when_it_comes_back(moment):
    """It lay over the table when the watching began. Then it was dragged aside. Now it lies over the table again, but
    at another place, and hides most of what is printed there. The table has not gone where that window has."""
    window, known = letter(700, 560), TableMemory()
    for n, place in enumerate(((50, 60), (WIDTH, 60), (200, 130))):
        now = desk(moment.picture)
        put(now, window, WAS[0] + place[0], WAS[1] + place[1])
        if known.in_place(region(now)):
            known.remember(region(now), float(n), moment.cards if n == 1 else [])
    now[WAS[1] - 40 : WAS[1] + 130, WAS[0] : WAS[0] + WIDTH] = 64  # and something else hides the rest
    assert known.find(now, WAS) in (None, WAS)


def test_what_lies_beside_a_card_does_not_become_a_part_of_the_table(moment):
'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
