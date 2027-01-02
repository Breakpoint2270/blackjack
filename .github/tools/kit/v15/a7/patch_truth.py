import pathlib
p = pathlib.Path("tests/verify/test_moved_window.py"); s = p.read_text()
old = '''@pytest.mark.parametrize("size", [TABLE, TRAINERS_TABLE])
def test_all_of_the_table_is_on_the_screen(size):'''
new = '''def test_the_user_names_the_card_that_is_asked_about():
    """In the hands of the other players, the ranks lie closer together than they are wide."""
    game = moved_window._Game(Table(4_810_022, "zoomed", rounds=3, trainers=True), calm=True)
    close = 0
    while not game._is_finished():
        game._played += 0.5
        lying = {card.rank: card for card in game._scene.cards_at(game._played)}
        for x, y, w, h in lying:
            close += any(0 < abs(x - other[0]) < w and abs(y - other[1]) < h for other in lying)
            assert game._card_at(Rect(round(x), round(y), round(w), round(h))) == lying[x, y, w, h].label
    assert close > 50


@pytest.mark.parametrize("size", [TABLE, TRAINERS_TABLE])
def test_all_of_the_table_is_on_the_screen(size):'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
