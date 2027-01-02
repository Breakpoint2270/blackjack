import pathlib
p = pathlib.Path("tests/vision/test_memory.py")
s = p.read_text()
old = """def test_a_card_that_lies_there_now_is_nothing_strange():
"""
new = '''def test_a_window_is_noticed_where_cards_have_lain_since_the_watching_began():
    """Nobody has seen the table there yet. But it can hardly look like a window that reaches far beyond that place."""
    felt = (
        np.full((HEIGHT, WIDTH, 3), FELT, np.float32) * np.linspace(0.7, 1.3, WIDTH)[None, :, None]
    ).astype(np.uint8)
    cards = [Rect(300 + 30 * n, 400 - 12 * n, 70, 100) for n in range(3)]
    dealt = felt.copy()
    for card in cards:
        put(dealt, np.full((card.h, card.w, 3), 250, np.uint8), card.x, card.y)
    known = TableMemory()
    known.remember(dealt, 0.0, cards)
    over, half_over, face_down = dealt.copy(), dealt.copy(), felt.copy()
    put(over, letter(600, 300), 100, 300)
    put(half_over, letter(600, 300), 100, 130)
    put(face_down, np.full((100, 70, 3), (150, 60, 40), np.uint8), 310, 396)
    for card in cards:
        assert known.laid_over(over)(card)
        assert known.laid_over(half_over)(card), "its rank is covered, and the rest of it can be seen"
        assert not known.laid_over(felt)(card)
        assert not known.laid_over(face_down)(card)


def test_a_card_that_lies_there_now_is_nothing_strange():
'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
