def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("tests/app/test_eyes.py", ('''    def drawn(cls, look: int, felt: tuple[int, int, int] = (55, 95, 20)) -> np.ndarray:
        window = np.full((cls.WINDOW.h, cls.WINDOW.w, 3), felt, np.uint8)
        chance = np.random.default_rng(look)
        for x in range(10, 400, 66):
            for y in range(40, 290, 60):
                text = "".join(chance.choice(list("ABCDEFGHKLMN23456789"), 4))
                cv2.putText(window, text, (x, y), 0, 0.6, (255, 255, 255), 1)
        return window
''', '''    def drawn(cls, look: int, felt: tuple[int, int, int] = (55, 95, 20), *, every: int = 1) -> np.ndarray:
        """Words all over it, or only ``every`` so manieth of them."""
        window = np.full((cls.WINDOW.h, cls.WINDOW.w, 3), felt, np.uint8)
        chance = np.random.default_rng(look)
        for number, (x, y) in enumerate(product(range(10, 400, 66), range(40, 290, 60))):
            text = "".join(chance.choice(list("ABCDEFGHKLMN23456789"), 4))
            if number % every == 0:
                cv2.putText(window, text, (x, y), 0, 0.6, (255, 255, 255), 1)
        return window
'''), ('''def test_what_lies_on_a_table_when_it_is_found_is_no_part_of_it(qtbot, looking, desk):
''', '''@pytest.mark.parametrize("times", [1.1, 1.3])
def test_a_new_zoom_is_not_mistaken_for_other_words_on_the_same_felt(qtbot, desk, begin, times):
    """There are only a few words on this one. So what is seen at its old place has nearly everywhere the colour that it
    had."""
    desk.window, desk.place = Desk.drawn(3, every=4), (200, 120)
    eyes = begin(just_chosen=True)
    middle = desk.region().center
    desk.times = times
    desk.place = tuple(round(m - side * times / 2) for m, side in zip(middle, (420, 300), strict=True))
    qtbot.waitUntil(lambda: len(eyes.heard) == 2, timeout=8000)
    assert near(eyes.moves[-1], desk.region())


def test_what_lies_on_a_table_when_it_is_found_is_no_part_of_it(qtbot, looking, desk):
'''))
