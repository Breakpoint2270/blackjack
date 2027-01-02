def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("tests/vision/test_finder.py", ('''def test_a_table_without_print_cannot_be_found():
''', '''def test_the_back_of_a_card_is_not_the_table(theme):
    """It has more edges than all the print together, and may lie where four parts of the table meet."""
    picture, place = np.full((640, 1000, 3), (60, 110, 40), np.uint8), (290, 110)
    back = np.full((110, 80, 3), 250, np.uint8)
    for x in range(-110, 80, 6):
        cv2.line(back, (x, 0), (x + 110, 110), (150, 40, 20), 2)
        cv2.line(back, (x + 110, 0), (x, 110), (150, 40, 20), 1)
    for n, word in enumerate(("HIT", "STAND", "DOUBLE", "SPLIT")):
        cv2.putText(picture, word, (270 + 130 * n, 600), 0, 0.6, (240, 240, 240), 2)
    picture[place[1] : place[1] + 110, place[0] : place[0] + 80] = back
    moved = np.full((640, 1000, 3), (60, 110, 40), np.uint8)
    moved[110:220, 370:450] = back
    assert as_it_is(picture).find(screen(picture, 400, 100)[0]) == Rect(400, 100, 1000, 640)
    assert as_it_is(picture).find(screen(moved, 400, 100)[0]) is None


def test_a_table_without_print_cannot_be_found():
'''))
