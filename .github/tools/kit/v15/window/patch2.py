import pathlib
p = pathlib.Path("src/blackjack_coach/vision/memory.py")
s = p.read_text()
old = """    wrong = (gone >= _LEAST_OF_AN_EDGE) & (come <= _OTHER_EDGE * gone)
    wrong &= gone >= _MOST_OF_THE_EDGE * (gone + come + neither)
    # Its edge may reach a little into the next squares.
    squares = cv2.dilate(wrong[places].astype(np.uint8), np.ones((3, 3), np.uint8))
"""
new = """    chosen = (gone >= _LEAST_OF_AN_EDGE) & (come <= _OTHER_EDGE * gone)
    chosen &= gone >= _MOST_OF_THE_EDGE * (gone + come + neither)
    wrong = chosen[places]
    # A card may lie there now.
    under = known.plain & ~both
    _, together = cv2.connectedComponents((wrong | under).astype(np.uint8), connectivity=4)
    wrong |= under & np.isin(together, together[wrong])
    # Its edge may reach a little into the next squares.
    squares = cv2.dilate(wrong.astype(np.uint8), np.ones((3, 3), np.uint8))
"""
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
p = pathlib.Path("tests/vision/test_memory.py")
s = p.read_text()
old = "    window = 285 - window if dark else window\n"
assert s.count(old) == 1
s = s.replace(old, "    window = np.where(window < 128, 220, 45).astype(np.uint8) if dark else window\n")
p.write_text(s)
