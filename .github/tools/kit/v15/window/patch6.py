import pathlib
p = pathlib.Path("src/blackjack_coach/vision/memory.py")
s = p.read_text()
old = """    as_it_was = (cv2.absdiff(known.table, table).max(axis=2) <= _SAME).astype(np.float32)
    same = both & ~strange
    same &= cv2.resize(as_it_was, _cells(table), interpolation=cv2.INTER_AREA) >= _UNCHANGED
"""
new = """    as_it_was = cv2.inRange(cv2.absdiff(known.table, table), (0, 0, 0), (_SAME, _SAME, _SAME))
    same = both & ~strange
    same &= cv2.resize(as_it_was, _cells(table), interpolation=cv2.INTER_AREA) >= 255 * _UNCHANGED
"""
assert s.count(old) == 1
p.write_text(s.replace(old, new))
