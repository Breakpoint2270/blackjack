def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/vision/finder.py", ('''        printed = print_ >= _LEAST
        right = np.count_nonzero(printed & (fitting >= _FITS * print_))
        most = right > _HALF * np.count_nonzero(printed) or there.mean() >= _MOST_PRINT
        return bool(right >= _LEAST_PARTS and most)
''', '''        printed = print_ >= _LEAST
        right = np.flatnonzero(printed & (fitting >= _FITS * print_))
        if len(right) < _LEAST_PARTS:
            return False
        if max(np.ptp(right % _COLUMNS), np.ptp(right // _COLUMNS)) < _ACROSS:
            return False
        return bool(len(right) > _HALF * np.count_nonzero(printed) or there.mean() >= _MOST_PRINT)
'''), ('''#: Or so many parts have to be there, and more than that share of all that are printed and visible, or so much of all
#: print.
_LEAST_PARTS, _HALF, _MOST_PRINT = 3, 0.5, 0.6
''', '''#: Or so many parts have to be there, and more than that share of all that are printed and visible, or so much of all
#: print. They may not all lie so close together that one thing could be in all of them, such as a card with its back up:
#: the first and the last of them are at least so many columns or rows apart.
_LEAST_PARTS, _HALF, _MOST_PRINT, _ACROSS = 3, 0.5, 0.6, 2
'''))
patch("tests/vision/test_finder.py", ('''table("web", 9.0, 2.0, seed=3, seats=0)''', '''table("web", 13.0, 2.0, seed=3, seats=0)'''))
