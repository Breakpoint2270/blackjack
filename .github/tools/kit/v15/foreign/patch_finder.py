p = "src/blackjack_coach/vision/finder.py"; s = open(p).read()
def put(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80]); s = s.replace(old, new)
put('''#: Or so many parts have to be there, and more than that share of all that are printed and visible, or so much of all
''', '''#: It is another one if so much of the print is missing where nothing but the bare table is seen: the colour that is the
#: most usual one in a square with such a side around it, give or take so many levels. Other games of the same maker have
#: the same felt, chips and buttons at the same places, but at least 15 % is missing there. On the table itself it was
#: never more than 5 %, as long as nothing lay on it.
_MISSING, _SIDE, _LIKE_IT = 0.1, 41, 20
#: Or so many parts have to be there, and more than that share of all that are printed and visible, or so much of all
''')
put('''        self._table = _grey(look.picture, self._shrink)
''', '''        self._table = _grey(look.picture, self._shrink)
        self._bare = cv2.medianBlur(_small(look.picture, self._shrink), _SIDE).astype(np.int16)
''')
put('''        if not (self._from_all_over(fitting) or self._looks_right(grey, seen, *found)):
            return None
''', '''        part, there, missing = self._print_on(grey, _small(screen, shrink), seen, *found)
        if np.count_nonzero(missing) > _MISSING * np.count_nonzero(there | missing):
            return None
        if not (self._from_all_over(fitting) or _looks_right(part, there)):
            return None
''')
a, b = s.index("    def _looks_right(self"), s.index("def _same_shape(")
s = s[:a] + '''    def _print_on(
        self, grey: np.ndarray, screen: np.ndarray, seen: np.ndarray, times: float, x: float, y: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of each pixel of print that can be seen if the table is there: in which part of the table it lies, whether it
        is there, and whether it is missing although the bare table is seen."""
        place = np.float32([[times, 0, x], [0, times, y]])
        high, wide = self._table.shape
        back = {"dsize": (wide, high), "flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
        if times > 1:  # fine print would flicker otherwise
            grey, screen = (cv2.GaussianBlur(picture, (0, 0), 0.5 * times) for picture in (grey, screen))
        visible = cv2.warpAffine(seen.astype(np.float32), place, **back) > 0.99
        then, now = _slopes(self._table), _slopes(cv2.warpAffine(grey, place, **back))
        steep = np.hypot(*then)
        y, x = np.nonzero((steep >= _EDGE) & self._known & visible)
        then, now, steep = then[:, y, x], now[:, y, x], steep[y, x]
        steep_now = np.hypot(*now)
        there = ((then * now).sum(axis=0) >= _SAME_WAY * steep * steep_now) & (steep_now >= _FAINTEST * steep)
        colours = cv2.GaussianBlur(cv2.warpAffine(screen, place, **back), (0, 0), _SOFT)[y, x]
        bare = (np.abs(colours - self._bare[y, x]) <= _LIKE_IT).all(axis=1)
        return (y * _ROWS // high) * _COLUMNS + x * _COLUMNS // wide, there, bare & ~there


def _looks_right(part: np.ndarray, there: np.ndarray) -> bool:
    """Is most of the print there, part by part?"""
    print_ = np.bincount(part, minlength=_COLUMNS * _ROWS)
    fitting = np.bincount(part[there], minlength=_COLUMNS * _ROWS)
    printed = print_ >= _LEAST
    right = np.flatnonzero(printed & (fitting >= _FITS * print_))
    if len(right) < _LEAST_PARTS:
        return False
    if max(np.ptp(right % _COLUMNS), np.ptp(right // _COLUMNS)) < _ACROSS:
        return False
    return bool(len(right) > _HALF * np.count_nonzero(printed) or there.mean() >= _MOST_PRINT)


''' + s[b:]
put('''def _grey(picture: np.ndarray, shrink: float) -> np.ndarray:
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return grey if shrink == 1 else cv2.resize(grey, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
''', '''def _grey(picture: np.ndarray, shrink: float) -> np.ndarray:
    return _small(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), shrink)


def _small(picture: np.ndarray, shrink: float) -> np.ndarray:
    if shrink == 1:
        return picture
    return cv2.resize(picture, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
''')
put('''    soft = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.2)
''', '''    soft = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), _SOFT)
''')
put('''#: So much of the print of a part has to be there. What lies beside it, such as a card, does not matter.
_SAME_WAY, _FAINTEST, _FITS = 0.8, 0.25, 0.6
''', '''#: So much of the print of a part has to be there. What lies beside it, such as a card, does not matter. The pictures
#: are blurred that much before.
_SAME_WAY, _FAINTEST, _FITS, _SOFT = 0.8, 0.25, 0.6, 1.2
''')
open(p, "w").write(s)
