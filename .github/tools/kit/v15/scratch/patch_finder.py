def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/vision/finder.py", ('''A few patches look alike by chance. So what is found has to have the same shape as the table, and most parts of the
table that have something printed on them have to look right there. A table without print cannot be found.
"""
''', '''A few patches look alike by chance. So what is found has to have the same shape as the table, and patches from all over
the table have to fit it, or most parts that have something printed on them have to look right there. Other cards lie on
the table by then, and there may be a message across it. A table without print cannot be found.
"""
'''), ('''#: So many of them have to lie as on the table, to so many pixels.
_LEAST_PATCHES, _EXACTLY = 8, 4.0
#: The table may be drawn at so many times its size. Nothing turns it, apart from errors of measurement, in degrees.
_SMALLER, _LARGER, _TURNED = 0.4, 2.6, 0.7
''', '''#: So many of them have to lie as on the table, to so many pixels.
_LEAST_PATCHES, _EXACTLY = 8, 4.0
#: Two patches say where the table would be and how large. So many pairs are tried, and only those that are at least so
#: many pixels apart.
_TRIES, _APART = 3000, 15.0
#: The table may be drawn at so many times its size.
_SMALLER, _LARGER = 0.4, 2.6
'''), ('''_COLUMNS, _ROWS = 6, 4
_EDGE, _LEAST = 5.0, 25
''', '''_COLUMNS, _ROWS = 6, 4
_EDGE, _LEAST = 5.0, 25
#: It is the table if so many patches fit in each of so many parts, and those that fit are spread over so much of its
#: width and height. In 1,200 pictures of other tables, no more than three parts had as many.
_IN_A_PART, _IN_PARTS, _SPREAD = 3, 4, 0.5
'''), ('''_SAME_WAY, _FAINTEST, _FITS = 0.8, 0.25, 0.6
#: So many parts have to be there, and more than that share of all that are printed and visible, or so much of all print.
''', '''_SAME_WAY, _FAINTEST, _FITS = 0.8, 0.25, 0.6
#: Or so many parts have to be there, and more than that share of all that are printed and visible, or so much of all
#: print.
'''), ('''        found = self._shape(spots, patches)
        if found is None:
            return None
        # In pixels of the two pictures as they were.
        times, x, y = found[0] * self._shrink / shrink, found[1] / shrink, found[2] / shrink
        if not _SMALLER <= times <= _LARGER or not self._looks_right(grey, seen, *found):
            return None
''', '''        found = self._shape(spots, patches)
        if found is None:
            return None
        found, fitting = found
        # In pixels of the two pictures as they were.
        times, x, y = found[0] * self._shrink / shrink, found[1] / shrink, found[2] / shrink
        if not _SMALLER <= times <= _LARGER:
            return None
        if not (self._from_all_over(fitting) or self._looks_right(grey, seen, *found)):
            return None
'''), ('''    def _shape(self, spots: np.ndarray, patches: np.ndarray) -> tuple[float, float, float] | None:
        """How many times as large as in the small picture of the table, and where its corner is."""
        if len(spots) < _LEAST_PATCHES:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(self._patches, patches, k=2)
        same = [best for best, second in pairs if best.distance < _CLEARLY * second.distance]
        if len(same) < _LEAST_PATCHES:
            return None
        here, there = self._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
        turn, fits = cv2.estimateAffinePartial2D(
            here, there, method=cv2.RANSAC, ransacReprojThreshold=_EXACTLY, maxIters=5000, confidence=0.999
        )
        if turn is None:
            return None
        fits = fits.ravel() > 0
        # Several patches may have found the same place on the screen, and say the same only once.
        if len(np.unique(there[fits].round(), axis=0)) < _LEAST_PATCHES:
            return None
        if abs(np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))) > _TURNED:
            return None
        here, there = here[fits], there[fits]
        middle, goal = here.mean(axis=0), there.mean(axis=0)
        times = float(((here - middle) * (there - goal)).sum() / ((here - middle) ** 2).sum())
        return times, *(goal - times * middle)
''', '''    def _shape(
        self, spots: np.ndarray, patches: np.ndarray
    ) -> tuple[tuple[float, float, float], np.ndarray] | None:
        """How many times as large as in the small picture of the table, and where its corner is. And the places on
        the table that were found there."""
        if len(spots) < _LEAST_PATCHES:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(self._patches, patches, k=2)
        same = [best for best, second in pairs if best.distance < _CLEARLY * second.distance]
        if len(same) < _LEAST_PATCHES:
            return None
        here, there = self._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
        shape = _same_shape(here, there)
        if shape is None:
            return None
        times, corner = shape
        fits = _off(here, there, times, corner) <= _EXACTLY
        # Several patches may have found the same place on the screen, and say the same only once.
        _, once = np.unique(there[fits].round(), axis=0, return_index=True)
        if len(once) < _LEAST_PATCHES:
            return None
        return (times, *map(float, corner)), here[fits][once]

    def _from_all_over(self, fitting: np.ndarray) -> bool:
        """Do these places on the table, which were found as they should be, lie all over it?"""
        size = np.array(self._table.shape[::-1])
        column, row = (fitting * (_COLUMNS, _ROWS) // size).astype(int).T
        parts = np.bincount(row * _COLUMNS + column, minlength=_COLUMNS * _ROWS)
        spread = np.ptp(fitting, axis=0) / size
        return np.count_nonzero(parts >= _IN_A_PART) >= _IN_PARTS and spread.min() >= _SPREAD
'''), ('''def _grey(picture: np.ndarray, shrink: float) -> np.ndarray:
''', '''def _same_shape(here: np.ndarray, there: np.ndarray) -> tuple[float, np.ndarray] | None:
    """How many times as far apart the places lie ``there`` as ``here``, and where the corner is then, so that as many of
    them as possible fit as exactly as possible.

    Nothing may be turned. Hands whose cards lie a little differently in another size would otherwise turn the table,
    because then more places fit than in truth."""
    one, other = np.random.default_rng(0).integers(len(here), size=(2, _TRIES))
    way, goal = here[other] - here[one], there[other] - there[one]
    long = (way**2).sum(axis=1)
    times = (way * goal).sum(axis=1) / np.maximum(long, 1.0)
    fine = (long >= _APART**2) & (times > 0)
    fine &= np.abs(goal - times[:, None] * way).max(axis=1) <= 2 * _EXACTLY
    if not fine.any():
        return None
    times = times[fine]
    corners = (there[one] + there[other])[fine] / 2 - times[:, None] * (here[one] + here[other])[fine] / 2
    fitting = []
    for n in range(0, len(times), 200):  # all at once would need a lot of memory
        off = _off(here, there, times[n : n + 200, None, None], corners[n : n + 200, None])
        fitting.append(np.maximum(0, 1 - (off / _EXACTLY) ** 2).sum(axis=1))
    best = int(np.concatenate(fitting).argmax())
    shape = float(times[best]), corners[best]
    for exactly in (_EXACTLY, _EXACTLY / 2, _EXACTLY / 2):  # all that fit know better than two
        fits = _off(here, there, *shape) <= exactly
        if np.count_nonzero(fits) < _LEAST_PATCHES:
            break
        middle, goal = here[fits].mean(axis=0), there[fits].mean(axis=0)
        aside = here[fits] - middle
        larger = float((aside * (there[fits] - goal)).sum() / max((aside**2).sum(), 1.0))
        shape = larger, goal - larger * middle
    return shape


def _off(
    here: np.ndarray, there: np.ndarray, times: float | np.ndarray, corner: np.ndarray
) -> np.ndarray:
    """By how many pixels each place is not where it should be."""
    return np.abs(there - times * here - corner).max(axis=-1)


def _grey(picture: np.ndarray, shrink: float) -> np.ndarray:
'''))
