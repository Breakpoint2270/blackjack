import pathlib
p = pathlib.Path("src/blackjack_coach/vision/memory.py")
s = p.read_text()

old = """    details: _Details
    #: The colour of each small square, and which of them are known.
    colours: np.ndarray
    plain: np.ndarray

    @classmethod
    def of(cls, table: np.ndarray, known: np.ndarray) -> _Print:
        return cls(table, known, _details(_grey(table), ~known), *_colours(table, known))
"""
new = """    details: _Details
    #: The colour of each small square, and which of them are known. The others have about the colour of those around.
    colours: np.ndarray
    plain: np.ndarray

    @classmethod
    def of(cls, table: np.ndarray, known: np.ndarray) -> _Print:
        colours, plain = _colours(table, known)
        return cls(table, known, _details(_grey(table), ~known), _filled_up(colours, plain), plain)
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """        \"\"\"Tells of a place, where a card was, whether something else lies there now, apart from the ``cards`` that
        are seen now. If not, or if nobody knows what the table looks like there, it is bare.
"""
new = """        \"\"\"Tells of a place, where a card was, whether something else lies there now, apart from the ``cards`` that
        are seen now. If not, it is bare. Where nobody has seen the table yet, it is taken to go on as it does around.
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """        if known is None or known.table.shape != table.shape or self._dark:
            return lambda place: False
"""
new = """        if known is None or known.table.shape != table.shape or self._dark or not known.plain.any():
            return lambda place: False
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """            plain = known.plain[top:bottom, left:right]
            if np.count_nonzero(plain) < _LEAST_CELLS:
                return False
            over = strange[top:bottom, left:right]
"""
new = """            over = strange[top:bottom, left:right]
            if over.size < _LEAST_CELLS:
                return False
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """            if over[plain].mean() < _LAID_OVER:
                return False
            if (~seen[top:bottom, left:right])[plain].mean() >= _LAID_OVER:
                return True
"""
new = """            if over.mean() < _LAID_OVER:
                return False
            if (~seen[top:bottom, left:right]).mean() >= _LAID_OVER:
                return True
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """            return bool((large[top:bottom, left:right] & over & plain).any())
"""
new = """            return bool((large[top:bottom, left:right] & over).any())
"""
assert s.count(old) == 1
s = s.replace(old, new)

old = """def _details(grey: np.ndarray, hidden: np.ndarray) -> _Details:
"""
new = """def _filled_up(colours: np.ndarray, plain: np.ndarray) -> np.ndarray:
    \"\"\"Each square that is not known gets the mean colour of those next to it, from the outside in.\"\"\"
    if not plain.any():
        return colours
    colours, known = colours.copy(), plain.astype(np.float32)
    while not known.all():
        number, total = (
            cv2.blur(values, (3, 3), borderType=cv2.BORDER_CONSTANT)
            for values in (known, colours * known[:, :, None])
        )
        next_ = (known == 0) & (number > 0.1)
        colours[next_] = total[next_] / number[next_][:, None]
        known[next_] = 1
    return colours


def _details(grey: np.ndarray, hidden: np.ndarray) -> _Details:
"""
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
