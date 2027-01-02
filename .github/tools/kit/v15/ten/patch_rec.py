import pathlib
def patch(path, pairs):
    p = pathlib.Path(path); s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (s.count(old), old)
        s = s.replace(old, new)
    p.write_text(s)
patch("src/blackjack_coach/vision/recogniser.py", [
('''from .patches import cut_patches
from .symbols import darkness_image
''', '''from .patches import cut_patches
from .symbols import darkness_image
from .tens import made_whole
'''),
('''#: A card that lies on its side is at least so much wider than high.
''', '''_TEN = FACE_LABELS.index("10")
#: A card that lies on its side is at least so much wider than high.
'''),
('''            if find.symbol.sure and find.chance >= _CERTAIN:
                self._familiar.learn(dark, find)
''', '''            if find.symbol.sure and find.chance >= _CERTAIN and not find.made_whole:
                self._familiar.learn(dark, find)
'''),
('''        patches, chances = read([(s.box, s.paper) for s in symbols])
        chosen = _clearest(symbols, chances.max(axis=1))
''', '''        patches, chances = read([(s.box, s.paper) for s in symbols])
        made_whole = self._covered_tens(dark, symbols, patches, chances)
        chosen = _clearest(symbols, chances.max(axis=1))
'''),
('''        return [Find(symbols[n], patches[n], chances[n]) for n in chosen]

''', '''        return [Find(symbols[n], patches[n], chances[n], made_whole=n in made_whole) for n in chosen]

    def _covered_tens(
        self, dark: np.ndarray, symbols: list[Corner], patches: np.ndarray, chances: np.ndarray
    ) -> set[int]:
        """Reads each symbol that is no clear rank once more, if it may be a 10 with the next card on its 0.

        Changes the patches and chances of those that are, and tells which ones."""
        found = set()
        for n in np.flatnonzero(chances.max(axis=1) < _DOUBTFUL):
            symbol = symbols[n]
            for edge in {s.face.x for s in symbols if symbol.sure and _cuts_off(s, symbol)}:
                picture, places = made_whole(dark, symbol.box, edge, symbol.paper)
                if not places:
                    continue
                as_tens, likely = self._read(picture, [(place, symbol.paper) for place in places])
                best = likely[:, _TEN].argmax()
                if likely[best, _TEN] >= max(_DOUBTFUL, chances[n].max()):
                    patches[n], chances[n] = as_tens[best], likely[best]
                    found.add(int(n))
        return found

'''),
('''def _covers(card: Corner, strip: Corner) -> bool:
''', '''def _cuts_off(card: Corner, rank: Corner) -> bool:
    """Is this a card whose left edge goes through the other symbol, so that only a part of that can be seen?"""
    slack = 2 + 0.1 * rank.box.h  # its corner is round
    return (
        card.sure
        and -slack <= card.face.x - rank.box.right <= 3
        and card.face.y <= rank.box.y + 2
        and card.face.bottom >= rank.box.bottom
        and 0.67 <= card.box.h / rank.box.h <= 1.5
    )


def _covers(card: Corner, strip: Corner) -> bool:
'''),
])
patch("src/blackjack_coach/vision/familiar.py", [('''    #: How well it fits what is known about this table. It decides between two finds at one place.
    score: float = 0.0
''', '''    #: How well it fits what is known about this table. It decides between two finds at one place.
    score: float = 0.0
    #: The next card hides a part of it, and that was filled in for the reading.
    made_whole: bool = False
''')])
