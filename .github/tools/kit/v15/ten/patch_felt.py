import pathlib
def patch(path, pairs):
    p = pathlib.Path(path); s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (s.count(old), old)
        s = s.replace(old, new)
    p.write_text(s)
patch("tests/vision/felt.py", [('''    def card(self, text: str, x: int, y: int, height: float = 120, *, dim: float = 0.0) -> Felt:
        """``text`` is rank and suit, such as "10h". Returns the table, so that calls can be chained."""
        art, p = self.art(height), self._painter()
        box = QRectF(x, y, art.width, art.height)
''', '''    def card(
        self, text: str, x: int, y: int, height: float = 120, *, dim: float = 0.0, shadow: float = 0.0
    ) -> Felt:
        """``text`` is rank and suit, such as "10h". Returns the table, so that calls can be chained."""
        art, p = self.art(height), self._painter()
        box = QRectF(x, y, art.width, art.height)
        if shadow:  # of a card without a border, nothing else can be seen on another one
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, round(255 * shadow / 5)))
            for reach in range(1, 6):
                p.drawRoundedRect(box.adjusted(-reach, -reach, reach, reach), 2 * reach, 2 * reach)
''')])
patch("tests/vision/test_detection.py", [('''    table.card(rank + "s", 200, 400, height)
    return table.card("4c", 200 + round(print_.x() + share * print_.width()), 400, height).labels()
''', '''    table.card(rank + "s", 200, 400, height, shadow=0.4)
    beside = 200 + round(print_.x() + share * print_.width())
    return table.card("4c", beside, 400, height, shadow=0.4).labels()
''')])
