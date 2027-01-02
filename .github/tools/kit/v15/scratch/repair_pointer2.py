from pathlib import Path
p = Path("src/blackjack_coach/vision/tracker.py"); s = p.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
# R3: the reading keeps how sure its latest pictures were
sub('''    clearest: DetectedCard | None = None
    #: Pictures in which it read the same''', '''    clearest: DetectedCard | None = None
    #: How sure the latest pictures were, since the last change of mind.
    newest: deque[float] = field(default_factory=lambda: deque(maxlen=_NEWEST))
    #: Pictures in which it read the same''')
sub('''            self.lately = _Pictures()
            self.flown = 0
''', '''            self.lately = _Pictures()
            self.newest.clear()
            self.flown = 0
''')
sub('''        self.lately += _Pictures(1, dict(card.candidates) or {card.label: card.confidence})
''', '''        self.lately += _Pictures(1, dict(card.candidates) or {card.label: card.confidence})
        self.newest.append(card.confidence)
''')
sub('''#: How sure two readings at one place have to be''', '''#: And how sure it is then is told by so many pictures, the latest ones.
_NEWEST = 3
#: How sure two readings at one place have to be''')
sub('''        """A counted card reads as something else now."""
        label, confidence = self._best(reading)
        halfway = card.confidence + 0.5 * (1 - card.confidence)
        if t - reading.since < _SECOND_THOUGHTS or confidence < halfway:
            return []
''', '''        """A counted card reads as something else now.

        If it has landed under the mouse pointer, it may take a while until that is clear. So what counts is how it
        looks now.
        """
        label = reading.latest.label
        confidence = sum(reading.newest) / _NEWEST
        halfway = card.confidence + 0.5 * (1 - card.confidence)
        if t - reading.since < _SECOND_THOUGHTS or confidence < halfway:
            return []
''')
sub('''        card.label, card.confidence, card.unsure = label, confidence, False
        self._found(card, reading.latest, t)
''', '''        card.label, card.confidence, card.unsure = label, confidence, False
        card.start_afresh(reading.latest)
        self._found(card, reading.latest, t)
''')
sub('''    @property
    def at_its_best(self) -> DetectedCard:''', '''    def start_afresh(self, place: DetectedCard) -> None:
        """It was misread so far, perhaps together with something that touched it. So nothing that was read before tells
        how large it is, or how it looks."""
        self.first = self.look = self.latest = place
        self.before.clear()
        self.tallest = self.width_then = 0

    @property
    def at_its_best(self) -> DetectedCard:''')
p.write_text(s)
