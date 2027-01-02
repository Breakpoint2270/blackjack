import pathlib
p = pathlib.Path("src/blackjack_coach/verify/moved_window.py"); s = p.read_text()
old = '''        """What really lies there, if anything."""
        for card in self._scene.cards_at(self._played):
            x, y, w, h = card.rank
            if abs(place.x + place.w / 2 - x - w / 2) < w and abs(place.y + place.h / 2 - y - h / 2) < h:
                return card.label
        return None
'''
new = '''        """What really lies there, if anything. In a tight hand, more than one rank is near."""

        def off(card: VisibleCard) -> float:
            x, y, w, h = card.rank
            across, down = place.x + place.w / 2 - x - w / 2, place.y + place.h / 2 - y - h / 2
            return max(abs(across) / w, abs(down) / h)

        # Of two in the same place, the upper one is asked about.
        nearest = min(reversed(self._scene.cards_at(self._played)), key=off, default=None)
        return nearest.label if nearest is not None and off(nearest) < 1 else None
'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
