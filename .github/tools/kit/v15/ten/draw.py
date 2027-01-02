"""Draws cards that partly cover each other, in the looks of the mock tables."""
import random
import cv2, numpy as np
from PySide6.QtGui import QPainter
from PySide6.QtGui import QImage
from blackjack_coach.vision.mock.looks import themed_look, random_look
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.scene import _as_array
from blackjack_coach.vision.mock.timeline import CardSprite, Path
from blackjack_coach.vision.mock import game as g

RANKS = "A 2 3 4 5 6 7 8 9 10 J Q K".split()
SUITS = g.SUITS

class Drawer:
    def __init__(self, seed, trainer=False, times=1.0):
        self.seed = seed
        size = (1512, 806) if trainer else (1100, 720)
        self.scene = mock_scene(seed, seats=2, size=size, look=themed_look("trainer", seed=seed, seats=2) if trainer else None, rounds=2, times=times)
        line = self.scene.timeline
        t = 0.0
        self.art = None
        while self.art is None and t < 60:
            t += 0.5
            line.advance(t)
            for s in line.cards:
                if s.owner not in (g.ME, g.DEALER):
                    self.art = s.art
                    break
        suits = {s.card.suit for s in line.cards}
        self.suits = list(g.SUITS)
        self.background = self.scene._draw_background()

    def picture(self, rows):
        """rows: lists of (label, suit, x, y) in table units, drawn in this order. Gives the picture and the true rank boxes in pixels."""
        scene, z = self.scene, self.scene.look.zoom
        image = QImage(*scene.pixels, QImage.Format.Format_RGB32)
        p = QPainter(image)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(0, 0, self.background)
        p.scale(z, z)
        boxes = []
        for n, (label, suit, x, y) in enumerate(rows):
            s = CardSprite(n, g.Card(label, suit), 1, 0, 0, self.art, Path(x, y), -1.0, 0.0)
            scene._draw_card(p, s, 1.0)
            r = self.art.face(s.card).rank
            boxes.append((label, (x + r.x()) * z, (y + r.y()) * z, r.width() * z, r.height() * z))
        p.end()
        picture = _as_array(image)
        if scene.look.blur:
            picture = cv2.GaussianBlur(picture, (0, 0), scene.look.blur)
        return picture.copy(), boxes

    def covered(self, pairs, share, where=(0.1, 0.4)):
        """Each pair (label, suit, label, suit): the second card leaves this share of the first one's rank free."""
        rows = []
        line = self.scene.timeline
        wide, high = line.size
        x, y = where[0] * wide, where[1] * high
        for a, sa, b, sb in pairs:
            r = self.art.face(g.Card(a, sa)).rank
            d = r.x() + share * r.width()
            rows += [(a, sa, x, y), (b, sb, x + d, y)]
            x += d + 1.35 * self.art.width
            if x + 2.3 * self.art.width > 0.95 * wide:
                x, y = where[0] * wide, y + 1.25 * self.art.height
        return self.picture(rows)
