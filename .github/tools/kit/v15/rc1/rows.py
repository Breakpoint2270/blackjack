"""The rows of the boxes at one place: how light the paper is right across.   rows.py SEED WHEN LIGHT LABEL"""
import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_mock_trainer import *
from blackjack_coach.vision.symbols import darkness_image
seed, when, light, label = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
scene = scene_of(seed, g.basic_strategy, seats=3)
for t in moments(scene, 60, step=1.7):
    if abs(t - when) > 0.06: continue
    frame, cards = (scene.frame(t) * light + 0.5).astype(np.uint8), scene.cards_at(t)
    r = reader_of(scene)
    dark = darkness_image(frame)
    for card in cards:
        if card.label != label or card.zone.value != "other": continue
        x, y, w, h = card.rank
        for s in r._shapes(frame, len(frame)):
            b = s.symbol.box
            if abs(b.x - x) < 0.3 * h and abs(b.y - y) < 0.3 * h:
                print(card.label, card.suit, [round(v) for v in card.rank], "box", (b.x, b.y, b.w, b.h), "paper", round(s.symbol.paper), "face", s.symbol.face, "sure", s.symbol.sure, "reads", trainer and [(l, round(float(c), 3)) for l, c in zip("A 2 3 4 5 6 7 8 9 10 J Q K".split(), s.chances) if c > 0.02])
                if b.h > 1.3 * h:
                    part = dark[b.y:b.bottom, b.x:b.right] / s.symbol.paper
                    for n, row in enumerate(part): print(f"{n:3d}", " ".join(f"{int(v * 100):3d}" for v in row))
        break
    break
