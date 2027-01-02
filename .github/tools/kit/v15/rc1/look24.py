import os, sys
sys.path.insert(0, os.environ["TREE"])
import cv2
from tests.vision.test_mock_trainer import *
seed, when = int(sys.argv[1]), float(sys.argv[2])
scene = scene_of(seed, g.basic_strategy, seats=3)
for t in moments(scene, 60, step=1.7):
    frame, cards = scene.frame(t), scene.cards_at(t)
    if abs(t - when) < 0.06:
        for card in cards:
            if card.zone.value == "dealer": print(round(t, 2), card.label, [round(v) for v in card.rank], "face", [round(v) for v in card.face], "clear", round(card.clear, 2), "flat", card.flat, "resting", card.resting)
        for c in reader_of(scene).observe(frame, t).cards:
            if c.zone.value == "dealer": print("  seen", c.label, c.box, round(c.confidence, 2))
        cv2.imwrite(f"/tmp/work/v15/rc1/look_{seed}.png", frame[150:480, 560:1100])
        break
