"""All cards of other players that are read with the wrong height, at several lights.   heights.py SEED LIGHT FROM TO"""
import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_mock_trainer import *
seed, light, start, stop = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
scene = scene_of(seed, g.basic_strategy, seats=3); notes = {}; total = 0
for t in moments(scene, stop, step=1.5):
    if t <= start: continue
    seen = reader_of(scene).observe((scene.frame(t) * light + 0.5).astype(np.uint8), t).cards
    for card in scene.cards_at(t):
        if card.zone is Zone.OTHER and card.resting and card.flat and card.clear > 0.9:
            x, y, w, high = card.rank
            total += 1
            near = [c for c in seen if abs(c.box.x - x) < 0.2 * high and abs(c.box.y - y) < 0.2 * high]
            if len(near) != 1 or near[0].label != card.label or abs(near[0].box.h - high) > 1 + 0.05 * high:
                notes.setdefault((card.label, card.suit, tuple(round(v) for v in card.rank), round(card.clear, 2)), []).append((t, [(c.label, (c.box.x, c.box.y, c.box.w, c.box.h), round(c.confidence, 3)) for c in near]))
print("cards", total)
for k, v in notes.items(): print(k, len(v), "times, first", v[0])
