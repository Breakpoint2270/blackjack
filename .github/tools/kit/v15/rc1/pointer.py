"""The mouse pointer at the rank of another player's card: is it read with a wrong height?   pointer.py SEED LIGHT"""
import os, sys
sys.path.insert(0, os.environ["TREE"])
from collections import Counter
from tests.vision.test_mock_trainer import *
POINTER = np.array(((0, 0), (0, 17), (4, 13.5), (6.7, 19.5), (9.3, 18.4), (6.6, 12.6), (12, 12.6)))
def draw(img, x, y, size, black):
    pts = np.round((POINTER * size + (x, y)) * 16).astype(np.int32)
    fill, rim = ((0, 0, 0), (255, 255, 255)) if black else ((255, 255, 255), (0, 0, 0))
    cv2.fillPoly(img, [pts], fill, cv2.LINE_AA, 4); cv2.polylines(img, [pts], True, rim, 1, cv2.LINE_AA, 4)
seed, light = int(sys.argv[1]), float(sys.argv[2])
scene = scene_of(seed, g.basic_strategy, seats=3); out = Counter(); notes = []; done = Counter()
line = scene.timeline
for t in moments(scene, 60, step=3.1):
    frame = (scene.frame(t) * light + 0.5).astype(np.uint8)
    for card in scene.cards_at(t):
        if card.zone is not Zone.OTHER or not card.resting or not card.flat or card.clear < 0.9 or done[card.label]: continue
        done[card.label] += 1
        x, y, w, h = card.rank
        x0, y0 = int(x) - 60, int(y) - 40
        part = frame[y0:y0 + 190, x0:x0 + 200]
        r = Recogniser(Calibration(Rect(0, 0, 200, 190), line.dealer_zone, line.player_zone), load_rank_model())
        for black in (False, True):
            for size in (1.0,):
                for dy in range(-14, int(h) + 8, 7):
                    for dx in range(-12, int(w) + 4, 6):
                        img = part.copy(); draw(img, x - x0 + dx, y - y0 + dy, size, black)
                        near = [c for c in r.observe(img, 0.0).cards if abs(c.box.x - x + x0) < 0.4 * h and abs(c.box.y - y + y0) < 0.4 * h]
                        if not near: out["not read"] += 1; continue
                        c = max(near, key=lambda c: c.confidence)
                        k = "other rank" if c.label != card.label else "too high" if c.box.h > 1.19 * h else "too low" if c.box.h < 0.8 * h else "right"
                        out[k] += 1
                        if k == "too high": notes.append((card.label, card.suit, "black" if black else "white", size, dx, dy, (c.box.x + x0 - round(x), c.box.y + y0 - round(y), c.box.w, c.box.h), round(h), round(c.confidence, 2)))
print(seed, light, dict(out), sum(out.values()))
for n in notes[:: max(1, len(notes) // 12)]: print("  ", *n)
