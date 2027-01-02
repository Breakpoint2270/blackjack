"""Where does the reader see a rank that the mouse pointer touches? Share of the smaller box that lies in both.
share.py SEED trainer|random [zone]"""
import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
import cv2; cv2.setNumThreads(1)
import numpy as np, random
from collections import Counter
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.verify import moving_cards as mc
POINTER = np.array(((0, 0), (0, 17), (4, 13.5), (6.7, 19.5), (9.3, 18.4), (6.6, 12.6), (12, 12.6)))
def draw(img, x, y, size, black):
    pts = np.round((POINTER * size + (x, y)) * 16).astype(np.int32)
    fill, rim = ((0, 0, 0), (255, 255, 255)) if black else ((255, 255, 255), (0, 0, 0))
    cv2.fillPoly(img, [pts], fill, cv2.LINE_AA, 4); cv2.polylines(img, [pts], True, rim, 1, cv2.LINE_AA, 4)
seed, trainers = int(sys.argv[1]), sys.argv[2] == "trainer"; zone = sys.argv[3] if len(sys.argv) > 3 else None
rng = random.Random(seed)
table = mc.Table(seed, mc.Kind("x"), 3, trainers)
scene = mock_scene(seed, seats=3, size=mc.TRAINERS_TABLE if trainers else mc.TABLE, rules=table.rules, look=themed_look("trainer", seed=seed, seats=3) if trainers else None, rounds=3, decision_delay=1.0)
line = scene.timeline; wide, high = scene.pixels
r = Recogniser(Calibration(Rect(0, 0, wide, high), line.dealer_zone, line.player_zone), built_in())
done, out, shares, dist, notes = Counter(), Counter(), [], [], []
t = 0.0
while t < 60 and line.finished_at is None:
    t += 1.7; line.advance(t)
    frame = scene.frame(t); r.observe(frame, t)
    for card in scene.cards_at(t):
        if not card.label or not card.resting or not card.flat or card.clear < 0.9 or done[card.label, card.zone.value] or (zone and card.zone.value != zone): continue
        done[card.label, card.zone.value] += 1
        x, y, w, h = card.rank
        x0, y0 = max(0, int(x - 2.2 * h)), max(0, int(y - 1.5 * h)); part = frame[y0:y0 + int(6 * h), x0:x0 + int(6.5 * h)]
        for n in range(60):
            black, size = rng.random() < 0.3, rng.choice((1.0, 1.0, 1.25, 1.5))
            px, py = x + rng.uniform(-14, w + 6), y + rng.uniform(-16, h + 10)
            img = part.copy(); draw(img, px - x0, py - y0, size, black)
            one = Recogniser(Calibration(Rect(0, 0, wide, high), line.dealer_zone, line.player_zone), built_in()); one._familiar = r._familiar
            keep = (dict(r._familiar._heights),)
            found = []
            for c in one.observe(img, 0.0).cards:
                b = Rect(c.box.x + x0, c.box.y + y0, c.box.w, c.box.h)
                iw, ih = min(b.right, x + w) - max(b.x, x), min(b.bottom, y + h) - max(b.y, y)
                if iw > 0 and ih > 0:
                    found.append((c.label, c.confidence, b, iw * ih / min(b.w * b.h, w * h), np.hypot(b.x + b.w / 2 - x - w / 2, b.y + b.h / 2 - y - h / 2) / h))
            if not found: out["not read"] += 1; continue
            lab, conf, b, share, d = max(found, key=lambda f: f[1])
            kind = "right" if lab == card.label else "other rank" if conf >= 0.6 else "doubtful other rank"
            out[kind] += 1; out[len(found)] += len(found) > 1
            if kind == "other rank" or (kind == "right" and not 0.85 < b.h / h < 1.2):
                shares.append(share); dist.append(d)
                notes.append((kind, card.label, card.zone.value, lab, round(conf, 2), tuple(round(v) for v in card.rank), (b.x, b.y, b.w, b.h), round(share, 2), round(d, 2)))
print(seed, sys.argv[2], dict(out), "shares", [round(float(np.quantile(shares, q)), 2) for q in (0, 0.02, 0.05, 0.1, 0.5)] if shares else "", "distances", [round(float(np.quantile(dist, q)), 2) for q in (0.5, 0.9, 0.95, 0.98, 1)] if dist else "", "touch but not within", sum(s < 0.5 for s in shares), "of", len(shares))
for n in sorted(notes, key=lambda n: n[-2])[:8]: print("  ", *n)
