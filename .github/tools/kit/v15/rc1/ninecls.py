"""What does the reader see of the rank at the given place of a picture?   ninecls.py PNG X Y [OUT.png]"""
import os, sys
sys.path.insert(0, os.environ["TREE"] + "/src")
import cv2, numpy as np
cv2.setNumThreads(1)
from blackjack_coach.interfaces import Rect, Zone, Calibration, FACE_LABELS
from blackjack_coach.vision.ranks import load_rank_model
from blackjack_coach.vision import recogniser as rc
png, x, y = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
frame = cv2.imread(png)
model = load_rank_model()
r = rc.Recogniser(Calibration(Rect(0, 0, frame.shape[1], frame.shape[0]), (0.3, 0.0, 0.7, 0.45), (0.0, 0.45, 1.0, 1.0)), model)
shapes = []
old = rc.Recogniser._first_look
def first_look(self, some):
    shapes.extend(some)
    return old(self, some)
rc.Recogniser._first_look = first_look
o = r.observe(frame, 0.0)
def near(b): return abs(b.x - x) < 40 and abs(b.y - y) < 40
print("read:", [(c.label, c.box, round(c.confidence, 3), [(a, round(p, 3)) for a, p in c.candidates], c.face) for c in o.cards if near(c.box)])
pics = []
for s in shapes:
    if near(s.symbol.box):
        best = np.argsort(-s.chances)[:3]
        print(s.symbol.box, "sure", s.symbol.sure, "endless", s.symbol.endless, "paper", round(s.symbol.paper, 1), "face", s.symbol.face, "rows", s.rows, "whole", s.made_whole, "suit", s.with_suit, [(FACE_LABELS[n], round(float(s.chances[n]), 3)) for n in best])
        p = s.patch
        p = (255 * (p - p.min()) / max(1e-6, p.max() - p.min())).astype(np.uint8)
        pics.append(cv2.resize(cv2.copyMakeBorder(p, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=128), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST))
if len(sys.argv) > 4 and pics:
    cv2.imwrite(sys.argv[4], np.hstack(pics))
