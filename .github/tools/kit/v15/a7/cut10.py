"""What the first look makes of a place. cut10.py PICTURE X0 Y0 X1 Y1"""
import sys, cv2, numpy as np
from blackjack_coach.vision import recogniser as rc, corners
from blackjack_coach.vision.symbols import darkness_image, symbols_on_paper
from blackjack_coach.vision import load_rank_model
from blackjack_coach.interfaces import Calibration, Rect
frame = cv2.imread(sys.argv[1]); x0, y0, x1, y1 = map(int, sys.argv[2:6])
dark = darkness_image(frame)
def inside(b): return x0 <= b.x <= x1 and y0 <= b.y <= y1
s = symbols_on_paper(dark)
for b in s.boxes if hasattr(s, "boxes") else []:
    if x0 <= b[0] <= x1 and y0 <= b[1] <= y1: print("symbol", b)
r = rc.Recogniser(Calibration(Rect(0, 0, frame.shape[1], frame.shape[0]), (0.3, 0.2, 0.7, 0.5), (0.3, 0.55, 0.7, 0.95)), load_rank_model())
def read(shapes): return r._read(dark, shapes)
for c in corners.find_corners(frame, dark, lambda shapes: np.ones(len(shapes), bool)):
    if inside(c.box):
        p, ch = read([(c.box, c.paper)])
        best = np.argsort(-ch[0])[:3]
        raw = r._model.predict_proba(rc.cut_patches(dark, [(c.box, c.paper)]))[0]
        labels = r._model.labels
        print("corner", c.box, "face", c.face, "sure", c.sure, [(rc.FACE_LABELS[n], round(float(ch[0][n]), 3)) for n in best], "raw", sorted(((round(float(v), 3), l) for l, v in zip(labels, raw)), reverse=True)[:3])
o = r.observe(frame, 0.0)
print([(c.label, round(c.confidence, 2), c.box) for c in o.cards if inside(c.box)])
