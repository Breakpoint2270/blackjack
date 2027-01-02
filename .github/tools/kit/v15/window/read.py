"""What is read in a part of a picture: read.py PICTURE X Y W H"""
import sys
import cv2
from blackjack_coach.interfaces import Calibration, Rect
from blackjack_coach.vision.reader import CardReader
from blackjack_coach.vision.rows import load_rank_model
cv2.setNumThreads(1)
p = cv2.imread(sys.argv[1]); x, y, w, h = map(int, sys.argv[2:6])
table = p[y:y+h, x:x+w].copy()
cal = Calibration(Rect(0, 0, w, h), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0))
r = CardReader(cal, load_rank_model())
for c in sorted(r.observe(table, 0.0).cards, key=lambda c: (c.box.y // 60, c.box.x)):
    print(c.label, round(c.confidence, 3), c.zone, c.box, [(a, round(b, 2)) for a, b in c.candidates[:3]])
