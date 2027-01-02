import sys, pickle, numpy as np, cv2
from blackjack_coach.vision import recogniser as R
from blackjack_coach.vision.symbols import darkness_image, symbols_on_paper
from blackjack_coach.interfaces import FACE_LABELS
frame, reader = pickle.load(open(sys.argv[1], "rb"))
x0, y0, x1, y1 = map(int, sys.argv[2:6])
dark = darkness_image(frame); np.set_printoptions(linewidth=250)
for s in reader._shapes(frame, len(frame)):
    b = s.symbol.box
    if x0 <= b.x < x1 and y0 <= b.y < y1: print("shape", b, FACE_LABELS[int(s.chances.argmax())], round(float(s.chances.max()), 3), "sure", s.symbol.sure, "suit", s.with_suit, "whole", s.made_whole, "face", s.symbol.face, "paper", round(s.symbol.paper))
b = symbols_on_paper(dark)
for box in np.asarray(b.boxes).tolist():
    if x0 - 2 <= box[0] < x1 and y0 - 2 <= box[1] < y1: print("symbol", box)
cv2.imwrite("/tmp/work/v15/rc1/shape.png", cv2.resize(frame[y0 - 10:y0 + 80, x0 - 10:x0 + 110], None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST))
print(dark[y0 + 24:y0 + 42, x0:x0 + 26])
