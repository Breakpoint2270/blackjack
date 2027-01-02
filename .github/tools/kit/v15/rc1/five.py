import sys, pickle, numpy as np, cv2
from blackjack_coach.vision import recogniser as R, symbols as S, corners as C
from blackjack_coach.vision.symbols import darkness_image
frame, reader = pickle.load(open(sys.argv[1], "rb"))
x0, y0, x1, y1 = map(int, sys.argv[2:6])
dark = darkness_image(frame)
near = lambda b: x0 <= b.x < x1 and y0 <= b.y < y1
print("dark around"); 
np.set_printoptions(linewidth=250)
print(dark[y0:y1, x0:x1])
for limit in (None,):
    syms = S.symbols_on_paper(frame) if False else None
shapes = reader._shapes(frame, len(frame))
print("shapes near:", [(s.symbol.box, round(s.symbol.paper), s.symbol.sure) for s in shapes if near(s.symbol.box)])
