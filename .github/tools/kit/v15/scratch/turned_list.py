"""Every card on its side that is read in a game: turned_list.py SEED SEATS PRACTICE WIDTH"""
import sys
sys.path.insert(0, "/home/user/blackjack-15c")
from tests.vision import test_sheets as ts
from blackjack_coach.vision import recogniser as rm
from blackjack_coach.vision.ranks import built_in
reader = None
for zones, t, frame in ts.moments_of(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4]), step=0.07):
    reader = reader or rm.Recogniser(zones, built_in())
    now = reader.observe(frame, t).cards
    print(f"{t:.2f}", [(c.label, c.box.x, c.box.y, round(c.confidence, 2), (c.face.x, c.face.y, c.face.w, c.face.h)) for c in now if c.turned], "|", [(c.label, c.box.x, c.box.y, c.face.h) for c in now if not c.turned and c.box.y > 250])
