"""What _left_over finds in one picture of dump.py's game: one_pic.py SEED KIND SEATS WIDTH PICTURE"""
import sys, cv2
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.vision import load_rank_model, recogniser as rm
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
seed, kind, seats, W, n = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
H = round(W * (806 / 1512 if kind == "trainer" else 588 / 1104))
how = {"look": themed_look("trainer", seed=seed, seats=seats)} if kind == "trainer" else {}
s = mock_scene(seed, seats=seats, size=(W, H), rules=Rules(decks=6), rounds=2, decision_delay=0.5, animated=True, **how)
line = s.timeline; r = rm.Recogniser(Calibration(Rect(0, 0, W, H), line.dealer_zone, line.player_zone), load_rank_model())
can = rm.Recogniser._can_be_mine; left = rm.Recogniser._left_over; on = [False]
def can_be(self, place, far, shape):
    ok = can(self, place, far, shape)
    if on[0]: print("   place", place, "can be mine" if ok else "no")
    return ok
def lo(self, dark, found):
    out = left(self, dark, found)
    if on[0]: print("   found", [(f.symbol.face, f.symbol.box.h) for f in found]); print("   sheets", [x.place for x in out], "of", [x.place for x in self._sheets.all])
    return out
rm.Recogniser._can_be_mine, rm.Recogniser._left_over = can_be, lo
for k in range(n + 2):
    t = 0.0
    for _ in range(k): t += 1 / 15
    line.advance(t)
    if k < n - 3: continue
    on[0] = k == n
    o = r.observe(s.frame(t).copy(), t)
    if k == n: print([(c.label, c.turned, c.box, c.face) for c in o.cards])
