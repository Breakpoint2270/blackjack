import sys
sys.path.insert(0, "/home/user/blackjack-15c")
from tests.vision import test_sheets as ts
from blackjack_coach.vision import recogniser as rm
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.interfaces import Rect
left_over = rm.Recogniser._left_over
now = [0.0]
beside = rm._is_beside
def noted(self, dark, found):
    out = left_over(self, dark, found)
    if out and any(s not in self._sideways[0]._known for s in out):
        mine, others = self._as_large_as_mine(found, dark.shape)
        print(f"{now[0]:.2f} sheets {[(s.place.x, s.place.y, s.place.w, s.place.h) for s in out]} places {places[-6:]} others {[(f.x, f.y, f.w, f.h) for f in others]} mine {[(f.x, f.y, f.w, f.h) for f in mine]}"[:420])
    return out
can = rm.Recogniser._can_be_mine
places = []
def can_be(self, place, far, shape):
    ok = can(self, place, far, shape)
    if ok: places.append((place.x, place.y, place.w, place.h))
    return ok
rm.Recogniser._can_be_mine = can_be
rm.Recogniser._left_over = noted
reader = None
for zones, t, frame in ts.moments_of(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4]), step=0.07):
    reader = reader or rm.Recogniser(zones, built_in()); now[0] = t; places.clear()
    reader.observe(frame, t)
