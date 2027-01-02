"""How alike the place of a rank that looks larger was before. corr.py SEED KIND TRAINERS T"""
import sys
sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
import cv2, numpy as np
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision.tracker import Tracker
seed, kind, trainers, at = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4])
now = [0.0]; watcher = [None]
process = mc.TableWatcher.process
class Enough(Exception): pass
def watched(self, frame, t):
    now[0] = t; watcher[0] = self
    if t > at + 0.3: raise Enough
    return process(self, frame, t)
mc.TableWatcher.process = watched
old = Tracker._as_it_was
def asked(self, card, picture, still_there, *more):
    known = self._known_there(card, picture, still_there)
    if known is not None and abs(now[0] - at) < 0.3 and card.rank_height > 1.1 * known.latest.rank_height + 1:
        l, place, w = known.latest, card.box, watcher[0]
        x, y = place.x - l.box.x + l.inset[0], place.y - l.box.y + l.inset[1]
        before = l.whole[max(0, y - 2): y + place.h + 2, max(0, x - 2): x + place.w + 2]
        here = w._frame[place.y: place.y + place.h, place.x: place.x + place.w]
        print(now[0], card.label, card.box, "latest", l.box, "whole", l.whole.shape, "inset", l.inset, "corr", cv2.matchTemplate(before, here, cv2.TM_CCOEFF_NORMED).max())
        for cut in (2, 4, 6, 8):
            h2 = here[:, : -cut]
            print("   without", cut, cv2.matchTemplate(before, h2, cv2.TM_CCOEFF_NORMED).max())
        big = np.hstack([cv2.resize(p, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)[:300] for p in (before[2:-2, 2:-2][:here.shape[0]], here)])
        cv2.imwrite(f"/tmp/work/v15/a7/corr_{seed}_{now[0]:.2f}.png", big)
    return old(self, card, picture, still_there, *more)
Tracker._as_it_was = asked
try:
    mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))
except Enough:
    pass
