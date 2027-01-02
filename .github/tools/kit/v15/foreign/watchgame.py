"""The table of a reviewer's game without any mishap: python watchgame.py SEED T OUT.png [T2 ...]  - what is read and what the tracker has"""
import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
seed, out, times = int(sys.argv[1]), sys.argv[2], [float(a) for a in sys.argv[3:]]; sys.argv = ["x"]
import cv2, logging
logging.disable(logging.CRITICAL)
import mishaps as Mi, table as TT
from blackjack_coach.verify import moved_window as mw
Mi.patch()
def nothing(desktop, rng): yield 0.1
take = mw._Game.take
def taking(self, timeout):
    taken = take(self, timeout)
    if taken is not None and times and taken.t >= times[0]:
        t = times.pop(0); x, y = self.desktop.at
        cv2.imwrite(out.replace(".png", f"_{t:.1f}.png"), self._table_now)
        w = self._watchers[-1]; cal = w._calibration
        print(f"--- {taken.t:.2f}  region {self.watch.region}")
        print("  there  ", [(c.label, str(c.zone)[:2], c.hand, round(c.face[0]), round(c.face[1]), round(c.face[2]), round(c.face[3]), round(c.clear, 2), c.resting) for c in self._scene.cards_at(self._played)])
        print("  tracker", [(r.latest.label, str(getattr(r.latest, "zone", ""))[:2], round(r.latest.box.x), round(r.latest.box.y), round(r.latest.box.w), round(r.latest.box.h), round(r.latest.confidence, 2)) for r in w._tracker._readings])
        print("  known  ", [(l, p.x, p.y) for l, p in w.known_cards])
        o = w._reader.observe(taken.picture, taken.t); print("  one picture", [(c.label, round(c.confidence, 2), c.box.x, c.box.y, c.box.w, c.box.h) for c in o.cards])
    return taken
mw._Game.take = taking
TT.run(seed, Mi.once(nothing), rounds=2, trainer=False, seats=None, waits=True)
