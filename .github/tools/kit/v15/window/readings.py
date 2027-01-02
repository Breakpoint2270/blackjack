"""The readings and what the tracker says, picture by picture: readings.py SEED KIND ANIMATED FROM TO"""
import sys
import cv2
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import watcher as w
from blackjack_coach.vision import tracker as tr
cv2.setNumThreads(1)
seed, kind, animated, first, last = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", float(sys.argv[4]), float(sys.argv[5])
game = m._Game(m.Table(seed, kind, 3, animated))
inner = tr.Tracker.update if hasattr(tr, "Tracker") else None
cls = next(c for c in vars(tr).values() if isinstance(c, type) and hasattr(c, "update") and "Tracker" in c.__name__)
inner = cls.update
def update(self, *a, **k):
    out = inner(self, *a, **k)
    now = game._pictures / m.FPS
    if first <= now <= last:
        seen = a[0] if a else next(iter(k.values()))
        cards = getattr(seen, "cards", seen)
        print(f"{now:.2f} t={getattr(seen, 't', 0):.2f}", [(c.label, round(c.confidence, 2), c.box.x, c.box.y, c.box.w, c.box.h) for c in cards])
        for e in out if out else (): print("        ", type(e).__name__, getattr(e, "label", ""), getattr(e, "zone", ""))
    return out
cls.update = update
take = game.take
class Done(Exception): pass
def taking(timeout):
    if game._pictures / m.FPS > last: raise Done
    return take(timeout)
game.take = taking
try: game.play()
except Done: pass
