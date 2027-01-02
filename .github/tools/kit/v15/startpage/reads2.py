"""As again2.py, but what was read on each picture near x FROMX..TOX (and what the tracker said about it)."""
import json, sys
import cv2
exec(open("/tmp/work/v15/startpage/again2.py").read().split("n = 0\nimport time")[0].replace("len(sys.argv) > 5", "True"))
x0, x1 = float(sys.argv[6]), float(sys.argv[7])
from blackjack_coach.vision import watcher as W_
import time, cProfile, pstats
tr = w._tracker
old = type(tr).update if hasattr(type(tr), "update") else None
import inspect
names = [n for n, f in inspect.getmembers(type(tr), inspect.isfunction) if not n.startswith("_")]
name = "update"
def spy(self, *a, **k):
    global last
    last = a
    return SAVED(self, *a, **k)
SAVED = getattr(type(tr), name); setattr(type(tr), name, spy)
prof = cProfile.Profile()
for r in rows:
    played = r[1]; line.advance(played); frame = s.frame(played).copy(); last = ()
    inside = lo <= played <= hi
    a = time.perf_counter()
    if inside and "--profile" in sys.argv: prof.enable()
    events = w.process(frame, r[0], ())
    if inside and "--profile" in sys.argv: prof.disable()
    took = time.perf_counter() - a
    if inside:
        found = list(last[0].cards)
        print(f"{played:6.3f} {took:.2f} s", [(c.label, c.box.x, c.box.y, c.box.w, c.box.h, round(getattr(c, "confidence", 0), 3), getattr(c, "covered", None)) for c in found if x0 <= c.box.x <= x1], "| events", [getattr(e, "label", type(e).__name__) for e in events])
if "--profile" in sys.argv: pstats.Stats(prof).sort_stats("tottime").print_stats(28)
