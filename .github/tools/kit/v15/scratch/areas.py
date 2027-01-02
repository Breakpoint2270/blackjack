"""How large are the parts that are searched in the slow pictures: areas.py SEED SEATS WxH ROUNDS ABOVE_MS"""
import sys, time, collections
sys.path.insert(0, "/tmp/work/v15/scratch")
import numpy as np
import asliv
from blackjack_coach.vision import recogniser, sheets
now = []
together = sheets.Sheets.together
shapes = recogniser.Recogniser._shapes
def noted(self, some):
    part, where = together(self, some)
    now.append([len(some), sum(s.place.w * s.place.h for s in some), where.w * where.h, 0.0, [(s.place.x, s.place.y, s.place.w, s.place.h) for s in some]])
    return part, where
def clocked(self, frame, height):
    s = time.thread_time(); out = shapes(self, frame, height); now[-1][3] = (time.thread_time() - s) * 1000; return out
sheets.Sheets.together = noted; recogniser.Recogniser._shapes = clocked
seed, seats, size, rounds, above = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5])
process = asliv.mc.TableWatcher.process
rows = []
def counted(self, frame, t, *a):
    now.clear(); s = time.thread_time(); out = process(self, frame, t, *a); d = (time.thread_time() - s) * 1000
    if d > above: rows.append((t, d, [list(x) for x in now]))
    return out
asliv.mc.TableWatcher.process = counted
asliv.play(seed, seats, size, rounds, 0)
print(len(rows), "slow pictures; searches per picture", np.mean([len(r[2]) for r in rows]))
for t, d, parts in rows[:: max(1, len(rows) // 22)]:
    print(f"{t:6.2f} {d:4.0f} ms:", "; ".join(f"{n} pieces, {own // 1000}k of {all_ // 1000}k pixels {ms:.0f} ms {places}" for n, own, all_, ms, places in parts)[:330])
