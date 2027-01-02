"""Is it worth searching the pieces one by one? apart.py SEED SEATS WxH ROUNDS FACTOR THEME ABOVE_MS"""
import sys, time
sys.path.insert(0, "/tmp/work/v15/scratch")
import numpy as np, asliv
from blackjack_coach.vision import recogniser, sheets
parts = []; real = recogniser.find_corners
def find(part, *a, **k):
    s = time.thread_time(); out = real(part, *a, **k); parts.append([part.shape[:2], (time.thread_time() - s) * 1000, int((part.max(axis=2) > 0).sum())]); return out
recogniser.find_corners = find
together = sheets.Sheets.together; asked = []
def tog(self, some):
    out = together(self, some); asked.append([(s.place.w, s.place.h) for s in some]); return out
sheets.Sheets.together = tog
s = sys.argv; process = asliv.mc.TableWatcher.process; rows = []
def p(self, f, t, *a):
    parts.clear(); asked.clear(); b = time.thread_time(); out = process(self, f, t, *a); d = (time.thread_time() - b) * 1000
    if d > float(s[7]): rows.append((t, d, [(x[0], round(x[1], 1), round(x[2] / (x[0][0] * x[0][1]), 2)) for x in parts], [list(a) for a in asked]))
    return out
asliv.mc.TableWatcher.process = p
asliv.play(int(s[1]), int(s[2]), tuple(map(int, s[3].split("x"))), int(s[4]), float(s[5]), s[6])
for t, d, p_, a in rows: print(f"{t:6.2f} {d:4.0f} ms  parts (size, ms, filled) {p_}  pieces {a}"[:330])
