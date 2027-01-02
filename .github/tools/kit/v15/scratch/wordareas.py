"""Which parts of the picture are searched for words, and how long it takes: wordareas.py SEED SEATS WxH ROUNDS FACTOR"""
import sys, time, collections
import numpy as np
sys.path.insert(0, "/tmp/work/v15/scratch")
import asliv
from blackjack_coach.vision import shuffles
seed, seats, rounds, factor = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[4]), float(sys.argv[5])
size = tuple(map(int, sys.argv[3].split("x")))
rows = []
old = shuffles.ShuffleSpotter._read
def read(self, frame, new, cards):
    s = time.thread_time(); out = old(self, frame, new, cards); d = (time.thread_time() - s) * 1000
    p = new.place
    mask = np.zeros(frame.shape[:2], bool)
    for c in cards: mask[max(0, c.y):c.bottom, max(0, c.x):c.right] = True
    part = mask[p.y:p.bottom, p.x:p.right]
    rows.append((round(now_t[0], 2), p.w, p.h, d, part.mean(), sum(1 for c in cards if c.x < p.right and p.x < c.right and c.y < p.bottom and p.y < c.bottom)))
    return out
shuffles.ShuffleSpotter._read = read
now_t = [0.0]
look = shuffles.ShuffleSpotter.look
def looked(self, frame, t, **k):
    now_t[0] = t; return look(self, frame, t, **k)
shuffles.ShuffleSpotter.look = looked
asliv.play(seed, seats, size, rounds, factor)
by = collections.defaultdict(list)
for r in rows: by[r[0]].append(r)
print("parts", len(rows), "pictures", len(by), "ms in all", round(sum(r[3] for r in rows)))
for t, rs in sorted(by.items(), key=lambda kv: -sum(r[3] for r in kv[1]))[:12]:
    print(f"{t:6.2f} {sum(r[3] for r in rs):5.0f} ms ", " | ".join(f"{r[1]}x{r[2]} {r[3]:.0f}ms cards {r[5]} {r[4]:.0%}" for r in rs))
