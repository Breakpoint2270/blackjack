"""Plays a made-up game with the pointer, and keeps what the reader knew when a rank was read at this place.
catch.py SEED SEATS trainer|random ROUNDS FROM TO X Y OUT.pkl"""
import os, sys, pickle
sys.path.insert(0, os.environ["TREE"] + "/src"); sys.path.insert(0, "/tmp/work/v15/rc1")
import numpy as np
from blackjack_coach.vision import familiar as fam
seed, seats, kind, rounds, lo, hi, X, Y, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), sys.argv[9]
from blackjack_coach.vision import watcher as w
now = [0.0]
old_process = w.TableWatcher.process
def process(self, frame, t):
    now[0] = t
    return old_process(self, frame, t)
w.TableWatcher.process = process
kept = []
old = fam.Familiar._look_at
def look(self, frame, dark, x, y, size, known, read):
    found = old(self, frame, dark, x, y, size, known, read)
    if lo <= now[0] <= hi and abs(x - X) <= 6 and abs(y - Y) <= 6:
        state = {k: getattr(self, k) for k in ("_pictures", "_heights", "_card", "_faces", "_paper", "_print")}
        print(round(now[0], 3), (x, y), found and (found.label, found.symbol.box, round(found.chance, 3)), flush=True)
        kept.append(pickle.dumps((now[0], frame, dark, x, y, size, list(known), state)))
    return found
fam.Familiar._look_at = look
import wander
print(wander.one((seed, seats, kind == "trainer", rounds)))
pickle.dump([pickle.loads(k) for k in kept], open(out, "wb"))
