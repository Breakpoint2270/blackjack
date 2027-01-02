import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def short(ev): return [(type(e).__name__, getattr(e,'label',None), getattr(e,'card_id',None), getattr(getattr(e,'zone',None),'value',None)) for e in ev]
table = Table()
for what, n in ((f"{ROUND} 10o@474,400", 10), (f"{ROUND} 6o@513,400", 30), (f"{ROUND} 6o@441,400", 30), (f"{ROUND} 6o@441,400 Ko@474,400", 30)):
    for k in range(n):
        ev = short(table.show(what))
        if ev or k < 4: print(round(table.t, 2), ev, [(r.latest.label, r.latest.box.x, r.latest.zone.value, r.lately.n, r.doubts.label if r.doubts else None) for r in table.tracker._readings], [(c.label, c.box.x, c.zone.value, c.hidden) for c in table.tracker._cards()])
