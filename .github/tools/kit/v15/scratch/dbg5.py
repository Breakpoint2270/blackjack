import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def short(ev): return [(type(e).__name__, getattr(e,'label',None), getattr(e,'card_id',None), getattr(getattr(e,'zone',None),'value',None)) for e in ev]
label = sys.argv[1]
table = Table()
for what, n in (("Jp@440,400 10p@460,400 9d@500,100 5p@100,394~ 8p@120,394~", 15), (f"6p@500,400 7p@520,400 Kd@500,100 {label}p@443,394~ 2p@463,394~", 15)):
    for k in range(n):
        ev = short(table.show(what))
        if ev or k < 4: print(round(table.t, 2), ev, [(r.latest.label, r.latest.box.x, r.latest.zone.value, r.lately.n, r.doubts.label if r.doubts else None) for r in table.tracker._readings], [(c.label, c.box.x, c.zone.value, c.hidden) for c in table.tracker._cards()])
