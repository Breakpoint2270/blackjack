import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def short(ev): return [(type(e).__name__, getattr(e,'label',None), getattr(e,'card_id',None), getattr(getattr(e,'zone',None),'value',None)) for e in ev]
for gives in (0, 20):
    table = Table(); dealer = "9d@500,100"; x = 340 - gives
    print(short(table.show(f"{dealer} 7p@300,400 6p@320,400", pictures=10)))
    print(short(table.show(f"{dealer} 7p@300,400 6p@320,400 3p@340,400", pictures=4)))
    print(short(table.show(f"{dealer} 7p@300,400 6p@320,400 8p@340,400", pictures=30)))
    for what, n in ((f"{dealer} 7p@{x - 40},400 8p@{x},400 Kp@640,300", 1), (f"{dealer} 7p@{x - 40},400 8p@{x},400 Kp@480,350", 1), (f"{dealer} 7p@{x - 40},400 8p@{x},400 Kp@{x + 20},400", 20)):
        for k in range(n):
            ev = short(table.show(what))
            if ev or k < 3: print(round(table.t, 2), ev, [(r.latest.label, r.latest.box.x, r.lately.n, round(table.t - r.since, 2), r.doubts.label if r.doubts else None) for r in table.tracker._readings], [(c.label, c.box.x, c.hidden) for c in table.tracker._cards()])
    print(on_the_table(table.events))
