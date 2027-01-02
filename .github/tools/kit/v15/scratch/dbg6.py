import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def short(ev): return [(type(e).__name__, getattr(e,'label',None), getattr(e,'card_id',None), getattr(getattr(e,'zone',None),'value',None)) for e in ev]
label, dx, dy, dealer = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
table = Table()
for what, n in (("Jp@440,400 10p@460,400 9d@500,100 5p@100,393~ 8p@120,393~", 15), (f"6p@500,400 7p@520,400 {dealer}d@500,100 {label}p@{440+dx},{400-dy}~ 2p@{460+dx},{400-dy}~", 15)):
    for k in range(n):
        ev = short(table.show(what))
        if ev and k > 0: print(round(table.t, 2), ev, [(c.label, c.box.x, c.zone.value, c.hidden) for c in table.tracker._cards()])
print("LAST", dx, dy, [(c.label, c.zone.value) for c in table.tracker._cards()])
