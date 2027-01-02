import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def short(ev): return [(type(e).__name__, getattr(e,'label',None), getattr(e,'card_id',None), getattr(getattr(e,'zone',None),'value',None)) for e in ev]
def his(text): c = card(text); return replace(c, box=Rect(c.box.x, c.box.y, c.box.w, 13))
table = Felt()
table.show("8d@296,109 7d@345,109 Kd@392,109 Qp@168,225 Jp@195,225", pictures=15)
for k in range(5):
    ev = table.look([*(his(f"{r}o@{a},219~") for r, a in (("2", 184), ("J", 199), ("3", 213))), card("8d@296,109"), card("9p@296,225"), card("Kp@346,225")])
    print(short(ev), [(r.latest.label, r.latest.box.x, r.latest.zone.value, r.lately.n, r.doubts.label if r.doubts else None) for r in table.tracker._readings], [(c.label, c.box.x, c.zone.value, c.hidden, c.odd, c.full_height) for c in table.tracker._cards()], table.tracker._two_sizes)
