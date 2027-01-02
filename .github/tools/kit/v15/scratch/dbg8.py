import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def short(ev): return [(type(e).__name__, getattr(e,'label',None), getattr(e,'card_id',None), getattr(getattr(e,'zone',None),'value',None)) for e in ev]
for first in ("8d@296,109 7d@345,109 Kd@392,109 Qp@168,225 Jp@195,225 5p@104,219~ 3p@118,219~", "8d@296,109 7d@345,109 Qp@280,225 Jp@300,225 5p@104,219~ 3p@118,219~", "8d@296,109 7d@345,109 Kd@392,109 Jp@195,225 4p@263,225 6p@283,225 5p@104,219~ 3p@118,219~"):
  for dx, dy in ((4, 6), (3, 5), (0, 6)):
    table = Felt()
    x = int(re.search(r"Jp@(\d+)", first)[1]) + dx; y = 225 - dy
    table.show(first, pictures=15)
    table.show(f"2p@{x - 15},{y}~ Jp@{x},{y}~ 3p@{x + 14},{y}~ 8d@296,109 9p@{x + 97},225 Kp@{x + 147},225", pictures=15)
    print(dx, dy, rounds(table.events), sorted((c.label, c.zone.value) for c in table.tracker._cards()))
