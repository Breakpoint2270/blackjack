import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
for first in ("8d@296,109 7d@345,109 Qp@168,225 Jp@195,225 5o@104,219 3o@118,219", "8d@296,109 7d@345,109 Kd@392,109 Qp@168,225 Jp@195,225"):
  for label in ("J", "4"):
   for dy in (0, 3, 5, 6, 7):
    row = []
    for dx in range(-9, 16, 2):
        table = Felt()
        table.show(first.replace("J", label), pictures=15)
        y = 225 - dy; x = 195 + dx
        table.show(f"2o@{x - 15},{y}~ {label}o@{x},{y}~ 3o@{x + 14},{y}~ 8d@296,109 9p@296,225 Kp@346,225", pictures=15)
        now = sorted((c.label, c.zone.value) for c in table.tracker._cards())
        want = sorted([("2", "other"), (label, "other"), ("3", "other"), ("8", "dealer"), ("9", "player"), ("K", "player")])
        row.append("." if now == want else "o" if rounds(table.events) == 0 else "x")
    print(label, dy, "".join(row))
