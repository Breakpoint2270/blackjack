import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def his(text): c = card(text); return replace(c, box=Rect(c.box.x, c.box.y, c.box.w, 13))
first = "8d@296,109 7d@345,109 Kd@392,109 4p@141,225 Qp@168,225 Jp@195,225"
for label in ("J", "4"):
   for dy in (0, 3, 5, 6, 7):
    row = []
    for dx in range(-9, 16, 2):
        table = Felt()
        table.show(first.replace("J", label) if label == "J" else first.replace("4p", "6p").replace("J", label), pictures=15)
        y = 225 - dy; x = 195 + dx
        table.look([*(his(f"{r}o@{a},{y}~") for r, a in (("2", x - 15), (label, x), ("3", x + 14))), card("8d@296,109"), card("9p@296,225"), card("Kp@346,225")], 15)
        now = sorted((c.label, c.zone.value) for c in table.tracker._cards())
        want = sorted([("2", "other"), (label, "other"), ("3", "other"), ("8", "dealer"), ("9", "player"), ("K", "player")])
        row.append("." if now == want else "o" if rounds(table.events) == 0 else "x")
    print(label, dy, "".join(row))
