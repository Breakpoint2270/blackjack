"""A misread hit card, and then the next card: how many cards are counted, by what stays in sight, by how far the hand moves and by how long it was misread."""
import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
from collections import Counter
dealer = "9d@500,100"
for step in (20, 30):
  for zone in ("p",):
    for doubt in (3, 9, 30):
        row = []
        for gives in (0, 5, 10, step, 30):
            for sight in ("76", "6", "7", ""):
                table = Table()
                a, b, c = 300, 300 + step, 300 + 2 * step
                table.show(f"{dealer} 7p@{a},400 6p@{b},400", pictures=10)
                table.show(f"{dealer} 7p@{a},400 6p@{b},400 3p@{c},400", pictures=4)
                table.show(f"{dealer} 7p@{a},400 6p@{b},400 8p@{c},400", pictures=doubt)
                def left(k): return " ".join(f"{r}p@{x - k},400" for r, x in (("7", a), ("6", b)) if r in sight)
                ways = [gives // 2, gives] if gives > 5 else [gives]
                for n, k in enumerate(ways): table.show(f"{dealer} {left(k)} 8p@{c - k},400 Kp@{640 - 100 * n},{300 + 40 * n}")
                table.show(f"{dealer} {left(gives)} 8p@{c - gives},400 Kp@{c - gives + step},400", pictures=30)
                mine = [l for l, z in on_the_table(table.events) if z is Zone.PLAYER]
                row.append(f"{gives}/{sight or '-'}:{len(mine)}{'R' if rounds(table.events) else ''}")
        print(step, doubt, " ".join(r if r.endswith(":4") else "[" + r + "]" for r in row))
