import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def say(events): return [type(e).__name__ + " " + str(getattr(e, "card_id", "")) + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) for e in events]
same = 0
for others in ("", "5p@100,400~ 8p@120,400~"):
  for which, rest in (("7p@500,400", "6p@420,400 9d@500,100"), ("9d@500,100", "6p@420,400 7p@500,400"), ("5p@100,400~", "6p@420,400 9d@500,100 8p@120,400~")):
    if which.startswith("5") and others: continue
    for wide in (80, 45):
        for top in (0, 6):
            for label in ("3", "K"):
                table = Table()
                keep = [*(card(c) for c in rest.split()), *(card(c) for c in others.split())]
                table.look([*keep, card(which)], 15)
                c = card(which); h = c.box.h
                covered = replace(c, label=label, candidates=((label, 0.98), ("Q", 0.02)), box=Rect(c.box.x, c.box.y + top, c.box.w, h - 7), face=Rect(c.face.x, c.face.y + top, min(wide, c.face.w), c.face.h - 10))
                a = table.look([*keep, covered], 15); b = table.look([*keep, c], 15)
                if a or b: print(others or "alone", which, "reads", label, "wide", wide, "top", top, say(a), say(b), "right in the end" if sorted(l for l, _ in on_the_table(table.events)) == sorted(k.label for k in [*keep, c]) else "WRONG in the end")
                else: same += 1
print("nothing happened", same)
