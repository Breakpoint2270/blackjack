import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
def say(events): return [type(e).__name__ + " " + str(getattr(e, "card_id", "")) + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) for e in events]
for others in ("", "5p@100,400~ 8p@120,400~"):
  for which, rest in (("7p@500,400", "6p@420,400 9d@500,100"), ("9d@500,100", "6p@420,400 7p@500,400")):
    for wide in (80, 60, 45, 30):
        for cut in (0, 6):
            table = Table()
            keep = [*(card(c) for c in rest.split()), *(card(c) for c in others.split())]
            table.look([*keep, card(which)], 15)
            c = card(which)
            covered = replace(c, box=Rect(c.box.x, c.box.y + 6 - cut, 14, 14), face=Rect(c.face.x, c.face.y + 10 - cut, wide, 102))
            a = table.look([*keep, covered], 15); b = table.look([*keep, c], 15)
            print(others or "alone", which, "wide", wide, "cut below" if cut else "cut above", say(a), say(b))
