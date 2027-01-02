import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_tracker import *
# A card of mine that is cut short by something at first (height 14 instead of 20), and then free
for others in ("", "5p@100,400~ 8p@120,400~"):
    for cut in (13, 14, 15, 16):
        for first in ("lower part covered", "upper part covered"):
            table = Table()
            rest = [card("9d@500,100"), card("6p@420,400"), *(card(c) for c in others.split())]
            table.look(rest, 15)
            whole = card("7p@500,400")
            low = replace(whole, box=Rect(whole.box.x, whole.box.y + (20 - cut if first.startswith("upper") else 0), whole.box.w, cut))
            table.look([*rest, low], 15); a = [(e.label, e.zone.value) for e in table.events if isinstance(e, CardSeen)][len(rest):]
            n = len(table.events)
            table.look([*rest, whole], 30)
            print(others or "alone", cut, first, "|", a, "| then", [type(e).__name__ + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) for e in table.events[n:]])
