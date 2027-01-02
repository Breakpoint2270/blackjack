"""A card of mine or of the dealer that lies beside its box, and something covers a part of its rank, or joins it. Before, now, and with a variant."""
import os, sys
sys.path.insert(0, os.environ["TREE"])
import blackjack_coach.vision.tracker as T
if "drop" in sys.argv:
    import inspect, textwrap
    src = inspect.getsource(T.Tracker._as_seated)
    assert "known is not None and known.in_my_box" in src
    src = textwrap.dedent(src.replace("known is not None and known.in_my_box", "known is not None"))
    exec(compile(src, "x", "exec"), T.__dict__); T.Tracker._as_seated = T.__dict__["_as_seated"]
from tests.vision.test_tracker import *
def say(events): return [type(e).__name__ + " " + str(getattr(e, "card_id", "")) + " " + str(getattr(e, "label", "")) + " " + str(getattr(getattr(e, "zone", ""), "value", "")) for e in events]
games = {
 "mine beside": ("6p@420,400 6p@500,400 9d@500,100 5p@100,400~ 8p@120,400~", "7o@900,400"),
 "dealers beside": ("6p@420,400 7p@440,400 9d@500,100 10d@600,100 5p@100,400~ 8p@120,400~", "4o@690,100"),
 "anothers beside": ("6p@420,400 7p@440,400 9d@500,100 5p@100,400~ 8p@120,400~", "4o@900,400~"),
}
same = 0
for name, (rest, which) in games.items():
    for reads in (which[0], "3" if which[0] != "3" else "K"):
        for what in ("upper", "lower", "joined"):
            for wide in (80, 45):
                table = Table(); keep = [card(c) for c in rest.split()]; c = card(which)
                first = table.look(keep, 15); first = table.look([*keep, c], 15)
                h = c.box.h
                box = {"upper": Rect(c.box.x, c.box.y, c.box.w, h - 7), "lower": Rect(c.box.x, c.box.y + 7, c.box.w, h - 7), "joined": Rect(c.box.x, c.box.y, c.box.w, round(1.7 * h))}[what]
                part = replace(c, label=reads, candidates=((reads, 0.98), ("Q", 0.02)), box=box, face=Rect(c.face.x, c.face.y, min(wide, c.face.w), c.face.h))
                a = table.look([*keep, part], 15); b = table.look([*keep, c], 15)
                right = sorted(l for l, _ in on_the_table(table.events)) == sorted(k.label for k in [*keep, c])
                if a or b or not right: print(name, "| reads", reads, "|", what, "| wide", wide, "| first", say(first), "| then", say(a), "|", say(b), "| right in the end" if right else "| WRONG in the end")
                else: same += 1
print("nothing happened", same)
