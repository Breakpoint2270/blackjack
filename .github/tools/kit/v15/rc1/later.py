"""Cards beside the boxes whose owner can only be told later."""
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
 "mine beside before the others": ["8p@500,400 8p@520,400 9d@500,100 3o@900,400", "8p@500,400 8p@520,400 9d@500,100 3o@900,400 5p@300,400~"],
 "mine beside, then a small one in it": ["8p@500,400 8p@520,400 9d@500,100 3o@900,400", "8p@500,400 8p@520,400 9d@500,100 3o@900,400 5p@300,400~ 6p@320,400~", "8p@500,400 8p@520,400 9d@500,100 3o@900,400 5p@300,400~ 6p@320,400~ 7o@920,400"],
 "dealers beside before the rest of his row": ["8p@500,400 8p@520,400 9d@500,100 3o@800,100", "8p@500,400 8p@520,400 9d@500,100 4d@600,100 3o@800,100", "8p@500,400 8p@520,400 9d@500,100 4d@600,100 5o@700,100 3o@800,100"],
 "dealers beside at the first look": ["3o@690,100 8p@500,400", "3o@690,100 8p@500,400 9d@500,100 8p@520,400", "3o@690,100 8p@500,400 9d@500,100 8p@520,400 10d@600,100"],
 "a hand of mine that leaves the box at the first look": ["8o@900,400 6o@920,400", "8o@900,400 6o@920,400 9d@500,100 5p@300,400~ 3p@500,400"],
}
for name, stages in games.items():
    table = Table()
    print(name); 
    for s in stages: print("    ", say(table.show(s, pictures=15)))
