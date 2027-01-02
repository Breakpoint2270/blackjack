"""Plays start_page.py with the app's own threads and writes down when each picture was taken and what was made of it.
python record.py OUT.json KIND SEED OPTIONS"""
import json, sys
out, sys.argv = sys.argv[1], ["start_page.py", *sys.argv[2:]]
from blackjack_coach.vision import TableWatcher
import blackjack_coach.app.eyes as E
old = TableWatcher.process
rows = []
def process(self, picture, t, covered=()):
    events = old(self, picture, t, covered)
    rows.append((t, CAM[-1] if CAM else None, [(type(e).__name__, getattr(e, "label", ""), str(getattr(e, "zone", ""))) for e in events], id(self) % 100000, picture.shape, [tuple(map(int, (c.x, c.y, c.w, c.h))) for c in covered]))
    return events
TableWatcher.process = process
CAM = []
code = open("/tmp/work/review15/a/scripts/start_page.py").read()
code = code.replace("        played = max(0.0, t - page)\n", "        played = max(0.0, t - page)\n        CAM.append(played)\n", 1)
g = {"__name__": "__main__", "CAM": CAM}
exec(compile(code, "start_page.py", "exec"), g)
json.dump(rows, open(out, "w"))
