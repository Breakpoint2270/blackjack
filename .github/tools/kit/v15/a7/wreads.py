"""What was read in each picture of a window game. wreads.py SEED MISHAP ROUNDS ANIMATED TRAINERS FROM TO"""
import sys
from blackjack_coach.verify import moved_window as mw
from blackjack_coach.vision import tracker as tr
seed, mishap, rounds, animated, trainers, since, until = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5] == "1", float(sys.argv[6]), float(sys.argv[7])
now = [0.0]
go_on = mw._Game._go_on
def going(self, t):
    now[0] = t
    if t > until: raise SystemExit
    go_on(self, t)
    if t >= since:
        print(f"{t:6.2f} TRUE", " ".join(f"{c.label}{c.zone.name[0].lower()}{'' if c.resting else '~'}{'' if c.flat else '/'}@{round(c.rank[0])},{round(c.rank[1])}{'' if c.clear > 0.99 else f':{c.clear:.2f}'}" for c in self._scene.cards_at(self._played)), "at", self.desktop.at)
mw._Game._go_on = going
update = tr.Tracker.update
def told(self, seen, *a, **k):
    events = update(self, seen, *a, **k)
    if now[0] >= since:
        print(f"{seen.t:6.2f} READ", " ".join(f"{c.label}{c.zone.name[0].lower()}@{c.box.x},{c.box.y}:{c.confidence:.2f}" for c in seen.cards), "=>", " ".join(type(e).__name__ + getattr(e, "label", "") for e in events))
        print("         readings", [(r.latest.label, r.latest.box.x, r.latest.box.y, r.pictures, r.missed, round(r.since, 2)) for r in self._readings])
    return events
tr.Tracker.update = told
mw.play(mw.Table(seed, mishap, rounds, animated, trainers))
