"""Plays a game of wander.py and prints what the tracker holds near a place.
spy.py SEED SEATS trainer|random ROUNDS FROM TO X0 X1 Y0 Y1"""
import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src"); sys.path.insert(0, "/tmp/work/v15/rc1")
from blackjack_coach.vision import tracker as tr
seed, seats, kind, rounds = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
lo, hi, x0, x1, y0, y1 = map(float, sys.argv[5:11])
old = tr.Tracker.update
def inside(b): return x0 <= b.x <= x1 and y0 <= b.y <= y1
doubts = {}
old_read = tr.Tracker._read
def _read(self, cards, t, *a, **k):
    got = old_read(self, cards, t, *a, **k)
    if lo <= t <= hi:
        for r in self._readings:
            if inside(r.latest.box):
                b = r.latest.box
                print(f"      reading {r.latest.label} best {self._best(r)[0]} {self._best(r)[1]:.2f} at {b.x},{b.y},{b.w},{b.h} {r.latest.zone.value} small={r.latest.small} pictures={r.pictures} lately={r.lately.n} flown={r.flown} start={r.start and (r.start.x, r.start.y)} missed={r.missed} since={r.since:.2f} appeared={r.appeared:.2f} followed={r.followed} leaving={r.leaving}")
    return got
tr.Tracker._read = _read
def update(self, seen, *a, **k):
    show = lo <= seen.t <= hi
    if show:
        print(f"{seen.t:6.2f} seen", [(c.label, c.box.x, c.box.y, c.box.w, c.box.h, c.zone.value, c.small, round(c.confidence, 2)) for c in seen.cards if inside(c.box)])
    events = old(self, seen, *a, **k)
    if show:
        for c in self._cards():
            if inside(c.box): print(f"      card {c.id} {c.label} {c.confidence:.2f} at {c.box.x},{c.box.y},{c.box.w},{c.box.h} {c.zone.value} small={c.latest.small} hidden={c.hidden} gone={c.gone} under={bool(c.under)} there_since={c.there_since:.2f} counted={c.counted_at:.2f}")
        print("      events", [(type(e).__name__, getattr(e, "card_id", ""), getattr(e, "label", "")) for e in events], flush=True)
    return events
tr.Tracker.update = update
import wander
print(wander.one((seed, seats, kind == "trainer", rounds))[:5])
