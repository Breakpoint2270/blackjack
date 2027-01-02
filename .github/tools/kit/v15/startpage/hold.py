"""What holds a reading back.  python hold.py RECORD.json SEED SEATS FROM TO LABEL"""
import json, sys
import cv2
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.vision import TableWatcher
from blackjack_coach.vision.tracker import Tracker
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
rows = json.load(open(sys.argv[1])); seed, seats = int(sys.argv[2]), int(sys.argv[3]); lo, hi = map(float, sys.argv[4:6]); want = sys.argv[6]
W, H = 1104, 588; cv2.setNumThreads(1)
s = mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=2, decision_delay=1.0)
line = s.timeline
w = TableWatcher(Calibration(Rect(0, 0, W, H), line.dealer_zone, line.player_zone), VisionConfig())
on = False
def spy(name, show):
    old = getattr(Tracker, name)
    def new(self, *a, **k):
        out = old(self, *a, **k)
        if on: show(self, a, out)
        return out
    setattr(Tracker, name, new)
R = lambda r: f"{r.latest.label}@{r.latest.box.x},{r.latest.box.y}"
C = lambda c: f"{c.label}#{c.id}@{c.box.x},{c.box.y}{'(hidden %d)' % c.hidden if c.hidden else ''}"
spy("_lone_moves", lambda s, a, o: print("     lone moves", {C(c): R(r) for c, r in o[0].items()}, "unclear", [R(r) for r in o[1]]))
spy("_take_back_the_unarrived", lambda s, a, o: print("     ready", [R(r) for r in a[0]], "unarrived: waiting", [R(r) for r in o[1]]))
spy("_is_leaving", lambda s, a, o: print("     is leaving", R(a[0]), o))
spy("_carried_along", lambda s, a, o: print("     carried along ->", [R(r) for r in o]))
spy("_note_vanished", lambda s, a, o: print("     readings", [(R(r), r.pictures, "missed", r.missed, "flown", r.flown, "since", round(r.since, 2), "appeared", round(r.appeared, 2), "ready", s._is_ready(r)) for r in s._readings]))
for r in rows:
    played = r[1]; line.advance(played); frame = s.frame(played).copy()
    on = lo <= played <= hi
    if on: print(f"== {played:.3f} (t={r[0]:.3f})")
    events = w.process(frame, r[0], ())
    if on:
        print("     events", [(type(e).__name__, getattr(e, "label", "")) for e in events])
        print("     hands", [(h.zone.value, [C(c) for c in h.cards]) for h in w._tracker._hands if any(c.label in (want, "A") for c in h.cards)])
