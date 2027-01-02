"""Shows the tracker exactly the pictures that the app took.   python again.py RECORD.json SEED SEATS [FROM TO]  (prints the readings in between)"""
import json, sys
import cv2
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.vision import TableWatcher
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
rows = json.load(open(sys.argv[1])); seed, seats = int(sys.argv[2]), int(sys.argv[3])
lo, hi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (1e9, 1e9)
W, H = 1104, 588; cv2.setNumThreads(1)
s = mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=2, decision_delay=1.0)
line = s.timeline
w = TableWatcher(Calibration(Rect(0, 0, W, H), line.dealer_zone, line.player_zone), VisionConfig())
n = 0
import time
for i, r in enumerate(rows):
    played = r[1]
    line.advance(played)
    a = time.perf_counter()
    events = w.process(s.frame(played).copy(), r[0], ())
    took = time.perf_counter() - a
    told = [(type(e).__name__, getattr(e, "label", ""), str(getattr(e, "zone", ""))) for e in events]
    n += sum(x[0] == "CardSeen" for x in told)
    if lo <= played <= hi:
        print(f"{played:6.3f} took {took:.3f}", told, [(c.label, tuple(round(v) for v in c.face), c.resting) for c in s.cards_at(played)][-3:])
print("counted", n)
