"""The game of start_page.py SEED --seats N without a start page: events with their times, what was dealt and when; at times T pictures.
python play.py SEED SEATS FPS [OUT.png T...]"""
import sys
from collections import Counter
import numpy as np, cv2
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, CardRetracted, CardSeen, LABEL_TO_VALUE, NewRound, Rect, Rules
from blackjack_coach.vision import TableWatcher
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
seed, seats, fps = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
W, H = 1104, 588
def scene(): return mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=1, decision_delay=1.0)
s = scene(); line = s.timeline
w = TableWatcher(Calibration(Rect(0, 0, W, H), line.dealer_zone, line.player_zone), VisionConfig())
cv2.setNumThreads(1)
t, known, seen = 0.0, {}, Counter()
pics = [float(x) for x in sys.argv[5:]]
out = []
while line.finished_at is None or t <= line.finished_at:
    line.advance(t)
    for c in s.cards_at(t):
        key = id(c.card) if hasattr(c, "card") else (c.label, c.zone)
    frame = s.frame(t).copy()
    for e in w.process(frame, t):
        print(f"{t:6.2f}", type(e).__name__, getattr(e, "label", ""), getattr(e, "zone", ""), getattr(e, "box", ""))
    if pics and t >= pics[0]:
        out.append(frame); pics.pop(0)
        print("   at", round(t, 2), [(c.label, tuple(round(v) for v in c.face), c.resting) for c in s.cards_at(t)])
    t += 1 / fps
if out: cv2.imwrite(sys.argv[4], np.vstack(out))
