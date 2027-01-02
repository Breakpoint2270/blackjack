"""How long does one picture take at the trainer's table in its real size?   python speed2.py SEED SEATS WIDTH [ROUNDS]"""
import sys, time
import cv2, numpy as np
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.vision import TableWatcher
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
import blackjack_coach
seed, seats, W = (int(a) for a in sys.argv[1:4]); H = round(W * 806 / 1512); cv2.setNumThreads(1)
s = mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=1, decision_delay=1.0)
line = s.timeline
w = TableWatcher(Calibration(Rect(0, 0, W, H), line.dealer_zone, line.player_zone), VisionConfig())
t, still, moving, last = 0.0, [], [], None
while line.finished_at is None or t <= line.finished_at:
    line.advance(t); frame = s.frame(t).copy()
    a = time.perf_counter(); w.process(frame, t, ()); b = time.perf_counter() - a
    same = last is not None and np.array_equal(last, frame); last = frame
    (still if same else moving).append(b * 1000); t += 1 / 15
m = np.array(moving)
print(blackjack_coach.__version__, f"seats {seats} {W}x{H}: {len(still)} pictures where nothing moved {np.median(still):.0f} ms; {len(m)} others: median {np.median(m):.0f} ms, 90 % {np.quantile(m, .9):.0f}, longest {m.max():.0f}")
