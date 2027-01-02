"""A moment of a trainer game: what lies there, what is read at first sight. at.py SEED T OUT.png"""
import sys
import cv2
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision import recogniser as rc
from blackjack_coach.vision.corners import find_corners
from blackjack_coach.vision.symbols import darkness_image
from blackjack_coach.verify.moved_window import mock_scene, themed_look
from blackjack_coach.interfaces import Calibration, Rect, FACE_LABELS
from blackjack_coach.verify import moved_window as mw
seed, t, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
table = mw.Table(seed, "moved", 2, True, True)
scene = mock_scene(seed, seats=2, size=table.size, rules=table.rules, look=themed_look("trainer", seed=seed, seats=2), rounds=2, animated=True, decision_delay=2.5, times=1.0)
now = 0.0
while now < t - 0.01:
    now += 0.1
    scene.timeline.advance(now)
frame = scene.frame(now).copy()
cv2.imwrite(out, frame)
line = scene.timeline
r = rc.Recogniser(Calibration(Rect(0, 0, *table.size), line.dealer_zone, line.player_zone), load_rank_model())
for n in range(2): seen = r.observe(frame, n / 15)
for c in scene.cards_at(now): print("true", c.label, c.suit, c.zone.name, tuple(round(v) for v in c.rank), round(c.clear, 2))
for c in seen.cards: print("read", c.label, round(c.confidence, 3), c.zone.name, c.box)
dark = darkness_image(frame)
for c in find_corners(frame, dark):
    ch = r._read(dark, [(c.box, c.paper)])[1][0]
    print("corner", c.box, "face", c.face, c.sure, FACE_LABELS[int(ch.argmax())], round(float(ch.max()), 3))
