"""One practice table with the real reader: notes of the referee. Works with the 1.4 tree as well."""
import sys
import cv2, numpy as np
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import *
from blackjack_coach.vision.evaluate import calibration_of
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.referee import Referee
from blackjack_coach.vision.watcher import TableWatcher
import blackjack_coach
print(blackjack_coach.__file__)
seed, seats, rounds, animated, t0, t1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1", float(sys.argv[5]), float(sys.argv[6])
cv2.setNumThreads(1)
scene = mock_scene(seed, seats=seats, rules=Rules(), shoes=1, rounds=rounds, animated=animated)
line = scene.timeline
print("style", scene.look.table.badge, scene.look.table.badge_place, line._badge_style, calibration_of(scene))
watcher = TableWatcher(calibration_of(scene), VisionConfig(fps=15))
referee = Referee()
number, frame, last = 0, None, 0.0
while (line.finished_at is None or last <= line.finished_at + 2) and last < t1:
    t = number / 15
    line.advance(t)
    if frame is None or line.moved(last, t): frame = scene.frame(t)
    events = watcher.process(frame, t)
    cards, truth = scene.cards_at(t), list(line.truth(t))
    notes = len(referee._score.notes)
    referee.watch(t, truth, cards, events, watcher.places)
    if t >= t0:
        for x in truth: print(f"{t:7.2f} TRUTH", {k: v for k, v in x.data.items() if k not in ("shoe", "suit")})
        for e in events:
            if isinstance(e, CardSeen): print(f"{t:7.2f} seen {e.card_id} {e.label} {e.zone} {e.confidence:.2f}{' ?' if e.needs_confirmation else ''} joins {e.joins} at {watcher.places.get(e.card_id)}")
            else: print(f"{t:7.2f} {e}")
    for note in referee._score.notes[notes:]: print("        NOTE", note)
    if len(sys.argv) > 7 and t >= t0 and number % int(sys.argv[8]) == 0: cv2.imwrite(f"{sys.argv[7]}_{t:.1f}.png", frame)
    number, last = number + 1, t
print(referee.score().notes)
