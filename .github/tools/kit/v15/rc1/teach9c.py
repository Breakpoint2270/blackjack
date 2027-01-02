import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
import cv2; cv2.setNumThreads(1)
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.interfaces import Calibration, Rect, Rules, SurrenderRule
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.verify import moving_cards as mc
scene = mock_scene(71000, look=themed_look("trainer", seed=71000, seats=3), seats=3, rules=mc.Table(71000, mc.Kind("x"), 2, True).rules, size=(1512, 806), rounds=2, decision_delay=1.0)
line = scene.timeline
frames, t = {}, 0.0
while t <= 27.9:
    line.advance(t); frames[round(t, 1)] = scene.frame(t).copy(); t += 0.1
def nine(times):
    reader = Recogniser(Calibration(Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone), built_in())
    for s in times: reader.observe(frames[s], s)
    seen = reader.observe(frames[27.8], 27.8).cards
    return [(c.label, round(c.confidence, 2)) for c in seen if 495 < c.box.y < 515 and c.box.x < 420]

for start, step in ((0, 1.0), (12, 0.3)):
    times = [round(start + k * step, 1) for k in range(200) if start + k * step <= 27.6]
    for s in list(times):
        fewer = [x for x in times if x != s]
        got = nine(fewer)
        if got and got[0][0] == "Q":
            times = fewer
    print(start, step, times, nine(times), flush=True)
