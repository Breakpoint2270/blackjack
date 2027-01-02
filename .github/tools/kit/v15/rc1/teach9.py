"""Which pictures of the game must the reader have seen for the wrong name? (made-up game 71000)"""
import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
import cv2; cv2.setNumThreads(1)
from blackjack_coach.vision.mock.play import mock_scene
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock import game as g
from blackjack_coach.interfaces import Rules, Calibration, Rect
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser
print(mc.Table(71000, mc.Kind("x"), 2, True).rules)
for name, rules, kw in (("rules of the check", mc.Table(71000, mc.Kind("x"), 2, True).rules, dict(rounds=2, decision_delay=1.0)), ("rules of the tests", Rules(decks=6, double_after_split=True), dict(decision_delay=1.0))):
    for start, step in ((0.0, 0.5), (20.0, 0.5), (24.0, 0.5), (0.0, 2.0)):
        scene = mock_scene(71000, look=themed_look("trainer", seed=71000, seats=3), seats=3, rules=rules, size=(1512, 806), **kw)
        line = scene.timeline
        reader = Recogniser(Calibration(Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone), built_in())
        t = start
        while t <= 27.5:
            line.advance(t); reader.observe(scene.frame(t), t); t += step
        line.advance(27.8)
        seen = reader.observe(scene.frame(27.8), 27.8).cards
        print(name, start, step, [(c.label, c.box.x, round(c.confidence, 2)) for c in seen if 495 < c.box.y < 515], "| there", [(c.label, round(c.rank[0], 1), round(c.clear, 2)) for c in scene.cards_at(27.8) if c.label and 495 < c.rank[1] < 515])
