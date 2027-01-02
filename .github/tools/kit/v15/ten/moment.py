"""A moment of evaluate. moment.py SEED SET T OUT.png"""
import sys, cv2
from blackjack_coach.vision import evaluate as ev
from blackjack_coach.vision import recogniser as rc
from blackjack_coach.vision.mock.play import mock_scene, random_moments
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision.recogniser import Recogniser
seed, n, at, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
special = dict(ev._SETS[n][2]); special.pop("large", None)
scene = mock_scene(seed, seats=seed % 4, **special)
reader = Recogniser(ev.calibration_of(scene), load_rank_model())
wr = rc._without_repeats
def spy(finds):
    result = wr(finds)
    spy.last = [(f.label, round(f.chance, 2), f.symbol.box, f.symbol.face) for f in finds], [(f.label, f.symbol.box) for f in finds if f not in result]
    return result
rc._without_repeats = spy
for t in random_moments(scene, 4, seed):
    frame = scene.frame(t)
    seen = reader.observe(frame, t)
    if abs(t - at) < 0.02:
        cv2.imwrite(out, frame)
        for c in scene.cards_at(t): print("true", c.label, c.suit, c.zone.name, tuple(round(v) for v in c.rank), round(c.clear, 2))
        for c in sorted(seen.cards, key=lambda c: c.box.x): print("read", c.label, round(c.confidence, 3), c.zone.name, c.box, "face", c.face)
        print("dropped", spy.last[1])
