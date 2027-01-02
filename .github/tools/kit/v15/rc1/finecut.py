"""Like leftcut.py, in steps of a quarter pixel, at the trainer's table.   finecut.py RANKS TAUGHT"""
import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
import cv2; cv2.setNumThreads(1)
from collections import Counter
from tests.vision.felt import Felt
from blackjack_coach.vision.mock import looks
from blackjack_coach.vision.mock.game import Card
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.interfaces import Calibration, Rect
look = looks.themed_look("trainer", seed=1, seats=3)
def table():
    felt = Felt(900, 600); felt._style = look.card
    return felt
ranks, taught = sys.argv[1].split(","), sys.argv[2].split(",")
mine, other = 142, 110
reader = Recogniser(Calibration(Rect(0, 0, 900, 600), (0.3, 0.0, 0.7, 0.2), (0.0, 0.2, 1.0, 1.0)), built_in())
for turn in range(4):
    felt = table()
    for k, rank in enumerate(taught):
        felt.card(rank + "hscd"[(k + turn) % 4], 40.3 * turn + 105 * k + 5, 60, mine, shadow=0.2)
        felt.card(rank + "schd"[(k + turn) % 4], 40.3 * turn + 105 * k + 5, 330, other, shadow=0.2)
    reader.observe(felt.picture(), float(turn))
got, wrong = Counter(), []
for rank in ranks:
    for suit in "hs":
        place = table().art(mine).face(Card(rank, suit)).rank
        wide = table().art(other).width
        for part in (0, 0.25, 0.5, 0.75):
            for quarter in range(-16, 5):
                over = quarter / 4
                for up in (-13, -12.5):
                    left = 300 + part
                    felt = table()
                    felt.card(rank + suit, left, 200.3, mine, shadow=0.2)
                    felt.card("Ac", left + place.x() + over - wide, 200.3 + up, other, shadow=0.2)
                    near = [c for c in reader.observe(felt.picture(), 100.0).cards if abs(c.box.x - left - place.x()) < 23 and abs(c.box.y - 200 - place.y()) < 14]
                    kind = "right" if [c.label for c in near] == [rank] else "nothing" if not near else "wrong"
                    got[kind] += 1
                    if kind == "wrong": wrong.append((rank + suit, part, over, up, [(c.label, round(c.confidence, 2)) for c in near]))
print(dict(got), len(wrong), wrong[:12])
