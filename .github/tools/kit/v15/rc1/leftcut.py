"""Another card lies on the left margin of a card, up to its rank or a little over it. Is the rank read rightly?
leftcut.py LOOKS PROCESSES       (the first look is the trainer's, the others are random ones; TREE says which code)"""
import os, sys
sys.path.insert(0, os.environ["TREE"]); sys.path.insert(0, os.environ["TREE"] + "/src")
from collections import Counter
from multiprocessing import get_context
RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
def one(seed):
    import cv2; cv2.setNumThreads(1)
    import random
    import numpy as np
    from tests.vision.felt import Felt
    from blackjack_coach.vision.mock import looks
    from blackjack_coach.vision.mock.game import Card
    from blackjack_coach.vision.ranks import built_in
    from blackjack_coach.vision.recogniser import Recogniser
    from blackjack_coach.interfaces import Calibration, Rect
    from blackjack_coach.vision.corners import Corner
    rng = random.Random(seed)
    look = looks.themed_look("trainer", seed=1, seats=3) if seed == 0 else looks.random_look(seed)
    def table():
        felt = Felt(900, 600)
        felt._style = look.card
        return felt
    mine, other = (142, 110) if seed == 0 else (142, rng.choice((142, 110)))
    reader = Recogniser(Calibration(Rect(0, 0, 900, 600), (0.3, 0.0, 0.7, 0.2), (0.0, 0.2, 1.0, 1.0)), built_in())
    for start in (0, 3, 6, 9):  # the reader has seen cards of both sizes
        felt = table()
        if os.environ.get("TAUGHT"):  # only these ranks have been seen so far
            for k, rank in enumerate(os.environ["TAUGHT"].split(",")):
                felt.card(rank + "hscd"[(k + start) % 4], 40 + 105 * k, 60, mine, shadow=0.2)
                felt.card(rank + "schd"[(k + start) % 4], 40 + 105 * k, 330, other, shadow=0.2)
            reader.observe(felt.picture(), float(start))
            continue
        for k in range(5):
            felt.card(RANKS[(start + k) % 13] + "hscd"[k % 4], 40 + 160 * k, 60, mine, shadow=0.2)
            felt.card(RANKS[(start + 2 * k) % 13] + "schd"[k % 4], 40 + 160 * k, 330, other, shadow=0.2)
        reader.observe(felt.picture(), float(start))
    got = Counter(); wrong = []
    for rank in RANKS:
        for suit in "hs":
            art = table().art(mine)
            face = art.face(Card(rank, suit))
            rx, ry, rw, rh = face.rank.x(), face.rank.y(), face.rank.width(), face.rank.height()
            for over in range(-5, 8):
                for up in (-13, 20):
                    felt = table()
                    left = 300
                    wide = felt.art(other).width
                    felt.card(rank + suit, left, 200, mine, shadow=0.2)
                    felt.card("4c", round(left + rx + over - wide), 200 + up, other, shadow=0.2)
                    frame = felt.picture()
                    near = [c for c in reader.observe(frame, 100.0).cards if abs(c.box.x - (left + rx)) < 0.5 * rh and abs(c.box.y - (200 + ry)) < 0.3 * rh]
                    kind = "right" if [c.label for c in near] == [rank] else "nothing" if not near else "wrong"
                    got[kind, over] += 1
                    if kind == "wrong":
                        wrong.append((rank + suit, over, up, [(c.label, round(c.confidence, 2)) for c in near]))
    return seed, got, wrong
if __name__ == "__main__":
    count, procs = int(sys.argv[1]), int(sys.argv[2])
    total = Counter()
    with get_context("spawn").Pool(procs) as pool:
        for seed, got, wrong in pool.imap(one, range(count)):
            total += got
            sure = [w for w in wrong if max(c for _, c in w[3]) >= 0.9]
            print(seed, "wrong", wrong[:6]) if os.environ.get("ALL") else None
            print(seed, {k: sum(v for (kind, _), v in got.items() if kind == k) for k in ("right", "nothing", "wrong")}, "sure and wrong", len(sure), sure[:4], flush=True)
    for over in range(-5, 8):
        print("over", over, {k: total[k, over] for k in ("right", "nothing", "wrong")})
