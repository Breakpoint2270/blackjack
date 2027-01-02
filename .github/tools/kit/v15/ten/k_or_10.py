"""K or 10? Plain reading and reading as a completed 10 of both, at many shares. k_or_10.py trainer|random FIRST COUNT"""
import random, sys
from multiprocessing import Pool
import cv2, numpy as np
sys.path.insert(0, "/tmp/work/v15/ten")
from draw import Drawer, RANKS
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision import recogniser as rc
from blackjack_coach.vision.corners import find_corners
from blackjack_coach.vision.symbols import darkness_image
from blackjack_coach.vision.tens import made_whole
from blackjack_coach.interfaces import Calibration, Rect, FACE_LABELS
TEN = FACE_LABELS.index("10")
SHARES = [0.65, 0.7, 0.75, 0.78, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92]
def one(args):
    kind, seed = args
    cv2.setNumThreads(1)
    d = Drawer(seed, trainer=kind == "trainer")
    rng = random.Random(seed)
    out = []
    model = load_rank_model()
    for share in SHARES:
        pairs = [(a, rng.choice(d.suits), rng.choice(RANKS), rng.choice(d.suits)) for a in ("K", "10", "K", "10")]
        pic, boxes = d.covered(pairs, share)
        dark = darkness_image(pic)
        h, w = pic.shape[:2]
        r = rc.Recogniser(Calibration(Rect(0, 0, w, h), (0.3, 0.02, 0.7, 0.2), (0.3, 0.8, 0.7, 0.98)), model)
        found = find_corners(pic, dark)
        for n, (label, x, y, rw, rh) in enumerate(boxes):
            if n % 2: continue
            near = [c for c in found if abs(c.box.x - x) < 0.15 * rh + 1 and abs(c.box.y - y) < 0.15 * rh + 1 and abs(c.box.h - rh) < 0.2 * rh + 2 and c.sure]
            plain, as_ten = [], 0.0
            for c in near:
                ch = r._read(dark, [(c.box, c.paper)])[1][0]
                plain.append((round(float(ch.max()), 2), FACE_LABELS[int(ch.argmax())]))
                for edge in {s.face.x for s in found if rc._cuts_off(s, c)}:
                    picture, places = made_whole(dark, c.box, edge, c.paper)
                    if places:
                        as_ten = max(as_ten, float(r._read(picture, [(p, c.paper) for p in places])[1][:, TEN].max()))
            best = max(plain, default=(0.0, "-"))
            out.append((share, label, best[1], best[0], round(as_ten, 3), seed))
    return out
if __name__ == "__main__":
    with Pool(4) as pool:
        found = [x for part in pool.imap_unordered(one, [(sys.argv[1], int(sys.argv[2]) + n) for n in range(int(sys.argv[3]))]) for x in part]
    for true in ("K", "10"):
        print("true", true, " (plain reading, as a ten) ")
        for share in SHARES:
            those = sorted((x[3], x[2], x[4]) for x in found if x[0] == share and x[1] == true)
            print(f"{share:5}", " ".join(f"{b}{a:.2f}/{c:.2f}" for a, b, c in those)[:330])
