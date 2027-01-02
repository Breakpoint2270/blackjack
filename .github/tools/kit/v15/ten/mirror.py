"""Do mirrored completions tell a covered 10 from the other ranks? mirror.py trainer|random FIRST COUNT [SHARES...]"""
import random, sys
from collections import defaultdict
from multiprocessing import Pool
import cv2, numpy as np
sys.path.insert(0, "/tmp/work/v15/ten")
from draw import Drawer, RANKS
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.vision import recogniser as rc
from blackjack_coach.vision.corners import find_corners
from blackjack_coach.vision.symbols import darkness_image, thin_places
from blackjack_coach.vision.patches import cut_patches
from blackjack_coach.interfaces import Calibration, Rect

TEN = 9
def completed(dark, box, paper):
    """For each place of the middle of the 0: the picture with what the next card hides."""
    x, y, w, h = box.x, box.y, box.w, box.h
    part = dark[y:y + h, x:x + w].astype(np.float32)
    out = []
    ink = paper - np.minimum(part, paper)
    cuts = thin_places(ink, max(2, round(0.12 * h)), 3)
    for cut in cuts:
        for twice in range(2 * w - 1, 2 * cut + round(0.25 * h), -1):   # the middle is at twice / 2, in columns
            right = twice - cut          # column behind the completed 0
            if right > 1.45 * h or right <= w: continue
            whole = np.full((h + 4, right + 4), paper, np.float32)
            whole[2:-2, 2:2 + w] = part
            for c in range(w - 1, right):
                source = twice - 1 - c
                if 0 <= source < w:
                    whole[2:-2, 2 + c] = part[:, source]
            out.append((cut, twice / 2, whole))
    return out

def one(args):
    kind, seed, shares = args
    cv2.setNumThreads(1)
    d = Drawer(seed, trainer=kind == "trainer")
    rng = random.Random(seed)
    model = load_rank_model()
    labels = tuple(model.labels)
    ten = labels.index("10")
    out = []
    for share in shares:
        ranks = RANKS + ["10", "10", "10"]
        rng.shuffle(ranks)
        for part in range(0, len(ranks), 4):
            pairs = [(a, rng.choice(d.suits), rng.choice(RANKS), rng.choice(d.suits)) for a in ranks[part:part + 4]]
            pic, boxes = d.covered(pairs, share)
            dark = darkness_image(pic)
            found = find_corners(pic, dark)
            h, w = pic.shape[:2]
            r = Recogniser(Calibration(Rect(0, 0, w, h), (0.3, 0.02, 0.7, 0.2), (0.3, 0.8, 0.7, 0.98)), model)
            for n, (label, x, y, rw, rh) in enumerate(boxes):
                if n % 2: continue
                near = [c for c in found if abs(c.box.x - x) < 0.15 * rh + 1 and abs(c.box.y - y) < 0.15 * rh + 1 and abs(c.box.h - rh) < 0.2 * rh + 2]
                if not near:
                    out.append((share, label, "no corner", 0.0, 0.0, seed)); continue
                plain = max(float(r._read(dark, [(c.box, c.paper)])[1].max()) for c in near)
                best = 0.0
                for c in near:
                    if c.box.right < x + share * rw - 2.5: continue     # not cut by the card
                    tries = completed(dark, c.box, c.paper)
                    if not tries: continue
                    patches = np.concatenate([cut_patches(t.astype(np.uint8), [(Rect(2, 2, t.shape[1] - 4, t.shape[0] - 4), c.paper)]) for _, _, t in tries])
                    best = max(best, float(model.predict_proba(patches)[:, ten].max()))
                out.append((share, label, "", plain, best, seed))
    return out

if __name__ == "__main__":
    kind, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    shares = [float(x) for x in sys.argv[4:]] or [0.55, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    with Pool(4) as pool:
        found = [x for part in pool.imap_unordered(one, [(kind, first + n, shares) for n in range(count)]) for x in part]
    print("share of those that are not read plainly (< 0.5) for which a completed picture is a 10 with 0.5 / 0.9 / 0.98")
    print("     " + "".join(f"{s:>19}" for s in shares))
    for label in RANKS:
        row = ""
        for s in shares:
            those = [x for x in found if x[0] == s and x[1] == label]
            dark_ones = [x for x in those if x[3] < 0.5 and x[2] == ""]
            if those:
                row += f"{sum(x[2] != '' for x in those):>4}" + "".join(f"{sum(x[4] >= limit for x in dark_ones):>4}" for limit in (0.5, 0.9, 0.98)) + f"{len(dark_ones):>4}"[-3:]
        print(f"{label:>5}{row}")
