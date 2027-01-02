"""How often a partly covered rank is read at the first look. base.py trainer|random FIRST COUNT [SHARES...]"""
import random, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
import cv2
sys.path.insert(0, "/tmp/work/v15/ten")
from draw import Drawer, RANKS
from blackjack_coach.vision import load_rank_model
from blackjack_coach.vision.recogniser import Recogniser
from blackjack_coach.interfaces import Calibration, Rect

def one(args):
    kind, seed, shares = args
    cv2.setNumThreads(1)
    d = Drawer(seed, trainer=kind == "trainer")
    rng = random.Random(seed)
    model = load_rank_model()
    out = []
    for share in shares:
        ranks = RANKS + ["10", "10", "10"]
        rng.shuffle(ranks)
        for part in range(0, len(ranks), 4):
            pairs = [(a, rng.choice(d.suits), rng.choice(RANKS), rng.choice(d.suits)) for a in ranks[part:part + 4]]
            pic, boxes = d.covered(pairs, share)
            h, w = pic.shape[:2]
            r = Recogniser(Calibration(Rect(0, 0, w, h), (0.3, 0.02, 0.7, 0.2), (0.3, 0.8, 0.7, 0.98)), model)
            for n in range(2):
                seen = r.observe(pic, n / 15)
            used = set()
            for label, x, y, rw, rh in boxes:
                near = [k for k, s in enumerate(seen.cards) if k not in used and abs(s.box.x - x) < 0.3 * rh and abs(s.box.y + s.box.h / 2 - y - rh / 2) < 0.5 * rh]
                best = min(near, key=lambda k: abs(seen.cards[k].box.x - x), default=None)
                what, sure = "-", 0.0
                if best is not None:
                    used.add(best)
                    what, sure = seen.cards[best].label, seen.cards[best].confidence
                out.append((share if label is boxes else None, label, what, sure, seed))
            n = len(out) - len(boxes)
            for k in range(len(boxes)):
                _, label, what, sure, s = out[n + k]
                out[n + k] = (share if k % 2 == 0 else 1.0, label, what, sure, s)
            for k, s in enumerate(seen.cards):
                if k not in used:
                    out.append((share, "none", s.label, s.confidence, seed))
    return out

def run(kind, first, count, shares):
    with Pool(4) as pool:
        return [x for part in pool.imap_unordered(one, [(kind, first + n, shares) for n in range(count)]) for x in part]

def show(found):
    shares = sorted({x[0] for x in found})
    print("     " + "".join(f"{s:>14}" for s in shares), "   (right / wrong at 0.5 or more / seen, %)")
    for label in [*RANKS, "none"]:
        row = ""
        for s in shares:
            those = [x for x in found if x[0] == s and x[1] == label]
            if label == "none":
                row += f"{len([x for x in those if x[3] >= 0.5]):>14}"
            elif those:
                right = 100 * sum(x[2] == label and x[3] >= 0.5 for x in those) / len(those)
                wrong = 100 * sum(x[2] not in (label, "-") and x[3] >= 0.5 for x in those) / len(those)
                row += f"{right:>7.0f}/{wrong:<2.0f}{len(those):>4}"
        print(f"{label:>5}{row}")

if __name__ == "__main__":
    shares = [float(x) for x in sys.argv[4:]] or [0.55, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    show(run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), shares))
