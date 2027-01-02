"""Why was that rank read at that corner?   explain.py FILE.pkl [NUMBER]"""
import os, sys, pickle
sys.path.insert(0, os.environ["TREE"] + "/src")
import cv2, numpy as np
cv2.setNumThreads(1)
from blackjack_coach.interfaces import FACE_LABELS, Rect, Calibration
from blackjack_coach.vision import familiar as fam
from blackjack_coach.vision.ranks import load_rank_model
from blackjack_coach.vision.recogniser import Recogniser
kept = pickle.load(open(sys.argv[1], "rb"))
t, frame, dark, x, y, size, known, state = kept[int(sys.argv[2]) if len(sys.argv) > 2 else 0]
f = fam.Familiar()
for k, v in state.items(): setattr(f, k, v)
r = Recogniser(Calibration(Rect(0, 0, frame.shape[1], frame.shape[0]), (0.3, 0.0, 0.7, 0.45), (0.0, 0.45, 1.0, 1.0)), load_rank_model())
read = lambda some: r._read(dark, some)
print("print", size, "paper", f._paper, "card", f._card, "known ranks", {k: [(p.left, p.top, p.wide, p.high) for p in v] for k, v in f._pictures.items()})
# once more, step by step
paper = float(np.quantile(dark[y : y + size.bottom, x : x + size.right], 0.95))
asked = []
for label, some in f._pictures.items():
    likeness, box = max((fam._find(dark, x, y, p) for p in some), key=lambda found: found[0])
    asked.append((label, likeness, box))
measured = f._measured(dark, x, y, paper)
asked += [(None, fam._UNSEEN, box) for box in measured]
contrasts = [p.contrast for some in f._pictures.values() for p in some]
pale = (1 - fam._CONTRAST * float(np.median(contrasts))) * paper
patches, chances = read([(box, paper) for _, _, box in asked])
for n, (label, likeness, box) in enumerate(asked):
    best = np.argsort(-chances[n])[:3]
    flags = dict(ink=fam._has_ink(dark, box, paper, pale), corner=fam._is_corner(dark, x, y, box, paper, fam._visible(x, box, known)), free=fam._stands_free(dark, x, box, paper))
    print(label, round(likeness, 3), (box.x - x, box.y - y, box.w, box.h), [(FACE_LABELS[k], round(float(chances[n, k]), 3)) for k in best], flags if label or chances[n].max() > 0.5 else "")
found = f._look_at(frame, dark, x, y, size, known, read)
print("found", found and (found.label, found.symbol.box, found.chance, found.score))
print("nines", [(p.left, p.top, p.wide, p.high) for p in f._pictures["9"]], "queens", [(p.left, p.top, p.wide, p.high) for p in f._pictures["Q"]])
import types
seen = []
def spy(some):
    got = read(some)
    seen.append((some, got[1]))
    return got
f._look_at(frame, dark, x, y, size, known, spy)
for some, chances in seen[1:]:
    for (box, p), c in zip(some, chances):
        if c.max() > 0.5:
            best = np.argsort(-c)[:2]
            print("moved", (box.x - x, box.y - y, box.w, box.h), [(FACE_LABELS[k], round(float(c[k]), 3)) for k in best], dict(corner=fam._is_corner(dark, x, y, box, p, fam._visible(x, box, known)), free=fam._stands_free(dark, x, box, p)))
