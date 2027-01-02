"""After a change of colours: how much of the print is there, to the letter and faintly, and how much has its colour?
python shares.py trainer|random SEED ..."""
import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
import cv2, numpy as np
import theme
from blackjack_coach.interfaces import Rect
from blackjack_coach.vision import memory as M
from blackjack_coach.vision.memory import TableMemory
from blackjack_coach.vision.mock.looks import random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene
what = sys.argv[1]
W, H = 1104, 588
def hue(k):
    def change(f):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + k // 2) % 180
        g = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(float)
        a, b = (cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(float) for x in (f, g))
        return np.clip(g * ((a + 1) / (b + 1))[:, :, None], 0, 255).round().astype(np.uint8)
    change.of_the_picture = True
    return change
def whole(k):
    def change(f):
        return np.round(f * k).astype(np.uint8)
    change.of_the_picture = True
    return change
kinds = {"the same": None, **theme.KINDS, "hue +20": hue(20), "hue +60": hue(60), "hue -60": hue(-60), "hue +120": hue(120), "all at 0.5": whole(0.5), "all at 0.75": whole(0.75)}
for seed in [int(a) for a in sys.argv[2:]]:
    def look():
        return themed_look("trainer", seed=seed, seats=0) if what == "trainer" else random_look(seed, seats=0)
    f = mock_scene(seed, look=look(), seats=0, size=(W, H)).frame(0.0).copy()
    m = TableMemory(); m.in_place(f); m.remember(f, 0.0)
    k = m._print
    for name, change in kinds.items():
        if change is None: g = f
        elif getattr(change, "of_the_picture", False): g = change(f)
        else: g = mock_scene(seed, look=change(look()), seats=0, size=(W, H)).frame(0.0).copy()
        out = []
        for cover in (0, 0.5, 0.8):
            h = g.copy()
            if cover:
                rng = np.random.default_rng(1)
                h[:, : round(cover * W)] = (250, 250, 250)
                for y in range(8, H, 22):
                    cv2.putText(h, "some words in a window that lies over it", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
                h[:, round(cover * W):] = g[:, round(cover * W):]
            hidden = np.zeros((H, W), bool); grey = M._grey(h)
            plain = k.details.compare(grey, hidden); faint = k.details.compare(grey, hidden, faint=True)
            out.append(f"{plain.share:.2f} {plain.parts[0]:2}/{plain.parts[1]:2} | {faint.share:.2f} {faint.parts[0]:2}/{faint.parts[1]:2} | {k.coloured(h, hidden):.2f}")
        print(f"{what} {seed} {name:16} " + "  ||  ".join(out))
