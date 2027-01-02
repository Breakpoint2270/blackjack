"""Of the print that is seen, how much lies in squares with another colour? After a change of colours, and with a window over the table."""
import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts"); sys.path.insert(0, "/tmp/work/v15/felt")
import cv2, numpy as np
import theme
from blackjack_coach.vision import memory as M
from blackjack_coach.vision.memory import TableMemory
from blackjack_coach.vision.mock.looks import random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene
sys.argv = ["x", "trainer"]
import shares as S
def ratio(k, g):
    vis = np.ones(g.shape[:2], bool); grey = M._grey(g); size = g.shape[1::-1]
    _, both, strange = M._compare(k, g, vis)
    a, b = (np.count_nonzero(k.details.compare(grey, cv2.resize((~sq).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0, faint=True).same) for sq in (both, strange))
    return np.count_nonzero(strange) / max(1, np.count_nonzero(both)), k.details.compare(grey, ~vis, faint=True).share, b / max(1, a)
def letter(width, height, paper=240):
    window = np.full((height, width, 3), paper, np.uint8)
    for y in range(24, height, 24):
        cv2.putText(window, "Please find the minutes attached. " * 4, (12, y), 0, 0.5, (30, 30, 30), 1)
    return window
if __name__ == "__main__":
    W, H = S.W, S.H
    for what, seeds in (("trainer", (5,)), ("random", range(5, 25))):
        for seed in seeds:
            look = (lambda: themed_look("trainer", seed=seed, seats=0)) if what == "trainer" else (lambda: random_look(seed, seats=0))
            f = mock_scene(seed, look=look(), seats=0, size=(W, H)).frame(0.0).copy()
            m = TableMemory(); m.in_place(f); m.remember(f, 0.0); k = m._print
            if not k.enough: print(what, seed, "too little print"); continue
            out = []
            for name, change in S.kinds.items():
                if change is None: continue
                g = change(f) if getattr(change, "of_the_picture", False) else mock_scene(seed, look=change(look()), seats=0, size=(W, H)).frame(0.0).copy()
                s, sh, r = ratio(k, g)
                out.append((round(r, 2), name, round(s, 2), round(sh, 2)))
            low = sorted(o for o in out if o[2] > 0.5)[:3]
            # windows over it
            worst = (0, None)
            for w, h in ((600, 400), (800, 500), (900, 560), (1000, 588), (1104, 400)):
                for x in range(-w + 200, W - 100, 90):
                    for y in (-100, 0, 60, 150):
                        g = f.copy(); win = letter(w, h)
                        l, t, rr, bb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                        g[t:bb, l:rr] = win[t - y : bb - y, l - x : rr - x]
                        s, sh, r = ratio(k, g)
                        if s > 0.5 and sh >= 0.45 and r > worst[0]: worst = (round(r, 3), (w, h, x, y, round(s, 2), round(sh, 2)))
            print(what, seed, "least after a change", low, "| most under a window", worst, flush=True)
