"""Of the print in squares that have another colour now, how much is there? After a change of colours, and under windows. python inside.py FIRST COUNT"""
import sys
FIRST, COUNT = int(sys.argv[1]), int(sys.argv[2])
sys.path.insert(0, "/tmp/work/v15/felt")
from ratio import *
W, H = S.W, S.H
def inside(k, g):
    vis = np.ones((H, W), bool); grey = M._grey(g)
    _, both, strange = M._compare(k, g, vis)
    hid = cv2.resize((~strange).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    c = k.details.compare(grey, hid, faint=True)
    return np.count_nonzero(strange) / max(1, np.count_nonzero(both)), len(c.same), float(c.share), (float(c.same.mean()) if len(c.same) else 0.0)
for what, seeds in (("trainer", (5,) if FIRST == 5 else ()), ("random", range(FIRST, FIRST + COUNT))):
    for seed in seeds:
        look = (lambda: themed_look("trainer", seed=seed, seats=0)) if what == "trainer" else (lambda: random_look(seed, seats=0))
        f = mock_scene(seed, look=look(), seats=0, size=(W, H)).frame(0.0).copy()
        m = TableMemory(); m.in_place(f); m.remember(f, 0.0); k = m._print
        if not k.enough: continue
        real, under = [], []
        for name, change in S.kinds.items():
            if change is None: continue
            g = change(f) if getattr(change, "of_the_picture", False) else mock_scene(seed, look=change(look()), seats=0, size=(W, H)).frame(0.0).copy()
            s, n, sh, mean = inside(k, g)
            if s > 0.5: real.append((round(sh, 2), round(mean, 2), n, name, round(s, 2)))
        for paper in (240, 20):
          for w, h in ((700, 500), (900, 400), (900, 560), (1000, 588), (1104, 300), (1104, 400)):
            for x in range(-w + 300, W - 200, 90):
                for y in (-100, 0, 60, 150, 250):
                    g = f.copy(); win = letter(w, h) if paper == 240 else 255 - letter(w, h)
                    l, t, rr, bb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                    g[t:bb, l:rr] = win[t - y : bb - y, l - x : rr - x]
                    s, n, sh, mean = inside(k, g)
                    if s > 0.5: under.append((round(sh, 2), round(mean, 2), n, paper, (w, h, x, y), round(s, 2)))
        real.sort(); under.sort(reverse=True)
        print(what, seed, "change", real[:3], "| window", under[:2], flush=True)
