"""Windows over a table that leave as much of its print as possible while most of its squares look different."""
import sys
sys.path.insert(0, "/tmp/work/v15/felt")
from ratio import *
W, H = S.W, S.H
for what, seeds in (("trainer", (5,)), ("random", range(5, 25))):
    for seed in seeds:
        look = (lambda: themed_look("trainer", seed=seed, seats=0)) if what == "trainer" else (lambda: random_look(seed, seats=0))
        f = mock_scene(seed, look=look(), seats=0, size=(W, H)).frame(0.0).copy()
        m = TableMemory(); m.in_place(f); m.remember(f, 0.0); k = m._print
        if not k.enough: continue
        found = []
        vis = np.ones((H, W), bool)
        for w, h in ((700, 500), (800, 500), (900, 400), (900, 560), (1000, 588), (1104, 300), (1104, 400)):
            for x in range(-w + 300, W - 200, 60):
                for y in (-100, 0, 60, 150, 250):
                    g = f.copy(); win = letter(w, h)
                    l, t, rr, bb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                    g[t:bb, l:rr] = win[t - y : bb - y, l - x : rr - x]
                    _, both, strange = M._compare(k, g, vis)
                    s = np.count_nonzero(strange) / max(1, np.count_nonzero(both))
                    if s <= 0.5: continue
                    c = k.details.compare(M._grey(g), ~vis, faint=True)
                    found.append((round(float(c.share), 2), c.parts, round(float(s), 2), (w, h, x, y)))
        found.sort(reverse=True)
        print(what, seed, found[:2], flush=True)
