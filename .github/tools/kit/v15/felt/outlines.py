"""In squares with another colour: how much of the print is there (faintly), and how much of its outlines, whichever side is brighter?
python outlines.py FIRST COUNT"""
import sys
FIRST, COUNT = int(sys.argv[1]), int(sys.argv[2])
sys.path.insert(0, "/tmp/work/v15/felt")
from ratio import *
W, H = S.W, S.H
def outlines(d, grey, hid):
    y, x = d.y, d.x
    ok = (y > 0) & (x > 0) & ~hid[y, x]
    y, x, up, left = y[ok], x[ok], d.up[ok], d.left[ok]
    now = grey[y, x].astype(int) - grey[y - up, x - left]
    then = (d.grey - d.beside)[ok]
    same = np.abs(now) >= 0.25 * np.abs(then)
    kinds = (left == 1, left == 0)
    return float(min((same[k].mean() for k in kinds if k.sum() >= 25), default=0.0))
def inside(k, g):
    vis = np.ones((H, W), bool); grey = M._grey(g)
    _, both, strange = M._compare(k, g, vis)
    hid = cv2.resize((~strange).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    c = k.details.compare(grey, hid, faint=True)
    return round(np.count_nonzero(strange) / max(1, np.count_nonzero(both)), 2), len(c.same), round(float(c.share), 2), round(outlines(k.details, grey, hid), 2)
papers = ((240, 240, 240), (20, 20, 20), (128, 128, 128), (60, 30, 120), (200, 220, 160))
def window(w, h, paper, n):
    win = np.full((h, w, 3), paper, np.uint8); ink = (30, 30, 30) if sum(paper) > 380 else (230, 230, 230)
    if n % 2:
        for y in range(24, h, 24): cv2.putText(win, "Please find the minutes attached. " * 4, (12, y), 0, 0.5, ink, 1)
    return win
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
            s, n, sh, out = inside(k, g)
            if s > 0.5: real.append((sh, out, n, name, s))
        rng = np.random.default_rng(seed)
        for n in range(130):
            w, h = int(rng.integers(600, 1300)), int(rng.integers(350, 700))
            x, y = int(rng.integers(-w + 400, W - 300)), int(rng.integers(-h + 300, H - 200))
            g = f.copy(); win = window(w, h, papers[n % 5], n // 5)
            l, t, rr, bb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            g[t:bb, l:rr] = win[t - y : bb - y, l - x : rr - x]
            s, num, sh, out = inside(k, g)
            if s > 0.6: under.append((s, sh, out, num))
        most = [max((u[i] for u in under if u[0] >= 0.7), default=0) for i in (1, 2)]
        print(what, seed, "change: least print", min(real)[:5], "least outlines", min((r[1], r[3]) for r in real), f"| windows {sum(u[0] >= 0.7 for u in under)}: most print", most[0], "outlines", most[1], flush=True)
