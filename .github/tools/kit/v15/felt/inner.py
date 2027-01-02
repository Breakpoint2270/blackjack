"""As outlines.py, but only squares whose neighbours all look different, too. python inner.py FIRST COUNT"""
import sys
MY_FIRST, MY_COUNT = int(sys.argv[1]), int(sys.argv[2])
sys.argv = ["x", "1000", "0"]
sys.path.insert(0, "/tmp/work/v15/felt")
from outlines import *
def inside(k, g):
    vis = np.ones((H, W), bool); grey = M._grey(g)
    _, both, strange = M._compare(k, g, vis)
    inner = strange & (cv2.erode((strange | ~both).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    hid = cv2.resize((~inner).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    c = k.details.compare(grey, hid, faint=True)
    return round(np.count_nonzero(strange) / max(1, np.count_nonzero(both)), 2), len(c.same), round(float(c.share), 2), round(outlines(k.details, grey, hid), 2)
for seed in range(MY_FIRST, MY_FIRST + MY_COUNT):
    look = (lambda: themed_look("trainer", seed=seed, seats=0)) if seed == 5 else (lambda: random_look(seed, seats=0))
    f = mock_scene(seed, look=look(), seats=0, size=(W, H)).frame(0.0).copy()
    m = TableMemory(); m.in_place(f); m.remember(f, 0.0); k = m._print
    if not k.enough: continue
    real, under = [], []
    for name, change in S.kinds.items():
        if change is None: continue
        g = change(f) if getattr(change, "of_the_picture", False) else mock_scene(seed, look=change(look()), seats=0, size=(W, H)).frame(0.0).copy()
        s, n, sh, out = inside(k, g)
        if s > 0.5: real.append((out, sh, n, name, s))
    rng = np.random.default_rng(seed)
    for n in range(150):
        w, h = int(rng.integers(600, 1300)), int(rng.integers(350, 700))
        x, y = int(rng.integers(-w + 400, W - 300)), int(rng.integers(-h + 300, H - 200))
        g = f.copy(); win = window(w, h, papers[n % 5], n // 5)
        l, t, rr, bb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        g[t:bb, l:rr] = win[t - y : bb - y, l - x : rr - x]
        s, num, sh, out = inside(k, g)
        if s >= 0.5: under.append((out, sh, num, s))
    real.sort(); under.sort(reverse=True)
    print(seed, "change", real[:3], "| windows", len(under), under[:2], flush=True)
