"""A detail counts only if the square around it has its colour, too.  python measure4.py OUT WHICH(0..3)"""
import sys, glob, pickle, json
mine, which = sys.argv[1], int(sys.argv[2])
sys.argv = ["x", "0", "0", "0", "/dev/null"]
sys.path.insert(0, "/tmp/work/v15/foreign")
from measure import *
C = "/tmp/work/v15/foreign/cache/"
bs = {int(p.split("/b")[-1][:-4]): pickle.load(open(p, "rb")) for p in sorted(glob.glob(C + "b*.pkl"))}
L = M._LEAST
def both(k, g, faint):
    """(share as now, share with colours, factor)"""
    hidden = np.zeros((H, W), bool); grey = M._grey(g); d = k.details
    c = d.compare(grey, hidden, faint=faint)
    ok = (d.y > 0) & (d.x > 0) & (d.y < H) & (d.x < W)
    y, x = d.y[ok], d.x[ok]
    rows, cols = k.plain.shape
    r, q = np.minimum(y * rows // H, rows - 1), np.minimum(x * cols // W, cols - 1)
    now, then = M._mean_colours(g)[r, q].astype(float), k.colours[r, q].astype(float)
    factor = 1.0
    if faint and c.same.any():
        factor = float(np.median(now[c.same].sum(axis=1) / np.maximum(1, then[c.same].sum(axis=1))))
    right = np.abs(now - then * factor).max(axis=1) <= M._SAME_COLOUR
    e = M._Compared(c.same & right, c.upright, c.part)
    kinds = (c.upright, ~c.upright)
    of_fitting = float(right[c.same].mean()) if c.same.any() else 0.0
    return round(c.share, 3), round(e.share, 3), round(factor, 2), round(of_fitting, 2)
with open(mine, "a") as o:
    for p in sorted(glob.glob(C + "a*.pkl"))[which::4]:
        a = int(p.split("/a")[-1][:-4]); m, f = pickle.load(open(p, "rb")); k = m._print
        if not k.enough: continue
        def say(kind, b, g, **more):
            hidden = np.zeros((H, W), bool)
            print(json.dumps(dict(kind=kind, a=a, b=b, p=both(k, g, False), f=both(k, g, True), col=round(k.coloured(g, hidden), 2), **more)), file=o, flush=True)
        for b, g in bs.items(): say("foreign", b, g)
        rng = np.random.default_rng(a)
        for n in range(len(bs)):
            dark = n % 2 == 0
            d = float(rng.uniform(0.3, 0.8)) if dark else 1.0; g = (f * d).astype(np.uint8)
            share = float(rng.uniform(0.0, 0.65) if dark else rng.uniform(0.5, 0.95)); w = int(rng.uniform(0.5, 1.0) * W) if dark else int(rng.uniform(0.7, 1.0) * W); h = min(H, int(share * W * H / max(1, w)))
            x, y = ((W - w) // 2, (H - h) // 2) if dark else (int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1)))
            if h > 20:
                light = n % 4 < 2
                g[y:y+h, x:x+w] = 240 if light else 30
                for yy in range(y + 24, y + h, 40): cv2.putText(g, "SHUFFLING THE SHOE   OK", (x + 20, yy), 0, 0.9, (20, 20, 20) if light else (230, 230, 230), 2)
            say("dark" if dark else "window", n, g, d=round(d, 2), box=round(w * h / W / H, 2))
