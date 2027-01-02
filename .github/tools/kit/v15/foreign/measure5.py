"""My table in other colours, and foreign ones: how much of the print's outlines is there?  python measure5.py OUT WHICH(0..3)"""
import sys, glob, pickle, json
mine, which = sys.argv[1], int(sys.argv[2])
sys.argv = ["x", "0", "0", "0", "/dev/null"]
sys.path.insert(0, "/tmp/work/v15/foreign")
from measure import *
C = "/tmp/work/v15/foreign/cache/"
bs = {int(p.split("/b")[-1][:-4]): pickle.load(open(p, "rb")) for p in sorted(glob.glob(C + "b*.pkl"))}
def shares(k, g):
    hidden = np.zeros((H, W), bool); grey = M._grey(g); d = k.details
    p, f, e = d.compare(grey, hidden), d.compare(grey, hidden, faint=True), d.compare(grey, hidden, faint=True, either_way=True)
    return dict(plain=round(p.share, 3), faint=round(f.share, 3), either=round(e.share, 3), parts=f.parts, eparts=e.parts)
def recolour(f, kind, rng):
    if kind == "swap": return f[:, :, ::-1].copy()
    if kind.startswith("x"): return np.clip(f * float(kind[1:]), 0, 255).round().astype(np.uint8)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    if kind == "hue": hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + 60) % 180
    if kind == "cloth":  # the felt half as bright, light and dark print as it was
        med = np.median(f.reshape(-1, 3), axis=0); near = np.abs(f.astype(int) - med).max(axis=2) <= 40
        g = f.copy(); g[near] = g[near] // 2; return g
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
with open(mine, "a") as o:
    for p in sorted(glob.glob(C + "a*.pkl"))[which::4]:
        a = int(p.split("/a")[-1][:-4]); m, f = pickle.load(open(p, "rb")); k = m._print
        if not k.enough: continue
        for b, g in bs.items(): print(json.dumps(dict(kind="foreign", a=a, b=b, col=round(k.coloured(g, np.zeros((H, W), bool)), 2), **shares(k, g))), file=o, flush=True)
        rng = np.random.default_rng(a)
        for kind in ("swap", "hue", "x0.35", "x0.5", "x0.7", "x1.3", "x1.6", "cloth"):
            g = recolour(f, kind, rng)
            print(json.dumps(dict(kind=kind, a=a, b=0, col=round(k.coloured(g, np.zeros((H, W), bool)), 2), **shares(k, g))), file=o, flush=True)
