"""As measure2.py, from the kept pictures.  python measure3.py OUT WHICH(0..3)"""
import sys, glob, pickle, json
out, which = sys.argv[1], int(sys.argv[2])
sys.argv = ["x", "0", "0", "0", "/dev/null"]; mine = out
sys.path.insert(0, "/tmp/work/v15/foreign")
from measure import *
src = open("/tmp/work/v15/foreign/measure2.py").read()
exec(src[src.index("def relation"):src.index("def parts_share")])
C = "/tmp/work/v15/foreign/cache/"
bs = {int(p.split("/b")[-1][:-4]): pickle.load(open(p, "rb")) for p in sorted(glob.glob(C + "b*.pkl"))}
with open(mine, "a") as o:
    for p in sorted(glob.glob(C + "a*.pkl"))[which::4]:
        a = int(p.split("/a")[-1][:-4]); m, f = pickle.load(open(p, "rb")); k = m._print
        if not k.enough: continue
        def say(kind, b, g, **more):
            hidden = np.zeros((H, W), bool); grey = M._grey(g)
            p, q = k.details.compare(grey, hidden), k.details.compare(grey, hidden, faint=True)
            rp, rf = relation(k, g, False), relation(k, g, True)
            print(json.dumps(dict(kind=kind, a=a, b=b, plain=round(p.share, 3), pp=p.parts, faint=round(q.share, 3), fp=q.parts, col=round(k.coloured(g, hidden), 2), fcol=round(k.coloured(g, hidden, faint=True), 2), rp=[round(v, 2) for v in rp], rf=[round(v, 2) for v in rf], **more)), file=o, flush=True)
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
