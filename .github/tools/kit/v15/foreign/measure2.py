"""As measure.py. Where the print fits, have the squares the colour they should have, darkened alike? And mine under windows.
python measure2.py FIRST_A NUMBER_A NUMBER_B OUT"""
import sys
sys.argv, args = ["x", "0", "0", "0", sys.argv[4]], sys.argv
sys.path.insert(0, "/tmp/work/v15/foreign")
from measure import *
fa, na, nb, out = int(args[1]), int(args[2]), int(args[3]), args[4]
def relation(k, g, faint):
    """Share of the squares around fitting details that have their colour, all darker by the same factor if faint; and how many squares."""
    hidden = np.zeros((H, W), bool); grey = M._grey(g); d = k.details
    c = d.compare(grey, hidden, faint=faint)
    ok = (d.y > 0) & (d.x > 0)
    y, x = d.y[ok], d.x[ok]
    rows, cols = k.plain.shape
    r, q = y * rows // H, x * cols // W
    num = np.zeros((rows, cols), int); fit = np.zeros((rows, cols), int)
    np.add.at(num, (r, q), 1); np.add.at(fit, (r[c.same], q[c.same]), 1)
    chosen = (fit >= 3) & (fit >= 0.6 * num) & k.plain
    n = int(chosen.sum())
    if n < 4: return 0.0, n, 1.0
    now, then = M._mean_colours(g)[chosen], k.colours[chosen]
    factor = float(np.median(now.sum(axis=1) / np.maximum(1, then.sum(axis=1)))) if faint else 1.0
    return float((np.abs(now - then * factor).max(axis=1) <= M._SAME_COLOUR).mean()), n, factor
def parts_share(c): return c.parts
with open(out, "a") as o:
    others = {}
    for a in range(fa, fa + na):
        m, f = known(a, "trainer" if a == 5 else "random"); k = m._print
        if not k.enough: continue
        def say(kind, b, g, **more):
            hidden = np.zeros((H, W), bool); grey = M._grey(g)
            p, q = k.details.compare(grey, hidden), k.details.compare(grey, hidden, faint=True)
            rp, rf = relation(k, g, False), relation(k, g, True)
            print(json.dumps(dict(kind=kind, a=a, b=b, plain=round(p.share, 3), pp=p.parts, faint=round(q.share, 3), fp=q.parts, col=round(k.coloured(g, hidden), 2), fcol=round(k.coloured(g, hidden, faint=True), 2), rp=[round(v, 2) for v in rp], rf=[round(v, 2) for v in rf], **more)), file=o, flush=True)
        for b in range(500, 500 + nb):
            if b not in others:
                s = scene(b); t = moment(s, 5); others[b] = s.frame(t).copy()
            say("foreign", b, others[b])
        rng = np.random.default_rng(a)
        for n in range(nb):
            dark = n % 2 == 0
            d = float(rng.uniform(0.3, 0.8)) if dark else 1.0; g = (f * d).astype(np.uint8)
            share = float(rng.uniform(0.0, 0.65) if dark else rng.uniform(0.5, 0.95)); w = int(rng.uniform(0.5, 1.0) * W) if dark else int(rng.uniform(0.7, 1.0) * W); h = min(H, int(share * W * H / max(1, w)))
            x, y = ((W - w) // 2, (H - h) // 2) if dark else (int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1)))
            if h > 20:
                light = n % 4 < 2
                g[y:y+h, x:x+w] = 240 if light else 30
                for yy in range(y + 24, y + h, 40): cv2.putText(g, "SHUFFLING THE SHOE   OK", (x + 20, yy), 0, 0.9, (20, 20, 20) if light else (230, 230, 230), 2)
            say("dark" if dark else "window", n, g, d=round(d, 2), box=round(w * h / W / H, 2))
