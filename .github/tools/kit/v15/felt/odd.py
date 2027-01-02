import sys
seed = int(sys.argv[1]); sys.argv = ["x", "1000", "0"]
sys.path.insert(0, "/tmp/work/v15/felt")
import outlines as O
from outlines import *
f = mock_scene(seed, look=random_look(seed, seats=0), seats=0, size=(W, H)).frame(0.0).copy()
m = TableMemory(); m.in_place(f); m.remember(f, 0.0); k = m._print
rng = np.random.default_rng(seed); best = []
for n in range(600):
    w, h = int(rng.integers(600, 1300)), int(rng.integers(350, 700))
    x, y = int(rng.integers(-w + 400, W - 300)), int(rng.integers(-h + 300, H - 200))
    g = f.copy(); win = window(w, h, papers[n % 5], n // 5)
    l, t, rr, bb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    g[t:bb, l:rr] = win[t - y : bb - y, l - x : rr - x]
    s, num, sh, out = inside(k, g)
    if s > 0.5 and out > 0.5: best.append((out, sh, num, s, (w, h, x, y), papers[n % 5])); pic = g
print(seed, "details", len(k.details.y), "parts", k.details.parts, sorted(best, reverse=True)[:6])
if best: cv2.imwrite("/tmp/work/v15/felt/odd.png", np.vstack([f, pic]))
