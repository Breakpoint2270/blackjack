"""Of the borders between squares that look different and squares that do not, how many are new? python edges.py FIRST COUNT"""
import sys
MY_FIRST, MY_COUNT = int(sys.argv[1]), int(sys.argv[2])
sys.argv = ["x", "1000", "0"]
sys.path.insert(0, "/tmp/work/v15/felt")
from outlines import *
def new_edges(k, g):
    vis = np.ones((H, W), bool)
    colours, both, strange = M._compare(k, g, vis)
    same = both & ~strange
    new = total = 0
    down, across = (np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])
    for inside_, outside in (down, down[::-1], across, across[::-1]):
        pairs = strange[inside_] & same[outside]
        then, now = (np.abs(sq[inside_] - sq[outside]).max(axis=2)[pairs] > M._SAME_COLOUR for sq in (k.colours, colours))
        new += np.count_nonzero(now & ~then); total += np.count_nonzero(pairs)
    return round(np.count_nonzero(strange) / max(1, np.count_nonzero(both)), 2), round(new / max(1, total), 2), total
for seed in range(MY_FIRST, MY_FIRST + MY_COUNT):
    look = (lambda: themed_look("trainer", seed=seed, seats=0)) if seed == 5 else (lambda: random_look(seed, seats=0))
    f = mock_scene(seed, look=look(), seats=0, size=(W, H)).frame(0.0).copy()
    m = TableMemory(); m.in_place(f); m.remember(f, 0.0); k = m._print
    real, under = [], []
    for name, change in S.kinds.items():
        if change is None: continue
        g = change(f) if getattr(change, "of_the_picture", False) else mock_scene(seed, look=change(look()), seats=0, size=(W, H)).frame(0.0).copy()
        s, e, n = new_edges(k, g)
        if s > 0.5: real.append((e, n, name, s))
    rng = np.random.default_rng(seed)
    for n in range(150):
        w, h = int(rng.integers(600, 1300)), int(rng.integers(350, 700))
        x, y = int(rng.integers(-w + 400, W - 300)), int(rng.integers(-h + 300, H - 200))
        g = f.copy(); win = window(w, h, papers[n % 5], n // 5)
        l, t, rr, bb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        g[t:bb, l:rr] = win[t - y : bb - y, l - x : rr - x]
        s, e, num = new_edges(k, g)
        if s >= 0.7: under.append((e, num, s))
    real.sort(reverse=True); under.sort()
    print(seed, "enough" if k.enough else "little", "change", real[:3], "| windows", len(under), under[:3], flush=True)
