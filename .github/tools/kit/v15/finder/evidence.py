"""What tells a table that is there from anything else? For each picture: how many patches fit, in how many parts, how
wide and high they spread, and what the print says. evidence.py there|other FIRST COUNT"""
import random, sys, time
import cv2, numpy as np
sys.path.insert(0, "/tmp/work/v15/finder")
import tune
from tune import *
from phantoms import shown

TRIES, EXACT = 3000, 4.0

def consensus(here, there, rng=None):
    """(times, x, y), and which pairs fit it."""
    n = len(here)
    if n < 2: return None
    rng = np.random.default_rng(0)
    if n * (n - 1) // 2 <= TRIES:
        one, other = np.triu_indices(n, 1)
    else:
        one, other = rng.integers(n, size=(2, TRIES))
    way, goal = here[other] - here[one], there[other] - there[one]
    long = (way ** 2).sum(axis=1)
    fine = long >= 15 ** 2
    times = (way * goal).sum(axis=1) / np.maximum(long, 1e-6)
    fine &= (times > 0.25) & (times < 3) & (np.hypot(*(goal - times[:, None] * way).T) <= 2 * EXACT)
    one, other, times = one[fine], other[fine], times[fine]
    if not len(times): return None
    shift = (there[one] + there[other]) / 2 - times[:, None] * (here[one] + here[other]) / 2
    best = None
    counts = []
    for k in range(0, len(times), 500):
        off = there[None] - times[k:k + 500, None, None] * here[None] - shift[k:k + 500, None]
        counts.append((np.abs(off).max(axis=2) <= EXACT).sum(axis=1))
    counts = np.concatenate(counts)
    for k in np.argsort(-counts)[:8]:
        t, s = times[k], shift[k]
        for _ in range(3):
            fits = np.abs(there - t * here - s).max(axis=1) <= EXACT
            if fits.sum() < 2: break
            h, g = here[fits], there[fits]
            m, c = h.mean(axis=0), g.mean(axis=0)
            spread = ((h - m) ** 2).sum()
            if spread < 1: break
            t = float(((h - m) * (g - c)).sum() / spread)
            s = c - t * m
        fits = np.abs(there - t * here - s).max(axis=1) <= EXACT
        different = len(np.unique(there[fits].round(), axis=0))
        if best is None or different > best[0]:
            best = different, t, s, fits
    return best

def measure(finder, screen):
    shrink = min(1.0, max(finder._shrink, F._SCREEN_SIDE / max(screen.shape[:2])))
    grey = F._grey(screen, shrink)
    seen = np.ones(grey.shape, bool)
    spots, patches = F._patches(grey, seen, F._SCREEN_PATCHES)
    if len(spots) < 2 or len(finder._spots) < 2: return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(finder._patches, patches, k=2)
    same = [p[0] for p in pairs if len(p) == 2 and p[0].distance < F._CLEARLY * p[1].distance]
    if len(same) < 2: return None
    here, there = finder._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
    best = consensus(here, there)
    if best is None: return None
    different, t, s, fits = best
    high, wide = finder._table.shape
    _, first = np.unique(there[fits].round(), axis=0, return_index=True)
    h = here[fits][first]
    part = (h[:, 1] * 4 // high).astype(int) * 6 + (h[:, 0] * 6 // wide).astype(int)
    parts = np.bincount(part, minlength=24)
    size = (np.ptp(h[:, 0]) / wide, np.ptp(h[:, 1]) / high)
    right = finder._looks_right(grey, seen, t, *s)
    times = t * finder._shrink / shrink
    return dict(n=different, same=len(same), parts=int((parts >= 3).sum()), wide=size[0], high=size[1], right=right,
                at=Rect(round(s[0] / shrink), round(s[1] / shrink), round(times * finder._wide), round(times * finder._high)))

def off_by(at, want):
    return max(abs(at.x - want.x), abs(at.y - want.y), abs(at.right - want.right), abs(at.bottom - want.bottom))

def there(seed):
    """The same table at other sizes."""
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    name = rng.choice((*THEMES, None, None, None))
    scene, t = shown(seed, name, 1.0, rng)
    finder, out = TableFinder(learn(scene, t)), []
    for times in (0.5, 0.67, 0.8, 1.0, 1.25, 1.5):
        state = random.Random(seed + 5)
        scene, t = shown(seed, name, times, random.Random(rng.random()))
        desktop = Desktop(rng)
        table = scene.frame(t)
        desktop.at = rng.randint(0, 400), rng.randint(0, 120)
        picture = desktop.picture(table, Rect(0, 0, *SCREEN))
        want = Rect(*desktop.at, table.shape[1], table.shape[0])
        m = measure(finder, picture)
        out.append((seed, name, times, None if m is None else dict(m, off=off_by(m["at"], want), spots=len(finder._spots))))
    return out

def raw(seed):
    """The same table at other sizes, if what is known of it is one picture with cards, totals and perhaps a banner."""
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    name = rng.choice((*THEMES, None, None, None))
    scene, t = shown(seed, name, rng.choice((0.8, 1.0, 1.25)), rng)
    picture = scene.frame(t).copy()
    finder, out = TableFinder(TableLook(picture, np.ones(picture.shape[:2], bool))), []
    for times in (0.5, 0.67, 0.8, 1.0, 1.25, 1.5):
        scene, t = shown(seed, name, times, random.Random(rng.random()))
        desktop = Desktop(rng)
        table = scene.frame(t)
        desktop.at = rng.randint(0, 400), rng.randint(0, 120)
        picture = desktop.picture(table, Rect(0, 0, *SCREEN))
        want = Rect(*desktop.at, table.shape[1], table.shape[0])
        m = measure(finder, picture)
        out.append((seed, name, times, None if m is None else dict(m, off=off_by(m["at"], want), spots=len(finder._spots))))
    return out


def other(seed):
    """Another table, or none."""
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    names = (*THEMES, None, None, None)
    name = rng.choice(names)
    scene, t = shown(seed, name, 1.0, rng)
    finder, out = TableFinder(learn(scene, t)), []
    for n in range(6):
        which = name if n < 3 else rng.choice(names)
        scene, t = shown(seed + 1000 + 7 * n, which, rng.choice((0.6, 0.8, 1.0, 1.25, 1.5)), rng)
        desktop = Desktop(rng)
        desktop.at = rng.randint(0, 700), rng.randint(0, 300)
        table = scene.frame(t)
        picture = desktop.picture(table, Rect(0, 0, *SCREEN))
        want = Rect(*desktop.at, table.shape[1], table.shape[0])
        m = measure(finder, picture)
        out.append((seed, name, which, None if m is None else dict(m, off=off_by(m["at"], want), spots=len(finder._spots))))
    return out

if __name__ == "__main__":
    what, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    began = time.time()
    with workers(4) as pool:
        rows = [row for rows in pool.imap({"there": there, "raw": raw, "other": other}[what], range(first, first + count)) for row in rows]
    import pickle
    pickle.dump(rows, open(f"/tmp/work/v15/finder/evidence_{what}_{first}.pkl", "wb"))
    for row in rows:
        m = row[3]
        if m is None: print(*row[:3], "nothing"); continue
        m = dict(m)
        print(*row[:3], "n", m["n"], "parts", m["parts"], "wide", round(m["wide"], 2), "high", round(m["high"], 2), "print", m["right"], "off", m["off"])
    print(len(rows), "pictures", round(time.time() - began), "s")
