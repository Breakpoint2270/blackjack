"""How exact is the shape, and can that be told from the matches?"""
import sys
sys.path.insert(0, "/tmp/work/v15/finder")
import tune
from tune import *

def shape_error(finder, spots, patches):
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(finder._patches, patches, k=2)
    same = [a for a, b in pairs if a.distance < F._CLEARLY * b.distance]
    here, there = finder._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
    turn, fits = cv2.estimateAffinePartial2D(here, there, method=cv2.RANSAC, ransacReprojThreshold=F._EXACTLY, maxIters=5000, confidence=0.999)
    fits = fits.ravel() > 0
    here, there = here[fits], there[fits]
    m, g = here.mean(0), there.mean(0)
    s = ((here - m) * (there - g)).sum() / ((here - m) ** 2).sum()
    rest = there - g - s * (here - m)
    rms = np.sqrt((rest ** 2).sum(1).mean())
    spread = np.sqrt(((here - m) ** 2).sum())
    h, w = finder._table.shape
    far = max(np.hypot(*(np.array(c) - m)) for c in ((0, 0), (w, 0), (0, h), (w, h)))
    return int(fits.sum()), float(rms), float(rms / spread * far), float(np.sqrt(((here - m) ** 2).sum(1).mean()))

def one(job):
    cv2.setNumThreads(1)
    name, seed = job
    look = themed_look(name, seed=seed, seats=seed % 3) if name else None
    def scene_at(times, t):
        scene = mock_scene(seed, seats=seed % 3, size=SIZE, rounds=4, look=look, decision_delay=2.5, times=times)
        for k in range(int(t / 0.2)):
            scene.timeline.advance(k * 0.2)
        scene.timeline.advance(t)
        return scene
    finder = TableFinder(learn(scene_at(1.0, 30.0), 30.0))
    rng = random.Random(seed)
    out = []
    for times in TIMES:
        t = rng.uniform(2, 38)
        table = scene_at(times, t).frame(t)
        desktop = Desktop(rng)
        high, wide = table.shape[:2]
        desktop.at = rng.randint(min(0, SCREEN[0] - wide), max(0, SCREEN[0] - wide)), rng.randint(min(0, SCREEN[1] - high), max(0, SCREEN[1] - high))
        picture = desktop.picture(table, Rect(0, 0, *SCREEN))
        found = finder.find(picture)
        if found is None: continue
        x, y = desktop.at
        off = max(abs(found.x - x), abs(found.y - y), abs(found.right - x - wide), abs(found.bottom - y - high))
        shrink = min(1.0, max(finder._shrink, F._SCREEN_SIDE / max(picture.shape[:2])))
        out.append((times, off, *shape_error(finder, *F._patches(F._grey(picture, shrink), np.ones((round(picture.shape[0] * shrink), round(picture.shape[1] * shrink)), bool), F._SCREEN_PATCHES))))
    return job, out

if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(name, s) for name in THEMES for s in (1, 2, 3)] + [(None, s) for s in range(first, first + count)]
    lines = []
    with workers(4) as pool:
        for job, out in pool.imap(one, jobs):
            lines += [(off, job, times, n, rms, err, spread) for times, off, n, rms, err, spread in out]
    lines.sort(key=lambda l: -l[0])
    for off, job, times, n, rms, err, spread in lines[:14]:
        print(f"off {off}: {job[0] or ''}{job[1]} x{times}: {n} patches, rms {rms:.2f}, expected error {err:.2f}, spread {spread:.0f}")
    print("expected errors of those that are exact to 2 pixels, largest:", sorted((round(l[5], 2) for l in lines if l[0] <= 2), reverse=True)[:14], len(lines))
