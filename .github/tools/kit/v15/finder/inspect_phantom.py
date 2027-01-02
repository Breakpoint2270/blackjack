"""inspect_phantom.py SEED N : what was found in picture N of phantoms.py"""
import sys
sys.path.insert(0, "/tmp/work/v15/finder")
from phantoms import *
seed, which = int(sys.argv[1]), int(sys.argv[2])
cv2.setNumThreads(1)
rng = random.Random(seed)
names = (*THEMES, None, None, None)
name = rng.choice(names)
scene, t = shown(seed, name, 1.0, rng)
look = learn(scene, t)
finder = TableFinder(look)
for n in range(6):
    other = name if n < 3 else rng.choice(names)
    scene, t = shown(seed + 1000 + 7 * n, other, rng.choice((0.6, 0.8, 1.0, 1.25, 1.5)), rng)
    desktop = Desktop(rng)
    desktop.at = rng.randint(0, 700), rng.randint(0, 300)
    table = scene.frame(t)
    picture = desktop.picture(table, Rect(0, 0, *SCREEN))
    want = Rect(*desktop.at, table.shape[1], table.shape[0])
    if n == which:
        shape = finder._shape
        kept = []
        finder._shape = lambda *a: kept.append(shape(*a)) or kept[-1]
        found = finder.find(picture)
        print(seed, name, n, other, "want", want, "found", found)
        f = kept[0]
        size = np.array(finder._table.shape[::-1]); c, r = (f[1] * (6, 4) // size).astype(int).T
        print("shape", f[0], "fitting", len(f[1]), "\n", np.bincount(r * 6 + c, minlength=24).reshape(4, 6), "spread", np.ptp(f[1], axis=0) / size, "all over", finder._from_all_over(f[1]))
        h = 700
        a = look.picture.copy(); a[~look.known] = a[~look.known] // 2 + np.uint8([60, 0, 60])
        b = np.zeros((found.h, found.w, 3), np.uint8)
        for y in range(1):
            part = picture[max(0, found.y):found.bottom, max(0, found.x):found.right]
            b[max(0, -found.y):max(0, -found.y) + part.shape[0], max(0, -found.x):max(0, -found.x) + part.shape[1]] = part
        both = np.hstack([cv2.resize(a, (1000, 640)), cv2.resize(b, (1000, 640))])
        cv2.imwrite(f"/tmp/work/v15/finder/fails/phantom_{seed}.png", both)
