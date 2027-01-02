"""inspect_tune.py NAME|- SEED TIMES"""
import sys
sys.path.insert(0, "/tmp/work/v15/finder")
from tune import *
name, seed, which = (None if sys.argv[1] == "-" else sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
cv2.setNumThreads(1)
look = themed_look(name, seed=seed, seats=seed % 3) if name else None
def scene_at(times, t):
    scene = mock_scene(seed, seats=seed % 3, size=SIZE, rounds=4, look=look, decision_delay=2.5, times=times)
    for k in range(int(t / 0.2)):
        scene.timeline.advance(k * 0.2)
    scene.timeline.advance(t)
    return scene
known = learn(scene_at(1.0, 30.0), 30.0)
rng = random.Random(seed)
for times in TIMES:
    t = rng.uniform(2, 38)
    table = scene_at(times, t).frame(t)
    desktop = Desktop(rng)
    high, wide = table.shape[:2]
    desktop.at = rng.randint(min(0, SCREEN[0] - wide), max(0, SCREEN[0] - wide)), rng.randint(min(0, SCREEN[1] - high), max(0, SCREEN[1] - high))
    if times != which: continue
    picture = desktop.picture(table, Rect(0, 0, *SCREEN))
    finder = TableFinder(known)
    shape, right = finder._shape, finder._looks_right
    kept = []
    finder._shape = lambda *a: kept.append(shape(*a)) or kept[-1]
    finder._looks_right = lambda *a: kept.append(right(*a)) or kept[-1]
    found = finder.find(picture)
    print("t", t, end=" "); print(name, seed, times, "want", desktop.at, (wide, high), "found", found, "shrink", finder._shrink)
    f = kept[0]
    if f:
        size = np.array(finder._table.shape[::-1]); c, r = (f[1] * (6, 4) // size).astype(int).T
        print("shape", f[0], "fitting", len(f[1]), "\n", np.bincount(r * 6 + c, minlength=24).reshape(4, 6), "spread", np.ptp(f[1], axis=0) / size, "all over", finder._from_all_over(f[1]), "print", kept[1:])
    a = known.picture.copy(); a[~known.known] = a[~known.known] // 2 + np.uint8([60, 0, 60])
    cv2.imwrite(f"/tmp/work/v15/finder/fails/tune_{name}_{seed}_{times}.png", np.hstack([cv2.resize(a, (1000, 640)), cv2.resize(picture, (1138, 640))]))
