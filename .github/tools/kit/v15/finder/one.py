"""Show what goes wrong at one table: python one.py SEED TIMES"""
import random, sys
import cv2, numpy as np
sys.path.insert(0, "/tmp/work/v15/finder")
import tune
from tune import *
seed = int(sys.argv[1]) if sys.argv[1].isdigit() else None
name = None if seed is not None else sys.argv[1].rstrip("0123456789")
if seed is None: seed = int(sys.argv[1][len(name):])
wanted = float(sys.argv[2])
cv2.setNumThreads(2)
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
    picture = desktop.picture(table, Rect(0, 0, *SCREEN))
    if times != wanted:
        continue
    finder = TableFinder(known)
    shape, right = finder._shape, finder._looks_right
    def _shape(*a):
        r = shape(*a); print("shape:", r); return r
    def _right(*a):
        r = right(*a); print("looks right:", r); return r
    finder._shape, finder._looks_right = _shape, _right
    print("patches", len(finder._spots), "found", finder.find(picture), "want", (*desktop.at, wide, high))
    grey, seen = F._grey(picture, min(1.0, max(finder._shrink, F._SCREEN_SIDE / max(picture.shape[:2])))), None
    spots, patches = F._patches(grey, np.ones(grey.shape, bool), F._SCREEN_PATCHES)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(finder._patches, patches, k=2)
    same = [a for a, b in pairs if a.distance < F._CLEARLY * b.distance]
    print("screen patches", len(spots), "same", len(same))
    cv2.imwrite(f"/tmp/work/v15/finder/one_{sys.argv[1]}_{wanted}_screen.png", picture)
    shown = known.picture.copy(); shown[~known.known] = (255, 0, 255)
    cv2.imwrite(f"/tmp/work/v15/finder/one_{sys.argv[1]}_look.png", shown)
    found = shape(spots, patches)
    if found is not None:
        s, x0, y0 = found
        place = np.float32([[s, 0, x0], [0, s, y0]])
        h, w = finder._table.shape
        back = {"dsize": (w, h), "flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
        warped = cv2.warpAffine(cv2.GaussianBlur(grey, (0, 0), 0.5 * s) if s > 1 else grey, place, **back)
        then, now = F._slopes(finder._table), F._slopes(warped)
        steep, steep_now = np.hypot(*then), np.hypot(*now)
        print_ = (steep >= F._EDGE) & finder._known
        there = ((then * now).sum(axis=0) >= F._SAME_WAY * steep * steep_now) & (steep_now >= F._FAINTEST * steep)
        for row in range(F._ROWS):
            line = []
            for col in range(F._COLUMNS):
                part = np.s_[row * h // F._ROWS:(row + 1) * h // F._ROWS, col * w // F._COLUMNS:(col + 1) * w // F._COLUMNS]
                n = np.count_nonzero(print_[part])
                line.append(f"{n:5d}:{np.count_nonzero(print_[part] & there[part]) / max(1, n):4.2f}")
            print("   ".join(line))
        shown = np.dstack([finder._table] * 3); shown[print_ & there] = (0, 255, 0); shown[print_ & ~there] = (0, 0, 255)
        cv2.imwrite(f"/tmp/work/v15/finder/one_{sys.argv[1]}_{wanted}_pair.png", np.vstack([shown, np.dstack([warped] * 3)]))
