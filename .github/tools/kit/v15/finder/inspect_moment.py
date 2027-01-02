"""inspect_moment.py SEED T BEFORE AFTER"""
import sys
sys.path.insert(0, "/tmp/work/v15/finder")
import cv2, numpy as np
from same_moment import *
from blackjack_coach.vision import finder as f
seed, t, a, b = int(sys.argv[1]), *map(float, sys.argv[2:5])
before, now = moment(seed, a, t), moment(seed, b, t)
one = TableFinder(TableLook(before, np.ones(before.shape[:2], bool)))
desktop = Desktop(random.Random(1)); desktop.at = 200, 60
screen = desktop.picture(now, Rect(0, 0, *SCREEN))
shrink = min(1.0, max(one._shrink, f._SCREEN_SIDE / max(screen.shape[:2])))
grey = f._grey(screen, shrink)
spots, patches = f._patches(grey, np.ones(grey.shape, bool), f._SCREEN_PATCHES)
pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(one._patches, patches, k=2)
same = [p for p, q in pairs if p.distance < f._CLEARLY * q.distance]
here, there = one._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
true = b / a * shrink / one._shrink, np.array([200 * shrink, 60 * shrink])
off = f._off(here, there, *true)
print("spots", len(one._spots), "same", len(same), "within 4 of the truth", (off <= 4).sum(), "within 2", (off <= 2).sum(), "within 8", (off <= 8).sum())
shape = one._shape(spots, patches)
print("true", true, "found", None if shape is None else (shape[0], len(shape[1])))
if shape:
    size = np.array(one._table.shape[::-1]); c, r = (shape[1] * (6, 4) // size).astype(int).T
    print(np.bincount(r * 6 + c, minlength=24).reshape(4, 6), np.ptp(shape[1], axis=0) / size, "print", one._looks_right(grey, np.ones(grey.shape, bool), *shape[0]))
high = max(before.shape[0], now.shape[0])
both = np.zeros((high, before.shape[1] + now.shape[1], 3), np.uint8)
both[: before.shape[0], : before.shape[1]] = before; both[: now.shape[0], before.shape[1] :] = now
cv2.imwrite(f"/tmp/work/v15/finder/fails/moment_{seed}.png", both)
