"""Why was this table not found? inspect_fail.py NAME TRUE_X TRUE_Y TRUE_W"""
import sys
import cv2, numpy as np
from blackjack_coach.vision import finder as f
from blackjack_coach.vision.memory import TableLook

name, tx, ty, tw = sys.argv[1], *map(float, sys.argv[2:5])
look = TableLook.from_png(open(f"/tmp/work/v15/finder/fails/{name}_look.png", "rb").read())
screen = cv2.imread(f"/tmp/work/v15/finder/fails/{name}_screen.png")
one = f.TableFinder(look)
print("look", look.picture.shape, "known", round(look.known.mean(), 2), "shrink", round(one._shrink, 3), "spots", len(one._spots))
shrink = min(1.0, max(one._shrink, f._SCREEN_SIDE / max(screen.shape[:2])))
grey = f._grey(screen, shrink)
spots, patches = f._patches(grey, np.ones(grey.shape, bool), f._SCREEN_PATCHES)
pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(one._patches, patches, k=2)
times = tw / one._wide
true = times * shrink / one._shrink, tx * shrink, ty * shrink
def good(m):
    here, there = one._spots[m.queryIdx], spots[m.trainIdx]
    return np.hypot(*(there - (here * true[0] + true[1:]))) < 4
for ratio in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
    same = [a for a, b in pairs if a.distance < ratio * b.distance]
    print("ratio", ratio, "pairs", len(same), "of them right", sum(map(good, same)))
print("best is right", sum(good(a) for a, b in pairs), "of", len(pairs))
print("screen", screen.shape, "shrink", round(shrink, 3), "spots", len(spots), "true", [round(float(v), 3) for v in true])
# the parts
place = np.float32([[true[0], 0, true[1]], [0, true[0], true[2]]])
high, wide = one._table.shape
back = {"dsize": (wide, high), "flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
s = cv2.GaussianBlur(grey, (0, 0), 0.5 * true[0]) if true[0] > 1 else grey
then, now = f._slopes(one._table), f._slopes(cv2.warpAffine(s, place, **back))
steep = np.hypot(*then)
y, x = np.nonzero((steep >= f._EDGE) & one._known)
then, now, steep = then[:, y, x], now[:, y, x], steep[y, x]
steep_now = np.hypot(*now)
way = (then * now).sum(axis=0) >= f._SAME_WAY * steep * steep_now
there = way & (steep_now >= f._FAINTEST * steep)
part = (y * f._ROWS // high) * f._COLUMNS + x * f._COLUMNS // wide
p = np.bincount(part, minlength=24); q = np.bincount(part[there], minlength=24)
print("print by part\n", p.reshape(4, 6), "\nfitting share\n", np.round(q / np.maximum(p, 1), 2).reshape(4, 6), "\nall", round(there.mean(), 2), "way", round(way.mean(), 2))
small = cv2.warpAffine(grey, place, **back)
shown = cv2.cvtColor(np.vstack([one._table, small]), cv2.COLOR_GRAY2BGR)
shown[: high][~one._known] = (shown[: high][~one._known] * 0.5 + (60, 0, 60)).astype(np.uint8)
cv2.imwrite(f"/tmp/work/v15/finder/fails/{name}_both.png", shown)
