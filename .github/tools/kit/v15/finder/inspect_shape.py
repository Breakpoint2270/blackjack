import sys
import cv2, numpy as np
from blackjack_coach.vision import finder as f
from blackjack_coach.vision.memory import TableLook
name = sys.argv[1]
look = TableLook.from_png(open(f"/tmp/work/v15/finder/fails/{name}_look.png", "rb").read())
screen = cv2.imread(f"/tmp/work/v15/finder/fails/{name}_screen.png")
one = f.TableFinder(look)
shrink = min(1.0, max(one._shrink, f._SCREEN_SIDE / max(screen.shape[:2])))
grey = f._grey(screen, shrink)
spots, patches = f._patches(grey, np.ones(grey.shape, bool), f._SCREEN_PATCHES)
pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(one._patches, patches, k=2)
same = [a for a, b in pairs if a.distance < f._CLEARLY * b.distance]
here, there = one._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
for n in range(3):
    turn, fits = cv2.estimateAffinePartial2D(here, there, method=cv2.RANSAC, ransacReprojThreshold=f._EXACTLY, maxIters=5000, confidence=0.999)
    print("turn", np.round(turn, 4).tolist(), "fits", int(fits.sum()), "of", len(same), "angle", np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))
inl = fits.ravel() > 0
print("different", len(np.unique(there[inl].round(), axis=0)))
for h, t in list(zip(here[inl], there[inl]))[:: max(1, int(inl.sum()) // 30)]:
    print(np.round(h, 1), np.round(t, 1), end=";  ")
print()
