import sys, cv2, numpy as np
from tests.vision.test_finder import *
from blackjack_coach.vision import finder as F
theme, times = sys.argv[1], float(sys.argv[2])
f = TableFinder(look_of(theme))
picture, _ = table(theme, 9.0, times)
shown, (high, wide) = page_of_text(*SCREEN), picture.shape[:2]
shown[300:300+high, 700:700+wide] = picture
cv2.imwrite("/tmp/work/v15/a7/shown.png", shown); cv2.imwrite("/tmp/work/v15/a7/known.png", np.where(f._known, f._table, 0))
for name, pic in (("beside text", shown), ("alone", screen(picture, 700, 300)[0])):
    grey = F._grey(pic, 1.0); seen = np.ones(grey.shape, bool)
    spots, patches = f._patches_on(grey, seen)
    inside = (spots[:, 0] >= 700) & (spots[:, 0] < 700 + wide) & (spots[:, 1] >= 300) & (spots[:, 1] < 300 + high)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(f._patches, patches, k=2)
    same = [b for b, s in pairs if b.distance < F._CLEARLY * s.distance]
    here, there = f._spots[[m.queryIdx for m in same]], spots[[m.trainIdx for m in same]]
    right = np.abs(there - here * times - (700, 300)).max(axis=1) < 4
    got = f._shape(spots, patches)
    print(name, "table patches", len(f._spots), "screen", len(spots), "on the table", inside.sum(), "alike", len(same), "of them right", right.sum(), "found", f.find(pic), None if got is None else (got[0], len(got[1]), f._from_all_over(got[1]), f._looks_right(grey, seen, *got[0])))
