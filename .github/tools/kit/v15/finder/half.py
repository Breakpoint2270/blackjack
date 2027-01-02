import sys; sys.path.insert(0, ".")
import numpy as np, cv2
from tests.vision.test_finder import *
from blackjack_coach.vision import finder as F
for theme in THEMES:
    finder = TableFinder(look_of(theme))
    for hidden in (0, 0.25, 0.33, 0.5, 0.66):
        for side in ("top", "bottom"):
            picture, _ = table(theme, 9.0)
            n = int(640 * hidden)
            picture[(slice(0, n) if side == "top" else slice(640 - n, 640))] = 230
            shown, place = screen(picture, 400, 100)
            told = []
            usual = np.count_nonzero
            right = finder._looks_right
            orig = F.np.bincount
            calls = []
            def spy(*a, **k):
                r = orig(*a, **k); calls.append(r); return r
            F.np.bincount = spy
            found = finder.find(shown)
            F.np.bincount = orig
            if len(calls) >= 2:
                p, f = calls[-2:]
                printed = p >= F._LEAST
                told = f"{np.count_nonzero(printed & (f >= F._FITS * p))} of {np.count_nonzero(printed)} parts, {f.sum() / p.sum():.2f} of the print"
            print(theme, side, hidden, "found" if found else "-", told)
            if hidden == 0: break
