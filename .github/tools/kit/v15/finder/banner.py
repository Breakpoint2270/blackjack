"""Which practice tables are overlooked when a banner lies over the words and the look has cards on it?"""
import sys
sys.path.insert(0, "/home/user/blackjack-15/tests/vision"); sys.path.insert(0, "/home/user/blackjack-15")
import cv2, numpy as np
from tests.vision.test_finder import *
cv2.setNumThreads(1)
for theme in THEMES:
    row = []
    for then in (12.0, 16.0, 20.0):
        before, _ = table(theme, then, 1.0)
        one = TableFinder(TableLook(before, np.ones(before.shape[:2], bool)))
        for times in (0.8, 1.0, 1.25):
            now, _ = table(theme, 9.0, times)
            high, wide = now.shape[:2]
            cv2.rectangle(now, (wide // 5, int(0.33 * high)), (4 * wide // 5, int(0.5 * high)), (25, 25, 25), -1)
            cv2.putText(now, "DEALER WINS", (int(0.33 * wide), int(0.44 * high)), 0, 1.4 * times, (240, 240, 240), 3)
            shown, place = screen(now, 300, 40)
            found = one.find(shown)
            row.append(None if found is None else off(found, place))
    print(theme, row)
