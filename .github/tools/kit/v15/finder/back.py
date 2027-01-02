import sys
sys.path.insert(0, "/home/user/blackjack-15")
from tests.vision.test_finder import *
cv2.setNumThreads(1)
for seed in (3, 5, 8):
    for theme in ("web", "modern", "classic"):
        for since in (16.0, 20.0, 24.0, 30.0):
            memory = TableMemory()
            memory.remember(table(theme, since, seed=seed, seats=0)[0], since, table(theme, since, seed=seed, seats=0)[1])
            if memory.look is None: continue
            known = TableFinder(memory.look)
            for now in (5.0, 9.0, 13.0, 18.0):
                for times in (1.5, 2.0):
                    shown, place = screen(table(theme, now, times, seed=seed, seats=0)[0], -79, -138)
                    found = known.find(shown)
                    if found is not None and off(found, place) > 8: print(seed, theme, since, now, times, "off", off(found, place))
