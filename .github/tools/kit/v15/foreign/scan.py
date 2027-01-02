"""Which other tables does the memory take for mine?  python scan.py WHICH(0..3) FIRST COUNT"""
import sys
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
import numpy as np, cv2
cv2.setNumThreads(1)
from tests.vision.test_memory import round_of, memory_of, desk, region, WAS, WIDTH, HEIGHT
from blackjack_coach.vision.mock.play import mock_scene
which, first, count = map(int, sys.argv[1:4])
mine = round_of(2_900_600 + which)
middle = len(mine) // 2
for seed in range(first, first + count):
    s = mock_scene(seed, rounds=1, size=(WIDTH, HEIGHT)); t = 0.0
    while len([c for c in s.cards_at(t) if c.resting]) < 4: t += 0.2; s.timeline.advance(t)
    other = s.frame(t)
    m = memory_of(*mine[:middle + 1])
    a = m.in_place(other)
    b = None if a else m.find(desk(other), WAS)
    k = m._print; grey = __import__("blackjack_coach.vision.memory", fromlist=["x"])._grey(other); hid = np.zeros(grey.shape, bool)
    if k is None: print(which, seed, "FORGOTTEN", a, b, flush=True); continue
    if a or b is not None: print(which, seed, "in place" if a else f"found {b}", "dark" if m.dark else "", "plain", round(k.details.compare(grey, hid).share, 2), "faint", round(k.details.compare(grey, hid, faint=True).share, 2), "colours", round(k.coloured(other, hid), 2), flush=True)
print(which, "done", flush=True)
