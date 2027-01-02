"""The same moment of a game in two zooms, as when the browser's zoom is changed: is the table found?
same_moment.py FIRST COUNT"""
import random, sys, time
import cv2, numpy as np
from blackjack_coach.interfaces import Rect
from blackjack_coach.verify.moved_window import SCREEN, Desktop, ZOOMS
from blackjack_coach.vision.finder import TableFinder
from blackjack_coach.vision.memory import TableLook
from blackjack_coach.vision.mock.play import mock_scene, workers

def moment(seed, times, t):
    rng = random.Random(f"moved window {seed}")
    scene = mock_scene(seed, seats=rng.randrange(3), size=(1000, 640), rounds=3, animated=seed % 3 != 1, decision_delay=2.5, times=times)
    for k in range(int(t * 5)):
        scene.timeline.advance(k / 5)
    scene.timeline.advance(t)
    return scene.frame(t).copy()

def one(seed):
    cv2.setNumThreads(1)
    rng, out = random.Random(seed), []
    for _ in range(4):
        t = rng.uniform(2, 30)
        a = rng.randrange(len(ZOOMS)); b = rng.choice([z for z in (a - 2, a - 1, a + 1, a + 2) if 0 <= z < len(ZOOMS)])
        before, now = moment(seed, ZOOMS[a], t), moment(seed, ZOOMS[b], t)
        finder = TableFinder(TableLook(before, np.ones(before.shape[:2], bool)))
        desktop = Desktop(rng)
        high, wide = now.shape[:2]
        desktop.at = rng.randint(0, SCREEN[0] - wide), rng.randint(0, SCREEN[1] - high)
        found = finder.find(desktop.picture(now, Rect(0, 0, *SCREEN)))
        want = Rect(*desktop.at, wide, high)
        off = None if found is None else max(abs(found.x - want.x), abs(found.y - want.y), abs(found.right - want.right), abs(found.bottom - want.bottom))
        out.append((seed, round(t, 2), ZOOMS[a], ZOOMS[b], off))
    return out

if __name__ == "__main__":
    began = time.time()
    with workers(int(__import__("os").environ.get("W", 4))) as pool:
        rows = [r for rows in pool.imap(one, range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2]))) for r in rows]
    for r in rows:
        if r[-1] is None or r[-1] > 4: print(*r)
    offs = sorted(r[-1] for r in rows if r[-1] is not None)
    print(f"{sum(r[-1] is None for r in rows)} of {len(rows)} not found, {sum(o > 4 for o in offs)} off by more than 4; half within {offs[len(offs) // 2]}, 9 of 10 within {offs[len(offs) * 9 // 10]}; {time.time() - began:.0f} s")
