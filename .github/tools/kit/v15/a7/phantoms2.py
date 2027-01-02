"""Is another table, or anything else on a screen, ever taken for the table? And how exact is the place?"""
import random, sys, time
import cv2, numpy as np
sys.path.insert(0, "/tmp/work/v15/finder")
from tune import *
from tests.vision.test_finder import page_of_text
F._LEAST_PATCHES = 8

def shown(seed, name, times, rng):
    look = themed_look(name, seed=seed, seats=seed % 3) if name else None
    scene = mock_scene(seed, seats=seed % 3, size=SIZE, rounds=4, look=look, decision_delay=2.5, times=times)
    t = rng.uniform(2, 38)
    for k in range(int(t / 0.2)):
        scene.timeline.advance(k * 0.2)
    scene.timeline.advance(t)
    return scene, t

def one(seed):
    cv2.setNumThreads(1)
    F._LEAST_PATCHES = 8
    rng = random.Random(seed)
    names = (*THEMES, None, None, None)
    name = rng.choice(names)
    scene, t = shown(seed, name, 1.0, rng)
    finder = TableFinder(learn(scene, t))
    out = []
    for n in range(6):  # of the same kind, or of any other
        other = name if n < 3 else rng.choice(names)
        scene, t = shown(seed + 1000 + 7 * n, other, rng.choice((0.6, 0.8, 1.0, 1.25, 1.5)), rng)
        desktop = Desktop(rng)
        desktop.at = rng.randint(0, 700), rng.randint(0, 300)
        table = scene.frame(t)
        if n % 2:
            picture = page_of_text(*SCREEN)
            h, w = table.shape[:2]
            x, y = desktop.at
            cut = picture[y:y + h, x:x + w]
            cut[:] = table[:cut.shape[0], :cut.shape[1]]
        else:
            picture = desktop.picture(table, Rect(0, 0, *SCREEN))
        want = Rect(*desktop.at, table.shape[1], table.shape[0])
        found = finder.find(picture)
        if found is not None and max(abs(found.x - want.x), abs(found.y - want.y), abs(found.right - want.right), abs(found.bottom - want.bottom)) <= 6:
            out.append((other, "there"))
            continue
        if found is not None:
            stem = f"/tmp/work/v15/a7/phantom_{seed}_{n}"
            cv2.imwrite(stem + "_screen.png", picture); cv2.imwrite(stem + "_look.png", finder._table)
        out.append((other, None if found is None else (found.x, found.y, found.w, found.h)))
    return seed, name, out

if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    tried = phantoms = there = 0
    with workers(int(__import__("os").environ.get("W", 4))) as pool:
        for seed, name, out in pool.imap(one, range(first, first + count)):
            tried += len(out)
            for n, (other, found) in enumerate(out):
                there += found == "there"
                if found and found != "there": phantoms += 1; print(seed, name, n, other, found, flush=True)
    print(f"{phantoms} phantoms in {tried} pictures; {there} are the same kind of table, at the right place")
