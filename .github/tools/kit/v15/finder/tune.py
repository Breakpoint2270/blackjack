"""Small sizes only: how do the finder's settings change what is found, and how long does it take?"""
import random, sys, time
import cv2, numpy as np
from blackjack_coach.interfaces import Rect
from blackjack_coach.verify.moved_window import Desktop, SCREEN
from blackjack_coach.vision import finder as F
from blackjack_coach.vision.finder import TableFinder, TableLook
from blackjack_coach.vision.memory import TableMemory
from blackjack_coach.vision.mock.looks import THEMES, themed_look
from blackjack_coach.vision.mock.play import mock_scene, workers
TIMES = (0.5, 0.6, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)
SIZE = (1000, 640)
WAYS = {"now": dict()}
USUAL = {name: getattr(F, name) for way in WAYS.values() for name in way}

def learn(scene, t):
    memory = TableMemory()
    memory.remember(scene.frame(t), 0.0, [Rect(*(round(v) for v in c.face)) for c in scene.cards_at(t)])
    return TableLook(memory._print.table, memory._print.known)

def one(job):
    cv2.setNumThreads(1)
    name, seed = job
    look = themed_look(name, seed=seed, seats=seed % 3) if name else None
    def scene_at(times, t):
        scene = mock_scene(seed, seats=seed % 3, size=SIZE, rounds=4, look=look, decision_delay=2.5, times=times)
        for k in range(int(t / 0.2)):
            scene.timeline.advance(k * 0.2)
        scene.timeline.advance(t)
        return scene
    known = learn(scene_at(1.0, 30.0), 30.0)
    rng = random.Random(seed)
    pictures = []
    for times in TIMES:
        t = rng.uniform(2, 38)
        table = scene_at(times, t).frame(t)
        desktop = Desktop(rng)
        high, wide = table.shape[:2]
        desktop.at = rng.randint(min(0, SCREEN[0] - wide), max(0, SCREEN[0] - wide)), rng.randint(min(0, SCREEN[1] - high), max(0, SCREEN[1] - high))
        pictures.append((times, desktop.at, desktop.picture(table, Rect(0, 0, *SCREEN)), (wide, high)))
    out = {}
    for way, settings in WAYS.items():
        for name_, value in {**USUAL, **settings}.items():
            setattr(F, name_, value)
        finder = TableFinder(known)
        for times, at, picture, (wide, high) in pictures:
            start = time.perf_counter()
            found = finder.find(picture)
            spent = time.perf_counter() - start
            off = None if found is None else max(abs(found.x - at[0]), abs(found.y - at[1]), abs(found.w - wide), abs(found.h - high))
            out[way, times] = off, spent
    return job, out

if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(name, s) for name in THEMES for s in (1, 2, 3)] + [(None, s) for s in range(first, first + count)]
    sums = {}
    with workers(int(__import__("os").environ.get("W", 4))) as pool:
        for job, out in pool.imap(one, jobs):
            for key, (off, spent) in out.items():
                s = sums.setdefault(key, [0, 0, 0, 0.0, [], []])
                s[0 if off is not None and off <= 4 else 1 if off is None else 2] += 1
                s[3] += spent
                if off is not None: s[5].append(off)
                if off is not None and off > 4: s[4].append(f"[{job[0] or ''}{job[1]}:{off}]")
                if off is None: s[4].append(f"{job[0] or ''}{job[1]}")
    for (way, times), (good, none, wrong, spent, which, offs) in sums.items():
        print(f"{way:20} {times}: found {good}, not {none}, wrong {wrong}; {spent / (good + none + wrong):.2f} s; off by {sorted(offs)[len(offs) // 2]}, 1 in 10 by {sorted(offs)[len(offs) * 9 // 10]}; {' '.join(which)}")
