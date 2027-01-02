"""How often is a mock table found again, at which sizes, and is anything else taken for it?"""
import random, sys, time
import cv2, numpy as np
from blackjack_coach.interfaces import Rect
from blackjack_coach.verify.moved_window import Desktop, SCREEN
from blackjack_coach.vision.finder import TableFinder, TableLook
from blackjack_coach.vision.memory import TableMemory
from blackjack_coach.vision.mock.looks import THEMES, themed_look
from blackjack_coach.vision.mock.play import mock_scene, workers
TIMES = (0.6, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)
SIZE = (1000, 640)

def learn(scene, t):
    memory = TableMemory()
    cards = [Rect(*(round(v) for v in c.face)) for c in scene.cards_at(t)]
    memory.remember(scene.frame(t), 0.0, cards)
    return TableLook(memory._print.table, memory._print.known)

def one(job):
    cv2.setNumThreads(1)
    name, seed = job
    look = themed_look(name, seed=seed, seats=seed % 3) if name else None
    first = mock_scene(seed, seats=seed % 3, size=SIZE, rounds=4, look=look, decision_delay=2.5)
    for k in range(151):
        first.timeline.advance(k * 0.2)
    finder = TableFinder(learn(first, 30.0))
    rng = random.Random(seed)
    out = []
    for times in TIMES:
        scene = mock_scene(seed, seats=seed % 3, size=SIZE, rounds=4, look=look, decision_delay=2.5, times=times)
        t = rng.uniform(2, 38)
        for k in range(int(t / 0.2)):
            scene.timeline.advance(k * 0.2)
        scene.timeline.advance(t)
        table = scene.frame(t)
        desktop = Desktop(rng)
        high, wide = table.shape[:2]
        desktop.at = rng.randint(min(0, SCREEN[0] - wide), max(0, SCREEN[0] - wide)), rng.randint(min(0, SCREEN[1] - high), max(0, SCREEN[1] - high))
        picture = desktop.picture(table, Rect(0, 0, *SCREEN))
        start = time.perf_counter()
        found = finder.find(picture)
        spent = time.perf_counter() - start
        want = Rect(*desktop.at, wide, high)
        off = None if found is None else max(abs(found.x - want.x), abs(found.y - want.y), abs(found.right - want.right), abs(found.bottom - want.bottom))
        out.append((times, off, spent))
        desktop.shown = False
        if finder.find(desktop.picture(table, Rect(0, 0, *SCREEN))) is not None:
            out.append((times, "PHANTOM", 0))
    return job, len(finder._spots), out

if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(name, s) for name in THEMES for s in (1, 2)] + [(None, s) for s in range(first, first + count)]
    good = {t: [0, 0, 0] for t in TIMES}
    with workers(3) as pool:
        for (name, seed), spots, out in pool.imap(one, jobs):
            print(f"{name or 'random'} {seed}: {spots} patches; " + ", ".join(f"{t}: {o if o is not None else '-'}" for t, o, s in out), flush=True)
            for t, o, s in out:
                if o == "PHANTOM": print("   PHANTOM"); continue
                good[t][0 if o is not None and o <= 4 else 1 if o is None else 2] += 1
    for t, (a, b, c) in good.items():
        print(f"{t}: found {a}, not found {b}, wrong place {c}")
