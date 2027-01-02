"""Does the tracker need ever more time and memory while the same picture stays on the screen?

python growth_tracker.py [seconds of work at most]     (run from the tree, after . /tmp/work/recount/env.sh)

Shows one picture after the other, 15 a second, in which a half covered ten reads as a king from now on. Then it
shortens the way: it repeats what the tracker has remembered until it is as much as after 1 and 8 hours.
"""
import sys, time

from blackjack_coach.interfaces import FrameObservation
from tests.vision.eyes import Eyes
from tests.vision.test_tracker import Table, card

most = float(sys.argv[1]) if len(sys.argv) > 1 else 30
CASES = {
    "nothing odd": ("10p@500,400 6p@520,400 9d@500,100",) * 2,
    "a covered ten reads as a king from now on": (
        "10p@500,400 6p@520,400 9d@500,100", "Kp@500,400 6p@520,400 9d@500,100"),
}
alike = Eyes().alike


def update(table, cards):
    table.t += 1 / 15
    return table.tracker.update(FrameObservation(table.t, tuple(cards)), None, None, alike, None, None)


def timed(table, cards):
    start = time.perf_counter()
    for _ in range(3):
        update(table, cards)
    return 1000 * (time.perf_counter() - start) / 3


for name, (first, later) in CASES.items():
    table = Table()
    table.show(first, pictures=20)
    cards = [card(c) for c in later.split()]
    start, n = time.perf_counter(), 0
    while time.perf_counter() - start < most:
        n += 1
        events = update(table, cards)
        if events:
            print("   events", events)
        if n in (100, 1000, 3000, 6000, 9000, 13500):
            size = sum(r.lately.n + r.earlier.n for r in table.tracker._readings)
            print(f"{name}: after {n/15/60:5.1f} min: {timed(table, cards):8.2f} ms per picture, "
                  f"{size} pictures remembered", flush=True)
        if n >= 13500:
            break
