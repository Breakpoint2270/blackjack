"""Things that happen to the table's window and that verify.moved_window does not try.

python mishaps.py KIND FIRST_SEED NUMBER [-v] [--trainer] [--rounds N] [--seats N] [--once]
"""
import random, sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
import cv2, numpy as np
import table as T
from blackjack_coach.verify import moved_window as mw
from blackjack_coach.vision.mock.scene import Scene
from blackjack_coach.vision.mock.play import mock_scene
plain_scene = mock_scene
if not hasattr(mw.Desktop, "table"):  # 1.4.0, where the table keeps its size
    from blackjack_coach.interfaces import Rect
    mw.Desktop.table = property(lambda self: Rect(*self.at, *mw.TABLE))


def other_table(rng, width, height, cards=5):
    """A picture of another blackjack game with cards on it."""
    scene = plain_scene(rng.randrange(10**6), seats=rng.randrange(3), size=(1000, 640), rounds=3, decision_delay=1.0)
    t = 0.0
    while True:
        t += 0.2
        scene.timeline.advance(t)
        if len([c for c in scene.cards_at(t) if c.resting and c.flat]) >= cards:
            return cv2.resize(scene.frame(t), (width, height), interpolation=cv2.INTER_AREA)


def text_page(width, height, paper=250):
    window = np.full((height, width, 3), paper, np.uint8)
    for y in range(24, height, 24):
        mw._write(window, "Dear all, please find the minutes of the last meeting attached. " * 3, 12, y, (30, 30, 30))
    return window


def lies_there(desktop, rng, window, seconds, at=None):
    x, y = at or desktop.at
    desktop.note = window, x, y
    yield from mw._wait(seconds)
    desktop.note = None


def other_table_over_it(desktop, rng):
    """Another browser tab with another blackjack game, at the same place and in the same size."""
    yield from lies_there(desktop, rng, other_table(rng, desktop.table.w, desktop.table.h), rng.uniform(3, 7))


def small_table_over_it(desktop, rng):
    """A small window with another game (a video, say) over a part of the table."""
    w, h = round(0.55 * desktop.table.w), round(0.55 * desktop.table.h)
    at = desktop.at[0] + rng.randint(0, desktop.table.w - w), desktop.at[1] + rng.randint(0, desktop.table.h - h)
    yield from lies_there(desktop, rng, other_table(rng, w, h), rng.uniform(3, 7), at)


def two_windows(desktop, rng):
    """One comes, then another; the first one goes, then the second."""
    one, two = (text_page(*[round(rng.uniform(0.3, 0.9) * s) for s in mw.TABLE], paper=p) for p in (250, 45))
    place = lambda w: (desktop.at[0] + rng.randint(0, mw.TABLE[0] - w.shape[1]), desktop.at[1] + rng.randint(0, mw.TABLE[1] - w.shape[0]))
    a, b = place(one), place(two)
    plain = type(desktop).picture
    for notes, seconds in (([(one, *a)], 2), ([(one, *a), (two, *b)], 3), ([(two, *b)], 2)):
        desktop.notes = notes
        yield from mw._wait(seconds)
    desktop.notes = []


def moved_while_covered(desktop, rng):
    """The browser comes to the front somewhere else: the table moves while another window lies over it."""
    desktop.note = text_page(round(0.8 * mw.TABLE[0]), round(0.8 * mw.TABLE[1])), *desktop.at
    yield from mw._wait(2)
    yield from mw._drag(desktop, desktop.somewhere(), 1.0)
    yield from mw._wait(1)
    desktop.note = None


def scrolled(desktop, rng):
    """The page is scrolled: a part of the table goes under the bars of the browser for a while, and comes back."""
    x, y = desktop.at
    top = y  # the lower edge of the browser's bars
    bar = text_page(mw.SCREEN[0], max(1, top), paper=225)
    way = rng.choice((90, 160, 260))
    desktop.notes = [(bar, 0, 0)]
    for s in mw._steps(0.3):
        desktop.at = x, round(y - s * way)
        yield
    yield from mw._wait(rng.uniform(3, 6))
    for s in mw._steps(0.3):
        desktop.at = x, round(y - way + s * way)
        yield
    desktop.at = x, y
    desktop.notes = []


def once(mishap):
    """It happens a single time, and nothing else after that."""
    def happens(desktop, rng):
        if not getattr(desktop, "done", False):
            desktop.done = True
            yield from mishap(desktop, rng)
        else:
            yield
    return happens


def patch():
    plain = mw.Desktop.picture
    def picture(self, table, region):
        out = plain(self, table, region)
        for window, x, y in getattr(self, "notes", ()):
            mw._put(out, window, x - region.x, y - region.y)
        return out
    mw.Desktop.picture = picture


KINDS = {"other table": other_table_over_it, "small table": small_table_over_it, "two windows": two_windows,
         "moved while covered": moved_while_covered, "scrolled": scrolled}

if __name__ == "__main__":
    patch()
    args = sys.argv[1:]
    def option(name, default):
        return int(args[args.index(name) + 1]) if name in args else default
    kind, first, number = args[0], int(args[1]), int(args[2])
    good = 0
    for seed in range(first, first + number):
        game, ok = T.run(seed, once(KINDS[kind]) if "--once" in args else KINDS[kind], verbose="-v" in args, rounds=option("--rounds", 2), trainer="--trainer" in args,
                         seats=option("--seats", None), waits="--plays-on" not in args)
        good += ok
    print(f"{kind}: {good} of {number} tables right all the time")
