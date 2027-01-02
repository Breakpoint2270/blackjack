"""My table A has been watched for some seconds. Then another table B lies at its place, in the same size. Does the app's memory of A
take B for A, by its print (in_place) or by the colour of its felt (has_the_colours, which makes app/eyes.py go on counting there)?

python pairs_of_tables.py FIRST_A NUMBER_A FIRST_B NUMBER_B [--a trainer|random] [--b trainer|random] [-v]
"""
import sys
import cv2, numpy as np
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.vision import TableWatcher
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
args = sys.argv[1:]
def kind(name):
    return args[args.index(name) + 1] if name in args else "random"
fa, na, fb, nb = (int(a) for a in args[:4])
SIZE = (1104, 588)
cv2.setNumThreads(1)
def scene(seed, what):
    how = {"look": themed_look("trainer", seed=seed, seats=seed % 3)} if what == "trainer" else {}
    return mock_scene(seed, seats=seed % 3, size=SIZE, rules=Rules(decks=6), rounds=2, decision_delay=1.0, **how)
def moment(s, cards):
    t = 0.0
    while True:
        t += 0.2
        s.timeline.advance(t)
        if len([c for c in s.cards_at(t) if c.resting and c.flat]) >= cards:
            return t
import time
begin, limit = time.time(), float(kind("--seconds")) if "--seconds" in args else 1e9
others = {}
def other(n):
    if n not in others:
        s = scene(n, kind("--b"))
        others[n] = s.frame(moment(s, 5)).copy()
    return others[n]
tried, by_print, by_colour, changed = 0, [], [], []
for a in range(fa, fa + na):
    s = scene(a, kind("--a"))
    line = s.timeline
    watcher = TableWatcher(Calibration(Rect(0, 0, *SIZE), line.dealer_zone, line.player_zone), VisionConfig())
    end, t = moment(s, 5) + 1.0, 0.0
    s = scene(a, kind("--a"))
    while t < end:
        t += 1 / 15
        s.timeline.advance(t)
        watcher.process(s.frame(t).copy(), t)
    assert watcher.table.in_place(s.frame(t).copy())
    for n in range(fb, fb + nb):
        if (n == a and kind("--a") == kind("--b")) or time.time() - begin > limit:
            continue
        picture = other(n)
        tried += 1
        if watcher.table.in_place(picture.copy()):
            by_print.append((a, n))
        elif watcher.table.find(picture.copy(), (0, 0)) is not None:  # as if it had been darkened for a message, or covered
            changed.append((a, n, "dark" if watcher.table.dark else "print"))
            own = s.frame(t).copy()
            watcher.table.in_place(own), watcher.table.in_place(own)
        elif watcher.table.has_the_colours(picture.copy()):
            by_colour.append((a, n))
print(f"{tried} pairs: taken for my table by its print {len(by_print)} {by_print[:8]}, after a search {len(changed)} {changed[:12]}, by the colour of its felt {len(by_colour)} {by_colour[:12]}")
