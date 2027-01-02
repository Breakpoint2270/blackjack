"""Which games on the felt of a theme's table does the whole-screen search take for that table?  python scan_finder.py THEME FIRST COUNT"""
import sys
from dataclasses import replace
sys.path.insert(0, sys.path[0].replace("/tmp/work/v15/foreign", "") or ".")
from tests.vision.test_finder import *
from blackjack_coach.vision.mock.looks import random_look
theme_, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = TableFinder(look_of(theme_)); t = themed_look(theme_, seed=5, seats=1).table; bad = []
for seed in range(first, first + count):
    look = random_look(seed, seats=1)
    look = replace(look, table=replace(look.table, felt=t.felt, felt_edge=t.felt_edge, texture=t.texture, rail=t.rail))
    scene = mock_scene(seed, seats=1, size=SIZE, rounds=3, look=look, decision_delay=2.5)
    for k in range(5 * 9 + 1): scene.timeline.advance(k / 5)
    shown, place = screen(scene.frame(9.0).copy(), 400, 60)
    if (found := f.find(shown)) is not None: bad.append((seed, tuple(vars(found).values()) if hasattr(found, "__dict__") else (found.x, found.y, found.w, found.h)))
print(theme_, f"{len(bad)} of {count}", bad)
