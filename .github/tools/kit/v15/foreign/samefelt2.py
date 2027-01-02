"""Another blackjack game on a felt of my table's colour, at its place and in its size, for some seconds.
python samefelt.py FIRST NUMBER [--trainer] [-v] [--blank]   (--blank: an empty page for 1 s before and after)"""
import sys, random
from dataclasses import replace
sys.path.insert(0, "/tmp/work/review15/a/scripts")
args, sys.argv = sys.argv[1:], ["x"]
import cv2, numpy as np
import mishaps as Mi, table as T
from blackjack_coach.verify import moved_window as mw
from blackjack_coach.vision.mock.looks import random_look
from blackjack_coach.vision.mock.play import mock_scene as make
mine = [None]
maker = T.Play._scene_maker
def remember(self, seed, **how):
    scene = maker(self, seed, **how); mine[0] = scene.look; return scene
T.Play._scene_maker = remember
def other_game(desktop, rng):
    if "--none" in args:
        yield 0.1
        return
    w, h = desktop.table.w, desktop.table.h
    seed, seats, t = rng.randrange(10**6), rng.randrange(3), mine[0].table
    look = random_look(seed, seats=seats)
    look = replace(look, table=replace(look.table, felt=t.felt, felt_edge=t.felt_edge, texture=t.texture, rail=t.rail))
    scene = make(seed, seats=seats, size=(w, h), look=look, rounds=3, decision_delay=1.0); at = 0.0
    while len([c for c in scene.cards_at(at) if c.resting and c.flat]) < 5: at += 0.2; scene.timeline.advance(at)
    picture = scene.frame(at).copy()
    if "--blank" in args: yield from Mi.lies_there(desktop, rng, np.full((h, w, 3), 250, np.uint8), 1.0)
    yield from Mi.lies_there(desktop, rng, picture, rng.uniform(3, 7))
    if "--blank" in args: yield from Mi.lies_there(desktop, rng, np.full((h, w, 3), 250, np.uint8), 1.0)
Mi.patch()
first, number = int(args[0]), int(args[1]); good = 0
for seed in range(first, first + number):
    game, ok = T.run(seed, Mi.once(other_game), verbose="-v" in args, rounds=2, trainer="--trainer" in args, seats=None, waits=True)
    good += ok
print(f"{args[2:]}: {good} of {number} tables right all the time")
