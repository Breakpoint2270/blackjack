"""How often is a game on a felt like my table's found as my table by the search of the whole screen, and by the memory?
python measure7.py OUT FIRST NUMBER [trainer]"""
import sys, json, random, pickle
from dataclasses import replace
import numpy as np, cv2
from blackjack_coach.vision import finder as F, memory as M
from blackjack_coach.vision.mock.looks import random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene as make
out, first, number = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); trainer = "trainer" in sys.argv
def evidence(finder, screen):
    """The finder's numbers, whatever it decides."""
    seen = np.ones(screen.shape[:2], bool); high, wide = screen.shape[:2]
    shrink = min(1.0, max(finder._shrink, F._SCREEN_SIDE / max(high, wide)), (F._SCREEN_AREA / (high * wide)) ** 0.5)
    grey, seen = F._grey(screen, shrink), F._shrunk(seen, F._grey(screen, shrink).shape)
    spots, patches = finder._patches_on(grey, seen); found = finder._shape(spots, patches)
    if found is None: return None
    (times, x, y), fitting = found
    place = np.float32([[times, 0, x], [0, times, y]]); h, w = finder._table.shape
    back = {"dsize": (w, h), "flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
    if times > 1: grey = cv2.GaussianBlur(grey, (0, 0), 0.5 * times)
    visible = cv2.warpAffine(seen.astype(np.float32), place, **back) > 0.99
    then, now = F._slopes(finder._table), F._slopes(cv2.warpAffine(grey, place, **back)); steep = np.hypot(*then)
    yy, xx = np.nonzero((steep >= F._EDGE) & finder._known & visible)
    then, now, steep = then[:, yy, xx], now[:, yy, xx], steep[yy, xx]; sn = np.hypot(*now)
    there = ((then * now).sum(axis=0) >= F._SAME_WAY * steep * sn) & (sn >= F._FAINTEST * steep)
    part = (yy * 4 // h) * 6 + xx * 6 // w; pr = np.bincount(part, minlength=24); fi = np.bincount(part[there], minlength=24)
    printed = pr >= F._LEAST; right = printed & (fi >= F._FITS * pr)
    return dict(found_times=round(times * finder._shrink / shrink, 3), patches=len(fitting), all_over=bool(finder._from_all_over(fitting)), share=round(float(there.mean()), 3), right=int(right.sum()), printed=int(printed.sum()))
def dealt(scene, cards=5):
    at = 0.0
    while len([c for c in scene.cards_at(at) if c.resting and c.flat]) < cards: at += 0.2; scene.timeline.advance(at)
    return scene.frame(at).copy()
with open(out, "a") as o:
    for seed in range(first, first + number):
        rng = random.Random(seed)
        if trainer:
            w, h = 1512, 806; scene = make(seed, seats=2, size=(w, h), look=themed_look("trainer", seed=seed, seats=2), rounds=3, decision_delay=1.0)
        else:
            w, h = 1000, 640; scene = make(seed, seats=rng.randrange(3), size=(w, h), look=random_look(seed, seats=2), rounds=3, decision_delay=1.0)
        empty = scene.frame(0.0).copy(); mine = dealt(scene); t = scene.look.table
        memory = M.TableMemory(M.TableLook(empty, np.ones((h, w), bool)))
        finder = F.TableFinder(memory.look)
        if not finder.can_be_found: print(json.dumps(dict(seed=seed, kind="no print")), file=o, flush=True); continue
        other = rng.randrange(10**6); seats = rng.randrange(3); look = random_look(other, seats=seats)
        look = replace(look, table=replace(look.table, felt=t.felt, felt_edge=t.felt_edge, texture=t.texture, rail=t.rail))
        foreign = dealt(make(other, seats=seats, size=(w, h), look=look, rounds=3, decision_delay=1.0))
        for kind, picture in (("mine", mine), ("foreign", foreign)):
            for times in (1.0, 0.8):
                desk = np.full((1080, 1920, 3), 60, np.uint8)
                small = picture if times == 1 else cv2.resize(picture, None, fx=times, fy=times, interpolation=cv2.INTER_AREA)
                desk[120 : 120 + small.shape[0], 200 : 200 + small.shape[1]] = small
                place = finder.find(desk); exact = memory.find(desk, None) if times == 1 else None
                same = memory.in_place(picture) if times == 1 else None
                print(json.dumps(dict(seed=seed, other=other, kind=kind, times=times, place=None if place is None else [place.x, place.y, place.w, place.h], exact=exact is not None, in_place=same, **(evidence(finder, desk) or {}))), file=o, flush=True)
