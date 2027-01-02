"""Where the whole-screen search finds something: how much of my print is there, and how much is missing although the bare table is seen?
python measure8.py OUT FIRST NUMBER [trainer]"""
import sys, json, random
from dataclasses import replace
import numpy as np, cv2
from blackjack_coach.vision import finder as F, memory as M
from blackjack_coach.vision.mock.looks import random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene as make
out, first, number = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); trainer = "trainer" in sys.argv
def evidence(finder, colours, screen):
    seen = np.ones(screen.shape[:2], bool); high, wide = screen.shape[:2]
    shrink = min(1.0, max(finder._shrink, F._SCREEN_SIDE / max(high, wide)), (F._SCREEN_AREA / (high * wide)) ** 0.5)
    grey, seen = F._grey(screen, shrink), F._shrunk(seen, F._grey(screen, shrink).shape)
    spots, patches = finder._patches_on(grey, seen); found = finder._shape(spots, patches)
    if found is None: return None
    (times, x, y), fitting = found
    place = np.float32([[times, 0, x], [0, times, y]]); h, w = finder._table.shape
    back = {"dsize": (w, h), "flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
    small = screen if shrink == 1 else cv2.resize(screen, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    if times > 1: grey, small = cv2.GaussianBlur(grey, (0, 0), 0.5 * times), cv2.GaussianBlur(small, (0, 0), 0.5 * times)
    visible = cv2.warpAffine(seen.astype(np.float32), place, **back) > 0.99
    then, now = F._slopes(finder._table), F._slopes(cv2.warpAffine(grey, place, **back)); steep = np.hypot(*then)
    table = colours if finder._shrink == 1 else cv2.resize(colours, (w, h), interpolation=cv2.INTER_AREA)
    shown = cv2.GaussianBlur(cv2.warpAffine(small, place, **back), (0, 0), 1.5).astype(int)
    yy, xx = np.nonzero((steep >= F._EDGE) & finder._known & visible)
    then, now, steep = then[:, yy, xx], now[:, yy, xx], steep[yy, xx]; sn = np.hypot(*now)
    there = ((then * now).sum(axis=0) >= F._SAME_WAY * steep * sn) & (sn >= F._FAINTEST * steep)
    part = (yy * 4 // h) * 6 + xx * 6 // w; pr = np.bincount(part, minlength=24); fi = np.bincount(part[there], minlength=24)
    printed = pr >= F._LEAST; right = printed & (fi >= F._FITS * pr)
    row = dict(found_times=round(times * finder._shrink / shrink, 3), patches=len(fitting), all_over=bool(finder._from_all_over(fitting)), share=round(float(there.mean()), 3), right=int(right.sum()), printed=int(printed.sum()), n=len(there))
    for size in (21, 41):
        cloth = cv2.medianBlur(table, size).astype(int)
        off = np.abs(shown - cloth).max(axis=2)[yy, xx]
        for tol in (10, 20): row[f"bare{size}_{tol}"] = round(float((~there & (off <= tol)).mean()), 3)
    return row
def dealt(scene, cards=5):
    at = 0.0
    while len([c for c in scene.cards_at(at) if c.resting and c.flat]) < cards: at += 0.2; scene.timeline.advance(at)
    return scene.frame(at).copy()
def message(f, rng, dark):
    f = f.copy(); h, w = f.shape[:2]
    if dark: f = (f * 0.5).astype(np.uint8)
    bw, bh = int(w * rng.uniform(0.35, 0.6)), int(h * rng.uniform(0.3, 0.6)); x, y = (w - bw) // 2, (h - bh) // 2
    f[y : y + bh, x : x + bw] = 245
    for n in range(5): cv2.putText(f, "You win 50 with this hand", (x + 20, y + 30 + n * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 1, cv2.LINE_AA)
    return f
def window(f, rng):
    f = f.copy(); h, w = f.shape[:2]; x = int(w * rng.uniform(0.35, 0.65)); f[:, x:] = (230, 230, 235)
    for n in range(h // 24): cv2.putText(f, "some text in another window " * 3, (x + 12, 18 + n * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    return f
with open(out, "a") as o:
    for seed in range(first, first + number):
        rng = random.Random(seed)
        size = (1512, 806) if trainer else (1000, 640)
        look0 = themed_look("trainer", seed=seed, seats=2) if trainer else random_look(seed, seats=2)
        seats0 = 2 if trainer else rng.randrange(3); t = look0.table
        scenes = {z: make(seed, seats=seats0, size=size, look=look0, rounds=3, decision_delay=1.0, times=z) for z in (1.0,)}
        w, h = size; empty = scenes[1.0].frame(0.0).copy(); empty = empty[:h, :w]
        finder = F.TableFinder(M.TableLook(empty, np.ones(empty.shape[:2], bool)))
        other = rng.randrange(10**6); seats = rng.randrange(3); look = random_look(other, seats=seats)
        look = replace(look, table=replace(look.table, felt=t.felt, felt_edge=t.felt_edge, texture=t.texture, rail=t.rail))
        plain = dealt(scenes[1.0]); w0 = plain.shape[1]
        crowded = make(seed, seats=seats0, size=size, look=look0, rounds=3, decision_delay=1.0); many = dealt(crowded, rng.randrange(4, 10)).copy()
        finder2 = F.TableFinder(M.TableLook(many, np.ones(many.shape[:2], bool)))
        later = make(seed + 77, seats=seats0, size=size, look=look0, rounds=3, decision_delay=1.0)
        pictures = {("other cards", 1.0): dealt(later, rng.randrange(3, 9)), ("no cards", 1.0): later.frame(0.0).copy() if False else empty}
        pictures["foreign", 1.0] = dealt(make(other, seats=seats, size=size, look=look, rounds=3, decision_delay=1.0))
        for (kind, z), picture in pictures.items():
            desk = np.full((1200, 2100, 3), 60, np.uint8); a = picture[:1100, :2000]; desk[60 : 60 + a.shape[0], 60 : 60 + a.shape[1]] = a
            place = finder2.find(desk); found = place is not None
            print(json.dumps(dict(seed=seed, other=other, kind=kind, zoom=z, found=found, at=None if place is None else [place.x, place.y, place.w, place.h], **(evidence(finder2, many, desk) or {}))), file=o, flush=True)
