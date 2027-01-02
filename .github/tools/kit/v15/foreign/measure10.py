"""How much print is missing on the bare table, with looks as the app learns them during a game? My own table later in the game, and other games on its felt.
python measure10.py OUT FIRST NUMBER [trainer]"""
import sys, json, random
from dataclasses import replace
import numpy as np, cv2
from blackjack_coach.interfaces import Rect, Rules
from blackjack_coach.vision import finder as F, memory as M
from blackjack_coach.vision.mock.looks import random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene as make
cv2.setNumThreads(1)
out, first, number = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); trainer = "trainer" in sys.argv
plain = F.TableFinder._print_on; seen_ = {}
def spy(self, *a):
    r = plain(self, *a); seen_["now"] = r, a[3:]; return r
F.TableFinder._print_on = spy
def numbers(f, desk):
    seen_.clear(); place = f.find(desk)
    if "now" not in seen_: return dict(shape=False, found=False)
    (part, there, bare), (times, x, y) = seen_["now"]
    n, t, b = (np.bincount(part[s], minlength=24) for s in (np.ones(len(part), bool), there, bare))
    printed = n >= F._LEAST
    return dict(shape=True, found=place is not None, there=int(there.sum()), bare=int(bare.sum()), n=len(part), right=int((printed & (t >= 0.6 * n)).sum()), gone=int((printed & (b >= 0.5 * n)).sum()), some=int((printed & (b >= 0.25 * n)).sum()), printed=int(printed.sum()))
with open(out, "a") as o:
    for seed in range(first, first + number):
        rng = random.Random(seed); size = (1512, 806) if trainer else (1000, 640); seats = rng.randrange(3)
        look = themed_look("trainer", seed=seed, seats=seats) if trainer else random_look(seed, seats=seats); t0 = look.table
        s = make(seed, seats=seats, size=size, rules=Rules(decks=6), look=look, rounds=6, decision_delay=1.0); m = M.TableMemory(); looks = {}; t = rng.uniform(0, 4); start = t
        other = rng.randrange(10**6); os_ = rng.randrange(3); ol = random_look(other, seats=os_)
        ol = replace(ol, table=replace(ol.table, felt=t0.felt, felt_edge=t0.felt_edge, texture=t0.texture, rail=t0.rail))
        fs = make(other, seats=os_, size=size, look=ol, rounds=3, decision_delay=1.0); at = 0.0
        while len([c for c in fs.cards_at(at) if c.resting and c.flat]) < 5: at += 0.2; fs.timeline.advance(at)
        foreign = fs.frame(at).copy()
        for k in range(int(t * 5)): s.timeline.advance(k / 5)
        while t < start + 62:
            s.timeline.advance(t); cards = [Rect(*map(round, c.face)) for c in s.cards_at(t) if c.resting]
            f = s.frame(t).copy(); age = t - start
            m.in_place(f); m.remember(f, t, cards)
            for a in (0, 5, 15, 30, 60):
                if age >= a and a not in looks and m.look is not None: looks[a] = F.TableFinder(M.TableLook(m.look.picture.copy(), m.look.known.copy()))
            t += 0.5
        for later in (rng.uniform(0, 9) for _ in range(3)):
            goal = t + later
            while t < goal: t += 0.25; s.timeline.advance(t)
            f = s.frame(t).copy(); h, w = f.shape[:2]
            for a, finder in looks.items():
                for cut in (False, True):
                    desk = np.full((h + 300, w + 300, 3), 60, np.uint8); desk[60:60 + h, 60:60 + w] = f
                    if cut: desk = desk[: 60 + int(0.7 * h), : 60 + int(0.72 * w)]
                    print(json.dumps(dict(seed=seed, kind="cut" if cut else "mine", age=a, **numbers(finder, desk))), file=o, flush=True)
        desk = np.full((foreign.shape[0] + 300, foreign.shape[1] + 300, 3), 60, np.uint8); desk[60:60 + foreign.shape[0], 60:60 + foreign.shape[1]] = foreign
        for a, finder in looks.items(): print(json.dumps(dict(seed=seed, other=other, kind="foreign", age=a, **numbers(finder, desk))), file=o, flush=True)
