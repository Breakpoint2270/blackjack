"""Another table at the place of mine, or mine darkened for a message: how much of the print is there?
python measure.py FIRST_A NUMBER_A NUMBER_B OUT"""
import sys, json
import cv2, numpy as np
from blackjack_coach.interfaces import Rect, Rules
from blackjack_coach.vision import memory as M
from blackjack_coach.vision.memory import TableMemory
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
cv2.setNumThreads(1)
fa, na, nb, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
SIZE = (1104, 588); W, H = SIZE
def scene(seed, what="random"):
    how = {"look": themed_look("trainer", seed=seed, seats=seed % 3)} if what == "trainer" else {}
    return mock_scene(seed, seats=seed % 3, size=SIZE, rules=Rules(decks=6), rounds=2, decision_delay=1.0, **how)
def moment(s, cards):
    t = 0.0
    while True:
        t += 0.2
        s.timeline.advance(t)
        if len([c for c in s.cards_at(t) if c.resting and c.flat]) >= cards: return t
def known(seed, what="random"):
    s = scene(seed, what); m = TableMemory(); end = moment(s, 5); s = scene(seed, what)
    t = 0.0
    while t < end:
        t += 0.25; s.timeline.advance(t)
        f = s.frame(t).copy(); cards = [Rect(*map(round, c.face)) for c in s.cards_at(t) if c.resting]
        m.in_place(f); m.remember(f, t, cards)
    return m, f
def say(kind, a, b, k, g, **more):
    hidden = np.zeros((H, W), bool); grey = M._grey(g)
    p, f = k.details.compare(grey, hidden), k.details.compare(grey, hidden, faint=True)
    per = []
    n = M._COLUMNS * M._ROWS
    num = np.bincount(f.part, minlength=n); fit = np.bincount(f.part[f.same], minlength=n)
    print(json.dumps(dict(kind=kind, a=a, b=b, plain=round(p.share, 3), pp=p.parts, faint=round(f.share, 3), fp=f.parts, col=round(k.coloured(g, hidden), 2), fcol=round(k.coloured(g, hidden, faint=True), 2), **more)), file=o, flush=True)
with open(out, "a") as o:
    others = {}
    for a in range(fa, fa + na):
        m, f = known(a, "trainer" if a == 5 else "random"); k = m._print
        if not k.enough: continue
        for b in range(500, 500 + nb):
            if b not in others:
                s = scene(b); t = moment(s, 5); others[b] = s.frame(t).copy()
            say("foreign", a, b, k, others[b])
        rng = np.random.default_rng(a)
        for n in range(nb // 2):
            d = float(rng.uniform(0.3, 0.8)); g = (f * d).astype(np.uint8)
            share = float(rng.uniform(0.0, 0.65)); w = int(rng.uniform(0.35, 1.0) * W); h = min(H, int(share * W * H / max(1, w)))
            x, y = (W - w) // 2, (H - h) // 2
            if h > 20:
                g[y:y+h, x:x+w] = 240 if n % 2 else 30
                for yy in range(y + 24, y + h, 40): cv2.putText(g, "SHUFFLING THE SHOE   OK", (x + 20, yy), 0, 0.9, (20, 20, 20) if n % 2 else (230, 230, 230), 2)
            say("dark", a, n, k, g, d=round(d, 2), box=round(w * h / W / H, 2))
