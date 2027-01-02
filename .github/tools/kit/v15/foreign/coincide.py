"""How often do the cards of another game look like the same round? And those of my own, some seconds later?
python coincide.py FIRST COUNT trainer|random"""
import sys, random
from collections import defaultdict
from multiprocessing import Pool
W = {"trainer": (1512, 806), "random": (1000, 640)}
def scene(kind, seed, seats):
    from blackjack_coach.vision.mock.looks import random_look, themed_look
    from blackjack_coach.vision.mock.play import mock_scene
    look = themed_look("trainer", seed=seed, seats=seats) if kind == "trainer" else random_look(seed, seats=seats)
    return mock_scene(seed, seats=seats, size=W[kind], look=look, rounds=2, decision_delay=1.0)
def moments(s, step=0.5, until=40.0):
    out, t = [], 0.0
    while t < until:
        s.timeline.advance(t)
        cs = [c for c in s.cards_at(t) if c.resting and c.flat and c.clear > 0.9]
        out.append((t, [(c.label, c.face) for c in cs], {c.round for c in cs}, {c.number for c in cs})); t += step
    return out
WAYS = {"h": (1, 1), "x h, y h/4": (1, 0.25), "h/2": (0.5, 0.5), "h/8": (0.125, 0.125)}
def there(known, shown, far):
    n = 0
    for label, (x, y, w, h) in known:
        n += any(o == label and abs(X + W_ / 2 - x - w / 2) <= far[0] * h and abs(Y + H_ / 2 - y - h / 2) <= far[1] * h for o, (X, Y, W_, H_) in shown)
    return n
RULES = {"one": lambda n, k, s: n >= 1, "half": lambda n, k, s: n >= min(2, k, s) and 2 * n >= min(k, s), "half of known": lambda n, k, s: n >= min(2, k) and 2 * n >= k,
         "most": lambda n, k, s: n >= min(2, k, s) and 3 * n >= 2 * min(k, s)}
def job(args):
    kind, seed = args; rng = random.Random(seed); seats = rng.randrange(3)
    mine, other = moments(scene(kind, seed, seats)), moments(scene(kind, seed + 5_000_000, rng.randrange(3)))
    got = []
    for _ in range(6):
        a = rng.choice([m for m in mine if m[1]]); b = rng.choice([m for m in other if len(m[1]) >= 3])
        got.append(("other", len(a[1]), len(b[1]), {w: there(a[1], b[1], f) for w, f in WAYS.items()}))
        later = [m for m in mine if a[0] < m[0] <= a[0] + 5 and m[2] == a[2] and len(m[1]) >= 3]
        if later:
            b = rng.choice(later); got.append(("mine", len(a[1]), len(b[1]), {w: there(a[1], b[1], f) for w, f in WAYS.items()}))
    return got
if __name__ == "__main__":
    first, count, kind = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    tally = defaultdict(lambda: [0, 0])
    with Pool(3) as pool:
        for got in pool.imap_unordered(job, [(kind, s) for s in range(first, first + count)]):
            for who, k, s, n in got:
                for w in WAYS:
                    for r, rule in RULES.items():
                        tally[w, r, who][0] += rule(n[w], k, s); tally[w, r, who][1] += 1
    for w in WAYS:
        for r in RULES:
            o, m = tally[w, r, "other"], tally[w, r, "mine"]
            print(f"{kind:8} {w:12} {r:14} other game taken for the same round {o[0]:4} of {o[1]} ({100*o[0]/o[1]:.1f} %), my own round {m[0]:4} of {m[1]} ({100*m[0]/m[1]:.1f} %)")
