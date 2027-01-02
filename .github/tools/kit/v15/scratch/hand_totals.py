"""Was each final hand of the other players compared with its total? hand_totals.py FIRST COUNT SEATS WxH ROUNDS FACTOR THEME PROCESSES [-v]
For each round and player the cards that lay there in the end, what the tracker had, and what the reader of totals did."""
import sys, collections, multiprocessing
sys.path.insert(0, "/tmp/work/v15/scratch")
argv, sys.argv = sys.argv, sys.argv[:1]
import asliv
from blackjack_coach.vision import printed
from blackjack_coach.totals import fits, numbers_in
def one(job):
    seed, seats, size, rounds, factor, theme, verbose = job
    scenes, truth, kept = [], {}, {}
    make = asliv.mock_scene
    def mocked(*a, **k):
        scenes.append(make(*a, **k)); return scenes[-1]
    look = printed.Totals.look
    def looked(self, picture, t, hands, covered=(), **k):
        out = look(self, picture, t, hands, covered, **k)
        said = {o.cards: o.total for o in out}
        for h in hands:
            if h.zone.value != "other": continue
            e = kept.setdefault(h.cards, dict(values=h.values, x=h.place.x, first=t, rest=None, looks=0, said=[], busy=0, n=0, numbers=None, over=None))
            e["last"], e["n"] = t, e["n"] + 1
            e["busy"] += bool(k.get("busy"))
            e["since"], e["x"] = h.since, h.place.x
            l = self._looks.get(h.cards)
            if l: e["numbers"], e["looks"] = [n.text for n in l.numbers], l.looks
            if h.cards in said: e["said"].append((round(t, 2), said[h.cards]))
            if not k.get("playing", True) and e["over"] is None: e["over"] = t
        scene = scenes[-1]
        for c in scene.cards_at(t):
            if c.zone.value == "other" and c.flat and c.resting:
                truth.setdefault((c.round, c.hand, 0), {})[c.number] = (c.label, c.face[0], t)
        return out
    asliv.mock_scene, printed.Totals.look = mocked, looked
    try: dealt, want, got, took = asliv.play(seed, seats, size, rounds, factor, theme)
    finally: asliv.mock_scene, printed.Totals.look = make, look
    seated = {}
    for (rnd, _, _), cards in truth.items():
        seat, before = 0, None
        for number, c in sorted(cards.items(), key=lambda i: i[1][1]):
            if before is not None and c[1] - before > 70: seat += 1
            before = c[1]
            seated.setdefault((rnd, seat, 0), {})[number] = c
    truth = seated
    lines, count = [], collections.Counter()
    for key, cards in sorted(truth.items()):
        end, x = max(c[2] for c in cards.values()), min(c[1] for c in cards.values())
        labels = [c[0] for _, c in sorted(cards.items())]
        value = sorted(asliv.mc.LABEL_TO_VALUE[l] for l in labels)
        near = [(ids, e) for ids, e in kept.items() if e["last"] > end - 8 and e["first"] <= end and abs(e["x"] - x) < 60]
        last = max(near, key=lambda n: n[1]["last"], default=(None, None))[1]
        whole = last is not None and sorted(last["values"]) == value
        said = bool(last and last["said"])
        count[("whole" if whole else "NOT whole", "said" if said else "not said")] += 1
        if verbose or not said or not whole:
            lines.append(f"{seed} round {key[0]} player {key[1]}.{key[2]} until {end:.2f}: {' '.join(labels)} | " + (f"{last['values']} seen {last['first']:.2f}-{last['last']:.2f} ({last['n']}, busy {last['busy']}) at rest since {last['since']:.2f} over {last['over']} numbers {last['numbers']} looks {last['looks']} said {last['said']}" if last else "no whole hand"))
    lines.append(f"{seed} missed {dict(want - got)} too many {dict(got - want)}")
    return lines, count
if __name__ == "__main__":
    first, number, seats, size, rounds, factor, theme, processes = int(argv[1]), int(argv[2]), int(argv[3]), tuple(map(int, argv[4].split("x"))), int(argv[5]), float(argv[6]), argv[7], int(argv[8])
    total = collections.Counter()
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for lines, count in pool.imap(one, [(first + n, seats, size, rounds, factor, theme, "-v" in argv) for n in range(number)]):
            for line in lines: print(line)
            total += count
    print(dict(total))
